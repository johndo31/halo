"""Torch-free continuous batching for inline-calc generation: the slot scheduler, the per-sequence calculator state
and the generation record, so the CPU tests drive the same code with a stub model.

A sequence leaves the decode batch the step it ends (EOS or token budget): its record goes to `on_result` at once,
its rows are evicted, and queued jobs are prefilled into the freed slots. Each job samples from its own seed.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Hashable, List, Mapping, Optional, Protocol, Sequence, Set

from calc_coprocessor import extract_and_eval_expr
from graft_common import DEFAULT_CALC_REPEAT_LIMIT, calc_zone_allows, clamp_token_spans
from model_formats import think_token_count

# Tiers by expected generation length, longest first (base-model smoke runs: assembly and trig3d think far longer
# than stackup), so the long sequences start early and the tail of a run is short.
TIER_LENGTH_ORDER = ("assembly", "trig3d", "stackup")


@dataclass(frozen=True)
class Job:
    """One sequence to generate; `seed` alone decides its sampling, whatever shares its batch."""

    key: Hashable
    prompt: str
    seed: int


OnResult = Callable[[Job, Dict[str, Any]], None]
StreamFn = Callable[[Sequence[Job], OnResult], None]  # generate every job, calling on_result as each one ends


def sample_seed(*parts: Any) -> int:
    """A 63-bit sampling seed derived from e.g. (run seed, problem id[, generation index])."""
    blob = json.dumps(list(parts), sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "big") >> 1


def order_by_expected_length(records: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Records ordered longest-expected first: tier (TIER_LENGTH_ORDER), subtype, longer prompt, then id."""

    def key(r: Mapping[str, Any]):
        tier = r["tier"]
        rank = TIER_LENGTH_ORDER.index(tier) if tier in TIER_LENGTH_ORDER else len(TIER_LENGTH_ORDER)
        return rank, r.get("subtype", ""), -len(r["prompt"]), str(r["id"])

    return sorted(records, key=key)


def normalize_calc_expr(expr: str) -> str:
    """The key the repeat guard counts an expression under: its text without whitespace."""
    return "".join(expr.split())


class CalcInjector:
    """One sequence's calculator: after a sampled `=` that `calc_zone_allows` permits and the coprocessor can
    evaluate, the result tokens are forced one per step. `calc="off"` never fires (same code path).

    Repeat guard: once the same normalized expression has been answered `repeat_limit` times in this sequence, the
    calculator stays silent for it (the model's own tokens go through, counted in `suppressed_repeats`). It stops
    loops where the model rewrites the same line after every injected result until the token budget.
    `repeat_limit=None` (or 0) disables the guard.

    `view` maps the completion decoded with its special tokens to the canonical `<think>R</think>C` text the zone rule
    reads (model_formats.ModelFormat.to_canonical, for models with native reasoning markers); None reads the decoded
    text as it is (MiMo)."""

    def __init__(self, tokenizer: Any, calc: str, eq_ids: Set[int],
                 repeat_limit: Optional[int] = DEFAULT_CALC_REPEAT_LIMIT,
                 view: Optional[Callable[[str], str]] = None) -> None:
        if repeat_limit is not None and repeat_limit < 0:
            raise ValueError(f"repeat_limit must be >= 0 or None, got {repeat_limit}")
        self.tok = tokenizer
        self.calc = calc
        self.eq_ids = eq_ids
        self.repeat_limit = repeat_limit or None
        self.view = view
        self.queue: Deque[int] = deque()
        self.fires = 0
        self.gate_rejects = 0
        self.suppressed_repeats = 0
        self.expr_fires: Dict[str, int] = {}
        self.spans: List[List[int]] = []
        self.injected_text: List[str] = []

    def forced_token(self, ids: Sequence[int], gate_allows: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The token to force after the generated `ids`, or None to sample. `gate_allows` reads the learned gate
        on the hidden state of the forward pass whose input was `ids[-1]`."""
        gen_len = len(ids)
        if gen_len == 0 or self.calc == "off":
            return None
        if self.queue:
            return self.queue.popleft()
        if ids[-1] not in self.eq_ids:
            return None
        text = self.tok.decode(list(ids), skip_special_tokens=False)
        if self.view is not None:
            text = self.view(text)
        if not calc_zone_allows(text):
            return None
        stripped = text.rstrip(" ")
        if not stripped.endswith("="):
            return None
        res = extract_and_eval_expr(stripped)
        if res is None:
            return None
        key = normalize_calc_expr(res[0])
        if self.repeat_limit is not None and self.expr_fires.get(key, 0) >= self.repeat_limit:
            self.suppressed_repeats += 1
            return None
        if gate_allows is not None and not gate_allows():
            self.gate_rejects += 1
            return None
        inject = res[1] if text.endswith(" ") else f" {res[1]}"
        inject_ids = self.tok.encode(inject, add_special_tokens=False)
        if not inject_ids:
            return None
        self.expr_fires[key] = self.expr_fires.get(key, 0) + 1
        self.spans.append([gen_len, gen_len + len(inject_ids)])
        self.injected_text.append(inject)
        self.fires += 1
        self.queue.extend(inject_ids)
        return self.queue.popleft()


def build_generation_record(
    tokenizer: Any, ids: Sequence[int], finished: bool, injector: CalcInjector, think_close_id: Optional[int],
    view: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """The per-sequence result the evaluator scores and the rollout dump renders (`ids` without the EOS).

    With `view` (models with native reasoning markers) the text and the injected character spans are those of the
    canonical view of the completion decoded with its special tokens, the native decode is kept as `native_text`, and
    `think_tokens` counts up to the reasoning close (0 without reasoning)."""
    if view is not None:
        return _native_generation_record(tokenizer, ids, finished, injector, think_close_id, view)
    ids = list(ids)
    gen_len = len(ids)
    spans = clamp_token_spans(injector.spans, gen_len)
    injected = sum(e - s for s, e in spans)
    injected_char_spans = [
        [
            len(tokenizer.decode(ids[:s], skip_special_tokens=True)),
            len(tokenizer.decode(ids[:e], skip_special_tokens=True)),
        ]
        for s, e in spans
    ]
    think_tokens = ids.index(think_close_id) if think_close_id is not None and think_close_id in ids else gen_len
    return {
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "finished": finished,
        "gen_tokens": gen_len,
        "injected_tokens": injected,
        "sampled_tokens": gen_len - injected,
        "think_tokens": think_tokens,
        "calc_fires": injector.fires,
        "gate_rejects": injector.gate_rejects,
        "calc_suppressed_repeats": injector.suppressed_repeats,
        "injected_token_spans": spans,
        "injected_char_spans": injected_char_spans,
        "injected_text": list(injector.injected_text),
    }


def _native_generation_record(
    tokenizer: Any, ids: Sequence[int], finished: bool, injector: CalcInjector, think_close_id: Optional[int],
    view: Callable[[str], str],
) -> Dict[str, Any]:
    ids = list(ids)
    gen_len = len(ids)
    spans = clamp_token_spans(injector.spans, gen_len)
    injected = sum(e - s for s, e in spans)

    def canonical(part: Sequence[int]) -> str:
        return view(tokenizer.decode(list(part), skip_special_tokens=False))

    text = canonical(ids)
    return {
        "text": text,
        "finished": finished,
        "gen_tokens": gen_len,
        "injected_tokens": injected,
        "sampled_tokens": gen_len - injected,
        "think_tokens": think_token_count(ids, think_close_id, text),
        "calc_fires": injector.fires,
        "gate_rejects": injector.gate_rejects,
        "calc_suppressed_repeats": injector.suppressed_repeats,
        "injected_token_spans": spans,
        "injected_char_spans": [[len(canonical(ids[:s])), len(canonical(ids[:e]))] for s, e in spans],
        "injected_text": list(injector.injected_text),
        "native_text": tokenizer.decode(ids, skip_special_tokens=False),
    }


class RowBackend(Protocol):
    """The model side of the scheduler. Rows are the active sequences in batch order; new rows go last."""

    def admit(self, jobs: Sequence[Job]) -> List[int]:
        """Prefill `jobs` as new rows and return each one's first generated token."""

    def step(self) -> List[int]:
        """Feed every row its last token (one decode step) and return each row's next token."""

    def finish(self, row: int, ended_by_eos: bool) -> Dict[str, Any]:
        """The record of `row` (its last token is the EOS when `ended_by_eos`, and is left out)."""

    def evict(self, keep: Sequence[int]) -> None:
        """Keep only rows `keep` (ascending), dropping every per-row state of the others."""

    def status(self) -> str:
        """A short heartbeat suffix (e.g. calculator fires, cache length)."""


@dataclass
class _Slot:
    job: Job
    n_tokens: int = 0


def run_continuous(
    jobs: Sequence[Job],
    backend: RowBackend,
    *,
    slots: int,
    eos_ids: Sequence[int],
    max_new_tokens: int,
    on_result: OnResult,
    refill_min: Optional[int] = None,
    heartbeat_sec: float = 60.0,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Generate `jobs` in order with at most `slots` rows decoding at once.

    A row ends on an EOS token (finished) or after `max_new_tokens` tokens (hit the limit); `on_result` gets its
    record that same step and the row is evicted before the next forward pass. Queued jobs are prefilled once
    `min(refill_min, queued)` slots are free (default a quarter of the slots), so a refill amortizes the cache copy
    it costs while the batch stays close to full.
    """
    if slots < 1 or max_new_tokens < 1:
        raise ValueError(f"slots ({slots}) and max_new_tokens ({max_new_tokens}) must be positive")
    refill_min = min(slots, max(1, slots // 4 if refill_min is None else refill_min))
    eos = set(eos_ids)
    queue: Deque[Job] = deque(jobs)
    total = len(queue)
    active: List[_Slot] = []
    n_done = steps = 0
    t0 = last_beat = clock()
    tokens_since_beat = 0

    while queue or active:
        free = slots - len(active)
        if queue and free >= min(refill_min, len(queue)):
            new = [_Slot(queue.popleft()) for _ in range(min(free, len(queue)))]
            first = len(active)
            active.extend(new)
            tokens = backend.admit([s.job for s in new])
            rows = range(first, len(active))
        else:
            tokens = backend.step()
            steps += 1
            rows = range(len(active))
        if len(tokens) != len(rows):
            raise RuntimeError(f"backend returned {len(tokens)} tokens for {len(rows)} rows")
        tokens_since_beat += len(tokens)

        ended: List[int] = []
        for row, tok in zip(rows, tokens, strict=True):
            slot = active[row]
            slot.n_tokens += 1
            if tok in eos:
                ended.append(row)
                on_result(slot.job, backend.finish(row, ended_by_eos=True))
            elif slot.n_tokens >= max_new_tokens:
                ended.append(row)
                on_result(slot.job, backend.finish(row, ended_by_eos=False))
        if ended:
            n_done += len(ended)
            gone = set(ended)
            keep = [i for i in range(len(active)) if i not in gone]
            active = [active[i] for i in keep]
            backend.evict(keep)

        now = clock()
        if now - last_beat >= heartbeat_sec:
            # Liveness for the launcher's stall watchdog: one line per heartbeat while sequences decode.
            log(f"[gen] step {steps} active {len(active)}/{slots} done {n_done}/{total} queued {len(queue)} "
                f"{tokens_since_beat / (now - last_beat):.1f} tok/s {backend.status()} {now - t0:.0f}s")
            last_beat = now
            tokens_since_beat = 0
