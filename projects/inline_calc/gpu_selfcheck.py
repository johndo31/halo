"""GPU self-check of continuous batching (run in the Halo image on the eval GPU, before trusting calibration/eval).

Checks, on the real model in bf16 with the attention implementation the evaluator uses (eval_inline_calc's loader):

a. `test_continuous_batching_torch.py` (tiny qwen3_5, fp32 CPU) passes in this image.
b. Greedy, calculator off, 6 test problems (first 2 per tier): stock `model.generate(do_sample=False)` per problem
   (batch 1) is the reference; HFRowBackend with 6 slots (all at once) and with 2 slots (rows evicted and refilled)
   must not diverge from it within the first 64 tokens, and slots=2 must match slots=6 for at least 64 tokens.
c. Greedy, calculator on (stock generate has no calculator): slots=1 vs slots=3 of our backend; divergence index,
   calculator fires, and identical injected spans/texts before any divergence.
d. Sampled (temperature 0.6, top_p 0.95, top_k 20, seed 0), 3 problems, slots=1 vs slots=3: per-problem
   generators make the tokens independent of batch composition (up to bf16 noise).
e. Environment: GPU, torch/transformers versions, attention implementation, peak memory, tokens/s.

Every job has its own token budget (staggered fractions of --max-new-tokens): a row that reaches it is stopped as
if it had ended, so rows end at different steps and each refill merges a fresh prefill into a running cache (the
path a real eval takes when sequences end at their EOS). Comparisons cover each problem's budget.

Any divergence before 16 tokens fails (positions, masks, cache merge). Later divergences in (c) and (d) are
reported, and in (b) after 64 tokens, as bf16 batching noise. At each first divergence of a greedy comparison the
report gives both runs' top-2 logit margin at that token (a near tie, see `is_near_tie`, means a bf16 rounding
difference can flip the argmax: noise; a large margin means the runs computed different things: a bug) and how the
row entered its batch (with the first rows, or admitted mid-run into a running cache, with that cache's length).
Writes a JSON report (rewritten after each section) and exits non-zero on failure.

    python projects/inline_calc/gpu_selfcheck.py --out /tmp/gpucheck.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

from continuous_batching import Job, run_continuous, sample_seed
from graft_common import BASE_MODEL, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, build_eval_records
from run_state import write_json_atomic

PROJECT_DIR = Path(__file__).resolve().parent
EARLY_BUG = 16  # divergence before this many tokens: likely a positions/mask/cache bug, never bf16 noise
STRICT_PREFIX = 64  # (b): no divergence allowed within this many tokens
GREEDY_BUDGET_FRACTIONS = (1.0, 0.6, 0.85, 0.7, 0.95, 0.75)  # per problem, in record order
SAMPLED_BUDGET_FRACTIONS = (1.0, 0.6, 0.8)
NEAR_TIE_LOGIT = 0.1  # top-2 logit margin up to which a flipped argmax is plausible bf16 noise


# =============================================================================
# Comparison and report logic (torch-free, unit-tested with fake token sequences)
# =============================================================================


def first_divergence(a: Sequence[int], b: Sequence[int]) -> Optional[int]:
    """Index of the first differing token, the shorter length if one sequence stops earlier, or None if equal."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def bf16_ulp(x: float) -> float:
    """Spacing of bfloat16 numbers (8 significant bits) around `x`: the logits' own rounding step."""
    x = abs(x)
    return 2.0 ** (math.floor(math.log2(x)) - 7) if x > 0 else 0.0


def is_near_tie(top: float, margin: float) -> bool:
    """A top-2 margin a bf16 rounding difference can close: up to NEAR_TIE_LOGIT, or two bf16 steps at the top
    logit (bf16 logits near 20 are multiples of 0.125, so a one-step gap is still a tie)."""
    return margin <= max(NEAR_TIE_LOGIT, 2 * bf16_ulp(top))


def margin_at(details: Optional[Mapping[Hashable, Mapping[str, Any]]], key: Hashable,
              idx: int) -> Optional[Dict[str, Any]]:
    """{"top", "margin", "near_tie"} of a run's logits at token `idx`, if it recorded margins (`details[key]
    ["margins"]`, one [top logit, top1 - top2] per generated token)."""
    margins = (details or {}).get(key, {}).get("margins")
    if not margins or idx >= len(margins):
        return None
    top, margin = margins[idx]
    return {"top": round(float(top), 4), "margin": round(float(margin), 4),
            "near_tie": is_near_tie(float(top), float(margin))}


def tie_verdict(ma: Optional[Mapping[str, Any]], mb: Optional[Mapping[str, Any]]) -> str:
    """near_tie: every recorded margin at the divergence is a near tie (bf16 noise); large_margin: one is not (a
    real difference in what the runs computed); unknown: no margins recorded."""
    known = [m for m in (ma, mb) if m is not None]
    if not known:
        return "unknown"
    return "near_tie" if all(m["near_tie"] for m in known) else "large_margin"


def describe_admission(info: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not info or "admitted" not in info:
        return None
    if info["admitted"] == "mid_run":
        return f"admitted mid-run (cache {info.get('cache_len')} cols, {info.get('running_rows')} rows running)"
    return {"start": "admitted with the first rows"}.get(info["admitted"], str(info["admitted"]))


def classify(idx: Optional[int]) -> str:
    if idx is None:
        return "identical"
    if idx < EARLY_BUG:
        return "early_likely_bug"
    if idx < STRICT_PREFIX:
        return "within_64"
    return "late_bf16_noise"


def compare_runs(
    name: str,
    a: Mapping[Hashable, Sequence[int]],
    b: Mapping[Hashable, Sequence[int]],
    *,
    fail_before: int,
    prompt_tokens: Optional[Mapping[Hashable, int]] = None,
    details_a: Optional[Mapping[Hashable, Mapping[str, Any]]] = None,
    details_b: Optional[Mapping[Hashable, Mapping[str, Any]]] = None,
    labels: Tuple[str, str] = ("a", "b"),
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Per-problem first divergence of `b` from `a` (same keys). A divergence before `fail_before` fails, one before
    EARLY_BUG is labelled a likely bug (unless both runs' margins say near tie), one before STRICT_PREFIX (but
    allowed) warns, later ones are only reported. With `prompt_tokens`, each problem's prompt length is recorded and
    named in its messages (does a shorter prompt, i.e. a more left-padded row, diverge?). With `details_a`/`details_b`
    (per key: "margins" as recorded by the runs, and "admitted"/"cache_len"/"running_rows"), each divergence records
    both runs' top-2 margin at that token, the tie verdict and how each row was admitted, also in its message."""
    failures: List[str] = []
    warnings: List[str] = []
    per: Dict[str, Any] = {}
    if set(a) != set(b):
        failures.append(f"{name}: problem sets differ ({sorted(map(str, set(a) ^ set(b)))})")
    for key in sorted(set(a) & set(b), key=str):
        idx = first_divergence(a[key], b[key])
        cls = classify(idx)
        per[str(key)] = {"first_divergence": "identical" if idx is None else idx, "class": cls,
                         "len_a": len(a[key]), "len_b": len(b[key])}
        prompt = ""
        if prompt_tokens is not None and key in prompt_tokens:
            per[str(key)]["prompt_tokens"] = prompt_tokens[key]
            prompt = f" (prompt {prompt_tokens[key]} tokens)"
        for label, details in zip(labels, (details_a, details_b), strict=True):
            adm = describe_admission((details or {}).get(key))
            if adm is not None:
                per[str(key)][f"admission_{label}"] = adm
        if idx is None:
            continue
        ma, mb = margin_at(details_a, key, idx), margin_at(details_b, key, idx)
        verdict = tie_verdict(ma, mb)
        per[str(key)].update({f"margin_{labels[0]}": ma, f"margin_{labels[1]}": mb, "tie_verdict": verdict})
        extra = ""
        if verdict != "unknown":
            shown = ", ".join(f"{lab} {m['margin']:.3f}" if m else f"{lab} n/a" for lab, m in zip(labels, (ma, mb)))
            extra += f"; top-2 margins {shown} ({verdict})"
        adm_b = per[str(key)].get(f"admission_{labels[1]}")
        if adm_b:
            extra += f"; {labels[1]} row {adm_b}"
        if idx < EARLY_BUG:
            cause = ("a near tie: consistent with bf16 noise, check the margins" if verdict == "near_tie"
                     else "likely a positions/mask bug")
            failures.append(f"{name}: {key}{prompt} diverges at token {idx} (< {EARLY_BUG}): {cause}{extra}")
        elif idx < fail_before:
            failures.append(f"{name}: {key}{prompt} diverges at token {idx} (< {fail_before}){extra}")
        elif idx < STRICT_PREFIX:
            warnings.append(f"{name}: {key}{prompt} diverges at token {idx} (< {STRICT_PREFIX}){extra}")
    divs = [v["first_divergence"] for v in per.values() if v["first_divergence"] != "identical"]
    summary = {"problems": len(per), "identical": len(per) - len(divs),
               "min_divergence": min(divs) if divs else None, "per_problem": per}
    return summary, failures, warnings


def compare_injections(
    name: str, a: Mapping[Hashable, Mapping[str, Any]], b: Mapping[Hashable, Mapping[str, Any]]
) -> Tuple[Dict[str, Any], List[str]]:
    """Calculator injections must be identical over the tokens both runs share (before their first divergence)."""
    failures: List[str] = []
    per: Dict[str, Any] = {}
    for key in sorted(set(a) & set(b), key=str):
        ra, rb = a[key], b[key]
        idx = first_divergence(ra["token_ids"], rb["token_ids"])
        limit = math.inf if idx is None else idx

        def before(rec: Mapping[str, Any]) -> List[Tuple[Tuple[int, int], str]]:
            return [(tuple(s), t) for s, t in zip(rec["injected_token_spans"], rec["injected_text"]) if s[1] <= limit]

        same = before(ra) == before(rb)
        per[str(key)] = {"calc_fires_a": ra["calc_fires"], "calc_fires_b": rb["calc_fires"],
                         "spans_compared": len(before(ra)), "spans_identical": same}
        if not same:
            failures.append(f"{name}: {key} injected spans differ before the first divergence ({idx})")
    return per, failures


class BudgetBackend:
    """Wraps a row backend so each job stops at its own token budget: at that token the scheduler sees `stop_id`
    (an EOS) instead, so rows end at staggered steps. The record gets `token_ids` (every token the model or
    calculator produced, the EOS included when it was real), `stopped_by` ("eos", "budget" or "limit"), `admission`
    (with the first rows, or mid-run into a running cache of `cache_len` columns) and, when the inner backend
    records them, `margins` (top logit and top-2 margin per token)."""

    def __init__(self, inner: Any, budgets: Mapping[Hashable, int], eos_ids: Sequence[int]) -> None:
        self.inner = inner
        self.budgets = dict(budgets)
        self.eos = set(eos_ids)
        self.stop_id = min(self.eos)
        self.rows: List[List[Any]] = []  # [job key, tokens so far, stopped by budget]
        self.admission: Dict[Hashable, Dict[str, Any]] = {}

    def admit(self, jobs: Sequence[Job]) -> List[int]:
        mask = getattr(self.inner, "mask", None)
        for j in jobs:
            self.admission[j.key] = (
                {"admitted": "mid_run", "running_rows": len(self.rows),
                 "cache_len": int(mask.shape[1]) if mask is not None else None}
                if self.rows else {"admitted": "start", "running_rows": 0, "cache_len": 0})
        tokens = self.inner.admit(jobs)
        self.rows += [[j.key, 0, False] for j in jobs]
        return self._apply(range(len(self.rows) - len(jobs), len(self.rows)), tokens)

    def step(self) -> List[int]:
        return self._apply(range(len(self.rows)), self.inner.step())

    def _apply(self, rows: Sequence[int], tokens: Sequence[int]) -> List[int]:
        out: List[int] = []
        for r, tok in zip(rows, tokens, strict=True):
            st = self.rows[r]
            st[1] += 1
            if tok not in self.eos and st[1] >= self.budgets.get(st[0], math.inf):
                st[2] = True
                tok = self.stop_id
            out.append(tok)
        return out

    def finish(self, row: int, ended_by_eos: bool) -> Dict[str, Any]:
        forced = self.rows[row][2]
        ids = list(self.inner.ids[row])
        margins = getattr(self.inner, "margins", None)
        rec = self.inner.finish(row, ended_by_eos and not forced)
        rec["token_ids"] = ids
        rec["admission"] = self.admission.get(self.rows[row][0])
        if margins is not None:
            rec["margins"] = list(margins[row])
        rec["stopped_by"] = "budget" if forced else ("eos" if ended_by_eos else "limit")
        return rec

    def evict(self, keep: Sequence[int]) -> None:
        self.rows = [self.rows[i] for i in keep]
        self.inner.evict(keep)

    def status(self) -> str:
        return self.inner.status()


def run_details(recs: Mapping[Hashable, Mapping[str, Any]]) -> Dict[Hashable, Dict[str, Any]]:
    """Per job: its recorded margins (if any) and how it was admitted, for `compare_runs`."""
    return {k: {"margins": r.get("margins"), **(r.get("admission") or {})} for k, r in recs.items()}


def budgets_for(keys: Sequence[Hashable], max_new_tokens: int, fractions: Sequence[float]) -> Dict[Hashable, int]:
    return {k: max(STRICT_PREFIX, int(max_new_tokens * fractions[i % len(fractions)])) for i, k in enumerate(keys)}


def run_jobs(backend: Any, jobs: Sequence[Job], *, slots: int, eos_ids: Sequence[int], max_new_tokens: int,
             budgets: Mapping[Hashable, int]) -> Tuple[Dict[Hashable, Dict[str, Any]], float]:
    """All jobs through run_continuous with per-job budgets; (records by key, wall seconds)."""
    out: Dict[Hashable, Dict[str, Any]] = {}
    wrapped = BudgetBackend(backend, budgets, eos_ids)
    t0 = time.perf_counter()
    run_continuous(jobs, wrapped, slots=slots, eos_ids=eos_ids, max_new_tokens=max_new_tokens,
                   on_result=lambda j, r: out.__setitem__(j.key, r), refill_min=1, heartbeat_sec=30.0)
    return out, time.perf_counter() - t0


# =============================================================================
# GPU part
# =============================================================================


def run_unittest(timeout_s: float = 900.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "test_continuous_batching_torch.py"], cwd=str(PROJECT_DIR),
                          capture_output=True, text=True, timeout=timeout_s)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-25:]
    return {"returncode": proc.returncode, "skipped": any("skipped" in line for line in tail[-3:]),
            "seconds": round(time.perf_counter() - t0, 1), "output_tail": tail}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="JSON report (rewritten after every section)")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=768, help="greedy budget (longest problem)")
    ap.add_argument("--sample-max-new-tokens", type=int, default=384, help="sampled-check budget")
    args = ap.parse_args(argv)
    if min(args.max_new_tokens, args.sample_max_new_tokens) < 2 * STRICT_PREFIX:
        ap.error(f"token budgets must be >= {2 * STRICT_PREFIX}")

    report: Dict[str, Any] = {"passed": None, "failures": [], "warnings": [], "model": args.model,
                              "max_new_tokens": args.max_new_tokens,
                              "sample_max_new_tokens": args.sample_max_new_tokens, "started_unix": time.time()}

    def save() -> None:
        write_json_atomic(args.out, report)

    def section(name: str, fn: Callable[[], Tuple[Dict[str, Any], List[str], List[str]]]) -> None:
        print(f"[selfcheck] {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            body, fails, warns = fn()
        except Exception:  # noqa: BLE001 - recorded as a failure; later sections still run
            body, fails, warns = {"error": traceback.format_exc()}, [f"{name}: raised (see report)"], []
        body["seconds"] = round(time.perf_counter() - t0, 1)
        report[name] = body
        report["failures"] += fails
        report["warnings"] += warns
        save()
        print(f"[selfcheck] {name}: {len(fails)} failures, {len(warns)} warnings ({body['seconds']}s)", flush=True)
        for line in fails + warns:
            print(f"  {line}", flush=True)

    save()
    try:
        _checks(args, report, save, section)
    except Exception:  # noqa: BLE001 - e.g. the model failed to load: still leave a report saying why
        report["error"] = traceback.format_exc()
        report["failures"].append("selfcheck raised before finishing (see `error`)")
        print(report["error"], flush=True)

    report["passed"] = not report["failures"]
    report["finished_unix"] = time.time()
    save()
    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"[selfcheck] {verdict}: {len(report['failures'])} failures, {len(report['warnings'])} warnings -> {args.out}",
          flush=True)
    return 0 if report["passed"] else 1


def _checks(args: argparse.Namespace, report: Dict[str, Any], save: Callable[[], None],
            section: Callable[..., None]) -> None:
    section("unittest", lambda: (lambda r: (r, [] if r["returncode"] == 0 and not r["skipped"] else
                                            [f"unittest: exit {r['returncode']} skipped={r['skipped']}"], []))(
        run_unittest()))

    import torch  # noqa: PLC0415 - GPU part only (the comparison logic above is torch-free)
    import transformers  # noqa: PLC0415

    import eval_inline_calc as ev  # noqa: PLC0415

    class GreedyRowBackend(ev.HFRowBackend):
        """HFRowBackend with argmax instead of sampling (same prefill, cache merge/evict and calculator path), which
        records each row's [top logit, top-2 margin] per token in `margins` (aligned with `ids`)."""

        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self.margins: List[List[List[float]]] = []
            self._last: List[List[float]] = []

        def _choose(self, logits: "torch.Tensor", *a: Any) -> List[int]:
            top2 = logits.float().topk(2, dim=-1).values.tolist()
            self._last = [[t1, t1 - t2] for t1, t2 in top2]
            return super()._choose(logits, *a)

        def admit(self, jobs: Sequence[Job]) -> List[int]:
            tokens = super().admit(jobs)
            self.margins += [[m] for m in self._last]
            return tokens

        def step(self) -> List[int]:
            tokens = super().step()
            for row, m in zip(self.margins, self._last, strict=True):
                row.append(m)
            return tokens

        def evict(self, keep: Sequence[int]) -> None:
            super().evict(keep)
            self.margins = [self.margins[i] for i in keep]

        def _sample(self, logits: "torch.Tensor", gens: Sequence["torch.Generator"]) -> List[int]:
            return logits.argmax(-1).tolist()

    class MarginRecorder(transformers.LogitsProcessor):
        """Records [top logit, top-2 margin] of each step of a batch-1 `generate`, leaving the scores unchanged."""

        def __init__(self) -> None:
            self.margins: List[List[float]] = []

        def __call__(self, input_ids: "torch.Tensor", scores: "torch.Tensor") -> "torch.Tensor":
            t1, t2 = scores[0].float().topk(2).values.tolist()
            self.margins.append([t1, t1 - t2])
            return scores

    t_load = time.perf_counter()
    model, tok, device = ev.load_model_and_tokenizer(args.model, BASE_MODEL)
    eq_ids = ev.build_eq_token_set(tok)
    eos_ids = ev.eos_token_ids(tok, model)
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", None)
    report["env"] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "dtype": str(next(model.parameters()).dtype),
        "attn_implementation": getattr(cfg, "_attn_implementation", None),
        "text_attn_implementation": getattr(text_cfg, "_attn_implementation", None) if text_cfg else None,
        "model_class": type(model).__name__,
        "eos_ids": eos_ids,
        "load_seconds": round(time.perf_counter() - t_load, 1),
    }
    save()
    print(f"[selfcheck] env {json.dumps(report['env'])}", flush=True)

    records = build_eval_records(split="test", per_tier=2)  # first 2 per tier, in tier order
    prompt_tokens = {r["id"]: len(tok(ev.render_generation_prompt(tok, r["prompt"]), add_special_tokens=False)
                                  ["input_ids"]) for r in records}
    report["problems"] = [{"id": r["id"], "tier": r["tier"], "subtype": r.get("subtype", ""),
                           "prompt_tokens": prompt_tokens[r["id"]]} for r in records]
    keys = [r["id"] for r in records]
    greedy_budgets = budgets_for(keys, args.max_new_tokens, GREEDY_BUDGET_FRACTIONS)
    report["greedy_budgets"] = greedy_budgets
    by_id = {r["id"]: r for r in records}
    perf: Dict[str, Any] = {}
    report["perf"] = perf

    def peak_reset() -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def peak_gb() -> Optional[float]:
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None

    def backend_run(cls: Any, calc: str, jobs: Sequence[Job], slots: int, max_new: int,
                    budgets: Mapping[Hashable, int], label: str) -> Dict[Hashable, Dict[str, Any]]:
        backend = cls(model, tok, calc=calc, eq_ids=eq_ids, gate=None, temperature=DEFAULT_TEMPERATURE,
                      top_p=DEFAULT_TOP_P, top_k=DEFAULT_TOP_K, device=device)
        peak_reset()
        try:
            with torch.no_grad():
                recs, secs = run_jobs(backend, jobs, slots=slots, eos_ids=eos_ids, max_new_tokens=max_new,
                                      budgets=budgets)
        finally:
            backend.close()
        n_tok = sum(len(r["token_ids"]) for r in recs.values())
        perf[label] = {"tokens": n_tok, "seconds": round(secs, 1), "tok_per_s": round(n_tok / max(secs, 1e-9), 1),
                       "peak_mem_gb": peak_gb(), "slots": slots}
        print(f"[selfcheck] {label}: {perf[label]}", flush=True)
        return recs

    def greedy_jobs(subset: Sequence[str]) -> List[Job]:
        return [Job(pid, by_id[pid]["prompt"], 0) for pid in subset]

    # (b) greedy, calculator off: stock generate (batch 1) vs our backend at 6 and 2 slots.
    def greedy_off() -> Tuple[Dict[str, Any], List[str], List[str]]:
        from transformers import GenerationConfig  # noqa: PLC0415

        gc = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens, eos_token_id=eos_ids,
                              pad_token_id=tok.pad_token_id)
        ref: Dict[str, List[int]] = {}
        ref_details: Dict[str, Dict[str, Any]] = {}
        ref_info: Dict[str, Any] = {}
        peak_reset()
        t0 = time.perf_counter()
        for pid in keys:
            enc = tok([ev.render_generation_prompt(tok, by_id[pid]["prompt"])], return_tensors="pt",
                      add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            t1 = time.perf_counter()
            recorder = MarginRecorder()
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=enc["attention_mask"].to(device),
                                     generation_config=gc,
                                     logits_processor=transformers.LogitsProcessorList([recorder]))
            ref_details[pid] = {"margins": recorder.margins, "admitted": "reference (stock generate, batch 1)"}
            new = out[0, ids.shape[1]:].tolist()
            ref_info[pid] = {"prompt_tokens": ids.shape[1], "gen_tokens": len(new),
                             "ended_by_eos": bool(new) and new[-1] in eos_ids,
                             "seconds": round(time.perf_counter() - t1, 1)}
            ref[pid] = new[: greedy_budgets[pid]]
            print(f"[selfcheck] reference {pid}: {ref_info[pid]}", flush=True)
        secs = time.perf_counter() - t0
        n_tok = sum(v["gen_tokens"] for v in ref_info.values())
        perf["reference_generate_bs1"] = {"tokens": n_tok, "seconds": round(secs, 1),
                                          "tok_per_s": round(n_tok / max(secs, 1e-9), 1), "peak_mem_gb": peak_gb()}
        jobs = greedy_jobs(keys)
        s6 = backend_run(GreedyRowBackend, "off", jobs, 6, args.max_new_tokens, greedy_budgets, "greedy_off_slots6")
        s2 = backend_run(GreedyRowBackend, "off", jobs, 2, args.max_new_tokens, greedy_budgets, "greedy_off_slots2")
        ids6 = {k: r["token_ids"] for k, r in s6.items()}
        ids2 = {k: r["token_ids"] for k, r in s2.items()}
        det6, det2 = run_details(s6), run_details(s2)
        body: Dict[str, Any] = {"reference": ref_info,
                                "stopped_by": {k: [s6[k]["stopped_by"], s2[k]["stopped_by"]] for k in keys}}
        fails: List[str] = []
        warns: List[str] = []
        for name, a, b, da, db, labels in (
                ("slots6_vs_reference", ref, ids6, ref_details, det6, ("reference", "slots6")),
                ("slots2_vs_reference", ref, ids2, ref_details, det2, ("reference", "slots2")),
                ("slots2_vs_slots6", ids6, ids2, det6, det2, ("slots6", "slots2"))):
            summary, f, w = compare_runs(f"greedy_off {name}", a, b, fail_before=STRICT_PREFIX,
                                         prompt_tokens=prompt_tokens, details_a=da, details_b=db, labels=labels)
            body[name] = summary
            fails += f
            warns += w
        return body, fails, warns

    # (c) greedy, calculator on: our backend alone (slots=1) vs batched with refills (slots=3).
    def greedy_on() -> Tuple[Dict[str, Any], List[str], List[str]]:
        jobs = greedy_jobs(keys)
        s1 = backend_run(GreedyRowBackend, "on", jobs, 1, args.max_new_tokens, greedy_budgets, "greedy_on_slots1")
        s3 = backend_run(GreedyRowBackend, "on", jobs, 3, args.max_new_tokens, greedy_budgets, "greedy_on_slots3")
        summary, fails, warns = compare_runs("greedy_on slots3_vs_slots1", {k: r["token_ids"] for k, r in s1.items()},
                                             {k: r["token_ids"] for k, r in s3.items()}, fail_before=EARLY_BUG,
                                             prompt_tokens=prompt_tokens, details_a=run_details(s1),
                                             details_b=run_details(s3), labels=("slots1", "slots3"))
        inj, inj_fails = compare_injections("greedy_on slots3_vs_slots1", s1, s3)
        if not any(r["calc_fires"] for r in s1.values()):
            warns.append("greedy_on: the calculator never fired (injection parity untested)")
        return {"slots3_vs_slots1": summary, "injections": inj}, fails + inj_fails, warns

    # (d) sampled (eval settings, seed 0): slots=1 vs slots=3, per-problem generators.
    def sampled() -> Tuple[Dict[str, Any], List[str], List[str]]:
        subset = [next(r["id"] for r in records if r["tier"] == t) for t in dict.fromkeys(r["tier"] for r in records)]
        subset = subset[:3]
        budgets = budgets_for(subset, args.sample_max_new_tokens, SAMPLED_BUDGET_FRACTIONS)
        jobs = [Job(pid, by_id[pid]["prompt"], sample_seed(0, pid)) for pid in subset]
        s1 = backend_run(ev.HFRowBackend, "off", jobs, 1, args.sample_max_new_tokens, budgets, "sampled_slots1")
        s3 = backend_run(ev.HFRowBackend, "off", jobs, 3, args.sample_max_new_tokens, budgets, "sampled_slots3")
        summary, fails, warns = compare_runs("sampled slots3_vs_slots1", {k: r["token_ids"] for k, r in s1.items()},
                                             {k: r["token_ids"] for k, r in s3.items()}, fail_before=EARLY_BUG,
                                             prompt_tokens=prompt_tokens, details_a=run_details(s1),
                                             details_b=run_details(s3), labels=("slots1", "slots3"))
        return {"slots3_vs_slots1": summary, "budgets": budgets,
                "sampling": {"temperature": DEFAULT_TEMPERATURE, "top_p": DEFAULT_TOP_P, "top_k": DEFAULT_TOP_K,
                             "seed": 0}}, fails, warns

    section("greedy_off", greedy_off)
    section("greedy_on", greedy_on)
    section("sampled", sampled)


if __name__ == "__main__":
    raise SystemExit(main())
