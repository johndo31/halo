"""One-command evaluator and rollout generator for the inline calculator graft.

The "graft" is not a set of weights: it is `calc_coprocessor.py`, a safe Python AST calculator. While
the model is thinking, and also in its visible text after `</think>` (but never inside `<answer>...</answer>`,
code fences or an open JSON object; see `graft_common.calc_zone_allows`), every time its text ends in `=`
after an expression the calculator can evaluate, the result (rounded to 7 significant digits unless short
and exact) is injected as the next tokens (`<expr> = <result>`), and the model continues from there.

Evaluation (the `finetune.eval_command`):

    python projects/inline_calc/eval_inline_calc.py --model <hub id or merged checkpoint dir> --calc on

- Generates the held-out test split in-process from `geo_bench` (no data file; `--per-tier 50` gives
  150 problems: stackup, trig3d, assembly).
- Samples with Qwen's thinking settings (temperature 0.6, top_p 0.95, top_k 20), once per seed
  (default seeds 0 1 2), with a generous budget (`--max-new-tokens 16384`) and reports how often that
  budget was hit, so the cap is visible instead of silently deciding the score.
- Four arms via flags: base or trained model (`--model`) x calculator off or on (`--calc off|on`).
  `--calc gate` adds an optional learned probe on top of the deterministic trigger (experimental).
- The trained model is loaded as a merged full checkpoint (made with Halo's
  scripts/after_training/merge_peft_adapters.py); no adapters are applied here.

Rollouts for offline GRPO: `--dump-offline-grpo out.jsonl --split train --num-generations 8`.

Dependencies: the public Halo image (torch, transformers). The torch-free parts live in
graft_common.py, gate_calibration.py, geo_bench.py, calc_reward.py, calc_coprocessor.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from calc_coprocessor import extract_and_eval_expr
from calc_reward import completion_message, score_completion
from eval_loop import EVAL_PROTOCOL, records_digest, run_eval, run_rollouts
from graft_common import (
    BASE_MODEL,
    DEFAULT_PER_TIER,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    build_completion_loss_mask,
    build_eval_records,
    calc_zone_allows,
    clamp_token_spans,
)

THINK_CLOSE = "</think>"


# =============================================================================
# Model loading
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(model_id: str, tokenizer_id: str) -> Tuple[Any, Any, torch.device]:
    """Load a full (merged) checkpoint with the class Halo trains it as, and fail on missing weights."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    attn_impl = "sdpa"
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401

            attn_impl = "flash_attention_2"
        except Exception:
            attn_impl = "sdpa"

    config = AutoConfig.from_pretrained(model_id)
    archs = list(getattr(config, "architectures", None) or [])
    # Qwen3.5 checkpoints (model_type qwen3_5) are multimodal wrappers; Halo trains and merges them through
    # AutoModelForImageTextToText, so their text weights live under model.language_model.*.
    multimodal = any("ConditionalGeneration" in a for a in archs)
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model, info = cls.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation=attn_impl,
        device_map="cuda" if device.type == "cuda" else None,
        output_loading_info=True,
    )
    missing = [k for k in info.get("missing_keys", []) if "visual" not in k and "vision" not in k]
    if missing:
        raise RuntimeError(
            f"{model_id}: {len(missing)} text weights were not found in the checkpoint (e.g. {missing[:5]}). "
            f"Merge LoRA adapters with scripts/after_training/merge_peft_adapters.py before evaluating."
        )
    model.eval()
    if device.type != "cuda":
        model.to(device)
    return model, tokenizer, device


def render_generation_prompt(tokenizer: Any, prompt_text: str) -> str:
    """The chat template's generation prompt (thinking on). For MiMo this ends in `<|im_start|>assistant\\n`
    and the model itself opens `<think>`."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def build_eq_token_set(tokenizer: Any) -> Set[int]:
    """Token ids whose text ends with `=` (optionally followed by spaces): the only ones that can end an
    expression the coprocessor should answer."""
    eq_ids: Set[int] = set()
    for tid in range(len(tokenizer)):
        piece = tokenizer.decode([tid])
        if piece.rstrip(" ").endswith("="):
            eq_ids.add(tid)
    return eq_ids


def eos_token_ids(tokenizer: Any, model: Any) -> List[int]:
    ids: Set[int] = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for src in (gen_eos, tokenizer.eos_token_id):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return sorted(ids)


# =============================================================================
# Optional learned gate (experimental; the default trigger is deterministic)
# =============================================================================


class GateProbe(torch.nn.Module):
    """Linear probe on the final hidden state AT the `=` token (standardized features)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, 1, dtype=torch.float32)
        self.register_buffer("mu", torch.zeros(hidden_size))
        self.register_buffer("sd", torch.ones(hidden_size))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj((h.float() - self.mu) / self.sd).squeeze(-1)


def find_final_norm(model: Any) -> torch.nn.Module:
    """The text decoder's final norm, whose output is `hidden_states[-1]`."""
    candidates: List[Any] = []
    if hasattr(model, "get_decoder"):
        try:
            candidates.append(model.get_decoder())
        except Exception:
            pass
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates += [getattr(inner, "language_model", None), inner]
    for dec in candidates:
        norm = getattr(dec, "norm", None) if dec is not None else None
        if isinstance(norm, torch.nn.Module):
            return norm
    raise RuntimeError("Could not locate the decoder's final norm for the gate hook.")


@torch.no_grad()
def _hidden_at_last_token(model: Any, tokenizer: Any, texts: Sequence[str], device: torch.device) -> torch.Tensor:
    out: List[torch.Tensor] = []
    for i in range(0, len(texts), 16):
        enc = tokenizer(list(texts[i : i + 16]), return_tensors="pt", padding=True, add_special_tokens=False)
        res = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            output_hidden_states=True,
            use_cache=False,
        )
        out.append(res.hidden_states[-1][:, -1, :].float().cpu())  # left padding: the last column is the "="
    return torch.cat(out, dim=0)


def fit_gate_probe(model: Any, tokenizer: Any, device: torch.device) -> Tuple[GateProbe, Dict[str, Any]]:
    """Fit the probe on procedurally generated positives/negatives; report held-out metrics (split by problem)."""
    from gate_calibration import build_gate_calibration

    fit_items, ho_items = build_gate_calibration()

    def feats(items):
        texts = [render_generation_prompt(tokenizer, it.prompt) + it.text for it in items]
        labels = torch.tensor([float(it.label) for it in items])
        return _hidden_at_last_token(model, tokenizer, texts, device), labels

    X, y = feats(fit_items)
    Xh, yh = feats(ho_items)
    probe = GateProbe(X.shape[1])
    probe.mu.copy_(X.mean(0))
    probe.sd.copy_(X.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(X), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (probe(Xh) > 0).float()
    parseable = torch.tensor([bool(it.parses) for it in ho_items])
    neg = yh == 0
    metrics = {
        "fit_items": len(fit_items),
        "heldout_items": len(ho_items),
        "heldout_accuracy": round(float((pred == yh).float().mean()), 4),
        "heldout_tpr": round(float(pred[yh == 1].mean()), 4),
        "heldout_fpr": round(float(pred[neg].mean()), 4),
        "heldout_fpr_parseable_negatives": (
            round(float(pred[neg & parseable].mean()), 4) if bool((neg & parseable).any()) else None
        ),
    }
    return probe.to(device).eval(), metrics


# =============================================================================
# Generation with the inline coprocessor (one code path for every arm)
# =============================================================================


class CoprocessorLogitsProcessor:
    """Forces the coprocessor's result tokens after an `=` where `graft_common.calc_zone_allows` permits it
    (the thinking and the visible text after `</think>`, never inside `<answer>`, code fences or open JSON).

    `model.generate` calls this after each forward pass with the ids so far; the last id is the token just
    sampled. When that token ends the text in `=` and the calculator evaluates the expression before it,
    the result tokens are queued and forced one per step. `calc="off"` never fires (same code path).
    With a gate, the probe reads the hidden state of that `=` token itself, captured by a hook on the
    final norm during the same forward pass (the pass whose input was the `=` token).
    """

    def __init__(
        self,
        tokenizer: Any,
        batch_size: int,
        prompt_len: int,
        calc: str,
        eq_ids: Set[int],
        eos_ids: Sequence[int],
        think_close_id: Optional[int],
        gate: Optional[GateProbe] = None,
        hidden: Optional[Dict[str, torch.Tensor]] = None,
        max_new_tokens: int = 0,
        heartbeat_sec: float = 60.0,
    ) -> None:
        self.max_new_tokens = max_new_tokens
        self.heartbeat_sec = heartbeat_sec
        self._t0 = self._last_beat = time.monotonic()
        self.tok = tokenizer
        self.prompt_len = prompt_len
        self.calc = calc
        self.eq_ids = eq_ids
        self.eos_ids = set(eos_ids)
        self.think_close_id = think_close_id
        self.gate = gate
        self.hidden = hidden
        self.queue: List[Deque[int]] = [deque() for _ in range(batch_size)]
        self.done = [False] * batch_size
        self.fires = [0] * batch_size
        self.gate_rejects = [0] * batch_size
        self.spans: List[List[List[int]]] = [[] for _ in range(batch_size)]
        self.injected_text: List[List[str]] = [[] for _ in range(batch_size)]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = input_ids.shape[1] - self.prompt_len
        now = time.monotonic()
        if now - self._last_beat >= self.heartbeat_sec:
            # Liveness for the launcher's stall watchdog: one line per minute while a batch decodes.
            self._last_beat = now
            print(f"[gen] step {gen_len}/{self.max_new_tokens} batch {input_ids.shape[0]} "
                  f"calc_fires {sum(self.fires)} {now - self._t0:.0f}s", flush=True)
        if gen_len <= 0 or self.calc == "off":
            return scores
        for b in range(input_ids.shape[0]):
            if self.done[b]:
                continue
            last = int(input_ids[b, -1])
            if last in self.eos_ids:
                self.done[b] = True
                continue
            if self.queue[b]:
                self._force(scores, b, self.queue[b].popleft())
                continue
            if last not in self.eq_ids:
                continue
            text = self.tok.decode(input_ids[b, self.prompt_len :].tolist(), skip_special_tokens=False)
            if not calc_zone_allows(text):
                continue
            stripped = text.rstrip(" ")
            if not stripped.endswith("="):
                continue
            res = extract_and_eval_expr(stripped)
            if res is None:
                continue
            if self.gate is not None and self.hidden is not None and "last" in self.hidden:
                if float(self.gate(self.hidden["last"][b : b + 1]).item()) <= 0.0:
                    self.gate_rejects[b] += 1
                    continue
            inject = res[1] if text.endswith(" ") else f" {res[1]}"
            ids = self.tok.encode(inject, add_special_tokens=False)
            if not ids:
                continue
            self.spans[b].append([gen_len, gen_len + len(ids)])
            self.injected_text[b].append(inject)
            self.fires[b] += 1
            self.queue[b].extend(ids)
            self._force(scores, b, self.queue[b].popleft())
        return scores

    @staticmethod
    def _force(scores: torch.FloatTensor, b: int, tok: int) -> None:
        scores[b, :] = float("-inf")
        scores[b, tok] = 0.0


@torch.no_grad()
def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    calc: str,
    eq_ids: Set[int],
    eos_ids: Sequence[int],
    gate: Optional[GateProbe],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    from transformers import LogitsProcessorList

    rendered = [render_generation_prompt(tokenizer, p) for p in prompts]
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    prompt_len = input_ids.shape[1]
    think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
    think_close_id = think_close_id if isinstance(think_close_id, int) and think_close_id >= 0 else None

    hidden: Dict[str, torch.Tensor] = {}
    handle = None
    if gate is not None:

        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hidden["last"] = t[:, -1, :].float()

        handle = find_final_norm(model).register_forward_hook(_hook)

    proc = CoprocessorLogitsProcessor(
        tokenizer, len(prompts), prompt_len, calc, eq_ids, eos_ids, think_close_id, gate=gate, hidden=hidden,
        max_new_tokens=max_new_tokens,
    )
    try:
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=list(eos_ids),
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=LogitsProcessorList([proc]),
        )
    finally:
        if handle is not None:
            handle.remove()

    eos_set = set(eos_ids)
    results: List[Dict[str, Any]] = []
    for b in range(len(prompts)):
        ids = out[b, prompt_len:].tolist()
        finished = False
        for i, t in enumerate(ids):
            if t in eos_set:
                ids = ids[:i]
                finished = True
                break
        gen_len = len(ids)
        spans = clamp_token_spans(proc.spans[b], gen_len)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        injected = sum(e - s for s, e in spans)
        injected_char_spans = [
            [
                len(tokenizer.decode(ids[:s], skip_special_tokens=True)),
                len(tokenizer.decode(ids[:e], skip_special_tokens=True)),
            ]
            for s, e in spans
        ]
        think_tokens = ids.index(think_close_id) if think_close_id is not None and think_close_id in ids else gen_len
        results.append(
            {
                "text": text,
                "finished": finished,
                "gen_tokens": gen_len,
                "injected_tokens": injected,
                "sampled_tokens": gen_len - injected,
                "think_tokens": think_tokens,
                "calc_fires": proc.fires[b],
                "gate_rejects": proc.gate_rejects[b],
                "injected_token_spans": spans,
                "injected_char_spans": injected_char_spans,
                "injected_text": proc.injected_text[b],
            }
        )
    return results


# =============================================================================
# Main
# =============================================================================


def run_config(args: argparse.Namespace, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything that decides what a saved row means (not seeds, batch size or output paths)."""
    return {
        "protocol": EVAL_PROTOCOL,
        "mode": "rollouts" if args.dump_offline_grpo is not None else "eval",
        "model": args.model,
        "tokenizer": args.tokenizer,
        "calc": args.calc,
        "gate_probe": str(args.gate_probe) if args.gate_probe else None,
        "split": args.split,
        "per_tier": args.per_tier,
        "limit": args.limit,
        "problems": records_digest(records),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        **({"num_generations": args.num_generations, "seed": args.seeds[0]} if args.dump_offline_grpo else {}),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the inline calculator graft (and dump offline GRPO rollouts).")
    ap.add_argument("--model", default=BASE_MODEL, help="Hub id or local dir of a FULL (merged) checkpoint.")
    ap.add_argument("--tokenizer", default=BASE_MODEL, help="Tokenizer and chat template (the same for every arm).")
    ap.add_argument(
        "--calc",
        choices=("off", "on", "gate"),
        default="on",
        help="off: no injection; on: deterministic trigger (thinking and visible text, never inside <answer>, "
        "code fences or open JSON); gate: on + learned probe (experimental).",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Seeds to run (default 0 1 2).")
    ap.add_argument("--seed", type=int, default=None, help="Run a single seed (overrides --seeds).")
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--per-tier", type=int, default=DEFAULT_PER_TIER, help="Problems per tier (3 tiers).")
    ap.add_argument("--limit", type=int, default=None, help="Smoke test: keep the first N problems of each tier.")
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--batch-size", type=int, default=75, help="75 fits a B200 at 16k tokens; use ~25 on 80 GB GPUs.")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--gate-probe", type=Path, default=None, help="Saved probe (.pt) for --calc gate; fit if absent.")
    ap.add_argument("--save-gate-probe", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--out-preds",
        type=Path,
        default=None,
        help="Per-problem JSONL, appended and fsynced as each batch finishes; a rerun with the same config resumes.",
    )
    ap.add_argument(
        "--restart",
        action="store_true",
        help="Archive existing results (renamed *.stale-<time>) instead of resuming or refusing on a config change.",
    )
    ap.add_argument(
        "--dump-offline-grpo",
        type=Path,
        default=None,
        help="Write Halo offline GRPO rows (first seed only) instead of evaluating; resumable like --out-preds.",
    )
    ap.add_argument("--num-generations", type=int, default=8)
    args = ap.parse_args(argv)
    if args.temperature <= 0:
        ap.error("--temperature must be > 0: the seeds must sample different completions.")
    if args.seed is not None:
        args.seeds = [args.seed]

    t_start = time.perf_counter()
    records = build_eval_records(split=args.split, per_tier=args.per_tier, limit=args.limit)
    config = run_config(args, records)
    print(json.dumps({"config": config}), flush=True)
    model, tokenizer, device = load_model_and_tokenizer(args.model, args.tokenizer)
    eq_ids = build_eq_token_set(tokenizer)
    eos_ids = eos_token_ids(tokenizer, model)

    gate: Optional[GateProbe] = None
    gate_metrics: Dict[str, Any] = {}
    if args.calc == "gate":
        if args.gate_probe is not None and args.gate_probe.exists():
            ckpt = torch.load(args.gate_probe, map_location=device, weights_only=True)
            gate = GateProbe(int(ckpt["hidden_size"])).to(device)
            gate.load_state_dict(ckpt["state_dict"])
            gate.eval()
            gate_metrics = dict(ckpt.get("metrics", {}))
        else:
            gate, gate_metrics = fit_gate_probe(model, tokenizer, device)
            if args.save_gate_probe is not None:
                args.save_gate_probe.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"hidden_size": gate.proj.in_features, "state_dict": gate.state_dict(), "metrics": gate_metrics},
                    args.save_gate_probe,
                )
        print(json.dumps({"gate_probe": gate_metrics}, indent=2), flush=True)

    def generate(prompts: Sequence[str], batch_seed: int) -> List[Dict[str, Any]]:
        set_seed(batch_seed)
        return generate_batch(
            model,
            tokenizer,
            prompts,
            calc=args.calc,
            eq_ids=eq_ids,
            eos_ids=eos_ids,
            gate=gate,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            device=device,
        )

    if args.dump_offline_grpo is not None:
        return dump_offline_grpo(tokenizer, records, args, config, generate, t_start)

    result = run_eval(
        records,
        args.seeds,
        args.batch_size,
        generate,
        config,
        out_preds=args.out_preds,
        out_json=args.out_json,
        restart=args.restart,
        extra_result={"gate_probe": gate_metrics or None},
    )
    result["elapsed_sec_this_run"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed"}, indent=2), flush=True)
    return 0


def dump_offline_grpo(tokenizer: Any, records, args, config, generate, t_start: float) -> int:
    """Sample `--num-generations` rollouts per prompt (calculator as configured), score them with calc_reward,
    and append Halo offline GRPO rows with a per-token `completion_loss_mask` (0 on calculator-injected
    tokens, 1 on model-sampled tokens), resumably (see eval_loop.run_rollouts).

    Injected token spans and text also go to a sidecar file (`<out>.injected.jsonl`) and their share of all
    completion tokens is reported. Completions that hit the token limit inside the thinking are dropped:
    rendering them as a chat turn would invent a `</think>` the model never wrote.
    """

    def group_fn(rec, group):
        prompt_msgs = [{"role": "user", "content": rec["prompt"]}]
        completions: List[List[Dict[str, str]]] = []
        rewards: List[float] = []
        loss_masks: List[List[int]] = []
        side: List[Dict[str, Any]] = []
        stats = {"completions": 0, "passed": 0, "gen_tokens": 0, "injected_tokens": 0,
                 "dropped_unfinished": 0, "degenerate": 0}
        for g in group:
            msg = completion_message(g["text"]) if g["finished"] else None
            if msg is None:
                stats["dropped_unfinished"] += 1
                continue
            bd = score_completion(g["text"], rec["verifier_meta"])
            loss_mask = build_completion_loss_mask(tokenizer, prompt_msgs, msg, g["text"], g["injected_char_spans"])
            completions.append([msg])
            rewards.append(bd.total)
            loss_masks.append(loss_mask)
            side.append({k: g[k] for k in ("gen_tokens", "injected_tokens", "injected_token_spans", "injected_text")})
            stats["completions"] += 1
            stats["passed"] += int(bd.passed)
            stats["gen_tokens"] += g["gen_tokens"]
            stats["injected_tokens"] += g["injected_tokens"]
        if len(completions) < 2:
            return None, {}, stats
        stats["degenerate"] = int(len(set(rewards)) == 1)
        row = {"prompt": prompt_msgs, "completions": completions, "rewards": rewards,
               "completion_loss_mask": loss_masks}
        return row, {"completions": side}, stats

    summary = run_rollouts(
        records,
        args.num_generations,
        max(1, args.batch_size // args.num_generations),
        args.seeds[0],
        generate,
        group_fn,
        config,
        out_path=args.dump_offline_grpo,
        restart=args.restart,
    )
    summary["model"] = args.model
    summary["elapsed_sec_this_run"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit("rollout generation incomplete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
