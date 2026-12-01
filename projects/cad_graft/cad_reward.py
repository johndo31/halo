"""Halo GRPO verifiable reward function wrapping `cad_bench.verify_prediction()`.

Zero external dependencies (Python 3.12 stdlib only). Runs in <1 ms/rollout.

Reward components:
  1. Verifiable CAD correctness & parametric slider invariance (`cad_bench` shaped
     reward in `[0.0, 1.0]`, exact `1.0` only on full pass across all slider configs).
  2. Concise thinking bonus (`+0.0 .. +0.10`, awarded ONLY when `passed == True`,
     smoothly rewarding concise `<think>` traces without truncation risk).
  3. Recheck / self-doubt loop penalty (`-0.08` per recheck phrase after a `=` step
     inside `<think>`, capped at 3 hits, floored so total reward >= 0.0).

Supports:
  - Direct Python scoring (`score_completion`, `cad_reward_func` for TRL GRPO).
  - CLI conversion of pre-generated rollout groups into Halo Offline GRPO JSONL
    (`scripts/training/grpo/offline.py` format: `prompt`, `completions`, `rewards`).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from cad_bench import verify_prediction
from cad_coprocessor import extract_and_eval_expr

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_RECHECK_PHRASES_RE = re.compile(
    r"\b("
    r"wait\b|"
    r"double[\s-]?check|"
    r"re[\s-]?check|"
    r"recalculate|"
    r"let me verify|"
    r"let me check|"
    r"is that right|"
    r"hold on|"
    r"actually,\s*let|"
    r"let's verify|"
    r"let's check again"
    r")",
    re.IGNORECASE,
)


@dataclass
class RewardBreakdown:
    total: float
    verifier_reward: float
    passed: bool
    concise_bonus: float
    recheck_penalty: float
    think_chars: int
    recheck_count: int
    coprocessor_eq_count: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_think_block(text: str) -> str:
    """Return content inside `<think>...</think>`, or prefix before `</think>` if unclosed."""
    if not text:
        return ""
    m = _THINK_RE.search(text)
    if m:
        return m.group(1)
    if "</think>" in text:
        return text.split("</think>", 1)[0]
    if "<think>" in text:
        return text.split("<think>", 1)[1]
    return ""


def count_recheck_loops(think_text: str) -> int:
    """Count self-doubt / recheck phrases occurring after the first `=` inside `<think>`."""
    if not think_text or "=" not in think_text:
        return 0
    after_first_eq = think_text.split("=", 1)[1]
    return len(_RECHECK_PHRASES_RE.findall(after_first_eq))


def count_coprocessor_eqs(think_text: str) -> int:
    """Count valid inline `cad_coprocessor` expressions ending at `=` inside `<think>`."""
    if not think_text or "=" not in think_text:
        return 0
    hits = 0
    idx = think_text.find("=")
    while idx != -1:
        prefix = think_text[: idx + 1]
        if extract_and_eval_expr(prefix) is not None:
            hits += 1
        idx = think_text.find("=", idx + 1)
    return hits


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, Mapping):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, Mapping):
        return str(completion.get("content", ""))
    return str(completion)


def score_completion(
    completion: Any,
    verifier_meta: Mapping[str, Any],
    *,
    concise_bonus_max: float = 0.10,
    target_think_chars: int = 900,
    max_think_chars: int = 2600,
    recheck_penalty_per_hit: float = 0.08,
    max_recheck_hits: int = 3,
) -> RewardBreakdown:
    """Score a single completion in <1 ms with CAD correctness + conciseness shaping."""
    text = _completion_to_text(completion)
    vres = verify_prediction(text, verifier_meta)
    think = extract_think_block(text)
    think_chars = len(think)
    recheck_count = count_recheck_loops(think)
    eq_count = count_coprocessor_eqs(think)

    concise = 0.0
    if vres.passed and concise_bonus_max > 0.0:
        if think_chars <= target_think_chars:
            concise = concise_bonus_max
        elif think_chars < max_think_chars:
            frac = (max_think_chars - think_chars) / float(max(1, max_think_chars - target_think_chars))
            concise = concise_bonus_max * max(0.0, min(1.0, frac))

    penalty = recheck_penalty_per_hit * min(max_recheck_hits, recheck_count)
    total = max(0.0, vres.reward + concise - penalty)

    return RewardBreakdown(
        total=round(total, 6),
        verifier_reward=round(vres.reward, 6),
        passed=vres.passed,
        concise_bonus=round(concise, 6),
        recheck_penalty=round(penalty, 6),
        think_chars=think_chars,
        recheck_count=recheck_count,
        coprocessor_eq_count=eq_count,
        reason=vres.reason,
    )


def cad_reward_func(
    completions: Sequence[Any],
    verifier_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    **kwargs: Any,
) -> List[float]:
    """TRL-compatible GRPO reward function wrapping `score_completion`."""
    if verifier_meta is None:
        raise ValueError("cad_reward_func requires `verifier_meta` column from the dataset.")
    if len(completions) != len(verifier_meta):
        raise ValueError(
            f"Length mismatch: {len(completions)} completions vs {len(verifier_meta)} verifier_meta rows."
        )
    return [score_completion(c, meta).total for c, meta in zip(completions, verifier_meta)]


def score_offline_grpo_jsonl(
    rollouts_path: Path,
    out_path: Path,
    gold_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Score rollout groups and write Halo `scripts/training/grpo/offline.py` JSONL.

    Input JSONL rows:
      {"id": "...", "prompt": [{"role": "user", "content": "..."}],
       "completions": ["...", ...] | [[{"role": "assistant", "content": "..."}], ...],
       "verifier_meta": {...} (optional if --gold-jsonl is given)}

    Output JSONL rows (exact Halo Offline GRPO schema):
      {"prompt": [{"role": "user", "content": "..."}],
       "completions": [[{"role": "assistant", "content": "..."}], ...],
       "rewards": [float, ...]}
    """
    gold_by_id: Dict[str, Dict[str, Any]] = {}
    if gold_path is not None:
        with gold_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    gold_by_id[rec["id"]] = rec

    n_groups = 0
    n_non_degenerate = 0
    n_completions = 0
    n_passed = 0
    reward_sum = 0.0
    recheck_sum = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rollouts_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("verifier_meta")
            if meta is None:
                pid = row.get("id")
                if pid not in gold_by_id:
                    raise KeyError(f"Missing verifier_meta for rollout id={pid!r}")
                meta = gold_by_id[pid]["verifier_meta"]

            prompt = row["prompt"]
            if isinstance(prompt, str):
                prompt = [{"role": "user", "content": prompt}]

            raw_completions = row["completions"]
            formatted_completions: List[List[Dict[str, str]]] = []
            rewards: List[float] = []
            for comp in raw_completions:
                text = _completion_to_text(comp)
                bd = score_completion(text, meta)
                formatted_completions.append([{"role": "assistant", "content": text}])
                rewards.append(bd.total)
                n_completions += 1
                n_passed += int(bd.passed)
                reward_sum += bd.total
                recheck_sum += int(bd.recheck_count > 0)

            n_groups += 1
            if len(set(rewards)) > 1:
                n_non_degenerate += 1

            out_row = {
                "prompt": prompt,
                "completions": formatted_completions,
                "rewards": rewards,
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    return {
        "groups": n_groups,
        "non_degenerate_groups": n_non_degenerate,
        "completions": n_completions,
        "pass_rate": round(n_passed / max(1, n_completions), 4),
        "mean_reward": round(reward_sum / max(1, n_completions), 4),
        "recheck_rate": round(recheck_sum / max(1, n_completions), 4),
        "out_path": str(out_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score CAD rollouts into Halo Offline GRPO JSONL.")
    parser.add_argument("--score-rollouts", type=Path, required=True, help="Input rollouts JSONL.")
    parser.add_argument("--out", type=Path, required=True, help="Output Halo Offline GRPO JSONL.")
    parser.add_argument("--gold-jsonl", type=Path, default=None, help="Optional gold JSONL with verifier_meta.")
    args = parser.parse_args(argv)

    summary = score_offline_grpo_jsonl(args.score_rollouts, args.out, gold_path=args.gold_jsonl)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
