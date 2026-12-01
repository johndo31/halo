"""Halo GRPO verifiable reward function wrapping `geo_bench.verify_prediction()`.

Zero external dependencies (Python 3.12 stdlib only). Runs in <1 ms/rollout.

Reward components:
  1. Verifiable geometry correctness & parametric slider invariance (`geo_bench` shaped
     reward in `[0.0, 1.0]`, exact `1.0` only on full pass across all slider configs).
     Credit requires exactly one well-formed `<answer>...</answer>` after the thinking (assembly
     only: or, with no answer tag at all, one ```json fence that ends the response); there is no
     fallback to numbers or JSON elsewhere in the text.
  2. Concise thinking bonus (`+0.0 .. +0.10`, full up to 900 thinking chars, linear to 0 at
     8000 chars), awarded ONLY when the answer passes AND
     the completion has exactly one non-empty `<think>...</think>` block with no extra
     prose outside `<think>` (after `</think>`, `region.strip()` must contain only the
     `<answer>...</answer>` block).
  3. Recheck / self-doubt loop penalty (`-0.08` per recheck phrase after the first `=`
     inside `<think>`, plus any recheck phrase in non-answer text outside `<think>`,
     capped at 3 hits, floored so total reward >= 0.0).

Supports:
  - Direct Python scoring (`score_completion`, `calc_reward_func` for TRL GRPO).
  - CLI conversion of pre-generated rollout groups into Halo Offline GRPO JSONL
    (`scripts/training/grpo/offline.py` format: `prompt`, `completions`, `rewards`).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from geo_bench import _ANSWER_TAG_RE, extract_answer_block, extract_graded_answer, final_answer_region, verify_prediction
from calc_coprocessor import extract_and_eval_expr

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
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
    """All thinking text of a completion: every `<think>...</think>` block joined, plus an unclosed tail.

    Text before the last `</think>` counts as thinking even when the opening `<think>` lives in the prompt
    (some templates open the block in the generation prompt).
    """
    if not text:
        return ""
    if "</think>" in text:
        head = text.rsplit("</think>", 1)[0]
    elif "<think>" in text:
        head = text  # unclosed: the whole completion is still thinking
    else:
        return ""
    return head.replace("<think>", "").replace("</think>", "\n")


def think_blocks(text: str) -> List[str]:
    """The contents of each well-formed `<think>...</think>` block, in order."""
    return [m.group(1) for m in _THINK_RE.finditer(text or "")]


def is_single_nonempty_think(text: str) -> bool:
    """Exactly one `<think>` and one `</think>`, starting the completion, with non-blank content between them."""
    if not text or not text.lstrip().startswith("<think>"):
        return False
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    blocks = think_blocks(text)
    return len(blocks) == 1 and bool(blocks[0].strip())


def has_clean_answer_region(text: str) -> bool:
    """True iff the region after `</think>` contains ONLY a single `<answer>...</answer>` block (ignoring whitespace)."""
    if extract_answer_block(text) is None:
        return False
    region = final_answer_region(text)
    if region is None:
        return False
    return _ANSWER_TAG_RE.fullmatch(region.strip()) is not None


def count_recheck_loops(think_text: str) -> int:
    """Count self-doubt / recheck phrases after the first `=` anywhere in the thinking text."""
    if not think_text or "=" not in think_text:
        return 0
    after_first_eq = think_text.split("=", 1)[1]
    return len(_RECHECK_PHRASES_RE.findall(after_first_eq))


def count_completion_rechecks(text: str) -> int:
    """Count recheck phrases across all non-answer text: after the first `=` inside `<think>`, plus
    any recheck phrase in non-answer prose outside `<think>...</think>`."""
    if not text:
        return 0
    if "</think>" in text:
        head, tail = text.rsplit("</think>", 1)
        if "<think>" in head:
            pre_think, in_think = head.split("<think>", 1)
            think_part = in_think.replace("<think>", "").replace("</think>", "\n")
            outside = _ANSWER_TAG_RE.sub("", pre_think) + "\n" + _ANSWER_TAG_RE.sub("", tail)
        else:
            think_part = head.replace("</think>", "\n")
            outside = _ANSWER_TAG_RE.sub("", tail)
    elif "<think>" in text:
        pre_think, in_think = text.split("<think>", 1)
        think_part = in_think.replace("<think>", "")
        outside = _ANSWER_TAG_RE.sub("", pre_think)
    else:
        think_part = ""
        outside = _ANSWER_TAG_RE.sub("", text)
    return count_recheck_loops(think_part) + len(_RECHECK_PHRASES_RE.findall(outside))


def count_coprocessor_eqs(think_text: str) -> int:
    """Count valid inline `calc_coprocessor` expressions ending at `=` inside `<think>`."""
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


def split_completion(text: str) -> Optional[Tuple[str, str]]:
    """Split a sampled completion `<think>R</think>C` into (R, C) for a chat row.

    Returns None for a completion that never closed its thinking (it hit the token limit): rendering it
    through the chat template would append a `</think>` the model never wrote. Text before `<think>`
    (normally none) is dropped; a completion without any think tags becomes ("", text).
    """
    if not text:
        return None
    if "</think>" not in text:
        if "<think>" in text:
            return None
        return "", text
    head, content = text.rsplit("</think>", 1)
    reasoning = head.split("<think>", 1)[1] if "<think>" in head else head
    return reasoning, content


def completion_message(text: str) -> Optional[Dict[str, str]]:
    """Assistant message for Halo chat datasets: reasoning in `reasoning_content`, answer in `content`.

    The MiMo/Qwen3.5 chat template renders `<think>` + reasoning_content + `</think>` + content, so the
    reasoning must never be put inside `content` (that renders an empty think block first).
    """
    parts = split_completion(text)
    if parts is None:
        return None
    reasoning, content = parts
    return {"role": "assistant", "reasoning_content": reasoning, "content": content}


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        completion = completion[-1]
    if isinstance(completion, Mapping):
        content = str(completion.get("content") or "")
        reasoning = completion.get("reasoning_content")
        if isinstance(reasoning, str):
            return f"<think>{reasoning}</think>{content}"
        return content
    return str(completion)


def score_completion(
    completion: Any,
    verifier_meta: Mapping[str, Any],
    *,
    concise_bonus_max: float = 0.10,
    target_think_chars: int = 900,
    max_think_chars: int = 8000,
    recheck_penalty_per_hit: float = 0.08,
    max_recheck_hits: int = 3,
) -> RewardBreakdown:
    """Score a single completion in <1 ms with geometry correctness + conciseness shaping."""
    text = _completion_to_text(completion)
    vres = verify_prediction(text, verifier_meta)
    think = extract_think_block(text)
    think_chars = len(think)
    recheck_count = count_completion_rechecks(text)
    eq_count = count_coprocessor_eqs(think)

    # Credit needs a well-formed answer: `verify_prediction` only reads the single `<answer>` block after
    # the thinking (assembly only: or a single trailing ```json fence when no answer tag is present), so a
    # missing or malformed answer scores 0 here. The concise bonus still requires the `<answer>` format.
    answer_ok = extract_graded_answer(text, str(verifier_meta.get("tier", ""))) is not None
    single_think = is_single_nonempty_think(text)
    clean_answer_region = has_clean_answer_region(text)

    concise = 0.0
    if vres.passed and answer_ok and single_think and clean_answer_region and concise_bonus_max > 0.0:
        if think_chars <= target_think_chars:
            concise = concise_bonus_max
        elif think_chars < max_think_chars:
            frac = (max_think_chars - think_chars) / float(max(1, max_think_chars - target_think_chars))
            concise = concise_bonus_max * max(0.0, min(1.0, frac))

    penalty = recheck_penalty_per_hit * min(max_recheck_hits, recheck_count)
    base_reward = vres.reward if answer_ok else 0.0
    total = max(0.0, base_reward + concise - penalty)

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


def calc_reward_func(
    completions: Sequence[Any],
    verifier_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    **kwargs: Any,
) -> List[float]:
    """TRL-compatible GRPO reward function wrapping `score_completion`."""
    if verifier_meta is None:
        raise ValueError("calc_reward_func requires `verifier_meta` column from the dataset.")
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
       "completions": [[{"role": "assistant", "reasoning_content": "...", "content": "..."}], ...],
       "rewards": [float, ...]}

    Completions that never closed their thinking are dropped (see `split_completion`).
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
    n_dropped_unfinished = 0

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
                msg = completion_message(text)
                if msg is None:  # unfinished thinking: not a valid chat row
                    n_dropped_unfinished += 1
                    continue
                bd = score_completion(text, meta)
                formatted_completions.append([msg])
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
        "dropped_unfinished": n_dropped_unfinished,
        "out_path": str(out_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score geometry rollouts into Halo Offline GRPO JSONL.")
    parser.add_argument("--score-rollouts", type=Path, required=True, help="Input rollouts JSONL.")
    parser.add_argument("--out", type=Path, required=True, help="Output Halo Offline GRPO JSONL.")
    parser.add_argument("--gold-jsonl", type=Path, default=None, help="Optional gold JSONL with verifier_meta.")
    args = parser.parse_args(argv)

    summary = score_offline_grpo_jsonl(args.score_rollouts, args.out, gold_path=args.gold_jsonl)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
