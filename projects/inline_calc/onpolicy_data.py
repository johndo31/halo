"""On-policy rejection-sampled SFT rows for the `rft` model tag (gpt-oss): best-of-K self-distillation, calculator on.

Template SFT taught gpt-oss a short templated trace and overwrote its native reasoning (reworded geometry 85% -> 57%
with the calculator, GSM8K 94-95% -> 81-85%). `rft` trains on the model's OWN traces instead: the UNTRAINED base
model answers geometry TRAIN prompts (the very user prompts of the template rows, training wordings included) K times
each, calculator ON under the eval protocol (`eval_inline_calc.py --records-jsonl`, one step per seed), and per prompt
the shortest clean correct rollout becomes one native SFT row.

    python projects/inline_calc/onpolicy_data.py prompts --model-family gpt-oss --data-dir DATA --out-dir DIR
    python projects/inline_calc/onpolicy_data.py build --model-family gpt-oss --onpolicy-dir DIR --n 600 \\
        --preds DIR/<stem_s0>.jsonl DIR/<stem_s1>.jsonl DIR/<stem_s2>.jsonl
    python projects/inline_calc/onpolicy_data.py mix --model-family gpt-oss --onpolicy-dir DIR \\
        --replay-rows <replay dir>/replay_train.gptoss.jsonl                    # optional `rftr` rows

Selection, per prompt, among its K rollouts (`select_rows`):
- valid: graded correct, finished (stopped by EOS, not the budget), exactly one closed reasoning block (one analysis
  channel), a non-empty final answer, a native message that renders back to exactly the generated text, at most
  `max_repeated_calc` repeated calculator expressions, and a rendered length within the recipe's `max_length`;
- pick: fewest generated tokens (`gen_tokens`, injected result tokens included), then fewest rechecks, then the
  lower seed.
Recheck count = repeated calculator expressions + self-doubt markers:
- repeated calculator expressions: the same normalized expression (whitespace removed, the repeat guard's key) sent
  to the calculator again. Answered calls are reconstructed from the prediction and its `injected_text` (each
  injected result sits right after the `=` of the expression that produced it); calls the repeat guard refused
  (`calc_suppressed_repeats`) are repeats by definition. Count = sum over expressions of (answered - 1) + refused;
- self-doubt markers: case-insensitive whole-word matches of "wait", "actually", "hmm", "let me double-check" and
  "let's verify" (also "let us verify", "double check") in the reasoning.
The eval rows' own `recheck_count` (calc_reward.count_completion_rechecks, a broader phrase list) is not used here.

Calculator-injected result tokens stay in the trace exactly as generated and are trained on like every other
assistant token: the template rows do the same (generate_dataset.py writes `expr = result` into the reasoning, and
Halo's SFT collator masks only the prompt; only offline GRPO rows carry a `completion_loss_mask` for injected tokens).

Python 3.12 stdlib only, except transformers + Halo (row lengths) and PyYAML (the recipe) inside the image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from calc_coprocessor import extract_and_eval_expr
from calc_reward import split_completion
from continuous_batching import normalize_calc_expr
from model_formats import FAMILIES, PROJECT_DIR, ModelFormat, get_format
from replay_data import expected_sft_steps, halo_token_length, mix_rows, read_jsonl, write_jsonl
from run_state import read_jsonl_repair, write_json_atomic

ONPOLICY_FAMILIES = ("gpt-oss",)  # families whose rows render back losslessly (round_trip_canonical)
ONPOLICY_N = 600  # geometry train prompts (of the 1,200 template rows), equal per tier
ONPOLICY_K = 3  # rollouts per prompt, one eval seed each (0 .. K-1)
ONPOLICY_SEED = 8_000_041  # the prompt subset
MAX_REPEATED_CALC = 3  # a rollout with more repeated calculator expressions is dropped
RFTR_MIX_SEED = 8_000_043  # shuffle of rft + replay rows (`rftr`)
ONPOLICY_YAML = "sft_gptoss_20b_onpolicy.yaml"  # the gpt-oss recipe at max_length 16384

PROMPTS_MANIFEST = "onpolicy_prompts_manifest.json"
ONPOLICY_MANIFEST = "onpolicy_manifest.json"
RFTR_MANIFEST = "rftr_manifest.json"

DOUBT_MARKERS_RE = re.compile(
    r"\b(?:wait|actually|hmm+|let me double[- ]check|let(?:'|’)?s verify|let us verify)\b", re.IGNORECASE)


def prompts_file(n: int) -> str:
    return f"onpolicy_prompts_n{n}.jsonl"


def gen_stem(fmt: ModelFormat, n: int, seed: int) -> str:
    """Result stem of one rollout seed (base model, calculator on)."""
    return f"{fmt.key_prefix}_onpolicy_geotrain_n{n}_s{seed}_base_on"


def rft_rows_file(fmt: ModelFormat) -> str:
    return f"rft_train.{fmt.key_prefix}.jsonl"


def rftr_rows_file(fmt: ModelFormat) -> str:
    return f"sft_train_rftr.{fmt.key_prefix}.jsonl"


def selection_file(fmt: ModelFormat) -> str:
    """Per prompt: every rollout's outcome and the pick (side file; the rows keep the geometry rows' fields)."""
    return f"rft_selection.{fmt.key_prefix}.jsonl"


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def check_family(fmt: ModelFormat) -> None:
    if fmt.family not in ONPOLICY_FAMILIES:
        raise ValueError(f"on-policy rows are implemented for {ONPOLICY_FAMILIES} only, not {fmt.family!r}")


# =============================================================================
# Prompts: a seeded subset of the template rows' own user prompts
# =============================================================================


def build_prompt_records(bench_rows: Sequence[Mapping[str, Any]], sft_rows: Sequence[Mapping[str, Any]], n: int,
                         seed: int = ONPOLICY_SEED) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(eval records, manifest): `n` of the SFT rows' problems, an equal share per tier (seeded, file order kept),
    each with the SFT row's user prompt and prompt style and the benchmark row's verifier metadata.

    `bench_rows` is the data stage's `train.jsonl` (geo_bench records), `sft_rows` its native `sft_train.<key>.jsonl`;
    they must hold the same problems."""
    bench = {r["id"]: r for r in bench_rows}
    if len(bench) != len(bench_rows) or {r["id"] for r in sft_rows} != set(bench) or len(sft_rows) != len(bench):
        raise ValueError("the SFT rows and the benchmark train split do not hold the same problems")
    if not 1 <= n <= len(sft_rows):
        raise ValueError(f"n must be in 1..{len(sft_rows)}, got {n}")
    tiers = list(dict.fromkeys(r["tier"] for r in sft_rows))
    quota = {t: n // len(tiers) + (1 if i < n % len(tiers) else 0) for i, t in enumerate(tiers)}
    rng = random.Random(seed)
    picked: set = set()
    for t in tiers:
        ids = [r["id"] for r in sft_rows if r["tier"] == t]
        if quota[t] > len(ids):
            raise ValueError(f"tier {t}: {len(ids)} rows, need {quota[t]}")
        picked.update(rng.sample(ids, quota[t]))
    records: List[Dict[str, Any]] = []
    for row in sft_rows:
        if row["id"] not in picked:
            continue
        users = [m for m in row["messages"] if m.get("role") == "user"]
        if len(users) != 1:
            raise ValueError(f"{row['id']}: expected one user message")
        b = bench[row["id"]]
        if b["tier"] != row["tier"]:
            raise ValueError(f"{row['id']}: tier differs between the SFT row and the benchmark row")
        records.append({"id": row["id"], "tier": row["tier"], "subtype": row.get("subtype", b.get("subtype", "")),
                        "prompt_style": row.get("prompt_style", ""), "prompt": users[0]["content"],
                        "verifier_meta": b["verifier_meta"]})
    styles: Dict[str, int] = {}
    for r in records:
        styles[r["prompt_style"]] = styles.get(r["prompt_style"], 0) + 1
    manifest = {"n": n, "seed": seed, "source_rows": len(sft_rows), "per_tier": quota,
                "prompt_styles": dict(sorted(styles.items())), "code_sha": code_sha()}
    return records, manifest


# =============================================================================
# Recheck count
# =============================================================================


def calc_queries(text: str, injected_text: Sequence[str]) -> Tuple[List[str], int]:
    """(normalized expressions the calculator answered, in order; injected results not located). Each injected result
    follows the `=` of its expression (directly, or after the one space the model wrote); the expression is what
    calc_coprocessor extracts from the text up to that `=`, as the trigger saw it."""
    exprs: List[str] = []
    unmatched = 0
    pos = 0
    for inj in injected_text:
        want = inj.strip()
        i = text.find("=", pos)
        found = False
        while i != -1:
            after = text[i + 1:]
            if after.startswith(inj) or (not inj.startswith(" ") and after.startswith(" " + inj)):
                res = extract_and_eval_expr(text[: i + 1])
                if res is not None and res[1] == want:
                    exprs.append(normalize_calc_expr(res[0]))
                    pos = i + 1
                    found = True
                    break
            i = text.find("=", i + 1)
        unmatched += int(not found)
    return exprs, unmatched


def doubt_markers(reasoning: str) -> int:
    return len(DOUBT_MARKERS_RE.findall(reasoning))


def recheck_stats(pred: Mapping[str, Any]) -> Dict[str, int]:
    """repeated_calc (answered repeats + refused repeats), doubt markers in the reasoning, and their sum."""
    text = pred.get("prediction") or ""
    exprs, unmatched = calc_queries(text, pred.get("injected_text") or [])
    counts: Dict[str, int] = {}
    for e in exprs:
        counts[e] = counts.get(e, 0) + 1
    refused = int(pred.get("calc_suppressed_repeats", 0))
    repeated = sum(c - 1 for c in counts.values()) + refused
    parts = split_completion(text)
    doubt = doubt_markers(parts[0] if parts else text)
    return {"repeated_calc": repeated, "refused_repeats": refused, "doubt_markers": doubt,
            "recheck_count": repeated + doubt, "calc_located": len(exprs), "calc_unlocated": unmatched}


# =============================================================================
# Rollouts -> one native row per prompt
# =============================================================================


def round_trip_canonical(fmt: ModelFormat, message: Mapping[str, Any]) -> str:
    """The canonical `<think>R</think>C` text of a native assistant message as the family's training template renders
    it (gpt-oss harmony: `thinking` and `content` verbatim between the channel headers)."""
    if fmt.family == "gpt-oss":
        return f"<think>{message['thinking']}</think>{message['content']}"
    raise ValueError(f"no lossless render check for {fmt.family!r}")


def candidate_row(fmt: ModelFormat, record: Mapping[str, Any], pred: Mapping[str, Any],
                  max_repeated_calc: int = MAX_REPEATED_CALC) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, int]]:
    """(native SFT row, "ok", recheck stats) for a usable rollout, else (None, reason, stats). Length is checked by the
    caller (it needs the tokenizer)."""
    check_family(fmt)
    stats = recheck_stats(pred)
    if not pred["finished"]:
        return None, "unfinished", stats
    if not pred["passed"]:
        return None, "wrong", stats
    text = pred["prediction"]
    if not text.startswith("<think>") or text.count("<think>") != 1 or text.count("</think>") != 1:
        return None, "malformed_reasoning", stats
    parts = split_completion(text)
    if parts is None:
        return None, "malformed_reasoning", stats
    reasoning, content = parts
    if not reasoning.strip():
        return None, "empty_reasoning", stats
    if not content.strip():
        return None, "empty_answer", stats
    if stats["repeated_calc"] > max_repeated_calc:
        return None, "recheck_cap", stats
    row = fmt.native_sft_row({
        "id": f"rft_{record['id']}", "tier": record["tier"], "subtype": record.get("subtype", ""),
        "prompt_style": record.get("prompt_style", ""),
        "messages": [{"role": "user", "content": record["prompt"]},
                     {"role": "assistant", "reasoning_content": reasoning, "content": content}]})
    if round_trip_canonical(fmt, row["messages"][1]) != text:
        return None, "lossy_render", stats
    return row, "ok", stats


REASONS = ("unfinished", "wrong", "malformed_reasoning", "empty_reasoning", "empty_answer", "recheck_cap",
           "lossy_render", "over_max_length")


def select_rows(fmt: ModelFormat, records: Sequence[Mapping[str, Any]], preds_by_seed: Sequence[Sequence[Mapping[str, Any]]],
                token_len: Callable[[Mapping[str, Any]], int], max_length: int,
                max_repeated_calc: int = MAX_REPEATED_CALC) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """(rows in prompt order, per-prompt selection records, counts). Every prompt needs a prediction in every seed's
    file. A prompt without a valid rollout gets no row."""
    check_family(fmt)
    by_seed = []
    for preds in preds_by_seed:
        d = {p["id"]: p for p in preds}
        missing = [r["id"] for r in records if r["id"] not in d]
        if missing:
            raise RuntimeError(f"{len(missing)} prompts have no rollout in one seed's file (e.g. {missing[0]}); the "
                               f"rollout step did not finish")
        by_seed.append(d)
    counts: Dict[str, Any] = {"prompts": len(records), "rollouts": len(records) * len(by_seed), "correct": 0,
                              "valid": 0, **{r: 0 for r in REASONS}, "prompts_with_correct": 0,
                              "prompts_covered": 0, "prompts_lost_to_recheck_cap": 0, "prompts_lost_to_length": 0,
                              "calc_unlocated": 0}
    rows: List[Dict[str, Any]] = []
    side: List[Dict[str, Any]] = []
    per_tier: Dict[str, List[int]] = {}
    sel_tokens: List[int] = []
    correct_tokens: List[int] = []
    sel_rechecks: List[int] = []
    for rec in records:
        cands = []
        outcomes = []
        reasons = set()
        for d in by_seed:
            p = d[rec["id"]]
            row, reason, stats = candidate_row(fmt, rec, p, max_repeated_calc)
            counts["calc_unlocated"] += stats["calc_unlocated"]
            if p["passed"]:
                counts["correct"] += 1
                if p["finished"]:
                    correct_tokens.append(int(p["gen_tokens"]))
            if row is not None and token_len(row) > max_length:
                row, reason = None, "over_max_length"
            if row is None:
                counts[reason] += 1
            else:
                counts["valid"] += 1
                cands.append((int(p["gen_tokens"]), stats["recheck_count"], int(p["seed"]), row))
            reasons.add(reason)
            outcomes.append({"seed": p["seed"], "outcome": reason, "gen_tokens": p["gen_tokens"], **stats})
        has_correct = any(d[rec["id"]]["passed"] for d in by_seed)
        counts["prompts_with_correct"] += int(has_correct)
        tier = per_tier.setdefault(rec["tier"], [0, 0])
        tier[0] += 1
        pick = None
        if cands:
            tokens, recheck, seed, row = min(cands, key=lambda c: c[:3])
            rows.append(row)
            pick = seed
            tier[1] += 1
            sel_tokens.append(tokens)
            sel_rechecks.append(recheck)
        elif has_correct:
            counts["prompts_lost_to_recheck_cap"] += int("recheck_cap" in reasons)
            counts["prompts_lost_to_length"] += int("over_max_length" in reasons)
        side.append({"id": rec["id"], "tier": rec["tier"], "picked_seed": pick, "rollouts": outcomes})
    counts["prompts_covered"] = len(rows)
    counts["coverage"] = round(len(rows) / max(1, len(records)), 4)
    counts["coverage_by_tier"] = {t: round(c / max(1, n), 4) for t, (n, c) in per_tier.items()}
    counts["selected_mean_gen_tokens"] = round(statistics.mean(sel_tokens), 1) if sel_tokens else None
    counts["selected_max_gen_tokens"] = max(sel_tokens) if sel_tokens else None
    counts["correct_finished_mean_gen_tokens"] = round(statistics.mean(correct_tokens), 1) if correct_tokens else None
    counts["selected_mean_recheck_count"] = round(statistics.mean(sel_rechecks), 3) if sel_rechecks else None
    return rows, side, counts


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build(fmt: ModelFormat, onpolicy_dir: Path, n: int, preds_paths: Sequence[Path],
          token_len: Callable[[Mapping[str, Any]], int], recipe: Mapping[str, Any],
          max_repeated_calc: int = MAX_REPEATED_CALC) -> Dict[str, Any]:
    """Write the rft rows, the selection side file and the manifest into `onpolicy_dir`; return the manifest."""
    check_family(fmt)
    summaries = []
    for path in preds_paths:
        summary_path = Path(path).with_suffix(".json")
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        if not s.get("complete"):
            raise RuntimeError(f"{summary_path}: the rollout generation is not complete")
        if s.get("config", {}).get("calc") != "on":
            raise RuntimeError(f"{summary_path}: rollouts must run with the calculator on")
        summaries.append(s)
    records = read_jsonl(Path(onpolicy_dir) / prompts_file(n))
    max_length = int(recipe["max_length"])
    rows, side, counts = select_rows(fmt, records, [read_jsonl_repair(Path(p)) for p in preds_paths], token_len,
                                     max_length, max_repeated_calc)
    if not rows:
        raise RuntimeError(f"no usable on-policy rows: {counts}")
    rows_path = Path(onpolicy_dir) / rft_rows_file(fmt)
    side_path = Path(onpolicy_dir) / selection_file(fmt)
    write_jsonl(rows_path, rows)
    write_jsonl(side_path, side)
    cfg = summaries[0].get("config", {})
    manifest = {
        "model_family": fmt.family,
        "model": summaries[0].get("model"),
        "sampling": {**summaries[0].get("sampling", {}), "calc": cfg.get("calc"),
                     "calc_repeat_limit": cfg.get("calc_repeat_limit"), "calc_semantics": cfg.get("calc_semantics"),
                     "eval_protocol": cfg.get("protocol"), "seeds": [s.get("seeds") for s in summaries]},
        "rollout_accuracy_per_seed": [s.get("accuracy") for s in summaries],
        "prompts": json.loads((Path(onpolicy_dir) / PROMPTS_MANIFEST).read_text(encoding="utf-8")),
        "selection": {"rule": "valid rollouts only; fewest gen_tokens, then fewest rechecks, then lower seed",
                      "max_repeated_calc": max_repeated_calc, "max_length": max_length},
        "counts": counts,
        "files": {"rft_rows": {"path": str(rows_path), "rows": len(rows), "sha": _sha_file(rows_path)},
                  "selection": {"path": str(side_path), "sha": _sha_file(side_path)}},
        "expected_sft_steps": {"rft_epochs_as_recipe": expected_sft_steps(len(rows), recipe)},
        "code_sha": code_sha(),
    }
    write_json_atomic(Path(onpolicy_dir) / ONPOLICY_MANIFEST, manifest)
    return manifest


def build_rftr(fmt: ModelFormat, onpolicy_dir: Path, replay_rows_path: Path, recipe: Mapping[str, Any],
               seed: int = RFTR_MIX_SEED) -> Dict[str, Any]:
    """`rftr`: the rft rows plus the family's replay rows (replay_data.py), shuffled with a fixed seed."""
    check_family(fmt)
    rft = read_jsonl(Path(onpolicy_dir) / rft_rows_file(fmt))
    replay = read_jsonl(replay_rows_path)
    mixed = mix_rows(rft, replay, seed)
    path = Path(onpolicy_dir) / rftr_rows_file(fmt)
    write_jsonl(path, mixed)
    manifest = {"model_family": fmt.family, "mix_seed": seed,
                "rft_rows": {"rows": len(rft), "sha": _sha_file(Path(onpolicy_dir) / rft_rows_file(fmt))},
                "replay_rows": {"path": str(replay_rows_path), "rows": len(replay), "sha": _sha_file(replay_rows_path)},
                "files": {"rftr_rows": {"path": str(path), "rows": len(mixed), "sha": _sha_file(path)}},
                "expected_sft_steps": {"rftr_epochs_as_recipe": expected_sft_steps(len(mixed), recipe)},
                "code_sha": code_sha()}
    write_json_atomic(Path(onpolicy_dir) / RFTR_MANIFEST, manifest)
    return manifest


# =============================================================================
# CLI
# =============================================================================


def _recipe() -> Dict[str, Any]:
    import yaml  # noqa: PLC0415 - in the Halo image only

    return yaml.safe_load((PROJECT_DIR / ONPOLICY_YAML).read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="On-policy rejection-sampled SFT rows (rft).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fams = [f for f in FAMILIES if f in ONPOLICY_FAMILIES]
    pp = sub.add_parser("prompts", help="a seeded subset of the template rows' prompts as eval records")
    pp.add_argument("--model-family", choices=fams, required=True)
    pp.add_argument("--data-dir", type=Path, required=True, help="the data stage's dir (train.jsonl, native rows)")
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--n", type=int, default=ONPOLICY_N)
    pp.add_argument("--seed", type=int, default=ONPOLICY_SEED)
    bp = sub.add_parser("build", help="rollouts -> one native SFT row per prompt")
    bp.add_argument("--model-family", choices=fams, required=True)
    bp.add_argument("--onpolicy-dir", type=Path, required=True)
    bp.add_argument("--n", type=int, default=ONPOLICY_N)
    bp.add_argument("--preds", type=Path, nargs="+", required=True, help="one eval --out-preds file per seed")
    bp.add_argument("--max-repeated-calc", type=int, default=MAX_REPEATED_CALC)
    mp = sub.add_parser("mix", help="rft rows + replay rows (rftr)")
    mp.add_argument("--model-family", choices=fams, required=True)
    mp.add_argument("--onpolicy-dir", type=Path, required=True)
    mp.add_argument("--replay-rows", type=Path, required=True)
    mp.add_argument("--mix-seed", type=int, default=RFTR_MIX_SEED)
    args = ap.parse_args(argv)
    fmt = get_format(args.model_family)
    if args.cmd == "prompts":
        bench = read_jsonl(args.data_dir / "train.jsonl")
        sft = read_jsonl(args.data_dir / f"sft_train.{fmt.data_key}.jsonl")
        records, manifest = build_prompt_records(bench, sft, args.n, args.seed)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out_dir / prompts_file(args.n), records)
        write_json_atomic(args.out_dir / PROMPTS_MANIFEST, manifest)
        print(json.dumps(manifest))
        return 0
    recipe = _recipe()
    if args.cmd == "build":
        manifest = build(fmt, args.onpolicy_dir, args.n, args.preds, halo_token_length(fmt, recipe), recipe,
                         args.max_repeated_calc)
        print(json.dumps({k: manifest[k] for k in ("counts", "expected_sft_steps")}))
        return 0
    manifest = build_rftr(fmt, args.onpolicy_dir, args.replay_rows, recipe, args.mix_seed)
    print(json.dumps({k: manifest[k] for k in ("files", "expected_sft_steps")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
