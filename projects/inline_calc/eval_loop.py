"""Torch-free, resumable drivers for evaluation and offline-GRPO rollout generation.

Generation itself is injected (`generate_fn`), so the CPU tests exercise saving, skipping and summaries with a
fake generator. Each finished problem (per seed) or rollout group is appended and fsynced at once; a rerun with
the same config skips what is on disk, and a different config is refused (see run_state.prepare_resumable).
Batch boundaries and per-batch seeds are fixed by position in the full problem list, so a resumed run samples
the remaining batches with the same seeds an uninterrupted run would have used.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from calc_reward import count_completion_rechecks
from geo_bench import TIERS, extract_graded_answer, verify_prediction
from run_state import append_jsonl, prepare_resumable, read_jsonl_repair, truncate_jsonl_lines, write_json_atomic

# Bump when generation or scoring semantics change, so old result files are not resumed into new ones.
EVAL_PROTOCOL = "inline-calc-eval-v2"

GenerateFn = Callable[[Sequence[str], int], List[Dict[str, Any]]]  # (prompts, batch_seed) -> generations


def records_digest(records: Sequence[Mapping[str, Any]]) -> str:
    """Digest of the problem set (ids, prompts, verifier metadata): a benchmark change changes the fingerprint."""
    h = hashlib.sha256()
    for r in records:
        h.update(json.dumps([r["id"], r["prompt"], r["verifier_meta"]], sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def batch_seed(seed: int, batch_start: int) -> int:
    """The RNG seed of the batch that starts at `batch_start` (fixed, so resumed batches sample as before)."""
    return seed * 1_000_003 + batch_start


# =============================================================================
# Scoring and summaries
# =============================================================================


def _mean(xs: Sequence[float]) -> float:
    return round(statistics.mean(xs), 4) if xs else 0.0


def score_row(rec: Mapping[str, Any], g: Mapping[str, Any]) -> Dict[str, Any]:
    vres = verify_prediction(g["text"], rec["verifier_meta"])
    keep = ("finished", "gen_tokens", "injected_tokens", "sampled_tokens", "think_tokens", "calc_fires")
    return {
        "id": rec["id"],
        "tier": rec["tier"],
        "subtype": rec.get("subtype", ""),
        "passed": bool(vres.passed),
        "reward": round(vres.reward, 6),
        "reason": vres.reason,
        "answer_ok": extract_graded_answer(g["text"], rec["tier"]) is not None,
        "recheck_count": count_completion_rechecks(g["text"]),
        **{k: g[k] for k in keep},
        "injected_text": list(g.get("injected_text", [])),
        "prediction": g["text"],
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(rows))
    n_correct = sum(r["passed"] for r in rows)
    gen_sum = sum(r["gen_tokens"] for r in rows)
    sampled_sum = sum(r["sampled_tokens"] for r in rows)
    injected_sum = sum(r["injected_tokens"] for r in rows)
    return {
        "n": len(rows),
        "accuracy": round(n_correct / n, 4),
        "answer_format_ok_rate": round(sum(r["answer_ok"] for r in rows) / n, 4),
        "finished_rate": round(sum(r["finished"] for r in rows) / n, 4),
        "hit_limit_rate": round(sum(not r["finished"] for r in rows) / n, 4),
        "mean_think_tokens": _mean([r["think_tokens"] for r in rows]),
        "median_think_tokens": statistics.median([r["think_tokens"] for r in rows]) if rows else 0,
        "mean_gen_tokens": _mean([r["gen_tokens"] for r in rows]),
        "mean_sampled_tokens": _mean([r["sampled_tokens"] for r in rows]),
        "injected_token_fraction": round(injected_sum / gen_sum, 5) if gen_sum else 0.0,
        # All generated tokens (thinking + answer, injected included) per correct answer; lower is better.
        "tokens_per_correct": round(gen_sum / n_correct, 2) if n_correct else None,
        # The same without the coprocessor's injected tokens (what the model actually had to sample).
        "sampled_tokens_per_correct": round(sampled_sum / n_correct, 2) if n_correct else None,
        "recheck_rate": round(sum(r["recheck_count"] > 0 for r in rows) / n, 4),
        "mean_recheck_count": _mean([r["recheck_count"] for r in rows]),
        "calc_fires": sum(r["calc_fires"] for r in rows),
        "calc_fires_per_problem": _mean([r["calc_fires"] for r in rows]),
        "problems_with_calc_fire_rate": round(sum(r["calc_fires"] > 0 for r in rows) / n, 4),
        "mean_verifier_reward": _mean([r["reward"] for r in rows]),
    }


def aggregate_seeds(per_seed: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    agg: Dict[str, Any] = {}
    if not per_seed:
        return agg
    for key, val in per_seed[0].items():
        if key == "seed" or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        vals = [s[key] for s in per_seed if isinstance(s.get(key), (int, float))]
        if len(vals) == len(per_seed):
            agg[key] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            }
    return agg


def build_result(
    rows: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Summary JSON recomputed from the saved rows (only this run's problems and seeds)."""
    ids = {r["id"] for r in records}
    per_seed: List[Dict[str, Any]] = []
    complete = True
    for seed in seeds:
        srows = [r for r in rows if r["seed"] == seed and r["id"] in ids]
        complete = complete and len(srows) == len(ids)
        if not srows:
            continue
        s = summarize(srows)
        s["seed"] = seed
        s["by_tier"] = {t: summarize([r for r in srows if r["tier"] == t]) for t in TIERS
                        if any(r["tier"] == t for r in srows)}
        per_seed.append(s)
    across = aggregate_seeds(per_seed)
    return {
        "model": config.get("model"),
        "calc": config.get("calc"),
        "split": config.get("split"),
        "n_problems": len(records),
        "seeds": list(seeds),
        "complete": complete,
        "sampling": {k: config.get(k) for k in ("temperature", "top_p", "top_k", "max_new_tokens")},
        "config": dict(config),
        "accuracy": across.get("accuracy"),
        "tokens_per_correct": across.get("tokens_per_correct"),
        "across_seeds": across,
        "per_seed": per_seed,
    }


# =============================================================================
# Resumable evaluation
# =============================================================================


def run_eval(
    records: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    batch_size: int,
    generate_fn: GenerateFn,
    config: Mapping[str, Any],
    *,
    out_preds: Optional[Path],
    out_json: Optional[Path] = None,
    restart: bool = False,
    extra_result: Optional[Mapping[str, Any]] = None,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> Dict[str, Any]:
    """Score every (seed, problem) once, appending each row durably to `out_preds` as soon as its batch ends.

    With `out_preds` already holding rows of the same config, those (seed, id) pairs are skipped. The summary
    is rebuilt from the file after every batch and written atomically to `out_json`.
    """
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    fout = None
    if out_preds is not None:
        out_preds.parent.mkdir(parents=True, exist_ok=True)
        if prepare_resumable(out_preds, config, restart=restart):
            rows = read_jsonl_repair(out_preds)
        fout = out_preds.open("a", encoding="utf-8")
    done = {(r["seed"], r["id"]) for r in rows}
    total = len(records) * len(seeds)
    log(json.dumps({"resume": bool(done), "already_done": len(done), "total": total}))

    def write_summary() -> Dict[str, Any]:
        result = build_result(rows, records, seeds, config)
        result.update(extra_result or {})
        if out_json is not None:
            write_json_atomic(out_json, result)
        return result

    try:
        for seed in seeds:
            for start in range(0, len(records), batch_size):
                chunk = [r for r in records[start : start + batch_size] if (seed, r["id"]) not in done]
                if not chunk:
                    continue
                gens = generate_fn([r["prompt"] for r in chunk], batch_seed(seed, start))
                for rec, g in zip(chunk, gens, strict=True):
                    row = score_row(rec, g)
                    row["seed"] = seed
                    if fout is not None:
                        append_jsonl(fout, row)
                    rows.append(row)
                    done.add((seed, rec["id"]))
                write_summary()
                n_seed = sum(1 for s, _ in done if s == seed)
                log(json.dumps({"progress": f"{len(done)}/{total}", "seed": seed,
                                "seed_done": f"{n_seed}/{len(records)}",
                                "elapsed_sec": round(time.perf_counter() - t0, 1)}))
    finally:
        if fout is not None:
            fout.close()
    return write_summary()


# =============================================================================
# Resumable offline-GRPO rollouts
# =============================================================================

GroupFn = Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]]


def rollout_paths(out_path: Path) -> Tuple[Path, Path]:
    """(injected-spans sidecar, per-group progress file) next to the GRPO rows file."""
    return out_path.with_suffix(".injected.jsonl"), out_path.with_suffix(".progress.jsonl")


def run_rollouts(
    records: Sequence[Mapping[str, Any]],
    num_generations: int,
    prompts_per_batch: int,
    seed: int,
    generate_fn: GenerateFn,
    group_fn: GroupFn,
    config: Mapping[str, Any],
    *,
    out_path: Path,
    restart: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> Dict[str, Any]:
    """Sample `num_generations` completions per problem and append one GRPO row per usable group.

    `group_fn(rec, gens) -> (row or None, side_row, stats)`. Per group, in this order and each fsynced: the GRPO
    row (if any), the side row, then a progress record. The progress file is the source of truth on resume:
    rows written after the last progress record (a crash in between) are cut before continuing.
    """
    t0 = time.perf_counter()
    side_path, prog_path = rollout_paths(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress: List[Dict[str, Any]] = []
    if prepare_resumable(out_path, config, restart=restart, companions=(side_path, prog_path)):
        progress = read_jsonl_repair(prog_path)
        n_written = sum(1 for p in progress if p["written"])
        truncate_jsonl_lines(out_path, n_written)
        truncate_jsonl_lines(side_path, n_written)
        if len(read_jsonl_repair(out_path)) != n_written or len(read_jsonl_repair(side_path)) != n_written:
            raise RuntimeError(f"{out_path}: fewer rows than its progress file records; rerun with --restart")
    done = {p["id"] for p in progress}
    log(json.dumps({"resume": bool(done), "groups_done": len(done), "total": len(records)}))

    def summary() -> Dict[str, Any]:
        tot = lambda k: sum(p["stats"].get(k, 0) for p in progress)  # noqa: E731
        n_comp = tot("completions")
        return {
            "mode": "dump_offline_grpo",
            "config": dict(config),
            "complete": len({p["id"] for p in progress}) >= len(records),
            "groups": len(progress),
            "rows_written": sum(1 for p in progress if p["written"]),
            "degenerate_groups": tot("degenerate"),
            "completions": n_comp,
            "dropped_unfinished": tot("dropped_unfinished"),
            "pass_rate": round(tot("passed") / max(1, n_comp), 4),
            "injected_token_fraction": round(tot("injected_tokens") / max(1, tot("gen_tokens")), 5),
            "out_path": str(out_path),
            "injected_spans_path": str(side_path),
        }

    with out_path.open("a", encoding="utf-8") as fout, side_path.open("a", encoding="utf-8") as fside, \
            prog_path.open("a", encoding="utf-8") as fprog:
        for start in range(0, len(records), prompts_per_batch):
            chunk = [r for r in records[start : start + prompts_per_batch] if r["id"] not in done]
            if not chunk:
                continue
            prompts = [r["prompt"] for r in chunk for _ in range(num_generations)]
            gens = generate_fn(prompts, batch_seed(seed, start))
            for j, rec in enumerate(chunk):
                group = gens[j * num_generations : (j + 1) * num_generations]
                row, side, stats = group_fn(rec, group)
                if row is not None:
                    append_jsonl(fout, row)
                    append_jsonl(fside, {"id": rec["id"], **side})
                entry = {"id": rec["id"], "written": row is not None, "stats": stats}
                append_jsonl(fprog, entry)
                progress.append(entry)
                done.add(rec["id"])
            log(json.dumps({"progress": f"{len(done)}/{len(records)} groups",
                            "rows_written": sum(1 for p in progress if p["written"]),
                            "elapsed_sec": round(time.perf_counter() - t0, 1)}))
    return summary()
