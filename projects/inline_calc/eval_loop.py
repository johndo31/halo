"""Torch-free, resumable drivers for evaluation and offline-GRPO rollout generation.

Generation itself is injected (`generate_fn`, a `continuous_batching.StreamFn`), so the CPU tests exercise saving,
skipping and summaries with a fake generator. Each problem (per seed) or rollout group is appended and fsynced the
moment it ends; a rerun with the same config skips what is on disk, and a different config is refused (see
run_state.prepare_resumable). Every sequence samples from a seed of (seed, problem id[, generation]), so a resumed
run samples the remaining problems as an uninterrupted one would.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from calc_reward import count_completion_rechecks
from continuous_batching import Job, StreamFn, order_by_expected_length, sample_seed
from geo_bench import TIERS, extract_graded_answer
from ood_eval import verify_any_prediction
from run_state import append_jsonl, prepare_resumable, read_jsonl_repair, truncate_jsonl_lines, write_json_atomic

# Bump when generation or scoring semantics change, so old result files are not resumed into new ones.
# v3: continuous batching, per-problem sampling generators. v4: calculator repeat guard (calc_repeat_limit).
# Calculator changes do not bump it: calc-on configs record calc_coprocessor.CALC_SEMANTICS instead, so calc-off results
# (which never call the calculator) stay valid.
EVAL_PROTOCOL = "inline-calc-eval-v4"


def records_digest(records: Sequence[Mapping[str, Any]]) -> str:
    """Digest of the problem set (ids, prompts, verifier metadata): a benchmark change changes the fingerprint."""
    h = hashlib.sha256()
    for r in records:
        h.update(json.dumps([r["id"], r["prompt"], r["verifier_meta"]], sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


# =============================================================================
# Scoring and summaries
# =============================================================================


def _mean(xs: Sequence[float]) -> float:
    return round(statistics.mean(xs), 4) if xs else 0.0


def score_row(rec: Mapping[str, Any], g: Mapping[str, Any]) -> Dict[str, Any]:
    vres = verify_any_prediction(g["text"], rec["verifier_meta"])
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
        "calc_suppressed_repeats": int(g.get("calc_suppressed_repeats", 0)),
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
        "calc_suppressed_repeats": sum(r.get("calc_suppressed_repeats", 0) for r in rows),
        "problems_with_suppressed_repeat_rate": round(
            sum(r.get("calc_suppressed_repeats", 0) > 0 for r in rows) / n, 4),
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
        tiers = [*TIERS, *sorted({r["tier"] for r in srows} - set(TIERS))]  # OOD sets add their own tier
        s["by_tier"] = {t: summarize([r for r in srows if r["tier"] == t]) for t in tiers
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
    generate_fn: StreamFn,
    config: Mapping[str, Any],
    *,
    out_preds: Optional[Path],
    out_json: Optional[Path] = None,
    restart: bool = False,
    extra_result: Optional[Mapping[str, Any]] = None,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> Dict[str, Any]:
    """Score every (seed, problem) once, appending each row durably to `out_preds` as soon as it ends.

    With `out_preds` already holding rows of the same config, those (seed, id) pairs are skipped. Jobs run seed by
    seed, longest-expected problems first. The summary is rebuilt from the saved rows after every row and written
    atomically to `out_json`.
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

    by_id = {r["id"]: r for r in records}
    ordered = order_by_expected_length(records)
    jobs = [Job((seed, r["id"]), r["prompt"], sample_seed(seed, r["id"]))
            for seed in seeds for r in ordered if (seed, r["id"]) not in done]

    def on_result(job: Job, g: Dict[str, Any]) -> None:
        seed, pid = job.key
        row = score_row(by_id[pid], g)
        row["seed"] = seed
        if fout is not None:
            append_jsonl(fout, row)
        rows.append(row)
        done.add((seed, pid))
        write_summary()
        n_seed = sum(1 for s, _ in done if s == seed)
        log(json.dumps({"progress": f"{len(done)}/{total}", "seed": seed, "seed_done": f"{n_seed}/{len(records)}",
                        "id": pid, "gen_tokens": g["gen_tokens"], "elapsed_sec": round(time.perf_counter() - t0, 1)}))

    try:
        if jobs:
            generate_fn(jobs, on_result)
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
    seed: int,
    generate_fn: StreamFn,
    group_fn: GroupFn,
    config: Mapping[str, Any],
    *,
    out_path: Path,
    restart: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> Dict[str, Any]:
    """Sample `num_generations` completions per problem and append one GRPO row per usable group.

    `group_fn(rec, gens) -> (row or None, side_row, stats)`, called the moment a group's last completion ends
    (`gens` in generation order). Per group, in this order and each fsynced: the GRPO row (if any), the side row,
    then a progress record. The progress file is the source of truth on resume:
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
            "calc_suppressed_repeats": tot("calc_suppressed_repeats"),
            "out_path": str(out_path),
            "injected_spans_path": str(side_path),
        }

    by_id = {r["id"]: r for r in records}
    jobs = [Job((r["id"], g), r["prompt"], sample_seed(seed, r["id"], g))
            for r in order_by_expected_length(records) if r["id"] not in done for g in range(num_generations)]
    pending: Dict[Any, Dict[int, Dict[str, Any]]] = {}

    with out_path.open("a", encoding="utf-8") as fout, side_path.open("a", encoding="utf-8") as fside, \
            prog_path.open("a", encoding="utf-8") as fprog:

        def on_result(job: Job, gen: Dict[str, Any]) -> None:
            pid, g = job.key
            group_gens = pending.setdefault(pid, {})
            group_gens[g] = gen
            if len(group_gens) < num_generations:
                return
            del pending[pid]
            rec = by_id[pid]
            row, side, stats = group_fn(rec, [group_gens[i] for i in range(num_generations)])
            if row is not None:
                append_jsonl(fout, row)
                append_jsonl(fside, {"id": pid, **side})
            entry = {"id": pid, "written": row is not None, "stats": stats}
            append_jsonl(fprog, entry)
            progress.append(entry)
            done.add(pid)
            log(json.dumps({"progress": f"{len(done)}/{len(records)} groups",
                            "rows_written": sum(1 for p in progress if p["written"]),
                            "elapsed_sec": round(time.perf_counter() - t0, 1)}))

        if jobs:
            generate_fn(jobs, on_result)
    return summary()
