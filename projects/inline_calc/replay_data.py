"""Replay data for the `sftr` / `sftr2` model tags: self-distilled GSM8K-train solutions mixed into the SFT rows.

The geometry SFT rows are short, templated traces; a model trained on them alone learns to think briefly on everything.
Replay rows keep its normal reasoning outside geometry: the UNTRAINED base model of the same family solves GSM8K
TRAIN problems with its own long thinking (calculator off, its eval sampling, `eval_inline_calc.py --records-jsonl`),
and only graded-correct, finished answers become SFT rows in the family's native message format.

    python projects/inline_calc/replay_data.py prompts --out-dir DIR            # GSM8K train -> replay + val prompts
    python projects/inline_calc/replay_data.py build --model-family gemma-e4b --replay-dir DIR \\
        --preds DIR/<stem>.jsonl --geo-rows data-gemma4/sft_train.gemma4.jsonl  # predictions -> SFT rows + mix

`prompts` draws one seeded permutation of the GSM8K train split: the first REPLAY_N_SAMPLE questions are the replay
prompts, the next VAL_GSM8K_N a held-out validation slice for model selection (`--stage val`). Questions whose
normalized text equals a GSM8K test question, or an earlier drawn one, are skipped; the guard then asserts zero exact
overlap with the whole test split and with the OOD eval's n100 and n500 subsets, and between replay and validation
prompts, and reports word-trigram Jaccard near-duplicates in the manifest. Prompts use the GSM8K OOD eval's format.

Python 3.12 stdlib only, except `datasets` (loading GSM8K) and transformers + Halo (row lengths) inside the image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from calc_reward import split_completion
from model_formats import FAMILIES, ModelFormat, PROJECT_DIR, REPO_DIR, get_format
from ood_eval import (
    ANSWER_INSTRUCTION,
    GSM8K_CONFIG,
    GSM8K_REPO,
    GSM8K_TIER,
    GSM8K_TOL,
    build_gsm8k_records,
    parse_gsm8k_gold,
)
from run_state import read_jsonl_repair, write_json_atomic

REPLAY_N_SAMPLE = 900  # GSM8K train prompts the base model answers
REPLAY_N_KEEP = 600  # replay rows mixed into the SFT data (the first kept ones, in prompt order)
VAL_GSM8K_N = 200  # held-out GSM8K train slice for model selection, disjoint from the replay prompts
VAL_GEO_PER_TIER = 50  # generate_dataset.py's val split (n_val 150 = 50 per tier), never the test split
REPLAY_MAX_NEW_TOKENS = 4096  # replay generation and the GSM8K validation slice
REPLAY_SEED = 8_000_029  # permutation of the GSM8K train split
MIX_SEED = 8_000_031  # shuffle of geometry + replay rows
OOD_GSM8K_SIZES = (100, 500)  # GSM8K test subsets of the OOD eval (`--ood-gsm8k-n`)
NEAR_DUP_JACCARD = 0.8
REPLAY_SUBTYPE = "gsm8k_replay"

PROMPTS_FILE = "replay_prompts.jsonl"
VAL_PROMPTS_FILE = "val_gsm8k_train_prompts.jsonl"
PROMPTS_MANIFEST = "prompts_manifest.json"
REPLAY_MANIFEST = "replay_manifest.json"


class ContaminationError(ValueError):
    """Replay or validation prompts share a question with a GSM8K evaluation set."""


def replay_rows_file(fmt: ModelFormat) -> str:
    return f"replay_train.{fmt.key_prefix}.jsonl"


def mixed_rows_file(fmt: ModelFormat) -> str:
    return f"sft_train_replay.{fmt.key_prefix}.jsonl"


def val_stem_prefix(kind: str) -> str:
    """Result-file prefix of a validation set (`geo` or `gsm8k`), after the family prefix."""
    return {"geo": f"val_geo_n{3 * VAL_GEO_PER_TIER}_", "gsm8k": f"val_gsm8ktrain_n{VAL_GSM8K_N}_"}[kind]


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# =============================================================================
# GSM8K prompts and the contamination guard
# =============================================================================


def normalize_question(text: str) -> str:
    """Case, Unicode form, punctuation and whitespace folded away; numbers and words kept."""
    t = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^0-9a-z]+", " ", t).split())


def _trigrams(norm: str) -> frozenset:
    w = norm.split()
    return frozenset(zip(w, w[1:], w[2:])) if len(w) >= 3 else frozenset([tuple(w)])


def rows_sha(rows: Sequence[Mapping[str, str]]) -> str:
    """Digest of a GSM8K split as loaded (questions and answers, in order)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r["question"], r["answer"]]).encode("utf-8"))
    return h.hexdigest()[:16]


def load_gsm8k_split(split: str) -> List[Dict[str, str]]:
    """A GSM8K split from the Hugging Face Hub (cached under HF_HOME / HF_DATASETS_CACHE), in file order."""
    from datasets import load_dataset  # noqa: PLC0415 - in the Halo image only

    ds = load_dataset(GSM8K_REPO, GSM8K_CONFIG, split=split)
    return [{"question": r["question"], "answer": r["answer"]} for r in ds]


def gsm8k_train_record(idx: int, row: Mapping[str, str]) -> Dict[str, Any]:
    """An eval record of a GSM8K train row, in the OOD eval's prompt format and with its grader metadata."""
    return {"id": f"gsm8k_train_{idx:04d}", "tier": GSM8K_TIER, "subtype": GSM8K_TIER,
            "prompt": f"{row['question'].strip()}\n\n{ANSWER_INSTRUCTION}",
            "verifier_meta": {"tier": GSM8K_TIER, "gold": parse_gsm8k_gold(row["answer"]), "tol": GSM8K_TOL}}


def record_question(record: Mapping[str, Any]) -> str:
    """The GSM8K question of a record (its prompt without the answer instruction)."""
    suffix = f"\n\n{ANSWER_INSTRUCTION}"
    prompt = record["prompt"]
    if not prompt.endswith(suffix):
        raise ValueError(f"{record['id']}: prompt does not end with the GSM8K answer instruction")
    return prompt[: -len(suffix)]


def sample_train_indices(train_rows: Sequence[Mapping[str, str]], test_rows: Sequence[Mapping[str, str]],
                         n_replay: int, n_val: int, seed: int) -> Tuple[List[int], List[int], Dict[str, int]]:
    """(replay indices, validation indices, skip counts): one seeded permutation of the train split, skipping a
    question whose normalized text is a test question or was drawn before; replay first, validation next."""
    test_norm = {normalize_question(r["question"]) for r in test_rows}
    order = list(range(len(train_rows)))
    random.Random(seed).shuffle(order)
    seen: set = set()
    picked: List[int] = []
    skipped = {"test_exact": 0, "train_duplicate": 0}
    for idx in order:
        if len(picked) == n_replay + n_val:
            break
        norm = normalize_question(train_rows[idx]["question"])
        if norm in test_norm:
            skipped["test_exact"] += 1
            continue
        if norm in seen:
            skipped["train_duplicate"] += 1
            continue
        seen.add(norm)
        picked.append(idx)
    if len(picked) < n_replay + n_val:
        raise ValueError(f"only {len(picked)} usable GSM8K train questions; need {n_replay + n_val}")
    return picked[:n_replay], picked[n_replay:], skipped


def assert_no_overlap(name: str, questions: Sequence[str], ref_name: str, ref_questions: Sequence[str]) -> int:
    """Raise ContaminationError if any normalized question of `questions` is one of `ref_questions`; else the number
    of reference questions checked."""
    ref = {normalize_question(q) for q in ref_questions}
    hits = [q for q in questions if normalize_question(q) in ref]
    if hits:
        raise ContaminationError(f"{len(hits)} {name} question(s) also in {ref_name} (normalized exact match), e.g. "
                                 f"{hits[0][:120]!r}")
    return len(ref)


def near_duplicates(questions: Sequence[str], ref_questions: Sequence[str],
                    threshold: float = NEAR_DUP_JACCARD) -> Dict[str, Any]:
    """Word-trigram Jaccard of every (question, reference) pair: the pairs above `threshold` and the maximum."""
    ref = [_trigrams(normalize_question(q)) for q in ref_questions]
    pairs: List[Dict[str, Any]] = []
    best = 0.0
    for i, q in enumerate(questions):
        a = _trigrams(normalize_question(q))
        for j, b in enumerate(ref):
            inter = len(a & b)
            if not inter:
                continue
            jac = inter / len(a | b)
            best = max(best, jac)
            if jac > threshold:
                pairs.append({"index": i, "ref_index": j, "jaccard": round(jac, 4)})
    return {"threshold": threshold, "pairs_above": len(pairs), "max_jaccard": round(best, 4), "pairs": pairs[:50]}


def build_prompt_sets(train_rows: Sequence[Mapping[str, str]], test_rows: Sequence[Mapping[str, str]],
                      n_replay: int = REPLAY_N_SAMPLE, n_val: int = VAL_GSM8K_N,
                      seed: int = REPLAY_SEED) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """(replay records, validation records, manifest) with the contamination guard applied (raises on overlap)."""
    replay_idx, val_idx, skipped = sample_train_indices(train_rows, test_rows, n_replay, n_val, seed)
    replay = [gsm8k_train_record(i, train_rows[i]) for i in replay_idx]
    val = [gsm8k_train_record(i, train_rows[i]) for i in val_idx]
    rq = [record_question(r) for r in replay]
    vq = [record_question(r) for r in val]
    test_q = [r["question"] for r in test_rows]
    checked: Dict[str, int] = {"test_split": assert_no_overlap("replay", rq, "the GSM8K test split", test_q)}
    assert_no_overlap("validation", vq, "the GSM8K test split", test_q)
    for n in OOD_GSM8K_SIZES:
        if n <= len(test_rows):
            ood_q = [record_question(r) for r in build_gsm8k_records(n, rows=test_rows)]
            checked[f"ood_gsm8k_n{n}"] = assert_no_overlap("replay", rq, f"the OOD GSM8K n{n} set", ood_q)
            assert_no_overlap("validation", vq, f"the OOD GSM8K n{n} set", ood_q)
    checked["replay_prompts"] = assert_no_overlap("validation", vq, "the replay prompts", rq)
    manifest = {
        "source": {"repo": GSM8K_REPO, "config": GSM8K_CONFIG, "split": "train", "rows": len(train_rows),
                   "sha": rows_sha(train_rows)},
        "test_split": {"rows": len(test_rows), "sha": rows_sha(test_rows)},
        "seed": seed,
        "counts": {"replay": len(replay), "val": len(val)},
        "skipped": skipped,
        "contamination": {
            "normalization": "NFKC, lower case, non-alphanumerics to spaces, whitespace collapsed",
            "exact_overlap": 0,
            "reference_questions_checked": checked,
            "near_duplicates_replay_vs_test": near_duplicates(rq, test_q),
            "near_duplicates_val_vs_test": near_duplicates(vq, test_q),
            "near_duplicates_val_vs_replay": near_duplicates(vq, rq),
        },
        "code_sha": code_sha(),
    }
    return replay, val, manifest


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# =============================================================================
# Predictions -> native SFT rows -> mixed dataset
# =============================================================================


def replay_sft_row(fmt: ModelFormat, record: Mapping[str, Any], prediction: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """(native SFT row, "ok") for a canonical `<think>R</think>C` prediction, or (None, reason). The row has the keys
    of a geometry row; its assistant turn goes through `native_sft_row`, as render_sft_data.py does for those."""
    if fmt.is_mimo:
        raise ValueError("replay rows are built for the other model families only")
    if not prediction.startswith("<think>") or prediction.count("<think>") != 1 or prediction.count("</think>") != 1:
        return None, "malformed_reasoning"
    parts = split_completion(prediction)
    if parts is None:
        return None, "malformed_reasoning"
    reasoning, content = parts
    if not reasoning.strip():
        return None, "empty_reasoning"
    if not content.strip():
        return None, "empty_answer"
    row = {"id": f"replay_{record['id']}", "tier": GSM8K_TIER, "subtype": REPLAY_SUBTYPE, "prompt_style": GSM8K_TIER,
           "messages": [{"role": "user", "content": record["prompt"]},
                        {"role": "assistant", "reasoning_content": reasoning, "content": content}]}
    return fmt.native_sft_row(row), "ok"


def select_replay_rows(fmt: ModelFormat, records: Sequence[Mapping[str, Any]], preds: Sequence[Mapping[str, Any]],
                       n_keep: int, token_len: Callable[[Mapping[str, Any]], int],
                       max_length: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """The first `n_keep` usable rows in prompt order (correct, finished, closed reasoning, rendered length within
    `max_length`; Halo drops longer rows), and the count per outcome. Every prompt must have its prediction."""
    by_id = {p["id"]: p for p in preds}
    missing = [r["id"] for r in records if r["id"] not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} replay prompts have no prediction (e.g. {missing[0]}); the generation "
                           f"step did not finish")
    counts = {"sampled": len(records), "correct": 0, "finished": 0, "correct_and_finished": 0, "unfinished": 0,
              "wrong": 0, "malformed_reasoning": 0, "empty_reasoning": 0, "empty_answer": 0, "over_max_length": 0,
              "usable": 0, "kept": 0}
    kept: List[Dict[str, Any]] = []
    for rec in records:
        p = by_id[rec["id"]]
        counts["correct"] += int(bool(p["passed"]))
        counts["finished"] += int(bool(p["finished"]))
        if not p["finished"]:
            counts["unfinished"] += 1
            continue
        if not p["passed"]:
            counts["wrong"] += 1
            continue
        counts["correct_and_finished"] += 1
        row, reason = replay_sft_row(fmt, rec, p["prediction"])
        if row is None:
            counts[reason] += 1
            continue
        if token_len(row) > max_length:
            counts["over_max_length"] += 1
            continue
        counts["usable"] += 1
        if len(kept) < n_keep:
            kept.append(row)
    counts["kept"] = len(kept)
    return kept, counts


def mix_rows(geo_rows: Sequence[Dict[str, Any]], replay_rows: Sequence[Dict[str, Any]],
             seed: int = MIX_SEED) -> List[Dict[str, Any]]:
    """All geometry rows plus the replay rows, shuffled with a fixed seed. Rows must share their keys (the Hub JSON
    loader infers one schema)."""
    keys = {tuple(sorted(r)) for r in (*geo_rows, *replay_rows)}
    msg_keys = {tuple(tuple(sorted(m)) for m in r["messages"]) for r in (*geo_rows, *replay_rows)}
    if len(keys) != 1 or len(msg_keys) != 1:
        raise ValueError(f"geometry and replay rows differ in their fields: {sorted(keys)} / {sorted(msg_keys)}")
    rows = [*geo_rows, *replay_rows]
    random.Random(seed).shuffle(rows)
    return rows


def expected_sft_steps(n_rows: int, recipe: Mapping[str, Any], epochs: Optional[float] = None) -> int:
    """Optimizer steps of a single-GPU Halo SFT run on `n_rows` rows: the `test_size` share is held out (rounded
    up), each epoch is ceil(ceil(train / batch) / grad_accum) steps (Trainer's count), and the run is
    ceil(epochs x steps per epoch). Keeping `num_train_epochs` makes the step count follow the data size."""
    n_test = math.ceil(float(recipe.get("test_size") or 0) * n_rows)
    batches = math.ceil((n_rows - n_test) / int(recipe["per_device_train_batch_size"]))
    per_epoch = max(1, math.ceil(batches / int(recipe["gradient_accumulation_steps"])))
    return math.ceil(float(recipe["num_train_epochs"] if epochs is None else epochs) * per_epoch)


def halo_token_length(fmt: ModelFormat, recipe: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], int]:
    """Token count of a row as Halo's SFT data path renders it (the recipe's chat template, untruncated)."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the Halo image only

    from halo.data.chat_render import render_conversation, tokenize_rendered  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import load_chat_template  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(fmt.base_model)
    tok.chat_template = load_chat_template(str(REPO_DIR / recipe["chat_template"]))

    def count(row: Mapping[str, Any]) -> int:
        text = render_conversation(tok, row["messages"], dict(row), conversation_field="messages")
        return len(tokenize_rendered(tok, text, truncation=False, padding=False)["input_ids"])

    return count


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build(fmt: ModelFormat, replay_dir: Path, preds_path: Path, geo_rows_path: Path, n_keep: int, mix_seed: int,
          token_len: Callable[[Mapping[str, Any]], int], recipe: Mapping[str, Any]) -> Dict[str, Any]:
    """Write the replay rows, the mixed SFT rows and the manifest into `replay_dir`; return the manifest."""
    summary_path = Path(preds_path).with_suffix(".json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("complete"):
        raise RuntimeError(f"{summary_path}: the replay generation is not complete")
    records = read_jsonl(Path(replay_dir) / PROMPTS_FILE)
    prompts_manifest = json.loads((Path(replay_dir) / PROMPTS_MANIFEST).read_text(encoding="utf-8"))
    max_length = int(recipe["max_length"])
    kept, counts = select_replay_rows(fmt, records, read_jsonl_repair(Path(preds_path)), n_keep, token_len,
                                      max_length)
    if not kept:
        raise RuntimeError(f"no usable replay rows: {counts}")
    geo_rows = read_jsonl(geo_rows_path)
    mixed = mix_rows(geo_rows, kept, mix_seed)
    replay_path = Path(replay_dir) / replay_rows_file(fmt)
    mixed_path = Path(replay_dir) / mixed_rows_file(fmt)
    write_jsonl(replay_path, kept)
    write_jsonl(mixed_path, mixed)
    cfg = summary.get("config", {})
    manifest = {
        "model_family": fmt.family,
        "model": summary.get("model"),
        "sampling": {**summary.get("sampling", {}), "calc": cfg.get("calc"), "seeds": summary.get("seeds"),
                     "eval_protocol": cfg.get("protocol")},
        "prompts": prompts_manifest,
        "counts": counts,
        "n_keep_requested": n_keep,
        "short_of_n_keep": max(0, n_keep - len(kept)),
        "max_length": max_length,
        "geometry_rows": {"path": str(geo_rows_path), "rows": len(geo_rows), "sha": _sha_file(geo_rows_path)},
        "mix_seed": mix_seed,
        "files": {"replay_rows": {"path": str(replay_path), "rows": len(kept), "sha": _sha_file(replay_path)},
                  "mixed_rows": {"path": str(mixed_path), "rows": len(mixed), "sha": _sha_file(mixed_path)}},
        "expected_sft_steps": {"geometry_only_epochs_as_recipe": expected_sft_steps(len(geo_rows), recipe),
                               "mixed_epochs_as_recipe": expected_sft_steps(len(mixed), recipe),
                               "mixed_2_epochs": expected_sft_steps(len(mixed), recipe, 2.0)},
        "code_sha": code_sha(),
    }
    write_json_atomic(Path(replay_dir) / REPLAY_MANIFEST, manifest)
    return manifest


# =============================================================================
# CLI
# =============================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="GSM8K-train replay prompts and replay SFT rows.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prompts", help="replay and validation prompts from the GSM8K train split (guarded)")
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--n-replay", type=int, default=REPLAY_N_SAMPLE)
    pp.add_argument("--n-val", type=int, default=VAL_GSM8K_N)
    pp.add_argument("--seed", type=int, default=REPLAY_SEED)
    bp = sub.add_parser("build", help="replay predictions -> native SFT rows, mixed with the geometry rows")
    bp.add_argument("--model-family", choices=[f for f in FAMILIES if f != "mimo"], required=True)
    bp.add_argument("--replay-dir", type=Path, required=True)
    bp.add_argument("--preds", type=Path, required=True, help="eval_inline_calc.py --out-preds of the replay prompts")
    bp.add_argument("--geo-rows", type=Path, required=True, help="the family's native geometry SFT rows")
    bp.add_argument("--n-keep", type=int, default=REPLAY_N_KEEP)
    bp.add_argument("--mix-seed", type=int, default=MIX_SEED)
    args = ap.parse_args(argv)
    if args.cmd == "prompts":
        replay, val, manifest = build_prompt_sets(load_gsm8k_split("train"), load_gsm8k_split("test"),
                                                  args.n_replay, args.n_val, args.seed)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out_dir / PROMPTS_FILE, replay)
        write_jsonl(args.out_dir / VAL_PROMPTS_FILE, val)
        write_json_atomic(args.out_dir / PROMPTS_MANIFEST, manifest)
        print(json.dumps({k: manifest[k] for k in ("source", "counts", "skipped")}))
        return 0
    import yaml  # noqa: PLC0415 - in the Halo image only

    fmt = get_format(args.model_family)
    recipe = yaml.safe_load((PROJECT_DIR / fmt.sft_yaml).read_text(encoding="utf-8"))
    manifest = build(fmt, args.replay_dir, args.preds, args.geo_rows, args.n_keep, args.mix_seed,
                     halo_token_length(fmt, recipe), recipe)
    print(json.dumps({k: manifest[k] for k in ("counts", "short_of_n_keep", "expected_sft_steps")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
