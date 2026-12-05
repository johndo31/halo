"""Modal launcher for the inline calculator graft: data -> SFT -> merge -> offline GRPO rounds -> merge -> eval -> publish.

Runs Halo's public image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) with no extra installs and keeps
files on the Modal Volume `halo-runs` (see human-docs/modal.md). Secrets are referenced by name only:
the Modal secret `huggingface-secret` must define `HF_TOKEN` (attached to stages that upload to the Hub).

Cost safety and restartability:
- The chain runs in a small remote CPU function (`orchestrate`). Launched as a spawned call of the DEPLOYED app
  (`launch` below), the orchestrator and every GPU call it makes are independent of the local machine: the
  launcher exits at once and nothing depends on it. `modal run` (ephemeral app) is tied to the local session:
  even with `--detach`, Modal keeps only the last triggered function alive after the client disconnects, so it
  cancels the orchestrator and then its GPU call when this machine sleeps. Use it only for quick interactive runs.
- One orchestrator per step at a time: at start the orchestrator takes a lock (Modal Dict `halo-inline-calc-locks`)
  on every step key of its plan, refreshed every minute. If another live call holds one (heartbeat under 10 min
  old), it refuses before starting anything; a lock whose heartbeat is older is stale and taken over (unless the
  step call it records is still running). Each GPU step is spawned and its call id recorded in the locks, so
  `cancel` stops that step call before the orchestrator and releases the locks only after both.
- Every child command runs under a stall watchdog: no output and no progress-file update for `--stall-min`
  minutes (default 15) kills it and fails the GPU function at once. Each step has its own timeout
  (TIMEOUT_MIN; `--timeout-min` overrides it for every step of the run).
- Results are appended and fsynced per problem / rollout group, the Volume is committed every `--commit-min`
  minutes and at the end of each command, training resumes from its newest complete checkpoint, and every
  step writes a DONE marker with its config fingerprint. Rerunning a command resumes where it stopped; a
  finished step is a no-op unless `--force`; a changed config is refused instead of mixed. Eval and rollout
  configs carry the eval protocol (eval_loop.EVAL_PROTOCOL) and, for calculator arms, the repeat guard and the
  calculator semantics (calc_coprocessor.CALC_SEMANTICS), so a step finished under an older protocol or calculator is
  refused (rerun it with `--force`), never skipped as done. Calculator-off arms never call the calculator and do not
  record its semantics: a calculator change leaves them done.

Run from the repository root (README.md: resuming, monitoring), with the Python that has `modal` installed:
    modal deploy projects/inline_calc/run_modal.py              # after every code change; bakes in INLINE_CALC_GPU
    python projects/inline_calc/run_modal.py launch --stage gpucheck               # continuous-batching parity on the GPU
    python projects/inline_calc/run_modal.py launch --stage smoke                  # base model, 2 problems/tier
    python projects/inline_calc/run_modal.py launch --stage calib --calib-per-tier 10
    python projects/inline_calc/run_modal.py launch --stage data --hf-user Johndo3
    python projects/inline_calc/run_modal.py launch --stage sft-trial              # 50-step SFT + merge + mini eval
    python projects/inline_calc/run_modal.py launch --stage sft
    python projects/inline_calc/run_modal.py launch --stage grpo --round-idx 1
    python projects/inline_calc/run_modal.py launch --stage eval --model-tag sft --eval-base-seeds 1
    python projects/inline_calc/run_modal.py launch --stage ood --model-tag sft --ood-base --ood-per-tier 30  # rephrased, GSM8K
    python projects/inline_calc/run_modal.py launch --stage publish --model-tag sft --hf-user Johndo3
    python projects/inline_calc/run_modal.py launch --stage eval --model-tag grpo-r1   # after an optional GRPO round
    python projects/inline_calc/run_modal.py launch --stage all --hf-user Johndo3
Other models (model_formats.py): add `--model-family gpt-oss|gemma|gemma-e4b` to data, sft-trial, sft, smoke, calib,
quickeval, eval, ood and publish (no gpucheck, GRPO or `all`). Their steps, files and checkpoints carry the family's
prefix (`gptoss-sft`, `gptoss_final_s0_sft_on.json`, checkpoints/gptoss-sft-merged, data-gptoss/), and their step
configs the family, so no MiMo step, marker or file changes. The gpt-oss SFT steps run on a B200 (FA4 for its live
attention sinks); every other step on INLINE_CALC_GPU.
Replay data (replay_data.py, other families only; README "Replay data (sftr)"): `--stage replay` (GSM8K-train prompts,
base-model generations, replay rows mixed into the geometry rows), then `--stage sft --model-tag sftr|sftr2` (refused
until the replay stage is done), and `--stage val --model-tag <tag>` for model selection on validation data only.
On-policy rows (onpolicy_data.py, gpt-oss only; README "On-policy rejection-sampled SFT"): `--stage onpolicy` (K
calculator-on rollouts of the base model per geometry train prompt, the shortest clean correct one per prompt kept),
then `--stage sft --model-tag rft` (`rftr` with `--onpolicy-with-replay`), refused until the rows exist.
    python projects/inline_calc/run_modal.py status fc-XXXX     # running / finished / failed, plus held step locks
    python projects/inline_calc/run_modal.py cancel fc-XXXX     # cancel its GPU call, then the chain, then free locks
Interactive, tied to this machine's session (same flags):
    modal run projects/inline_calc/run_modal.py --stage smoke
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_REPO_DIR = LOCAL_PROJECT_DIR.parent.parent
# Locally the sibling module sits next to this file; in the containers it is on PYTHONPATH (image env below).
sys.path.insert(0, str(LOCAL_PROJECT_DIR))

from run_state import (  # noqa: E402
    ConfigMismatchError,
    begin_stage,
    clear_stage,
    config_fingerprint,
    finish_stage,
    resolve_adapter_dir as _resolve_adapter_dir,
    run_watched,
    stage_status,
    summarize_training_dir,
)
from eval_loop import EVAL_PROTOCOL  # noqa: E402 - pure Python; on PYTHONPATH in the image
from calc_coprocessor import CALC_SEMANTICS  # noqa: E402 - pure Python; on PYTHONPATH in the image
from graft_common import DEFAULT_CALC_REPEAT_LIMIT  # noqa: E402
from model_formats import ModelFormat, get_format, restore_export_eos  # noqa: E402 - pure Python
from replay_data import (  # noqa: E402 - pure Python
    MIX_SEED,
    PROMPTS_FILE,
    PROMPTS_MANIFEST,
    REPLAY_MANIFEST,
    REPLAY_MAX_NEW_TOKENS,
    REPLAY_N_KEEP,
    REPLAY_N_SAMPLE,
    REPLAY_SEED,
    VAL_GEO_PER_TIER,
    VAL_GSM8K_N,
    VAL_PROMPTS_FILE,
    mixed_rows_file,
    replay_rows_file,
    val_stem_prefix,
)
from onpolicy_data import (  # noqa: E402 - pure Python
    MAX_REPEATED_CALC,
    ONPOLICY_FAMILIES,
    ONPOLICY_K,
    ONPOLICY_MANIFEST,
    ONPOLICY_N,
    ONPOLICY_SEED,
    ONPOLICY_YAML,
    PROMPTS_MANIFEST as ONPOLICY_PROMPTS_MANIFEST,
    RFTR_MANIFEST,
    RFTR_MIX_SEED,
    gen_stem as onpolicy_gen_stem,
    prompts_file as onpolicy_prompts_file,
    rft_rows_file,
    rftr_rows_file,
)

BASE_MODEL = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
REPO = "/workspace"  # the Halo checkout inside the image
PROJECT = "projects/inline_calc"
VOL = "/mnt/halo"
ROOT = f"{VOL}/inline_calc"
DATA = f"{ROOT}/data"
CKPT = f"{ROOT}/checkpoints"
EVALS = f"{ROOT}/evals"
# Hub model cards: projects/inline_calc/model_cards/<repo name>/ (README.md, LICENSE files), baked into the image.
MODEL_CARDS = f"{REPO}/{PROJECT}/model_cards"
CONFIGS = f"{ROOT}/configs"
MARKERS = f"{ROOT}/markers"
SFT_DATA = f"{DATA}/sft_train.jsonl"  # written by the `data` stage
HF_SECRET_NAME = "huggingface-secret"  # Modal secret holding HF_TOKEN; never hardcode a token here
# One GPU type for every GPU stage; override for a speed comparison. RTX PRO 6000 is the default: on the same 15 smoke
# problems it generated ~180 tok/s vs ~133 tok/s on a B200, at $3.39/h vs $7.49/h.
DEFAULT_GPU = "RTX-PRO-6000"
GPU = os.environ.get("INLINE_CALC_GPU", DEFAULT_GPU)
GPU_TAG = re.sub(r"[^a-z0-9]+", "", GPU.lower()) + "_"  # smoke files and markers per GPU type, so they never collide
# Generation batch size per GPU (eval_inline_calc.py --batch-size), overridable with --batch-size. Estimate for
# MiMo-9B (qwen3_5: 8 full-attention layers, 4 KV heads x 256 dims; 24 linear-attention layers): bf16 KV cache
# 32 KiB/token -> ~0.55 GB per sequence at 16k tokens, plus ~0.05 GB fp32 recurrent state; weights ~19 GB.
# generate() keeps logits for the last position only, so prefill adds no [B, prompt_len, vocab] tensor.
BATCH_SIZE: Dict[str, int] = {"B200": 75, "H200": 48, "RTX-PRO-6000": 32, "H100": 24, "A100-80GB": 24}
DEFAULT_BATCH_SIZE = 16  # any other GPU type
# SFT GPU of a family whose training needs FA4 (gpt-oss: live attention sinks under LoRA; model_formats.train_gpu).
# The MiMo steps never use it.
TRAIN_GPU_B200 = "B200"

# Per-step wall-clock bounds in minutes; a step that hits one resumes on the next run. Estimates, not measured.
TIMEOUT_MIN: Dict[str, int] = {
    "data": 30,
    "upload": 60,
    "smoke": 45,  # base model, both arms, 2 problems per tier, 4k tokens
    "calib": 150,  # base model, both arms, N problems per tier, no practical token cap
    "eval": 360,  # one model, both calculator arms, 3 seeds x 150 problems at up to 16k tokens
    "sft": 240,  # SFT + merge
    "sft-trial": 90,  # --trial-steps (50) SFT steps + merge + both arms on 2 problems/tier at 8k tokens
    "rollouts": 360,  # 450 prompts x 8 generations at up to 8k tokens
    "grpo": 240,  # offline GRPO + merge
    "publish": 90,
    "gpucheck": 45,  # gpu_selfcheck.py: greedy/sampled parity of continuous batching (+ --hold-min if given)
    "replay-data": 30,  # replay prompts (GSM8K from the Hub) or replay rows (tokenizer only), CPU
    "replay": 240,  # base model, calculator off, 900 GSM8K train prompts at up to 4k tokens
    "val": 360,  # one model, both calculator arms, geometry val (full budget) or GSM8K-train val (4k)
    "onpolicy-data": 30,  # on-policy prompts (data-stage files) or rows (tokenizer only), CPU
    "onpolicy": 360,  # per seed container (seeds run in parallel): 600 geometry train prompts at up to 30k tokens (~3 h)
}
# Model tags trained on geometry + replay rows (`--stage sft --model-tag ...`), with their extra trainer arguments.
# `sft` and `sftr` train the recipe's 3 epochs; `sftr2` 2 epochs. Steps follow from the epochs and the data size.
REPLAY_TAGS: Dict[str, Tuple[str, ...]] = {"sftr": (), "sftr2": ("--num_train_epochs=2",)}
# Model tags trained on on-policy rows (`--stage sft --model-tag ...`, ONPOLICY_FAMILIES only) with ONPOLICY_YAML:
# `rft` on the rft rows alone, `rftr` on rft + replay rows (built with `--stage onpolicy --onpolicy-with-replay`).
ONPOLICY_TAGS = ("rft", "rftr")
ORCHESTRATOR_TIMEOUT_S = 24 * 3600  # Modal's maximum; the orchestrator only waits (0.25 CPU)

# A deploy bakes GPU into every GPU function, so each GPU type is its own deployed app: switching GPU means
# `INLINE_CALC_GPU=<type> modal deploy ...` once, then launching with the same INLINE_CALC_GPU.
# Separate Modal app from the submitted MiMo pipeline (branch work, app halo-inline-calc-<gpu>), so a deploy of
# this branch can never replace the code a running MiMo orchestrator spawns its steps from. The on-policy branch
# deploys its own app as well (`-op-`, not the multi-model branch's `-mm-`), so it can run while orchestrators of the
# `-mm-` app are live; temporary until the branches are merged. Volume, markers and locks are shared.
APP_NAME = f"halo-inline-calc-op-{GPU_TAG.rstrip('_')}"
# Step locks are shared by all GPU apps (they share the Volume, its markers and its output files).
LOCK_DICT_NAME = "halo-inline-calc-locks"
LOCK_HEARTBEAT_S = 60
LOCK_STALE_S = 10 * 60

app = modal.App(APP_NAME)

# Halo files patched in this checkout for offline-GRPO `completion_loss_mask` support (must overlay `/workspace`).
PATCHED_HALO_FILES = (
    "halo/data/collators/offline_grpo.py",
    "halo/trainers/grpo/offline/group_rows.py",
    "halo/trainers/grpo/offline/pipeline_loss.py",
    "halo/trainers/grpo/offline/trainer.py",
)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": f"{REPO}:{REPO}/{PROJECT}",
            "PYTHONUNBUFFERED": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOL}/hf",
            "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
            "TMPDIR": f"{VOL}/tmp",
            "HALO_DATA_ROOT": VOL,
            "HALO_IN_CONTAINER": "1",
            "INLINE_CALC_GPU": GPU,  # the remote orchestrator must plan with the same GPU type
        }
    )
    .add_local_dir(
        str(LOCAL_PROJECT_DIR),
        remote_path=f"{REPO}/{PROJECT}",
        ignore=["runs", "data_local", "**/__pycache__"],
    )
)
for _rel in PATCHED_HALO_FILES:
    image = image.add_local_file(str(LOCAL_REPO_DIR / _rel), remote_path=f"{REPO}/{_rel}")

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)
locks = modal.Dict.from_name(LOCK_DICT_NAME, create_if_missing=True)


# -------------------------------------------------------------------------------------------------
# Helpers (run inside the containers)
# -------------------------------------------------------------------------------------------------


def _ensure_dirs() -> None:
    # A warm container reused for the next step keeps its old Volume snapshot; reload so this call sees the
    # markers, rows and checkpoints committed since (nothing on the Volume is open at the start of a call).
    volume.reload()
    for d in (f"{VOL}/hf/datasets", f"{VOL}/tmp", DATA, CKPT, EVALS, CONFIGS, MARKERS):
        Path(d).mkdir(parents=True, exist_ok=True)


def _commit() -> None:
    os.sync()  # flush pending writes before the snapshot (Volumes v2)
    volume.commit()


def _run(cmd: List[str], opts: Dict[str, Any], progress_paths: Tuple[str, ...] = ()) -> None:
    """Run a child command under the stall watchdog, committing the Volume every `commit_min` minutes and at the end."""
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    run_watched(
        cmd,
        cwd=REPO,
        stall_seconds=float(opts["stall_min"]) * 60,
        progress_paths=[Path(p) for p in progress_paths],
        tick=_commit,
        tick_seconds=float(opts["commit_min"]) * 60,
    )
    _commit()


def _begin(key: str, cfg: Dict[str, Any], force: bool) -> Optional[str]:
    """Fingerprint of a step to run now, or None if it already finished with this config."""
    fp = config_fingerprint(cfg)
    if force:
        clear_stage(Path(MARKERS), key)
    elif stage_status(Path(MARKERS), key, fp) == "done":
        print(f"[skip] {key}: done with config {fp}", flush=True)
        return None
    begin_stage(Path(MARKERS), key, fp, cfg)
    _commit()
    return fp


def _finish(key: str, cfg: Dict[str, Any], fp: str, **extra: Any) -> None:
    finish_stage(Path(MARKERS), key, fp, cfg, **extra)
    _commit()
    print(f"[done] {key} ({fp})", flush=True)


def _file_sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _render_config(src_name: str, dst: str, dataset: str) -> str:
    """Copy a project config with its `dataset` list replaced (`dataset` cannot be overridden on the CLI)."""
    text = (Path(REPO) / PROJECT / src_name).read_text()
    new, n = re.subn(r"(?m)^dataset:\n(?:- .*\n)+", f"dataset:\n- {dataset}\n", text)
    if n != 1:
        raise RuntimeError(f"{src_name}: expected exactly one `dataset:` list")
    Path(dst).write_text(new)
    return dst


def _fmt(cfg: Dict[str, Any]) -> ModelFormat:
    """The model family of a step (MiMo when its config names none, as every MiMo step config)."""
    return get_format(cfg.get("model_family") or "mimo")


def _named(fmt: ModelFormat, name: str) -> str:
    """A checkpoint or config name for `fmt`: MiMo's names unchanged, others prefixed (`gptoss-sft`)."""
    return name if fmt.is_mimo else f"{fmt.key_prefix}-{name}"


def _data_dir(fmt: ModelFormat) -> str:
    return DATA if fmt.is_mimo else f"{DATA}-{fmt.data_key}"


def _sft_rows(fmt: ModelFormat) -> str:
    """The SFT rows a family trains on: generate_dataset.py's for MiMo, render_sft_data.py's native ones else."""
    return SFT_DATA if fmt.is_mimo else f"{_data_dir(fmt)}/sft_train.{fmt.data_key}.jsonl"


def _replay_dir(fmt: ModelFormat) -> str:
    """Replay prompts, generations and rows of one family (keyed by family: replay rows come from its base model)."""
    return f"{DATA}-{fmt.key_prefix}-replay"


def _replay_gen_stem(fmt: ModelFormat) -> str:
    return f"{fmt.key_prefix}_replay_gsm8ktrain_n{REPLAY_N_SAMPLE}_base_off"


def _onpolicy_dir(fmt: ModelFormat) -> str:
    """On-policy prompts, rollouts and rows of one family (keyed by family: the rows come from its base model)."""
    return f"{DATA}-{fmt.key_prefix}-onpolicy"


def _model_dir(tag: str, family: str = "mimo") -> str:
    """`base` -> the hub model; `sft` / `sft-trial` / `grpo-r<N>` -> the merged checkpoint on the volume."""
    fmt = get_format(family)
    if tag == "base":
        return BASE_MODEL if fmt.is_mimo else fmt.base_model
    return f"{CKPT}/{_named(fmt, tag)}-merged"


def _prepare_train_dir(out_dir: str) -> None:
    """Halo resumes from the newest complete `checkpoint-N`. A directory without one holds nothing to resume and
    would trip Halo's non-empty output_dir guard, so it is cleared."""
    p = Path(out_dir)
    if p.exists() and not any(re.fullmatch(r"checkpoint-\d+", c.name) for c in p.iterdir() if c.is_dir()):
        print(f"[train] {out_dir} has no checkpoint to resume from; starting fresh", flush=True)
        shutil.rmtree(p)


def _wipe(*paths: str) -> None:
    for p in paths:
        if Path(p).is_dir():
            shutil.rmtree(p)
        elif Path(p).exists():
            Path(p).unlink()


def _train_and_merge(
    key: str, cfg: Dict[str, Any], fp: str, train_cmd: List[str], lora: str, merged: str, opts: Dict[str, Any]
) -> str:
    """Train with `--resume_from_checkpoint=true` (newest complete checkpoint, else fresh), then merge. Training is
    skipped when its own marker says it finished with this config. Returns the adapter dir that was merged."""
    sub = f"{key}.train"
    if stage_status(Path(MARKERS), sub, fp) != "done":
        begin_stage(Path(MARKERS), sub, fp, cfg)
        _prepare_train_dir(lora)
        _run(
            [*train_cmd, f"--output_dir={lora}", "--resume_from_checkpoint=true", "--overwrite_output_dir=true"],
            opts,
            progress_paths=(lora,),
        )
        finish_stage(Path(MARKERS), sub, fp, cfg)
        _commit()
    _wipe(merged)  # a merge that did not finish (the step's DONE marker is written after it)
    adapter_dir = _resolve_adapter_dir(lora)
    _run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir, "--output_dir", merged],
         opts, progress_paths=(merged,))
    return adapter_dir


def _require_done(key: str, cfg: Dict[str, Any], what: str) -> None:
    """Raise unless step `key` finished with `cfg` (a step that is running, failed or never ran does not count)."""
    try:
        done = stage_status(Path(MARKERS), key, config_fingerprint(cfg)) == "done"
    except ConfigMismatchError as e:
        raise RuntimeError(f"{what}: step {key!r} finished with another config ({e})") from None
    if not done:
        raise RuntimeError(f"{what}: step {key!r} has not finished (no DONE marker for this config); run "
                           f"`--stage {key}` first and wait for it to complete.")


def _upload(local: str, repo_id: str, repo_type: str, private: bool, path_in_repo: Optional[str] = None,
            ignore_patterns: Optional[List[str]] = None) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - only in the image, not on the launching machine

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(f"HF_TOKEN missing: create the Modal secret '{HF_SECRET_NAME}' with HF_TOKEN.")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    if Path(local).is_dir():
        api.upload_folder(folder_path=local, repo_id=repo_id, repo_type=repo_type, ignore_patterns=ignore_patterns)
    else:
        api.upload_file(
            path_or_fileobj=local, path_in_repo=path_in_repo or Path(local).name, repo_id=repo_id, repo_type=repo_type
        )
    if not private:  # create_repo(exist_ok=True) keeps an existing repo's visibility; --public must change it
        api.update_repo_settings(repo_id, private=False, repo_type=repo_type)
    print(f"Uploaded {local} -> {repo_type}:{repo_id} ({'private' if private else 'public'})", flush=True)


# -------------------------------------------------------------------------------------------------
# Step functions: each takes its key and config from the plan, and is idempotent and resumable
# -------------------------------------------------------------------------------------------------


@app.function(image=image, cpu=4.0, volumes={VOL: volume}, timeout=TIMEOUT_MIN["data"] * 60)
def prep_data(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: generate the splits and SFT rows (deterministic, so a rerun rewrites identical files). For another
    model family (`data_key` in the config) into its own directory, then its native SFT rows (render_sft_data.py)."""
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = DATA if "data_key" not in cfg else f"{DATA}-{cfg['data_key']}"
    _run(["python", f"{PROJECT}/generate_dataset.py", "--out", out, "--n-train", str(cfg["n_train"]),
          "--n-val", str(cfg["n_val"]), "--n-test", str(cfg["n_test"])], opts)
    if "data_key" in cfg:
        _run(["python", f"{PROJECT}/render_sft_data.py", "--model-family", cfg["render_family"], "--data-dir", out],
             opts)
    _finish(key, cfg, fp)


@app.function(image=image, cpu=2.0, volumes={VOL: volume}, secrets=[hf_secret], timeout=TIMEOUT_MIN["upload"] * 60)
def upload_file(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Publish one volume file as `path_in_repo` of a Hub dataset (re-uploading overwrites)."""
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    _upload(cfg["local"], cfg["repo_id"], "dataset", cfg["private"], cfg["path_in_repo"])
    _finish(key, cfg, fp, local_sha=_file_sha(cfg["local"]))


@app.function(image=image, cpu=2.0, volumes={VOL: volume}, timeout=TIMEOUT_MIN["replay-data"] * 60)
def prep_replay_prompts(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: the seeded GSM8K-train replay and validation prompts, after the contamination guard
    (replay_data.py prompts; deterministic, so a rerun rewrites identical files)."""
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = _replay_dir(_fmt(cfg))
    _run(["python", f"{PROJECT}/replay_data.py", "prompts", "--out-dir", out, "--n-replay", str(cfg["n_replay"]),
          "--n-val", str(cfg["n_val"]), "--seed", str(cfg["seed"])], opts)
    manifest = json.loads(Path(f"{out}/{PROMPTS_MANIFEST}").read_text())
    _finish(key, cfg, fp, prompts_sha=_file_sha(f"{out}/{PROMPTS_FILE}"),
            val_prompts_sha=_file_sha(f"{out}/{VAL_PROMPTS_FILE}"), counts=manifest["counts"],
            skipped=manifest["skipped"], source=manifest["source"])


@app.function(image=image, cpu=4.0, memory=16384, volumes={VOL: volume}, secrets=[hf_secret],
              timeout=TIMEOUT_MIN["replay-data"] * 60)
def build_replay(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: the replay generations -> native SFT rows (correct, finished, within the recipe's max_length; the
    first n_keep), mixed with the family's geometry rows (replay_data.py build)."""
    fmt = _fmt(cfg)
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = _replay_dir(fmt)
    _run(["python", f"{PROJECT}/replay_data.py", "build", "--model-family", fmt.family, "--replay-dir", out,
          "--preds", f"{out}/{_replay_gen_stem(fmt)}.jsonl", "--geo-rows", _sft_rows(fmt),
          "--n-keep", str(cfg["n_keep"]), "--mix-seed", str(cfg["mix_seed"])], opts)
    manifest = json.loads(Path(f"{out}/{REPLAY_MANIFEST}").read_text())
    _finish(key, cfg, fp, counts=manifest["counts"], files=manifest["files"],
            expected_sft_steps=manifest["expected_sft_steps"])


@app.function(image=image, cpu=2.0, volumes={VOL: volume}, timeout=TIMEOUT_MIN["onpolicy-data"] * 60)
def prep_onpolicy_prompts(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: a seeded subset of the family's geometry SFT rows as eval records, with the rows' own user prompts
    (onpolicy_data.py prompts; deterministic, so a rerun rewrites identical files)."""
    fmt = _fmt(cfg)
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = _onpolicy_dir(fmt)
    _run(["python", f"{PROJECT}/onpolicy_data.py", "prompts", "--model-family", fmt.family, "--data-dir",
          _data_dir(fmt), "--out-dir", out, "--n", str(cfg["n"]), "--seed", str(cfg["seed"])], opts)
    manifest = json.loads(Path(f"{out}/{ONPOLICY_PROMPTS_MANIFEST}").read_text())
    _finish(key, cfg, fp, prompts_sha=_file_sha(f"{out}/{onpolicy_prompts_file(cfg['n'])}"),
            per_tier=manifest["per_tier"], prompt_styles=manifest["prompt_styles"])


@app.function(image=image, cpu=4.0, memory=16384, volumes={VOL: volume}, secrets=[hf_secret],
              timeout=TIMEOUT_MIN["onpolicy-data"] * 60)
def build_onpolicy(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: the K rollout files -> the shortest clean correct rollout per prompt as a native SFT row
    (onpolicy_data.py build; the length check renders under ONPOLICY_YAML)."""
    fmt = _fmt(cfg)
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = _onpolicy_dir(fmt)
    preds = [f"{out}/{onpolicy_gen_stem(fmt, cfg['n'], s)}.jsonl" for s in range(cfg["k"])]
    _run(["python", f"{PROJECT}/onpolicy_data.py", "build", "--model-family", fmt.family, "--onpolicy-dir", out,
          "--n", str(cfg["n"]), "--preds", *preds, "--max-repeated-calc", str(cfg["max_repeated_calc"])], opts)
    manifest = json.loads(Path(f"{out}/{ONPOLICY_MANIFEST}").read_text())
    _finish(key, cfg, fp, counts=manifest["counts"], files=manifest["files"],
            expected_sft_steps=manifest["expected_sft_steps"])


@app.function(image=image, cpu=2.0, volumes={VOL: volume}, timeout=TIMEOUT_MIN["onpolicy-data"] * 60)
def build_rftr(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """CPU only: rft rows + the family's replay rows, shuffled (onpolicy_data.py mix), for the `rftr` tag."""
    fmt = _fmt(cfg)
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    out = _onpolicy_dir(fmt)
    _run(["python", f"{PROJECT}/onpolicy_data.py", "mix", "--model-family", fmt.family, "--onpolicy-dir", out,
          "--replay-rows", f"{_replay_dir(fmt)}/{replay_rows_file(fmt)}", "--mix-seed", str(cfg["mix_seed"])], opts)
    manifest = json.loads(Path(f"{out}/{RFTR_MANIFEST}").read_text())
    _finish(key, cfg, fp, files=manifest["files"], expected_sft_steps=manifest["expected_sft_steps"])


def _batch_size(opts: Dict[str, Any], fmt: Optional[ModelFormat] = None) -> int:
    """`--batch-size`, else MiMo's per-GPU table, else the family's RTX PRO 6000 estimate (model_formats.py; pass
    `--batch-size` for another GPU type)."""
    if fmt is not None and not fmt.is_mimo:
        return int(opts.get("batch_size") or 0) or fmt.batch_size_rtx6000
    return int(opts.get("batch_size") or 0) or BATCH_SIZE.get(GPU, DEFAULT_BATCH_SIZE)


def _eval_arm(arm: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run one calculator arm (skipped when its marker says done) and return its summary JSON, if one exists.

    The arm appends per-problem rows to its JSONL as they finish and resumes from it on a rerun."""
    key, cfg = arm["key"], arm["cfg"]
    fmt = _fmt(cfg)
    stem = f"{arm.get('dir', EVALS)}/{arm['stem']}"
    fp = _begin(key, cfg, force)
    if fp is not None:
        cmd = ["python", f"{PROJECT}/eval_inline_calc.py", "--model", _model_dir(cfg["model_tag"], fmt.family),
               *([] if fmt.is_mimo else ["--model-family", fmt.family]),
               "--calc", cfg["calc"], "--seeds", *[str(s) for s in cfg["seeds"]],
               *_calc_guard_args(cfg),
               "--max-new-tokens", str(cfg["max_new_tokens"]),
               "--batch-size", str(_batch_size(opts, fmt)),
               "--out-json", f"{stem}.json", "--out-preds", f"{stem}.jsonl"]
        if cfg.get("records"):  # replay / validation prompts of replay_data.py; `limit` is their number
            cmd += ["--records-jsonl", cfg["records"]]
        elif cfg.get("split"):  # geometry val split, `per_tier` problems per tier
            cmd += ["--split", cfg["split"], "--per-tier", str(cfg["per_tier"])]
        elif cfg.get("test_set"):  # OOD set: `limit` is its size (per tier for rephrased, total for gsm8k)
            cmd += ["--test-set", cfg["test_set"], "--ood-limit", str(cfg["limit"])]
        elif cfg["limit"]:
            cmd += ["--limit", str(cfg["limit"])]
            if cfg["limit"] > 50:
                cmd += ["--per-tier", str(cfg["limit"])]
        if force:
            cmd.append("--restart")
        _run(cmd, opts, progress_paths=(f"{stem}.jsonl",))
        _finish(key, cfg, fp, accuracy=json.loads(Path(f"{stem}.json").read_text()).get("accuracy"))
    return json.loads(Path(f"{stem}.json").read_text()) if Path(f"{stem}.json").exists() else None


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["eval"] * 60)
def eval_arms(arms: List[Dict[str, Any]], force: bool, opts: Dict[str, Any]) -> None:
    """Score one model under one or more calculator arms in one container (one model load per arm, one image
    start)."""
    _ensure_dirs()
    for arm in arms:
        _eval_arm(arm, force, opts)


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["sft"] * 60)
def train_sft(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """SFT on the generated rows (local copy of the published dataset), then merge into a full checkpoint."""
    _train_sft(key, cfg, force, opts)


@app.function(image=image, gpu=TRAIN_GPU_B200, volumes={VOL: volume}, timeout=TIMEOUT_MIN["sft"] * 60)
def train_sft_b200(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """`train_sft` on a B200, for a family whose training needs FA4 (gpt-oss)."""
    _train_sft(key, cfg, force, opts)


def _restore_eos(merged: str, fmt: ModelFormat) -> None:
    changed = restore_export_eos(Path(merged), fmt)
    if changed:
        print(f"[merge] restored the exported eos ids in {changed} of {merged}", flush=True)


def _train_sft(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """`sft` on the geometry rows; a replay tag (`tag` in the config: sftr, sftr2) on its mixed rows (`rows`), with
    its extra trainer arguments, into its own checkpoint dirs; an on-policy tag (rft, rftr) likewise, with its own
    recipe (`sft_yaml` in the config)."""
    fmt = _fmt(cfg)
    tag = cfg.get("tag", "sft")
    rows = cfg.get("rows") or _sft_rows(fmt)
    _ensure_dirs()
    if "rows" in cfg and not Path(rows).is_file():
        raise RuntimeError(f"{key}: {rows} is missing; run `--stage replay` (sftr*) or `--stage onpolicy` (rft*) "
                           f"first.")
    lora, merged = f"{CKPT}/{_named(fmt, tag)}-lora", _model_dir(tag, fmt.family)
    if force:
        clear_stage(Path(MARKERS), f"{key}.train")
        _wipe(lora, merged)
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    sft_cfg = _render_config(cfg.get("sft_yaml") or fmt.sft_yaml, f"{CONFIGS}/{_named(fmt, tag)}.yaml", rows)
    _train_and_merge(key, cfg, fp, ["python", "scripts/training/sft.py", sft_cfg, *cfg.get("train_args", [])],
                     lora, merged, opts)
    _restore_eos(merged, fmt)
    if "rows" in cfg:
        _finish(key, cfg, fp, train=summarize_training_dir(lora))
    else:
        _finish(key, cfg, fp)


_TRIAL_EVAL_FIELDS = ("n", "accuracy", "finished_rate", "hit_limit_rate", "mean_gen_tokens", "mean_think_tokens",
                      "tokens_per_correct", "injected_token_fraction", "calc_fires", "calc_fires_per_problem",
                      "calc_suppressed_repeats")


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["sft-trial"] * 60)
def train_sft_trial(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Short SFT on the same config (`max_steps` and `save_steps` overridden) into its own `sft-trial-*` dirs and
    markers, merge through the same path as `sft`, then a mini eval of the merged model (both calculator arms).
    Exercises checkpoint save/resume and the merge before the full run; it never touches the `sft` outputs. The
    DONE marker records the steps reached, the checkpoints left, the train loss and the eval summary."""
    _train_sft_trial(key, cfg, force, opts)


@app.function(image=image, gpu=TRAIN_GPU_B200, volumes={VOL: volume}, timeout=TIMEOUT_MIN["sft-trial"] * 60)
def train_sft_trial_b200(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """`train_sft_trial` on a B200 (gpt-oss: FA4 for training; its mini eval runs eager on the same GPU)."""
    _train_sft_trial(key, cfg, force, opts)


def _train_sft_trial(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    fmt = _fmt(cfg)
    rows = _sft_rows(fmt)
    _ensure_dirs()
    data_key = "data" if fmt.is_mimo else f"data-{fmt.data_key}"
    _require_done(data_key, cfg["data"], "sft-trial needs the SFT rows of the data stage")
    if not Path(rows).is_file():
        raise RuntimeError(f"sft-trial: {rows} is missing although the data stage is marked done; rerun "
                           f"`--stage data --force`.")
    lora, merged = f"{CKPT}/{_named(fmt, 'sft-trial')}-lora", _model_dir("sft-trial", fmt.family)
    arms = cfg["eval_arms"]
    if force:
        for k in (f"{key}.train", *[a["key"] for a in arms]):
            clear_stage(Path(MARKERS), k)
        _wipe(lora, merged)
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    trial_cfg = _render_config(fmt.sft_yaml, f"{CONFIGS}/{_named(fmt, 'sft_trial')}.yaml", rows)
    cmd = ["python", "scripts/training/sft.py", trial_cfg, f"--max_steps={cfg['max_steps']}",
           f"--save_steps={cfg['save_steps']}"]
    adapter_dir = _train_and_merge(key, cfg, fp, cmd, lora, merged, opts)
    _restore_eos(merged, fmt)
    train = {**summarize_training_dir(lora), "merged_adapter": Path(adapter_dir).name,
             "max_steps_requested": cfg["max_steps"]}
    print(f"[sft-trial] training: {json.dumps(train)}", flush=True)
    evals: Dict[str, Any] = {}
    for arm in arms:
        res = _eval_arm(arm, force, opts) or {}
        per_seed = (res.get("per_seed") or [{}])[0]
        evals[arm["cfg"]["calc"]] = {"complete": res.get("complete"),
                                     **{k: per_seed.get(k) for k in _TRIAL_EVAL_FIELDS}}
    print(f"[sft-trial] eval: {json.dumps(evals)}", flush=True)
    _finish(key, cfg, fp, train=train, eval=evals)


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["rollouts"] * 60)
def grpo_rollouts(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Scored rollouts of the previous merged policy, appended per prompt group (resumable)."""
    _ensure_dirs()
    init = _model_dir(cfg["init_tag"])
    if not Path(init).exists():
        raise RuntimeError(f"Missing initial policy {init}: run the previous stage first.")
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    rollouts = cfg["rollouts"]
    cmd = ["python", f"{PROJECT}/eval_inline_calc.py", "--model", init, "--calc", "on", "--split", "train",
           "--per-tier", str(cfg["per_tier"]), "--num-generations", str(cfg["num_generations"]),
           "--max-new-tokens", str(cfg["max_new_tokens"]), "--seeds", str(cfg["seed"]),
           "--batch-size", str(_batch_size(opts)), "--dump-offline-grpo", rollouts, "--train-phrasing",
           *_calc_guard_args(cfg)]
    if force:
        cmd.append("--restart")
    _run(cmd, opts, progress_paths=(str(Path(rollouts).with_suffix(".progress.jsonl")),))
    _finish(key, cfg, fp, rollouts_sha=_file_sha(rollouts))


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["grpo"] * 60)
def grpo_train(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """One offline GRPO round from the previous merged policy on its own rollout file, then merge."""
    _ensure_dirs()
    r = cfg["round_idx"]
    lora, merged = f"{CKPT}/grpo-r{r}-lora", _model_dir(f"grpo-r{r}")
    if force:
        clear_stage(Path(MARKERS), f"{key}.train")
        _wipe(lora, merged)
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    init = _model_dir(cfg["init_tag"])
    grpo_cfg = _render_config("grpo_mimo_9b.yaml", f"{CONFIGS}/grpo_r{r}.yaml", cfg["rollouts"])
    cmd = ["python", "scripts/training/grpo/offline.py", grpo_cfg, f"--model_name_or_path={init}"]
    _train_and_merge(key, cfg, fp, cmd, lora, merged, opts)
    _finish(key, cfg, fp)


@app.function(image=image, cpu=4.0, memory=65536, volumes={VOL: volume}, secrets=[hf_secret],
              timeout=TIMEOUT_MIN["publish"] * 60)
def publish(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Upload a merged checkpoint (with the base tokenizer and chat template) as <hf_user>/inline-calc-mimo-9b-<tag>
    (other families: <hf_user>/<hf_model_prefix>-<tag>, e.g. inline-calc-gptoss-20b-sft)."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - only in the image

    fmt = _fmt(cfg)
    _ensure_dirs()
    fp = _begin(key, cfg, force)
    if fp is None:
        return
    model_dir = _model_dir(cfg["model_tag"], fmt.family)
    if not Path(model_dir).exists():
        raise RuntimeError(f"Missing {model_dir}")
    if not (Path(model_dir) / "tokenizer_config.json").exists():
        AutoTokenizer.from_pretrained(BASE_MODEL if fmt.is_mimo else fmt.base_model).save_pretrained(model_dir)
    name = f"{fmt.hf_model_prefix}-{cfg['model_tag']}"
    card = Path(MODEL_CARDS) / name
    if not (card / "README.md").is_file():
        raise RuntimeError(f"Missing {card}/README.md: add the card under {PROJECT}/model_cards/ and redeploy")
    repo_id = f"{cfg['hf_user']}/{name}"
    # Weights first, into a private repo; the merge's stub README.md (tags: halo) and adapter config stay out.
    # The card goes last, so --public makes the repo visible only once the card is in it.
    _upload(model_dir, repo_id, "model", True, ignore_patterns=["README.md", "original_adapter_config/*", "training_provenance.json"])
    _upload(str(card), repo_id, "model", cfg["private"])
    tag = cfg["model_tag"]
    pre = "" if fmt.is_mimo else f"{fmt.key_prefix}_"
    print(json.dumps({p.name: json.loads(p.read_text()).get("accuracy")
                      for p in Path(EVALS).glob(f"{pre}{tag}_*.json")}))
    _finish(key, cfg, fp)


def _gpucheck_paths() -> Tuple[str, str]:
    """(self-check report, hold heartbeat file) for this GPU type."""
    stem = f"{EVALS}/gpucheck_{GPU_TAG.rstrip('_')}"
    return f"{stem}.json", f"{stem}_hold.json"


def _hold(minutes: float, path: str) -> None:
    """Keep this GPU call alive for `minutes`, printing and committing a heartbeat every minute, so `cancel` and
    unattended running (local machine asleep) can be tested: the heartbeat file shows how far the hold got."""
    from run_state import write_json_atomic  # noqa: PLC0415

    t0 = time.time()
    end = t0 + minutes * 60
    state: Dict[str, Any] = {"call_id": modal.current_function_call_id(), "hold_min": minutes, "started_unix": t0,
                             "planned_end_unix": end, "beats": 0, "completed": False}
    while True:
        now = time.time()
        state.update(beats=state["beats"] + 1, last_beat_unix=now,
                     last_beat_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
        write_json_atomic(Path(path), state)
        _commit()
        print(f"[hold] heartbeat {state['beats']} at {state['last_beat_utc']}: GPU step alive, "
              f"{max(0.0, end - now) / 60:.1f} min left", flush=True)
        if now >= end:
            break
        time.sleep(min(60.0, end - now))
    state["completed"] = True
    write_json_atomic(Path(path), state)
    _commit()
    print(f"[hold] done after {(time.time() - t0) / 60:.1f} min", flush=True)


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=TIMEOUT_MIN["gpucheck"] * 60)
def gpucheck(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    _gpucheck_step(key, cfg, force, opts)


def _gpucheck_step(key: str, cfg: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Run gpu_selfcheck.py (report on the volume; a failed check fails the step), then hold the GPU call for
    `opts["hold_min"]` minutes if asked. The hold also runs after a failed check (report saved first), so the
    unattended-run and cancel tests do not depend on the check passing; the failure is raised after the hold. The
    marker key carries the code fingerprint, so a code change reruns it."""
    _ensure_dirs()
    report, hold_file = _gpucheck_paths()
    hold = float(opts.get("hold_min") or 0)
    failure: Optional[Exception] = None
    fp = _begin(key, cfg, force)
    if fp is not None:
        cmd = ["python", f"{PROJECT}/gpu_selfcheck.py", "--out", report,
               "--max-new-tokens", str(cfg["max_new_tokens"]), "--model", cfg["model"]]
        try:
            _run(cmd, opts, progress_paths=(report,))
        except BaseException as e:
            try:
                _commit()  # keep the partial report: it says what failed
            except Exception as ce:  # noqa: BLE001
                print(f"[gpucheck] commit after failure failed: {ce}", flush=True)
            if hold <= 0 or not isinstance(e, Exception):  # no hold asked, or interrupted/cancelled: stop here
                raise
            print(f"[gpucheck] self-check failed ({e!r}); holding {hold} min before raising it", flush=True)
            failure = e
        else:
            rep = json.loads(Path(report).read_text())
            _finish(key, cfg, fp, passed=rep.get("passed"), failures=rep.get("failures"),
                    warnings=rep.get("warnings"))
    if hold > 0:
        _hold(hold, hold_file)
    if failure is not None:
        raise failure


# -------------------------------------------------------------------------------------------------
# Plan and orchestrator
# -------------------------------------------------------------------------------------------------


def _protocol_cfg(calc: str, repeat_limit: int = DEFAULT_CALC_REPEAT_LIMIT) -> Dict[str, Any]:
    """What decides an eval or rollout row besides the step's own settings: the eval protocol and, for a calculator
    arm, the repeat guard and the calculator semantics (off-arm rows depend on neither, as in
    eval_inline_calc.run_config). Part of the step config, so a DONE marker written under another protocol, guard or
    calculator no longer matches: the step is refused (rerun with `--force`) instead of being skipped as done.
    `calc_semantics` is added only for calculator arms (no key at all when off), so off-arm configs and their DONE
    markers are unchanged by a calculator change."""
    on = calc != "off"
    return {"eval_protocol": EVAL_PROTOCOL,
            "calc_repeat_guard": (repeat_limit > 0) if on else None,
            "calc_repeat_limit": repeat_limit if on else None,
            **({"calc_semantics": CALC_SEMANTICS} if on else {})}


def _calc_guard_args(cfg: Dict[str, Any]) -> List[str]:
    """Pass the repeat limit the step config records, so the run cannot differ from its fingerprint."""
    limit = cfg.get("calc_repeat_limit")
    return [] if limit is None else ["--calc-repeat-limit", str(limit)]


def _family_cfg(fmt: ModelFormat, formats_sha: str) -> Dict[str, Any]:
    """Step-config fields of a non-MiMo family (none for MiMo, so its fingerprints stay as they were)."""
    return {} if fmt.is_mimo else {"model_family": fmt.family, "formats_sha": formats_sha}


def _eval_step(model_tag: str, calcs: List[str], seeds: List[int], limit: int, max_new_tokens: int, bench_sha: str,
               prefix: str = "", kind: str = "eval", test_set: str = "geo", ood_sha: str = "",
               fmt: Optional[ModelFormat] = None, formats_sha: str = "") -> Dict[str, Any]:
    # A geo step's config has no test-set fields, so its fingerprint (and existing DONE markers) stay as they were.
    ood = {"test_set": test_set, "ood_sha": ood_sha} if test_set != "geo" else {}
    fmt = fmt or get_format("mimo")
    fam = _family_cfg(fmt, formats_sha)
    arms = []
    for calc in calcs:
        cfg = {"model_tag": model_tag, "calc": calc, "seeds": seeds, "limit": limit, "max_new_tokens": max_new_tokens,
               "bench_sha": bench_sha, **_protocol_cfg(calc), **ood, **fam}
        stem = f"{'' if fmt.is_mimo else fmt.key_prefix + '_'}{prefix}{model_tag}_{calc}"
        arms.append({"key": f"{kind}-{stem}", "cfg": cfg, "stem": stem})
    return {"fn": "eval_arms", "kind": kind, "arms": arms}


def build_plan(stage: str, p: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The ordered steps of a stage, each {"fn", "kind", "key", "cfg"} (eval steps carry "arms" instead)."""
    hf_user, private = p["hf_user"], p["private"]
    hold_min = float(p.get("hold_min") or 0)
    if hold_min < 0 or (hold_min and stage != "gpucheck"):
        raise SystemExit("--hold-min applies to --stage gpucheck only, and must be >= 0")
    try:
        fmt = get_format(p.get("model_family"))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if not fmt.is_mimo and stage in ("gpucheck", "grpo", "all"):
        raise SystemExit(f"--stage {stage} is implemented for --model-family mimo only")
    if fmt.is_mimo and (stage in ("replay", "val") or p.get("model_tag") in REPLAY_TAGS):
        raise SystemExit(f"--stage {stage} / --model-tag {p.get('model_tag')}: replay data and validation are "
                         f"implemented for the other model families only (--model-family gpt-oss|gemma|gemma-e4b)")
    if fmt.family not in ONPOLICY_FAMILIES and (stage == "onpolicy" or p.get("model_tag") in ONPOLICY_TAGS):
        raise SystemExit(f"--stage {stage} / --model-tag {p.get('model_tag')}: on-policy rows (rft) are implemented "
                         f"for --model-family {'|'.join(ONPOLICY_FAMILIES)} only")
    fam = _family_cfg(fmt, p.get("formats_sha", ""))
    kp = "" if fmt.is_mimo else f"{fmt.key_prefix}-"  # step-key prefix of a non-MiMo family
    budget = fmt.max_new_tokens  # MiMo: 30000, as before
    # The generator digests make a finished data or eval step stale (refused, rerun with --force) when the
    # benchmark changes, instead of being skipped as done with problems from an older benchmark.
    # phrasing_sha: the training prompt wordings (train_phrasing.py) of the SFT rows and of the rollout prompts.
    data_cfg = {"n_train": 1200, "n_val": 150, "n_test": 150, "bench_sha": p["bench_sha"], "gen_sha": p["gen_sha"],
                "phrasing_sha": p["phrasing_sha"]}
    data_key = "data"
    if not fmt.is_mimo:  # native rows of the family's data_key (shared by the Gemma 4 sizes): own dir, key and config
        data_cfg = {**data_cfg, "data_key": fmt.data_key, "render_family": "gpt-oss" if fmt.data_key == "gptoss"
                    else "gemma", "render_sha": p.get("render_sha", ""), "formats_sha": p.get("formats_sha", "")}
        data_key = f"data-{fmt.data_key}"
    data = [{"fn": "prep_data", "kind": "data", "key": data_key, "cfg": data_cfg}]
    if hf_user:
        upload_key = f"upload-sft-data-{hf_user}" if fmt.is_mimo else f"upload-sft-data-{fmt.data_key}-{hf_user}"
        data.append({"fn": "upload_file", "kind": "upload", "key": upload_key,
                     "cfg": {"local": _sft_rows(fmt), "repo_id": f"{hf_user}/{fmt.hf_dataset}",
                             "path_in_repo": "data/train.jsonl", "private": private, "data": data_cfg}})
    b200 = fmt.train_gpu == TRAIN_GPU_B200
    sft_yaml_sha = p["sft_yaml_sha"] if fmt.is_mimo else p.get("yaml_shas", {}).get(fmt.sft_yaml, "")
    sft = [{"fn": "train_sft_b200" if b200 else "train_sft", "kind": "sft", "key": f"{kp}sft",
            "cfg": {"data": data_cfg, "yaml_sha": sft_yaml_sha, **fam}}]

    def grpo(r: int) -> List[Dict[str, Any]]:
        init_tag = "sft" if r == 1 else f"grpo-r{r - 1}"
        roll = {"round_idx": r, "init_tag": init_tag, "per_tier": 150, "num_generations": 8, "max_new_tokens": 8192,
                "seed": 100 + r, "rollouts": f"{DATA}/offline_grpo_r{r}.jsonl", "bench_sha": p["bench_sha"],
                "phrasing_sha": p["phrasing_sha"],
                **_protocol_cfg("on")}
        steps = [{"fn": "grpo_rollouts", "kind": "rollouts", "key": f"rollouts-r{r}", "cfg": roll}]
        if hf_user:
            steps.append({"fn": "upload_file", "kind": "upload", "key": f"upload-grpo-r{r}-{hf_user}",
                          "cfg": {"local": roll["rollouts"], "repo_id": f"{hf_user}/inline-calc-grpo-r{r}",
                                  "path_in_repo": "data/train.jsonl", "private": private, "rollout_cfg": roll}})
        steps.append({"fn": "grpo_train", "kind": "grpo", "key": f"grpo-r{r}",
                      "cfg": {"round_idx": r, "init_tag": init_tag, "rollouts": roll["rollouts"],
                              "rollout_cfg": roll, "yaml_sha": p["grpo_yaml_sha"]}})
        return steps

    # Replay data (other families): prompts (CPU), base-model generations (GPU), rows + mix (CPU), optional upload.
    # The prompt sampling is pinned by REPLAY_SEED and the sizes, not by the code digest, so an edit of replay_data.py
    # never invalidates the GPU generations; the rows step carries the digest.
    replay_dir = "" if fmt.is_mimo else _replay_dir(fmt)
    prompts_cfg = {"n_replay": REPLAY_N_SAMPLE, "n_val": VAL_GSM8K_N, "seed": REPLAY_SEED, "source": "gsm8k-train",
                   **fam}
    prompts_req = {"key": f"{kp}replay-prompts", "cfg": prompts_cfg}
    gen_arm: Dict[str, Any] = {}
    replay_build: Dict[str, Any] = {}
    if not fmt.is_mimo:
        gen_cfg = {"model_tag": "base", "calc": "off", "seeds": [0], "limit": REPLAY_N_SAMPLE,
                   "max_new_tokens": REPLAY_MAX_NEW_TOKENS, "records": f"{replay_dir}/{PROMPTS_FILE}",
                   "prompts": prompts_cfg, **_protocol_cfg("off"), **fam}
        gen_arm = {"key": f"replay-{_replay_gen_stem(fmt)}", "cfg": gen_cfg, "stem": _replay_gen_stem(fmt),
                   "dir": replay_dir}
        replay_build = {"fn": "build_replay", "kind": "replay-data", "key": f"{kp}replay-build",
                        "cfg": {"gen": gen_cfg, "data": data_cfg, "n_keep": REPLAY_N_KEEP, "mix_seed": MIX_SEED,
                                "yaml_sha": sft_yaml_sha, "replay_sha": p.get("replay_sha", ""), **fam},
                        "requires": [{"key": data_key, "cfg": data_cfg}, {"key": gen_arm["key"], "cfg": gen_cfg}]}

    def replay() -> List[Dict[str, Any]]:
        steps = [{"fn": "prep_replay_prompts", "kind": "replay-data", **prompts_req},
                 {"fn": "eval_arms", "kind": "replay", "arms": [gen_arm], "requires": [prompts_req]},
                 replay_build]
        if hf_user:
            steps.append({"fn": "upload_file", "kind": "upload",
                          "key": f"upload-sft-replay-data-{fmt.key_prefix}-{hf_user}",
                          "cfg": {"local": f"{replay_dir}/{mixed_rows_file(fmt)}",
                                  "repo_id": f"{hf_user}/inline-calc-sft-{fmt.key_prefix}-replay",
                                  "path_in_repo": "data/train.jsonl", "private": private,
                                  "replay": replay_build["cfg"]}})
        return steps

    def sft_replay(tag: str) -> List[Dict[str, Any]]:
        """SFT on geometry + replay rows: the recipe unchanged except the dataset and the tag's trainer arguments.
        Refused until the replay rows exist (`requires`), so two tags never both run the replay steps."""
        cfg = {"tag": tag, "data": data_cfg, "replay": replay_build["cfg"],
               "rows": f"{replay_dir}/{mixed_rows_file(fmt)}", "train_args": list(REPLAY_TAGS[tag]),
               "yaml_sha": sft_yaml_sha, **fam}
        return [{"fn": "train_sft_b200" if b200 else "train_sft", "kind": "sft", "key": f"{kp}{tag}", "cfg": cfg,
                 "requires": [{"key": replay_build["key"], "cfg": replay_build["cfg"]}]}]

    def val(tags: List[str]) -> List[Dict[str, Any]]:
        """Model selection on validation data only: geometry val split (full budget) and the held-out GSM8K train
        slice (4k), both calculator arms, one seed. Never a test set."""
        steps = []
        for tag in dict.fromkeys(tags):
            geo, gsm = [], []
            for calc in ("off", "on"):
                geo_cfg = {"model_tag": tag, "calc": calc, "seeds": [0], "limit": 0, "split": "val",
                           "per_tier": VAL_GEO_PER_TIER, "max_new_tokens": budget, "bench_sha": p["bench_sha"],
                           **_protocol_cfg(calc), **fam}
                gsm_cfg = {"model_tag": tag, "calc": calc, "seeds": [0], "limit": VAL_GSM8K_N,
                           "max_new_tokens": REPLAY_MAX_NEW_TOKENS, "records": f"{replay_dir}/{VAL_PROMPTS_FILE}",
                           "prompts": prompts_cfg, **_protocol_cfg(calc), **fam}
                for arms, kind, cfg in ((geo, "geo", geo_cfg), (gsm, "gsm8k", gsm_cfg)):
                    stem = f"{fmt.key_prefix}_{val_stem_prefix(kind)}{tag}_{calc}"
                    arms.append({"key": f"val-{stem}", "cfg": cfg, "stem": stem})
            steps += [{"fn": "eval_arms", "kind": "val", "arms": geo},
                      {"fn": "eval_arms", "kind": "val", "arms": gsm, "requires": [prompts_req]}]
        return steps

    # On-policy rows (ONPOLICY_FAMILIES): prompts (CPU), K rollout seeds of the base model with the calculator on under
    # the eval protocol (GPU, one arm per seed run in parallel; more seeds later add arms), selection (CPU), optional rft + replay
    # mix and upload. As for replay, prompts and rollouts carry no code digest of onpolicy_data.py; the build does.
    onpolicy_on = fmt.family in ONPOLICY_FAMILIES
    op_dir = _onpolicy_dir(fmt) if onpolicy_on else ""
    op_n = int(ONPOLICY_N if p.get("onpolicy_n") is None else p["onpolicy_n"])
    op_k = int(ONPOLICY_K if p.get("onpolicy_k") is None else p["onpolicy_k"])
    op_prompts: Dict[str, Any] = {}
    op_arms: List[Dict[str, Any]] = []
    op_build: Dict[str, Any] = {}
    rftr_build: Dict[str, Any] = {}
    if onpolicy_on:
        if not 1 <= op_n <= data_cfg["n_train"] or op_k < 1:
            raise SystemExit(f"--onpolicy-n must be in 1..{data_cfg['n_train']} and --onpolicy-k >= 1")
        op_prompts = {"key": f"{kp}onpolicy-prompts",
                      "cfg": {"n": op_n, "seed": ONPOLICY_SEED, "source": "geo-train-sft-rows", "data": data_cfg,
                              **fam}}
        for seed in range(op_k):
            gcfg = {"model_tag": "base", "calc": "on", "seeds": [seed], "limit": op_n, "max_new_tokens": budget,
                    "records": f"{op_dir}/{onpolicy_prompts_file(op_n)}", "prompts": op_prompts["cfg"],
                    **_protocol_cfg("on"), **fam}
            stem = onpolicy_gen_stem(fmt, op_n, seed)
            op_arms.append({"key": f"onpolicy-{stem}", "cfg": gcfg, "stem": stem, "dir": op_dir})
        op_build = {"fn": "build_onpolicy", "kind": "onpolicy-data", "key": f"{kp}onpolicy-build",
                    "cfg": {"gens": [a["cfg"] for a in op_arms], "n": op_n, "k": op_k,
                            "max_repeated_calc": MAX_REPEATED_CALC, "sft_yaml": ONPOLICY_YAML,
                            "yaml_sha": p.get("onpolicy_yaml_sha", ""), "onpolicy_sha": p.get("onpolicy_sha", ""),
                            **fam},
                    "requires": [{"key": a["key"], "cfg": a["cfg"]} for a in op_arms]}
        rftr_build = {"fn": "build_rftr", "kind": "onpolicy-data", "key": f"{kp}rftr-build",
                      "cfg": {"onpolicy": op_build["cfg"], "replay": replay_build["cfg"], "mix_seed": RFTR_MIX_SEED,
                              "onpolicy_sha": p.get("onpolicy_sha", ""), **fam},
                      "requires": [{"key": op_build["key"], "cfg": op_build["cfg"]},
                                   {"key": replay_build["key"], "cfg": replay_build["cfg"]}]}

    def onpolicy() -> List[Dict[str, Any]]:
        steps = [{"fn": "prep_onpolicy_prompts", "kind": "onpolicy-data", **op_prompts,
                  "requires": [{"key": data_key, "cfg": data_cfg}]}]
        # One step, one arm per seed, each arm in its own GPU container at the same time (`parallel`): ~1/K the wall
        # time at the same GPU cost. Each seed keeps its own key, files and DONE marker, so a relaunch runs only the
        # unfinished ones.
        steps.append({"fn": "eval_arms", "kind": "onpolicy", "arms": op_arms, "parallel": True,
                      "requires": [{"key": op_prompts["key"], "cfg": op_prompts["cfg"]}]})
        steps.append(op_build)
        if p.get("onpolicy_with_replay"):
            steps.append(rftr_build)
        if hf_user:
            uploads = [("rft", op_build, rft_rows_file(fmt), "onpolicy")]
            if p.get("onpolicy_with_replay"):
                uploads.append(("rftr", rftr_build, rftr_rows_file(fmt), "onpolicy-replay"))
            for tag, build, rows_file, suffix in uploads:
                steps.append({"fn": "upload_file", "kind": "upload",
                              "key": f"upload-sft-{tag}-data-{fmt.key_prefix}-{hf_user}",
                              "cfg": {"local": f"{op_dir}/{rows_file}",
                                      "repo_id": f"{hf_user}/inline-calc-sft-{fmt.key_prefix}-{suffix}",
                                      "path_in_repo": "data/train.jsonl", "private": private, tag: build["cfg"]},
                              "requires": [{"key": build["key"], "cfg": build["cfg"]}]})
        return steps

    def sft_onpolicy(tag: str) -> List[Dict[str, Any]]:
        """SFT on the on-policy rows with ONPOLICY_YAML (the recipe at max_length 16384, effective batch 16) and the
        recipe's epochs. Refused until the rows exist (`requires`)."""
        build = op_build if tag == "rft" else rftr_build
        rows = f"{op_dir}/{rft_rows_file(fmt) if tag == 'rft' else rftr_rows_file(fmt)}"
        cfg = {"tag": tag, "rows": rows, "onpolicy": build["cfg"], "train_args": [], "sft_yaml": ONPOLICY_YAML,
               "yaml_sha": p.get("onpolicy_yaml_sha", ""), **fam}
        return [{"fn": "train_sft_b200" if b200 else "train_sft", "kind": "sft", "key": f"{kp}{tag}", "cfg": cfg,
                 "requires": [{"key": build["key"], "cfg": build["cfg"]}]}]

    full = {"seeds": [0, 1, 2], "limit": 0, "max_new_tokens": budget, "bench_sha": p["bench_sha"]}  # near the full context: no cap decides the score
    ev = {"fmt": fmt, "formats_sha": p.get("formats_sha", "")}  # every eval step of this family

    def ood(tags: List[str]) -> List[Dict[str, Any]]:
        """Both calculator arms on the rephrased and GSM8K sets (ood_eval.py), one seed, full budget, per model."""
        n_reph, n_gsm = int(p.get("ood_per_tier") or 0), int(p.get("ood_gsm8k_n") or 0)
        if n_reph < 1 or n_gsm < 1:
            raise SystemExit("--ood-per-tier and --ood-gsm8k-n must be >= 1")
        steps = []
        for tag in dict.fromkeys(tags):
            steps.append(_eval_step(tag, ["off", "on"], [0], n_reph, budget, p["bench_sha"],
                                    prefix=f"ood_rephrased_n{n_reph}_", test_set="rephrased", ood_sha=p["ood_sha"],
                                    **ev))
            steps.append(_eval_step(tag, ["off", "on"], [0], n_gsm, budget, p["bench_sha"],
                                    prefix=f"ood_gsm8k_n{n_gsm}_", test_set="gsm8k", ood_sha=p["ood_sha"], **ev))
        return steps
    if stage == "calib":
        # Difficulty calibration on the base model before any training; budget near the full context so the
        # cap does not decide the score (finish rate and lengths are reported per problem).
        n = int(p["calib_per_tier"])
        if n < 1:
            raise SystemExit("--calib-per-tier must be >= 1")
        return [_eval_step("base", ["off", "on"], [0], n, budget, p["bench_sha"], prefix=f"calib_n{n}_{GPU_TAG}",
                           kind="calib", **ev)]
    if stage == "smoke":
        n = int(p["smoke_per_tier"])
        if n < 1:
            raise SystemExit("--smoke-per-tier must be >= 1")
        return [_eval_step("base", ["off", "on"], [0], n, 4096, p["bench_sha"], prefix=f"smoke_n{n}_{GPU_TAG}",
                           kind="smoke", **ev)]
    if stage == "gpucheck":
        # Keyed by the code it checks (and the GPU type): a finished check is skipped until that code changes;
        # `--force` reruns it. The plain `lock` key keeps two checks of one GPU type from running at once.
        # With --hold-min the step always starts (a done check is skipped inside it, then the GPU call holds).
        gpu = GPU_TAG.rstrip("_")
        cfg = {"gpu": GPU, "model": BASE_MODEL, "max_new_tokens": 768, "code_sha": p["gpucheck_sha"]}
        return [{"fn": "gpucheck", "kind": "gpucheck", "key": f"gpucheck-{gpu}-{p['gpucheck_sha']}",
                 "lock": f"gpucheck-{gpu}", "cfg": cfg, "always_start": hold_min > 0,
                 "extra_timeout_min": math.ceil(hold_min) + (2 if hold_min else 0)}]
    if stage == "data":
        return data
    if stage == "sft":
        if p.get("model_tag") in ONPOLICY_TAGS:
            return sft_onpolicy(p["model_tag"])
        return sft_replay(p["model_tag"]) if p.get("model_tag") in REPLAY_TAGS else sft
    if stage == "onpolicy":
        return onpolicy()
    if stage == "replay":
        return replay()
    if stage == "val":
        tag = p["model_tag"]
        return val([tag, "base"] if p.get("val_base") else [tag])
    if stage == "sft-trial":
        n = int(p["trial_steps"])
        if n < 2:
            raise SystemExit("--trial-steps must be >= 2")
        # Two or more saves inside the trial (every 20 steps at the default 50), so save, rotation (save_total_limit)
        # and resume are exercised; whether step `n` itself is saved at train end shows in the DONE marker.
        save_steps = min(20, n // 2)
        arms = _eval_step("sft-trial", ["off", "on"], [0], 2, 8192, p["bench_sha"], prefix="sfttrial_",
                          kind="sft-trial-eval", **ev)["arms"]
        cfg = {"data": data_cfg, "yaml_sha": sft_yaml_sha, "max_steps": n, "save_steps": save_steps,
               "eval_arms": arms, **fam}
        return [{"fn": "train_sft_trial_b200" if b200 else "train_sft_trial", "kind": "sft-trial",
                 "key": f"{kp}sft-trial", "cfg": cfg, "arms": arms, "requires": [{"key": data_key, "cfg": data_cfg}]}]
    if stage == "grpo":
        return grpo(int(p["round_idx"]))
    if stage == "quickeval":
        # A first look at one model: both calculator arms, N problems per tier, one seed, full budget.
        n = int(p.get("quick_per_tier") or 0)
        if n < 1:
            raise SystemExit("--quick-per-tier must be >= 1")
        return [_eval_step(p["model_tag"], ["off", "on"], [0], n, budget, p["bench_sha"], prefix=f"quick_n{n}_",
                           kind="eval", **ev)]
    if stage == "ood":
        return ood(["base", p["model_tag"]] if p.get("ood_base") else [p["model_tag"]])
    if stage == "eval":
        # One step per (model, seed): a later run with more base seeds adds steps and skips the finished ones,
        # instead of changing (and invalidating) a multi-seed arm. The trained model runs first: it is cheap.
        def per_seed(tag: str, n: int) -> List[Dict[str, Any]]:
            return [_eval_step(tag, ["off", "on"], [s], full["limit"], full["max_new_tokens"], full["bench_sha"],
                               prefix=f"final_s{s}_", **ev) for s in range(n)]
        n_base = int(p.get("eval_base_seeds") or 3)
        if not 1 <= n_base <= 3:
            raise SystemExit("--eval-base-seeds must be 1, 2 or 3")
        steps = per_seed(p["model_tag"], 3) if p["model_tag"] != "base" else []
        steps += per_seed("base", n_base)
        if p.get("eval_ood"):  # the OOD sets after the main eval, for base and the model
            steps += ood(["base", p["model_tag"]])
        return steps
    if stage == "publish":
        if not hf_user:
            raise SystemExit("--hf-user is required for publish")
        return [{"fn": "publish", "kind": "publish", "key": f"publish-{kp}{p['model_tag']}-{hf_user}",
                 "cfg": {"model_tag": p["model_tag"], "hf_user": hf_user, "private": private, **fam}}]
    if stage == "all":
        return [*data, _eval_step("base", ["off", "on"], **full), *sft, *grpo(1),
                _eval_step("grpo-r1", ["off", "on"], **full)]
    raise SystemExit(f"unknown stage {stage!r}")


STEP_FUNCTIONS = {
    "prep_data": prep_data,
    "upload_file": upload_file,
    "eval_arms": eval_arms,
    "train_sft": train_sft,
    "train_sft_b200": train_sft_b200,
    "train_sft_trial": train_sft_trial,
    "train_sft_trial_b200": train_sft_trial_b200,
    "grpo_rollouts": grpo_rollouts,
    "grpo_train": grpo_train,
    "publish": publish,
    "gpucheck": gpucheck,
    "prep_replay_prompts": prep_replay_prompts,
    "build_replay": build_replay,
    "prep_onpolicy_prompts": prep_onpolicy_prompts,
    "build_onpolicy": build_onpolicy,
    "build_rftr": build_rftr,
}


def _is_done(key: str, cfg: Dict[str, Any]) -> bool:
    return stage_status(Path(MARKERS), key, config_fingerprint(cfg)) == "done"


# -------------------------------------------------------------------------------------------------
# Step locks: no two live orchestrators run the same step (simplest safe rule: refuse, do not wait)
# -------------------------------------------------------------------------------------------------


def _plan_keys(plan: List[Dict[str, Any]]) -> List[str]:
    return ([a["key"] for s in plan for a in s.get("arms", [])] + [s["key"] for s in plan if "key" in s]
            + [s["lock"] for s in plan if "lock" in s])


def _release_locks(keys: List[str], owner: str) -> None:
    for key in keys:
        try:
            cur = locks.get(key)
            if isinstance(cur, dict) and cur.get("owner") == owner:
                locks.pop(key, None)
        except Exception as e:  # noqa: BLE001 - a lock left behind goes stale after LOCK_STALE_S
            print(f"[lock] could not release {key}: {e}", flush=True)


def _acquire_locks(keys: List[str], owner: str, stage: str) -> List[str]:
    """Lock every step key of the plan for `owner`, or raise without holding any. A lock is live while its
    heartbeat is under LOCK_STALE_S old; an older one (its orchestrator died without releasing) is taken over.
    Taking over a stale lock is pop-then-put: two launches racing for the same stale lock within milliseconds could
    both win (Modal Dict has no compare-and-swap). Fresh locks are exclusive (put with skip_if_exists)."""
    held: List[str] = []
    try:
        for key in keys:
            now = time.time()
            rec = {"owner": owner, "stage": stage, "app": APP_NAME, "started_unix": now, "heartbeat_unix": now}
            if not locks.put(key, rec, skip_if_exists=True):
                cur = locks.get(key) or {}
                age = now - float(cur.get("heartbeat_unix", 0))
                if age < LOCK_STALE_S:
                    raise RuntimeError(
                        f"step {key} is already being run by {cur.get('owner')} (stage {cur.get('stage')}, "
                        f"{cur.get('app')}, heartbeat {age:.0f}s ago). Refusing to run it twice: wait for that call, "
                        f"or cancel it (`python {PROJECT}/run_modal.py cancel {cur.get('owner')}`).")
                # The orchestrator died without releasing, but the GPU call it started may still be running.
                live = [c for c in _child_ids(cur.get("child")) if _call_running(c)]
                if live:
                    raise RuntimeError(
                        f"step {key}: stale lock of {cur.get('owner')}, but its step call {', '.join(live)} is still "
                        f"running. Refusing; cancel it (`python {PROJECT}/run_modal.py cancel {cur.get('owner')}`).")
                print(f"[lock] {key}: taking over stale lock of {cur.get('owner')} (heartbeat {age:.0f}s ago)",
                      flush=True)
                locks.pop(key, None)
                if not locks.put(key, rec, skip_if_exists=True):
                    raise RuntimeError(f"step {key}: another orchestrator took its stale lock first; refusing")
            held.append(key)
    except BaseException:
        _release_locks(held, owner)
        raise
    return held


# Errors of the Modal client itself (network, auth, service): the call's state is unknown, so callers treat it as
# still running and refuse or keep waiting rather than risk two writers on the same files.
_CLIENT_ERRORS: Tuple[type, ...] = tuple(
    getattr(modal.exception, n) for n in ("ConnectionError", "AuthError", "ClientClosed", "InternalError",
                                          "ServiceError", "ResourceExhaustedError") if hasattr(modal.exception, n))


def _call_running(call_id: str) -> bool:
    """True while a spawned call has no result yet, or when its state cannot be read (client error). A finished,
    failed (its own exception), cancelled (RemoteError) or expired call is not running."""
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
    except (TimeoutError, modal.exception.TimeoutError):
        return True
    except _CLIENT_ERRORS as e:
        print(f"[lock] state of call {call_id} unknown ({type(e).__name__}); treating it as running", flush=True)
        return True
    except Exception:  # noqa: BLE001 - its own error, cancelled, expired or unknown id: not running
        return False
    return False


def _child_ids(child: Any) -> List[str]:
    """The step call ids a lock entry records: one id (a step) or a list (a parallel step's calls), else none."""
    if not child:
        return []
    return [child] if isinstance(child, str) else [c for c in child if c]


def _wait_stopped(call_id: str, max_s: float = 180.0, poll_s: float = 5.0) -> bool:
    """After a cancel, wait until the call no longer runs (bounded). Returns False if it still looks alive."""
    deadline = time.time() + max_s
    while _call_running(call_id):
        if time.time() >= deadline:
            print(f"[cancel] call {call_id} still looks alive after {max_s:.0f}s; its own timeout bounds it", flush=True)
            return False
        time.sleep(poll_s)
    return True


class _LockKeeper:
    """An orchestrator's held step locks plus the id of the step call it is waiting on (`child`, recorded in every
    lock entry so `cancel` can stop that GPU call; a list of ids while a parallel step runs). The heartbeat thread and the orchestrator write the entries
    under one mutex, so a beat never overwrites a newer child id, and `close` joins the thread so no late beat
    can re-create a lock after `release`."""

    def __init__(self, keys: List[str], owner: str) -> None:
        self.keys, self.owner = keys, owner
        self.child: Optional[Any] = None  # a call id, or a list of them (parallel step)
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _write(self) -> None:  # caller holds self._mu
        for key in self.keys:
            try:
                cur = locks.get(key)
                if isinstance(cur, dict) and cur.get("owner") == self.owner:
                    locks.put(key, {**cur, "heartbeat_unix": time.time(), "child": self.child})
            except Exception as e:  # noqa: BLE001 - retried on the next beat
                print(f"[lock] update of {key} failed: {e}", flush=True)

    def _beat(self) -> None:
        while not self._stop.wait(LOCK_HEARTBEAT_S):
            with self._mu:
                if self._stop.is_set():
                    return
                self._write()

    def set_child(self, call_id: Optional[Any]) -> None:
        with self._mu:
            self.child = call_id
            self._write()

    def close(self, release: bool = True) -> None:
        """Stop the heartbeat and wait for it (a beat in flight finishes first), then optionally release the locks."""
        with self._mu:
            self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        if release:
            _release_locks(self.keys, self.owner)


def _run_step(fn: Any, args: Tuple[Any, ...], keeper: _LockKeeper) -> None:
    """Spawn one step call, record its id in the locks, and wait for it. If the wait ends with the step's own
    error the call is over; if it is interrupted (the orchestrator cancelled), `keeper.child` stays set so the
    caller cancels the still-running step before releasing the locks."""
    child = fn.spawn(*args)
    keeper.set_child(child.object_id)
    try:
        child.get()
    except Exception:
        # Usually the step's own failure (stall, timeout, error) and nothing runs any more. If the wait itself
        # failed (client error) while the step still runs, keep its id so the caller cancels it before releasing.
        if not _call_running(child.object_id):
            keeper.set_child(None)
        raise
    keeper.set_child(None)


def _run_parallel(fn: Any, arg_list: List[Tuple[Any, ...]], keeper: _LockKeeper) -> None:
    """Spawn one step call per argument tuple at once (each its own container), record all their ids in the locks,
    and wait for every one. A call's own failure does not stop its siblings (each writes its own files and DONE
    marker); after all have ended the first error is raised. Calls still running when the wait is left (client error,
    or the orchestrator interrupted) stay recorded, so the caller cancels them before releasing the locks."""
    calls: List[Any] = []
    try:
        for args in arg_list:
            calls.append(fn.spawn(*args))
            keeper.set_child([c.object_id for c in calls])
        errors: List[Exception] = []
        for c in calls:
            try:
                c.get()
            except Exception as e:  # noqa: BLE001 - raised after the siblings have ended
                errors.append(e)
    finally:
        live = [c.object_id for c in calls if _call_running(c.object_id)]
        keeper.set_child(live or None)
    if errors:
        raise errors[0]


def _cancel_child(keeper: _LockKeeper) -> bool:
    ids = _child_ids(keeper.child)
    if not ids:
        return True
    for cid in ids:
        print(f"[cancel] step call {cid} still running; cancelling it", flush=True)
        try:
            modal.FunctionCall.from_id(cid).cancel(terminate_containers=True)
        except Exception as e:  # noqa: BLE001 - its own timeout still bounds it
            print(f"[cancel] could not cancel {cid}: {e}", flush=True)
    # Cancellation is asynchronous: release locks only once every call has stopped.
    return all([_wait_stopped(cid) for cid in ids])


def _run_plan(stage: str, plan: List[Dict[str, Any]], force: bool, opts: Dict[str, Any], owner: str) -> None:
    keeper = _LockKeeper(_acquire_locks(_plan_keys(plan), owner, stage), owner)
    print(f"[lock] {owner} holds {keeper.keys}", flush=True)
    keeper.start()
    try:
        _ensure_dirs()
        for step in plan:
            volume.reload()  # see markers committed by the step functions
            timeout_min = (int(opts["timeout_min"]) or TIMEOUT_MIN[step["kind"]]) + int(step.get("extra_timeout_min", 0))
            fn = STEP_FUNCTIONS[step["fn"]].with_options(timeout=timeout_min * 60)
            if step["fn"] == "eval_arms":
                todo = [a for a in step["arms"] if force or not _is_done(a["key"], a["cfg"])]
                for a in step["arms"]:
                    if a not in todo:
                        print(f"[skip] {a['key']}: done", flush=True)
                if todo:
                    for req in step.get("requires", ()):
                        _require_done(req["key"], req["cfg"], f"{todo[0]['key']} needs a finished {req['key']} step")
                    print(f"[run] {[a['key'] for a in todo]} (timeout {timeout_min} min"
                          f"{', one GPU container per arm, in parallel' if step.get('parallel') else ''})", flush=True)
                    if step.get("parallel") and len(todo) > 1:
                        _run_parallel(fn, [([a], force, opts) for a in todo], keeper)
                    else:
                        _run_step(fn, (todo, force, opts), keeper)
                continue
            if not force and not step.get("always_start") and _is_done(step["key"], step["cfg"]):
                print(f"[skip] {step['key']}: done", flush=True)
                continue
            for req in step.get("requires", ()):  # checked here too, so no GPU container starts for nothing
                _require_done(req["key"], req["cfg"], f"{step['key']} needs a finished {req['key']} step")
            print(f"[run] {step['key']} (timeout {timeout_min} min)", flush=True)
            _run_step(fn, (step["key"], step["cfg"], force, opts), keeper)
        print(f"[stage {stage}] complete", flush=True)
    finally:
        stopped = _cancel_child(keeper)  # never release the locks while a step call of ours may still write
        keeper.close(release=stopped)


def _cancel_chain(call_id: str) -> Tuple[List[str], List[str]]:
    """CLI `cancel`: cancel the step call(s) recorded in the orchestrator's locks, then the orchestrator, then
    any step call it spawned in between, and release its locks only once all step calls are confirmed stopped.
    Returns (cancelled step calls, released keys)."""
    cancelled: List[str] = []
    seen: List[str] = []

    def cancel_children() -> None:
        for cid in sorted({c for _, v in locks.items() if isinstance(v, dict) and v.get("owner") == call_id
                           for c in _child_ids(v.get("child"))}):
            if cid in seen:
                continue
            seen.append(cid)
            try:
                modal.FunctionCall.from_id(cid).cancel(terminate_containers=True)
                cancelled.append(cid)
            except Exception as e:  # noqa: BLE001 - reported; the step's own timeout still bounds it
                print(f"[cancel] could not cancel step call {cid}: {e}")

    cancel_children()
    try:
        modal.FunctionCall.from_id(call_id).cancel()  # its `finally` also cancels its child and releases its locks
    except Exception as e:  # noqa: BLE001 - already finished/expired or unknown id; still clean up children/locks
        print(f"[cancel] could not cancel orchestrator {call_id}: {e}")
    cancel_children()  # a step it spawned after the first read (it finishes recording the id before waiting)
    all_stopped = True
    for cid in seen:
        if not _wait_stopped(cid):  # cancellation is asynchronous: release locks only once steps have stopped
            all_stopped = False
    held = [k for k, v in locks.items() if isinstance(v, dict) and v.get("owner") == call_id]
    if not all_stopped:
        print(f"[cancel] keeping locks {held} because a step call could not be confirmed stopped")
        return cancelled, []
    _release_locks(held, call_id)
    return cancelled, held


@app.function(image=image, cpu=0.25, volumes={VOL: volume}, timeout=ORCHESTRATOR_TIMEOUT_S)
def orchestrate(stage: str, params: Dict[str, Any], force: bool, opts: Dict[str, Any]) -> None:
    """Run a stage's steps in order. Finished steps are skipped here, so no GPU container starts for them; a step
    that raises (stall, timeout, error) stops the chain. Refuses at once if another live call runs any of its steps."""
    # Fingerprints come from the code in this image (what actually runs), not from the launching machine.
    params = {**params, **_code_shas(Path(REPO) / PROJECT)}
    owner = modal.current_function_call_id() or f"local-{os.getpid()}"
    _run_plan(stage, build_plan(stage, params), force, opts, owner)


# -------------------------------------------------------------------------------------------------
# Launchers
# -------------------------------------------------------------------------------------------------


GPUCHECK_FILES = ("gpu_selfcheck.py", "eval_inline_calc.py", "continuous_batching.py", "test_continuous_batching_torch.py",
                  "graft_common.py", "calc_coprocessor.py", "calc_reward.py", "geo_bench.py", "run_state.py",
                  "model_formats.py")


def _code_shas(project_dir: Path) -> Dict[str, str]:
    def sha(name: str) -> str:
        return hashlib.sha256((project_dir / name).read_bytes()).hexdigest()[:16]

    return {
        "sft_yaml_sha": sha("sft_mimo_9b.yaml"),
        "grpo_yaml_sha": sha("grpo_mimo_9b.yaml"),
        "bench_sha": sha("geo_bench.py"),
        "gen_sha": sha("generate_dataset.py"),
        "phrasing_sha": sha("train_phrasing.py"),
        "ood_sha": sha("ood_eval.py"),
        # Other model families only (no MiMo step config reads these).
        "formats_sha": sha("model_formats.py"),
        "render_sha": sha("render_sft_data.py"),
        "replay_sha": sha("replay_data.py"),
        "onpolicy_sha": sha("onpolicy_data.py"),
        "onpolicy_yaml_sha": sha(ONPOLICY_YAML),
        "yaml_shas": {f.sft_yaml: sha(f.sft_yaml) for f in (get_format(n) for n in ("gpt-oss", "gemma", "gemma-e4b"))},
        # Everything the GPU self-check exercises: a change to any of it makes `--stage gpucheck` run again.
        "gpucheck_sha": hashlib.sha256("".join(sha(n) for n in GPUCHECK_FILES).encode()).hexdigest()[:16],
    }


def _make_args(
    stage: str = "smoke",
    hf_user: str = "",
    round_idx: int = 1,
    model_tag: str = "sft",  # the submitted model; grpo-r<N> after an optional GRPO round
    smoke_per_tier: int = 2,
    calib_per_tier: int = 10,
    force: bool = False,
    public: bool = False,
    stall_min: float = 15.0,
    commit_min: float = 5.0,
    timeout_min: int = 0,
    batch_size: int = 0,  # 0: per-GPU default from BATCH_SIZE
    hold_min: float = 0.0,  # gpucheck only: keep the GPU call alive N minutes after the checks (cancel test)
    trial_steps: int = 50,  # sft-trial only: optimizer steps of the trial SFT run
    quick_per_tier: int = 15,  # quickeval only: problems per tier (one seed, both calculator arms)
    ood_base: bool = False,  # ood only: also run the base model
    ood_per_tier: int = 15,  # ood (and eval with --eval-ood): rephrased problems per tier
    ood_gsm8k_n: int = 100,  # ood (and eval with --eval-ood): GSM8K problems
    eval_ood: bool = False,  # eval only: append the ood steps for base and --model-tag
    eval_base_seeds: int = 3,  # eval only: seeds for the base model (1-3); more can be added later
    model_family: str = "mimo",  # mimo | gpt-oss | gemma | gemma-e4b (model_formats.py)
    val_base: bool = False,  # val only: also run the base model
    onpolicy_n: int = ONPOLICY_N,  # onpolicy (and sft --model-tag rft*): geometry train prompts
    onpolicy_k: int = ONPOLICY_K,  # onpolicy (and sft --model-tag rft*): rollouts (seeds) per prompt
    onpolicy_with_replay: bool = False,  # onpolicy only: also build the rftr rows (rft + replay)
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(params, opts) for `orchestrate`, after checking the plan locally (a bad stage fails before anything starts).
    The defaults here are the CLI defaults of both launchers."""
    params = {
        "hf_user": hf_user,
        "private": not public,
        "round_idx": round_idx,
        "model_tag": model_tag,
        "smoke_per_tier": smoke_per_tier,
        "calib_per_tier": calib_per_tier,
        "hold_min": hold_min,
        "trial_steps": trial_steps,
        "quick_per_tier": quick_per_tier,
        "ood_base": ood_base,
        "ood_per_tier": ood_per_tier,
        "ood_gsm8k_n": ood_gsm8k_n,
        "eval_ood": eval_ood,
        "eval_base_seeds": eval_base_seeds,
        "model_family": model_family,
        "val_base": val_base,
        "onpolicy_n": onpolicy_n,
        "onpolicy_k": onpolicy_k,
        "onpolicy_with_replay": onpolicy_with_replay,
    }
    opts = {"stall_min": stall_min, "commit_min": commit_min, "timeout_min": timeout_min, "batch_size": batch_size,
            "hold_min": hold_min}
    plan = build_plan(stage, {**params, **_code_shas(LOCAL_PROJECT_DIR)})
    print(f"[plan] {stage} ({model_family}) on {GPU} ({APP_NAME}): "
          f"{[s.get('key') or [a['key'] for a in s['arms']] for s in plan]}", flush=True)
    return params, opts


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    hf_user: str = "",
    round_idx: int = 1,
    model_tag: str = "sft",
    smoke_per_tier: int = 2,
    calib_per_tier: int = 10,
    force: bool = False,
    public: bool = False,
    stall_min: float = 15.0,
    commit_min: float = 5.0,
    timeout_min: int = 0,
    batch_size: int = 0,  # 0: per-GPU default from BATCH_SIZE
    hold_min: float = 0.0,
    trial_steps: int = 50,
    quick_per_tier: int = 15,
    ood_base: bool = False,
    ood_per_tier: int = 15,
    ood_gsm8k_n: int = 100,
    eval_ood: bool = False,
    eval_base_seeds: int = 3,
    model_family: str = "mimo",
    val_base: bool = False,
    onpolicy_n: int = ONPOLICY_N,
    onpolicy_k: int = ONPOLICY_K,
    onpolicy_with_replay: bool = False,
) -> None:
    """Interactive path (`modal run`): an ephemeral app TIED TO THIS MACHINE'S SESSION. If the client sleeps,
    disconnects or exits, Modal cancels the chain, even with --detach. For unattended runs use `launch`."""
    params, opts = _make_args(stage, hf_user, round_idx, model_tag, smoke_per_tier, calib_per_tier, force, public,
                              stall_min, commit_min, timeout_min, batch_size, hold_min, trial_steps,
                              quick_per_tier, ood_base, ood_per_tier, ood_gsm8k_n, eval_ood,
                              eval_base_seeds, model_family, val_base, onpolicy_n, onpolicy_k,
                              onpolicy_with_replay)
    print("[note] `modal run` is tied to this session; for an unattended run deploy and use "
          f"`python {PROJECT}/run_modal.py launch ...`", flush=True)
    orchestrate.remote(stage, params, force, opts)


def _cli() -> None:
    """`launch` (spawn on the deployed app and exit), `status <fc-id>`, `cancel <fc-id>`. No ephemeral app."""
    import argparse  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog=f"python {PROJECT}/run_modal.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch", help=f"spawn the orchestrator on the deployed app {APP_NAME} and exit")
    for name, prm in inspect.signature(_make_args).parameters.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(prm.default, bool):
            la.add_argument(flag, action="store_true", dest=name)
        else:
            la.add_argument(flag, type=type(prm.default), default=prm.default, dest=name)
    for name, text in (("status", "state of a launched call, plus held step locks"),
                       ("cancel", "cancel a launched call's running step call, then the call, then free its locks")):
        sub.add_parser(name, help=text).add_argument("call_id")
    a = ap.parse_args()

    if a.cmd == "launch":
        kw = {k: v for k, v in vars(a).items() if k != "cmd"}
        params, opts = _make_args(**kw)
        try:
            fn = modal.Function.from_name(APP_NAME, "orchestrate")
            call = fn.spawn(a.stage, params, a.force, opts)
        except modal.exception.NotFoundError as e:
            raise SystemExit(f"{e}\nDeploy first: INLINE_CALC_GPU={GPU} modal deploy {PROJECT}/run_modal.py") from None
        cid = call.object_id
        print(f"[launched] {cid} on deployed app {APP_NAME} (runs the code of the last `modal deploy`)")
        print(f"  status: python {PROJECT}/run_modal.py status {cid}")
        print(f"  logs:   modal app logs {APP_NAME} -f      (or --function-call {cid} for the orchestrator only)")
        print(f"  stop:   python {PROJECT}/run_modal.py cancel {cid}")
        return

    if a.cmd == "cancel":
        children, held = _cancel_chain(a.call_id)
        print(f"[cancelled] {a.call_id}; step calls cancelled {children}; released locks {held}")
        return
    call = modal.FunctionCall.from_id(a.call_id)
    try:
        call.get(timeout=0)
        print(f"{a.call_id}: finished")
    except modal.exception.FunctionTimeoutError as e:  # the orchestrator itself hit its timeout
        print(f"{a.call_id}: ended with FunctionTimeoutError: {e}")
    except (TimeoutError, modal.exception.TimeoutError):  # get(timeout=0) found no result yet
        print(f"{a.call_id}: running")
    except Exception as e:  # noqa: BLE001 - the call's own error, or cancelled / expired
        print(f"{a.call_id}: ended with {type(e).__name__}: {e}")
    now = time.time()
    for k, v in locks.items():
        if isinstance(v, dict):
            print(f"  lock {k}: {v.get('owner')} stage={v.get('stage')} {v.get('app')} "
                  f"heartbeat {now - float(v.get('heartbeat_unix', 0)):.0f}s ago step call {v.get('child') or '-'}")


if __name__ == "__main__":
    _cli()
