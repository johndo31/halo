"""Modal launcher for the inline calculator graft: data -> SFT -> merge -> offline GRPO rounds -> merge -> eval -> publish.

Runs Halo's public image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) with no extra installs and keeps
files on the Modal Volume `halo-runs` (see human-docs/modal.md). Secrets are referenced by name only:
the Modal secret `huggingface-secret` must define `HF_TOKEN` (attached to stages that support Hub uploads).

One-time setup:
    modal setup
    modal secret create huggingface-secret HF_TOKEN=<your token>

Run from the repository root:
    # Cheapest end-to-end check first (one GPU, a few minutes): base model, 2 problems per tier, 1 seed
    modal run projects/inline_calc/run_modal.py --stage smoke

    modal run projects/inline_calc/run_modal.py --stage data --hf-user Johndo3      # CPU only; publishes the SFT data
    modal run projects/inline_calc/run_modal.py --stage sft                           # SFT + merge
    modal run projects/inline_calc/run_modal.py --stage grpo --round-idx 1            # rollouts + GRPO + merge
    modal run projects/inline_calc/run_modal.py --stage grpo --round-idx 2            # next round, its own rollout file
    modal run projects/inline_calc/run_modal.py --stage eval --model-tag grpo-r1      # 4 arms x 3 seeds
    modal run projects/inline_calc/run_modal.py --stage publish --model-tag grpo-r1 --hf-user Johndo3
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import modal

LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
BASE_MODEL = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
REPO = "/workspace"  # the Halo checkout inside the image
PROJECT = "projects/inline_calc"
VOL = "/mnt/halo"
ROOT = f"{VOL}/inline_calc"
DATA = f"{ROOT}/data"
CKPT = f"{ROOT}/checkpoints"
EVALS = f"{ROOT}/evals"
CONFIGS = f"{ROOT}/configs"
HF_SECRET_NAME = "huggingface-secret"  # Modal secret holding HF_TOKEN; never hardcode a token here
GPU = "B200"  # one GPU type for every GPU stage

app = modal.App("halo-inline-calc")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": f"{REPO}:{REPO}/{PROJECT}",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOL}/hf",
            "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
            "TMPDIR": f"{VOL}/tmp",
            "HALO_DATA_ROOT": VOL,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path=f"{REPO}/{PROJECT}")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)


def _ensure_dirs() -> None:
    for d in (f"{VOL}/hf/datasets", f"{VOL}/tmp", DATA, CKPT, EVALS, CONFIGS):
        Path(d).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def _render_config(src_name: str, dst: str, dataset: str) -> str:
    """Copy a project config with its `dataset` list replaced (`dataset` cannot be overridden on the CLI)."""
    text = (Path(REPO) / PROJECT / src_name).read_text()
    new, n = re.subn(r"(?m)^dataset:\n(?:- .*\n)+", f"dataset:\n- {dataset}\n", text)
    if n != 1:
        raise RuntimeError(f"{src_name}: expected exactly one `dataset:` list")
    Path(dst).write_text(new)
    return dst


def _merge(adapter_dir: str, merged_dir: str) -> None:
    _run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            merged_dir,
        ]
    )


def _model_dir(tag: str) -> str:
    """`base` -> the hub model; `sft` / `grpo-r<N>` -> the merged checkpoint on the volume."""
    if tag == "base":
        return BASE_MODEL
    return f"{CKPT}/{tag}-merged"


def _upload(local: str, repo_id: str, repo_type: str, private: bool, path_in_repo: str | None = None) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(f"HF_TOKEN missing: create the Modal secret '{HF_SECRET_NAME}' with HF_TOKEN.")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    if Path(local).is_dir():
        api.upload_folder(folder_path=local, repo_id=repo_id, repo_type=repo_type)
    else:
        api.upload_file(
            path_or_fileobj=local, path_in_repo=path_in_repo or Path(local).name, repo_id=repo_id, repo_type=repo_type
        )
    print(f"Uploaded {local} -> {repo_type}:{repo_id}", flush=True)


# -------------------------------------------------------------------------------------------------
# Stages
# -------------------------------------------------------------------------------------------------


@app.function(image=image, cpu=4.0, volumes={VOL: volume}, secrets=[hf_secret], timeout=3600)
def prep_data(hf_user: str = "", private: bool = True, n_train: int = 1200, n_val: int = 150, n_test: int = 150) -> None:
    """CPU only: generate the splits and SFT rows; optionally publish the SFT rows as <hf_user>/inline-calc-sft."""
    _ensure_dirs()
    _run(
        ["python", f"{PROJECT}/generate_dataset.py", "--out", DATA,
         "--n-train", str(n_train), "--n-val", str(n_val), "--n-test", str(n_test)]
    )
    if hf_user:
        _upload(f"{DATA}/sft_train.jsonl", f"{hf_user}/inline-calc-sft", "dataset", private, "data/train.jsonl")
    volume.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=2 * 3600)
def smoke() -> None:
    """Few-minute check of the whole eval path on the base model (2 problems per tier, 1 seed, both arms)."""
    _ensure_dirs()
    for calc in ("off", "on"):
        _run(
            ["python", f"{PROJECT}/eval_inline_calc.py", "--model", BASE_MODEL, "--calc", calc, "--limit", "2",
             "--seeds", "0", "--max-new-tokens", "4096", "--out-json", f"{EVALS}/smoke_base_{calc}.json",
             "--out-preds", f"{EVALS}/smoke_base_{calc}.jsonl"]
        )
    volume.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=8 * 3600)
def eval_arms(model_tag: str = "base", calcs: str = "off,on", seeds: str = "0,1,2", limit: int = 0) -> None:
    """Score one model under the given calculator arms (each over all seeds)."""
    _ensure_dirs()
    model = _model_dir(model_tag)
    for calc in calcs.split(","):
        cmd = ["python", f"{PROJECT}/eval_inline_calc.py", "--model", model, "--calc", calc,
               "--seeds", *seeds.split(","),
               "--out-json", f"{EVALS}/{model_tag}_{calc}.json", "--out-preds", f"{EVALS}/{model_tag}_{calc}.jsonl"]
        if limit:
            cmd += ["--limit", str(limit)]
        _run(cmd)
        volume.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, timeout=6 * 3600)
def train_sft() -> None:
    """SFT on the generated rows (local copy of the published dataset), then merge into a full checkpoint."""
    _ensure_dirs()
    cfg = _render_config("sft_mimo_9b.yaml", f"{CONFIGS}/sft.yaml", f"{DATA}/sft_train.jsonl")
    lora = f"{CKPT}/sft-lora"
    _run(["python", "scripts/training/sft.py", cfg, f"--output_dir={lora}"])
    _merge(lora, _model_dir("sft"))
    volume.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, secrets=[hf_secret], timeout=10 * 3600)
def grpo_round(
    round_idx: int = 1,
    num_generations: int = 8,
    per_tier: int = 150,
    max_new_tokens: int = 8192,
    hf_user: str = "",
    private: bool = True,
) -> None:
    """One offline GRPO round from the previous merged policy, with its own rollout file and config."""
    _ensure_dirs()
    init = _model_dir("sft" if round_idx == 1 else f"grpo-r{round_idx - 1}")
    if not Path(init).exists():
        raise RuntimeError(f"Missing initial policy {init}: run the previous stage first.")
    rollouts = f"{DATA}/offline_grpo_r{round_idx}.jsonl"
    _run(
        ["python", f"{PROJECT}/eval_inline_calc.py", "--model", init, "--calc", "on", "--split", "train",
         "--per-tier", str(per_tier), "--num-generations", str(num_generations),
         "--max-new-tokens", str(max_new_tokens), "--seeds", str(100 + round_idx),
         "--dump-offline-grpo", rollouts]
    )
    volume.commit()
    if hf_user:
        _upload(rollouts, f"{hf_user}/inline-calc-grpo-r{round_idx}", "dataset", private, "data/train.jsonl")
    cfg = _render_config("grpo_mimo_9b.yaml", f"{CONFIGS}/grpo_r{round_idx}.yaml", rollouts)
    lora = f"{CKPT}/grpo-r{round_idx}-lora"
    _run(["python", "scripts/training/grpo/offline.py", cfg, f"--model_name_or_path={init}", f"--output_dir={lora}"])
    _merge(lora, _model_dir(f"grpo-r{round_idx}"))
    volume.commit()


@app.function(image=image, cpu=4.0, memory=65536, volumes={VOL: volume}, secrets=[hf_secret], timeout=3 * 3600)
def publish(model_tag: str, hf_user: str, private: bool = True) -> None:
    """Upload a merged checkpoint (with the base tokenizer and chat template) as <hf_user>/inline-calc-mimo-9b-<tag>."""
    from transformers import AutoTokenizer

    model_dir = _model_dir(model_tag)
    if not Path(model_dir).exists():
        raise RuntimeError(f"Missing {model_dir}")
    if not (Path(model_dir) / "tokenizer_config.json").exists():
        AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(model_dir)
    _upload(model_dir, f"{hf_user}/inline-calc-mimo-9b-{model_tag}", "model", private)
    summary = {p.name: json.loads(p.read_text()).get("accuracy") for p in Path(EVALS).glob(f"{model_tag}_*.json")}
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def main(stage: str = "smoke", hf_user: str = "", round_idx: int = 1, model_tag: str = "grpo-r1") -> None:
    if stage == "smoke":
        smoke.remote()
    elif stage == "data":
        prep_data.remote(hf_user=hf_user)
    elif stage == "sft":
        train_sft.remote()
    elif stage == "grpo":
        grpo_round.remote(round_idx=round_idx, hf_user=hf_user)
    elif stage == "eval":
        eval_arms.remote(model_tag="base")
        eval_arms.remote(model_tag=model_tag)
    elif stage == "publish":
        if not hf_user:
            raise SystemExit("--hf-user is required for publish")
        publish.remote(model_tag=model_tag, hf_user=hf_user)
    elif stage == "all":
        prep_data.remote(hf_user=hf_user)
        eval_arms.remote(model_tag="base")
        train_sft.remote()
        grpo_round.remote(round_idx=1, hf_user=hf_user)
        eval_arms.remote(model_tag="grpo-r1")
    else:
        raise SystemExit(f"unknown stage {stage!r}")
