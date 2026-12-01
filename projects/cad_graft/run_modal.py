"""Modal 1x B200 launcher for CAD Graft SFT + Iterative Offline GRPO + 3-Seed Eval.

Follows `human-docs/modal.md` using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
with ZERO extra pip installs and Modal Volumes v2 (`halo-runs`).

Prerequisites (one-time):
    modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...

Launch commands (run from repo root `/Users/jnsiko/Development/halo-private`):
    # Full end-to-end pipeline (data -> base eval -> SFT -> GRPO -> final 3-seed eval):
    modal run projects/cad_graft/run_modal.py

    # Individual stages:
    modal run projects/cad_graft/run_modal.py::prep_data
    modal run projects/cad_graft/run_modal.py::eval_base
    modal run projects/cad_graft/run_modal.py::train_sft
    modal run projects/cad_graft/run_modal.py::run_grpo_round
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
BASE_MODEL = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
DATA_ROOT = "/mnt/halo/cad_graft/data"
CKPT_ROOT = "/mnt/halo/cad_graft/checkpoints"
EVAL_ROOT = "/mnt/halo/cad_graft/evals"

app = modal.App("halo-cad-graft-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/workspace/projects/cad_graft",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/cad_graft")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for d in (
        "/mnt/halo/hf",
        "/mnt/halo/hf/datasets",
        "/mnt/halo/tmp",
        DATA_ROOT,
        CKPT_ROOT,
        EVAL_ROOT,
    ):
        Path(d).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    os.chdir("/workspace")
    subprocess.run(cmd, check=True)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1 * 3600,
)
def prep_data(n_train: int = 1200, n_val: int = 150, n_test: int = 150) -> None:
    _ensure_dirs()
    _run(
        [
            "python3",
            "projects/cad_graft/generate_dataset.py",
            "--out",
            DATA_ROOT,
            "--n-train",
            str(n_train),
            "--n-val",
            str(n_val),
            "--n-test",
            str(n_test),
        ]
    )
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_base(seed: int = 42, max_new_tokens: int = 1536, batch_size: int = 16) -> None:
    _ensure_dirs()
    for mode in ("off", "force", "gate"):
        cmd = [
            "python3",
            "projects/cad_graft/eval_cad_graft.py",
            "--model",
            BASE_MODEL,
            "--graft-mode",
            mode,
            "--eval-data",
            f"{DATA_ROOT}/test.jsonl",
            "--seed",
            str(seed),
            "--max-new-tokens",
            str(max_new_tokens),
            "--batch-size",
            str(batch_size),
            "--out-json",
            f"{EVAL_ROOT}/base_{mode}_seed{seed}.json",
            "--out-preds",
            f"{EVAL_ROOT}/base_{mode}_seed{seed}.jsonl",
        ]
        if mode == "gate":
            cmd.extend(["--save-gate-probe", f"{CKPT_ROOT}/gate_probe_base.pt"])
        _run(cmd)
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft() -> None:
    _ensure_dirs()
    _run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/cad_graft/sft_mimo_9b.yaml",
        ]
    )
    # Merge SFT LoRA into a standalone checkpoint for fast GRPO initialization
    merged_dir = f"{CKPT_ROOT}/sft-mimo-9b-merged"
    _run(
        [
            "python3",
            "-c",
            (
                "import torch; from transformers import AutoModelForCausalLM, AutoTokenizer; "
                "from peft import PeftModel; "
                f"tok = AutoTokenizer.from_pretrained('{BASE_MODEL}', trust_remote_code=True); "
                f"base = AutoModelForCausalLM.from_pretrained('{BASE_MODEL}', torch_dtype=torch.bfloat16, trust_remote_code=True); "
                f"m = PeftModel.from_pretrained(base, '{CKPT_ROOT}/sft-mimo-9b-lora').merge_and_unload(); "
                f"m.save_pretrained('{merged_dir}'); tok.save_pretrained('{merged_dir}'); "
                f"print('Merged SFT checkpoint saved to {merged_dir}')"
            ),
        ]
    )
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_grpo_round(
    round_idx: int = 1,
    num_generations: int = 4,
    rollout_limit: int = 450,
    max_new_tokens: int = 1536,
    batch_size: int = 16,
) -> None:
    _ensure_dirs()
    sft_merged = f"{CKPT_ROOT}/sft-mimo-9b-merged"
    init_model = sft_merged if Path(sft_merged).exists() else BASE_MODEL
    rollout_path = f"{DATA_ROOT}/offline_grpo_r{round_idx}.jsonl"
    out_dir = f"{CKPT_ROOT}/grpo-mimo-9b-r{round_idx}-lora"

    # 1. Generate on-policy rollouts with inline CAD co-processor active & score with cad_reward.py
    _run(
        [
            "python3",
            "projects/cad_graft/eval_cad_graft.py",
            "--model",
            init_model,
            "--graft-mode",
            "force",
            "--eval-data",
            f"{DATA_ROOT}/train.jsonl",
            "--limit",
            str(rollout_limit),
            "--seed",
            str(40 + round_idx),
            "--max-new-tokens",
            str(max_new_tokens),
            "--batch-size",
            str(batch_size),
            "--temperature",
            "0.7",
            "--num-generations",
            str(num_generations),
            "--dump-offline-grpo",
            rollout_path,
        ]
    )

    # 2. Train Halo Offline GRPO on scored rollouts
    _run(
        [
            "python3",
            "scripts/training/grpo/offline.py",
            "projects/cad_graft/grpo_mimo_9b.yaml",
            f"--model_name_or_path={init_model}",
            f"--output_dir={out_dir}",
        ]
    )
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_final_3seeds(adapter: str = "", max_new_tokens: int = 1536, batch_size: int = 16) -> None:
    _ensure_dirs()
    sft_merged = f"{CKPT_ROOT}/sft-mimo-9b-merged"
    model_path = sft_merged if Path(sft_merged).exists() else BASE_MODEL
    adapter_path = adapter or f"{CKPT_ROOT}/grpo-mimo-9b-r1-lora"
    for seed in (42, 43, 44):
        for mode in ("gate", "force"):
            cmd = [
                "python3",
                "projects/cad_graft/eval_cad_graft.py",
                "--model",
                model_path,
                "--adapter",
                adapter_path,
                "--graft-mode",
                mode,
                "--eval-data",
                f"{DATA_ROOT}/test.jsonl",
                "--seed",
                str(seed),
                "--max-new-tokens",
                str(max_new_tokens),
                "--batch-size",
                str(batch_size),
                "--out-json",
                f"{EVAL_ROOT}/final_{mode}_seed{seed}.json",
                "--out-preds",
                f"{EVAL_ROOT}/final_{mode}_seed{seed}.jsonl",
            ]
            _run(cmd)
    volume.commit()


@app.local_entrypoint()
def run_full_pipeline() -> None:
    prep_data.remote()
    eval_base.remote()
    train_sft.remote()
    run_grpo_round.remote(round_idx=1)
    eval_final_3seeds.remote()
