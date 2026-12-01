"""Single-command deterministic evaluator & rollout generator for CAD Graft on Halo.

Zero extra pip dependencies beyond `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
(`torch`, `transformers`, `peft`, Python 3.12 stdlib).

Capabilities:
  1. Deterministic evaluation (`finetune.eval_command` for `competition/submission.yaml`)
     supporting `--graft-mode off|gate|force` and optional `--adapter` LoRA checkpoint.
  2. Batched KV-cached generation with inline `cad_coprocessor` + `bf16`-safe `GateProbe`.
  3. Reports per-tier accuracy (`stackup`, `trig3d`, `assembly`), overall accuracy,
     mean reward, mean `<think>` tokens, `recheck_rate`, `circuit_written_eq` vs.
     `model_written_eq`, and Python damage at `=` (`py_eq_nll_delta`).
  4. Optional `--dump-offline-grpo` mode to generate on-policy co-processor rollouts
     scored by `cad_reward.py` in Halo `scripts/training/grpo/offline.py` JSONL format.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cad_bench import TIERS, verify_prediction
from cad_coprocessor import extract_and_eval_expr
from cad_reward import count_recheck_loops, extract_think_block, score_completion

# Clean Python snippets for measuring Python damage at `=` (`py_eq_nll_delta`)
PYTHON_EQ_SNIPPETS: Tuple[str, ...] = (
    "def compute_area(width, height):\n    area = width * height\n    return area\n",
    "def clamp(x, lo=0.0, hi=1.0):\n    val = max(lo, min(hi, x))\n    return val\n",
    "items = [1, 2, 3, 4]\ntotal = sum(items)\navg = total / len(items)\n",
    "config = {'lr': 1e-4, 'batch_size': 8}\nsteps = 100\nwarmup = 10\n",
    "for idx, name in enumerate(names):\n    label = f'{idx}: {name}'\n    out.append(label)\n",
    "class Box:\n    def __init__(self, w=10.0, d=20.0, h=5.0):\n        self.w = w\n        self.d = d\n        self.h = h\n",
    "if count == 0:\n    ratio = 0.0\nelse:\n    ratio = passed / count\n",
    "margin = 2.5\noffset = margin * 2\nlimits = (0.0, 100.0 - offset)\n",
)

# Tiny synthetic calibration set for fitting a zero-file default GateProbe when
# `--graft-mode gate` is run without an explicit `--gate-probe` checkpoint.
_GATE_POS_PREFIXES: Tuple[str, ...] = (
    "<think>\nSubtract walls: 120.5 - 2 * 2.5 - 2 * 1.5 =",
    "<think>\nVertical stack: 2.0 + 6.5 + 1.6 + 12.4 + 2.5 + 2.0 =",
    "<think>\nPitch: (140.0 - 2 * 10.0) / 4 =",
    "<think>\nRotated extent: rot_extent(85.0, 40.0, 30.0) =",
    "<think>\nDistance: sqrt(35.0^2 + 42.0^2 + 18.0^2) =",
    "<think>\nTip Z: 12.0 + 80.0 * sind(35.0) + 6.0 * cosd(35.0) =",
    "<think>\nElbow angle: acosd(0.45) =",
    "<think>\nClearance: aabb_gap(0, 3.0, 4.5, 95.5) =",
)

_GATE_NEG_PREFIXES: Tuple[str, ...] = (
    "def foo(x=10):\n    total =",
    "for i in range(10):\n    val =",
    "class Part:\n    def __init__(self, w=5.0):\n        self.w =",
    "config = dict(batch_size=16, lr=",
    "if x >= 0:\n    result =",
    "items = [1, 2, 3]\nmean =",
    "path = Path('/tmp/out')\nname =",
    "assert tol > 0\npassed =",
)


class GateProbe(nn.Module):
    """Lightweight bf16-safe linear gate probe on the host's final hidden state at `=`."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True, dtype=torch.float32)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h.float()).squeeze(-1)


def _extract_last_hidden(model: Any, tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1][0, -1, :].detach().float().cpu()


def fit_default_gate_probe(model: Any, tokenizer: Any, device: torch.device) -> GateProbe:
    """Fit a fast (<2 s) L2-regularized linear GateProbe distinguishing CAD `=` from Python `=`."""
    pos_h = [_extract_last_hidden(model, tokenizer, p, device) for p in _GATE_POS_PREFIXES]
    neg_h = [_extract_last_hidden(model, tokenizer, p, device) for p in _GATE_NEG_PREFIXES]
    X = torch.stack(pos_h + neg_h, dim=0)  # [N, D]
    y = torch.tensor([1.0] * len(pos_h) + [0.0] * len(neg_h), dtype=torch.float32)

    hidden_size = X.shape[1]
    probe = GateProbe(hidden_size)
    # Closed-form Fisher/centroid initialization + quick LBFGS/Adam polish
    pos_mean = X[: len(pos_h)].mean(dim=0)
    neg_mean = X[len(pos_h) :].mean(dim=0)
    w = pos_mean - neg_mean
    w_norm = w.norm().clamp_min(1e-6)
    w = w / w_norm
    b = -0.5 * torch.dot(w, pos_mean + neg_mean)
    with torch.no_grad():
        probe.proj.weight.copy_(w.unsqueeze(0))
        probe.proj.bias.copy_(b.unsqueeze(0))

    opt = torch.optim.AdamW(probe.parameters(), lr=5e-2, weight_decay=1e-2)
    for _ in range(40):
        opt.zero_grad()
        logits = probe(X)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        opt.step()

    return probe.to(device).eval()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    model_id: str,
    adapter_path: Optional[str] = None,
) -> Tuple[Any, Any, torch.device]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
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

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    if device.type != "cuda":
        model.to(device)
    return model, tokenizer, device


def build_eq_token_set(tokenizer: Any) -> Set[int]:
    """Precompute token IDs whose decoded text contains '=' for zero-overhead triggering."""
    eq_ids: Set[int] = set()
    vocab = tokenizer.get_vocab()
    for tok_str, tid in vocab.items():
        if "=" in tok_str:
            eq_ids.add(int(tid))
    # Also ensure plain "=" encoding is included
    for tid in tokenizer.encode("=", add_special_tokens=False):
        eq_ids.add(int(tid))
    return eq_ids


def render_prompt(tokenizer: Any, prompt_text: str) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"User: {prompt_text}\nAssistant: <think>\n"


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    scaled = logits.float() / max(1e-5, temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs - probs > top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        next_sorted = torch.multinomial(probs, num_samples=1)
        return sorted_indices.gather(-1, next_sorted).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def generate_batch_with_graft(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    graft_mode: str,
    gate_probe: Optional[GateProbe],
    eq_token_ids: Set[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Fast batched KV-cached decode with inline `cad_coprocessor` + optional `GateProbe`."""
    rendered = [render_prompt(tokenizer, p) for p in prompts]
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    bsz = input_ids.shape[0]

    eos_ids: Set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        eos_ids.add(im_end_id)

    # Fast native path when graft is completely off
    if graft_mode == "off":
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": list(eos_ids) if eos_ids else tokenizer.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        out_ids = model.generate(**gen_kwargs)
        prompt_len = input_ids.shape[1]
        results: List[Dict[str, Any]] = []
        for i in range(bsz):
            gen_toks = out_ids[i, prompt_len:].tolist()
            # Strip trailing pad/eos
            while gen_toks and (gen_toks[-1] == tokenizer.pad_token_id or gen_toks[-1] in eos_ids):
                gen_toks.pop()
            text = tokenizer.decode(gen_toks, skip_special_tokens=True)
            think_text = extract_think_block(text)
            think_toks = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
            results.append(
                {
                    "text": text,
                    "gen_tokens": len(gen_toks),
                    "think_tokens": think_toks,
                    "circuit_written_eq": 0,
                    "model_written_eq": text.count("="),
                }
            )
        return results

    # Batched KV-cached decode with inline co-processor injection
    generated_ids: List[List[int]] = [[] for _ in range(bsz)]
    pending: List[Deque[int]] = [deque() for _ in range(bsz)]
    finished: List[bool] = [False] * bsz
    circuit_eq: List[int] = [0] * bsz
    model_eq: List[int] = [0] * bsz

    need_hidden = graft_mode == "gate"
    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask

    for _step in range(max_new_tokens):
        if all(finished):
            break
        out = model(
            input_ids=cur_input,
            attention_mask=cur_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=need_hidden,
        )
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :]
        last_h = out.hidden_states[-1][:, -1, :] if need_hidden else None

        sampled = _sample_next_token(next_logits, temperature=temperature, top_p=top_p).tolist()
        step_tokens: List[int] = []

        for i in range(bsz):
            if finished[i]:
                step_tokens.append(int(tokenizer.pad_token_id))
                continue

            if pending[i]:
                tok_id = pending[i].popleft()
                from_circuit = True
            else:
                tok_id = int(sampled[i])
                from_circuit = False

            if tok_id in eos_ids:
                finished[i] = True
                step_tokens.append(tok_id)
                continue

            generated_ids[i].append(tok_id)
            step_tokens.append(tok_id)

            # Check for `=` trigger inside `<think>` (never re-trigger on circuit-injected tokens)
            if not from_circuit and tok_id in eq_token_ids:
                decoded = tokenizer.decode(generated_ids[i], skip_special_tokens=True)
                # Only fire while inside thinking (before `</think>`)
                if "</think>" not in decoded:
                    eq_pos = decoded.rfind("=")
                    prefix = decoded[: eq_pos + 1] if eq_pos != -1 else decoded
                    eval_res = extract_and_eval_expr(prefix)
                    if eval_res is not None:
                        _, result_str, _ = eval_res
                        gate_open = True
                        if graft_mode == "gate" and gate_probe is not None and last_h is not None:
                            gate_open = bool(gate_probe(last_h[i : i + 1]).item() > 0.0)
                        if gate_open:
                            # Inject leading space unless token already ends with space after '='
                            suffix = decoded[eq_pos + 1 :] if eq_pos != -1 else ""
                            inject_str = result_str if suffix.startswith(" ") else f" {result_str}"
                            ans_ids = tokenizer.encode(inject_str, add_special_tokens=False)
                            if ans_ids:
                                pending[i].extend(ans_ids)
                                circuit_eq[i] += 1
                        else:
                            model_eq[i] += 1
                    else:
                        model_eq[i] += 1
                else:
                    model_eq[i] += 1

        cur_input = torch.tensor(step_tokens, dtype=torch.long, device=device).unsqueeze(1)
        new_mask_col = torch.tensor(
            [0 if f else 1 for f in finished], dtype=cur_mask.dtype, device=device
        ).unsqueeze(1)
        cur_mask = torch.cat([cur_mask, new_mask_col], dim=1)

    results = []
    for i in range(bsz):
        text = tokenizer.decode(generated_ids[i], skip_special_tokens=True)
        think_text = extract_think_block(text)
        think_toks = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
        results.append(
            {
                "text": text,
                "gen_tokens": len(generated_ids[i]),
                "think_tokens": think_toks,
                "circuit_written_eq": circuit_eq[i],
                "model_written_eq": model_eq[i],
            }
        )
    return results


@torch.no_grad()
def measure_python_eq_damage(
    model: Any,
    tokenizer: Any,
    *,
    graft_mode: str,
    gate_probe: Optional[GateProbe],
    eq_token_ids: Set[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure Python NLL delta at `=` positions (base vs. grafted) to prove zero coding damage."""
    base_nlls: List[float] = []
    graft_nlls: List[float] = []
    false_triggers = 0
    total_eq_positions = 0

    for snippet in PYTHON_EQ_SNIPPETS:
        enc = tokenizer(snippet, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 3:
            continue
        out = model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=(graft_mode == "gate"),
        )
        logits = out.logits[0]  # [T, V]
        h_last = out.hidden_states[-1][0] if graft_mode == "gate" else None
        ids = input_ids[0].tolist()

        for pos in range(len(ids) - 1):
            if ids[pos] not in eq_token_ids:
                continue
            total_eq_positions += 1
            target_id = ids[pos + 1]
            log_probs = F.log_softmax(logits[pos].float(), dim=-1)
            base_nll = float(-log_probs[target_id].item())
            base_nlls.append(base_nll)

            if graft_mode == "off":
                graft_nlls.append(base_nll)
                continue

            prefix_text = tokenizer.decode(ids[: pos + 1], skip_special_tokens=True)
            eval_res = extract_and_eval_expr(prefix_text)
            fired = False
            if eval_res is not None:
                if graft_mode == "force":
                    fired = True
                elif graft_mode == "gate" and gate_probe is not None and h_last is not None:
                    fired = bool(gate_probe(h_last[pos : pos + 1]).item() > 0.0)

            if fired:
                false_triggers += 1
                _, result_str, _ = eval_res
                inj_ids = tokenizer.encode(f" {result_str}", add_special_tokens=False)
                # Forced injection assigns ~1.0 probability to inj_ids[0]
                if inj_ids and inj_ids[0] == target_id:
                    graft_nlls.append(0.0)
                else:
                    graft_nlls.append(15.0)
            else:
                graft_nlls.append(base_nll)

    mean_base = statistics.mean(base_nlls) if base_nlls else 0.0
    mean_graft = statistics.mean(graft_nlls) if graft_nlls else 0.0
    return {
        "py_eq_positions": total_eq_positions,
        "py_eq_false_triggers": false_triggers,
        "py_eq_base_nll": round(mean_base, 6),
        "py_eq_graft_nll": round(mean_graft, 6),
        "py_eq_nll_delta": round(mean_graft - mean_base, 6),
    }


def load_eval_records(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic evaluator & GRPO rollout generator for Parametric-CAD-Bench + Inline CAD Graft."
    )
    parser.add_argument("--model", type=str, default="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B")
    parser.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter path or HF repo.")
    parser.add_argument("--graft-mode", choices=("off", "gate", "force"), default="force")
    parser.add_argument("--gate-probe", type=Path, default=None, help="Optional saved GateProbe .pt file.")
    parser.add_argument("--save-gate-probe", type=Path, default=None, help="Save fitted GateProbe to .pt.")
    parser.add_argument("--eval-data", type=Path, required=True, help="JSONL file from generate_dataset.py.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of problems.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write summary metrics JSON.")
    parser.add_argument("--out-preds", type=Path, default=None, help="Write per-problem predictions JSONL.")
    parser.add_argument("--no-py-damage-check", action="store_true", help="Skip Python damage at `=` check.")
    parser.add_argument(
        "--dump-offline-grpo",
        type=Path,
        default=None,
        help="Generate on-policy rollouts & write scored Halo Offline GRPO JSONL.",
    )
    parser.add_argument("--num-generations", type=int, default=4, help="Rollouts per prompt for GRPO dump.")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    set_seed(args.seed)
    records = load_eval_records(args.eval_data, limit=args.limit)
    model, tokenizer, device = load_model_and_tokenizer(args.model, adapter_path=args.adapter)
    eq_token_ids = build_eq_token_set(tokenizer)

    gate_probe: Optional[GateProbe] = None
    if args.graft_mode == "gate":
        if args.gate_probe is not None and args.gate_probe.exists():
            ckpt = torch.load(args.gate_probe, map_location=device, weights_only=True)
            gate_probe = GateProbe(int(ckpt["hidden_size"])).to(device)
            gate_probe.load_state_dict(ckpt["state_dict"])
            gate_probe.eval()
        else:
            gate_probe = fit_default_gate_probe(model, tokenizer, device)
            if args.save_gate_probe is not None:
                args.save_gate_probe.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "hidden_size": gate_probe.proj.in_features,
                        "state_dict": gate_probe.state_dict(),
                    },
                    args.save_gate_probe,
                )

    # Optional on-policy Offline GRPO rollout dump mode
    if args.dump_offline_grpo is not None:
        temp = args.temperature if args.temperature > 0.0 else 0.7
        args.dump_offline_grpo.parent.mkdir(parents=True, exist_ok=True)
        n_groups = 0
        n_non_degen = 0
        total_pass = 0
        total_comps = 0
        with args.dump_offline_grpo.open("w", encoding="utf-8") as fout:
            for start in range(0, len(records), args.batch_size):
                chunk = records[start : start + args.batch_size]
                expanded_prompts: List[str] = []
                for rec in chunk:
                    expanded_prompts.extend([rec["prompt"]] * args.num_generations)
                gens = generate_batch_with_graft(
                    model,
                    tokenizer,
                    expanded_prompts,
                    graft_mode=args.graft_mode,
                    gate_probe=gate_probe,
                    eq_token_ids=eq_token_ids,
                    max_new_tokens=args.max_new_tokens,
                    temperature=temp,
                    top_p=args.top_p,
                    device=device,
                )
                for j, rec in enumerate(chunk):
                    group_gens = gens[j * args.num_generations : (j + 1) * args.num_generations]
                    completions: List[List[Dict[str, str]]] = []
                    rewards: List[float] = []
                    for g in group_gens:
                        bd = score_completion(g["text"], rec["verifier_meta"])
                        completions.append([{"role": "assistant", "content": g["text"]}])
                        rewards.append(bd.total)
                        total_pass += int(bd.passed)
                        total_comps += 1
                    n_groups += 1
                    if len(set(rewards)) > 1:
                        n_non_degen += 1
                    out_row = {
                        "prompt": [{"role": "user", "content": rec["prompt"]}],
                        "completions": completions,
                        "rewards": rewards,
                    }
                    fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

        dump_summary = {
            "mode": "dump_offline_grpo",
            "model": args.model,
            "adapter": args.adapter,
            "graft_mode": args.graft_mode,
            "groups": n_groups,
            "non_degenerate_groups": n_non_degen,
            "completions": total_comps,
            "pass_rate": round(total_pass / max(1, total_comps), 4),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "out_path": str(args.dump_offline_grpo),
        }
        print(json.dumps(dump_summary, indent=2))
        return 0

    # Standard deterministic evaluation mode
    tier_stats: Dict[str, Dict[str, Any]] = {
        t: {"n": 0, "passed": 0, "reward_sum": 0.0, "think_tokens": []} for t in TIERS
    }
    pred_rows: List[Dict[str, Any]] = []
    all_think_tokens: List[int] = []
    total_recheck_samples = 0
    total_circuit_eq = 0
    total_model_eq = 0
    total_passed = 0
    total_reward = 0.0

    for start in range(0, len(records), args.batch_size):
        chunk = records[start : start + args.batch_size]
        prompts = [r["prompt"] for r in chunk]
        gens = generate_batch_with_graft(
            model,
            tokenizer,
            prompts,
            graft_mode=args.graft_mode,
            gate_probe=gate_probe,
            eq_token_ids=eq_token_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )
        for rec, g in zip(chunk, gens):
            meta = rec["verifier_meta"]
            vres = verify_prediction(g["text"], meta)
            think_text = extract_think_block(g["text"])
            rechecks = count_recheck_loops(think_text)

            tier = meta["tier"]
            st = tier_stats.setdefault(tier, {"n": 0, "passed": 0, "reward_sum": 0.0, "think_tokens": []})
            st["n"] += 1
            st["passed"] += int(vres.passed)
            st["reward_sum"] += vres.reward
            st["think_tokens"].append(g["think_tokens"])

            all_think_tokens.append(g["think_tokens"])
            total_recheck_samples += int(rechecks > 0)
            total_circuit_eq += g["circuit_written_eq"]
            total_model_eq += g["model_written_eq"]
            total_passed += int(vres.passed)
            total_reward += vres.reward

            pred_rows.append(
                {
                    "id": rec["id"],
                    "tier": tier,
                    "subtype": rec.get("subtype", ""),
                    "passed": vres.passed,
                    "reward": round(vres.reward, 6),
                    "reason": vres.reason,
                    "think_tokens": g["think_tokens"],
                    "gen_tokens": g["gen_tokens"],
                    "recheck_count": rechecks,
                    "circuit_written_eq": g["circuit_written_eq"],
                    "model_written_eq": g["model_written_eq"],
                    "prediction": g["text"],
                }
            )

    py_damage: Dict[str, Any] = {}
    if not args.no_py_damage_check:
        py_damage = measure_python_eq_damage(
            model,
            tokenizer,
            graft_mode=args.graft_mode,
            gate_probe=gate_probe,
            eq_token_ids=eq_token_ids,
            device=device,
        )

    n_total = max(1, len(records))
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "graft_mode": args.graft_mode,
        "seed": args.seed,
        "n_problems": len(records),
        "overall_accuracy": round(total_passed / n_total, 4),
        "mean_reward": round(total_reward / n_total, 4),
        "mean_think_tokens": round(statistics.mean(all_think_tokens), 2) if all_think_tokens else 0.0,
        "recheck_rate": round(total_recheck_samples / n_total, 4),
        "circuit_written_eq": total_circuit_eq,
        "model_written_eq": total_model_eq,
        "by_tier": {
            t: {
                "n": st["n"],
                "passed": st["passed"],
                "accuracy": round(st["passed"] / max(1, st["n"]), 4),
                "mean_reward": round(st["reward_sum"] / max(1, st["n"]), 4),
                "mean_think_tokens": round(statistics.mean(st["think_tokens"]), 2) if st["think_tokens"] else 0.0,
            }
            for t, st in sorted(tier_stats.items())
            if st["n"] > 0
        },
        **py_damage,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    if args.out_preds is not None:
        args.out_preds.parent.mkdir(parents=True, exist_ok=True)
        with args.out_preds.open("w", encoding="utf-8") as f:
            for row in pred_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
