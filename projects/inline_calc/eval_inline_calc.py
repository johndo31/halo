"""One-command evaluator and rollout generator for the inline calculator graft.

The "graft" is not a set of weights: it is `calc_coprocessor.py`, a safe Python AST calculator. While
the model is thinking, and also in its visible text after `</think>` (but never inside `<answer>...</answer>`,
code fences or an open JSON object; see `graft_common.calc_zone_allows`), every time its text ends in `=`
after an expression the calculator can evaluate, the result (rounded to 7 significant digits unless short
and exact) is injected as the next tokens (`<expr> = <result>`), and the model continues from there.

Evaluation (the `finetune.eval_command`):

    python projects/inline_calc/eval_inline_calc.py --model <hub id or merged checkpoint dir> --calc on

- Generates the held-out test split in-process from `geo_bench` (no data file; `--per-tier 50` gives
  150 problems: stackup, trig3d, assembly).
- Samples with Qwen's thinking settings (temperature 0.6, top_p 0.95, top_k 20), once per seed
  (default seeds 0 1 2), with a generous budget (`--max-new-tokens 16384`) and reports how often that
  budget was hit, so the cap is visible instead of silently deciding the score.
- Four arms via flags: base or trained model (`--model`) x calculator off or on (`--calc off|on`).
  `--calc gate` adds an optional learned probe on top of the deterministic trigger (experimental).
- Repeat guard (calc on, evaluation and rollouts alike): the calculator answers one whitespace-normalized
  expression at most `--calc-repeat-limit` times per sequence (default 2), then lets the model's own tokens
  through and counts `calc_suppressed_repeats`; `--no-calc-repeat-guard` disables it for an ablation.
- The trained model is loaded as a merged full checkpoint (made with Halo's
  scripts/after_training/merge_peft_adapters.py); no adapters are applied here.

Rollouts for offline GRPO: `--dump-offline-grpo out.jsonl --split train --num-generations 8`; add
`--train-phrasing` to re-word the train prompts with the SFT data's training phrasings (train_phrasing.py).

Other models (model_formats.py): `--model-family gpt-oss|gemma|gemma-e4b` evaluates openai/gpt-oss-20b,
google/gemma-4-26B-A4B-it or google/gemma-4-E4B-it (or a merged checkpoint of one, `--model <dir>`) in its native chat
format, with its recommended sampling, attention implementation and token budget as defaults. The completion is
decoded with its special tokens and its reasoning markers are mapped onto the `<think>R</think>C` view the trigger and
the grader read. The default `mimo` runs exactly as before (same prompt, sampling, stop tokens and result fingerprint).

Out-of-distribution sets (ood_eval.py): `--test-set rephrased` (geo_bench test problems in new wording) or
`--test-set gsm8k` (a fixed GSM8K test subset from the Hub), sized by `--ood-limit`; the default `geo` is the
benchmark as above. `--records-jsonl` scores the records of a file instead (replay_data.py: GSM8K train prompts for
the replay rows and the validation slice).

Dependencies: the public Halo image (torch, transformers). The torch-free parts live in
graft_common.py, gate_calibration.py, geo_bench.py, calc_reward.py, calc_coprocessor.py.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from calc_coprocessor import CALC_SEMANTICS
from calc_reward import completion_message, score_completion
from continuous_batching import CalcInjector, Job, build_generation_record, run_continuous
from eval_loop import EVAL_PROTOCOL, records_digest, run_eval, run_rollouts
from graft_common import (
    BASE_MODEL,
    DEFAULT_CALC_REPEAT_LIMIT,
    DEFAULT_PER_TIER,
    DEFAULT_SEEDS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    build_completion_loss_mask,
    build_eval_records,
)
from model_formats import FAMILIES, ModelFormat, get_format, native_eos_ids, token_id
from ood_eval import DEFAULT_OOD_LIMIT, TEST_SETS, build_ood_records, ood_run_config
from train_phrasing import phrasing_sha

THINK_CLOSE = "</think>"


# =============================================================================
# Model loading
# =============================================================================


def load_model_and_tokenizer(
    model_id: str, tokenizer_id: str, fmt: Optional[ModelFormat] = None
) -> Tuple[Any, Any, torch.device]:
    """Load a full (merged) checkpoint with the class Halo trains it as, and fail on missing weights. A non-MiMo
    format pins its attention implementation (gpt-oss eager: its attention sinks; Gemma 4 sdpa: head_dim 512)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    attn_impl = "sdpa"
    if fmt is not None and fmt.attn_implementation is not None:
        attn_impl = fmt.attn_implementation
    elif device.type == "cuda":
        try:
            import flash_attn  # noqa: F401

            attn_impl = "flash_attention_2"
        except Exception:
            attn_impl = "sdpa"

    config = AutoConfig.from_pretrained(model_id)
    archs = list(getattr(config, "architectures", None) or [])
    # Qwen3.5 checkpoints (model_type qwen3_5) are multimodal wrappers; Halo trains and merges them through
    # AutoModelForImageTextToText, so their text weights live under model.language_model.*.
    multimodal = any("ConditionalGeneration" in a for a in archs)
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    extra: Dict[str, Any] = {}
    qcfg = getattr(config, "quantization_config", None)
    qmethod = qcfg.get("quant_method") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", None)
    if fmt is not None and not fmt.is_mimo and str(getattr(qmethod, "value", qmethod)) == "mxfp4":
        # The gpt-oss hub checkpoint stores its experts in MXFP4. Dequantize to bf16 on load in every environment
        # (transformers otherwise runs the MXFP4 kernels when `kernels` and Triton are installed), so the base model
        # is evaluated in the same bf16 weights its merged SFT checkpoints have.
        from transformers import Mxfp4Config  # noqa: PLC0415

        extra["quantization_config"] = Mxfp4Config(dequantize=True)
    attn_arg: Any = attn_impl
    if getattr(config, "audio_config", None) is not None:
        # Gemma 4 E4B/E2B ship an audio tower whose attention has no SDPA path in transformers; it is never run on
        # text prompts, so give the towers eager attention and keep the requested backend for the text model.
        attn_arg = {"": attn_impl, "text_config": attn_impl, "vision_config": "eager", "audio_config": "eager"}
    model, info = cls.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation=attn_arg,
        device_map="cuda" if device.type == "cuda" else None,
        output_loading_info=True,
        **extra,
    )
    missing = [k for k in info.get("missing_keys", []) if "visual" not in k and "vision" not in k and "audio" not in k]
    if missing:
        raise RuntimeError(
            f"{model_id}: {len(missing)} text weights were not found in the checkpoint (e.g. {missing[:5]}). "
            f"Merge LoRA adapters with scripts/after_training/merge_peft_adapters.py before evaluating."
        )
    model.eval()
    if device.type != "cuda":
        model.to(device)
    return model, tokenizer, device


def render_generation_prompt(tokenizer: Any, prompt_text: str, fmt: Optional[ModelFormat] = None) -> str:
    """The chat template's generation prompt (thinking on). For MiMo this ends in `<|im_start|>assistant\\n`
    and the model itself opens `<think>`. A non-MiMo format renders with its own template file (the one its SFT rows
    are rendered with): gpt-oss ends in `<|start|>assistant`, Gemma 4 in `<|turn>model\\n` after a system turn
    holding `<|think|>`."""
    if fmt is not None and not fmt.is_mimo:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            **fmt.generation_template_kwargs(),
        )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def build_eq_token_set(tokenizer: Any) -> Set[int]:
    """Token ids whose text ends with `=` (optionally followed by spaces): the only ones that can end an
    expression the coprocessor should answer."""
    eq_ids: Set[int] = set()
    for tid in range(len(tokenizer)):
        piece = tokenizer.decode([tid])
        if piece.rstrip(" ").endswith("="):
            eq_ids.add(tid)
    return eq_ids


def eos_token_ids(tokenizer: Any, model: Any, fmt: Optional[ModelFormat] = None) -> List[int]:
    if fmt is not None and not fmt.is_mimo:
        return native_eos_ids(fmt, tokenizer)
    ids: Set[int] = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for src in (gen_eos, tokenizer.eos_token_id):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return sorted(ids)


# =============================================================================
# Optional learned gate (experimental; the default trigger is deterministic)
# =============================================================================


class GateProbe(torch.nn.Module):
    """Linear probe on the final hidden state AT the `=` token (standardized features)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, 1, dtype=torch.float32)
        self.register_buffer("mu", torch.zeros(hidden_size))
        self.register_buffer("sd", torch.ones(hidden_size))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj((h.float() - self.mu) / self.sd).squeeze(-1)


def find_final_norm(model: Any) -> torch.nn.Module:
    """The text decoder's final norm, whose output is `hidden_states[-1]`."""
    candidates: List[Any] = []
    if hasattr(model, "get_decoder"):
        try:
            candidates.append(model.get_decoder())
        except Exception:
            pass
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates += [getattr(inner, "language_model", None), inner]
    for dec in candidates:
        norm = getattr(dec, "norm", None) if dec is not None else None
        if isinstance(norm, torch.nn.Module):
            return norm
    raise RuntimeError("Could not locate the decoder's final norm for the gate hook.")


@torch.no_grad()
def _hidden_at_last_token(model: Any, tokenizer: Any, texts: Sequence[str], device: torch.device) -> torch.Tensor:
    out: List[torch.Tensor] = []
    for i in range(0, len(texts), 16):
        enc = tokenizer(list(texts[i : i + 16]), return_tensors="pt", padding=True, add_special_tokens=False)
        res = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            output_hidden_states=True,
            use_cache=False,
        )
        out.append(res.hidden_states[-1][:, -1, :].float().cpu())  # left padding: the last column is the "="
    return torch.cat(out, dim=0)


def fit_gate_probe(
    model: Any, tokenizer: Any, device: torch.device, fmt: Optional[ModelFormat] = None
) -> Tuple[GateProbe, Dict[str, Any]]:
    """Fit the probe on procedurally generated positives/negatives; report held-out metrics (split by problem). The
    calibration texts open with `<think>`; a non-MiMo format writes its native reasoning opener instead."""
    from gate_calibration import build_gate_calibration

    fit_items, ho_items = build_gate_calibration()

    def feats(items):
        if fmt is None or fmt.is_mimo:
            texts = [render_generation_prompt(tokenizer, it.prompt) + it.text for it in items]
        else:
            texts = [render_generation_prompt(tokenizer, it.prompt, fmt) + fmt.native_generation_prefix(it.text)
                     for it in items]
        labels = torch.tensor([float(it.label) for it in items])
        return _hidden_at_last_token(model, tokenizer, texts, device), labels

    X, y = feats(fit_items)
    Xh, yh = feats(ho_items)
    probe = GateProbe(X.shape[1])
    probe.mu.copy_(X.mean(0))
    probe.sd.copy_(X.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(X), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (probe(Xh) > 0).float()
    parseable = torch.tensor([bool(it.parses) for it in ho_items])
    neg = yh == 0
    metrics = {
        "fit_items": len(fit_items),
        "heldout_items": len(ho_items),
        "heldout_accuracy": round(float((pred == yh).float().mean()), 4),
        "heldout_tpr": round(float(pred[yh == 1].mean()), 4),
        "heldout_fpr": round(float(pred[neg].mean()), 4),
        "heldout_fpr_parseable_negatives": (
            round(float(pred[neg & parseable].mean()), 4) if bool((neg & parseable).any()) else None
        ),
    }
    return probe.to(device).eval(), metrics


# =============================================================================
# Generation with the inline coprocessor (one code path for every arm)
# =============================================================================


def _cache_kwarg(model: Any) -> str:
    """The keyword the model's forward takes its cache under (`cache` in current transformers)."""
    params = inspect.signature(model.forward).parameters
    return next((name for name in ("cache", "past_key_values") if name in params), "cache")


def _output_cache(out: Any) -> Any:
    for name in ("cache", "past_key_values"):
        cache = getattr(out, name, None)
        if cache is not None:
            return cache
    raise RuntimeError("The model returned no cache; continuous batching needs use_cache=True outputs.")


def _cache_layers(cache: Any) -> List[Any]:
    layers = getattr(cache, "layers", None)
    if not layers:
        raise RuntimeError(f"{type(cache).__name__} has no `layers`; the row eviction is written for the per-layer "
                           f"cache of transformers 5 (attention and linear-attention layers).")
    return list(layers)


def _zip_states(name: str, a: Any, others: Sequence[Any], fn: Callable[..., torch.Tensor]) -> Any:
    """`a` with each tensor `t` replaced by `fn(name, t, *us)`, `us` being the matching tensors of `others` (none
    for a plain map), through the lists, tuples and dicts a layer may keep its states in."""
    if any((a is None) != (b is None) for b in others):
        raise RuntimeError(f"cache state `{name}` is set in only some of the merged caches")
    if isinstance(a, torch.Tensor):
        return fn(name, a, *others)
    if isinstance(a, (list, tuple)):
        if any(len(b) != len(a) for b in others):
            raise RuntimeError(f"cache state `{name}` has a different number of entries in the merged caches")
        out = [_zip_states(name, x, [b[i] for b in others], fn) for i, x in enumerate(a)]
        return out if isinstance(a, list) else tuple(out)
    if isinstance(a, dict):
        return {k: _zip_states(name, x, [b[k] for b in others], fn) for k, x in a.items()}
    return a


def _map_cache_states(cache: Any, fn: Callable[..., torch.Tensor], others: Sequence[Any] = ()) -> None:
    """Replace every state tensor of every cache layer in place by `fn(attribute, t, *us)`, pairing it with each of
    `others`' tensors `us` at the same layer and attribute (none for a plain map).

    Full-attention layers hold `keys`/`values` [batch, heads, seq, head_dim]; Gated DeltaNet layers hold fixed-size
    conv and recurrent states [batch, ...]. Every state is batch-major."""
    layers = _cache_layers(cache)
    other_layers = [_cache_layers(o) for o in others]
    if any(len(ol) != len(layers) for ol in other_layers):
        raise RuntimeError(f"caches with different numbers of layers ({len(layers)} here) cannot be merged")
    for i, layer in enumerate(layers):
        for name, value in list(vars(layer).items()):
            setattr(layer, name, _zip_states(name, value, [getattr(ol[i], name) for ol in other_layers], fn))


def _is_seq_state(name: str) -> bool:
    return name in ("keys", "values")


class HFRowBackend:
    """Continuous-batching rows over a Hugging Face model with its KV + linear-attention cache.

    Each new row is prefilled alone (batch 1, no padding, like a batch-1 `generate`), then its cache
    is concatenated to the running rows: attention keys/values are left-padded with zeros to a common length and
    `mask` [rows, cache_len] marks the real tokens; the fixed-size Gated DeltaNet conv and recurrent states are taken
    as the single-row prefill left them. A pad token is thus never fed through the model: the linear-attention states
    only ever see a row's own tokens, and only the full-attention layers see padding, as masked key columns. Decode
    steps are batched; positions count each row's real tokens. Eviction selects rows in every state and trims padding
    columns no remaining row needs. Each row samples from its own torch.Generator seeded with `Job.seed`, so its tokens
    do not depend on its batch-mates except through bf16 numerics of the batched decode forward.

    Models with sliding-window layers (gpt-oss, Gemma 4) build `DynamicCache(config)` by default, whose sliding layers
    keep only the last window of keys/values, which the left-padded row merge and the cache-length check cannot line up
    with the mask. For a non-MiMo `fmt` each prefill therefore gets a config-less `DynamicCache()`: every layer keeps
    the full sequence, and the sliding layers still attend only within their window through the model's sliding mask
    (test_model_formats_torch.py: greedy tokens equal `model.generate`'s, through row merges, refills and calculator
    injections). MiMo (`fmt` None or mimo) keeps the model's own cache.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        calc: str,
        eq_ids: Set[int],
        gate: Optional[GateProbe],
        temperature: float,
        top_p: float,
        top_k: int,
        device: torch.device,
        calc_repeat_limit: Optional[int] = DEFAULT_CALC_REPEAT_LIMIT,
        fmt: Optional[ModelFormat] = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.calc = calc
        self.calc_repeat_limit = calc_repeat_limit
        self.eq_ids = eq_ids
        self.gate = gate
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.device = device
        self.fmt = None if fmt is None or fmt.is_mimo else fmt
        # Canonical-view decoding and a full-length cache for models with native reasoning markers (see class doc).
        self.view = None if self.fmt is None else self.fmt.to_canonical
        if self.fmt is None:
            think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
            self.think_close_id = think_close_id if isinstance(think_close_id, int) and think_close_id >= 0 else None
        else:
            self.think_close_id = token_id(tokenizer, self.fmt.think_close_token)
        self.cache_kw = _cache_kwarg(model)
        self.cache: Any = None
        self.mask: Optional[torch.Tensor] = None
        self.ids: List[List[int]] = []
        self.injectors: List[CalcInjector] = []
        self.generators: List[torch.Generator] = []
        self.calc_fires_done = 0
        self.hidden: Dict[str, torch.Tensor] = {}
        self._hook = None
        if gate is not None:

            def _capture(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                self.hidden["last"] = t[:, -1, :].float()

            self._hook = find_final_norm(model).register_forward_hook(_capture)

    def close(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def admit(self, jobs: Sequence[Job]) -> List[int]:
        caches, masks, logits, hidden = [], [], [], []
        for job in jobs:  # one unpadded prefill per row: no pad token enters any state
            cache, mask, last_logits = self._prefill(job)
            caches.append(cache)
            masks.append(mask)
            logits.append(last_logits)
            if self.gate is not None:
                hidden.append(self.hidden["last"])
        if self.gate is not None:
            self.hidden["last"] = torch.cat(hidden)
        ids: List[List[int]] = [[] for _ in jobs]
        injectors = [CalcInjector(self.tok, self.calc, self.eq_ids, self.calc_repeat_limit, view=self.view)
                     for _ in jobs]
        gens = [torch.Generator(device=self.device).manual_seed(j.seed) for j in jobs]
        tokens = self._choose(torch.cat(logits), ids, injectors, gens)
        if self.cache is not None:
            caches.insert(0, self.cache)
            masks.insert(0, self.mask)
        self.cache, self.mask = self._concat_rows(caches, masks)
        self.ids += ids
        self.injectors += injectors
        self.generators += gens
        self._verify_cache_length()
        return tokens

    def step(self) -> List[int]:
        last = torch.tensor([row[-1] for row in self.ids], device=self.device).unsqueeze(1)
        positions = self.mask.sum(-1, keepdim=True)  # real tokens already cached = position of the fed token
        self.mask = torch.cat([self.mask, self.mask.new_ones(self.mask.shape[0], 1)], dim=1)
        out = self.model(input_ids=last, attention_mask=self.mask, position_ids=positions, use_cache=True,
                         logits_to_keep=1, **{self.cache_kw: self.cache})
        self.cache = _output_cache(out)
        return self._choose(out.logits[:, -1, :], self.ids, self.injectors, self.generators)

    def finish(self, row: int, ended_by_eos: bool) -> Dict[str, Any]:
        ids = self.ids[row][:-1] if ended_by_eos else self.ids[row]
        self.calc_fires_done += self.injectors[row].fires
        return build_generation_record(self.tok, ids, ended_by_eos, self.injectors[row], self.think_close_id,
                                       view=self.view)

    def evict(self, keep: Sequence[int]) -> None:
        self.ids = [self.ids[i] for i in keep]
        self.injectors = [self.injectors[i] for i in keep]
        self.generators = [self.generators[i] for i in keep]
        if not keep:
            self.cache = self.mask = None
            return
        n_before = self.mask.shape[0]
        idx = torch.tensor(list(keep), device=self.device, dtype=torch.long)
        self.mask = self.mask.index_select(0, idx)
        lead = int(self.mask.any(dim=0).int().argmax())  # leading columns that are padding in every kept row

        def select(name: str, t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 0 or t.shape[0] != n_before:
                raise RuntimeError(f"cache state `{name}` {tuple(t.shape)} is not batch-major over {n_before} rows")
            t = t.index_select(0, idx)
            return t[..., lead:, :] if lead and _is_seq_state(name) else t

        _map_cache_states(self.cache, select)
        self.mask = self.mask[:, lead:]
        self._verify_cache_length()

    def status(self) -> str:
        fires = self.calc_fires_done + sum(inj.fires for inj in self.injectors)
        length = 0 if self.mask is None else self.mask.shape[1]
        return f"cache_len {length} calc_fires {fires}"

    def _prefill(self, job: Job) -> Tuple[Any, torch.Tensor, torch.Tensor]:
        """Prefill `job` alone: its cache, its all-ones mask [1, prompt_len] and its last-position logits [1, vocab]
        (and, with a gate, its last hidden state in `self.hidden`)."""
        enc = self.tok([render_generation_prompt(self.tok, job.prompt, self.fmt)], return_tensors="pt", padding=False,
                       add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        mask = torch.ones_like(input_ids)
        positions = torch.arange(input_ids.shape[1], device=self.device).unsqueeze(0)
        extra: Dict[str, Any] = {}
        if self.fmt is not None:
            from transformers import DynamicCache  # noqa: PLC0415

            extra[self.cache_kw] = DynamicCache()  # full-length layers, see the class docstring
        out = self.model(input_ids=input_ids, attention_mask=mask, position_ids=positions, use_cache=True,
                         logits_to_keep=1, **extra)
        return _output_cache(out), mask, out.logits[:, -1, :]

    @staticmethod
    def _concat_rows(caches: Sequence[Any], masks: Sequence[torch.Tensor]) -> Tuple[Any, torch.Tensor]:
        """The rows of all `caches` in order, in one cache (the first one's objects): keys/values left-padded with
        zeros to the longest, fixed-size linear-attention states concatenated as they are; and the matching mask."""
        length = max(m.shape[1] for m in masks)

        def concat(name: str, *parts: torch.Tensor) -> torch.Tensor:
            if _is_seq_state(name):
                parts = tuple(F.pad(t, (0, 0, length - t.shape[-2], 0)) for t in parts)
            elif any(t.shape[1:] != parts[0].shape[1:] for t in parts):
                raise RuntimeError(f"fixed-size cache state `{name}` differs between caches: "
                                   f"{[tuple(t.shape) for t in parts]}; the cache layout is not the one the row "
                                   f"merge is written for.")
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        if len(caches) > 1:
            _map_cache_states(caches[0], concat, others=caches[1:])
        return caches[0], torch.cat([F.pad(m, (length - m.shape[1], 0)) for m in masks])

    def _verify_cache_length(self) -> None:
        """Every attention keys/values state spans exactly the mask's columns, and states are batch-major."""
        rows, cols = self.mask.shape
        seen: List[str] = []

        def check(name: str, t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 0 or t.shape[0] != rows or (_is_seq_state(name) and t.shape[-2] != cols):
                raise RuntimeError(f"cache state `{name}` {tuple(t.shape)} does not match the {rows} x {cols} mask")
            seen.append(name)
            return t

        _map_cache_states(self.cache, check)
        if not any(_is_seq_state(n) for n in seen):
            raise RuntimeError("the cache holds no `keys`/`values` attention states; the row merge and padding trim "
                               "are written for transformers 5 attention cache layers.")

    def _choose(
        self,
        logits: torch.Tensor,
        ids: List[List[int]],
        injectors: Sequence[CalcInjector],
        gens: Sequence[torch.Generator],
    ) -> List[int]:
        """Each row's next token: the calculator's forced token, else a sample (temperature, top-k, top-p) from the
        row's own generator. The chosen token is appended to the row's ids."""
        hidden = self.hidden.get("last") if self.gate is not None else None
        chosen: List[Optional[int]] = []
        for b, row in enumerate(ids):
            gate_allows = None
            if hidden is not None:
                gate_allows = lambda b=b: float(self.gate(hidden[b : b + 1]).item()) > 0.0  # noqa: E731
            chosen.append(injectors[b].forced_token(row, gate_allows))
        to_sample = [b for b, t in enumerate(chosen) if t is None]
        if to_sample:
            sampled = self._sample(logits[to_sample].float(), [gens[b] for b in to_sample])
            for b, t in zip(to_sample, sampled, strict=True):
                chosen[b] = t
        for row, t in zip(ids, chosen, strict=True):
            row.append(t)
        return chosen  # type: ignore[return-value]

    def _sample(self, logits: torch.Tensor, gens: Sequence[torch.Generator]) -> List[int]:
        scores = logits / self.temperature
        if self.top_k > 0:  # exactly top_k candidates (HF also keeps ties with the k-th score)
            vals, idx = scores.topk(min(self.top_k, scores.shape[-1]), dim=-1)
        else:
            vals, idx = scores.sort(dim=-1, descending=True)
        if self.top_p < 1.0:
            # HF top-p: drop the low tail whose cumulative probability is <= 1 - top_p; always keep the top token.
            tail = vals.softmax(-1).flip(-1).cumsum(-1).flip(-1)
            drop = tail <= 1.0 - self.top_p
            drop[:, 0] = False
            vals = vals.masked_fill(drop, float("-inf"))
        probs = vals.softmax(-1)
        picks = torch.cat([torch.multinomial(probs[i], 1, generator=g) for i, g in enumerate(gens)])
        return idx.gather(1, picks.unsqueeze(1)).squeeze(1).tolist()


@torch.no_grad()
def generate_stream(
    model: Any,
    tokenizer: Any,
    jobs: Sequence[Job],
    on_result: Any,
    *,
    slots: int,
    calc: str,
    eq_ids: Set[int],
    eos_ids: Sequence[int],
    gate: Optional[GateProbe],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    device: torch.device,
    calc_repeat_limit: Optional[int] = DEFAULT_CALC_REPEAT_LIMIT,
    fmt: Optional[ModelFormat] = None,
) -> None:
    """Generate `jobs` with continuous batching over `slots` rows; `on_result(job, record)` as each one ends."""
    backend = HFRowBackend(model, tokenizer, calc=calc, eq_ids=eq_ids, gate=gate, temperature=temperature,
                           top_p=top_p, top_k=top_k, device=device, calc_repeat_limit=calc_repeat_limit, fmt=fmt)
    try:
        run_continuous(jobs, backend, slots=slots, eos_ids=eos_ids, max_new_tokens=max_new_tokens,
                       on_result=on_result)
    finally:
        backend.close()


# =============================================================================
# Main
# =============================================================================


def run_config(args: argparse.Namespace, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything that decides what a saved row means (not seeds, batch size or output paths)."""
    return {
        "protocol": EVAL_PROTOCOL,
        "mode": "rollouts" if args.dump_offline_grpo is not None else "eval",
        "model": args.model,
        "tokenizer": args.tokenizer,
        "calc": args.calc,
        # The repeat guard changes calc-on generations; off-arm rows do not depend on it.
        "calc_repeat_limit": args.calc_repeat_limit if args.calc != "off" else None,
        # Calculator semantics (degree-sign angles): only for calculator arms, so off-arm fingerprints stay as they were.
        **({"calc_semantics": CALC_SEMANTICS} if args.calc != "off" else {}),
        "gate_probe": str(args.gate_probe) if args.gate_probe else None,
        "split": args.split,
        "per_tier": args.per_tier,
        "limit": args.limit,
        "problems": records_digest(records),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        **({"num_generations": args.num_generations, "seed": args.seeds[0]} if args.dump_offline_grpo else {}),
        **ood_run_config(args.test_set, args.ood_limit),
        # Only when on, so the fingerprints of runs on the benchmark wording stay as they were.
        **({"train_phrasing_sha": phrasing_sha()} if args.train_phrasing else {}),
        # Only for a records file (its problems are in `problems`), so every other fingerprint stays as it was.
        **({"records_source": "jsonl"} if args.records_jsonl is not None else {}),
        # Only for a non-MiMo model (family and chat template digest), so MiMo fingerprints stay as they were.
        **get_format(args.model_family).run_config_fields(),
    }


def load_records_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Eval records from a JSONL file; each needs id, tier, prompt and verifier_meta, ids unique."""
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in records:
        missing = [k for k in ("id", "tier", "prompt", "verifier_meta") if k not in r]
        if missing:
            raise ValueError(f"{path}: record {r.get('id')!r} lacks {missing}")
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError(f"{path}: no records, or duplicate ids")
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the inline calculator graft (and dump offline GRPO rollouts).")
    ap.add_argument(
        "--model-family",
        choices=FAMILIES,
        default="mimo",
        help="Target model family (model_formats.py): chat format, reasoning markers, stop tokens and the defaults of "
        "--model, --tokenizer, sampling, --max-new-tokens and --batch-size. mimo (default): "
        f"{BASE_MODEL}; gpt-oss: openai/gpt-oss-20b; gemma: google/gemma-4-26B-A4B-it; gemma-e4b: "
        "google/gemma-4-E4B-it.",
    )
    ap.add_argument("--model", default=None,
                    help="Hub id or local dir of a FULL (merged) checkpoint (default: the family's base model).")
    ap.add_argument("--tokenizer", default=None,
                    help="Tokenizer and chat template (the same for every arm; default: the family's base model).")
    ap.add_argument(
        "--calc",
        choices=("off", "on", "gate"),
        default="on",
        help="off: no injection; on: deterministic trigger (thinking and visible text, never inside <answer>, "
        "code fences or open JSON); gate: on + learned probe (experimental).",
    )
    ap.add_argument(
        "--calc-repeat-limit",
        type=int,
        default=DEFAULT_CALC_REPEAT_LIMIT,
        help="Repeat guard: the calculator answers the same expression (whitespace-normalized) at most N times per "
        "sequence, then lets the model's own tokens through (counted as calc_suppressed_repeats). 0 disables it.",
    )
    ap.add_argument(
        "--no-calc-repeat-guard",
        action="store_const",
        const=0,
        dest="calc_repeat_limit",
        help="Disable the repeat guard (ablation; same as --calc-repeat-limit 0).",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Seeds to run (default 0 1 2).")
    ap.add_argument("--seed", type=int, default=None, help="Run a single seed (overrides --seeds).")
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--per-tier", type=int, default=DEFAULT_PER_TIER, help="Problems per tier (3 tiers).")
    ap.add_argument("--limit", type=int, default=None, help="Smoke test: keep the first N problems of each tier.")
    ap.add_argument(
        "--test-set",
        choices=TEST_SETS,
        default="geo",
        help="geo: the geo_bench split (default); rephrased: geo_bench test problems in wording never used in "
        "training; gsm8k: a fixed subset of the GSM8K test split (Hugging Face Hub, needs network).",
    )
    ap.add_argument(
        "--ood-limit",
        type=int,
        default=None,
        help=f"Size of an OOD test set: problems per tier for rephrased, problems for gsm8k (defaults "
        f"{DEFAULT_OOD_LIMIT}).",
    )
    ap.add_argument(
        "--records-jsonl",
        type=Path,
        default=None,
        help="Score the records of this JSONL file (id, tier, prompt, verifier_meta per line; replay_data.py writes "
        "them) instead of a benchmark split or OOD set.",
    )
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="Token budget (default per family: mimo 30000, gpt-oss 30000, gemma 8000, gemma-e4b 30000).")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Decode slots (continuous batching: a finished sequence's slot is refilled). Default per family, sized "
        "for an RTX 6000 PRO (96 GB) at the family's token budget: mimo 32 (30k tokens; use ~25 on 80 GB GPUs, more "
        "on larger ones), gpt-oss 16, gemma 10, gemma-e4b 24 (estimates, see model_formats.py).",
    )
    ap.add_argument("--temperature", type=float, default=None,
                    help=f"Default per family (mimo {DEFAULT_TEMPERATURE}, gpt-oss 1.0, gemma and gemma-e4b 1.0).")
    ap.add_argument("--top-p", type=float, default=None,
                    help=f"Default per family (mimo {DEFAULT_TOP_P}, gpt-oss 1.0, gemma and gemma-e4b 0.95).")
    ap.add_argument("--top-k", type=int, default=None,
                    help=f"Default per family (mimo {DEFAULT_TOP_K}, gpt-oss 0 = none, gemma and gemma-e4b 64).")
    ap.add_argument("--gate-probe", type=Path, default=None, help="Saved probe (.pt) for --calc gate; fit if absent.")
    ap.add_argument("--save-gate-probe", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--out-preds",
        type=Path,
        default=None,
        help="Per-problem JSONL, appended and fsynced as each problem finishes; a rerun with the same config resumes.",
    )
    ap.add_argument(
        "--restart",
        action="store_true",
        help="Archive existing results (renamed *.stale-<time>) instead of resuming or refusing on a config change.",
    )
    ap.add_argument(
        "--dump-offline-grpo",
        type=Path,
        default=None,
        help="Write Halo offline GRPO rows (first seed only) instead of evaluating; resumable like --out-preds.",
    )
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument(
        "--train-phrasing",
        action="store_true",
        help="Re-word train/val prompts with the SFT data's training phrasings (train_phrasing.py), e.g. for GRPO "
        "rollouts; not allowed on the test split, whose wording stays the benchmark's.",
    )
    args = ap.parse_args(argv)
    fmt = get_format(args.model_family)
    for name, default in (("model", fmt.base_model), ("tokenizer", fmt.base_model),
                          ("max_new_tokens", fmt.max_new_tokens), ("batch_size", fmt.batch_size_rtx6000),
                          ("temperature", fmt.temperature), ("top_p", fmt.top_p), ("top_k", fmt.top_k)):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if not fmt.is_mimo and args.dump_offline_grpo is not None:
        ap.error("--dump-offline-grpo is implemented for --model-family mimo only (the GRPO rows and their loss "
                 "masks are rendered in MiMo's chat format).")
    if args.temperature <= 0:
        ap.error("--temperature must be > 0: the seeds must sample different completions.")
    if args.seed is not None:
        args.seeds = [args.seed]
    if args.calc_repeat_limit < 0:
        ap.error("--calc-repeat-limit must be >= 0 (0 disables the guard).")
    if args.test_set == "geo" and args.ood_limit is not None:
        ap.error("--ood-limit applies to --test-set rephrased|gsm8k only.")
    if args.test_set != "geo" and (args.split != "test" or args.limit is not None or args.dump_offline_grpo):
        ap.error("--test-set rephrased|gsm8k is evaluation on test problems only: size it with --ood-limit, not "
                 "--split, --limit or --dump-offline-grpo.")
    if args.ood_limit is not None and args.ood_limit < 1:
        ap.error("--ood-limit must be >= 1.")
    if args.train_phrasing and (args.split == "test" or args.test_set != "geo"):
        ap.error("--train-phrasing applies to --split train|val of the geo test set only.")
    if args.records_jsonl is not None and (args.test_set != "geo" or args.limit is not None or args.train_phrasing
                                           or args.dump_offline_grpo is not None):
        ap.error("--records-jsonl scores the file's records as they are: no --test-set, --limit, --train-phrasing "
                 "or --dump-offline-grpo.")

    t_start = time.perf_counter()
    test_set_info: Dict[str, Any] = {}
    if args.records_jsonl is not None:
        records = load_records_jsonl(args.records_jsonl)
    elif args.test_set == "geo":
        records = build_eval_records(split=args.split, per_tier=args.per_tier, limit=args.limit,
                                     train_phrasing=args.train_phrasing)
    else:
        records, test_set_info = build_ood_records(args.test_set, args.ood_limit)
    config = run_config(args, records)
    print(json.dumps({"config": config}), flush=True)
    model, tokenizer, device = load_model_and_tokenizer(args.model, args.tokenizer, fmt)
    eq_ids = build_eq_token_set(tokenizer)
    eos_ids = eos_token_ids(tokenizer, model, fmt)

    gate: Optional[GateProbe] = None
    gate_metrics: Dict[str, Any] = {}
    if args.calc == "gate":
        if args.gate_probe is not None and args.gate_probe.exists():
            ckpt = torch.load(args.gate_probe, map_location=device, weights_only=True)
            gate = GateProbe(int(ckpt["hidden_size"])).to(device)
            gate.load_state_dict(ckpt["state_dict"])
            gate.eval()
            gate_metrics = dict(ckpt.get("metrics", {}))
        else:
            gate, gate_metrics = fit_gate_probe(model, tokenizer, device, fmt)
            if args.save_gate_probe is not None:
                args.save_gate_probe.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"hidden_size": gate.proj.in_features, "state_dict": gate.state_dict(), "metrics": gate_metrics},
                    args.save_gate_probe,
                )
        print(json.dumps({"gate_probe": gate_metrics}, indent=2), flush=True)

    def generate(jobs: Sequence[Job], on_result) -> None:
        generate_stream(
            model,
            tokenizer,
            jobs,
            on_result,
            slots=args.batch_size,
            calc=args.calc,
            eq_ids=eq_ids,
            eos_ids=eos_ids,
            gate=gate,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            device=device,
            calc_repeat_limit=args.calc_repeat_limit,
            fmt=fmt,
        )

    if args.dump_offline_grpo is not None:
        return dump_offline_grpo(tokenizer, records, args, config, generate, t_start)

    result = run_eval(
        records,
        args.seeds,
        generate,
        config,
        out_preds=args.out_preds,
        out_json=args.out_json,
        restart=args.restart,
        extra_result={"gate_probe": gate_metrics or None, **({"test_set": test_set_info} if test_set_info else {})},
    )
    result["elapsed_sec_this_run"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed"}, indent=2), flush=True)
    return 0


def dump_offline_grpo(tokenizer: Any, records, args, config, generate, t_start: float) -> int:
    """Sample `--num-generations` rollouts per prompt (calculator as configured), score them with calc_reward,
    and append Halo offline GRPO rows with a per-token `completion_loss_mask` (0 on calculator-injected
    tokens, 1 on model-sampled tokens), resumably (see eval_loop.run_rollouts).

    Injected token spans and text also go to a sidecar file (`<out>.injected.jsonl`) and their share of all
    completion tokens is reported. Completions that hit the token limit inside the thinking are dropped:
    rendering them as a chat turn would invent a `</think>` the model never wrote.
    """

    def group_fn(rec, group):
        prompt_msgs = [{"role": "user", "content": rec["prompt"]}]
        completions: List[List[Dict[str, str]]] = []
        rewards: List[float] = []
        loss_masks: List[List[int]] = []
        side: List[Dict[str, Any]] = []
        stats = {"completions": 0, "passed": 0, "gen_tokens": 0, "injected_tokens": 0,
                 "dropped_unfinished": 0, "degenerate": 0, "calc_suppressed_repeats": 0}
        for g in group:
            stats["calc_suppressed_repeats"] += g.get("calc_suppressed_repeats", 0)
            msg = completion_message(g["text"]) if g["finished"] else None
            if msg is None:
                stats["dropped_unfinished"] += 1
                continue
            bd = score_completion(g["text"], rec["verifier_meta"])
            loss_mask = build_completion_loss_mask(tokenizer, prompt_msgs, msg, g["text"], g["injected_char_spans"])
            completions.append([msg])
            rewards.append(bd.total)
            loss_masks.append(loss_mask)
            side.append({k: g[k] for k in ("gen_tokens", "injected_tokens", "injected_token_spans", "injected_text",
                                           "calc_suppressed_repeats")})
            stats["completions"] += 1
            stats["passed"] += int(bd.passed)
            stats["gen_tokens"] += g["gen_tokens"]
            stats["injected_tokens"] += g["injected_tokens"]
        if len(completions) < 2:
            return None, {}, stats
        stats["degenerate"] = int(len(set(rewards)) == 1)
        row = {"prompt": prompt_msgs, "completions": completions, "rewards": rewards,
               "completion_loss_mask": loss_masks}
        return row, {"completions": side}, stats

    summary = run_rollouts(
        records,
        args.num_generations,
        args.seeds[0],
        generate,
        group_fn,
        config,
        out_path=args.dump_offline_grpo,
        restart=args.restart,
    )
    summary["model"] = args.model
    summary["elapsed_sec_this_run"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit("rollout generation incomplete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
