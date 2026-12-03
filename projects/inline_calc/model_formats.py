"""Per-model formats: everything the inline calculator needs to know about a target model's chat format.

The evaluator, the calculator trigger, the grader and the reward all work on one internal view of a completion, the
canonical text `<think>` + reasoning + `</think>` + visible answer (MiMo's own format). For MiMo the canonical text IS
the decoded completion, and none of its code paths change. For the other models the completion is decoded WITHOUT
skipping special tokens and its native reasoning markers are mapped onto that view:

- gpt-oss (harmony): `<|channel|>analysis<|message|>` ... `<|end|>` is the reasoning, then
  `<|start|>assistant<|channel|>final<|message|>` ... `<|return|>` the answer. Training rows carry the reasoning in
  the `thinking` field the harmony template reads.
- Gemma 4: `<|channel>thought` + `\\n` ... `\\n<channel|>` is the reasoning, the answer follows, `<turn|>` ends the
  turn. Thinking is switched on by `<|think|>` in the system turn (Halo's gemma4-reasoning-effort template renders it
  by default). Training rows carry the reasoning in `reasoning_content`.

So `calc_zone_allows`, `geo_bench`'s grader and `calc_reward` stay format-free: the calculator fires inside the
reasoning and in the visible text under the same rules as for MiMo, and never inside `<answer>`, code or JSON.

Python 3.12 stdlib only (CPU-testable).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent.parent

FAMILIES = ("mimo", "gpt-oss", "gemma", "gemma-e4b")
DEFAULT_FAMILY = "mimo"
_ALIASES = {"gptoss": "gpt-oss", "gpt_oss": "gpt-oss", "gemma4": "gemma", "gemma-4": "gemma", "gemma4-e4b": "gemma-e4b",
            "e4b": "gemma-e4b"}

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# The training and evaluation render of gpt-oss: Halo's harmony template (jinja-templates/gpt-oss/gpt-oss-harmony.jinja)
# with the system turn's `Current date` fixed instead of `strftime_now`, so a prompt does not change from day to day
# and training rows and eval prompts match byte for byte. test_model_formats.py holds it to Halo's file.
GPTOSS_TEMPLATE = "projects/inline_calc/chat_templates/gpt-oss-harmony-fixed-date.jinja"
GPTOSS_FIXED_DATE = "2026-01-01"
# Gemma 4: Halo's template, thinking on unless enable_thinking is false (the hub template defaults it off); it renders
# the generation prompt like the hub template with enable_thinking=True and an assistant turn's reasoning_content as
# the thought channel (tests/cpu/config/test_gemma4_effort_template.py, and test_model_formats.py here).
GEMMA_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"


@dataclass(frozen=True)
class ModelFormat:
    """One target model. MiMo's entry only restates the values the code already used; `native_markers` False means
    every MiMo code path runs exactly as before this module existed."""

    family: str
    base_model: str
    # Names: Hub model repos `<hf_user>/<hf_model_prefix>-<tag>`, SFT dataset `<hf_user>/<hf_dataset>`.
    hf_model_prefix: str
    hf_dataset: str
    sft_yaml: str
    # Sampling (each model's recommended settings, sources in FORMATS below).
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    # Decode slots on one 96 GB RTX PRO 6000 at `max_new_tokens` (arithmetic in FORMATS below).
    batch_size_rtx6000: int
    native_markers: bool
    # None: MiMo's existing choice (flash_attention_2 when installed on CUDA, else sdpa).
    attn_implementation: Optional[str] = None
    # Repo-relative chat template used for eval AND training; None: the tokenizer's own.
    chat_template: Optional[str] = None
    # Extra apply_chat_template kwargs of the generation prompt (MiMo: enable_thinking=True, as before).
    template_kwargs: Tuple[Tuple[str, Any], ...] = ()
    # The token that closes the reasoning (think_tokens counts up to it).
    think_close_token: str = THINK_CLOSE
    # The tokens that end generation. Empty: MiMo's union of generation_config, tokenizer eos and <|im_end|>.
    eos_tokens: Tuple[str, ...] = ()
    # Short key prefix for run_modal step keys, files and checkpoints ("" keeps MiMo's names unchanged).
    key_prefix: str = ""
    # Prefix of the native SFT data (files, data step, Hub dataset): models whose rows render identically share it.
    data_key: str = ""
    # GPU of the SFT stage when it differs from the eval GPU (None: the launcher's GPU).
    train_gpu: Optional[str] = None
    # Tokens whose ids the exported config must not list as eos (training-only terminators, see restore_export_eos).
    train_only_eos_tokens: Tuple[str, ...] = ()
    export_eos: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_mimo(self) -> bool:
        return self.family == "mimo"

    @property
    def is_gemma(self) -> bool:
        return self.family.startswith("gemma")

    def chat_template_path(self) -> Optional[Path]:
        return None if self.chat_template is None else REPO_DIR / self.chat_template

    def chat_template_text(self) -> Optional[str]:
        path = self.chat_template_path()
        return None if path is None else path.read_text(encoding="utf-8")

    def generation_template_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments for `tokenizer.apply_chat_template` of a generation prompt (besides the messages)."""
        kw: Dict[str, Any] = dict(self.template_kwargs)
        text = self.chat_template_text()
        if text is not None:
            kw["chat_template"] = text
        return kw

    def to_canonical(self, native: str) -> str:
        """The canonical `<think>R</think>C` view of a completion decoded with its special tokens."""
        if self.family == "gpt-oss":
            return _harmony_to_canonical(native)
        if self.is_gemma:
            return _gemma_to_canonical(native)
        return native

    def native_generation_prefix(self, canonical: str) -> str:
        """Model text after the generation prompt for a canonical prefix that opens with `<think>` (gate calibration
        items): the native reasoning opener in place of `<think>`."""
        if self.is_mimo or not canonical.startswith(THINK_OPEN):
            return canonical
        opener = "<|channel|>analysis<|message|>" if self.family == "gpt-oss" else "<|channel>thought"
        return opener + canonical[len(THINK_OPEN):]

    def native_assistant_message(self, message: Mapping[str, Any]) -> Dict[str, Any]:
        """A canonical assistant message `{reasoning_content, content}` as this model's chat template takes it.

        gpt-oss: `thinking` (rendered verbatim between `<|channel|>analysis<|message|>` and `<|end|>`) and the answer
        as `content`. Gemma: `reasoning_content` (the template writes `<|channel>thought\\n` + it + `\\n<channel|>`, so
        one leading and one trailing newline of the stored reasoning are dropped) and `content`. Both templates trim
        or own the separator before the answer, so one leading newline of `content` is dropped too."""
        if self.is_mimo:
            return dict(message)
        reasoning = str(message.get("reasoning_content") or "")
        content = str(message.get("content") or "")
        if reasoning.startswith("\n"):
            reasoning = reasoning[1:]
        if reasoning.endswith("\n"):
            reasoning = reasoning[:-1]
        if content.startswith("\n"):
            content = content[1:]
        if self.family == "gpt-oss":
            return {"role": "assistant", "thinking": reasoning, "content": content}
        return {"role": "assistant", "reasoning_content": reasoning, "content": content}

    def native_sft_row(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        """A generate_dataset.py SFT row with its assistant turns in this model's native message format."""
        out = dict(row)
        out["messages"] = [self.native_assistant_message(m) if m.get("role") == "assistant" else dict(m)
                           for m in row["messages"]]
        return out

    def run_config_fields(self) -> Dict[str, Any]:
        """Run-config fields of this model (none for MiMo, so MiMo fingerprints stay as they were)."""
        if self.is_mimo:
            return {}
        text = self.chat_template_text()
        return {"model_family": self.family,
                "chat_template_sha": None if text is None else _sha16(text)}


def _sha16(text: str) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# Harmony: a role header (`<|start|>assistant`, possibly ` to=...`), a channel header up to `<|message|>`, `<|end|>`,
# and any other harmony special token (`<|return|>`, `<|call|>`, `<|endoftext|>`, `<|constrain|>`, ...).
_HARMONY_RE = re.compile(r"<\|start\|>[^<]*|<\|channel\|>([^<]*)<\|message\|>|<\|end\|>|<\|[a-z_]+\|>")


def _harmony_to_canonical(text: str) -> str:
    """Analysis channels become `<think>...</think>`; every other channel's text is visible text; headers and other
    special tokens disappear. Left to right and token-local, so the view of a prefix is a prefix of the view."""
    out: List[str] = []
    pos = 0
    in_analysis = False
    for m in _HARMONY_RE.finditer(text):
        out.append(text[pos:m.start()])
        pos = m.end()
        if m.group(1) is not None:
            channel = (m.group(1).split() or [""])[0]
            if channel == "analysis" and not in_analysis:
                out.append(THINK_OPEN)
                in_analysis = True
            elif channel != "analysis" and in_analysis:
                out.append(THINK_CLOSE)
                in_analysis = False
        elif m.group(0) == "<|end|>" and in_analysis:
            out.append(THINK_CLOSE)
            in_analysis = False
    out.append(text[pos:])
    return "".join(out)


# Gemma 4: `<|channel>` (+ its name `thought`) opens the reasoning, `<channel|>` closes it; other special tokens
# (`<turn|>`, `<|turn>`, `<eos>`, `<|tool_response>`, `<|"|>`, ...) disappear.
_GEMMA_RE = re.compile(r"<\|channel>(?:thought)?|<channel\|>|<\|[^<>|\s]*\|?>|<[^<>|\s]+\|>|<(?:bos|eos|pad)>")


def _gemma_to_canonical(text: str) -> str:
    out: List[str] = []
    pos = 0
    in_thought = False
    for m in _GEMMA_RE.finditer(text):
        out.append(text[pos:m.start()])
        pos = m.end()
        tok = m.group(0)
        if tok.startswith("<|channel>") and not in_thought:
            out.append(THINK_OPEN)
            in_thought = True
        elif tok == "<channel|>" and in_thought:
            out.append(THINK_CLOSE)
            in_thought = False
    out.append(text[pos:])
    return "".join(out)


# -------------------------------------------------------------------------------------------------
# The three models
# -------------------------------------------------------------------------------------------------
#
# Decode batch size on one RTX PRO 6000 (96 GB), sized like MiMo's measured 32: the KV cache of all slots padded to
# the full token budget is kept at about half of the memory left after the weights and ~6 GB of working memory
# (MiMo: 32 KiB/token x 30.3k tokens = ~1.0 GB per sequence, 32 sequences = 32 GB of ~71 GB free). The cache keeps
# every layer at full length (eval_inline_calc builds a config-less DynamicCache for these models, see there), so
# sliding-window layers count in full:
# - gpt-oss-20b: 24 layers x 8 KV heads x 64 dims x 2 (K, V) x 2 B = 48 KiB/token; 30.3k tokens -> ~1.49 GB per
#   sequence. Weights ~42 GB bf16 (the MXFP4 experts load dequantized). Free ~48 GB -> 24 GB / 1.49 GB = 16 slots.
# - gemma-4-26B-A4B: 25 sliding layers x 8 KV heads x 256 dims + 5 full layers x 2 KV heads x 512 dims, x 2 (K, V)
#   x 2 B = 200 + 20 = 220 KiB/token; 8.3k tokens -> ~1.83 GB per sequence. Weights ~52 GB bf16. Free ~38 GB ->
#   19 GB / 1.83 GB = 10 slots.
# - gemma-4-E4B (dense, 42 layers): the last 18 layers are KV-shared (they read an earlier layer's keys/values and
#   add no cache layer), so 24 layers hold a cache: 20 sliding x 2 KV heads x 256 dims + 4 full x 2 KV heads x 512
#   dims, x 2 (K, V) x 2 B = 40 + 16 = 56 KiB/token (the 512-token window does not shrink it: every layer is kept at
#   full length). At 30.3k tokens -> ~1.74 GB per sequence; 24 slots = ~42 GB. Weights 16.0 GB bf16 (8.0B parameters
#   with the vision/audio towers and per-layer embeddings) + ~6 GB working memory -> ~64 GB of 96 GB, so 24 slots fit
#   at the full 30k budget (above the half-of-free rule, which would give 21, with ~32 GB headroom).
# These are estimates, not measurements: a first smoke run should log peak memory before a full eval.

FORMATS: Dict[str, ModelFormat] = {
    "mimo": ModelFormat(
        family="mimo",
        base_model="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        hf_model_prefix="inline-calc-mimo-9b",
        hf_dataset="inline-calc-sft",
        sft_yaml="sft_mimo_9b.yaml",
        # Qwen's recommended sampling for thinking mode (also the model's generation_config.json).
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_new_tokens=30000,
        batch_size_rtx6000=32,
        native_markers=False,
        template_kwargs=(("enable_thinking", True),),
    ),
    "gpt-oss": ModelFormat(
        family="gpt-oss",
        base_model="openai/gpt-oss-20b",
        hf_model_prefix="inline-calc-gptoss-20b",
        hf_dataset="inline-calc-sft-gptoss",
        sft_yaml="sft_gptoss_20b.yaml",
        # OpenAI's recommendation for gpt-oss: "We recommend sampling with temperature=1.0 and top_p=1.0"
        # (openai/gpt-oss README and the openai/gpt-oss-20b model card); no top-k (the checkpoint's
        # generation_config.json sets none, and HF's implicit top_k=50 is not part of the recommendation).
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_new_tokens=30000,
        batch_size_rtx6000=16,
        native_markers=True,
        # Live (frozen) attention sinks need a sink-carrying kernel; FA2 drops them (agent-docs/models/gpt-oss.md).
        attn_implementation="eager",
        chat_template=GPTOSS_TEMPLATE,
        think_close_token="<|end|>",
        # <|return|> ends the final answer, <|call|> a tool call (the checkpoint's generation_config lists both).
        eos_tokens=("<|return|>", "<|call|>"),
        key_prefix="gptoss",
        data_key="gptoss",
        # LoRA keeps the sinks live and frozen, which needs FA4 (or eager); FA4 does not run on the RTX PRO 6000
        # (compute capability 12.x), so the SFT stage runs on a B200.
        train_gpu="B200",
        train_only_eos_tokens=("<|end|>",),
        export_eos={"config": 200002, "generation_config": [200002, 199999, 200012]},
    ),
    "gemma": ModelFormat(
        family="gemma",
        base_model="google/gemma-4-26B-A4B-it",
        hf_model_prefix="inline-calc-gemma4-26b",
        hf_dataset="inline-calc-sft-gemma4",
        sft_yaml="sft_gemma4_26b.yaml",
        # google/gemma-4-26B-A4B-it generation_config.json: temperature 1.0, top_p 0.95, top_k 64.
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        max_new_tokens=8000,
        batch_size_rtx6000=10,
        native_markers=True,
        # Full-attention layers run at head_dim 512, which no FlashAttention kernel takes (agent-docs/models/gemma4.md).
        attn_implementation="sdpa",
        chat_template=GEMMA_TEMPLATE,
        think_close_token="<channel|>",
        # <turn|> ends the model turn, <eos> the sequence (the checkpoint's generation_config also lists
        # <|tool_response>, the stop after a tool call).
        eos_tokens=("<turn|>", "<eos>", "<|tool_response>"),
        key_prefix="gemma4",
        data_key="gemma4",
    ),
    "gemma-e4b": ModelFormat(
        family="gemma-e4b",
        base_model="google/gemma-4-E4B-it",
        hf_model_prefix="inline-calc-gemma4-e4b",
        # Same rows as the 26B: same template (Halo's), same message dicts; the tokenizer configs are identical.
        hf_dataset="inline-calc-sft-gemma4",
        sft_yaml="sft_gemma4_e4b.yaml",
        # google/gemma-4-E4B-it generation_config.json: temperature 1.0, top_p 0.95, top_k 64.
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        max_new_tokens=30000,
        batch_size_rtx6000=24,
        native_markers=True,
        attn_implementation="sdpa",  # full-attention layers at head_dim 512, as the 26B
        chat_template=GEMMA_TEMPLATE,
        think_close_token="<channel|>",
        eos_tokens=("<turn|>", "<eos>", "<|tool_response>"),
        key_prefix="gemma4e4b",
        data_key="gemma4",
    ),
}


def resolve_family(name: Optional[str]) -> str:
    key = (name or DEFAULT_FAMILY).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in FORMATS:
        raise ValueError(f"unknown model family {name!r}; choose from {FAMILIES}")
    return key


def get_format(name: Optional[str] = None) -> ModelFormat:
    return FORMATS[resolve_family(name)]


def token_id(tokenizer: Any, token: str) -> int:
    """The id of a special token the tokenizer must know (an unknown token maps to unk or None: refused)."""
    tid = tokenizer.convert_tokens_to_ids(token)
    unk = getattr(tokenizer, "unk_token_id", None)
    is_unk = unk is not None and tid == unk and token != getattr(tokenizer, "unk_token", None)
    if not isinstance(tid, int) or tid < 0 or is_unk:
        raise ValueError(f"{getattr(tokenizer, 'name_or_path', 'tokenizer')}: token {token!r} is not in the vocabulary")
    return tid


def native_eos_ids(fmt: ModelFormat, tokenizer: Any) -> List[int]:
    """The stop tokens of a non-MiMo model, from the format alone: a merged checkpoint's configs may list training-only
    terminators (gpt-oss `<|end|>`, see restore_export_eos), which must never stop generation."""
    if fmt.is_mimo:
        raise ValueError("MiMo keeps eval_inline_calc.eos_token_ids")
    return sorted({token_id(tokenizer, t) for t in fmt.eos_tokens})


def think_token_count(ids: Sequence[int], close_id: Optional[int], canonical_text: str) -> int:
    """Generated tokens up to the reasoning close (non-MiMo): its index when present; all tokens while the reasoning
    is still open; 0 when the model wrote no reasoning at all."""
    ids = list(ids)
    if close_id is not None and close_id in ids:
        return ids.index(close_id)
    return len(ids) if THINK_OPEN in canonical_text else 0


def restore_export_eos(model_dir: Path, fmt: ModelFormat) -> List[str]:
    """Undo a training-only eos override in a merged checkpoint's config files (gpt-oss: `<|end|>` is a terminator
    only so that Halo's completion mask trains the analysis channel). Returns the files rewritten."""
    if not fmt.export_eos:
        return []
    changed: List[str] = []
    for name, key in (("config.json", "config"), ("generation_config.json", "generation_config")):
        path = Path(model_dir) / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("eos_token_id") != fmt.export_eos[key]:
            data["eos_token_id"] = fmt.export_eos[key]
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            changed.append(name)
    return changed
