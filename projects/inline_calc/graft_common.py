"""Torch-free helpers shared by the evaluator, the Modal launcher and the CPU tests.

- The evaluation set: generated deterministically from `geo_bench` (no data file needed).
- The chat format of the target model: a minimal, faithful Python port of the no-tools path
  of `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`'s `chat_template.jinja`, used by the CPU tests
  (the evaluator itself renders with the tokenizer's real template).
- Offline GRPO rows in Halo's `prompt` / `completions` / `rewards` schema, with the reasoning
  in `reasoning_content` and the answer in `content`.

Python 3.12 stdlib only.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from geo_bench import TIERS, generate_tier
from calc_reward import completion_message
from train_phrasing import training_prompt

BASE_MODEL = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"

# Qwen's recommended sampling for thinking mode (also the model's generation_config.json).
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_PER_TIER = 50
# The calculator answers one normalized expression at most this many times per sequence (repeat guard, see
# continuous_batching.CalcInjector); 0 disables the guard.
DEFAULT_CALC_REPEAT_LIMIT = 2

# What Halo's SFT `assistant_message_template` must be for this template.
ASSISTANT_PREFIX = "<|im_start|>assistant\n"

# The exact template fragments the port below relies on. The CPU test asserts each one is present in
# the downloaded chat_template.jinja, so a template change breaks the test instead of the port.
TEMPLATE_FRAGMENTS = (
    "{%- set reasoning = message.reasoning_content if message.reasoning_content is string else '' -%}",
    "{{- '<|im_start|>assistant\\n<think>' ~ reasoning ~ '</think>' ~ content -}}",
    "{{- '<|im_end|>' -}}",
    "{{- '<|im_start|>' ~ message.role ~ '\\n' ~ body -}}",
    "{%- if add_generation_prompt -%}",
    "{{- '<|im_start|>assistant\\n' -}}",
    "{%- if enable_thinking is false -%}",
    "{{- '<think></think>' -}}",
)


_ANSWER_OPEN = "<answer>"
_ANSWER_CLOSE = "</answer>"


def calc_zone_allows(text: str) -> bool:
    """Whether the calculator may answer an `=` that ends `text` (the completion generated so far).

    The calculator fires in the thinking AND in the visible answer after `</think>` (the base model often
    writes `<think></think>` and calculates in the visible text), but never:
      - inside `<answer>...</answer>` (an unclosed `<answer>` anywhere), nor anywhere after an `<answer>` tag
        has been opened in the visible text (the graded answer is the model's own);
      - inside a fenced code block (an odd number of ``` markers in the current region, i.e. since `<think>`
        or since `</think>`), nor inside inline `code` on the current line;
      - inside an unclosed `{...}` in the current paragraph (JSON objects, dicts; balanced LaTeX braces such as
        `\\sqrt{2}` are fine).
    The same rule applies to every calculator-on arm and to rollout generation.
    """
    low = text.lower()
    if low.rfind(_ANSWER_OPEN) > low.rfind(_ANSWER_CLOSE):
        return False
    if "</think>" in text:
        region = text.rsplit("</think>", 1)[1]
        if _ANSWER_OPEN in region.lower():
            return False
    else:
        region = text.split("<think>", 1)[1] if "<think>" in text else text
    if region.count("```") % 2 == 1:
        return False
    line = region.rsplit("\n", 1)[-1]
    if line.replace("```", "").count("`") % 2 == 1:
        return False
    paragraph = re.split(r"\n[ \t]*\n", region)[-1]
    if paragraph.count("{") > paragraph.count("}"):
        return False
    return True


def build_eval_records(
    split: str = "test",
    per_tier: int = DEFAULT_PER_TIER,
    limit: Optional[int] = None,
    tiers: Sequence[str] = TIERS,
    train_phrasing: bool = False,
) -> List[Dict[str, Any]]:
    """The benchmark split as eval records, generated in-process (identical to generate_dataset.py's split).

    `limit` keeps the first `limit` problems of each tier, so a smoke run still covers every tier.
    `train_phrasing` re-words each prompt with the SFT data's training phrasings (`train_phrasing.py`), for
    GRPO rollouts on the train split; refused for the test split, whose wording stays the benchmark's.
    """
    if train_phrasing and split == "test":
        raise ValueError("train_phrasing is for train/val prompts only; the test split keeps the benchmark wording")
    records: List[Dict[str, Any]] = []
    for tier in tiers:
        problems = generate_tier(tier, split=split, count=per_tier)
        if limit is not None:
            problems = problems[:limit]
        for p in problems:
            records.append(
                {
                    "id": p.id,
                    "tier": p.tier,
                    "subtype": p.subtype,
                    "prompt": training_prompt(p)[1] if train_phrasing else p.prompt,
                    "verifier_meta": p.verifier_meta,
                }
            )
    return records


def _render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) if isinstance(part, Mapping) else str(part) for part in content)
    return ""


def render_mimo_chat(
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: Optional[bool] = None,
) -> str:
    """Port of the MiMo-V2.6-Distill-Qwen-9B chat template for text messages without tools."""
    out: List[str] = []
    for message in messages:
        if message.get("role") == "assistant":
            reasoning = message.get("reasoning_content")
            reasoning = reasoning if isinstance(reasoning, str) else ""
            out.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{_render_content(message.get('content'))}")
            out.append("<|im_end|>")
        else:
            out.append(f"<|im_start|>{message['role']}\n{_render_content(message.get('content'))}<|im_end|>")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            out.append("<think></think>")
    return "".join(out)


def clamp_token_spans(spans: Sequence[Sequence[int]], gen_len: int) -> List[List[int]]:
    """Clamp recorded `[start, end]` token spans to `[0, gen_len]` and drop empty spans."""
    clamped: List[List[int]] = []
    for s, e in spans:
        cs = max(0, min(int(s), gen_len))
        ce = max(0, min(int(e), gen_len))
        if cs < ce:
            clamped.append([cs, ce])
    return clamped


def _token_char_offsets(tokenizer: Any, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return `(input_ids, [(char_start, char_end), ...])` for `text` with `add_special_tokens=False`."""
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        if len(offsets) == len(ids):
            return ids, offsets
    except (TypeError, NotImplementedError, KeyError):
        pass

    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    offsets = []
    prev = 0
    for i in range(1, len(ids) + 1):
        cur = len(tokenizer.decode(ids[:i], skip_special_tokens=False))
        offsets.append((prev, cur))
        prev = cur
    return ids, offsets


def build_completion_loss_mask(
    tokenizer: Any,
    prompt_messages: Sequence[Mapping[str, Any]],
    assistant_message: Mapping[str, Any],
    gen_text: str,
    injected_char_spans: Sequence[Sequence[int]],
) -> List[int]:
    """Build a 0/1 per-token loss mask aligned with Halo offline GRPO's re-tokenized `completion_input_ids`.

    `0` marks any token overlapping a calculator-injected character span; `1` marks model-sampled tokens.
    """
    prompt_text = tokenizer.apply_chat_template(list(prompt_messages), tokenize=False, add_generation_prompt=False)
    full_text = tokenizer.apply_chat_template(
        list(prompt_messages) + [dict(assistant_message)], tokenize=False, add_generation_prompt=False
    )
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template broke prefix invariant when building completion_loss_mask.")
    completion_text = full_text[len(prompt_text) :]

    ids, offsets = _token_char_offsets(tokenizer, completion_text)
    if not injected_char_spans:
        return [1] * len(ids)

    shifted = _shift_spans_into_completion(completion_text, assistant_message, gen_text, injected_char_spans)
    return [0 if any(te > cs and ts < ce for cs, ce in shifted) else 1 for ts, te in offsets]


def _shift_spans_into_completion(
    completion_text: str,
    assistant_message: Mapping[str, Any],
    gen_text: str,
    injected_char_spans: Sequence[Sequence[int]],
) -> List[Tuple[int, int]]:
    """Map injected character spans of the raw generation onto the rendered completion text.

    Spans in the reasoning and in the visible content (calculator results after `</think>`) are shifted
    separately, so text the chat row drops (anything before `<think>`) cannot misalign the content spans.
    """
    spans = [(int(cs), int(ce)) for cs, ce in injected_char_spans if ce > cs]
    base = completion_text.find(gen_text)
    if base >= 0:
        return [(cs + base, ce + base) for cs, ce in spans]

    reasoning = str(assistant_message.get("reasoning_content") or "")
    content = str(assistant_message.get("content") or "")
    close = "</think>"
    if close in gen_text:
        c_gen = gen_text.rindex(close) + len(close)
        head = gen_text[: c_gen - len(close)]
        r_gen = head.index("<think>") + len("<think>") if "<think>" in head else 0
    else:
        c_gen, r_gen = 0, 0
    block = f"<think>{reasoning}{close}"
    pos = completion_text.find(block)
    if pos < 0 or not completion_text[pos + len(block) :].startswith(content):
        raise ValueError("Could not align generated text inside rendered completion_text for loss mask.")
    r_comp = pos + len("<think>")
    c_comp = pos + len(block)
    out: List[Tuple[int, int]] = []
    for cs, ce in spans:
        if cs >= c_gen:
            out.append((cs - c_gen + c_comp, ce - c_gen + c_comp))
        elif cs >= r_gen and ce <= c_gen - len(close):
            out.append((cs - r_gen + r_comp, ce - r_gen + r_comp))
    return out


def make_offline_grpo_row(
    prompt_text: str,
    completion_texts: Sequence[str],
    rewards: Sequence[float],
    completion_loss_masks: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """One Halo offline GRPO row. Completions that never closed their thinking must be filtered first."""
    completions: List[List[Dict[str, str]]] = []
    for text in completion_texts:
        msg = completion_message(text)
        if msg is None:
            raise ValueError("unfinished completion (no </think>) cannot be rendered as a chat row")
        completions.append([msg])
    row: Dict[str, Any] = {
        "prompt": [{"role": "user", "content": prompt_text}],
        "completions": completions,
        "rewards": [float(r) for r in rewards],
    }
    if completion_loss_masks is not None:
        row["completion_loss_mask"] = [[int(v) for v in m] for m in completion_loss_masks]
    return row
