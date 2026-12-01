"""Calibration data for the optional learned gate (`eval_inline_calc.py --calc gate`).

The gate is a linear probe on the model's final hidden state AT the `=` token. It is consulted only
when the deterministic trigger already fired (inside thinking, the text ends in `=`, and the
coprocessor parsed the expression before it), so its job is to reject the hard cases where the
expression parses but the `=` is not a calculation the model wants answered: code inside the thinking
(`x = 3 + 4 =`-style lines, assignments), and prose that mentions an equals sign.

Positives are real benchmark-style thinking lines (the SFT traces of `generate_dataset.py`, plus
rephrased lead-ins) cut at every `=` the coprocessor evaluates. Negatives are generated from
templates in several families. The held-out split is by problem: fit positives come from the
`train` split, held-out positives from the `val` split, and negative template groups are hashed into
fit / held-out, so no problem or template instance is in both.

Python 3.12 stdlib only (CPU-testable); the probe itself is fit in eval_inline_calc.py.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from geo_bench import TIERS, generate_tier
from calc_coprocessor import extract_and_eval_expr
from generate_dataset import build_sft_trace, sft_reasoning_text

LEAD_INS: Tuple[str, ...] = ("So ", "That gives ", "Computing: ", "Next, ", "Then ")
NEG_FAMILIES: Tuple[str, ...] = ("code_expr_eq", "code_assign", "prose_eq", "kwarg_assign")


@dataclass(frozen=True)
class CalibItem:
    prompt: str  # user prompt whose generation prompt precedes the thinking text
    text: str  # thinking text after the generation prompt; always ends with "="
    label: int  # 1 = fire, 0 = do not fire
    group: str  # split unit (problem id or negative template group)
    family: str
    parses: bool  # whether the coprocessor evaluates the expression before the final "="

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _parses(text: str) -> bool:
    return extract_and_eval_expr(text) is not None


def _positives(split: str, per_tier: int, max_per_problem: int) -> List[CalibItem]:
    items: List[CalibItem] = []
    for tier in TIERS:
        for prob in generate_tier(tier, split=split, count=per_tier):
            reasoning, _, _ = build_sft_trace(prob)
            body = "<think>" + sft_reasoning_text(reasoning)
            n = 0
            idx = body.find("=")
            while idx != -1 and n < max_per_problem:
                prefix = body[: idx + 1]
                if _parses(prefix):
                    items.append(CalibItem(prob.prompt, prefix, 1, prob.id, "trace", True))
                    # Rephrased lead-in on the same line, same expression.
                    line_start = prefix.rfind("\n") + 1
                    line = prefix[line_start:]
                    colon = line.find(": ")
                    if colon != -1:
                        lead = LEAD_INS[(zlib.crc32(prefix.encode()) + n) % len(LEAD_INS)]
                        alt = prefix[:line_start] + lead + line[colon + 2 :]
                        if _parses(alt):
                            items.append(CalibItem(prob.prompt, alt, 1, prob.id, "trace_rephrased", True))
                    n += 1
                idx = body.find("=", idx + 1)
    return items


def _num(rng: random.Random) -> str:
    return f"{rng.uniform(1.0, 150.0):.2f}".rstrip("0").rstrip(".")


_VARS = ("width", "height", "total", "offset", "pitch", "gap", "x", "y", "clearance", "result")


def _negative(family: str, rng: random.Random) -> str:
    a, b, c = _num(rng), _num(rng), _num(rng)
    v1, v2 = rng.sample(_VARS, 2)
    if family == "code_expr_eq":
        # Code whose last line ends in an expression followed by "=": the coprocessor parses it.
        return rng.choice(
            (
                f"<think>\nLet me sketch it in Python.\n```python\n{v1} = {a}\n{v2} = {a} + {b} =",
                f"<think>\nQuick script:\n```python\nassert {v1} > 0\nprint({a} * {b} + {c})\n# check {a} - {b} =",
                f"<think>\nIn code this would be\n```python\n{v1} = {a} - 2 * {b} =",
                f"<think>\n```python\ndef f({v1}):\n    return {v1} * {b}\n\n{v2} = ({a} + {c}) / 2 =",
            )
        )
    if family == "code_assign":
        # Plain assignments: the left-hand side is a name, the coprocessor does not parse it.
        return rng.choice(
            (
                f"<think>\nI'll write a helper.\n```python\n{v1} = {a} + {b}\n{v2} =",
                f"<think>\n```python\nfor i in range(3):\n    {v1} =",
                f"<think>\nSet up variables:\n```python\n{v1} = {a}\n{v2} = {v1} * 2\nself.{v1} =",
            )
        )
    if family == "prose_eq":
        return rng.choice(
            (
                f"<think>\nIn a spreadsheet, typing {a} + {b} =",
                f"<think>\nThe prompt writes the relation as {a} * {b} =",
                f"<think>\nA common typo is {a} - {b} =",
                f"<think>\nNote the symbol =",
            )
        )
    # kwarg_assign
    return rng.choice(
        (
            f"<think>\n```python\nbox(width={a}, depth={b}, height=",
            f"<think>\n```python\nplt.plot(xs, ys, linewidth={a} * 2, alpha=",
        )
    )


def _negatives(n_per_family: int, seed: int) -> List[CalibItem]:
    rng = random.Random(seed)
    prompts = [p.prompt for p in generate_tier("stackup", split="train", count=10)]
    items: List[CalibItem] = []
    for family in NEG_FAMILIES:
        for k in range(n_per_family):
            text = _negative(family, rng)
            items.append(CalibItem(prompts[k % len(prompts)], text, 0, f"neg:{family}:{k}", family, _parses(text)))
    return items


def _heldout_group(group: str, frac: float = 0.3) -> bool:
    return (zlib.crc32(group.encode("utf-8")) % 1000) < int(frac * 1000)


def build_gate_calibration(
    per_tier_fit: int = 40,
    per_tier_heldout: int = 15,
    max_per_problem: int = 3,
    neg_per_family: int = 120,
    seed: int = 1234,
) -> Tuple[List[CalibItem], List[CalibItem]]:
    """(fit, heldout) calibration items. Positives split by benchmark split (train vs val), negatives by group hash."""
    fit = _positives("train", per_tier_fit, max_per_problem)
    heldout = _positives("val", per_tier_heldout, max_per_problem)
    for item in _negatives(neg_per_family, seed):
        (heldout if _heldout_group(item.group) else fit).append(item)
    return fit, heldout


def split_groups(items: Sequence[CalibItem]) -> set:
    return {item.group for item in items}
