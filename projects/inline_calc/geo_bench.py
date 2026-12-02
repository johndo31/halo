"""Engineering-Geometry-Bench: 100% public, procedural 3-tier engineering-geometry benchmark & <1 ms verifier.

Zero private data, zero external dependencies (Python 3.12 stdlib only).
Compatible with Halo SFT / Online GRPO (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).

Tiers:
  - Tier 1 (`stackup`): Multi-step decimal dimension & tolerance stack-up (±0.01 mm), mostly long chains of 6 to
    12 toleranced dimensions (axial stacks, chain dimensions, hole groups).
  - Tier 2 (`trig3d`): 2D/3D trigonometry & kinematic geometry (±0.02 mm / ±0.05°), mostly multi-step chains where
    intermediate trig/sqrt results feed later steps (rotated extents, bolt circles, linkages, rotated points).
  - Tier 3 (`assembly`): Parametric clash-free 3D AABB assembly placement evaluated
    across 3 distinct slider configurations via safe AST evaluation (0 interferences,
    0 floating parts, required clearances ±0.01 mm, outer envelope containment).
    Problems vary structurally (arrangement axis, part counts, fixed design constants),
    and the gold answer is the split signature, so no gold appears in two splits.

Answers are graded only from the single `<answer>...</answer>` block after the thinking;
there is no fallback to numbers or JSON elsewhere in the text. One exception, for the assembly tier
only: if no answer tag appears after the thinking, a single ```json fenced block that is the last thing
in the response is graded instead (the base model's habitual format); any other fence, text after it,
or a second fence fails.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from calc_coprocessor import eval_parametric_expr

# =============================================================================
# CONSTANTS & DETERMINISTIC SPLIT SEEDS
# =============================================================================

TIERS: Tuple[str, ...] = ("stackup", "trig3d", "assembly")
SPLITS: Tuple[str, ...] = ("train", "val", "test")

SPLIT_SEEDS: Dict[str, int] = {
    "train": 100003,
    "val": 200003,
    "test": 300007,
}

TIER_OFFSETS: Dict[str, int] = {
    "stackup": 1009,
    "trig3d": 2003,
    "assembly": 3001,
}

CLASH_TOL = 1e-6
FLUSH_TOL = 1e-5
CONTACT_OVERLAP_MIN = 1e-3
ENVELOPE_TOL = 1e-5

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

# The one answer format the assembly prompt asks for (the verifier also tolerates a single trailing ```json
# fence when no answer tag is present; see `extract_graded_answer`).
ASSEMBLY_FORMAT_INSTRUCTION = (
    "Required output format: after your reasoning, give the final JSON object (each part name mapped to its six "
    "expression strings) exactly once, directly between answer tags, like <answer>{\"part\": {\"x_min\": \"0\", "
    "...}}</answer>. Do not use a code fence. Only the JSON inside <answer>...</answer> is graded."
)
_JSON_FENCE_LAST_RE = re.compile(r"```json[ \t]*\n(.*?)\n?[ \t]*```\s*\Z", re.DOTALL | re.IGNORECASE)


@dataclass
class GeoProblem:
    id: str
    split: str
    tier: str
    subtype: str
    prompt: str
    gold_answer: Any
    reference_solution: str
    verifier_meta: Dict[str, Any]
    signature: str = ""

    def to_halo_record(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "tier": self.tier,
            "subtype": self.subtype,
            "prompt": self.prompt,
            "messages": [{"role": "user", "content": self.prompt}],
            "gold_answer": self.gold_answer,
            "reference_solution": self.reference_solution,
            "verifier_meta": self.verifier_meta,
            "signature": self.signature,
        }


@dataclass
class VerifyResult:
    passed: bool
    reward: float
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


def _split_bucket(signature: str) -> str:
    """Deterministic disjoint split assignment via CRC32 (60% train / 20% val / 20% test)."""
    h = zlib.crc32(signature.encode("utf-8")) % 10
    if h < 6:
        return "train"
    if h < 8:
        return "val"
    return "test"


def _r2(x: float) -> float:
    return round(x, 2)


def _fmt_num(x: float, decimals: int = 4) -> str:
    s = f"{x:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


# =============================================================================
# TIER 1: DECIMAL DIMENSION & TOLERANCE STACK-UP (±0.01 mm)
# =============================================================================


def _f2(x: float) -> str:
    """A 2-decimal prompt value (all generated inputs are already rounded to 2 decimals)."""
    return f"{x:.2f}"


def _chain_sig(subtype: str, variant: str, inputs: Mapping[str, Any]) -> str:
    """Signature of a long-chain problem: every input that defines it, canonical JSON."""
    return f"{subtype}|{variant}|{json.dumps(inputs, sort_keys=True, separators=(',', ':'))}"


def _numeric_meta(tier: str, gold: float, tol: float, unit: str, variant: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier meta of a long-chain problem. `inputs` carries the parameters the SFT trace builder chains."""
    return {"tier": tier, "gold": gold, "tol": tol, "unit": unit, "variant": variant, "inputs": inputs}


_ANSWER_INSTRUCTION = "Give your final numeric answer inside <answer>...</answer>."

# Subtype mix. Short single-formula subtypes stay in the mix but with less weight; the long multi-step chains
# (6 to 12 dimensions, or 3 to 6 dependent trig/sqrt steps) carry most of it, since real CAD errors come from
# long chains of intermediate results rather than from any single operation.
STACKUP_SUBTYPE_WEIGHTS: Tuple[Tuple[str, int], ...] = (
    ("enclosure_wall_clearance", 1),
    ("z_height_stackup", 1),
    ("bolt_hole_pattern", 1),
    ("tolerance_worst_case", 1),
    ("axial_stack", 3),
    ("chain_dimension", 3),
    ("hole_groups", 3),
)
TRIG3D_SUBTYPE_WEIGHTS: Tuple[Tuple[str, int], ...] = (
    ("rotated_box_extent", 2),
    ("space_diagonal_3d", 2),
    ("angled_bracket", 2),
    ("kinematic_2link_arm", 2),
    ("rotated_part_clearance", 5),
    ("bolt_circle_chain", 5),
    ("planar_linkage", 5),
    ("rotated_3d_distance", 5),
)


def _weighted_subtype(rng: random.Random, weights: Sequence[Tuple[str, int]]) -> str:
    names = [n for n, _ in weights]
    return rng.choices(names, weights=[w for _, w in weights], k=1)[0]


# --- Tier 1 long chains -------------------------------------------------------------------------------------

# (part name, nominal: tuple of catalogue values or (lo, hi) range, tolerance choices, max quantity)
_AXIAL_PARTS: Tuple[Tuple[str, Tuple[float, ...], bool, Tuple[float, ...], int], ...] = (
    ("ball bearing", (7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0), True, (0.05, 0.06, 0.08, 0.10, 0.12), 1),
    ("spacer sleeve", (3.0, 30.0), False, (0.02, 0.03, 0.05), 1),
    ("shim", (0.10, 0.20, 0.25, 0.30, 0.50, 1.00), True, (0.01, 0.02), 3),
    ("gear hub", (12.0, 40.0), False, (0.03, 0.04, 0.05), 1),
    ("retaining ring", (1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0), True, (0.05, 0.06), 1),
    ("thrust washer", (1.5, 4.0), False, (0.02, 0.03, 0.05), 2),
    ("wave spring (compressed)", (1.2, 3.5), False, (0.10, 0.15), 1),
    ("pulley hub", (15.0, 35.0), False, (0.05, 0.08), 1),
    ("seal carrier", (4.0, 12.0), False, (0.03, 0.05), 1),
    ("encoder hub", (3.0, 8.0), False, (0.02, 0.03), 1),
    ("bushing", (6.0, 20.0), False, (0.02, 0.04), 1),
    ("lock nut", (4.0, 5.0, 6.0, 7.0, 8.0), True, (0.10,), 1),
)
# Indices into _AXIAL_PARTS to sample lines from without replacement: bearings, spacers, shims and thrust washers
# may appear in two places along the shaft, everything else at most once.
_AXIAL_POOL: Tuple[int, ...] = tuple(range(len(_AXIAL_PARTS))) + (0, 1, 2, 5)
_AXIAL_CONTEXTS: Tuple[str, ...] = (
    "gearbox output shaft",
    "motor rotor shaft",
    "pump drive shaft",
    "linear actuator lead screw",
    "conveyor idler shaft",
)


def _gen_axial_stack(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """6 to 12 part lines (some repeated) between a shoulder and a cover face: nominal, worst-case or RSS end play."""
    subtype = "axial_stack"
    n_lines = rng.randint(6, 12)
    parts: List[Dict[str, Any]] = []
    for idx in rng.sample(_AXIAL_POOL, n_lines):
        name, nom_spec, is_catalogue, tols, max_q = _AXIAL_PARTS[idx]
        nom = rng.choice(nom_spec) if is_catalogue else _r2(rng.uniform(nom_spec[0], nom_spec[1]))
        parts.append({"name": name, "nom": _r2(nom), "tol": rng.choice(tols), "qty": rng.randint(1, max_q)})
    t_h = rng.choice([0.03, 0.05, 0.08, 0.10])
    nom_sum = sum(p["qty"] * p["nom"] for p in parts)
    tol_sum = t_h + sum(p["qty"] * p["tol"] for p in parts)
    h = _r2(nom_sum + tol_sum + rng.uniform(0.05, 1.2))  # worst-case minimum end play stays positive
    context = rng.choice(_AXIAL_CONTEXTS)
    variant = rng.choice(["nominal", "min_worst", "max_worst", "min_rss"])

    gap = h - nom_sum
    part_tol = sum(p["qty"] * p["tol"] for p in parts)
    if variant == "nominal":
        gold = gap
        question = "What is the nominal axial end play (in mm)?"
    elif variant == "min_worst":
        gold = (h - t_h) - (nom_sum + part_tol)
        question = (
            "Using a worst-case tolerance stack-up (every dimension at its least favourable limit), what is the "
            "minimum possible axial end play (in mm)?"
        )
    elif variant == "max_worst":
        gold = (h + t_h) - (nom_sum - part_tol)
        question = (
            "Using a worst-case tolerance stack-up (every dimension at its least favourable limit), what is the "
            "maximum possible axial end play (in mm)?"
        )
    else:
        rss = math.sqrt(t_h**2 + sum(p["qty"] * p["tol"] ** 2 for p in parts))
        gold = gap - rss
        question = (
            "Using a statistical root-sum-square (RSS) stack-up that treats the shoulder-to-cover distance and every "
            "part, counting each copy of a repeated part separately, as independent tolerances, what is the nominal "
            "end play minus the RSS tolerance (in mm)?"
        )
    lines = []
    for i, p in enumerate(parts, start=1):
        if p["qty"] > 1:
            lines.append(f"{i}. {p['qty']} x {p['name']}: {_f2(p['nom'])} ± {_f2(p['tol'])} mm each")
        else:
            lines.append(f"{i}. {p['name']}: {_f2(p['nom'])} ± {_f2(p['tol'])} mm")
    prompt = (
        f"A {context} carries a stack of parts clamped axially between the shaft shoulder and the inner face of the "
        f"bearing cover. The shoulder-to-cover distance is {_f2(h)} ± {_f2(t_h)} mm. The parts, in order from the "
        f"shoulder, are:\n" + "\n".join(lines) + "\n"
        f"The axial space left over after the parts is the end play. {question} {_ANSWER_INSTRUCTION}"
    )
    inputs = {"context": context, "h": h, "t_h": t_h, "parts": parts}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("stackup", gold, 0.01, "mm", variant, inputs)


def _gen_chain_dimension(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """6 to 12 chain (incremental) dimensions with tolerances: distances, worst-case limits, edge distance, web."""
    subtype = "chain_dimension"
    n = rng.randint(6, 12)
    segs = [_r2(rng.uniform(4.0, 32.0)) for _ in range(n)]
    general = rng.random() < 0.35
    if general:
        t_all = rng.choice([0.05, 0.10, 0.15])
        tols = [t_all] * n
    else:
        tols = [rng.choice([0.02, 0.03, 0.05, 0.08, 0.10]) for _ in range(n)]
    length = _r2(sum(segs) + rng.uniform(5.0, 25.0))
    t_len = rng.choice([0.10, 0.15, 0.20, 0.25])
    d = rng.choice([3.2, 3.4, 4.5, 5.5, 6.6])
    t_d = rng.choice([0.05, 0.08, 0.10])
    variant = rng.choice(["nominal_between", "max_between", "min_between", "min_edge", "min_web"])

    # Feature k sits at the end of segment k (segment 1 runs from the left edge to hole 1).
    i = j = 0
    if variant == "min_edge":
        gold = (length - t_len) - (sum(segs) + sum(tols))
        question = (
            f"Using worst-case tolerances, what is the minimum possible distance from the center of hole {n} to the "
            f"right edge of the strip (in mm)?"
        )
    else:
        min_span = 2 if variant == "min_web" else 3
        i = rng.randint(1, n - min_span)
        j = rng.randint(i + min_span, n)
        span = sum(segs[i:j])  # segments i+1 .. j
        span_tol = sum(tols[i:j])
        if variant == "nominal_between":
            gold = span
            question = f"What is the nominal center-to-center distance between hole {i} and hole {j} (in mm)?"
        elif variant == "max_between":
            gold = span + span_tol
            question = (
                f"Using worst-case tolerances, what is the maximum possible center-to-center distance between hole "
                f"{i} and hole {j} (in mm)?"
            )
        elif variant == "min_between":
            gold = span - span_tol
            question = (
                f"Using worst-case tolerances, what is the minimum possible center-to-center distance between hole "
                f"{i} and hole {j} (in mm)?"
            )
        else:
            gold = (span - span_tol) - (d + t_d)
            question = (
                f"Using worst-case tolerances (positions and hole diameters), what is the minimum possible "
                f"edge-to-edge distance between hole {i} and hole {j} (in mm)?"
            )
    seg_txt = []
    for k in range(n):
        frm = "left edge" if k == 0 else f"hole {k}"
        seg_txt.append(f"{frm} to hole {k + 1}: {_f2(segs[k])}" + ("" if general else f" ± {_f2(tols[k])}") + " mm")
    tol_note = f" All chain dimensions are ± {_f2(tols[0])} mm." if general else ""
    prompt = (
        f"A laser-cut mounting strip has {n} holes on its centerline, all of diameter {_f2(d)} ± {_f2(t_d)} mm. The "
        f"drawing locates them along X with chain (incremental) dimensions, each measured from the previous feature: "
        + "; ".join(seg_txt)
        + f".{tol_note} The strip's overall length, measured from the left edge, is {_f2(length)} ± {_f2(t_len)} mm. "
        f"{question} {_ANSWER_INSTRUCTION}"
    )
    inputs = {"segs": segs, "tols": tols, "general": general, "length": length, "t_len": t_len, "d": d, "t_d": t_d,
              "i": i, "j": j}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("stackup", gold, 0.01, "mm", variant, inputs)


def _gen_hole_groups(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """A rail with two hole groups located from opposite ends: webs, hole positions and center distances."""
    subtype = "hole_groups"
    n_a = rng.randint(2, 6)
    n_b = rng.randint(3, 7)
    d_a = rng.choice([4.5, 5.5, 6.6, 9.0])
    d_b = rng.choice([3.4, 4.5, 5.5, 6.6])
    a0 = _r2(rng.uniform(6.0, 15.0))
    p_a = _r2(rng.uniform(d_a + 5.0, 40.0))
    x_a_last = a0 + (n_a - 1) * p_a
    xb1 = _r2(x_a_last + rng.uniform(d_a / 2 + d_b / 2 + 4.0, 45.0))
    b0 = _r2(rng.uniform(6.0, 15.0))
    length = _r2(xb1 + (n_b - 1) * rng.uniform(d_b + 5.0, 40.0) + b0)
    p_b = (length - b0 - xb1) / (n_b - 1)
    variant = rng.choice(["ab_web", "b_kth_from_right", "a_to_b", "b_web"])
    i = k = 0
    if variant == "ab_web":
        gold = xb1 - x_a_last - d_a / 2 - d_b / 2
        question = (
            f"What is the material web between the edge of the last group-A hole (hole A{n_a}) and the edge of the "
            f"first group-B hole (hole B1) (in mm)?"
        )
    elif variant == "b_kth_from_right":
        k = rng.randint(2, n_b - 1)
        gold = length - (xb1 + (k - 1) * p_b)
        question = f"What is the distance from the center of hole B{k} to the right end of the rail (in mm)?"
    elif variant == "a_to_b":
        i = rng.randint(1, n_a)
        k = rng.randint(2, n_b)
        gold = (xb1 + (k - 1) * p_b) - (a0 + (i - 1) * p_a)
        question = f"What is the center-to-center distance between hole A{i} and hole B{k} (in mm)?"
    else:
        gold = p_b - d_b
        question = "What is the material web between the edges of two adjacent group-B holes (in mm)?"
    prompt = (
        f"An aluminium extrusion rail is {_f2(length)} mm long, with X = 0.00 mm at its left end, and has two groups "
        f"of holes on its centerline. Group A: {n_a} holes of diameter {_f2(d_a)} mm, numbered A1 to A{n_a} from the "
        f"left; A1 is centered {_f2(a0)} mm from the left end and the rest follow at a pitch of {_f2(p_a)} mm. "
        f"Group B: {n_b} holes of diameter {_f2(d_b)} mm, numbered B1 to B{n_b} from the left and equally spaced; "
        f"B1 is centered at X = {_f2(xb1)} mm and B{n_b} is centered {_f2(b0)} mm from the right end. "
        f"{question} {_ANSWER_INSTRUCTION}"
    )
    inputs = {"length": length, "n_a": n_a, "n_b": n_b, "d_a": d_a, "d_b": d_b, "a0": a0, "p_a": p_a, "xb1": xb1,
              "b0": b0, "i": i, "k": k}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("stackup", gold, 0.01, "mm", variant, inputs)


_STACKUP_CHAIN_GENERATORS = {
    "axial_stack": _gen_axial_stack,
    "chain_dimension": _gen_chain_dimension,
    "hole_groups": _gen_hole_groups,
}


def _gen_stackup_candidate(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    subtype = _weighted_subtype(rng, STACKUP_SUBTYPE_WEIGHTS)
    if subtype in _STACKUP_CHAIN_GENERATORS:
        return _STACKUP_CHAIN_GENERATORS[subtype](rng)

    if subtype == "enclosure_wall_clearance":
        variant = rng.choice(["pcb_width", "outer_width", "centered_x0"])
        t_w = rng.choice([1.6, 2.0, 2.4, 2.5, 3.0, 3.2, 3.5, 4.0])
        clr = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5])
        if variant == "pcb_width":
            outer_w = _r2(rng.uniform(55.0, 240.0))
            gold = outer_w - 2.0 * t_w - 2.0 * clr
            sig = f"{subtype}:{variant}:{outer_w}:{t_w}:{clr}"
            prompt = (
                f"A rectangular enclosure has an outer width of {outer_w:.2f} mm, "
                f"uniform side wall thickness of {t_w:.2f} mm on both left and right sides, "
                f"and requires a symmetric horizontal clearance of {clr:.2f} mm between each "
                f"inner wall face and the PCB edge. What is the maximum PCB width (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        elif variant == "outer_width":
            pcb_w = _r2(rng.uniform(40.0, 200.0))
            flange = rng.choice([0.0, 1.25, 2.5, 3.0, 4.5])
            gold = pcb_w + 2.0 * clr + 2.0 * t_w + 2.0 * flange
            sig = f"{subtype}:{variant}:{pcb_w}:{t_w}:{clr}:{flange}"
            prompt = (
                f"A PCB of width {pcb_w:.2f} mm sits centered inside an enclosure with "
                f"{clr:.2f} mm clearance on each side, side wall thickness {t_w:.2f} mm per side, "
                f"and external mounting flanges extending {flange:.2f} mm beyond each outer wall. "
                f"What is the total overall width including flanges (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        else:
            pcb_w = _r2(rng.uniform(40.0, 160.0))
            extra_cavity = _r2(rng.uniform(6.0, 30.0))
            outer_w = _r2(pcb_w + 2.0 * t_w + extra_cavity)
            inner_w = outer_w - 2.0 * t_w
            gold = t_w + (inner_w - pcb_w) / 2.0
            sig = f"{subtype}:{variant}:{outer_w}:{t_w}:{pcb_w}"
            prompt = (
                f"An enclosure spans X = 0.00 mm to X = {outer_w:.2f} mm with side wall "
                f"thickness {t_w:.2f} mm on both left and right ends. A PCB of width "
                f"{pcb_w:.2f} mm is centered inside the inner cavity. What is the X-coordinate "
                f"of the left edge of the PCB (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        meta = {"tier": "stackup", "gold": gold, "tol": 0.01, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    if subtype == "z_height_stackup":
        t_bot = rng.choice([1.5, 2.0, 2.5, 3.0, 3.5])
        h_st = _r2(rng.uniform(3.0, 15.0))
        t_pcb = rng.choice([1.0, 1.2, 1.6, 2.0, 2.4])
        h_comp = _r2(rng.uniform(5.0, 28.0))
        c_top = _r2(rng.uniform(1.0, 6.0))
        t_lid = rng.choice([1.5, 2.0, 2.5, 3.0, 4.0])
        variant = rng.choice(["total_outer", "remaining_clearance"])
        if variant == "total_outer":
            gold = t_bot + h_st + t_pcb + h_comp + c_top + t_lid
            sig = f"{subtype}:{variant}:{t_bot}:{h_st}:{t_pcb}:{h_comp}:{c_top}:{t_lid}"
            prompt = (
                f"Calculate the total outer Z-height (in mm) of an electronics enclosure with "
                f"the following vertical stack-up from Z = 0: bottom wall {t_bot:.2f} mm, "
                f"standoffs {h_st:.2f} mm, PCB thickness {t_pcb:.2f} mm, tallest component "
                f"{h_comp:.2f} mm, required top air clearance {c_top:.2f} mm, and lid wall "
                f"thickness {t_lid:.2f} mm. "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        else:
            h_outer = _r2(t_bot + h_st + t_pcb + h_comp + c_top + t_lid)
            gold = h_outer - t_bot - h_st - t_pcb - h_comp - t_lid
            sig = f"{subtype}:{variant}:{h_outer}:{t_bot}:{h_st}:{t_pcb}:{h_comp}:{t_lid}"
            prompt = (
                f"An enclosure has a fixed total outer height of {h_outer:.2f} mm. "
                f"Inside, the vertical stack consists of a {t_bot:.2f} mm bottom wall, "
                f"{h_st:.2f} mm standoffs, a {t_pcb:.2f} mm PCB, a {h_comp:.2f} mm tall "
                f"component mounted on top of the PCB, and a {t_lid:.2f} mm thick top lid. "
                f"What is the remaining vertical air clearance above the component (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        meta = {"tier": "stackup", "gold": gold, "tol": 0.01, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    if subtype == "bolt_hole_pattern":
        n_holes = rng.randint(3, 8)
        m = _r2(rng.uniform(5.0, 18.0))
        d = rng.choice([3.2, 3.4, 4.2, 4.5, 5.3, 6.4, 8.4])
        pitch_min = d + 4.0
        length = _r2(2.0 * m + (n_holes - 1) * rng.uniform(pitch_min, pitch_min + 28.0))
        pitch = (length - 2.0 * m) / (n_holes - 1)
        variant = rng.choice(["pitch", "web", "kth_x"])
        if variant == "pitch":
            gold = pitch
            sig = f"{subtype}:{variant}:{length}:{m}:{n_holes}:{d}"
            prompt = (
                f"A mounting rail of length {length:.2f} mm has {n_holes} equally spaced bolt "
                f"holes along its X-axis. The first and last hole centers are inset by an edge "
                f"margin of {m:.2f} mm from each end. What is the center-to-center hole pitch "
                f"(in mm)? Give your final numeric answer inside <answer>...</answer>."
            )
        elif variant == "web":
            gold = pitch - d
            sig = f"{subtype}:{variant}:{length}:{m}:{n_holes}:{d}"
            prompt = (
                f"A mounting plate of length {length:.2f} mm has {n_holes} equally spaced "
                f"circular holes of diameter {d:.2f} mm along X, with the first and last hole "
                f"centers inset {m:.2f} mm from each end. What is the minimum edge-to-edge "
                f"material web thickness between two adjacent holes (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        else:
            k = rng.randint(2, n_holes - 1)
            gold = m + (k - 1) * pitch
            sig = f"{subtype}:{variant}:{length}:{m}:{n_holes}:{k}"
            prompt = (
                f"A mounting rail spanning X = 0.00 mm to X = {length:.2f} mm has {n_holes} "
                f"equally spaced bolt holes, with hole 1 centered at X = {m:.2f} mm and hole "
                f"{n_holes} centered {m:.2f} mm from the far end. What is the X-coordinate of "
                f"hole {k} (in mm)? Give your final numeric answer inside <answer>...</answer>."
            )
        meta = {"tier": "stackup", "gold": gold, "tol": 0.01, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    # tolerance_worst_case
    a = _r2(rng.uniform(10.0, 40.0))
    b = _r2(rng.uniform(10.0, 40.0))
    c = _r2(rng.uniform(10.0, 40.0))
    ta = rng.choice([0.05, 0.08, 0.10, 0.12, 0.15, 0.20])
    tb = rng.choice([0.05, 0.08, 0.10, 0.12, 0.15, 0.20])
    tc = rng.choice([0.05, 0.08, 0.10, 0.12, 0.15, 0.20])
    ts = rng.choice([0.10, 0.15, 0.20, 0.25])
    nom_gap = _r2(rng.uniform(1.0, 6.0))
    slot_nom = _r2(a + b + c + nom_gap)
    variant = rng.choice(["min_clearance", "max_clearance"])
    if variant == "min_clearance":
        gold = (slot_nom - ts) - ((a + ta) + (b + tb) + (c + tc))
        sig = f"{subtype}:{variant}:{slot_nom}:{ts}:{a}:{ta}:{b}:{tb}:{c}:{tc}"
        prompt = (
            f"A machined slot has width {slot_nom:.2f} ± {ts:.2f} mm and holds three "
            f"side-by-side blocks of widths {a:.2f} ± {ta:.2f} mm, {b:.2f} ± {tb:.2f} mm, "
            f"and {c:.2f} ± {tc:.2f} mm. Using worst-case tolerance stack-up, what is the "
            f"minimum possible assembly clearance (in mm)? "
            f"Give your final numeric answer inside <answer>...</answer>."
        )
    else:
        gold = (slot_nom + ts) - ((a - ta) + (b - tb) + (c - tc))
        sig = f"{subtype}:{variant}:{slot_nom}:{ts}:{a}:{ta}:{b}:{tb}:{c}:{tc}"
        prompt = (
            f"A machined slot has width {slot_nom:.2f} ± {ts:.2f} mm and holds three "
            f"side-by-side blocks of widths {a:.2f} ± {ta:.2f} mm, {b:.2f} ± {tb:.2f} mm, "
            f"and {c:.2f} ± {tc:.2f} mm. Using worst-case tolerance stack-up, what is the "
            f"maximum possible assembly clearance (in mm)? "
            f"Give your final numeric answer inside <answer>...</answer>."
        )
    meta = {"tier": "stackup", "gold": gold, "tol": 0.01, "unit": "mm"}
    return subtype, sig, prompt, gold, meta


# =============================================================================
# TIER 2: 3D TRIGONOMETRY & KINEMATIC GEOMETRY (±0.02 mm / ±0.05°)
# =============================================================================


def _sind(deg: float) -> float:
    return math.sin(math.radians(deg))


def _cosd(deg: float) -> float:
    return math.cos(math.radians(deg))


def _rot_extents(length: float, width: float, theta: float) -> Tuple[float, float]:
    """Global X and Y extents of an L x W rectangle rotated by `theta` degrees."""
    c, s = abs(_cosd(theta)), abs(_sind(theta))
    return length * c + width * s, length * s + width * c


def _angle_away_from(rng: random.Random, lo: float, hi: float, avoid: Sequence[float], margin: float) -> float:
    """A 2-decimal angle in [lo, hi] at least `margin` degrees from each angle in `avoid`."""
    while True:
        a = _r2(rng.uniform(lo, hi))
        if all(abs(a - v) >= margin for v in avoid):
            return a


def _gen_rotated_part_clearance(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """Rotated rectangle extents feeding wall clearances in a pocket, or the gap between two rotated parts."""
    subtype = "rotated_part_clearance"
    variant = rng.choice(["pocket_min_clearance", "pair_gap"])
    if variant == "pocket_min_clearance":
        ln = _r2(rng.uniform(20.0, 120.0))
        wd = _r2(rng.uniform(10.0, 70.0))
        th = _angle_away_from(rng, 5.0, 175.0, (90.0,), 5.0)
        ex, ey = _rot_extents(ln, wd, th)
        cx = _r2(ex / 2 + rng.uniform(0.8, 8.0))
        cy = _r2(ey / 2 + rng.uniform(0.8, 8.0))
        pw = _r2(cx + ex / 2 + rng.uniform(0.8, 8.0))
        ph = _r2(cy + ey / 2 + rng.uniform(0.8, 8.0))
        gold = min(cx - ex / 2, pw - cx - ex / 2, cy - ey / 2, ph - cy - ey / 2)
        prompt = (
            f"A rectangular pocket spans X = 0.00 to {_f2(pw)} mm and Y = 0.00 to {_f2(ph)} mm. A rectangular "
            f"component of length {_f2(ln)} mm (along its local X-axis) and width {_f2(wd)} mm (along its local "
            f"Y-axis) is centered at ({_f2(cx)}, {_f2(cy)}) mm and rotated {_f2(th)} degrees counterclockwise about "
            f"its center. Treating the component's footprint as its axis-aligned bounding box, what is the smallest "
            f"clearance between the component and any of the four pocket walls (in mm)? {_ANSWER_INSTRUCTION}"
        )
        inputs = {"l": ln, "w": wd, "theta": th, "cx": cx, "cy": cy, "pw": pw, "ph": ph}
    else:
        l1, w1 = _r2(rng.uniform(20.0, 110.0)), _r2(rng.uniform(10.0, 60.0))
        l2, w2 = _r2(rng.uniform(20.0, 110.0)), _r2(rng.uniform(10.0, 60.0))
        t1 = _angle_away_from(rng, 5.0, 175.0, (90.0,), 5.0)
        t2 = _angle_away_from(rng, 5.0, 175.0, (90.0,), 5.0)
        ex1, _ = _rot_extents(l1, w1, t1)
        ex2, _ = _rot_extents(l2, w2, t2)
        c1 = _r2(rng.uniform(-20.0, 60.0))
        c2 = _r2(c1 + ex1 / 2 + rng.uniform(1.0, 12.0) + ex2 / 2)
        gold = (c2 - ex2 / 2) - (c1 + ex1 / 2)
        prompt = (
            f"Two rectangular components sit side by side on a fixture plate, both centered on the line Y = 0. "
            f"Component 1 ({_f2(l1)} mm long along its local X-axis, {_f2(w1)} mm wide) is centered at X = {_f2(c1)} "
            f"mm and rotated {_f2(t1)} degrees counterclockwise about its center. Component 2 ({_f2(l2)} mm long, "
            f"{_f2(w2)} mm wide) is centered at X = {_f2(c2)} mm and rotated {_f2(t2)} degrees counterclockwise about "
            f"its center. What is the X-direction gap between the axis-aligned bounding boxes of the two rotated "
            f"components (in mm)? {_ANSWER_INSTRUCTION}"
        )
        inputs = {"l1": l1, "w1": w1, "t1": t1, "c1": c1, "l2": l2, "w2": w2, "t2": t2, "c2": c2}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("trig3d", gold, 0.02, "mm", variant, inputs)


_BOLT_COUNTS: Tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12)  # 360 / n is a terminating decimal


def _gen_bolt_circle_chain(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """Bolt-circle hole positions feeding distances, ligaments and edge material."""
    subtype = "bolt_circle_chain"
    variant = rng.choice(["hole_to_dowel", "two_circle_ligament", "hole_to_edge"])
    cx, cy = _r2(rng.uniform(60.0, 140.0)), _r2(rng.uniform(60.0, 140.0))

    def circle(lo: float, hi: float, d_choices: Sequence[float]) -> Tuple[int, float, float, float]:
        while True:
            n = rng.choice(_BOLT_COUNTS)
            bcd = _r2(rng.uniform(lo, hi))
            d = rng.choice(d_choices)
            if bcd * math.sin(math.pi / n) > d + 3.0:  # adjacent holes keep a real web
                return n, bcd, _r2(rng.uniform(0.0, 360.0 / n)), d

    if variant == "hole_to_dowel":
        n, bcd, a0, d = circle(50.0, 160.0, (5.5, 6.6, 9.0, 11.0))
        k = rng.randint(1, n)
        ak = a0 + (k - 1) * 360.0 / n
        xk, yk = cx + bcd / 2 * _cosd(ak), cy + bcd / 2 * _sind(ak)
        dp = rng.choice([4.0, 5.0, 6.0, 8.0])
        while True:
            px = _r2(cx + rng.uniform(-0.75, 0.75) * bcd)
            py = _r2(cy + rng.uniform(-0.75, 0.75) * bcd)
            dist = math.hypot(xk - px, yk - py)
            if dist - d / 2 - dp / 2 > 2.0:
                break
        gold = dist - d / 2 - dp / 2
        prompt = (
            f"A flange plate has a bolt circle of diameter {_f2(bcd)} mm centered at ({_f2(cx)}, {_f2(cy)}) mm with "
            f"{n} equally spaced holes of diameter {_f2(d)} mm. The holes are numbered counterclockwise; hole 1 is at "
            f"{_f2(a0)} degrees measured counterclockwise from the +X direction. A dowel hole of diameter {_f2(dp)} mm "
            f"is centered at ({_f2(px)}, {_f2(py)}) mm. What is the edge-to-edge material ligament between bolt hole "
            f"{k} and the dowel hole (in mm)? {_ANSWER_INSTRUCTION}"
        )
        inputs = {"cx": cx, "cy": cy, "bcd": bcd, "n": n, "a0": a0, "d": d, "k": k, "px": px, "py": py, "dp": dp}
    elif variant == "two_circle_ligament":
        while True:
            n1, bcd1, a1, d1 = circle(40.0, 110.0, (4.5, 5.5, 6.6))
            n2, bcd2, a2, d2 = circle(bcd1 + 2 * 9.0, bcd1 + 90.0, (6.6, 9.0, 11.0))
            i = rng.randint(1, n1)
            j = rng.randint(1, n2)
            ai = a1 + (i - 1) * 360.0 / n1
            aj = a2 + (j - 1) * 360.0 / n2
            r1, r2 = bcd1 / 2, bcd2 / 2
            dist = math.sqrt(r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * _cosd(aj - ai))
            if dist - d1 / 2 - d2 / 2 > 2.0:
                break
        gold = dist - d1 / 2 - d2 / 2
        prompt = (
            f"A hub flange has two concentric bolt circles centered at ({_f2(cx)}, {_f2(cy)}) mm. Inner circle: "
            f"diameter {_f2(bcd1)} mm, {n1} equally spaced holes of diameter {_f2(d1)} mm, inner hole 1 at {_f2(a1)} "
            f"degrees. Outer circle: diameter {_f2(bcd2)} mm, {n2} equally spaced holes of diameter {_f2(d2)} mm, "
            f"outer hole 1 at {_f2(a2)} degrees. Angles are measured counterclockwise from the +X direction and holes "
            f"are numbered counterclockwise on each circle. What is the edge-to-edge material ligament between inner "
            f"hole {i} and outer hole {j} (in mm)? {_ANSWER_INSTRUCTION}"
        )
        inputs = {"cx": cx, "cy": cy, "bcd1": bcd1, "n1": n1, "a1": a1, "d1": d1, "i": i,
                  "bcd2": bcd2, "n2": n2, "a2": a2, "d2": d2, "j": j}
    else:
        n, bcd, a0, d = circle(50.0, 160.0, (5.5, 6.6, 9.0, 11.0))
        k = rng.randint(1, n)
        ak = a0 + (k - 1) * 360.0 / n
        xk, yk = cx + bcd / 2 * _cosd(ak), cy + bcd / 2 * _sind(ak)
        # Each plate edge sits independently 4 to 25 mm beyond the outermost hole edge on that side.
        x0 = _r2(cx - bcd / 2 - rng.uniform(d / 2 + 4.0, 25.0))
        x1 = _r2(cx + bcd / 2 + rng.uniform(d / 2 + 4.0, 25.0))
        y0 = _r2(cy - bcd / 2 - rng.uniform(d / 2 + 4.0, 25.0))
        y1 = _r2(cy + bcd / 2 + rng.uniform(d / 2 + 4.0, 25.0))
        gold = min(xk - x0, x1 - xk, yk - y0, y1 - yk) - d / 2
        prompt = (
            f"A rectangular mounting plate spans X = {_f2(x0)} to {_f2(x1)} mm and Y = {_f2(y0)} to {_f2(y1)} mm. It "
            f"has a bolt circle of diameter {_f2(bcd)} mm centered at ({_f2(cx)}, {_f2(cy)}) mm with {n} equally "
            f"spaced holes of diameter {_f2(d)} mm, numbered counterclockwise with hole 1 at {_f2(a0)} degrees "
            f"measured counterclockwise from the +X direction. What is the smallest edge material, from the edge of "
            f"hole {k} to the nearest plate edge (in mm)? {_ANSWER_INSTRUCTION}"
        )
        inputs = {"cx": cx, "cy": cy, "bcd": bcd, "n": n, "a0": a0, "d": d, "k": k, "x0": x0, "x1": x1, "y0": y0,
                  "y1": y1}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("trig3d", gold, 0.02, "mm", variant, inputs)


def _linkage_joints(bx: float, by: float, links: Sequence[float], angles: Sequence[float]) -> List[Tuple[float, float]]:
    """Joint positions (base excluded, tip last) of a planar serial arm with relative joint angles in degrees."""
    pts: List[Tuple[float, float]] = []
    x, y, a = bx, by, 0.0
    for ln, rel in zip(links, angles):
        a += rel
        x, y = x + ln * _cosd(a), y + ln * _sind(a)
        pts.append((x, y))
    return pts


def _gen_planar_linkage(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """2- or 3-link planar arm from an offset base: intermediate joints feeding tip distances and clearances."""
    subtype = "planar_linkage"
    n_links = rng.choice([2, 3, 3])
    variant = rng.choice(["tip_to_target", "joint_clearance", "tip_coord"] if n_links == 3 else
                         ["tip_to_target", "joint_clearance"])
    bx, by = _r2(rng.uniform(-60.0, 60.0)), _r2(rng.uniform(-40.0, 40.0))
    links = [_r2(rng.uniform(30.0, 120.0)) for _ in range(n_links)]
    angles = [_r2(rng.uniform(-20.0, 120.0))]
    for _ in range(n_links - 1):
        angles.append(_angle_away_from(rng, -130.0, 130.0, (0.0,), 10.0))
    pts = _linkage_joints(bx, by, links, angles)
    tip = pts[-1]
    rel_txt = (
        f"joint 2 is rotated {_f2(angles[1])} degrees relative to link 1"
        + (f", and joint 3 is rotated {_f2(angles[2])} degrees relative to link 2" if n_links == 3 else "")
    )
    link_txt = ", ".join(f"L{m + 1} = {_f2(v)} mm" for m, v in enumerate(links))
    setup = (
        f"A {n_links}-link planar robot arm has its base joint at ({_f2(bx)}, {_f2(by)}) mm and link lengths "
        f"{link_txt}. Link 1 points at {_f2(angles[0])} degrees measured counterclockwise from +X; {rel_txt} "
        f"(positive = counterclockwise, each relative angle measured from the direction of the previous link). "
    )
    extra: Dict[str, Any] = {}
    if variant == "tip_to_target":
        while True:
            tx, ty = _r2(tip[0] + rng.uniform(-60.0, 60.0)), _r2(tip[1] + rng.uniform(-60.0, 60.0))
            if math.hypot(tip[0] - tx, tip[1] - ty) > 5.0:
                break
        gold = math.hypot(tip[0] - tx, tip[1] - ty)
        question = (
            f"What is the straight-line distance (in mm) from the end of link {n_links} (the tool point) to the "
            f"fixture point at ({_f2(tx)}, {_f2(ty)}) mm?"
        )
        extra = {"tx": tx, "ty": ty}
    elif variant == "joint_clearance":
        # 3 links: the wrist (joint 3, end of link 2). 2 links: the tool flange at the end of link 2.
        jx, jy = pts[1]
        rj = rng.choice([6.0, 8.0, 10.0, 12.5])
        while True:
            r_obs = _r2(rng.uniform(8.0, 30.0))
            ox, oy = _r2(jx + rng.uniform(-70.0, 70.0)), _r2(jy + rng.uniform(-70.0, 70.0))
            if math.hypot(jx - ox, jy - oy) - r_obs - rj > 2.0:
                break
        gold = math.hypot(jx - ox, jy - oy) - r_obs - rj
        what = "joint 3 (the wrist, at the end of link 2)" if n_links == 3 else "the end of link 2 (the tool flange)"
        question = (
            f"A round housing of radius {_f2(rj)} mm is centered on {what}. A cylindrical post of radius "
            f"{_f2(r_obs)} mm stands at ({_f2(ox)}, {_f2(oy)}) mm. What is the clearance between that housing and "
            f"the post (in mm)?"
        )
        extra = {"rj": rj, "ox": ox, "oy": oy, "r_obs": r_obs}
    else:
        axis = rng.choice(["X", "Y"])
        gold = tip[0] if axis == "X" else tip[1]
        question = f"What is the {axis}-coordinate (in mm) of the end of link 3 (the tool point)?"
        extra = {"axis": axis}
    prompt = setup + f"{question} {_ANSWER_INSTRUCTION}"
    inputs = {"bx": bx, "by": by, "links": links, "angles": angles, **extra}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("trig3d", gold, 0.02, "mm", variant, inputs)


def _gen_rotated_3d_distance(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    """A point rotated about a vertical or a horizontal axis, then a 3D sphere-to-sphere clearance."""
    subtype = "rotated_3d_distance"
    variant = rng.choice(["about_z", "about_x"])
    th = _angle_away_from(rng, -150.0, 150.0, (0.0,), 8.0)
    x, y, z = _r2(rng.uniform(-80.0, 80.0)), _r2(rng.uniform(-80.0, 80.0)), _r2(rng.uniform(0.0, 90.0))
    r1 = rng.choice([2.0, 2.5, 3.0, 4.0, 5.0, 6.35])
    r2 = rng.choice([3.0, 4.0, 5.0, 6.0, 8.0, 10.0])
    if variant == "about_z":
        ax, ay = _r2(rng.uniform(-40.0, 40.0)), _r2(rng.uniform(-40.0, 40.0))
        u, v = x - ax, y - ay
        p = (ax + u * _cosd(th) - v * _sind(th), ay + u * _sind(th) + v * _cosd(th), z)
        axis_txt = (
            f"a vertical axis (parallel to Z) through (X, Y) = ({_f2(ax)}, {_f2(ay)}) mm, by {_f2(th)} degrees "
            f"(right-hand rule about +Z: positive is counterclockwise seen from above)"
        )
        pivot = {"ax": ax, "ay": ay}
    else:
        ay, az = _r2(rng.uniform(-40.0, 40.0)), _r2(rng.uniform(0.0, 60.0))
        v, w = y - ay, z - az
        p = (x, ay + v * _cosd(th) - w * _sind(th), az + v * _sind(th) + w * _cosd(th))
        axis_txt = (
            f"a horizontal hinge axis parallel to X through (Y, Z) = ({_f2(ay)}, {_f2(az)}) mm, by {_f2(th)} degrees "
            f"(right-hand rule about +X: positive turns +Y toward +Z)"
        )
        pivot = {"ay": ay, "az": az}
    while True:
        qx, qy, qz = (_r2(p[0] + rng.uniform(-70.0, 70.0)), _r2(p[1] + rng.uniform(-70.0, 70.0)),
                      _r2(p[2] + rng.uniform(-50.0, 50.0)))
        dist = math.sqrt((p[0] - qx) ** 2 + (p[1] - qy) ** 2 + (p[2] - qz) ** 2)
        if dist - r1 - r2 > 2.0:
            break
    gold = dist - r1 - r2
    prompt = (
        f"A probe arm carries a spherical stylus tip of radius {_f2(r1)} mm whose center is at ({_f2(x)}, {_f2(y)}, "
        f"{_f2(z)}) mm. The arm swings rigidly about {axis_txt}. A fixture ball of radius {_f2(r2)} mm is centered at "
        f"({_f2(qx)}, {_f2(qy)}, {_f2(qz)}) mm and does not move. After the rotation, what is the clearance (closest "
        f"surface-to-surface distance) between the stylus tip and the fixture ball (in mm)? {_ANSWER_INSTRUCTION}"
    )
    inputs = {"x": x, "y": y, "z": z, "theta": th, "r1": r1, "r2": r2, "qx": qx, "qy": qy, "qz": qz, **pivot}
    return subtype, _chain_sig(subtype, variant, inputs), prompt, gold, _numeric_meta("trig3d", gold, 0.02, "mm", variant, inputs)


_TRIG3D_CHAIN_GENERATORS = {
    "rotated_part_clearance": _gen_rotated_part_clearance,
    "bolt_circle_chain": _gen_bolt_circle_chain,
    "planar_linkage": _gen_planar_linkage,
    "rotated_3d_distance": _gen_rotated_3d_distance,
}


def _gen_trig3d_candidate(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    subtype = _weighted_subtype(rng, TRIG3D_SUBTYPE_WEIGHTS)
    if subtype in _TRIG3D_CHAIN_GENERATORS:
        return _TRIG3D_CHAIN_GENERATORS[subtype](rng)

    if subtype == "rotated_box_extent":
        L = _r2(rng.uniform(25.0, 140.0))
        W = _r2(rng.uniform(12.0, 75.0))
        theta = _r2(rng.uniform(10.0, 80.0))
        clr = rng.choice([0.0, 1.0, 1.5, 2.0, 2.5, 3.0])
        axis = rng.choice(["X", "Y"])
        rad = math.radians(theta)
        if axis == "X":
            gold = L * math.cos(rad) + W * math.sin(rad) + 2.0 * clr
        else:
            gold = L * math.sin(rad) + W * math.cos(rad) + 2.0 * clr
        sig = f"{subtype}:{axis}:{L}:{W}:{theta}:{clr}"
        prompt = (
            f"A rectangular module of length L = {L:.2f} mm (along its local X-axis) "
            f"and width W = {W:.2f} mm (along its local Y-axis) is rotated by {theta:.2f} "
            f"degrees counterclockwise in the XY plane. An axis-aligned housing requires "
            f"{clr:.2f} mm clearance on both ends along the global {axis}-axis. What is the "
            f"minimum required global {axis}-axis inner extent (in mm)? "
            f"Give your final numeric answer inside <answer>...</answer>."
        )
        meta = {"tier": "trig3d", "gold": gold, "tol": 0.02, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    if subtype == "space_diagonal_3d":
        x1, y1, z1 = _r2(rng.uniform(-40, 40)), _r2(rng.uniform(-40, 40)), _r2(rng.uniform(0, 30))
        dx = _r2(rng.uniform(20, 120))
        dy = _r2(rng.uniform(20, 120))
        dz = _r2(rng.uniform(15, 90))
        x2, y2, z2 = _r2(x1 + dx), _r2(y1 + dy), _r2(z1 + dz)
        offset = rng.choice([0.0, 3.0, 4.5, 5.0, 6.0, 8.0])
        dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
        gold = dist - 2.0 * offset
        sig = f"{subtype}:{x1}:{y1}:{z1}:{x2}:{y2}:{z2}:{offset}"
        prompt = (
            f"Two 3D mounting ball-joints are located at P1 = ({x1:.2f}, {y1:.2f}, {z1:.2f}) mm "
            f"and P2 = ({x2:.2f}, {y2:.2f}, {z2:.2f}) mm. A straight tie-rod connects P1 to P2, "
            f"with each end-socket occupying {offset:.2f} mm along the rod axis from its joint "
            f"center. What is the required clear tie-rod length between sockets (in mm)? "
            f"Give your final numeric answer inside <answer>...</answer>."
        )
        meta = {"tier": "trig3d", "gold": gold, "tol": 0.02, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    if subtype == "angled_bracket":
        x0 = _r2(rng.uniform(5.0, 30.0))
        z0 = _r2(rng.uniform(5.0, 35.0))
        arm_L = _r2(rng.uniform(35.0, 130.0))
        theta = _r2(rng.uniform(12.0, 75.0))
        thick = _r2(rng.uniform(3.0, 14.0))
        rad = math.radians(theta)
        target = rng.choice(["tip_z", "tip_x"])
        if target == "tip_z":
            gold = z0 + arm_L * math.sin(rad) + thick * math.cos(rad)
            sig = f"{subtype}:{target}:{x0}:{z0}:{arm_L}:{theta}:{thick}"
            prompt = (
                f"An angled mounting bracket starts at pivot ({x0:.2f}, {z0:.2f}) mm in the XZ "
                f"plane. Its straight arm of length {arm_L:.2f} mm tilts upward at {theta:.2f} "
                f"degrees above the +X horizontal axis, and a flange of thickness {thick:.2f} mm "
                f"extends perpendicular to the arm in the upward-left normal direction "
                f"(-sin(θ), +cos(θ)). What is the Z-height of the upper tip corner (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        else:
            gold = x0 + arm_L * math.cos(rad) - thick * math.sin(rad)
            sig = f"{subtype}:{target}:{x0}:{z0}:{arm_L}:{theta}:{thick}"
            prompt = (
                f"An angled mounting bracket starts at pivot ({x0:.2f}, {z0:.2f}) mm in the XZ "
                f"plane. Its straight arm of length {arm_L:.2f} mm tilts upward at {theta:.2f} "
                f"degrees above the +X horizontal axis, and a flange of thickness {thick:.2f} mm "
                f"extends perpendicular to the arm in the upward-left normal direction "
                f"(-sin(θ), +cos(θ)). What is the X-coordinate of the upper tip corner (in mm)? "
                f"Give your final numeric answer inside <answer>...</answer>."
            )
        meta = {"tier": "trig3d", "gold": gold, "tol": 0.02, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    # kinematic_2link_arm
    mode = rng.choice(["fk_dist", "ik_elbow"])
    L1 = _r2(rng.uniform(40.0, 110.0))
    L2 = _r2(rng.uniform(30.0, 95.0))
    if mode == "fk_dist":
        th1 = _r2(rng.uniform(10.0, 75.0))
        th2 = _r2(rng.uniform(15.0, 110.0))
        ex = L1 * math.cos(math.radians(th1)) + L2 * math.cos(math.radians(th1 + th2))
        ey = L1 * math.sin(math.radians(th1)) + L2 * math.sin(math.radians(th1 + th2))
        gold = math.hypot(ex, ey)
        sig = f"{subtype}:{mode}:{L1}:{L2}:{th1}:{th2}"
        prompt = (
            f"A 2-link planar robotic arm is anchored at the origin (0, 0) with link lengths "
            f"L1 = {L1:.2f} mm and L2 = {L2:.2f} mm. Link 1 is at shoulder angle θ1 = {th1:.2f} "
            f"degrees from +X, and Link 2 is rotated by a relative elbow angle θ2 = {th2:.2f} "
            f"degrees counterclockwise from Link 1 (so Link 2's absolute angle is θ1 + θ2). "
            f"What is the straight-line distance from the origin to the end-effector (in mm)? "
            f"Give your final numeric answer inside <answer>...</answer>."
        )
        meta = {"tier": "trig3d", "gold": gold, "tol": 0.02, "unit": "mm"}
        return subtype, sig, prompt, gold, meta

    # Inverse kinematics elbow angle (in degrees, ±0.05°)
    d_min = abs(L1 - L2) + 8.0
    d_max = (L1 + L2) - 8.0
    # Resample the target until the elbow is well-conditioned. (Clamping cos(theta2) instead would
    # make the gold disagree with the stated formula on the rounded prompt values.)
    while True:
        d = _r2(rng.uniform(d_min, d_max))
        phi = math.radians(rng.uniform(15.0, 75.0))
        tx = _r2(d * math.cos(phi))
        ty = _r2(d * math.sin(phi))
        r2_val = tx * tx + ty * ty
        cos_th2 = (r2_val - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        if abs(cos_th2) <= 0.98:
            break
    gold = math.degrees(math.acos(cos_th2))
    sig = f"{subtype}:{mode}:{L1}:{L2}:{tx}:{ty}"
    prompt = (
        f"A 2-link planar robotic arm anchored at (0, 0) has link lengths L1 = {L1:.2f} mm "
        f"and L2 = {L2:.2f} mm. Its end-effector reaches target point ({tx:.2f}, {ty:.2f}) mm. "
        f"Using inverse kinematics, what is the elbow-down relative bend angle θ2 in degrees "
        f"(where 0° is fully extended and 0° < θ2 < 180°, i.e. cos(θ2) = (x² + y² - L1² - L2²) / (2*L1*L2))? "
        f"Give your final numeric answer in degrees inside <answer>...</answer>."
    )
    meta = {"tier": "trig3d", "gold": gold, "tol": 0.05, "unit": "deg"}
    return subtype, sig, prompt, gold, meta


# =============================================================================
# TIER 3: PARAMETRIC CLASH-FREE 3D AABB ASSEMBLY PLACEMENT
# =============================================================================
#
# Three archetype families, each structurally varied per problem: the arrangement axis
# (X or Y), the part count (columns, standoff rails, shafts) and fixed design constants
# (plain numbers that appear inside the gold expressions). The canonical gold JSON is the
# problem signature, so the split bucket is a function of the gold itself: no gold answer
# can appear in two splits, and `generate_tier` keeps golds unique within a split.

_ASSEMBLY_ARCHETYPES: Tuple[str, ...] = ("column_bridge", "enclosure_rails", "shaft_mount")
_ASSEMBLY_SCALES: Tuple[float, ...] = (1.0, 0.85, 1.2)
_BOX_KEYS: Tuple[str, ...] = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def _half_steps(lo: float, hi: float) -> List[float]:
    """Grid lo, lo + 0.5, ..., hi (inclusive)."""
    n = int(round((hi - lo) / 0.5))
    return [round(lo + 0.5 * i, 2) for i in range(n + 1)]


def _c(x: float) -> str:
    """Format a fixed design constant for use inside a gold expression."""
    return _fmt_num(x, decimals=4)


def _frame(axis: str, u0: str, u1: str, v0: str, v1: str, z0: str, z1: str) -> Dict[str, str]:
    """Map an arrangement-frame box (u = arrangement axis, v = the other horizontal axis) to x/y/z."""
    if axis == "x":
        return {"x_min": u0, "x_max": u1, "y_min": v0, "y_max": v1, "z_min": z0, "z_max": z1}
    return {"x_min": v0, "x_max": v1, "y_min": u0, "y_max": u1, "z_min": z0, "z_max": z1}


def _uv(axis: str) -> Tuple[str, str, str]:
    """Return (U length param, V length param, v axis name) for an arrangement axis."""
    return ("W", "D", "y") if axis == "x" else ("D", "W", "x")


def _times(k: int, term: str) -> str:
    """`k * (term)` written without redundant coefficients."""
    if k == 0:
        return "0"
    if k == 1:
        return term
    return f"{k} * {term}"


def _env_box(u_len: str, v_len: str, axis: str, z_top: str) -> Dict[str, str]:
    return _frame(axis, "0", u_len, "0", v_len, "0", z_top)


def _gen_column_bridge(rng: random.Random) -> Tuple[str, Dict[str, Dict[str, str]], Dict[str, Any], str]:
    axis = rng.choice(("x", "y"))
    n = rng.randint(2, 5)
    ov = rng.choice(_half_steps(0.0, 2.5))
    edge = rng.choice(_half_steps(2.0, 8.0))
    U, V, vax = _uv(axis)
    params = ["W", "D", "h1", "h2", "h3", "step", "clr"]

    cfgs: List[Dict[str, float]] = []
    for scale in _ASSEMBLY_SCALES:
        step = _r2(rng.uniform(4.0, 12.0) * scale)  # >= 3.4 > max overhang 2.5, so the bridge stays inside
        clr = _r2(rng.uniform(2.0, 10.0) * scale)
        h1 = _r2(rng.uniform(4.0, 12.0) * scale)
        h2 = _r2(rng.uniform(8.0, 24.0) * scale)
        h3 = _r2(rng.uniform(4.0, 12.0) * scale)
        u_len = _r2(2.0 * step + (n - 1) * clr + n * 8.0 + 6.0 + rng.uniform(0.0, 60.0) * scale)
        v_len = _r2(2.0 * edge + 14.0 + rng.uniform(0.0, 50.0) * scale)
        cfgs.append(
            {
                "W": u_len if axis == "x" else v_len,
                "D": v_len if axis == "x" else u_len,
                "h1": h1,
                "h2": h2,
                "h3": h3,
                "step": step,
                "clr": clr,
            }
        )

    e = _c(edge)
    clr_terms = _times(n - 1, "clr")
    cw = f"({U} - 2 * step - {clr_terms}) / {n}"
    cwp = f"({cw})"
    gold: Dict[str, Dict[str, str]] = {"plinth": _frame(axis, "0", U, "0", V, "0", "h1")}
    cols = [f"col_{i}" for i in range(1, n + 1)]
    for i, name in enumerate(cols):  # i = 0 .. n-1
        if i == 0:
            u0 = "step"
        else:
            u0 = f"step + {_times(i, cwp)} + {_times(i, 'clr')}"
        if i == n - 1:
            u1 = f"{U} - step"
        else:
            u1 = f"step + {_times(i + 1, cwp)}" + (f" + {_times(i, 'clr')}" if i > 0 else "")
        gold[name] = _frame(axis, u0, u1, e, f"{V} - {e}", "h1", "h1 + h2")
    b_u0 = f"step - {_c(ov)}" if ov > 0 else "step"
    b_u1 = f"{U} - step + {_c(ov)}" if ov > 0 else f"{U} - step"
    gold["bridge"] = _frame(axis, b_u0, b_u1, e, f"{V} - {e}", "h1 + h2", "h1 + h2 + h3")

    checks: List[Dict[str, Any]] = [
        {"type": "dim", "axis": "z", "part": "plinth", "target": "h1", "tol": 0.01},
        {"type": "coord", "axis": axis, "part": "col_1", "side": "min", "target": "step", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "bridge", "target": "h3", "tol": 0.01},
        {"type": "dim", "axis": axis, "part": "bridge", "target": f"{U} - 2 * step + {_c(2 * ov)}", "tol": 0.01},
        {"type": "center", "axis": axis, "part": "bridge", "target": f"{U} / 2", "tol": 0.01},
        {"type": "dim", "axis": vax, "part": "bridge", "target": f"{V} - {_c(2 * edge)}", "tol": 0.01},
        {"type": "center", "axis": vax, "part": "bridge", "target": f"{V} / 2", "tol": 0.01},
        {"type": "support", "part": "bridge", "on": list(cols)},
    ]
    for i, name in enumerate(cols):
        checks.append({"type": "dim", "axis": axis, "part": name, "target": cw, "tol": 0.01})
        checks.append({"type": "dim", "axis": "z", "part": name, "target": "h2", "tol": 0.01})
        checks.append({"type": "coord", "axis": vax, "part": name, "side": "min", "target": e, "tol": 0.01})
        checks.append({"type": "dim", "axis": vax, "part": name, "target": f"{V} - {_c(2 * edge)}", "tol": 0.01})
        checks.append({"type": "support", "part": name, "on": ["plinth"]})
        if i + 1 < n:
            checks.append(
                {"type": "gap", "axis": axis, "a": name, "b": cols[i + 1], "target": "clr", "tol": 0.01}
            )

    c0 = cfgs[0]
    ax_u, ax_v = axis.upper(), vax.upper()
    bridge_span = (
        f"{ax_u} in [step - {_c(ov)}, {U} - step + {_c(ov)}]" if ov > 0 else f"{ax_u} in [step, {U} - step]"
    )
    prompt = (
        f"Design a parametric, clash-free 3D AABB column-bridge assembly using the named slider parameters: "
        f"{', '.join(params)}.\n"
        f"Example nominal values: " + ", ".join(f"{p}={c0[p]}" for p in params) + " (mm).\n"
        f"Fixed design constants (plain numbers, not sliders): {n} columns, bridge overhang {_c(ov)} mm, "
        f"{ax_v}-edge inset {e} mm.\n"
        f"Outer envelope: X in [0, W], Y in [0, D], Z in [0, h1 + h2 + h3].\n"
        f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
        f"  1. `plinth`: [0, W] x [0, D] x [0, h1], resting on Z=0.\n"
        f"  2. `{cols[0]}` ... `{cols[-1]}`: {n} columns of equal {ax_u}-width and height `h2`, resting flush on "
        f"`plinth`, ordered by increasing {ax_u} from {ax_u} = step to {ax_u} = {U} - step, with an air channel of "
        f"width `clr` between neighbouring columns; each spans {ax_v} in [{e}, {V} - {e}].\n"
        f"  3. `bridge`: top plate of height `h3` resting flush on the columns, spanning {bridge_span} and "
        f"{ax_v} in [{e}, {V} - {e}].\n"
        f"Your parametric expressions will be verified across 3 distinct slider settings for 0 clashes, "
        f"0 floating parts, exact clearances and dimensions, and containment. "
        + ASSEMBLY_FORMAT_INSTRUCTION
    )
    meta = {
        "tier": "assembly",
        "archetype": "column_bridge",
        "params": params,
        "slider_configs": cfgs,
        "required_parts": list(gold.keys()),
        "ground_parts": ["plinth"],
        "outer_envelope": _env_box(U, V, axis, "h1 + h2 + h3"),
        "checks": checks,
        "structure": {"axis": axis, "n": n, "overhang": ov, "edge": edge},
    }
    return "column_bridge", gold, meta, prompt


def _gen_enclosure_rails(rng: random.Random) -> Tuple[str, Dict[str, Dict[str, str]], Dict[str, Any], str]:
    axis = rng.choice(("x", "y"))
    n = rng.randint(2, 4)
    sw = rng.choice(_half_steps(2.0, 6.0))
    ins = rng.choice(_half_steps(0.0, 4.0))
    U, V, vax = _uv(axis)
    params = ["W", "D", "wall", "clr", "st_h", "pcb_h", "comp_h", "lid_h"]

    cfgs: List[Dict[str, float]] = []
    for scale in _ASSEMBLY_SCALES:
        f_w = 1.0 if scale == 1.0 else (0.8 if scale < 1 else 1.2)
        f_c = 1.0 if scale == 1.0 else (1.2 if scale < 1 else 0.8)
        wall = _r2(rng.choice([2.0, 2.5, 3.0, 3.5]) * f_w)
        clr = _r2(rng.choice([1.0, 1.5, 2.0, 2.5]) * f_c)
        st_h = _r2(rng.uniform(4.0, 10.0) * scale)
        pcb_h = _r2(rng.choice([1.2, 1.6, 2.0]) * (1.25 if scale > 1 else 1.0))
        comp_h = _r2(rng.uniform(8.0, 20.0) * scale)
        lid_h = _r2(rng.choice([2.0, 2.5, 3.0]) * (1.0 if scale == 1.0 else (0.9 if scale < 1 else 1.1)))
        u_len = _r2(2.0 * wall + 2.0 * clr + n * (sw + 3.0) + 10.0 + rng.uniform(0.0, 60.0) * scale)
        v_len = _r2(2.0 * wall + 2.0 * clr + 2.0 * ins + 16.0 + rng.uniform(0.0, 50.0) * scale)
        cfgs.append(
            {
                "W": u_len if axis == "x" else v_len,
                "D": v_len if axis == "x" else u_len,
                "wall": wall,
                "clr": clr,
                "st_h": st_h,
                "pcb_h": pcb_h,
                "comp_h": comp_h,
                "lid_h": lid_h,
            }
        )

    wa, wb = ("wall_left", "wall_right") if axis == "x" else ("wall_front", "wall_back")
    top = "wall + st_h + pcb_h + comp_h"
    s = _c(sw)
    span = f"{U} - 2 * wall - 2 * clr - {s}"
    pitch = span if n == 2 else f"({span}) / {n - 1}"
    pitchp = f"({pitch})"
    v0 = f"wall + clr + {_c(ins)}" if ins > 0 else "wall + clr"
    v1 = f"{V} - wall - clr - {_c(ins)}" if ins > 0 else f"{V} - wall - clr"

    gold: Dict[str, Dict[str, str]] = {
        "base": _frame(axis, "0", U, "0", V, "0", "wall"),
        wa: _frame(axis, "0", "wall", "0", V, "wall", top),
        wb: _frame(axis, f"{U} - wall", U, "0", V, "wall", top),
    }
    rails = [f"standoff_{j}" for j in range(1, n + 1)]
    for j, name in enumerate(rails):  # j = 0 .. n-1
        if j == n - 1:
            u0, u1 = f"{U} - wall - clr - {s}", f"{U} - wall - clr"
        elif j == 0:
            u0, u1 = "wall + clr", f"wall + clr + {s}"
        else:
            u0 = f"wall + clr + {_times(j, pitchp)}"
            u1 = f"wall + clr + {_times(j, pitchp)} + {s}"
        gold[name] = _frame(axis, u0, u1, v0, v1, "wall", "wall + st_h")
    gold["pcb"] = _frame(
        axis, "wall + clr", f"{U} - wall - clr", "wall + clr", f"{V} - wall - clr", "wall + st_h", "wall + st_h + pcb_h"
    )
    gold["lid"] = _frame(axis, "0", U, "0", V, top, f"{top} + lid_h")

    rail_v_dim = f"{V} - 2 * wall - 2 * clr" + (f" - {_c(2 * ins)}" if ins > 0 else "")
    checks: List[Dict[str, Any]] = [
        {"type": "gap", "axis": axis, "a": wa, "b": "pcb", "target": "clr", "tol": 0.01},
        {"type": "gap", "axis": axis, "a": "pcb", "b": wb, "target": "clr", "tol": 0.01},
        {"type": "gap", "axis": "z", "a": "pcb", "b": "lid", "target": "comp_h", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "base", "target": "wall", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "pcb", "target": "pcb_h", "tol": 0.01},
        {"type": "dim", "axis": vax, "part": "pcb", "target": f"{V} - 2 * wall - 2 * clr", "tol": 0.01},
        {"type": "center", "axis": vax, "part": "pcb", "target": f"{V} / 2", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "lid", "target": "lid_h", "tol": 0.01},
        {"type": "dim", "axis": axis, "part": wa, "target": "wall", "tol": 0.01},
        {"type": "dim", "axis": axis, "part": wb, "target": "wall", "tol": 0.01},
        {"type": "support", "part": "pcb", "on": list(rails)},
        {"type": "support", "part": "lid", "on": [wa, wb]},
    ]
    for j, name in enumerate(rails):
        center = f"wall + clr + {_c(sw / 2.0)}" + (f" + {_times(j, pitchp)}" if j > 0 else "")
        checks.append({"type": "dim", "axis": axis, "part": name, "target": s, "tol": 0.01})
        checks.append({"type": "dim", "axis": "z", "part": name, "target": "st_h", "tol": 0.01})
        checks.append({"type": "center", "axis": axis, "part": name, "target": center, "tol": 0.01})
        checks.append({"type": "dim", "axis": vax, "part": name, "target": rail_v_dim, "tol": 0.01})
        checks.append({"type": "center", "axis": vax, "part": name, "target": f"{V} / 2", "tol": 0.01})
        checks.append({"type": "support", "part": name, "on": ["base"]})

    c0 = cfgs[0]
    ax_u, ax_v = axis.upper(), vax.upper()
    prompt = (
        f"Design a parametric, clash-free 3D AABB electronics enclosure assembly using the named slider "
        f"parameters: {', '.join(params)}.\n"
        f"Example nominal values: " + ", ".join(f"{p}={c0[p]}" for p in params) + " (mm).\n"
        f"Fixed design constants (plain numbers, not sliders): {n} standoff rails, rail {ax_u}-width {s} mm, "
        f"rail {ax_v}-inset {_c(ins)} mm from the PCB edges.\n"
        f"Outer envelope: X in [0, W], Y in [0, D], Z in [0, {top} + lid_h].\n"
        f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
        f"  1. `base`: full footprint [0, W] x [0, D], thickness `wall`, resting on Z=0.\n"
        f"  2. `{wa}` & `{wb}`: side walls of {ax_u}-thickness `wall` at {ax_u} = 0 and {ax_u} = {U}, spanning "
        f"the full {ax_v} range, resting flush on `base` and rising to Z = {top}.\n"
        f"  3. `pcb`: thickness `pcb_h`, inset by `wall + clr` from all four outer X/Y boundaries (so its "
        f"{ax_u}-clearance to each side wall is exactly `clr`), resting flush on the standoff rails.\n"
        f"  4. `{rails[0]}` ... `{rails[-1]}`: {n} rails of {ax_u}-width {s}, height `st_h`, resting flush on "
        f"`base`, evenly spaced in {ax_u} under `pcb` with the first flush with the PCB's low {ax_u} edge and the "
        f"last flush with its high {ax_u} edge, each spanning {ax_v} in [{v0}, {v1}].\n"
        f"  5. `lid`: full footprint [0, W] x [0, D], thickness `lid_h`, resting flush on both side walls with "
        f"exact vertical headroom `comp_h` above `pcb`.\n"
        f"Your parametric expressions will be verified across 3 distinct slider settings for 0 clashes, "
        f"0 floating parts, exact clearances and dimensions, and containment. "
        + ASSEMBLY_FORMAT_INSTRUCTION
    )
    meta = {
        "tier": "assembly",
        "archetype": "enclosure_rails",
        "params": params,
        "slider_configs": cfgs,
        "required_parts": list(gold.keys()),
        "ground_parts": ["base"],
        "outer_envelope": _env_box(U, V, axis, f"{top} + lid_h"),
        "checks": checks,
        "structure": {"axis": axis, "n": n, "rail_width": sw, "rail_inset": ins},
    }
    return "enclosure_rails", gold, meta, prompt


def _gen_shaft_mount(rng: random.Random) -> Tuple[str, Dict[str, Dict[str, str]], Dict[str, Any], str]:
    axis = rng.choice(("x", "y"))
    k = rng.randint(1, 3)
    br_t = rng.choice(_half_steps(4.0, 8.0))
    m = rng.choice(_half_steps(3.0, 9.0))
    U, V, vax = _uv(axis)
    params = ["W", "D", "plate_h", "br_h", "clr", "shaft_d"]

    cfgs: List[Dict[str, float]] = []
    for scale in _ASSEMBLY_SCALES:
        f_c = 1.0 if scale == 1.0 else (1.2 if scale < 1 else 0.8)
        plate_h = _r2(rng.choice([4.0, 5.0, 6.0, 8.0]) * scale)
        shaft_d = _r2(rng.uniform(6.0, 14.0) * scale)
        br_h = _r2(shaft_d + rng.uniform(8.0, 20.0) * scale)
        clr = _r2(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0]) * f_c)
        u_len = _r2(2.0 * (m + br_t + clr) + 20.0 + rng.uniform(0.0, 60.0) * scale)
        v_len = _r2(2.0 * m + k * (shaft_d + 6.0) + 10.0 + rng.uniform(0.0, 40.0) * scale)
        cfgs.append(
            {
                "W": u_len if axis == "x" else v_len,
                "D": v_len if axis == "x" else u_len,
                "plate_h": plate_h,
                "br_h": br_h,
                "clr": clr,
                "shaft_d": shaft_d,
            }
        )

    ba, bb = ("bracket_left", "bracket_right") if axis == "x" else ("bracket_front", "bracket_back")
    mb = _c(m + br_t)
    gold: Dict[str, Dict[str, str]] = {
        "base_plate": _frame(axis, "0", U, "0", V, "0", "plate_h"),
        ba: _frame(axis, _c(m), mb, _c(m), f"{V} - {_c(m)}", "plate_h", "plate_h + br_h"),
        bb: _frame(axis, f"{U} - {mb}", f"{U} - {_c(m)}", _c(m), f"{V} - {_c(m)}", "plate_h", "plate_h + br_h"),
    }
    shafts = ["shaft"] if k == 1 else [f"shaft_{j}" for j in range(1, k + 1)]
    peds = ["pedestal"] if k == 1 else [f"pedestal_{j}" for j in range(1, k + 1)]
    centers: List[str] = []
    for j in range(k):
        if k == 1:
            c = f"{V} / 2"
        else:
            c = f"{_c(m)} + {_times(2 * j + 1, f'({V} - {_c(2 * m)})')} / {2 * k}"
        centers.append(c)
        su0, su1 = f"{mb} + clr", f"{U} - {mb} - clr"
        gold[peds[j]] = _frame(
            axis, su0, su1, f"{c} - shaft_d / 2", f"{c} + shaft_d / 2", "plate_h", "plate_h + (br_h - shaft_d) / 2"
        )
        gold[shafts[j]] = _frame(
            axis,
            su0,
            su1,
            f"{c} - shaft_d / 2",
            f"{c} + shaft_d / 2",
            "plate_h + (br_h - shaft_d) / 2",
            "plate_h + (br_h + shaft_d) / 2",
        )

    checks: List[Dict[str, Any]] = [
        {"type": "coord", "axis": axis, "part": ba, "side": "min", "target": _c(m), "tol": 0.01},
        {"type": "coord", "axis": axis, "part": bb, "side": "max", "target": f"{U} - {_c(m)}", "tol": 0.01},
        {"type": "dim", "axis": axis, "part": ba, "target": _c(br_t), "tol": 0.01},
        {"type": "dim", "axis": axis, "part": bb, "target": _c(br_t), "tol": 0.01},
        {"type": "dim", "axis": vax, "part": ba, "target": f"{V} - {_c(2 * m)}", "tol": 0.01},
        {"type": "dim", "axis": vax, "part": bb, "target": f"{V} - {_c(2 * m)}", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": ba, "target": "br_h", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": bb, "target": "br_h", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "base_plate", "target": "plate_h", "tol": 0.01},
        {"type": "support", "part": ba, "on": ["base_plate"]},
        {"type": "support", "part": bb, "on": ["base_plate"]},
    ]
    for j in range(k):
        sh, pd, c = shafts[j], peds[j], centers[j]
        checks += [
            {"type": "gap", "axis": axis, "a": ba, "b": sh, "target": "clr", "tol": 0.01},
            {"type": "gap", "axis": axis, "a": sh, "b": bb, "target": "clr", "tol": 0.01},
            {"type": "dim", "axis": vax, "part": sh, "target": "shaft_d", "tol": 0.01},
            {"type": "dim", "axis": "z", "part": sh, "target": "shaft_d", "tol": 0.01},
            {"type": "center", "axis": vax, "part": sh, "target": c, "tol": 0.01},
            {"type": "center", "axis": "z", "part": sh, "target": "plate_h + br_h / 2", "tol": 0.01},
            {"type": "dim", "axis": vax, "part": pd, "target": "shaft_d", "tol": 0.01},
            {"type": "center", "axis": vax, "part": pd, "target": c, "tol": 0.01},
            {"type": "support", "part": sh, "on": [pd]},
            {"type": "support", "part": pd, "on": ["base_plate"]},
        ]

    c0 = cfgs[0]
    ax_u, ax_v = axis.upper(), vax.upper()
    if k == 1:
        layout = f"one shaft `shaft` on one pedestal `pedestal`, centered at {ax_v} = {V} / 2"
    else:
        layout = (
            f"{k} shafts `{shafts[0]}` ... `{shafts[-1]}`, each on its own pedestal `{peds[0]}` ... `{peds[-1]}`, "
            f"with centers at {ax_v} = {_c(m)} + (2j - 1) * ({V} - {_c(2 * m)}) / {2 * k} for j = 1..{k} "
            f"(equal slots between the bracket insets)"
        )
    prompt = (
        f"Design a parametric, clash-free 3D AABB mounting plate + twin bracket + shaft assembly using the named "
        f"slider parameters: {', '.join(params)}.\n"
        f"Example nominal values: " + ", ".join(f"{p}={c0[p]}" for p in params) + " (mm).\n"
        f"Fixed design constants (plain numbers, not sliders): bracket thickness {_c(br_t)} mm, bracket inset "
        f"{_c(m)} mm, {k} shaft(s).\n"
        f"Outer envelope: X in [0, W], Y in [0, D], Z in [0, plate_h + br_h].\n"
        f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
        f"  1. `base_plate`: [0, W] x [0, D] x [0, plate_h], resting on Z=0.\n"
        f"  2. `{ba}` & `{bb}`: {ax_u}-thickness {_c(br_t)}, height `br_h`, resting flush on `base_plate`, inset "
        f"{_c(m)} from the {ax_u} edges ({ba} at the low {ax_u} end) and spanning {ax_v} in [{_c(m)}, "
        f"{V} - {_c(m)}].\n"
        f"  3. Shafts and pedestals: {layout}. Each shaft has a square cross-section `shaft_d` x `shaft_d` in "
        f"{ax_v}Z, its Z center at plate_h + br_h / 2, and spans {ax_u} between the brackets with axial clearance "
        f"`clr` to both. Each pedestal has the same {ax_u} span and {ax_v} span as its shaft and rests flush on "
        f"`base_plate` up to the bottom of its shaft, which rests flush on it.\n"
        f"Your parametric expressions will be verified across 3 distinct slider settings for 0 clashes, "
        f"0 floating parts, exact clearances and dimensions, and containment. "
        + ASSEMBLY_FORMAT_INSTRUCTION
    )
    meta = {
        "tier": "assembly",
        "archetype": "shaft_mount",
        "params": params,
        "slider_configs": cfgs,
        "required_parts": list(gold.keys()),
        "ground_parts": ["base_plate"],
        "outer_envelope": _env_box(U, V, axis, "plate_h + br_h"),
        "checks": checks,
        "structure": {"axis": axis, "k": k, "bracket_t": br_t, "inset": m},
    }
    return "shaft_mount", gold, meta, prompt


def canonical_gold_json(gold: Mapping[str, Any]) -> str:
    """Canonical, order-independent JSON of an assembly gold answer (used as signature and for overlap tests)."""
    return json.dumps(gold, sort_keys=True, separators=(",", ":"))


def _gen_assembly_candidate(
    rng: random.Random,
) -> Tuple[str, str, str, Dict[str, Dict[str, str]], Dict[str, Any]]:
    archetype = rng.choice(_ASSEMBLY_ARCHETYPES)
    gen = {
        "column_bridge": _gen_column_bridge,
        "enclosure_rails": _gen_enclosure_rails,
        "shaft_mount": _gen_shaft_mount,
    }[archetype]
    subtype, gold, meta, prompt = gen(rng)
    # The signature is the gold itself: the CRC32 split bucket then keeps every gold in exactly one split.
    sig = f"{subtype}|{canonical_gold_json(gold)}"
    return subtype, sig, prompt, gold, meta


# =============================================================================
# DATASET GENERATOR & SPLIT OVERLAP ASSERTION
# =============================================================================


def generate_tier(
    tier: str,
    split: str,
    count: int,
    seed_offset: int = 0,
) -> List[GeoProblem]:
    """Deterministically generate `count` unique problems for `(tier, split)`."""
    if tier not in TIERS:
        raise ValueError(f"Unknown tier: {tier!r}. Expected one of {TIERS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}. Expected one of {SPLITS}.")

    rng = random.Random(SPLIT_SEEDS[split] + TIER_OFFSETS[tier] + seed_offset)
    problems: List[GeoProblem] = []
    seen_sigs = set()

    gen_fn = {
        "stackup": _gen_stackup_candidate,
        "trig3d": _gen_trig3d_candidate,
        "assembly": _gen_assembly_candidate,
    }[tier]

    max_attempts = max(1000, count * 40)
    attempts = 0
    while len(problems) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Could not generate {count} unique {tier}/{split} problems.")
        subtype, sig, prompt, gold, meta = gen_fn(rng)
        if _split_bucket(sig) != split:
            continue
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        if tier in ("stackup", "trig3d"):
            ref_sol = f"<answer>{_fmt_num(gold, decimals=6)}</answer>"
        else:
            ref_sol = f"<answer>\n{json.dumps(gold, indent=2)}\n</answer>"

        problems.append(
            GeoProblem(
                id=f"{split}_{tier}_{len(problems):04d}",
                split=split,
                tier=tier,
                subtype=subtype,
                prompt=prompt,
                gold_answer=gold,
                reference_solution=ref_sol,
                verifier_meta=meta,
                signature=sig,
            )
        )
    return problems


def generate_benchmark(
    split: str,
    per_tier: int = 100,
    tiers: Sequence[str] = TIERS,
) -> List[GeoProblem]:
    out: List[GeoProblem] = []
    for t in tiers:
        out.extend(generate_tier(t, split=split, count=per_tier))
    return out


def assert_no_split_overlap(
    train: Sequence[GeoProblem],
    val: Sequence[GeoProblem],
    test: Sequence[GeoProblem],
) -> None:
    """Assert strictly zero prompt, canonical-signature, or assembly-gold overlap across train/val/test."""
    splits = {"train": train, "val": val, "test": test}
    prompt_sets = {k: {p.prompt.strip() for p in v} for k, v in splits.items()}
    sig_sets = {k: {p.signature for p in v if p.signature} for k, v in splits.items()}
    gold_sets = {k: {canonical_gold_json(p.gold_answer) for p in v if p.tier == "assembly"} for k, v in splits.items()}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        p_inter = prompt_sets[a] & prompt_sets[b]
        if p_inter:
            raise AssertionError(f"Prompt overlap between {a} and {b}: {len(p_inter)} items.")
        s_inter = sig_sets[a] & sig_sets[b]
        if s_inter:
            raise AssertionError(f"Signature overlap between {a} and {b}: {len(s_inter)} items.")
        g_inter = gold_sets[a] & gold_sets[b]
        if g_inter:
            raise AssertionError(f"Assembly gold overlap between {a} and {b}: {len(g_inter)} items.")


# =============================================================================
# <1 ms DETERMINISTIC VERIFIER (BINARY PASS + SMOOTH GRPO REWARD r ∈ [0, 1])
# =============================================================================


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_ANSWER_OPEN_RE = re.compile(r"<answer>", re.IGNORECASE)
_UNIT_SUFFIX_RE = re.compile(r"^\s*(?:mm|millimet(?:er|re)s?|deg(?:rees?)?|°)?\s*\.?\s*$", re.IGNORECASE)


def final_answer_region(text: str) -> Optional[str]:
    """The part of a completion after its thinking, where the graded answer must live.

    - With a closed `</think>`: everything after the LAST `</think>`.
    - With an unclosed `<think>`: None (the model never left its thinking, so it gave no answer).
    - With no think tags at all: the whole text.
    """
    if not text or not isinstance(text, str):
        return None
    if _THINK_CLOSE in text:
        return text.rsplit(_THINK_CLOSE, 1)[1]
    if _THINK_OPEN in text:
        return None
    return text


def extract_answer_block(text: str) -> Optional[str]:
    """Inner text of the single well-formed `<answer>...</answer>` after the thinking, else None.

    No fallbacks: zero or several answer tags after the thinking, or an unclosed tag, give None.
    """
    region = final_answer_region(text)
    if region is None:
        return None
    if len(_ANSWER_OPEN_RE.findall(region)) != 1:
        return None
    matches = _ANSWER_TAG_RE.findall(region)
    if len(matches) != 1:
        return None
    return matches[0]


def extract_trailing_json_fence(text: str) -> Optional[str]:
    """Inner text of the single ```json fence that ends the answer region, only when no answer tag is present.

    Strict: the region after the thinking must contain no `<answer>` tag, exactly one code fence (exactly
    two ``` markers), labelled `json`, with nothing but whitespace after its closing marker.
    """
    region = final_answer_region(text)
    if region is None or _ANSWER_OPEN_RE.search(region) or "</answer>" in region.lower():
        return None
    if region.count("```") != 2:
        return None
    m = _JSON_FENCE_LAST_RE.search(region)
    return m.group(1) if m else None


def extract_graded_answer(text: str, tier: str) -> Optional[str]:
    """The text the verifier grades: the single `<answer>` block, or (assembly only, no answer tag at all) the
    single trailing ```json fence. None if neither is well formed."""
    inner = extract_answer_block(text)
    if inner is not None or tier != "assembly":
        return inner
    return extract_trailing_json_fence(text)


def _extract_numeric_prediction(text: str) -> Optional[float]:
    """The one number inside the answer block (optionally wrapped in `\\boxed{}` and followed by a unit)."""
    inner = extract_answer_block(text)
    if inner is None:
        return None
    candidate = inner.strip()
    bm = _BOXED_RE.fullmatch(candidate)
    if bm:
        candidate = bm.group(1).strip()
    nums = _FLOAT_RE.findall(candidate)
    if len(nums) != 1:
        return None
    m = _FLOAT_RE.search(candidate)
    assert m is not None
    if candidate[: m.start()].strip() not in ("", "="):
        return None
    if not _UNIT_SUFFIX_RE.match(candidate[m.end() :]):
        return None
    try:
        val = float(nums[0])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_json_prediction(text: str) -> Optional[Dict[str, Any]]:
    """The JSON object inside the answer block (a ```json fence inside the block is accepted), or, only when no
    answer tag is present, inside a single trailing ```json fence (see `extract_graded_answer`)."""
    inner = extract_graded_answer(text, "assembly")
    if inner is None:
        return None
    inner = inner.strip()
    fm = _JSON_FENCE_RE.fullmatch(inner)
    if fm:
        inner = fm.group(1)
    try:
        obj = json.loads(inner)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _axis_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    return min(a_max, b_max) - max(a_min, b_min)


def _axis_gap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    return max(b_min - a_max, a_min - b_max)


def _verify_numeric(prediction: str, meta: Mapping[str, Any]) -> VerifyResult:
    gold = float(meta["gold"])
    tol = float(meta["tol"])
    pred = _extract_numeric_prediction(prediction)
    if pred is None:
        return VerifyResult(passed=False, reward=0.0, reason="unparseable_numeric", details={})
    err = abs(pred - gold)
    if err <= tol:
        return VerifyResult(
            passed=True,
            reward=1.0,
            reason="ok",
            details={"pred": pred, "gold": gold, "abs_err": err, "tol": tol},
        )
    # Smooth GRPO shaped reward strictly < 0.5 when outside tolerance
    shaped = round(0.45 * math.exp(-err / (10.0 * tol)), 6)
    return VerifyResult(
        passed=False,
        reward=shaped,
        reason="out_of_tolerance",
        details={"pred": pred, "gold": gold, "abs_err": err, "tol": tol},
    )


def _verify_assembly_config(
    raw_spec: Mapping[str, Any],
    cfg: Mapping[str, float],
    meta: Mapping[str, Any],
) -> Tuple[bool, float, Dict[str, Any]]:
    required_parts: List[str] = list(meta["required_parts"])
    ground_parts = set(meta["ground_parts"])
    env_exprs: Mapping[str, Any] = meta["outer_envelope"]
    checks: List[Mapping[str, Any]] = list(meta["checks"])

    # 1. Evaluate all parts
    boxes: Dict[str, Tuple[float, float, float, float, float, float]] = {}
    valid_parts = 0
    for pname in required_parts:
        pdict = raw_spec.get(pname)
        if not isinstance(pdict, Mapping):
            continue
        vals: List[float] = []
        ok = True
        for key in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
            if key not in pdict:
                ok = False
                break
            v = eval_parametric_expr(pdict[key], cfg)
            if v is None:
                ok = False
                break
            vals.append(v)
        if not ok:
            continue
        x0, x1, y0, y1, z0, z1 = vals
        if (x1 - x0) <= CLASH_TOL or (y1 - y0) <= CLASH_TOL or (z1 - z0) <= CLASH_TOL:
            continue
        boxes[pname] = (x0, x1, y0, y1, z0, z1)
        valid_parts += 1

    n_req = len(required_parts)
    schema_score = valid_parts / max(1, n_req)
    if valid_parts == 0:
        return False, 0.0, {"reason": "no_valid_parts", "clashes": 0, "floating": n_req}

    # 2. Pairwise 3D AABB interference check
    part_names = list(boxes.keys())
    n_pairs = len(part_names) * (len(part_names) - 1) // 2
    clashes: List[Tuple[str, str]] = []
    for i in range(len(part_names)):
        a_name = part_names[i]
        ax0, ax1, ay0, ay1, az0, az1 = boxes[a_name]
        for j in range(i + 1, len(part_names)):
            b_name = part_names[j]
            bx0, bx1, by0, by1, bz0, bz1 = boxes[b_name]
            ox = _axis_overlap(ax0, ax1, bx0, bx1)
            if ox <= CLASH_TOL:
                continue
            oy = _axis_overlap(ay0, ay1, by0, by1)
            if oy <= CLASH_TOL:
                continue
            oz = _axis_overlap(az0, az1, bz0, bz1)
            if oz > CLASH_TOL:
                clashes.append((a_name, b_name))

    clash_score = 1.0 - (len(clashes) / max(1, n_pairs))

    # 3. Grounded support graph (0 floating parts)
    grounded: set[str] = set()
    queue: deque[str] = deque()
    for gname in ground_parts:
        if gname in boxes and abs(boxes[gname][4] - 0.0) <= FLUSH_TOL:
            grounded.add(gname)
            queue.append(gname)

    supported_by: Dict[str, List[str]] = {p: [] for p in boxes}
    while queue:
        sup = queue.popleft()
        sx0, sx1, sy0, sy1, _, sz1 = boxes[sup]
        for cand in part_names:
            if cand == sup:
                continue
            cx0, cx1, cy0, cy1, cz0, _ = boxes[cand]
            if abs(cz0 - sz1) <= FLUSH_TOL:
                if (
                    _axis_overlap(sx0, sx1, cx0, cx1) > CONTACT_OVERLAP_MIN
                    and _axis_overlap(sy0, sy1, cy0, cy1) > CONTACT_OVERLAP_MIN
                ):
                    supported_by[cand].append(sup)
                    if cand not in grounded:
                        grounded.add(cand)
                        queue.append(cand)

    floating = [p for p in required_parts if p not in grounded]
    support_score = (n_req - len(floating)) / max(1, n_req)

    # 4. Clearance, dimension, centering, and explicit structural support checks
    axis_idx = {"x": (0, 1), "y": (2, 3), "z": (4, 5)}
    checks_passed = 0
    failed_checks: List[str] = []
    for idx, chk in enumerate(checks):
        ctype = chk["type"]
        if ctype == "gap":
            pa, pb = chk["a"], chk["b"]
            if pa not in boxes or pb not in boxes:
                failed_checks.append(f"gap:{pa}:{pb}:missing")
                continue
            target = eval_parametric_expr(chk["target"], cfg)
            if target is None:
                failed_checks.append(f"gap:{idx}:bad_target")
                continue
            i0, i1 = axis_idx[chk["axis"]]
            g = _axis_gap(boxes[pa][i0], boxes[pa][i1], boxes[pb][i0], boxes[pb][i1])
            if abs(g - target) <= float(chk.get("tol", 0.01)):
                checks_passed += 1
            else:
                failed_checks.append(f"gap:{pa}:{pb}:{g:.4f}!={target:.4f}")
        elif ctype == "dim":
            p = chk["part"]
            if p not in boxes:
                failed_checks.append(f"dim:{p}:missing")
                continue
            target = eval_parametric_expr(chk["target"], cfg)
            if target is None:
                failed_checks.append(f"dim:{idx}:bad_target")
                continue
            i0, i1 = axis_idx[chk["axis"]]
            d_val = boxes[p][i1] - boxes[p][i0]
            if abs(d_val - target) <= float(chk.get("tol", 0.01)):
                checks_passed += 1
            else:
                failed_checks.append(f"dim:{p}:{chk['axis']}:{d_val:.4f}!={target:.4f}")
        elif ctype == "center":
            p = chk["part"]
            if p not in boxes:
                failed_checks.append(f"center:{p}:missing")
                continue
            target = eval_parametric_expr(chk["target"], cfg)
            if target is None:
                failed_checks.append(f"center:{idx}:bad_target")
                continue
            i0, i1 = axis_idx[chk["axis"]]
            c_val = 0.5 * (boxes[p][i0] + boxes[p][i1])
            if abs(c_val - target) <= float(chk.get("tol", 0.01)):
                checks_passed += 1
            else:
                failed_checks.append(f"center:{p}:{chk['axis']}:{c_val:.4f}!={target:.4f}")
        elif ctype == "coord":
            p = chk["part"]
            if p not in boxes:
                failed_checks.append(f"coord:{p}:missing")
                continue
            target = eval_parametric_expr(chk["target"], cfg)
            if target is None:
                failed_checks.append(f"coord:{idx}:bad_target")
                continue
            i0, i1 = axis_idx[chk["axis"]]
            c_val = boxes[p][i0] if chk["side"] == "min" else boxes[p][i1]
            if abs(c_val - target) <= float(chk.get("tol", 0.01)):
                checks_passed += 1
            else:
                failed_checks.append(f"coord:{p}:{chk['axis']}_{chk['side']}:{c_val:.4f}!={target:.4f}")
        elif ctype == "support":
            p = chk["part"]
            allowed_sups = set(chk["on"])
            if p in boxes and any(s in allowed_sups for s in supported_by.get(p, [])):
                checks_passed += 1
            else:
                failed_checks.append(f"support:{p}:not_on_{sorted(allowed_sups)}")
        else:
            failed_checks.append(f"unknown_check:{ctype}")

    clr_score = checks_passed / max(1, len(checks))

    # 5. Outer envelope containment
    ex0 = eval_parametric_expr(env_exprs["x_min"], cfg)
    ex1 = eval_parametric_expr(env_exprs["x_max"], cfg)
    ey0 = eval_parametric_expr(env_exprs["y_min"], cfg)
    ey1 = eval_parametric_expr(env_exprs["y_max"], cfg)
    ez0 = eval_parametric_expr(env_exprs["z_min"], cfg)
    ez1 = eval_parametric_expr(env_exprs["z_max"], cfg)
    contained = 0
    out_of_env: List[str] = []
    if None not in (ex0, ex1, ey0, ey1, ez0, ez1):
        assert ex0 is not None and ex1 is not None
        assert ey0 is not None and ey1 is not None
        assert ez0 is not None and ez1 is not None
        for pname, (x0, x1, y0, y1, z0, z1) in boxes.items():
            if (
                x0 >= ex0 - ENVELOPE_TOL
                and x1 <= ex1 + ENVELOPE_TOL
                and y0 >= ey0 - ENVELOPE_TOL
                and y1 <= ey1 + ENVELOPE_TOL
                and z0 >= ez0 - ENVELOPE_TOL
                and z1 <= ez1 + ENVELOPE_TOL
            ):
                contained += 1
            else:
                out_of_env.append(pname)
    env_score = contained / max(1, n_req)

    cfg_passed = (
        valid_parts == n_req
        and len(clashes) == 0
        and len(floating) == 0
        and len(failed_checks) == 0
        and len(out_of_env) == 0
    )
    cfg_reward = (
        0.15 * schema_score
        + 0.30 * clash_score
        + 0.25 * support_score
        + 0.20 * clr_score
        + 0.10 * env_score
    )
    return cfg_passed, cfg_reward, {
        "clashes": clashes,
        "floating": floating,
        "failed_checks": failed_checks,
        "out_of_env": out_of_env,
    }


def _verify_assembly(prediction: str, meta: Mapping[str, Any]) -> VerifyResult:
    parsed = _extract_json_prediction(prediction)
    if parsed is None:
        return VerifyResult(passed=False, reward=0.0, reason="unparseable_json", details={})

    slider_configs: List[Mapping[str, float]] = list(meta["slider_configs"])
    all_passed = True
    rewards: List[float] = []
    per_cfg_details: List[Dict[str, Any]] = []

    for cfg in slider_configs:
        ok, r, det = _verify_assembly_config(parsed, cfg, meta)
        all_passed = all_passed and ok
        rewards.append(r)
        per_cfg_details.append(det)

    if all_passed:
        return VerifyResult(
            passed=True,
            reward=1.0,
            reason="ok",
            details={"configs_checked": len(slider_configs)},
        )

    mean_r = sum(rewards) / max(1, len(rewards))
    return VerifyResult(
        passed=False,
        reward=round(min(0.95, max(0.0, mean_r)), 6),
        reason="assembly_constraint_failed",
        details={"per_config": per_cfg_details},
    )


def verify_prediction(
    prediction: str,
    verifier_meta: Mapping[str, Any],
) -> VerifyResult:
    """Verify a model prediction against `verifier_meta` in <1 ms."""
    t0 = time.perf_counter()
    tier = verifier_meta["tier"]
    if tier in ("stackup", "trig3d"):
        res = _verify_numeric(prediction, verifier_meta)
    elif tier == "assembly":
        res = _verify_assembly(prediction, verifier_meta)
    else:
        raise ValueError(f"Unknown tier in verifier_meta: {tier!r}")
    res.latency_ms = (time.perf_counter() - t0) * 1000.0
    return res


def verify_problem(problem: GeoProblem, prediction: str) -> VerifyResult:
    return verify_prediction(prediction, problem.verifier_meta)


# =============================================================================
# CLI ENTRYPOINTS (EXPORT HALO JSONL & SCORE PREDICTIONS)
# =============================================================================


def export_jsonl(
    out_path: Path,
    split: str,
    per_tier: int,
    tiers: Sequence[str] = TIERS,
) -> int:
    problems = generate_benchmark(split=split, per_tier=per_tier, tiers=tiers)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_halo_record(), ensure_ascii=False) + "\n")
    return len(problems)


def score_jsonl(pred_path: Path, gold_path: Optional[Path] = None) -> Dict[str, Any]:
    gold_by_id: Dict[str, Dict[str, Any]] = {}
    if gold_path is not None:
        with gold_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    gold_by_id[rec["id"]] = rec

    tier_stats: Dict[str, Dict[str, Any]] = {}
    latencies: List[float] = []
    total = 0
    total_pass = 0
    total_reward = 0.0

    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec.get("verifier_meta")
            if meta is None:
                pid = rec.get("id")
                if pid not in gold_by_id:
                    raise KeyError(f"Missing verifier_meta for prediction id={pid!r}")
                meta = gold_by_id[pid]["verifier_meta"]
            pred_text = rec.get("prediction", rec.get("response", rec.get("reference_solution", "")))
            res = verify_prediction(str(pred_text), meta)
            tier = meta["tier"]
            st = tier_stats.setdefault(tier, {"n": 0, "passed": 0, "reward_sum": 0.0})
            st["n"] += 1
            st["passed"] += int(res.passed)
            st["reward_sum"] += res.reward
            latencies.append(res.latency_ms)
            total += 1
            total_pass += int(res.passed)
            total_reward += res.reward

    summary = {
        "total": total,
        "passed": total_pass,
        "pass_rate": round(total_pass / max(1, total), 4),
        "mean_reward": round(total_reward / max(1, total), 4),
        "median_latency_ms": round(statistics.median(latencies), 4) if latencies else 0.0,
        "by_tier": {
            t: {
                "n": st["n"],
                "passed": st["passed"],
                "pass_rate": round(st["passed"] / max(1, st["n"]), 4),
                "mean_reward": round(st["reward_sum"] / max(1, st["n"]), 4),
            }
            for t, st in sorted(tier_stats.items())
        },
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Engineering-Geometry-Bench generator & <1 ms deterministic verifier."
    )
    parser.add_argument("--export-jsonl", type=Path, help="Export Halo-compatible JSONL file.")
    parser.add_argument("--split", choices=SPLITS, default="test", help="Dataset split.")
    parser.add_argument("--per-tier", type=int, default=100, help="Problems per tier.")
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=list(TIERS))
    parser.add_argument("--score-jsonl", type=Path, help="Score a predictions JSONL file.")
    parser.add_argument("--gold-jsonl", type=Path, help="Optional gold JSONL with verifier_meta.")
    args = parser.parse_args(argv)

    if args.export_jsonl:
        n = export_jsonl(args.export_jsonl, split=args.split, per_tier=args.per_tier, tiers=args.tiers)
        print(f"Exported {n} problems ({args.split}) to {args.export_jsonl}")
        return 0

    if args.score_jsonl:
        summary = score_jsonl(args.score_jsonl, gold_path=args.gold_jsonl)
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
