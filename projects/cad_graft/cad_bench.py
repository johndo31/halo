"""Parametric-CAD-Bench: 100% public, procedural 3-tier CAD benchmark & <1 ms verifier.

Zero private data, zero external dependencies (Python 3.12 stdlib only).
Compatible with Halo SFT / Online GRPO (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).

Tiers:
  - Tier 1 (`stackup`): Multi-step decimal dimension & tolerance stack-up (±0.01 mm).
  - Tier 2 (`trig3d`): 3D trigonometry & kinematic geometry (±0.02 mm / ±0.05°).
  - Tier 3 (`assembly`): Parametric clash-free 3D AABB assembly placement evaluated
    across 3 distinct slider configurations via safe AST evaluation (0 interferences,
    0 floating parts, required clearances ±0.01 mm, outer envelope containment).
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

from cad_coprocessor import eval_parametric_expr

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


@dataclass
class CADProblem:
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


def _gen_stackup_candidate(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    subtype = rng.choice(
        [
            "enclosure_wall_clearance",
            "z_height_stackup",
            "bolt_hole_pattern",
            "tolerance_worst_case",
        ]
    )

    if subtype == "enclosure_wall_clearance":
        variant = rng.choice(["pcb_width", "outer_width", "centered_x0"])
        t_w = rng.choice([1.6, 2.0, 2.4, 2.5, 3.0, 3.2, 3.5, 4.0])
        clr = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5])
        if variant == "pcb_width":
            outer_w = _r2(rng.uniform(55.0, 240.0))
            gold = outer_w - 2.0 * t_w - 2.0 * clr
            sig = f"{subtype}:{variant}:{outer_w}:{t_w}:{clr}"
            prompt = (
                f"A rectangular CAD enclosure has an outer width of {outer_w:.2f} mm, "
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


def _gen_trig3d_candidate(rng: random.Random) -> Tuple[str, str, str, float, Dict[str, Any]]:
    subtype = rng.choice(
        [
            "rotated_box_extent",
            "space_diagonal_3d",
            "angled_bracket",
            "kinematic_2link_arm",
        ]
    )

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
            f"A rectangular CAD module of length L = {L:.2f} mm (along its local X-axis) "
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
    d = _r2(rng.uniform(d_min, d_max))
    phi = math.radians(rng.uniform(15.0, 75.0))
    tx = _r2(d * math.cos(phi))
    ty = _r2(d * math.sin(phi))
    r2_val = tx * tx + ty * ty
    cos_th2 = (r2_val - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    # Guard against numerical edge
    cos_th2 = max(-0.98, min(0.98, cos_th2))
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


def _gen_assembly_candidate(
    rng: random.Random,
) -> Tuple[str, str, str, Dict[str, Dict[str, str]], Dict[str, Any]]:
    archetype = rng.choice(
        [
            "electronics_enclosure",
            "bracket_shaft_mount",
            "stepped_riser_stack",
        ]
    )

    if archetype == "electronics_enclosure":
        params = ["W", "D", "wall", "clr", "st_h", "pcb_h", "comp_h", "lid_h"]
        # Generate 3 strictly distinct, geometrically valid slider configs
        cfgs: List[Dict[str, float]] = []
        for scale in (1.0, 0.85, 1.25):
            wall = _r2(rng.choice([2.0, 2.5, 3.0, 3.5]) * (1.0 if scale == 1.0 else (0.8 if scale < 1 else 1.2)))
            clr = _r2(rng.choice([1.0, 1.5, 2.0, 2.5]) * (1.0 if scale == 1.0 else (1.2 if scale < 1 else 0.8)))
            st_h = _r2(rng.uniform(4.0, 10.0) * scale)
            pcb_h = _r2(rng.choice([1.2, 1.6, 2.0]) * (1.0 if scale == 1.0 else (1.0 if scale < 1 else 1.25)))
            comp_h = _r2(rng.uniform(8.0, 20.0) * scale)
            lid_h = _r2(rng.choice([2.0, 2.5, 3.0]) * (1.0 if scale == 1.0 else (0.9 if scale < 1 else 1.1)))
            min_w = 4.0 * wall + 2.0 * clr + 20.0
            W = _r2(rng.uniform(min_w, min_w + 60.0) * scale)
            min_d = 2.0 * wall + 2.0 * clr + 20.0
            D = _r2(rng.uniform(min_d, min_d + 50.0) * scale)
            cfgs.append(
                {
                    "W": W,
                    "D": D,
                    "wall": wall,
                    "clr": clr,
                    "st_h": st_h,
                    "pcb_h": pcb_h,
                    "comp_h": comp_h,
                    "lid_h": lid_h,
                }
            )

        gold: Dict[str, Dict[str, str]] = {
            "base": {
                "x_min": "0",
                "x_max": "W",
                "y_min": "0",
                "y_max": "D",
                "z_min": "0",
                "z_max": "wall",
            },
            "wall_left": {
                "x_min": "0",
                "x_max": "wall",
                "y_min": "0",
                "y_max": "D",
                "z_min": "wall",
                "z_max": "wall + st_h + pcb_h + comp_h",
            },
            "wall_right": {
                "x_min": "W - wall",
                "x_max": "W",
                "y_min": "0",
                "y_max": "D",
                "z_min": "wall",
                "z_max": "wall + st_h + pcb_h + comp_h",
            },
            "standoff_l": {
                "x_min": "wall + clr",
                "x_max": "2 * wall + clr",
                "y_min": "wall + clr",
                "y_max": "D - wall - clr",
                "z_min": "wall",
                "z_max": "wall + st_h",
            },
            "standoff_r": {
                "x_min": "W - 2 * wall - clr",
                "x_max": "W - wall - clr",
                "y_min": "wall + clr",
                "y_max": "D - wall - clr",
                "z_min": "wall",
                "z_max": "wall + st_h",
            },
            "pcb": {
                "x_min": "wall + clr",
                "x_max": "W - wall - clr",
                "y_min": "wall + clr",
                "y_max": "D - wall - clr",
                "z_min": "wall + st_h",
                "z_max": "wall + st_h + pcb_h",
            },
            "lid": {
                "x_min": "0",
                "x_max": "W",
                "y_min": "0",
                "y_max": "D",
                "z_min": "wall + st_h + pcb_h + comp_h",
                "z_max": "wall + st_h + pcb_h + comp_h + lid_h",
            },
        }
        outer_envelope = {
            "x_min": "0",
            "x_max": "W",
            "y_min": "0",
            "y_max": "D",
            "z_min": "0",
            "z_max": "wall + st_h + pcb_h + comp_h + lid_h",
        }
        checks = [
            {"type": "gap", "axis": "x", "a": "wall_left", "b": "pcb", "target": "clr", "tol": 0.01},
            {"type": "gap", "axis": "x", "a": "pcb", "b": "wall_right", "target": "clr", "tol": 0.01},
            {"type": "gap", "axis": "z", "a": "pcb", "b": "lid", "target": "comp_h", "tol": 0.01},
            {"type": "dim", "axis": "z", "part": "base", "target": "wall", "tol": 0.01},
            {"type": "dim", "axis": "z", "part": "pcb", "target": "pcb_h", "tol": 0.01},
            {"type": "dim", "axis": "z", "part": "lid", "target": "lid_h", "tol": 0.01},
            {"type": "dim", "axis": "x", "part": "wall_left", "target": "wall", "tol": 0.01},
            {"type": "dim", "axis": "x", "part": "wall_right", "target": "wall", "tol": 0.01},
            {"type": "support", "part": "pcb", "on": ["standoff_l", "standoff_r"]},
            {"type": "support", "part": "lid", "on": ["wall_left", "wall_right"]},
        ]
        c0 = cfgs[0]
        sig = f"{archetype}:{c0['W']}:{c0['D']}:{c0['wall']}:{c0['clr']}:{c0['st_h']}:{c0['pcb_h']}:{c0['comp_h']}:{c0['lid_h']}"
        prompt = (
            f"Design a parametric, clash-free 3D AABB electronics enclosure assembly using the "
            f"named slider parameters: {', '.join(params)}.\n"
            f"Example nominal values: W={c0['W']}, D={c0['D']}, wall={c0['wall']}, clr={c0['clr']}, "
            f"st_h={c0['st_h']}, pcb_h={c0['pcb_h']}, comp_h={c0['comp_h']}, lid_h={c0['lid_h']} (mm).\n"
            f"Outer envelope: X in [0, W], Y in [0, D], Z in [0, wall + st_h + pcb_h + comp_h + lid_h].\n"
            f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
            f"  1. `base`: full footprint [0, W] x [0, D], thickness `wall`, resting on Z=0.\n"
            f"  2. `wall_left` & `wall_right`: side walls of X-thickness `wall` spanning full depth D, "
            f"resting flush on `base` and rising to support `lid`.\n"
            f"  3. `standoff_l` & `standoff_r`: two rail standoffs of X-thickness `wall` and height `st_h`, "
            f"resting flush on `base` under the left/right edges of `pcb` (inset by `wall + clr` in X and Y).\n"
            f"  4. `pcb`: thickness `pcb_h`, inset by `wall + clr` from all four outer X/Y boundaries "
            f"(so X-clearance to `wall_left` and `wall_right` is exactly `clr`), resting flush on the standoffs.\n"
            f"  5. `lid`: full footprint [0, W] x [0, D], thickness `lid_h`, resting flush on the side walls "
            f"with exact vertical headroom `comp_h` above `pcb`.\n"
            f"Your parametric expressions will be verified across 3 distinct slider settings for 0 clashes, "
            f"0 floating parts, exact clearances, and containment. Output a JSON object inside <answer>...</answer>."
        )
        meta = {
            "tier": "assembly",
            "archetype": archetype,
            "params": params,
            "slider_configs": cfgs,
            "required_parts": list(gold.keys()),
            "ground_parts": ["base"],
            "outer_envelope": outer_envelope,
            "checks": checks,
        }
        return archetype, sig, prompt, gold, meta

    if archetype == "bracket_shaft_mount":
        params = ["L", "W", "plate_h", "br_t", "br_h", "clr", "shaft_d", "margin"]
        cfgs = []
        for scale in (1.0, 0.85, 1.2):
            plate_h = _r2(rng.choice([4.0, 5.0, 6.0, 8.0]) * scale)
            br_t = _r2(rng.choice([4.0, 5.0, 6.0, 8.0]) * scale)
            shaft_d = _r2(rng.uniform(8.0, 18.0) * scale)
            br_h = _r2(shaft_d + rng.uniform(10.0, 24.0) * scale)
            clr = _r2(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0]) * (1.0 if scale == 1.0 else (1.2 if scale < 1 else 0.8)))
            margin = _r2(rng.uniform(4.0, 10.0) * scale)
            min_L = 2.0 * (margin + br_t + clr) + 20.0
            L = _r2(rng.uniform(min_L, min_L + 60.0) * scale)
            min_W = max(2.0 * margin + 15.0, shaft_d + 2.0 * margin + 10.0)
            W = _r2(rng.uniform(min_W, min_W + 40.0) * scale)
            cfgs.append(
                {
                    "L": L,
                    "W": W,
                    "plate_h": plate_h,
                    "br_t": br_t,
                    "br_h": br_h,
                    "clr": clr,
                    "shaft_d": shaft_d,
                    "margin": margin,
                }
            )

        gold = {
            "base_plate": {
                "x_min": "0",
                "x_max": "L",
                "y_min": "0",
                "y_max": "W",
                "z_min": "0",
                "z_max": "plate_h",
            },
            "bracket_l": {
                "x_min": "margin",
                "x_max": "margin + br_t",
                "y_min": "margin",
                "y_max": "W - margin",
                "z_min": "plate_h",
                "z_max": "plate_h + br_h",
            },
            "bracket_r": {
                "x_min": "L - margin - br_t",
                "x_max": "L - margin",
                "y_min": "margin",
                "y_max": "W - margin",
                "z_min": "plate_h",
                "z_max": "plate_h + br_h",
            },
            "pedestal": {
                "x_min": "margin + br_t + clr",
                "x_max": "L - margin - br_t - clr",
                "y_min": "(W - shaft_d) / 2",
                "y_max": "(W + shaft_d) / 2",
                "z_min": "plate_h",
                "z_max": "plate_h + (br_h - shaft_d) / 2",
            },
            "shaft": {
                "x_min": "margin + br_t + clr",
                "x_max": "L - margin - br_t - clr",
                "y_min": "(W - shaft_d) / 2",
                "y_max": "(W + shaft_d) / 2",
                "z_min": "plate_h + (br_h - shaft_d) / 2",
                "z_max": "plate_h + (br_h + shaft_d) / 2",
            },
        }
        outer_envelope = {
            "x_min": "0",
            "x_max": "L",
            "y_min": "0",
            "y_max": "W",
            "z_min": "0",
            "z_max": "plate_h + br_h",
        }
        checks = [
            {"type": "gap", "axis": "x", "a": "bracket_l", "b": "shaft", "target": "clr", "tol": 0.01},
            {"type": "gap", "axis": "x", "a": "shaft", "b": "bracket_r", "target": "clr", "tol": 0.01},
            {"type": "dim", "axis": "y", "part": "shaft", "target": "shaft_d", "tol": 0.01},
            {"type": "dim", "axis": "z", "part": "shaft", "target": "shaft_d", "tol": 0.01},
            {"type": "center", "axis": "y", "part": "shaft", "target": "W / 2", "tol": 0.01},
            {"type": "center", "axis": "z", "part": "shaft", "target": "plate_h + br_h / 2", "tol": 0.01},
            {"type": "support", "part": "shaft", "on": ["pedestal"]},
        ]
        c0 = cfgs[0]
        sig = f"{archetype}:{c0['L']}:{c0['W']}:{c0['plate_h']}:{c0['br_t']}:{c0['br_h']}:{c0['clr']}:{c0['shaft_d']}:{c0['margin']}"
        prompt = (
            f"Design a parametric, clash-free 3D AABB mounting plate + twin bracket + shaft assembly "
            f"using the named slider parameters: {', '.join(params)}.\n"
            f"Example nominal values: L={c0['L']}, W={c0['W']}, plate_h={c0['plate_h']}, br_t={c0['br_t']}, "
            f"br_h={c0['br_h']}, clr={c0['clr']}, shaft_d={c0['shaft_d']}, margin={c0['margin']} (mm).\n"
            f"Outer envelope: X in [0, L], Y in [0, W], Z in [0, plate_h + br_h].\n"
            f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
            f"  1. `base_plate`: [0, L] x [0, W] x [0, plate_h], resting on Z=0.\n"
            f"  2. `bracket_l` & `bracket_r`: thickness `br_t`, height `br_h`, inset by `margin` from "
            f"the X and Y edges of `base_plate`, resting flush on `base_plate`.\n"
            f"  3. `pedestal`: centered in Y with width `shaft_d`, spanning X between the two brackets "
            f"with axial clearance `clr` on each side, resting flush on `base_plate` up to the bottom of `shaft`.\n"
            f"  4. `shaft`: square AABB cross-section `shaft_d` x `shaft_d` in YZ, centered at Y=W/2 and "
            f"Z=plate_h + br_h/2, with axial clearance `clr` to both `bracket_l` and `bracket_r`, "
            f"resting flush on `pedestal`.\n"
            f"Your parametric expressions will be verified across 3 distinct slider settings. "
            f"Output a JSON object inside <answer>...</answer>."
        )
        meta = {
            "tier": "assembly",
            "archetype": archetype,
            "params": params,
            "slider_configs": cfgs,
            "required_parts": list(gold.keys()),
            "ground_parts": ["base_plate"],
            "outer_envelope": outer_envelope,
            "checks": checks,
        }
        return archetype, sig, prompt, gold, meta

    # stepped_riser_stack
    params = ["W", "D", "h1", "h2", "h3", "step_x", "step_y", "clr"]
    cfgs = []
    for scale in (1.0, 0.85, 1.2):
        step_x = _r2(rng.uniform(4.0, 12.0) * scale)
        step_y = _r2(rng.uniform(4.0, 12.0) * scale)
        clr = _r2(rng.uniform(4.0, 14.0) * scale)
        h1 = _r2(rng.uniform(4.0, 12.0) * scale)
        h2 = _r2(rng.uniform(8.0, 24.0) * scale)
        h3 = _r2(rng.uniform(4.0, 12.0) * scale)
        min_W = 2.0 * step_x + clr + 20.0
        W = _r2(rng.uniform(min_W, min_W + 60.0) * scale)
        min_D = 2.0 * step_y + 18.0
        D = _r2(rng.uniform(min_D, min_D + 50.0) * scale)
        cfgs.append(
            {
                "W": W,
                "D": D,
                "h1": h1,
                "h2": h2,
                "h3": h3,
                "step_x": step_x,
                "step_y": step_y,
                "clr": clr,
            }
        )

    gold = {
        "plinth": {
            "x_min": "0",
            "x_max": "W",
            "y_min": "0",
            "y_max": "D",
            "z_min": "0",
            "z_max": "h1",
        },
        "riser_a": {
            "x_min": "step_x",
            "x_max": "(W - clr) / 2",
            "y_min": "step_y",
            "y_max": "D - step_y",
            "z_min": "h1",
            "z_max": "h1 + h2",
        },
        "riser_b": {
            "x_min": "(W + clr) / 2",
            "x_max": "W - step_x",
            "y_min": "step_y",
            "y_max": "D - step_y",
            "z_min": "h1",
            "z_max": "h1 + h2",
        },
        "bridge": {
            "x_min": "step_x",
            "x_max": "W - step_x",
            "y_min": "step_y",
            "y_max": "D - step_y",
            "z_min": "h1 + h2",
            "z_max": "h1 + h2 + h3",
        },
    }
    outer_envelope = {
        "x_min": "0",
        "x_max": "W",
        "y_min": "0",
        "y_max": "D",
        "z_min": "0",
        "z_max": "h1 + h2 + h3",
    }
    checks = [
        {"type": "gap", "axis": "x", "a": "riser_a", "b": "riser_b", "target": "clr", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "plinth", "target": "h1", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "riser_a", "target": "h2", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "riser_b", "target": "h2", "tol": 0.01},
        {"type": "dim", "axis": "z", "part": "bridge", "target": "h3", "tol": 0.01},
        {"type": "support", "part": "bridge", "on": ["riser_a", "riser_b"]},
    ]
    c0 = cfgs[0]
    sig = f"{archetype}:{c0['W']}:{c0['D']}:{c0['h1']}:{c0['h2']}:{c0['h3']}:{c0['step_x']}:{c0['step_y']}:{c0['clr']}"
    prompt = (
        f"Design a parametric, clash-free 3D AABB stepped riser bridge assembly using the "
        f"named slider parameters: {', '.join(params)}.\n"
        f"Example nominal values: W={c0['W']}, D={c0['D']}, h1={c0['h1']}, h2={c0['h2']}, "
        f"h3={c0['h3']}, step_x={c0['step_x']}, step_y={c0['step_y']}, clr={c0['clr']} (mm).\n"
        f"Outer envelope: X in [0, W], Y in [0, D], Z in [0, h1 + h2 + h3].\n"
        f"Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):\n"
        f"  1. `plinth`: [0, W] x [0, D] x [0, h1], resting on Z=0.\n"
        f"  2. `riser_a` & `riser_b`: symmetric left and right risers of height `h2`, inset by "
        f"`step_x` in X and `step_y` in Y, separated by a centered air channel of width `clr` "
        f"along X, both resting flush on `plinth`.\n"
        f"  3. `bridge`: top plate of height `h3` spanning X in [step_x, W - step_x] and "
        f"Y in [step_y, D - step_y], resting flush on top of both `riser_a` and `riser_b`.\n"
        f"Your parametric expressions will be verified across 3 distinct slider settings. "
        f"Output a JSON object inside <answer>...</answer>."
    )
    meta = {
        "tier": "assembly",
        "archetype": archetype,
        "params": params,
        "slider_configs": cfgs,
        "required_parts": list(gold.keys()),
        "ground_parts": ["plinth"],
        "outer_envelope": outer_envelope,
        "checks": checks,
    }
    return archetype, sig, prompt, gold, meta


# =============================================================================
# DATASET GENERATOR & SPLIT OVERLAP ASSERTION
# =============================================================================


def generate_tier(
    tier: str,
    split: str,
    count: int,
    seed_offset: int = 0,
) -> List[CADProblem]:
    """Deterministically generate `count` unique problems for `(tier, split)`."""
    if tier not in TIERS:
        raise ValueError(f"Unknown tier: {tier!r}. Expected one of {TIERS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}. Expected one of {SPLITS}.")

    rng = random.Random(SPLIT_SEEDS[split] + TIER_OFFSETS[tier] + seed_offset)
    problems: List[CADProblem] = []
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
            CADProblem(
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
) -> List[CADProblem]:
    out: List[CADProblem] = []
    for t in tiers:
        out.extend(generate_tier(t, split=split, count=per_tier))
    return out


def assert_no_split_overlap(
    train: Sequence[CADProblem],
    val: Sequence[CADProblem],
    test: Sequence[CADProblem],
) -> None:
    """Assert strictly zero prompt or canonical-signature overlap across train/val/test."""
    splits = {"train": train, "val": val, "test": test}
    prompt_sets = {k: {p.prompt.strip() for p in v} for k, v in splits.items()}
    sig_sets = {k: {p.signature for p in v if p.signature} for k, v in splits.items()}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        p_inter = prompt_sets[a] & prompt_sets[b]
        if p_inter:
            raise AssertionError(f"Prompt overlap between {a} and {b}: {len(p_inter)} items.")
        s_inter = sig_sets[a] & sig_sets[b]
        if s_inter:
            raise AssertionError(f"Signature overlap between {a} and {b}: {len(s_inter)} items.")


# =============================================================================
# <1 ms DETERMINISTIC VERIFIER (BINARY PASS + SMOOTH GRPO REWARD r ∈ [0, 1])
# =============================================================================


def _extract_numeric_prediction(text: str) -> Optional[float]:
    if not text or not isinstance(text, str):
        return None
    m = _ANSWER_TAG_RE.search(text)
    candidate = m.group(1) if m else None
    if candidate is None:
        bm = _BOXED_RE.findall(text)
        if bm:
            candidate = bm[-1]
    if candidate is None:
        candidate = text.strip().splitlines()[-1] if text.strip() else ""
    nums = _FLOAT_RE.findall(candidate)
    if not nums:
        return None
    try:
        val = float(nums[-1])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_json_prediction(text: str) -> Optional[Dict[str, Any]]:
    if not text or not isinstance(text, str):
        return None
    candidates: List[str] = []
    m = _ANSWER_TAG_RE.search(text)
    if m:
        inner = m.group(1).strip()
        fm = _JSON_FENCE_RE.search(inner)
        candidates.append(fm.group(1) if fm else inner)
    fm_all = _JSON_FENCE_RE.findall(text)
    if fm_all:
        candidates.append(fm_all[-1])
    # Fallback: outermost `{ ... }`
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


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
        elif ctype == "support":
            p = chk["part"]
            allowed_sups = set(chk["on"])
            if p in boxes and any(s in allowed_sups for s in supported_by.get(p, [])):
                checks_passed += 1
            else:
                failed_checks.append(f"support:{p}:not_on_{sorted(allowed_sups)}")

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


def verify_problem(problem: CADProblem, prediction: str) -> VerifyResult:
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
        description="Parametric-CAD-Bench generator & <1 ms deterministic verifier."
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
