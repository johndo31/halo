"""Deterministic dataset & SFT cold-start trace generator for Engineering-Geometry-Bench.

Zero private data, zero external dependencies (Python 3.12 stdlib only).
Produces strictly disjoint `train`, `val`, and `test` splits (verified by
`geo_bench.assert_no_split_overlap`, plus zero assembly gold overlap) and SFT cold-start
rows whose assistant turn carries the reasoning in `reasoning_content` and only the
`<answer>...</answer>` in `content`. The model's chat template renders that as
`<think>` + reasoning + `</think>` + answer, i.e. exactly one think block. The reasoning
invokes `calc_coprocessor` inline (`<expr> = <exact_result>`) and accepts the exact
results without self-doubt or recheck loops. The SFT user prompt is re-worded per problem by
`train_phrasing.training_prompt` (about 30% keep the geo_bench wording); the benchmark split files
and the test split keep the geo_bench prompts unchanged.

Usage (from the repository root):
    python3 projects/inline_calc/generate_dataset.py --out data/inline_calc \\
        --n-train 1200 --n-val 150 --n-test 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from geo_bench import (
    GeoProblem,
    TIERS,
    _fmt_num,
    assert_no_split_overlap,
    generate_tier,
    verify_prediction,
)
from calc_coprocessor import eval_parametric_expr, extract_and_eval_expr
from train_phrasing import phrasing_sha, training_prompt


def _eval_inline(expr: str) -> Tuple[str, str]:
    """Evaluate `expr` through `calc_coprocessor` exactly as the inline graft sees it."""
    probe = f"{expr} ="
    res = extract_and_eval_expr(probe)
    if res is None:
        raise ValueError(f"calc_coprocessor rejected SFT expression: {expr!r}")
    _, val_str, _ = res
    return f"{expr} = {val_str}", val_str


def _v(x: float) -> str:
    """A 2-decimal input as written in the prompt, parenthesized when negative so it can follow an operator."""
    s = f"{x:.2f}"
    return f"({s})" if x < 0 else s


def _w(result: str) -> str:
    """A calculator result reused in a later expression, parenthesized when negative."""
    return f"({result})" if result.startswith("-") else result


def _sum_expr(terms: Sequence[str]) -> str:
    return " + ".join(terms)


class _Chain:
    """Collects `Label: expr = result` lines; each result is the calculator's formatted value, reused verbatim."""

    def __init__(self) -> None:
        self.steps: List[str] = []
        self.calls = 0

    def calc(self, label: str, expr: str, unit: str = " mm") -> str:
        line, val = _eval_inline(expr)
        self.calls += 1
        self.steps.append(f"{label}: {line}{unit}.")
        return val

    def done(self, ans: str) -> Tuple[str, str, int]:
        return "\n".join(self.steps), f"<answer>{ans}</answer>", self.calls


def _trace_axial_stack(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    parts = inp["parts"]
    nom_terms = [f"{p['qty']} * {_v(p['nom'])}" if p["qty"] > 1 else _v(p["nom"]) for p in parts]
    nom_sum = ch.calc("Nominal part stack", _sum_expr(nom_terms))
    h, t_h = _v(inp["h"]), _v(inp["t_h"])
    if variant == "nominal":
        return ch.done(ch.calc("Nominal end play", f"{h} - {nom_sum}"))
    if variant in ("min_worst", "max_worst"):
        tol_terms = [f"{p['qty']} * {_v(p['tol'])}" if p["qty"] > 1 else _v(p["tol"]) for p in parts]
        tol_sum = ch.calc("Part tolerances, worst case", _sum_expr(tol_terms))
        if variant == "min_worst":
            ans = ch.calc("Minimum end play (shortest bore, longest parts)", f"({h} - {t_h}) - ({nom_sum} + {tol_sum})")
        else:
            ans = ch.calc("Maximum end play (longest bore, shortest parts)", f"({h} + {t_h}) - ({nom_sum} - {tol_sum})")
        return ch.done(ans)
    sq_terms = [f"{t_h}^2"] + [f"{p['qty']} * {_v(p['tol'])}^2" if p["qty"] > 1 else f"{_v(p['tol'])}^2" for p in parts]
    sq = ch.calc("Sum of squared tolerances", _sum_expr(sq_terms), unit=" mm^2")
    rss = ch.calc("RSS tolerance", f"sqrt({sq})")
    gap = ch.calc("Nominal end play", f"{h} - {nom_sum}")
    return ch.done(ch.calc("Statistical minimum end play", f"{gap} - {rss}"))


def _trace_chain_dimension(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    segs, tols, general = inp["segs"], inp["tols"], inp["general"]
    if variant == "min_edge":
        lo, hi, what = 0, len(segs), f"Left edge to hole {len(segs)}"
    else:
        lo, hi, what = inp["i"], inp["j"], f"Hole {inp['i']} to hole {inp['j']}"
    span = ch.calc(f"{what}, nominal (chain dimensions {lo + 1} to {hi})", _sum_expr([_v(s) for s in segs[lo:hi]]))
    if variant == "nominal_between":
        return ch.done(span)
    n_seg = hi - lo
    tol_expr = f"{n_seg} * {_v(tols[0])}" if general else _sum_expr([_v(t) for t in tols[lo:hi]])
    span_tol = ch.calc(f"Tolerance of those {n_seg} chain dimensions, worst case", tol_expr)
    if variant == "max_between":
        return ch.done(ch.calc("Maximum distance", f"{span} + {span_tol}"))
    if variant == "min_between":
        return ch.done(ch.calc("Minimum distance", f"{span} - {span_tol}"))
    if variant == "min_edge":
        return ch.done(ch.calc(
            "Minimum edge distance (shortest strip)", f"({_v(inp['length'])} - {_v(inp['t_len'])}) - ({span} + {span_tol})"
        ))
    return ch.done(ch.calc(
        "Minimum web (closest centers, largest holes)", f"({span} - {span_tol}) - ({_v(inp['d'])} + {_v(inp['t_d'])})"
    ))


def _trace_hole_groups(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    length, xb1, b0 = _v(inp["length"]), _v(inp["xb1"]), _v(inp["b0"])
    n_a, n_b = inp["n_a"], inp["n_b"]

    def a_pos(i: int) -> str:
        if i == 1:
            return _v(inp["a0"])
        return ch.calc(f"Hole A{i} X", f"{_v(inp['a0'])} + {i - 1} * {_v(inp['p_a'])}")

    def b_pitch() -> str:
        return ch.calc(f"Group B pitch over {n_b - 1} intervals", f"({length} - {b0} - {xb1}) / {n_b - 1}")

    def b_pos(k: int, pitch: str) -> str:
        return ch.calc(f"Hole B{k} X", f"{xb1} + {k - 1} * {pitch}")

    if variant == "ab_web":
        xa = a_pos(n_a)
        return ch.done(ch.calc(f"Web A{n_a} to B1", f"{xb1} - {xa} - {_v(inp['d_a'])} / 2 - {_v(inp['d_b'])} / 2"))
    if variant == "b_kth_from_right":
        k = inp["k"]
        xk = b_pos(k, b_pitch())
        return ch.done(ch.calc(f"Hole B{k} to right end", f"{length} - {xk}"))
    if variant == "a_to_b":
        i, k = inp["i"], inp["k"]
        xa = a_pos(i)
        xk = b_pos(k, b_pitch())
        return ch.done(ch.calc(f"A{i} to B{k}", f"{xk} - {xa}"))
    pitch = b_pitch()
    return ch.done(ch.calc("Web between adjacent B holes", f"{pitch} - {_v(inp['d_b'])}"))


def _trace_rotated_part_clearance(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    if variant == "pocket_min_clearance":
        ln, wd, th = _v(inp["l"]), _v(inp["w"]), _v(inp["theta"])
        cx, cy, pw, ph = _v(inp["cx"]), _v(inp["cy"]), _v(inp["pw"]), _v(inp["ph"])
        ex = ch.calc("Rotated X extent", f"rot_extent({ln}, {wd}, {th})")
        ey = ch.calc("Rotated Y extent", f"rot_extent({wd}, {ln}, {th})")
        left = ch.calc("Left wall clearance", f"{cx} - {ex} / 2")
        right = ch.calc("Right wall clearance", f"{pw} - {cx} - {ex} / 2")
        bottom = ch.calc("Bottom wall clearance", f"{cy} - {ey} / 2")
        top = ch.calc("Top wall clearance", f"{ph} - {cy} - {ey} / 2")
        return ch.done(ch.calc("Smallest clearance", f"min({_w(left)}, {_w(right)}, {_w(bottom)}, {_w(top)})"))
    ex1 = ch.calc("Component 1 X extent", f"rot_extent({_v(inp['l1'])}, {_v(inp['w1'])}, {_v(inp['t1'])})")
    ex2 = ch.calc("Component 2 X extent", f"rot_extent({_v(inp['l2'])}, {_v(inp['w2'])}, {_v(inp['t2'])})")
    right1 = ch.calc("Component 1 right side", f"{_v(inp['c1'])} + {ex1} / 2")
    left2 = ch.calc("Component 2 left side", f"{_v(inp['c2'])} - {ex2} / 2")
    return ch.done(ch.calc("Gap", f"{_w(left2)} - {_w(right1)}"))


def _hole_angle(ch: _Chain, label: str, a0: float, k: int, n: int) -> str:
    if k == 1:
        return _v(a0)
    return ch.calc(f"{label} angle", f"{_v(a0)} + {k - 1} * 360 / {n}", unit=" deg")


def _trace_bolt_circle_chain(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    cx, cy = _v(inp["cx"]), _v(inp["cy"])
    if variant == "two_circle_ligament":
        i, j = inp["i"], inp["j"]
        ai = _hole_angle(ch, f"Inner hole {i}", inp["a1"], i, inp["n1"])
        aj = _hole_angle(ch, f"Outer hole {j}", inp["a2"], j, inp["n2"])
        r1, r2 = f"{_v(inp['bcd1'])} / 2", f"{_v(inp['bcd2'])} / 2"
        dist = ch.calc(
            "Center distance (law of cosines)",
            f"sqrt(({r1})^2 + ({r2})^2 - 2 * ({r1}) * ({r2}) * cosd({aj} - {ai}))",
        )
        return ch.done(ch.calc("Ligament", f"{dist} - {_v(inp['d1'])} / 2 - {_v(inp['d2'])} / 2"))
    k = inp["k"]
    ak = _hole_angle(ch, f"Hole {k}", inp["a0"], k, inp["n"])
    r = f"{_v(inp['bcd'])} / 2"
    xk = _w(ch.calc(f"Hole {k} X", f"{cx} + {r} * cosd({ak})"))  # reused after a minus sign
    yk = _w(ch.calc(f"Hole {k} Y", f"{cy} + {r} * sind({ak})"))
    if variant == "hole_to_dowel":
        dist = ch.calc("Center distance to dowel", f"sqrt(({xk} - {_v(inp['px'])})^2 + ({yk} - {_v(inp['py'])})^2)")
        return ch.done(ch.calc("Ligament", f"{dist} - {_v(inp['d'])} / 2 - {_v(inp['dp'])} / 2"))
    near = ch.calc(
        "Nearest plate edge distance",
        f"min({xk} - {_v(inp['x0'])}, {_v(inp['x1'])} - {xk}, {yk} - {_v(inp['y0'])}, {_v(inp['y1'])} - {yk})",
    )
    return ch.done(ch.calc("Edge material", f"{near} - {_v(inp['d'])} / 2"))


def _trace_planar_linkage(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    links, rel = inp["links"], inp["angles"]
    n = len(links)
    x, y = _v(inp["bx"]), _v(inp["by"])
    ang = _v(rel[0])
    last = 1 if variant == "joint_clearance" else n - 1  # stop at the point the question is about (end of link 2)
    for m in range(last + 1):
        if m > 0:
            ang = ch.calc(f"Link {m + 1} absolute angle", f"{_w(ang)} + {_v(rel[m])}", unit=" deg")
        name = "Tool point" if m == n - 1 else f"Joint {m + 2}"
        x = ch.calc(f"{name} X", f"{_w(x)} + {_v(links[m])} * cosd({_w(ang)})")
        y = ch.calc(f"{name} Y", f"{_w(y)} + {_v(links[m])} * sind({_w(ang)})")
    if variant == "tip_coord":
        return ch.done(x if inp["axis"] == "X" else y)
    if variant == "tip_to_target":
        return ch.done(ch.calc("Distance to fixture point", f"sqrt(({x} - {_v(inp['tx'])})^2 + ({y} - {_v(inp['ty'])})^2)"))
    dist = ch.calc("Housing center to post center", f"sqrt(({x} - {_v(inp['ox'])})^2 + ({y} - {_v(inp['oy'])})^2)")
    return ch.done(ch.calc("Clearance", f"{dist} - {_v(inp['r_obs'])} - {_v(inp['rj'])}"))


def _trace_rotated_3d_distance(variant: str, inp: Mapping[str, Any]) -> Tuple[str, str, int]:
    ch = _Chain()
    th = _v(inp["theta"])
    x, y, z = _v(inp["x"]), _v(inp["y"]), _v(inp["z"])
    if variant == "about_z":
        ax, ay = _v(inp["ax"]), _v(inp["ay"])
        u = _w(ch.calc("Offset from axis, X", f"{x} - {ax}"))
        v = _w(ch.calc("Offset from axis, Y", f"{y} - {ay}"))
        px = ch.calc("Rotated X", f"{ax} + {u} * cosd({th}) - {v} * sind({th})")
        py = ch.calc("Rotated Y", f"{ay} + {u} * sind({th}) + {v} * cosd({th})")
        pz = z
    else:
        ay, az = _v(inp["ay"]), _v(inp["az"])
        v = _w(ch.calc("Offset from hinge, Y", f"{y} - {ay}"))
        w = _w(ch.calc("Offset from hinge, Z", f"{z} - {az}"))
        px = x
        py = ch.calc("Rotated Y", f"{ay} + {v} * cosd({th}) - {w} * sind({th})")
        pz = ch.calc("Rotated Z", f"{az} + {v} * sind({th}) + {w} * cosd({th})")
    dist = ch.calc(
        "Center distance",
        f"sqrt(({px} - {_v(inp['qx'])})^2 + ({py} - {_v(inp['qy'])})^2 + ({pz} - {_v(inp['qz'])})^2)",
    )
    return ch.done(ch.calc("Clearance", f"{dist} - {_v(inp['r1'])} - {_v(inp['r2'])}"))


# Long-chain subtypes build their traces from `verifier_meta["inputs"]`; the older subtypes parse the signature.
CHAIN_TRACE_BUILDERS = {
    "axial_stack": _trace_axial_stack,
    "chain_dimension": _trace_chain_dimension,
    "hole_groups": _trace_hole_groups,
    "rotated_part_clearance": _trace_rotated_part_clearance,
    "bolt_circle_chain": _trace_bolt_circle_chain,
    "planar_linkage": _trace_planar_linkage,
    "rotated_3d_distance": _trace_rotated_3d_distance,
}


def _build_chain_trace(problem: GeoProblem) -> Tuple[str, str, int]:
    meta = problem.verifier_meta
    return CHAIN_TRACE_BUILDERS[problem.subtype](meta["variant"], meta["inputs"])


def _build_stackup_trace(problem: GeoProblem) -> Tuple[str, str, int]:
    if problem.subtype in CHAIN_TRACE_BUILDERS:
        return _build_chain_trace(problem)
    parts = problem.signature.split(":")
    subtype = parts[0]
    steps: List[str] = []
    eq_calls = 0

    if subtype == "enclosure_wall_clearance":
        variant = parts[1]
        if variant == "pcb_width":
            outer_w, t_w, clr = parts[2], parts[3], parts[4]
            s1, ans = _eval_inline(f"{outer_w} - 2 * {t_w} - 2 * {clr}")
            eq_calls += 1
            steps.append(f"Subtract both side walls and both clearances from outer width: {s1} mm.")
        elif variant == "outer_width":
            pcb_w, t_w, clr, flange = parts[2], parts[3], parts[4], parts[5]
            s1, ans = _eval_inline(f"{pcb_w} + 2 * {clr} + 2 * {t_w} + 2 * {flange}")
            eq_calls += 1
            steps.append(f"Sum PCB width with symmetric clearances, walls, and flanges: {s1} mm.")
        else:  # centered_x0
            outer_w, t_w, pcb_w = parts[2], parts[3], parts[4]
            s1, inner_w = _eval_inline(f"{outer_w} - 2 * {t_w}")
            s2, ans = _eval_inline(f"{t_w} + ({inner_w} - {pcb_w}) / 2")
            eq_calls += 2
            steps.append(f"Inner cavity width: {s1} mm.")
            steps.append(f"Centered PCB left edge X: {s2} mm.")

    elif subtype == "z_height_stackup":
        variant = parts[1]
        if variant == "total_outer":
            t_bot, h_st, t_pcb, h_comp, c_top, t_lid = parts[2:8]
            s1, ans = _eval_inline(f"{t_bot} + {h_st} + {t_pcb} + {h_comp} + {c_top} + {t_lid}")
            eq_calls += 1
            steps.append(f"Sum the vertical Z stack-up from base to lid: {s1} mm.")
        else:  # remaining_clearance
            h_outer, t_bot, h_st, t_pcb, h_comp, t_lid = parts[2:8]
            s1, used = _eval_inline(f"{t_bot} + {h_st} + {t_pcb} + {h_comp} + {t_lid}")
            s2, ans = _eval_inline(f"{h_outer} - {used}")
            eq_calls += 2
            steps.append(f"Total occupied Z height: {s1} mm.")
            steps.append(f"Remaining top clearance: {s2} mm.")

    elif subtype == "bolt_hole_pattern":
        variant = parts[1]
        length, m, n_holes = parts[2], parts[3], int(parts[4])
        gaps = n_holes - 1
        s1, pitch = _eval_inline(f"({length} - 2 * {m}) / {gaps}")
        eq_calls += 1
        steps.append(f"Center-to-center pitch across {gaps} intervals: {s1} mm.")
        if variant == "pitch":
            ans = pitch
        elif variant == "web":
            d = parts[5]
            s2, ans = _eval_inline(f"{pitch} - {d}")
            eq_calls += 1
            steps.append(f"Edge-to-edge web thickness: {s2} mm.")
        else:  # kth_x
            k = int(parts[5])
            s2, ans = _eval_inline(f"{m} + {k - 1} * {pitch}")
            eq_calls += 1
            steps.append(f"X-coordinate of hole {k}: {s2} mm.")

    else:  # tolerance_worst_case
        variant = parts[1]
        slot_nom, ts, a, ta, b, tb, c, tc = parts[2:10]
        if variant == "min_clearance":
            s1, slot_min = _eval_inline(f"{slot_nom} - {ts}")
            s2, blocks_max = _eval_inline(f"({a} + {ta}) + ({b} + {tb}) + ({c} + {tc})")
            s3, ans = _eval_inline(f"{slot_min} - {blocks_max}")
            eq_calls += 3
            steps.append(f"Minimum slot width: {s1} mm.")
            steps.append(f"Maximum total block width: {s2} mm.")
            steps.append(f"Worst-case minimum clearance: {s3} mm.")
        else:
            s1, slot_max = _eval_inline(f"{slot_nom} + {ts}")
            s2, blocks_min = _eval_inline(f"({a} - {ta}) + ({b} - {tb}) + ({c} - {tc})")
            s3, ans = _eval_inline(f"{slot_max} - {blocks_min}")
            eq_calls += 3
            steps.append(f"Maximum slot width: {s1} mm.")
            steps.append(f"Minimum total block width: {s2} mm.")
            steps.append(f"Worst-case maximum clearance: {s3} mm.")

    return "\n".join(steps), f"<answer>{ans}</answer>", eq_calls


def _build_trig3d_trace(problem: GeoProblem) -> Tuple[str, str, int]:
    if problem.subtype in CHAIN_TRACE_BUILDERS:
        return _build_chain_trace(problem)
    parts = problem.signature.split(":")
    subtype = parts[0]
    steps: List[str] = []
    eq_calls = 0

    if subtype == "rotated_box_extent":
        axis, L, W, theta, clr = parts[1:6]
        if axis == "X":
            s1, ext = _eval_inline(f"rot_extent({L}, {W}, {theta})")
            steps.append(f"Rotated module global X extent: {s1} mm.")
        else:
            s1, ext = _eval_inline(f"rot_extent({W}, {L}, {theta})")
            steps.append(f"Rotated module global Y extent: {s1} mm.")
        eq_calls += 1
        if float(clr) == 0.0:
            ans = ext
        else:
            s2, ans = _eval_inline(f"{ext} + 2 * {clr}")
            eq_calls += 1
            steps.append(f"Add clearance on both ends: {s2} mm.")

    elif subtype == "space_diagonal_3d":
        x1, y1, z1, x2, y2, z2, offset = parts[1:8]
        s1, dx = _eval_inline(f"{x2} - ({x1})")
        s2, dy = _eval_inline(f"{y2} - ({y1})")
        s3, dz = _eval_inline(f"{z2} - ({z1})")
        s4, dist = _eval_inline(f"sqrt({dx}^2 + {dy}^2 + {dz}^2)")
        eq_calls += 4
        steps.append(f"Coordinate deltas: dx = {s1} mm, dy = {s2} mm, dz = {s3} mm.")
        steps.append(f"Center-to-center 3D distance: {s4} mm.")
        if float(offset) == 0.0:
            ans = dist
        else:
            s5, ans = _eval_inline(f"{dist} - 2 * {offset}")
            eq_calls += 1
            steps.append(f"Subtract both socket offsets: {s5} mm.")

    elif subtype == "angled_bracket":
        target, x0, z0, arm_L, theta, thick = parts[1:7]
        if target == "tip_z":
            s1, ans = _eval_inline(f"{z0} + {arm_L} * sind({theta}) + {thick} * cosd({theta})")
            eq_calls += 1
            steps.append(f"Upper tip corner Z-height: {s1} mm.")
        else:
            s1, ans = _eval_inline(f"{x0} + {arm_L} * cosd({theta}) - {thick} * sind({theta})")
            eq_calls += 1
            steps.append(f"Upper tip corner X-coordinate: {s1} mm.")

    else:  # kinematic_2link_arm
        mode = parts[1]
        if mode == "fk_dist":
            L1, L2, th1, th2 = parts[2:6]
            s1, th12 = _eval_inline(f"{th1} + {th2}")
            s2, ex = _eval_inline(f"{L1} * cosd({th1}) + {L2} * cosd({th12})")
            s3, ey = _eval_inline(f"{L1} * sind({th1}) + {L2} * sind({th12})")
            s4, ans = _eval_inline(f"sqrt(({ex})^2 + ({ey})^2)")
            eq_calls += 4
            steps.append(f"Link 2 absolute angle: {s1} deg.")
            steps.append(f"End-effector coordinates: x = {s2} mm, y = {s3} mm.")
            steps.append(f"Distance from origin: {s4} mm.")
        else:  # ik_elbow
            L1, L2, tx, ty = parts[2:6]
            s1, cos_th2 = _eval_inline(
                f"(({tx})^2 + ({ty})^2 - ({L1})^2 - ({L2})^2) / (2 * {L1} * {L2})"
            )
            s2, ans = _eval_inline(f"acosd({cos_th2})")
            eq_calls += 2
            steps.append(f"Cosine of elbow angle: {s1}.")
            steps.append(f"Elbow-down angle theta2: {s2} deg.")

    return "\n".join(steps), f"<answer>{ans}</answer>", eq_calls


_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _nominal(expr: str, cfg: Mapping[str, float]) -> str:
    """Substitute nominal slider values into a parametric expression (for an inline coprocessor check)."""
    return _IDENT_RE.sub(lambda m: _fmt_num(cfg[m.group(0)], 4) if m.group(0) in cfg else m.group(0), expr)


def _num(expr: str, cfg: Mapping[str, float]) -> str:
    val = eval_parametric_expr(expr, cfg)
    if val is None:
        raise ValueError(f"Cannot evaluate {expr!r} at nominal values")
    return _fmt_num(val, 6)


def _gap_line(gold: Mapping[str, Mapping[str, str]], a: str, b: str, axis: str, cfg: Mapping[str, float]) -> str:
    a0, a1 = _num(gold[a][f"{axis}_min"], cfg), _num(gold[a][f"{axis}_max"], cfg)
    b0, b1 = _num(gold[b][f"{axis}_min"], cfg), _num(gold[b][f"{axis}_max"], cfg)
    line, _ = _eval_inline(f"aabb_gap({a0}, {a1}, {b0}, {b1})")
    return line


def _build_assembly_trace(problem: GeoProblem) -> Tuple[str, str, int]:
    meta = problem.verifier_meta
    gold = problem.gold_answer
    c0 = meta["slider_configs"][0]
    st = meta["structure"]
    axis = st["axis"]
    ax = axis.upper()
    steps: List[str] = []
    eq_calls = 0

    if problem.subtype == "column_bridge":
        n = st["n"]
        cw = next(c["target"] for c in meta["checks"] if c["type"] == "dim" and c["part"] == "col_1" and c["axis"] == axis)
        steps.append(f"Stack: plinth on Z=0, {n} columns on the plinth ordered along {ax}, bridge on the columns.")
        s1, cw_val = _eval_inline(_nominal(cw, c0))
        eq_calls += 1
        steps.append(f"Column {ax}-width cw = {cw}. At the nominal values: {s1} mm, positive, so the layout fits.")
        steps.append(
            f"Column i spans {ax} from step + (i - 1) * (cw + clr) to step + i * cw + (i - 1) * clr; "
            f"col_{n} ends at the far inset."
        )
        steps.append(f"Nominal channel col_1 to col_2: {_gap_line(gold, 'col_1', 'col_2', axis, c0)} mm, equal to clr.")
        eq_calls += 1
        s2, _ = _eval_inline(_nominal("h1 + h2 + h3", c0))
        eq_calls += 1
        steps.append(f"Z: plinth [0, h1], columns [h1, h1 + h2], bridge [h1 + h2, h1 + h2 + h3]; nominal top {s2} mm.")
        steps.append(f"Bridge {ax} span: {gold['bridge'][axis + '_min']} to {gold['bridge'][axis + '_max']}.")
    elif problem.subtype == "enclosure_rails":
        n = st["n"]
        wa = next(p for p in gold if p.startswith("wall_"))
        steps.append(
            f"Stack: base, two side walls across {ax}, {n} standoff rails on the base, pcb on the rails, lid on the walls."
        )
        s1, _ = _eval_inline(_nominal(gold["pcb"][f"{axis}_max"] + " - (" + gold["pcb"][f"{axis}_min"] + ")", c0))
        eq_calls += 1
        steps.append(f"PCB {ax}-width at the nominal values: {s1} mm.")
        if n > 2:
            pitch_expr = (
                f"({gold['standoff_2'][axis + '_min']}) - ({gold['standoff_1'][axis + '_min']})"
            )
            s2, _ = _eval_inline(_nominal(pitch_expr, c0))
            eq_calls += 1
            steps.append(f"Rail pitch (even spacing, first and last flush with the PCB edges): {s2} mm.")
        steps.append(f"Nominal PCB clearance to {wa}: {_gap_line(gold, wa, 'pcb', axis, c0)} mm, equal to clr.")
        eq_calls += 1
        s3, _ = _eval_inline(_nominal("wall + st_h + pcb_h + comp_h + lid_h", c0))
        eq_calls += 1
        steps.append(f"Z: base [0, wall], rails up to wall + st_h, pcb above, lid at wall + st_h + pcb_h + comp_h; nominal top {s3} mm.")
    else:  # shaft_mount
        k = st["k"]
        shafts = ["shaft"] if k == 1 else [f"shaft_{j}" for j in range(1, k + 1)]
        ba = next(p for p in gold if p.startswith("bracket_"))
        steps.append(f"Stack: base plate, two brackets across {ax}, {k} pedestal(s) on the plate, a shaft on each pedestal.")
        sh = shafts[0]
        s1, _ = _eval_inline(_nominal(f"{gold[sh][axis + '_max']} - ({gold[sh][axis + '_min']})", c0))
        eq_calls += 1
        steps.append(f"Shaft {ax}-length between the brackets at the nominal values: {s1} mm.")
        steps.append(f"Nominal axial clearance {ba} to {sh}: {_gap_line(gold, ba, sh, axis, c0)} mm, equal to clr.")
        eq_calls += 1
        s2, _ = _eval_inline(_nominal("plate_h + (br_h - shaft_d) / 2", c0))
        eq_calls += 1
        steps.append(f"Pedestal top = shaft bottom = plate_h + (br_h - shaft_d) / 2; nominal {s2} mm.")

    steps.append("All parts are defined; writing the parametric JSON.")
    ans_json = json.dumps(gold, indent=2)
    return "\n".join(steps), f"<answer>\n{ans_json}\n</answer>", eq_calls


def build_sft_trace(problem: GeoProblem) -> Tuple[str, str, int]:
    """Build and verify a concise, coprocessor-invoking SFT trace for `problem`.

    Returns `(reasoning, answer_content, eq_calls)`. The reasoning goes into the assistant
    message's `reasoning_content`, the answer into `content`.
    """
    if problem.tier == "stackup":
        reasoning, answer, eq_calls = _build_stackup_trace(problem)
    elif problem.tier == "trig3d":
        reasoning, answer, eq_calls = _build_trig3d_trace(problem)
    elif problem.tier == "assembly":
        reasoning, answer, eq_calls = _build_assembly_trace(problem)
    else:
        raise ValueError(f"Unknown tier: {problem.tier!r}")

    full = render_completion_text(reasoning, answer)
    res = verify_prediction(full, problem.verifier_meta)
    if not res.passed or res.reward < 0.999:
        raise AssertionError(
            f"Generated SFT trace failed verifier for {problem.id} ({problem.subtype}): "
            f"reason={res.reason}, reward={res.reward}, details={res.details}"
        )
    return reasoning, answer, eq_calls


def sft_reasoning_text(reasoning: str) -> str:
    """The exact `reasoning_content` string stored for a trace (newline-delimited inside the block)."""
    return f"\n{reasoning}\n"


def sft_content_text(answer: str) -> str:
    """The exact `content` string stored for a trace (the answer only)."""
    return f"\n{answer}"


def render_completion_text(reasoning: str, answer: str) -> str:
    """What the model emits after the generation prompt: `<think>` + reasoning + `</think>` + answer."""
    return f"<think>{sft_reasoning_text(reasoning)}</think>{sft_content_text(answer)}"


def build_sft_row(problem: GeoProblem) -> Tuple[Dict[str, Any], int, int]:
    """One Halo SFT chat row (train or val problem): the user prompt in its training phrasing
    (`train_phrasing.training_prompt`), assistant reasoning_content + answer-only content. The trace does not
    depend on the wording."""
    reasoning, answer, eq_calls = build_sft_trace(problem)
    style, prompt = training_prompt(problem)
    row = {
        "id": problem.id,
        "tier": problem.tier,
        "subtype": problem.subtype,
        "prompt_style": style,
        "messages": [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "reasoning_content": sft_reasoning_text(reasoning),
                "content": sft_content_text(answer),
            },
        ],
    }
    return row, eq_calls, len(reasoning) + len(answer)


def _counts_per_tier(total: int) -> Dict[str, int]:
    base = total // len(TIERS)
    rem = total % len(TIERS)
    return {t: base + (1 if i < rem else 0) for i, t in enumerate(TIERS)}


def _generate_split(split: str, total: int) -> List[GeoProblem]:
    counts = _counts_per_tier(total)
    out: List[GeoProblem] = []
    for t in TIERS:
        if counts[t] > 0:
            out.extend(generate_tier(t, split=split, count=counts[t]))
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_all(
    out_dir: Path,
    n_train: int = 1200,
    n_val: int = 150,
    n_test: int = 150,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    train_probs = _generate_split("train", n_train)
    val_probs = _generate_split("val", n_val)
    test_probs = _generate_split("test", n_test)

    assert_no_split_overlap(train_probs, val_probs, test_probs)

    # Write benchmark JSONL splits (with verifier_meta for eval & GRPO)
    split_files: Dict[str, Path] = {}
    for name, probs in (("train", train_probs), ("val", val_probs), ("test", test_probs)):
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for prob in probs:
                f.write(json.dumps(prob.to_halo_record(), ensure_ascii=False) + "\n")
        split_files[name] = p

    # Write Halo SFT cold-start JSONL (train & val only — never test!)
    sft_stats: Dict[str, Dict[str, Any]] = {}
    for name, probs in (("sft_train", train_probs), ("sft_val", val_probs)):
        p = out_dir / f"{name}.jsonl"
        total_eq_calls = 0
        total_chars = 0
        styles: Dict[str, int] = {}
        with p.open("w", encoding="utf-8") as f:
            for prob in probs:
                rec, eq_calls, n_chars = build_sft_row(prob)
                total_eq_calls += eq_calls
                total_chars += n_chars
                styles[rec["prompt_style"]] = styles.get(rec["prompt_style"], 0) + 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        split_files[name] = p
        sft_stats[name] = {
            "rows": len(probs),
            "verified_pass_rate": 1.0,
            "total_coprocessor_eq_calls": total_eq_calls,
            "mean_coprocessor_eq_calls": round(total_eq_calls / max(1, len(probs)), 3),
            "mean_assistant_chars": round(total_chars / max(1, len(probs)), 1),
            "prompt_styles": dict(sorted(styles.items())),
        }

    manifest = {
        "counts": {"train": len(train_probs), "val": len(val_probs), "test": len(test_probs)},
        "zero_overlap_verified": True,
        "prompt_phrasing_sha": phrasing_sha(),
        "sft_stats": sft_stats,
        "files": {k: {"path": str(v), "sha256": _sha256_file(v)} for k, v in split_files.items()},
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate disjoint train/val/test Engineering-Geometry-Bench splits and SFT cold-start traces."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--n-train", type=int, default=1200, help="Total training problems (split across 3 tiers).")
    parser.add_argument("--n-val", type=int, default=150, help="Total validation problems.")
    parser.add_argument("--n-test", type=int, default=150, help="Total held-out test problems.")
    args = parser.parse_args(argv)

    manifest = generate_all(
        out_dir=args.out,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
