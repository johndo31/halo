"""Deterministic dataset & SFT cold-start trace generator for Engineering-Geometry-Bench.

Zero private data, zero external dependencies (Python 3.12 stdlib only).
Produces strictly disjoint `train`, `val`, and `test` splits (verified by
`geo_bench.assert_no_split_overlap`, plus zero assembly gold overlap) and SFT cold-start
rows whose assistant turn carries the reasoning in `reasoning_content` and only the
`<answer>...</answer>` in `content`. The model's chat template renders that as
`<think>` + reasoning + `</think>` + answer, i.e. exactly one think block. The reasoning
invokes `calc_coprocessor` inline (`<expr> = <exact_result>`) and accepts the exact
results without self-doubt or recheck loops.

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


def _eval_inline(expr: str) -> Tuple[str, str]:
    """Evaluate `expr` through `calc_coprocessor` exactly as the inline graft sees it."""
    probe = f"{expr} ="
    res = extract_and_eval_expr(probe)
    if res is None:
        raise ValueError(f"calc_coprocessor rejected SFT expression: {expr!r}")
    _, val_str, _ = res
    return f"{expr} = {val_str}", val_str


def _build_stackup_trace(problem: GeoProblem) -> Tuple[str, str, int]:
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
    """One Halo SFT chat row: user prompt, assistant reasoning_content + answer-only content."""
    reasoning, answer, eq_calls = build_sft_trace(problem)
    row = {
        "id": problem.id,
        "tier": problem.tier,
        "subtype": problem.subtype,
        "messages": [
            {"role": "user", "content": problem.prompt},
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
        with p.open("w", encoding="utf-8") as f:
            for prob in probs:
                rec, eq_calls, n_chars = build_sft_row(prob)
                total_eq_calls += eq_calls
                total_chars += n_chars
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        split_files[name] = p
        sft_stats[name] = {
            "rows": len(probs),
            "verified_pass_rate": 1.0,
            "total_coprocessor_eq_calls": total_eq_calls,
            "mean_coprocessor_eq_calls": round(total_eq_calls / max(1, len(probs)), 3),
            "mean_assistant_chars": round(total_chars / max(1, len(probs)), 1),
        }

    manifest = {
        "counts": {"train": len(train_probs), "val": len(val_probs), "test": len(test_probs)},
        "zero_overlap_verified": True,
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
