"""Deterministic dataset & SFT cold-start trace generator for Parametric-CAD-Bench.

Zero private data, zero external dependencies (Python 3.12 stdlib only).
Produces strictly disjoint `train`, `val`, and `test` splits (verified by
`cad_bench.assert_no_split_overlap`) plus clean `<think>...</think><answer>...</answer>`
SFT cold-start traces that invoke `cad_coprocessor` (`<expr> = <exact_result>`)
and immediately accept exact results without self-doubt or recheck loops.

Usage:
    python3 generate_dataset.py --out /mnt/halo/cad_graft/data \\
        --n-train 1200 --n-val 150 --n-test 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from cad_bench import (
    CADProblem,
    TIERS,
    assert_no_split_overlap,
    generate_tier,
    verify_prediction,
)
from cad_coprocessor import eval_parametric_expr, extract_and_eval_expr


def _eval_inline(expr: str) -> Tuple[str, str]:
    """Evaluate `expr` through `cad_coprocessor` exactly as the inline graft sees it."""
    probe = f"{expr} ="
    res = extract_and_eval_expr(probe)
    if res is None:
        raise ValueError(f"cad_coprocessor rejected SFT expression: {expr!r}")
    _, val_str, _ = res
    return f"{expr} = {val_str}", val_str


def _build_stackup_trace(problem: CADProblem) -> Tuple[str, int]:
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

    think = "\n".join(steps)
    return f"<think>\n{think}\n</think>\n<answer>{ans}</answer>", eq_calls


def _build_trig3d_trace(problem: CADProblem) -> Tuple[str, int]:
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

    think = "\n".join(steps)
    return f"<think>\n{think}\n</think>\n<answer>{ans}</answer>", eq_calls


def _build_assembly_trace(problem: CADProblem) -> Tuple[str, int]:
    meta = problem.verifier_meta
    archetype = meta["archetype"]
    c0 = meta["slider_configs"][0]
    gold = problem.gold_answer
    steps: List[str] = []
    eq_calls = 0

    if archetype == "electronics_enclosure":
        steps.append(
            "Define all 7 parts parametrically from (W, D, wall, clr, st_h, pcb_h, comp_h, lid_h):"
        )
        steps.append(
            "- base: [0, W] x [0, D] x [0, wall]; wall_left/wall_right rest on z=wall up to wall+st_h+pcb_h+comp_h."
        )
        steps.append(
            "- standoff_l/standoff_r rest on z=wall with height st_h, supporting pcb at z=[wall+st_h, wall+st_h+pcb_h]."
        )
        steps.append(
            "- lid rests flush on both side walls at z=[wall+st_h+pcb_h+comp_h, wall+st_h+pcb_h+comp_h+lid_h]."
        )
        # Nominal sanity check using inline aabb_gap
        wall, clr = c0["wall"], c0["clr"]
        W = c0["W"]
        pcb_x0 = eval_parametric_expr("wall + clr", c0)
        pcb_x1 = eval_parametric_expr("W - wall - clr", c0)
        assert pcb_x0 is not None and pcb_x1 is not None
        s1, _ = _eval_inline(f"aabb_gap(0, {wall}, {pcb_x0}, {pcb_x1})")
        s2, _ = _eval_inline(f"aabb_gap({pcb_x0}, {pcb_x1}, {W - wall}, {W})")
        eq_calls += 2
        steps.append(f"Nominal X-clearance check: left {s1} mm, right {s2} mm (matches clr={clr}).")

    elif archetype == "bracket_shaft_mount":
        steps.append(
            "Define all 5 parts parametrically from (L, W, plate_h, br_t, br_h, clr, shaft_d, margin):"
        )
        steps.append(
            "- base_plate: [0, L] x [0, W] x [0, plate_h]; bracket_l/bracket_r inset by margin on X/Y, z=[plate_h, plate_h+br_h]."
        )
        steps.append(
            "- shaft centered at Y=W/2, Z=plate_h+br_h/2 with cross-section shaft_d x shaft_d and X in [margin+br_t+clr, L-margin-br_t-clr]."
        )
        steps.append(
            "- pedestal supports shaft flush from z=plate_h to z=plate_h+(br_h-shaft_d)/2."
        )
        br_l_x1 = eval_parametric_expr("margin + br_t", c0)
        sh_x0 = eval_parametric_expr("margin + br_t + clr", c0)
        sh_x1 = eval_parametric_expr("L - margin - br_t - clr", c0)
        assert br_l_x1 is not None and sh_x0 is not None and sh_x1 is not None
        s1, _ = _eval_inline(f"aabb_gap({c0['margin']}, {br_l_x1}, {sh_x0}, {sh_x1})")
        eq_calls += 1
        steps.append(f"Nominal axial shaft-to-bracket clearance: {s1} mm (matches clr={c0['clr']}).")

    else:  # stepped_riser_stack
        steps.append(
            "Define all 4 parts parametrically from (W, D, h1, h2, h3, step_x, step_y, clr):"
        )
        steps.append(
            "- plinth: [0, W] x [0, D] x [0, h1]; riser_a/riser_b span z=[h1, h1+h2] with centered X channel clr."
        )
        steps.append(
            "- bridge rests flush on both risers over [step_x, W-step_x] x [step_y, D-step_y] x [h1+h2, h1+h2+h3]."
        )
        ra_x1 = eval_parametric_expr("(W - clr) / 2", c0)
        rb_x0 = eval_parametric_expr("(W + clr) / 2", c0)
        rb_x1 = eval_parametric_expr("W - step_x", c0)
        assert ra_x1 is not None and rb_x0 is not None and rb_x1 is not None
        s1, _ = _eval_inline(f"aabb_gap({c0['step_x']}, {ra_x1}, {rb_x0}, {rb_x1})")
        eq_calls += 1
        steps.append(f"Nominal center channel width: {s1} mm (matches clr={c0['clr']}).")

    think = "\n".join(steps)
    ans_json = json.dumps(gold, indent=2)
    return f"<think>\n{think}\n</think>\n<answer>\n{ans_json}\n</answer>", eq_calls


def build_sft_trace(problem: CADProblem) -> Tuple[str, int]:
    """Build and verify a concise, co-processor-invoking SFT trace for `problem`."""
    if problem.tier == "stackup":
        trace, eq_calls = _build_stackup_trace(problem)
    elif problem.tier == "trig3d":
        trace, eq_calls = _build_trig3d_trace(problem)
    elif problem.tier == "assembly":
        trace, eq_calls = _build_assembly_trace(problem)
    else:
        raise ValueError(f"Unknown tier: {problem.tier!r}")

    res = verify_prediction(trace, problem.verifier_meta)
    if not res.passed or res.reward < 0.999:
        raise AssertionError(
            f"Generated SFT trace failed verifier for {problem.id} ({problem.subtype}): "
            f"reason={res.reason}, reward={res.reward}, details={res.details}"
        )
    return trace, eq_calls


def _counts_per_tier(total: int) -> Dict[str, int]:
    base = total // len(TIERS)
    rem = total % len(TIERS)
    return {t: base + (1 if i < rem else 0) for i, t in enumerate(TIERS)}


def _generate_split(split: str, total: int) -> List[CADProblem]:
    counts = _counts_per_tier(total)
    out: List[CADProblem] = []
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
                trace, eq_calls = build_sft_trace(prob)
                total_eq_calls += eq_calls
                total_chars += len(trace)
                rec = {
                    "id": prob.id,
                    "tier": prob.tier,
                    "subtype": prob.subtype,
                    "messages": [
                        {"role": "user", "content": prob.prompt},
                        {"role": "assistant", "content": trace},
                    ],
                }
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
        description="Generate disjoint train/val/test Parametric-CAD-Bench splits and SFT cold-start traces."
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
