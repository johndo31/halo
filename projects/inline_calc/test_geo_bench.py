"""Comprehensive CPU unit test suite for Engineering-Geometry-Bench & calc_coprocessor.py.

Run with (from projects/inline_calc):
    python3 test_geo_bench.py
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import geo_bench
import calc_coprocessor


def _eval_hardcoded_config0(gold: Dict[str, Dict[str, str]], cfg0: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Evaluate parametric gold expressions numerically at config 0 only (non-parametric cheat)."""
    out: Dict[str, Dict[str, float]] = {}
    for part, box in gold.items():
        out[part] = {}
        for k, expr in box.items():
            val = calc_coprocessor.eval_parametric_expr(expr, cfg0)
            assert val is not None
            out[part][k] = round(val, 6)
    return out


class TestGeoBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_problems = geo_bench.generate_benchmark(split="test", per_tier=100)
        assert len(cls.test_problems) == 300

    def test_01_gold_solutions_300_of_300(self) -> None:
        """All 300/300 gold solutions (100 per tier) must pass with exact reward 1.0."""
        latencies: List[float] = []
        tier_latencies: Dict[str, List[float]] = {t: [] for t in geo_bench.TIERS}
        passed_count = 0

        for prob in self.test_problems:
            res = geo_bench.verify_problem(prob, prob.reference_solution)
            self.assertTrue(
                res.passed,
                f"Gold failed for {prob.id} ({prob.tier}/{prob.subtype}): {res.reason} {res.details}",
            )
            self.assertEqual(res.reward, 1.0, f"Gold reward != 1.0 for {prob.id}: {res.reward}")
            passed_count += 1
            latencies.append(res.latency_ms)
            tier_latencies[prob.tier].append(res.latency_ms)

        med_all = statistics.median(latencies)
        med_t3 = statistics.median(tier_latencies["assembly"])
        self.assertEqual(passed_count, 300)
        self.assertLess(med_all, 1.0, f"Median verifier latency {med_all:.4f} ms >= 1.0 ms")
        # Assembly problems now have up to 9 parts and ~35 checks per slider config (3 configs).
        self.assertLess(med_t3, 2.0, f"Median Tier 3 latency {med_t3:.4f} ms >= 2.0 ms")
        print(
            f"[BENCH] Gold pass: {passed_count}/300 (100.0%) | "
            f"Median latency: {med_all:.4f} ms overall "
            f"(stackup={statistics.median(tier_latencies['stackup']):.4f} ms, "
            f"trig3d={statistics.median(tier_latencies['trig3d']):.4f} ms, "
            f"assembly={med_t3:.4f} ms)"
        )

    def test_02_adversarial_tier1_stackup(self) -> None:
        """Tier 1 adversarial perturbations (+0.5 mm, -0.5 mm, malformed) must be 100% rejected."""
        t1 = [p for p in self.test_problems if p.tier == "stackup"]
        self.assertEqual(len(t1), 100)
        rejected = 0
        total = 0
        for p in t1:
            gold = float(p.gold_answer)
            for bad_pred in (
                f"<answer>{gold + 0.5:.4f}</answer>",
                f"<answer>{gold - 0.5:.4f}</answer>",
                "<answer>not_a_number</answer>",
            ):
                res = geo_bench.verify_problem(p, bad_pred)
                total += 1
                self.assertFalse(res.passed, f"Adversarial Tier 1 passed for {p.id}: {bad_pred}")
                self.assertLess(res.reward, 0.5)
                rejected += 1
        print(f"[ADV-T1] Rejected {rejected}/{total} (100.0%)")

    def test_03_adversarial_tier2_trig3d(self) -> None:
        """Tier 2 adversarial perturbations (1 deg trig slip / 0.5 mm slip) must be 100% rejected."""
        t2 = [p for p in self.test_problems if p.tier == "trig3d"]
        self.assertEqual(len(t2), 100)
        rejected = 0
        total = 0
        for p in t2:
            gold = float(p.gold_answer)
            unit = p.verifier_meta["unit"]
            delta = 1.0 if unit == "deg" else 0.5
            for bad_pred in (
                f"<answer>{gold + delta:.4f}</answer>",
                f"<answer>{gold - delta:.4f}</answer>",
            ):
                res = geo_bench.verify_problem(p, bad_pred)
                total += 1
                self.assertFalse(res.passed, f"Adversarial Tier 2 passed for {p.id}: {bad_pred}")
                self.assertLess(res.reward, 0.5)
                rejected += 1
        print(f"[ADV-T2] Rejected {rejected}/{total} (100.0%)")

    def test_04_adversarial_tier3_assembly(self) -> None:
        """Tier 3 adversarial perturbations (+0.5 mm overlap, +0.5 mm float, hardcoded constants) -> 100% rejected."""
        t3 = [p for p in self.test_problems if p.tier == "assembly"]
        self.assertEqual(len(t3), 100)
        counts = {"overlap": 0, "float": 0, "hardcoded": 0}

        for p in t3:
            gold = p.gold_answer
            cfg0 = p.verifier_meta["slider_configs"][0]

            # 1) +0.5 mm solid overlap (drop a supported part down by 0.5 mm into its support)
            adv_overlap = copy.deepcopy(gold)
            target_part = next(
                c["part"]
                for c in p.verifier_meta["checks"]
                if c["type"] == "support" and c["part"] not in p.verifier_meta["ground_parts"]
                and not any(c["part"] in c2.get("on", []) for c2 in p.verifier_meta["checks"])
            )
            adv_overlap[target_part]["z_min"] = f"({adv_overlap[target_part]['z_min']}) - 0.5"
            res_ov = geo_bench.verify_problem(p, f"<answer>{json.dumps(adv_overlap)}</answer>")
            self.assertFalse(res_ov.passed, f"Overlap perturbation passed on {p.id}")
            self.assertLess(res_ov.reward, 1.0)
            counts["overlap"] += 1

            # 2) +0.5 mm floating gap (lift a supported part up by 0.5 mm off its support)
            adv_float = copy.deepcopy(gold)
            adv_float[target_part]["z_min"] = f"({adv_float[target_part]['z_min']}) + 0.5"
            adv_float[target_part]["z_max"] = f"({adv_float[target_part]['z_max']}) + 0.5"
            res_fl = geo_bench.verify_problem(p, f"<answer>{json.dumps(adv_float)}</answer>")
            self.assertFalse(res_fl.passed, f"Floating perturbation passed on {p.id}")
            self.assertLess(res_fl.reward, 1.0)
            counts["float"] += 1

            # 3) Hardcoded numeric constants from config 0 (must fail slider configs 1 & 2)
            hardcoded = _eval_hardcoded_config0(gold, cfg0)
            res_hc = geo_bench.verify_problem(p, f"<answer>{json.dumps(hardcoded)}</answer>")
            self.assertFalse(res_hc.passed, f"Hardcoded non-parametric solution passed on {p.id}")
            self.assertLess(res_hc.reward, 1.0)
            counts["hardcoded"] += 1

        print(
            f"[ADV-T3] Rejected overlap={counts['overlap']}/100, "
            f"float={counts['float']}/100, hardcoded={counts['hardcoded']}/100 (100.0%)"
        )

    def test_05_zero_train_val_test_overlap(self) -> None:
        """Train, val, and test splits must have strictly zero prompt or signature overlap."""
        train = geo_bench.generate_benchmark(split="train", per_tier=100)
        val = geo_bench.generate_benchmark(split="val", per_tier=100)
        test = self.test_problems
        geo_bench.assert_no_split_overlap(train, val, test)
        print("[SPLITS] Zero overlap verified across train(300) / val(300) / test(300)")

    def test_06_cli_export_and_score_roundtrip(self) -> None:
        """CLI --export-jsonl and --score-jsonl must roundtrip cleanly."""
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "test_export.jsonl"
            n = geo_bench.export_jsonl(out_path, split="val", per_tier=10)
            self.assertEqual(n, 30)
            summary = geo_bench.score_jsonl(out_path)
            self.assertEqual(summary["total"], 30)
            self.assertEqual(summary["passed"], 30)
            self.assertEqual(summary["pass_rate"], 1.0)
            self.assertEqual(summary["mean_reward"], 1.0)
            self.assertLess(summary["median_latency_ms"], 1.0)

    def test_07_coprocessor_200_plus_expressions(self) -> None:
        """Test 220+ calc_coprocessor expressions: valid arithmetic/trig/AABB, inline extraction, and anti-DoS."""
        valid_cases: List[Tuple[str, float, float]] = [
            # Decimal arithmetic & precedence
            ("12.5 + 3.75", 16.25, 1e-9),
            ("100.0 - 2 * 2.5 - 2 * 1.25", 92.5, 1e-9),
            ("(84.4 - 2 * 6.2) / 5", 14.4, 1e-9),
            ("3.5 * 4.2 + 1.8 / 0.6", 17.7, 1e-9),
            ("-5.5 + 12.25", 6.75, 1e-9),
            ("2 ^ 10", 1024.0, 1e-9),
            ("2 ** 8 - 1", 255.0, 1e-9),
            ("(1.5 + 2.5) * (3.0 - 0.5)", 10.0, 1e-9),
            ("10 / 4", 2.5, 1e-9),
            ("1 / 3", 0.333333, 1e-5),
            ("18 × 2.5 − 4 ÷ 2", 43.0, 1e-9),
            ("3 \\times 4 + 12 \\div 3", 16.0, 1e-9),
            ("2 \\cdot 7.5", 15.0, 1e-9),
            ("\\sqrt{144} + 3", 15.0, 1e-9),
            ("√(3^2 + 4^2)", 5.0, 1e-9),
            ("√25 + 10", 15.0, 1e-9),
            ("abs(-12.75)", 12.75, 1e-9),
            ("min(10.5, 4.2, 8.1)", 4.2, 1e-9),
            ("max(-3.0, 0.0, 2.5)", 2.5, 1e-9),
            # Trig & angle conversions
            ("2 * pi", 2.0 * math.pi, 1e-5),
            ("2 * \\pi * 10", 20.0 * math.pi, 1e-4),
            ("2 * π * 5", 10.0 * math.pi, 1e-4),
            ("deg(pi / 2)", 90.0, 1e-6),
            ("deg(pi)", 180.0, 1e-6),
            ("rad(180) / pi", 1.0, 1e-6),
            ("sin(pi / 6)", 0.5, 1e-6),
            ("cos(pi / 3)", 0.5, 1e-6),
            ("tan(pi / 4)", 1.0, 1e-6),
            ("asin(0.5) / pi", 1.0 / 6.0, 1e-5),
            ("acos(0.5) / pi", 1.0 / 3.0, 1e-5),
            ("atan(1) / pi", 0.25, 1e-5),
            ("atan2(1, 1) / pi", 0.25, 1e-5),
            ("sind(0)", 0.0, 1e-9),
            ("sind(30)", 0.5, 1e-6),
            ("sind(90)", 1.0, 1e-9),
            ("sind(180)", 0.0, 1e-9),
            ("cosd(0)", 1.0, 1e-9),
            ("cosd(60)", 0.5, 1e-6),
            ("cosd(90)", 0.0, 1e-9),
            ("cosd(180)", -1.0, 1e-9),
            ("tand(45)", 1.0, 1e-6),
            ("asind(0.5)", 30.0, 1e-6),
            ("acosd(0.5)", 60.0, 1e-6),
            ("atand(1)", 45.0, 1e-6),
            ("atan2d(3, 4)", math.degrees(math.atan2(3, 4)), 1e-5),
            # 3D geometry & AABB helpers
            ("sqrt(30^2 + 40^2 + 120^2)", 130.0, 1e-6),
            ("aabb_gap(0, 10, 12.5, 20)", 2.5, 1e-9),
            ("aabb_gap(0, 10, 10, 20)", 0.0, 1e-9),
            ("aabb_gap(0, 10, 8.25, 20)", -1.75, 1e-9),
            ("aabb_gap(15, 25, 0, 10)", 5.0, 1e-9),
            ("aabb_gap(-10, -2, 3, 8)", 5.0, 1e-9),
            ("rot_extent(80, 40, 0)", 80.0, 1e-9),
            ("rot_extent(80, 40, 90)", 40.0, 1e-9),
            ("rot_extent(80, 40, 30)", 80.0 * math.cos(math.radians(30)) + 40.0 * math.sin(math.radians(30)), 1e-5),
            ("rot_extent(100, 50, 45) + 4", 150.0 * math.sqrt(2) / 2 + 4.0, 1e-4),  # 7 significant digits
        ]

        # Programmatically generate 120 additional parametric geometry arithmetic/trig/AABB tests
        for k in range(1, 41):
            a = k * 1.25
            b = k * 0.75 + 2.0
            valid_cases.append((f"{a} + {b} * 2", a + b * 2, 1e-6))
            valid_cases.append((f"aabb_gap(0, {a}, {a + 1.5}, {a + 10})", 1.5, 1e-6))
            ang = (k * 7) % 85 + 2
            exp_rot = 50.0 * math.cos(math.radians(ang)) + 25.0 * math.sin(math.radians(ang))
            valid_cases.append((f"rot_extent(50, 25, {ang})", exp_rot, 1e-5))

        # Inline <think> extraction cases
        inline_valid: List[Tuple[str, float, float]] = [
            ("First compute the inner cavity: 120.5 - 2 * 2.5 =", 115.5, 1e-6),
            ("Check X clearance: aabb_gap(0, 2.5, 4.0, 80.0) =", 1.5, 1e-6),
            ("Rotated extent is rot_extent(60, 30, 30) =", 60 * math.cos(math.radians(30)) + 30 * 0.5, 1e-5),
            ("Elbow angle: acosd((100^2 - 60^2 - 80^2) / (2 * 60 * 80)) =", 90.0, 1e-5),
            ("Space diag = sqrt(3^2 + 4^2 + 12^2) =", 13.0, 1e-6),
            ("Next, -4.5 + 10.25 =", 5.75, 1e-6),
            ("Total height: (2.0 + 6.5 + 1.6 + 12.4 + 2.5 + 2.0) =", 27.0, 1e-6),
            ("Angle in deg: deg(atan2(1, 1)) =", 45.0, 1e-5),
            ("Outer circumference = 2 * pi * 15 =", 30.0 * math.pi, 1e-4),
            ("Overlap check: aabb_gap(10, 20, 19.5, 30) =", -0.5, 1e-6),
        ]

        # Must-reject cases (anti-DoS, security, non-math prose, domain errors, bare constants)
        reject_exprs: List[str] = [
            # Security / injection
            "__import__('os').system('echo hi')",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "exec('x=1')",
            "(lambda x: x + 1)(5)",
            "[x for x in range(10)]",
            "().__class__.__bases__[0]",
            "getattr(1, '__class__')",
            # Anti-DoS
            "9**9**9",
            "2**2000",
            "10**500",
            "1" * 90 + " + 1",
            "(" * 40 + "1 + 1" + ")" * 40,
            "1 + " * 140 + "1",
            "1 + 2" + " " * 600,
            # Domain errors
            "1 / 0",
            "sqrt(-4)",
            "asin(1.5)",
            "acos(-1.5)",
            "asind(2.0)",
            "acosd(-2.0)",
            "tand(90)",
            "tan(pi / 2)",
            "aabb_gap(10, 5, 12, 20)",
            "rot_extent(-10, 20, 30)",
            "0 ** -1",
            "(-2) ** 0.5",
            # Bare constants / variables / unknown funcs
            "42",
            "-5",
            "(7)",
            "pi",
            "x + 5",
            "W - 2 * wall",
            "foo(3)",
            "sin()",
            "aabb_gap(1, 2, 3)",
            "rot_extent(10, 20)",
        ]

        inline_reject: List[str] = [
            "if x == ",
            "a != ",
            "x <= ",
            "x >= ",
            "total += ",
            "val := ",
            "width = ",
            "42 =",
            "pi =",
            "x + 5 =",
            "W - 2 * wall =",
            "arr[0] + 1 =",
            "foo(3) =",
            "def f(x): y =",
            "Just some plain text without equals",
            "((1 + 2) * 3 =",
            "2(3 + 4) =",
            "(1 + 2)(3 + 4) =",
        ]

        total_tests = 0
        latencies: List[float] = []

        for expr, expected, tol in valid_cases:
            res = calc_coprocessor.eval_expr_str(expr)
            self.assertIsNotNone(res, f"Expected valid result for {expr!r}, got None")
            assert res is not None
            self.assertAlmostEqual(float(res), expected, delta=tol, msg=f"Mismatch for {expr!r}: got {res}")
            total_tests += 1

        for prefix, expected, tol in inline_valid:
            out = calc_coprocessor.extract_and_eval_expr(prefix)
            self.assertIsNotNone(out, f"Inline extraction failed for {prefix!r}")
            assert out is not None
            _, res_str, lat_ms = out
            self.assertAlmostEqual(float(res_str), expected, delta=tol, msg=f"Inline mismatch for {prefix!r}: got {res_str}")
            latencies.append(lat_ms)
            total_tests += 1

        for expr in reject_exprs:
            res = calc_coprocessor.eval_expr_str(expr)
            self.assertIsNone(res, f"Unsafe/invalid expression was NOT rejected: {expr!r} -> {res!r}")
            total_tests += 1

        for prefix in inline_reject:
            out = calc_coprocessor.extract_and_eval_expr(prefix)
            self.assertIsNone(out, f"Non-math/invalid inline prefix was NOT rejected: {prefix!r} -> {out!r}")
            total_tests += 1

        self.assertGreaterEqual(total_tests, 200)
        med_lat = statistics.median(latencies)
        self.assertLess(med_lat, 0.5, f"Coprocessor median latency too high: {med_lat:.4f} ms")
        print(f"[COPROC] Passed {total_tests}/{total_tests} expressions (median inline latency: {med_lat:.4f} ms)")


    def test_08_assembly_gold_diversity_and_zero_overlap(self) -> None:
        """Assembly golds are structurally varied, unique within a split, and never shared across splits."""
        train = geo_bench.generate_tier("assembly", split="train", count=400)
        val = geo_bench.generate_tier("assembly", split="val", count=50)
        test = geo_bench.generate_tier("assembly", split="test", count=50)
        golds = {k: [geo_bench.canonical_gold_json(p.gold_answer) for p in v] for k, v in
                 (("train", train), ("val", val), ("test", test))}
        for k, g in golds.items():
            self.assertEqual(len(set(g)), len(g), f"duplicate assembly golds inside {k}")
        self.assertEqual(set(golds["train"]) & set(golds["test"]), set())
        self.assertEqual(set(golds["train"]) & set(golds["val"]), set())
        self.assertEqual(set(golds["val"]) & set(golds["test"]), set())
        # Structural variety, not only renamed constants.
        structures = {(p.subtype, p.verifier_meta["structure"]["axis"], len(p.gold_answer)) for p in train}
        self.assertGreaterEqual(len(structures), 15)
        self.assertEqual({p.subtype for p in test}, {"column_bridge", "enclosure_rails", "shaft_mount"})
        part_counts = {len(p.gold_answer) for p in train}
        self.assertGreaterEqual(len(part_counts), 4)
        geo_bench.assert_no_split_overlap(train, val, test)
        print(f"[ASM] unique golds train={len(set(golds['train']))}/400 test={len(set(golds['test']))}/50, "
              f"train/test overlap 0, {len(structures)} structures, part counts {sorted(part_counts)}")

    def test_09_assembly_adversarial_structure(self) -> None:
        """Wrong structure is rejected: a dropped part, another problem's gold, and a swapped arrangement axis."""
        test = geo_bench.generate_tier("assembly", split="test", count=60)
        rejected = 0
        for i, p in enumerate(test):
            gold = p.gold_answer
            # dropped part
            dropped = copy.deepcopy(gold)
            dropped.pop(sorted(dropped)[0])
            self.assertFalse(geo_bench.verify_problem(p, f"<answer>{json.dumps(dropped)}</answer>").passed)
            # gold of a different problem of the same archetype (memorized answer)
            other = next((q for q in test[i + 1 :] + test[:i] if q.subtype == p.subtype
                          and set(q.gold_answer) == set(gold) and q.gold_answer != gold), None)
            if other is not None:
                res = geo_bench.verify_problem(p, f"<answer>{json.dumps(other.gold_answer)}</answer>")
                self.assertFalse(res.passed, f"{p.id} accepted the gold of {other.id}")
            # swapped arrangement axis (x <-> y on every box)
            swapped = {
                name: {"x_min": b["y_min"], "x_max": b["y_max"], "y_min": b["x_min"], "y_max": b["x_max"],
                       "z_min": b["z_min"], "z_max": b["z_max"]}
                for name, b in gold.items()
            }
            self.assertFalse(geo_bench.verify_problem(p, f"<answer>{json.dumps(swapped)}</answer>").passed)
            # gold outside the answer tag is not graded
            self.assertFalse(geo_bench.verify_problem(p, json.dumps(gold)).passed)
            rejected += 1
        print(f"[ADV-T3b] structural perturbations rejected on {rejected}/60 problems")

    def test_10_strict_answer_extraction(self) -> None:
        """No fallback: only the single <answer> block after the thinking is graded."""
        p = next(q for q in self.test_problems if q.tier == "stackup")
        g = geo_bench._fmt_num(float(p.gold_answer), 6)
        ok = [
            f"<answer>{g}</answer>",
            f"<think>\nwork\n</think>\n<answer>{g}</answer>",
            f"<think>x</think><answer> {g} mm </answer>",
            f"<think>x</think><answer>\\boxed{{{g}}}</answer>",
        ]
        bad = [
            f"1 2 3 {g}",  # last-number fallback
            f"The answer is {g}.",
            f"<answer>1 2 3 {g}</answer>",  # several numbers inside the tag
            f"<answer>{g}</answer><answer>{g}</answer>",  # two answers
            f"<think>so <answer>{g}</answer></think>",  # answer only inside the thinking
            f"<think>still thinking <answer>{g}</answer>",  # unclosed thinking
            f"\\boxed{{{g}}}",  # boxed without the tag
            f"<answer>{g}",  # unclosed tag
            f"<think>x</think><answer>width {g} or {g}</answer>",
        ]
        for text in ok:
            self.assertTrue(geo_bench.verify_problem(p, text).passed, text)
        for text in bad:
            res = geo_bench.verify_problem(p, text)
            self.assertFalse(res.passed, text)
            self.assertEqual(res.reward, 0.0, text)

    def test_11_reward_loopholes_closed(self) -> None:
        """Reward: no bonus without exactly one non-empty think, rechecks counted over all thinking, no fallbacks."""
        import calc_reward

        p = next(q for q in self.test_problems if q.tier == "stackup")
        meta = p.verifier_meta
        g = geo_bench._fmt_num(float(p.gold_answer), 6)
        good = calc_reward.score_completion(f"<think>\n10 - 2 = 8\n</think>\n<answer>{g}</answer>", meta)
        self.assertTrue(good.passed)
        self.assertAlmostEqual(good.total, 1.1, places=6)

        no_think = calc_reward.score_completion(f"<answer>{g}</answer>", meta)
        self.assertEqual(no_think.concise_bonus, 0.0)
        self.assertLessEqual(no_think.total, 1.0)

        empty_think = calc_reward.score_completion(f"<think></think><answer>{g}</answer>", meta)
        self.assertEqual(empty_think.concise_bonus, 0.0)

        two_blocks = calc_reward.score_completion(
            f"<think></think><think>\n10 - 2 = 8. Wait, let me double check. Hold on, recalculate.\n</think>"
            f"<answer>{g}</answer>",
            meta,
        )
        self.assertEqual(two_blocks.concise_bonus, 0.0)
        self.assertEqual(two_blocks.recheck_count, 4)  # wait, double check, hold on, recalculate
        self.assertAlmostEqual(two_blocks.recheck_penalty, 0.24, places=6)  # capped at 3 hits
        self.assertLess(two_blocks.total, 1.0)

        for text in (f"1 2 3 {g}", f"<think>a = 1</think>1 2 3 {g}", f"<think>x</think><answer>1 2 3 {g}</answer>"):
            bd = calc_reward.score_completion(text, meta)
            self.assertFalse(bd.passed, text)
            self.assertEqual(bd.total, 0.0, text)

        # Post-</think> CoT loophole: prose outside <think> earns 0 concise_bonus and still triggers recheck_penalty.
        post_think_cot = calc_reward.score_completion(
            f"<think>.</think> Wait, let me double check... <answer>{g}</answer>",
            meta,
        )
        self.assertTrue(post_think_cot.passed)
        self.assertEqual(post_think_cot.concise_bonus, 0.0)
        self.assertGreater(post_think_cot.recheck_count, 0)
        self.assertGreater(post_think_cot.recheck_penalty, 0.0)
        self.assertLess(post_think_cot.total, 1.0)

        # Extra prose after </think> without recheck phrases also forfeits concise_bonus.
        post_think_prose = calc_reward.score_completion(
            f"<think>.</think> Therefore the answer is: <answer>{g}</answer>",
            meta,
        )
        self.assertTrue(post_think_prose.passed)
        self.assertEqual(post_think_prose.concise_bonus, 0.0)

        # Case-sensitive <think> matching: uppercase tags do not count as a valid think block.
        upper_think = calc_reward.score_completion(f"<THINK>10 - 2 = 8</THINK><answer>{g}</answer>", meta)
        self.assertEqual(upper_think.concise_bonus, 0.0)
        self.assertEqual(calc_reward.think_blocks("<THINK>10 - 2 = 8</THINK>"), [])

        # Chat-row completions score the same as the raw text they render from.
        msg = calc_reward.completion_message(f"<think>\n10 - 2 = 8\n</think>\n<answer>{g}</answer>")
        self.assertEqual(calc_reward.score_completion([msg], meta).total, good.total)
        self.assertIsNone(calc_reward.completion_message("<think>never closed"))

    def test_12_sft_rows_and_eval_records(self) -> None:
        """SFT rows put reasoning in reasoning_content and only the answer in content; eval set == test split."""
        import generate_dataset
        import graft_common

        for prob in geo_bench.generate_benchmark(split="train", per_tier=15):
            row, eq_calls, _ = generate_dataset.build_sft_row(prob)
            user, asst = row["messages"]
            self.assertEqual(user["role"], "user")
            self.assertNotIn("<think>", asst["content"])
            self.assertNotIn("</think>", asst["content"])
            self.assertNotIn("<think>", asst["reasoning_content"])
            self.assertTrue(asst["reasoning_content"].strip())
            self.assertTrue(asst["content"].strip().startswith("<answer>"))
            self.assertGreaterEqual(eq_calls, 1)
            self.assertIn(" = ", asst["reasoning_content"])

        records = graft_common.build_eval_records(split="test", per_tier=50)
        expected = generate_dataset._generate_split("test", 150)
        self.assertEqual([r["id"] for r in records], [q.id for q in expected])
        self.assertEqual([r["prompt"] for r in records], [q.prompt for q in expected])
        smoke = graft_common.build_eval_records(split="test", per_tier=50, limit=2)
        self.assertEqual(len(smoke), 6)
        self.assertEqual({r["tier"] for r in smoke}, set(geo_bench.TIERS))

    def test_13_gate_calibration_split(self) -> None:
        """Gate calibration: many generated positives/negatives, all ending at '=', held out by problem."""
        import gate_calibration

        fit, held = gate_calibration.build_gate_calibration()
        self.assertGreater(len(fit), 400)
        self.assertGreater(len(held), 150)
        self.assertEqual(gate_calibration.split_groups(fit) & gate_calibration.split_groups(held), set())
        fit_pos_groups = {i.group for i in fit if i.label == 1}
        held_pos_groups = {i.group for i in held if i.label == 1}
        self.assertTrue(all(g.startswith("train_") for g in fit_pos_groups))
        self.assertTrue(all(g.startswith("val_") for g in held_pos_groups))
        for item in fit + held:
            self.assertTrue(item.text.endswith("="), item.text)
            self.assertTrue(item.text.startswith("<think>"))
            if item.label == 1:
                self.assertIsNotNone(calc_coprocessor.extract_and_eval_expr(item.text), item.text)
        for split in (fit, held):
            pos = sum(i.label for i in split)
            self.assertTrue(0.3 < pos / len(split) < 0.75)
            negs = [i for i in split if i.label == 0]
            hard = sum(i.parses for i in negs)
            self.assertGreater(hard / len(negs), 0.3, "need negatives the deterministic trigger would fire on")
            self.assertGreater(len({i.family for i in negs}), 3)
        print(f"[GATE] fit={len(fit)} heldout={len(held)} (held out by problem and template group)")

    def test_14_span_clamping_and_grpo_loss_mask(self) -> None:
        """Injected spans clamp cleanly to gen_len; completion_loss_mask marks injected tokens 0 and sampled tokens 1."""
        import re
        import calc_reward
        import graft_common

        # 1. Span clamping when generation hits max_new_tokens mid-injection.
        clamped = graft_common.clamp_token_spans([[2, 5], [8, 14], [12, 16]], gen_len=10)
        self.assertEqual(clamped, [[2, 5], [8, 10]])
        self.assertLessEqual(sum(e - s for s, e in clamped), 10)

        # 2. Tokenizer mock (splits tags, numbers, words, whitespace) supporting both fast & slow paths.
        token_re = re.compile(r"<\|[^|]+\|>|</?think>|</?answer>|[0-9]+(?:\.[0-9]+)?|[A-Za-z_]+|\s+|.")

        class _FakeTokenizer:
            def __init__(self, with_offsets: bool) -> None:
                self.with_offsets = with_offsets
                self._vocab: Dict[str, int] = {}
                self._inv: List[str] = []

            def _id(self, piece: str) -> int:
                if piece not in self._vocab:
                    self._vocab[piece] = len(self._inv)
                    self._inv.append(piece)
                return self._vocab[piece]

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
                assert not tokenize
                return graft_common.render_mimo_chat(messages, add_generation_prompt=add_generation_prompt)

            def __call__(self, text: str, add_special_tokens=False, return_offsets_mapping=False):
                pieces = list(token_re.finditer(text))
                ids = [self._id(m.group(0)) for m in pieces]
                out: Dict[str, object] = {"input_ids": ids}
                if return_offsets_mapping:
                    if not self.with_offsets:
                        raise NotImplementedError("slow tokenizer")
                    out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
                return out

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._inv[i] for i in ids)

        prompt_msgs = [{"role": "user", "content": "Compute 10 - 2 and 8 * 3."}]
        gen_text = "<think>\nFirst: 10 - 2 = 8 mm.\nNext: 8 * 3 = 24 mm.\n</think>\n<answer>24</answer>"
        msg = calc_reward.completion_message(gen_text)
        assert msg is not None
        # Two injected spans: " 8" and " 24"
        s1 = gen_text.index(" 8")
        s2 = gen_text.index(" 24")
        inj_char_spans = [[s1, s1 + 2], [s2, s2 + 3]]

        for with_offsets in (True, False):
            tok = _FakeTokenizer(with_offsets=with_offsets)
            prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=False)
            full_text = tok.apply_chat_template(prompt_msgs + [msg], tokenize=False, add_generation_prompt=False)
            comp_text = full_text[len(prompt_text) :]
            comp_ids = tok(comp_text, add_special_tokens=False)["input_ids"]
            mask = graft_common.build_completion_loss_mask(tok, prompt_msgs, msg, gen_text, inj_char_spans)

            self.assertEqual(len(mask), len(comp_ids))
            self.assertTrue(set(mask) <= {0, 1})
            masked_pieces = [tok.decode([tid]) for tid, m in zip(comp_ids, mask) if m == 0]
            kept_text = "".join(tok.decode([tid]) for tid, m in zip(comp_ids, mask) if m == 1)
            self.assertEqual("".join(masked_pieces), " 8 24")
            self.assertIn("<|im_start|>assistant\n<think>", kept_text)
            self.assertIn("10 - 2 =", kept_text)
            self.assertIn("8 * 3 =", kept_text)
            self.assertIn("<answer>24</answer><|im_end|>", kept_text)

            # Zero injections -> all 1s matching completion_ids length.
            mask_empty = graft_common.build_completion_loss_mask(tok, prompt_msgs, msg, gen_text, [])
            self.assertEqual(mask_empty, [1] * len(comp_ids))


_CHAIN_SUBTYPES = {
    "stackup": {"axial_stack", "chain_dimension", "hole_groups"},
    "trig3d": {"rotated_part_clearance", "bolt_circle_chain", "planar_linkage", "rotated_3d_distance"},
}


def _chain_answer(answer: str) -> float:
    return float(answer.strip()[len("<answer>") : -len("</answer>")])


def _shortcut_answers(p: geo_bench.GeoProblem) -> List[Tuple[str, float]]:
    """Plausible wrong answers for a long-chain problem (a skipped step or a miscounted term), each one a fixed
    distance from the gold by construction. Subtypes and variants without such a guaranteed separation return none."""
    meta = p.verifier_meta
    out: List[Tuple[str, float]] = []
    if "inputs" not in meta:  # the short single-formula subtypes are covered by the tier-wide tests above
        return out
    v, inp, gold = meta["variant"], meta["inputs"], float(p.gold_answer)
    if p.subtype == "axial_stack":
        parts = inp["parts"]
        nominal = inp["h"] - sum(q["qty"] * q["nom"] for q in parts)
        if v == "nominal" and any(q["qty"] > 1 for q in parts):
            out.append(("repeated part counted once", inp["h"] - sum(q["nom"] for q in parts)))
        if v != "nominal":
            out.append(("nominal instead of the tolerance stack", nominal))
        if v == "min_worst":
            out.append(("bore tolerance ignored", gold + inp["t_h"]))
        if v == "max_worst":
            out.append(("bore tolerance ignored", gold - inp["t_h"]))
        if v == "min_rss":
            worst = (inp["h"] - inp["t_h"]) - sum(q["qty"] * (q["nom"] + q["tol"]) for q in parts)
            out.append(("worst case instead of RSS", worst))
    elif p.subtype == "chain_dimension":
        segs, tols, i, j = inp["segs"], inp["tols"], inp["i"], inp["j"]
        if v == "min_edge":
            out.append(("nominal edge distance", inp["length"] - sum(segs)))
        else:
            out.append(("one chain dimension too many", gold + segs[i - 1]))
            out.append(("one chain dimension too few", gold - segs[j - 1]))
            if v in ("min_between", "max_between", "min_web"):
                out.append(("tolerances ignored", gold + (sum(tols[i:j]) if v != "max_between" else -sum(tols[i:j]))))
    elif p.subtype == "hole_groups":
        if v == "ab_web":
            out.append(("center distance instead of web", gold + inp["d_a"] / 2 + inp["d_b"] / 2))
        elif v == "b_web":
            out.append(("pitch instead of web", gold + inp["d_b"]))
        else:
            p_b = (inp["length"] - inp["b0"] - inp["xb1"]) / (inp["n_b"] - 1)
            out.append(("hole index off by one", gold + (p_b if v == "a_to_b" else -p_b)))
    elif p.subtype == "rotated_part_clearance":
        if v == "pocket_min_clearance":
            ex, ey = geo_bench._rot_extents(inp["l"], inp["w"], inp["theta"])
            out.append(("full extent instead of half", min(inp["cx"] - ex, inp["pw"] - inp["cx"] - ex,
                                                            inp["cy"] - ey, inp["ph"] - inp["cy"] - ey)))
        else:
            ex1, _ = geo_bench._rot_extents(inp["l1"], inp["w1"], inp["t1"])
            ex2, _ = geo_bench._rot_extents(inp["l2"], inp["w2"], inp["t2"])
            out.append(("full extents instead of halves", gold - (ex1 + ex2) / 2))
    elif p.subtype == "bolt_circle_chain":
        if v == "hole_to_dowel":
            out.append(("dowel radius not subtracted", gold + inp["dp"] / 2))
        elif v == "two_circle_ligament":
            out.append(("center distance instead of ligament", gold + inp["d1"] / 2 + inp["d2"] / 2))
        else:
            out.append(("hole radius not subtracted", gold + inp["d"] / 2))
    elif p.subtype == "planar_linkage":
        if v == "joint_clearance":
            out.append(("housing radius not subtracted", gold + inp["rj"]))
    elif p.subtype == "rotated_3d_distance":
        out.append(("one sphere radius subtracted", gold + inp["r2"]))
        out.append(("center distance", gold + inp["r1"] + inp["r2"]))
    return out


class TestLongChains(unittest.TestCase):
    """The long multi-step subtypes: mix, exact gold, rounded-chain margin, SFT traces and shortcut rejection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.by_split = {s: geo_bench.generate_benchmark(split=s, per_tier=200, tiers=("stackup", "trig3d"))
                        for s in geo_bench.SPLITS}

    def test_01_mix_shifted_to_long_chains(self) -> None:
        """Every subtype is generated, and the long-chain subtypes carry most of the stackup and trig3d tiers."""
        for tier, chain in _CHAIN_SUBTYPES.items():
            weights = dict(geo_bench.STACKUP_SUBTYPE_WEIGHTS if tier == "stackup" else geo_bench.TRIG3D_SUBTYPE_WEIGHTS)
            self.assertLessEqual(chain, set(weights))
            for split, probs in self.by_split.items():
                tier_probs = [p for p in probs if p.tier == tier]
                self.assertEqual({p.subtype for p in tier_probs}, set(weights), f"{tier}/{split}")
                share = sum(p.subtype in chain for p in tier_probs) / len(tier_probs)
                self.assertGreater(share, 0.55, f"{tier}/{split}: long-chain share {share:.2f}")
        for p in self.by_split["test"]:
            if p.subtype == "axial_stack":
                self.assertTrue(6 <= len(p.verifier_meta["inputs"]["parts"]) <= 12)
            if p.subtype == "chain_dimension":
                self.assertTrue(6 <= len(p.verifier_meta["inputs"]["segs"]) <= 12)

    def test_02_inputs_are_two_decimal_and_prompt_matches(self) -> None:
        """Every numeric input is a 2-decimal value that appears verbatim in the prompt (the gold uses only those)."""

        def floats(x):
            if isinstance(x, bool) or isinstance(x, str):
                return
            if isinstance(x, float):
                yield x
            elif isinstance(x, dict):
                for y in x.values():
                    yield from floats(y)
            elif isinstance(x, list):
                for y in x:
                    yield from floats(y)

        for p in self.by_split["test"]:
            if p.subtype not in _CHAIN_SUBTYPES[p.tier]:
                continue
            for x in floats(p.verifier_meta["inputs"]):
                self.assertEqual(x, round(x, 2), p.id)
                self.assertIn(f"{x:.2f}", p.prompt, f"{p.id}: {x}")

    def test_03_rounded_intermediate_chain_within_tolerance(self) -> None:
        """Chaining the calculator's formatted (7 significant digit) intermediates lands well inside tolerance,
        for every subtype of both numeric tiers, across all splits."""
        import generate_dataset

        worst: Dict[str, float] = {}
        count: Dict[str, int] = {}
        for probs in self.by_split.values():
            for p in probs:
                _, answer, eq_calls = generate_dataset.build_sft_trace(p)
                self.assertGreaterEqual(eq_calls, 1)
                err = abs(_chain_answer(answer) - float(p.gold_answer)) / p.verifier_meta["tol"]
                worst[p.subtype] = max(worst.get(p.subtype, 0.0), err)
                count[p.subtype] = count.get(p.subtype, 0) + 1
        all_subtypes = {n for n, _ in geo_bench.STACKUP_SUBTYPE_WEIGHTS + geo_bench.TRIG3D_SUBTYPE_WEIGHTS}
        self.assertEqual(set(worst), all_subtypes)
        for sub, e in worst.items():
            self.assertGreaterEqual(count[sub], 20, sub)
            self.assertLess(e, 0.1, f"{sub}: rounded chain error {e:.4f} x tol")
        print("[CHAIN] worst rounded-chain error / tol: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(worst.items())))

    def test_04_all_generated_sft_traces_pass(self) -> None:
        """100% of the SFT rows the dataset generator writes (default train + val sizes) pass the verifier, and no
        trace writes a negative operand unparenthesized (`145.00 - -15.0`, `x + -3`)."""
        import generate_dataset

        total = passed = 0
        for split, n in (("train", 1200), ("val", 150)):
            for prob in generate_dataset._generate_split(split, n):
                reasoning, answer, _ = generate_dataset.build_sft_trace(prob)
                for bad in ("- -", "+ -"):
                    self.assertNotIn(bad, reasoning, prob.id)
                res = geo_bench.verify_prediction(generate_dataset.render_completion_text(reasoning, answer),
                                                  prob.verifier_meta)
                total += 1
                passed += int(res.passed and res.reward == 1.0)
        self.assertEqual(passed, total)
        print(f"[SFT] verified traces: {passed}/{total} (100.0%)")

    def test_05_adversarial_shortcuts_rejected(self) -> None:
        """Typical long-chain slips (a dropped tolerance, one radius instead of two, an off-by-one hole) fail."""
        n_checked: Dict[str, int] = {}
        for p in self.by_split["test"]:
            for name, wrong in _shortcut_answers(p):
                res = geo_bench.verify_problem(p, f"<answer>{wrong:.4f}</answer>")
                self.assertFalse(res.passed, f"{p.id} ({p.subtype}/{p.verifier_meta['variant']}): {name} passed")
                self.assertLess(res.reward, 0.5)
                n_checked[p.subtype] = n_checked.get(p.subtype, 0) + 1
        self.assertEqual(set(n_checked), _CHAIN_SUBTYPES["stackup"] | _CHAIN_SUBTYPES["trig3d"])
        print(f"[ADV-CHAIN] rejected shortcuts per subtype: {dict(sorted(n_checked.items()))}")

    def test_06_disjoint_splits(self) -> None:
        """Long-chain problems keep zero prompt and signature overlap across splits."""
        geo_bench.assert_no_split_overlap(self.by_split["train"], self.by_split["val"], self.by_split["test"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
