"""Comprehensive CPU unit test suite for Parametric-CAD-Bench & cad_coprocessor.py.

Run with:
    python3 /Users/jnsiko/Development/upscale_net/10-halo-mimo-graft/test_cad_bench.py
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

import cad_bench
import cad_coprocessor


def _eval_hardcoded_config0(gold: Dict[str, Dict[str, str]], cfg0: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Evaluate parametric gold expressions numerically at config 0 only (non-parametric cheat)."""
    out: Dict[str, Dict[str, float]] = {}
    for part, box in gold.items():
        out[part] = {}
        for k, expr in box.items():
            val = cad_coprocessor.eval_parametric_expr(expr, cfg0)
            assert val is not None
            out[part][k] = round(val, 6)
    return out


class TestCadBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_problems = cad_bench.generate_benchmark(split="test", per_tier=100)
        assert len(cls.test_problems) == 300

    def test_01_gold_solutions_300_of_300(self) -> None:
        """All 300/300 gold solutions (100 per tier) must pass with exact reward 1.0."""
        latencies: List[float] = []
        tier_latencies: Dict[str, List[float]] = {t: [] for t in cad_bench.TIERS}
        passed_count = 0

        for prob in self.test_problems:
            res = cad_bench.verify_problem(prob, prob.reference_solution)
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
        self.assertLess(med_t3, 1.0, f"Median Tier 3 latency {med_t3:.4f} ms >= 1.0 ms")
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
                res = cad_bench.verify_problem(p, bad_pred)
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
                res = cad_bench.verify_problem(p, bad_pred)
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
            arch = p.verifier_meta["archetype"]
            cfg0 = p.verifier_meta["slider_configs"][0]

            # 1) +0.5 mm solid overlap (drop a top part down by 0.5 mm into its support)
            adv_overlap = copy.deepcopy(gold)
            target_part = {
                "electronics_enclosure": "pcb",
                "bracket_shaft_mount": "shaft",
                "stepped_riser_stack": "bridge",
            }[arch]
            adv_overlap[target_part]["z_min"] = f"({adv_overlap[target_part]['z_min']}) - 0.5"
            res_ov = cad_bench.verify_problem(p, f"<answer>{json.dumps(adv_overlap)}</answer>")
            self.assertFalse(res_ov.passed, f"Overlap perturbation passed on {p.id}")
            self.assertLess(res_ov.reward, 1.0)
            counts["overlap"] += 1

            # 2) +0.5 mm floating gap (lift a supported part up by 0.5 mm off its support)
            adv_float = copy.deepcopy(gold)
            adv_float[target_part]["z_min"] = f"({adv_float[target_part]['z_min']}) + 0.5"
            adv_float[target_part]["z_max"] = f"({adv_float[target_part]['z_max']}) + 0.5"
            res_fl = cad_bench.verify_problem(p, f"<answer>{json.dumps(adv_float)}</answer>")
            self.assertFalse(res_fl.passed, f"Floating perturbation passed on {p.id}")
            self.assertLess(res_fl.reward, 1.0)
            counts["float"] += 1

            # 3) Hardcoded numeric constants from config 0 (must fail slider configs 1 & 2)
            hardcoded = _eval_hardcoded_config0(gold, cfg0)
            res_hc = cad_bench.verify_problem(p, f"<answer>{json.dumps(hardcoded)}</answer>")
            self.assertFalse(res_hc.passed, f"Hardcoded non-parametric solution passed on {p.id}")
            self.assertLess(res_hc.reward, 1.0)
            counts["hardcoded"] += 1

        print(
            f"[ADV-T3] Rejected overlap={counts['overlap']}/100, "
            f"float={counts['float']}/100, hardcoded={counts['hardcoded']}/100 (100.0%)"
        )

    def test_05_zero_train_val_test_overlap(self) -> None:
        """Train, val, and test splits must have strictly zero prompt or signature overlap."""
        train = cad_bench.generate_benchmark(split="train", per_tier=100)
        val = cad_bench.generate_benchmark(split="val", per_tier=100)
        test = self.test_problems
        cad_bench.assert_no_split_overlap(train, val, test)
        print("[SPLITS] Zero overlap verified across train(300) / val(300) / test(300)")

    def test_06_cli_export_and_score_roundtrip(self) -> None:
        """CLI --export-jsonl and --score-jsonl must roundtrip cleanly."""
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "test_export.jsonl"
            n = cad_bench.export_jsonl(out_path, split="val", per_tier=10)
            self.assertEqual(n, 30)
            summary = cad_bench.score_jsonl(out_path)
            self.assertEqual(summary["total"], 30)
            self.assertEqual(summary["passed"], 30)
            self.assertEqual(summary["pass_rate"], 1.0)
            self.assertEqual(summary["mean_reward"], 1.0)
            self.assertLess(summary["median_latency_ms"], 1.0)

    def test_07_coprocessor_200_plus_expressions(self) -> None:
        """Test 220+ cad_coprocessor expressions: valid arithmetic/trig/AABB, inline extraction, and anti-DoS."""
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
            ("rot_extent(100, 50, 45) + 4", 150.0 * math.sqrt(2) / 2 + 4.0, 1e-5),
        ]

        # Programmatically generate 120 additional parametric CAD arithmetic/trig/AABB tests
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
            res = cad_coprocessor.eval_expr_str(expr)
            self.assertIsNotNone(res, f"Expected valid result for {expr!r}, got None")
            assert res is not None
            self.assertAlmostEqual(float(res), expected, delta=tol, msg=f"Mismatch for {expr!r}: got {res}")
            total_tests += 1

        for prefix, expected, tol in inline_valid:
            out = cad_coprocessor.extract_and_eval_expr(prefix)
            self.assertIsNotNone(out, f"Inline extraction failed for {prefix!r}")
            assert out is not None
            _, res_str, lat_ms = out
            self.assertAlmostEqual(float(res_str), expected, delta=tol, msg=f"Inline mismatch for {prefix!r}: got {res_str}")
            latencies.append(lat_ms)
            total_tests += 1

        for expr in reject_exprs:
            res = cad_coprocessor.eval_expr_str(expr)
            self.assertIsNone(res, f"Unsafe/invalid expression was NOT rejected: {expr!r} -> {res!r}")
            total_tests += 1

        for prefix in inline_reject:
            out = cad_coprocessor.extract_and_eval_expr(prefix)
            self.assertIsNone(out, f"Non-math/invalid inline prefix was NOT rejected: {prefix!r} -> {out!r}")
            total_tests += 1

        self.assertGreaterEqual(total_tests, 200)
        med_lat = statistics.median(latencies)
        self.assertLess(med_lat, 0.5, f"Coprocessor median latency too high: {med_lat:.4f} ms")
        print(f"[COPROC] Passed {total_tests}/{total_tests} expressions (median inline latency: {med_lat:.4f} ms)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
