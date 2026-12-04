"""CPU tests for the smoke-test fixes: calculator result precision, where the calculator may fire, the assembly
answer format (answer tag or a single trailing ```json fence), and the GRPO loss mask for injections after
`</think>`.

Run with (from projects/inline_calc):
    python3 test_inline_fixes.py
"""

from __future__ import annotations

import json
import math
import re
import unittest
from typing import Dict, List

import calc_coprocessor
import calc_reward
import generate_dataset
import geo_bench
import graft_common


def _sig(s: str) -> int:
    return len(s.lstrip("-").replace(".", "").lstrip("0").rstrip("0"))


class TestDegreeSign(unittest.TestCase):
    """`X°` makes an angle carried in degrees: the base model's `cos(36.41°) =` steps fire like `cosd(36.41) =`, and
    angle sums like `30.90° + 20.45° =` give degrees (`51.35`), not radians (the old calculator injected `0.8962266`)."""

    def _inline(self, text: str):
        res = calc_coprocessor.extract_and_eval_expr(text)
        return None if res is None else res[1]

    def test_trig_with_degree_sign_matches_degree_functions(self) -> None:
        cases = {
            "cos(36.41°) =": calc_coprocessor.eval_expr_str("cosd(36.41)"),
            "So 110*cos(2°) =": calc_coprocessor.eval_expr_str("110*cosd(2)"),
            "sin(40.05°) =": calc_coprocessor.eval_expr_str("sind(40.05)"),
            "sin(30°) =": "0.5",
            "2*cos(60°) =": "1",
            "cos(90°) =": "0",
            "tan(45°) =": "1",
            "33.16 + 105.57*sin(44.98°) + 5.83*cos(44.98°) =":
                calc_coprocessor.eval_expr_str("33.16 + 105.57*sind(44.98) + 5.83*cosd(44.98)"),
            "cos(36.41º) =": "0.8047902",  # U+00BA ordinal indicator
            "cos(36.41^\\circ) =": "0.8047902",
            "tan(30.5^{\\circ}) =": calc_coprocessor.eval_expr_str("tand(30.5)"),
            "-sin(−12.5°) * 3 =": calc_coprocessor.eval_expr_str("-sind(-12.5) * 3"),
            "Angle: 36.41° * 2 =": "72.82",  # angle * plain -> angle, given in degrees (was rad(36.41) * 2)
            "(30+15)° * 2 =": "90",
        }
        for text, want in cases.items():
            self.assertIsNotNone(want, text)
            self.assertEqual(self._inline(text), want, text)
        self.assertEqual(self._inline("cos(36.41°) ="), "0.8047902")
        self.assertEqual(calc_coprocessor.eval_expr_str("sin(30°)"), "0.5")

    def test_real_trace_angle_sums_give_degrees(self) -> None:
        # Expressions the models wrote before `=` (old injection in radians -> now degrees). The sum is the same
        # exact value as the sum without degree signs: angles are never round-tripped through radians.
        cases = {
            "19.53° + (-80.93°) =": ("-61.4", "19.53 + (-80.93)"),  # was -1.071632
            "30.90° + 20.45° =": ("51.35", "30.90 + 20.45"),  # was 0.8962266
            "108.20° + (−34.30°) =": ("73.9", "108.20 + (-34.30)"),  # unicode minus; was 1.289798
            "49.55^\\circ + 80.18^\\circ =": ("129.73", "49.55 + 80.18"),  # was 2.264216
            "49.55^{\\circ} + 80.18^{\\circ} =": ("129.73", "49.55 + 80.18"),
            "49.55º + 80.18º =": ("129.73", "49.55 + 80.18"),  # U+00BA
        }
        for text, (want, plain) in cases.items():
            self.assertEqual(self._inline(text), want, text)
            self.assertEqual(calc_coprocessor.eval_expr_str(plain), want, plain)
        # Bit-identical internal value, not just the same formatting.
        for deg_expr, plain in (("19.53° + (-80.93°)", "19.53 + (-80.93)"), ("0.1° + 0.2°", "0.1 + 0.2"),
                                ("sqrt(2)*1° + 1°", "sqrt(2)*1 + 1"), ("pi*1° - 3°", "pi*1 - 3")):
            tree_d = calc_coprocessor._parse_expr_cached(deg_expr)
            tree_p = calc_coprocessor._parse_expr_cached(plain)
            assert tree_d is not None and tree_p is not None
            v_d = calc_coprocessor._eval_ast_node(tree_d[1], tree_d[0], [0], 0)
            v_p = calc_coprocessor._eval_ast_node(tree_p[1], tree_p[0], [0], 0)
            self.assertIsInstance(v_d, calc_coprocessor._Angle)
            self.assertEqual(v_d.deg, v_p)
            self.assertEqual(type(v_d.deg), type(v_p))

    def test_angle_rules(self) -> None:
        cases = {
            # angle +/- angle, unary +/-, parentheses -> angle (degrees)
            "30° + 15° =": "45",
            "30° - 45° =": "-15",
            "-(30° + 15°) =": "-45",
            "+(30°) + 15° =": "45",
            "-30° + 15° =": "-15",
            "((30°)) + (15°) =": "45",
            "(30+15)° =": "45",  # degree sign on a computed value: the computation's result, in degrees
            "2*(30+15)° =": "90",
            # angle * plain, plain * angle, angle / plain -> angle
            "36.41° * 2 =": "72.82",
            "2 * 36.41° =": "72.82",
            "90° / 4 =": "22.5",
            "(30° + 15°) / 2 =": "22.5",
            "(30° + 15°) * pi / pi =": "45",
            # angle / angle -> plain ratio
            "90° / 30° =": "3",
            "(90° / 30°) + 1 =": "4",
            "(90° / 30°)^2 =": "9",
            # sin/cos/tan of an angle -> plain number, via the exact degree variants
            "cos(30° + 30°) =": "0.5",
            "sin(2*15°) =": "0.5",
            "sin(90° / 3) * 2 =": "1",
            "sin(30°) + 1 =": "1.5",
            "cos(45° + 45°) =": "0",
            # abs of an angle, min/max of angles only -> angle
            "abs(-30°) + 10° =": "40",
            "abs(10° - 40°) =": "30",
            "min(30°, 45°) =": "30",
            "max(30°, 45°, -60°) =": "45",
            "min(30°, 45°) + 1° =": "31",
        }
        for text, want in cases.items():
            self.assertEqual(self._inline(text), want, text)
        self.assertEqual(calc_coprocessor.eval_expr_str("cos(30° + 30°)"), calc_coprocessor.eval_expr_str("cosd(60)"))
        self.assertEqual(calc_coprocessor.eval_expr_str("sin(10° + 25.5°)"),
                         calc_coprocessor.eval_expr_str("sind(35.5)"))

    def test_ambiguous_angle_uses_refused(self) -> None:
        for text in (
            "30° + 5 =", "5 + 30° =", "30° - 5 =", "5 - 30° =",  # angle +/- plain number
            "30° * 2° =", "(30° + 15°) * 2° =",  # angle * angle
            "4 / 90° =",  # plain / angle
            "30°^2 =", "30° ** 2 =", "2^30° =", "2 ** (30° / 15) =", "(30° + 15°)^2 =",  # angles in powers
            "sqrt(30°) =", "deg(30°) =", "rad(30°) =", "sind(30°) =", "cosd(30°) =", "asin(30°) =", "atan(30°) =",
            "atan2(30°, 1) =", "atan2d(1, 30°) =", "rot_extent(10, 5, 30°) =", "aabb_gap(1°, 2°, 3°, 4°) =",
            "max(30°, 45) =", "min(30, 45°) =",  # min/max mixing angles and plain numbers
            "(30°)° =", "tan(45° + 45°) =",  # degree sign on an angle; tan(90°) undefined as before
            "30° + 5 * 2 =", "sin(30° + 5) =",  # an ambiguous part anywhere refuses the whole expression
            "30° = ", "30° =", "-30° =", "(30)° =", "30.5° =",  # bare angles stay unit annotations
        ):
            self.assertIsNone(calc_coprocessor.extract_and_eval_expr(text), text)

    def test_no_degree_sign_unchanged(self) -> None:
        # The degree path only exists behind a degree sign: plain expressions keep their values and refusals.
        for expr, want in (("19.53 + (-80.93)", "-61.4"), ("2 * pi * 15", "94.24778"), ("rad(36.41) * 2", "1.270949"),
                           ("sind(30)", "0.5"), ("cos(1)", "0.5403023"), ("deg(1)", "57.29578"),
                           ("rot_extent(80, 40, 30)", "89.28203"), ("min(1, 2.5)", "1")):
            self.assertEqual(calc_coprocessor.eval_expr_str(expr), want, expr)
        for text in ("30 =", "x + 5 =", "sqrt(-1) =", "a <= 5 ="):
            self.assertIsNone(calc_coprocessor.extract_and_eval_expr(text), text)

    def test_parametric_angle_result_in_degrees(self) -> None:
        self.assertEqual(calc_coprocessor.eval_parametric_expr("19.53° + (-80.93°)", {}), -61.4)
        self.assertEqual(calc_coprocessor.eval_parametric_expr("2 * (a)°", {"a": 15.0}), 30.0)  # was radians
        self.assertIsNone(calc_coprocessor.eval_parametric_expr("(a)° + 1", {"a": 15.0}))

    def test_inverse_trig_unchanged(self) -> None:
        self.assertEqual(self._inline("atan2(33, 52) ="), calc_coprocessor.eval_expr_str("atan2(33, 52)"))
        self.assertEqual(calc_coprocessor.eval_expr_str("atan2(33, 52)"), "0.5654839")  # radians
        self.assertEqual(calc_coprocessor.eval_expr_str("asind(0.5)"), "30")
        self.assertEqual(calc_coprocessor.eval_expr_str("acos(0)"), "1.570796")

    def test_degree_sign_rejections(self) -> None:
        for text in ("° =", "30°° =", "2*30°° =", "cos(30)° =", "30 ° * 2 =", "tan(90°) =", "_deg_(3) + 1 =",
                     "30° =", "x° + 1 ="):
            self.assertIsNone(calc_coprocessor.extract_and_eval_expr(text), text)
        for expr in ("°", "30°°", "°30", "_deg_(30)"):
            self.assertIsNone(calc_coprocessor.eval_expr_str(expr), expr)

    def test_degree_sign_outside_expression_ignored(self) -> None:
        # A `°` in earlier prose or after `=` is not part of the extracted expression.
        self.assertEqual(calc_coprocessor.extract_and_eval_expr("The angle is 30°, so 2*3 =")[0], "2*3")
        self.assertEqual(calc_coprocessor.extract_and_eval_expr("Rotated 30° then 4 + 5 =")[0], "4 + 5")
        self.assertEqual(calc_reward.count_coprocessor_eqs("cos(60°) = 0.5° and 0.5° = 30°"), 1)

    def test_safety_caps_still_apply(self) -> None:
        deep = "(" * 40 + "30" + ")" * 40 + "°"
        self.assertIsNone(calc_coprocessor.eval_expr_str("cos(" + deep + ")"))
        long_expr = " + ".join(["cos(1°)"] * 80)
        self.assertIsNone(calc_coprocessor.eval_expr_str(long_expr))
        many = " + ".join(["cos(1°)"] * 40)
        self.assertIsNone(calc_coprocessor.eval_expr_str(many))  # >128 AST nodes


class TestResultPrecision(unittest.TestCase):
    def test_smoke_regressions(self) -> None:
        # The smoke run injected `= 4286.361436984312`; now 7 significant digits.
        self.assertEqual(calc_coprocessor.eval_expr_str("2 * 73.85 * 36.06 * 0.804729"), "4286.037")
        self.assertEqual(calc_coprocessor.eval_expr_str("73.85 * 0.6434511807"), "47.51887")
        self.assertEqual(calc_coprocessor.eval_expr_str("sqrt(10203.76692168131)"), "101.0137")
        self.assertEqual(calc_coprocessor.eval_expr_str("174.26 / 7"), "24.89429")
        self.assertEqual(calc_coprocessor.eval_expr_str("cosd(36.41)"), "0.8047902")

    def test_huge_float_returns_none_without_raising(self) -> None:
        # Exceeding MAX_OUTPUT_DIGITS on the float path must return None, never raise decimal.InvalidOperation.
        self.assertIsNone(calc_coprocessor.eval_expr_str("sin(1) * 10^100 * 10^100"))
        self.assertIsNone(calc_coprocessor.extract_and_eval_expr("x = sin(1) * 10^100 * 10^100 ="))

    def test_exact_values_stay_exact(self) -> None:
        cases = {
            "3.00 + 10.20 + 1.00 + 16.31 + 3.25 + 2.00": "35.76",
            "73.85^2": "5453.8225",
            "123456789 * 987654321": "121932631112635269",
            "2 ^ 10": "1024",
            "10 / 4": "2.5",
            "0.000123 * 0.0045": "0.0000005535",
            "sqrt(3^2 + 4^2)": "5",
            "cosd(90)": "0",
        }
        for expr, want in cases.items():
            self.assertEqual(calc_coprocessor.eval_expr_str(expr), want, expr)

    def test_rounding_rule(self) -> None:
        exprs = ["1 / 3", "2 / 3 * 1000000", "sqrt(2)", "2 * pi * 15", "rot_extent(80, 40, 30)", "acosd(0.3)",
                 "1 / 7000000", "-1 / 3", "12345.678901 * 1.000001", "1 / 30000000000000"]
        for expr in exprs:
            s = calc_coprocessor.eval_expr_str(expr)
            self.assertIsNotNone(s, expr)
            assert s is not None
            self.assertNotRegex(s, r"[eE]", f"{expr}: scientific notation {s}")
            exact = float(eval(expr.replace("^", "**"), {"sqrt": math.sqrt, "pi": math.pi,  # noqa: S307
                                                         "rot_extent": lambda a, b, d: a * math.cos(math.radians(d)) + b * math.sin(math.radians(d)),
                                                         "acosd": lambda x: math.degrees(math.acos(x))}))
            places = len(s.split(".")[1]) if "." in s else 0
            self.assertLessEqual(abs(float(s) - exact), 0.5 * 10 ** -places + 1e-15, expr)
            self.assertLessEqual(abs(float(s) - exact), 5e-4, expr)  # far inside the 0.01 mm verifier tolerance
            self.assertLessEqual(places, calc_coprocessor.RESULT_MAX_DECIMALS, expr)
            if abs(exact) >= 1e-6:
                int_digits = len(str(int(abs(exact)))) if abs(exact) >= 1 else 0
                self.assertLessEqual(_sig(s), max(calc_coprocessor.RESULT_SIG_DIGITS,
                                                  int_digits + calc_coprocessor.RESULT_MIN_DECIMALS), f"{expr} -> {s}")

    def test_sft_traces_use_the_same_formatting_and_pass(self) -> None:
        """Every number after `=` in an SFT trace is exactly what the inline calculator would inject, and the traces
        (built from those rounded results) still pass the verifier."""
        n_checked = 0
        for prob in geo_bench.generate_benchmark(split="train", per_tier=60):
            reasoning, answer, _ = generate_dataset.build_sft_trace(prob)  # raises if the verifier fails
            for m in re.finditer(r"=", reasoning):
                res = calc_coprocessor.extract_and_eval_expr(reasoning[: m.end()])
                if res is None:
                    continue
                self.assertTrue(reasoning[m.end():].startswith(f" {res[1]}"), reasoning[: m.end() + 30])
                self.assertLessEqual(_sig(res[1]), 18)
                n_checked += 1
        self.assertGreater(n_checked, 300)


class TestCalcZone(unittest.TestCase):
    def test_zones(self) -> None:
        allow = [
            "<think>\nInner: 120.5 - 2 * 2.5 =",
            "<think></think>The total is 3.00 + 10.20 =",  # empty thinking, calculation in the visible answer
            "<think>x</think>d = sqrt(78.6^2 + 59.47^2) =",
            "<think>x</think>```\nlog\n```\nso 3 + 4 =",  # after a closed fence
            '<think>x</think>{"a": 1}\n\nThen 3 + 4 =',  # after a closed JSON object
            "<think>\\sqrt{2} + 1 =",
            "plain text without tags 3 + 4 =",
        ]
        deny = [
            "<think>x</think><answer>3 + 4 =",  # inside the answer tag
            "<think>x</think><answer>7</answer>\nAlso 3 + 4 =",  # after the answer was given
            "<think>x</think>```json\n{\"x_min\": \"3 + 7 =",  # inside a fence
            "<think>x</think>```python\ny = 3 + 4 =",
            "<think>\n```\nx = 3 + 4 =",  # fences inside thinking too
            '<think>x</think>{"x_min": 3 + 4 =',  # open JSON object
            "<think>x</think>use `3 + 4 =",  # inline code
            "<think>let me write <answer>3 + 4 =",
        ]
        for t in allow:
            self.assertTrue(graft_common.calc_zone_allows(t), t)
        for t in deny:
            self.assertFalse(graft_common.calc_zone_allows(t), t)

    def test_smoke_visible_calculation_would_fire(self) -> None:
        text = ("<think></think>We need the distance.\n\nΔx = 40.74 - (-37.86) =")
        self.assertTrue(graft_common.calc_zone_allows(text))
        self.assertIsNotNone(calc_coprocessor.extract_and_eval_expr(text))


class TestAssemblyFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.probs = geo_bench.generate_tier("assembly", split="test", count=6)

    def test_prompt_states_one_format(self) -> None:
        for p in self.probs:
            self.assertIn(geo_bench.ASSEMBLY_FORMAT_INSTRUCTION, p.prompt)
            self.assertIn("Do not use a code fence", p.prompt)

    def test_fence_rule(self) -> None:
        for p in self.probs:
            gold = json.dumps(p.gold_answer, indent=2)
            ok = [
                f"<think>x</think>\n<answer>\n{gold}\n</answer>",
                f"<think>x</think>\n<answer>\n```json\n{gold}\n```\n</answer>",
                f"<think></think>```json\n{gold}\n```",  # the base model's habit
                f"<think>x</think>Here is the layout:\n\n```json\n{gold}\n```\n\n",
                f"<think>x</think>```JSON\n{gold}\n```",
            ]
            bad = [
                f"<think>x</think>```json\n{gold}\n```\nDone.",  # fence is not the last thing
                f"<think>x</think>```json\n{{}}\n```\n```json\n{gold}\n```",  # two candidate blocks
                f"<think>x</think>```\n{gold}\n```",  # not labelled json
                f"<think>x</think>```python\n{gold}\n```",
                f"<think>x</think><answer>oops</answer>\n```json\n{gold}\n```",  # tag present: no fallback
                f"<think>x</think><answer>\n```json\n{gold}\n```",  # unclosed tag: no fallback
                f"<think>```json\n{gold}\n```</think>",  # fence only inside the thinking
                f"<think>```json\n{gold}\n```",  # unclosed thinking
                f"<think>x</think>{gold}",  # bare JSON
                f"<think>x</think>The answer: {gold}\n```json\n{{}}\n```",  # JSON elsewhere is not graded
            ]
            for t in ok:
                res = geo_bench.verify_problem(p, t)
                self.assertTrue(res.passed, f"{p.id}: {t[:80]!r} {res.reason}")
            for t in bad:
                res = geo_bench.verify_problem(p, t)
                self.assertFalse(res.passed, f"{p.id}: {t[:80]!r}")
                self.assertEqual(res.reward, 0.0, t[:80])

    def test_numeric_tiers_never_take_a_fence(self) -> None:
        p = geo_bench.generate_tier("stackup", split="test", count=1)[0]
        g = geo_bench._fmt_num(float(p.gold_answer), 6)
        self.assertFalse(geo_bench.verify_problem(p, f"<think>x</think>```json\n{g}\n```").passed)

    def test_reward_credits_fence_but_not_the_concise_bonus(self) -> None:
        p = self.probs[0]
        gold = json.dumps(p.gold_answer, indent=2)
        fenced = calc_reward.score_completion(f"<think>\nok\n</think>\n```json\n{gold}\n```", p.verifier_meta)
        tagged = calc_reward.score_completion(f"<think>\nok\n</think>\n<answer>{gold}</answer>", p.verifier_meta)
        self.assertTrue(fenced.passed)
        self.assertAlmostEqual(fenced.total, 1.0, places=6)
        self.assertEqual(fenced.concise_bonus, 0.0)
        self.assertAlmostEqual(tagged.total, 1.1, places=6)


class TestLossMaskAfterThink(unittest.TestCase):
    def test_injections_in_visible_text_are_masked(self) -> None:
        token_re = re.compile(r"<\|[^|]+\|>|</?think>|</?answer>|[0-9]+(?:\.[0-9]+)?|[A-Za-z_]+|\s+|.")

        class Tok:
            def __init__(self) -> None:
                self.vocab: Dict[str, int] = {}
                self.inv: List[str] = []

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
                return graft_common.render_mimo_chat(messages, add_generation_prompt=add_generation_prompt)

            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
                ms = list(token_re.finditer(text))
                ids = []
                for m in ms:
                    if m.group(0) not in self.vocab:
                        self.vocab[m.group(0)] = len(self.inv)
                        self.inv.append(m.group(0))
                    ids.append(self.vocab[m.group(0)])
                out = {"input_ids": ids}
                if return_offsets_mapping:
                    out["offset_mapping"] = [(m.start(), m.end()) for m in ms]
                return out

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.inv[i] for i in ids)

        prompt = [{"role": "user", "content": "q"}]
        for lead in ("", "stray "):  # with text before <think>, which the chat row drops
            gen = f"{lead}<think>\n10 - 2 = 8\n</think>\nThen 8 * 3 = 24 mm.\n<answer>24</answer>"
            msg = calc_reward.completion_message(gen)
            assert msg is not None
            a = gen.index(" 8\n")
            b = gen.index(" 24 mm")
            tok = Tok()
            mask = graft_common.build_completion_loss_mask(tok, prompt, msg, gen, [[a, a + 2], [b, b + 3]])
            full = tok.apply_chat_template(prompt + [msg])
            comp = full[len(tok.apply_chat_template(prompt)):]
            ids = tok(comp)["input_ids"]
            masked = "".join(tok.decode([t]) for t, m in zip(ids, mask) if m == 0)
            self.assertEqual(masked, " 8 24", lead)


if __name__ == "__main__":
    unittest.main(verbosity=2)
