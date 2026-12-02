"""CPU tests for ood_eval.py: rephrased geo_bench problems and the GSM8K subset (no network)."""

from __future__ import annotations

import re
import unittest
from collections import Counter
from typing import List, Set, Tuple

import ood_eval as ood
from eval_loop import build_result, score_row
from geo_bench import _FLOAT_RE, _fmt_num, generate_tier, verify_prediction

# Words that only state units: excluded from the template-overlap check (numbers are excluded by tokenizing words).
_UNIT_WORDS = {"mm", "deg", "degree", "degrees", "millimetre", "millimetres", "millimeter", "millimeters"}
_NGRAM = 8
# The SFT data uses 1200 training problems, split evenly over the three tiers (generate_dataset._counts_per_tier).
_TRAIN_PER_TIER = 400


def _words(text: str) -> List[str]:
    text = text.replace(ood.ANSWER_INSTRUCTION, " ")  # the answer instruction is kept verbatim on purpose
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _UNIT_WORDS]


def _ngrams(words: List[str], k: int = _NGRAM) -> Set[Tuple[str, ...]]:
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _abs_values(text: str) -> Set[float]:
    return {abs(round(float(x), 6)) for x in _FLOAT_RE.findall(text)}


def _all_chain_test_problems(per_tier: int = 300):
    """Many long-chain test problems per tier, so every subtype, variant and renderer is exercised."""
    out = []
    for tier in ood.REPHRASED_TIERS:
        out += [p for p in generate_tier(tier, "test", per_tier) if p.subtype in ood.REPHRASED_SUBTYPES]
    return out


class RephrasedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = ood.build_rephrased_records(ood.DEFAULT_REPHRASED_PER_TIER)
        cls.wide = _all_chain_test_problems()

    def test_deterministic_and_sized(self) -> None:
        again = ood.build_rephrased_records(ood.DEFAULT_REPHRASED_PER_TIER)
        self.assertEqual(self.records, again)
        counts = Counter(r["tier"] for r in self.records)
        self.assertEqual(counts, {t: ood.DEFAULT_REPHRASED_PER_TIER for t in ood.REPHRASED_TIERS})
        self.assertEqual(len({r["id"] for r in self.records}), len(self.records))
        # A larger set starts with the smaller one per tier (prefix-stable selection).
        bigger = ood.build_rephrased_records(20)
        for tier in ood.REPHRASED_TIERS:
            small = [r for r in self.records if r["tier"] == tier]
            self.assertEqual(small, [r for r in bigger if r["tier"] == tier][: len(small)])

    def test_several_renderers_and_subtypes(self) -> None:
        self.assertGreaterEqual(len({r["renderer"] for r in self.records}), 3)
        wide_renderers = Counter(ood.rephrase_problem(p)[0] for p in self.wide)
        self.assertEqual(set(wide_renderers), {name for name, _, _ in ood._RENDERERS})
        self.assertEqual({p.subtype for p in self.wide}, set(ood.REPHRASED_SUBTYPES))

    def test_test_split_only_and_no_training_overlap(self) -> None:
        train_prompts, train_sigs = set(), set()
        for tier in ood.REPHRASED_TIERS:
            for p in generate_tier(tier, "train", _TRAIN_PER_TIER):
                train_prompts.add(p.prompt.strip())
                train_sigs.add(p.signature)
        sources = {p.id: p for p in self.wide}
        for r in self.records:
            self.assertTrue(r["source_id"].startswith("test_"), r["source_id"])
            self.assertNotIn(r["prompt"].strip(), train_prompts)
            self.assertNotIn(r["source_prompt"].strip(), train_prompts)
            self.assertNotIn(sources[r["source_id"]].signature, train_sigs)

    def test_gold_passes_existing_verifier(self) -> None:
        sources = {p.id: p for p in self.wide}
        for r in self.records:
            src = sources[r["source_id"]]
            self.assertEqual(r["verifier_meta"], src.verifier_meta)
            gold = r["verifier_meta"]["gold"]
            for pred in (f"<answer>{_fmt_num(gold, 6)}</answer>", f"<think>x</think>\n<answer>{gold:.4f} mm</answer>"):
                self.assertTrue(verify_prediction(pred, r["verifier_meta"]).passed, (r["id"], pred))
                self.assertTrue(ood.verify_any_prediction(pred, r["verifier_meta"]).passed)
            off = f"<answer>{_fmt_num(gold + 10 * r['verifier_meta']['tol'], 6)}</answer>"
            self.assertFalse(verify_prediction(off, r["verifier_meta"]).passed)

    def test_no_shared_template_with_training_renderer(self) -> None:
        """No 8-word span (numbers and unit words dropped) in common with the problem's original prompt, for every
        subtype, variant and renderer; and every number of the original prompt still appears."""
        for p in self.wide:
            _, prompt = ood.rephrase_problem(p)
            shared = _ngrams(_words(prompt)) & _ngrams(_words(p.prompt))
            self.assertFalse(shared, f"{p.id} ({p.subtype}): {sorted(shared)[:3]}")
            missing = _abs_values(p.prompt) - _abs_values(prompt)
            self.assertFalse(missing, f"{p.id} ({p.subtype}) lost values {sorted(missing)}:\n{prompt}")
            self.assertTrue(prompt.rstrip().endswith(ood.ANSWER_INSTRUCTION))
            self.assertEqual(prompt.count("<answer>"), 1)

    def test_rejects_short_subtypes(self) -> None:
        short = next(p for p in generate_tier("stackup", "test", 60) if p.subtype not in ood.REPHRASED_SUBTYPES)
        with self.assertRaises(ValueError):
            ood.rephrase_problem(short)


_FAKE_GSM8K = [
    {"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                 "How many clips did Natalia sell altogether in April and May?",
     "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72"},
    {"question": "A company pays $1,200 a week. How much in 3 weeks?",
     "answer": "1200*3 = <<1200*3=3600>>3600\n#### 3,600"},
    {"question": "The temperature fell 5 degrees below zero. What is it?", "answer": "0-5=-5\n#### -5"},
    {"question": "Weng earns $12 an hour. How much for 50 minutes?", "answer": "12/60*50=10\n#### 10"},
]


class Gsm8kTest(unittest.TestCase):
    def test_gold_parsing(self) -> None:
        self.assertEqual([ood.parse_gsm8k_gold(r["answer"]) for r in _FAKE_GSM8K], [72, 3600, -5, 10])
        with self.assertRaises(ValueError):
            ood.parse_gsm8k_gold("no marker 12")

    def test_numeric_answer_forms(self) -> None:
        ok = {"72": 72, " 72.0 ": 72, "72.": 72, "$3,600": 3600, "3,600.00": 3600, "= 10": 10, "\\boxed{-5}": -5,
              "1234": 1234}
        for text, val in ok.items():
            self.assertEqual(ood.parse_numeric_answer(text), val, text)
        for text in ("72 clips", "3,60", "about 72", "72 or 73", "", "1e3", "72/1", "$"):
            self.assertIsNone(ood.parse_numeric_answer(text), text)

    def test_verifier_uses_benchmark_answer_rules(self) -> None:
        meta = {"tier": ood.GSM8K_TIER, "gold": 72, "tol": ood.GSM8K_TOL}
        passing = ["<think>48 + 24 = 72</think>\n<answer>72</answer>", "<answer>72.0</answer>",
                   "<think>a</think><think>b</think> <answer> $72 </answer>"]
        failing = ["<think>x</think><answer>73</answer>", "<think>x</think><answer>72.5</answer>",
                   "<think><answer>72</answer></think>", "<think>no close <answer>72</answer>",
                   "<answer>72</answer><answer>72</answer>", "72", "<think>x</think>\\boxed{72}",
                   "<answer>72.00001</answer>"]
        for t in passing:
            self.assertTrue(ood.verify_gsm8k(t, meta).passed, t)
            self.assertTrue(ood.verify_any_prediction(t, meta).passed, t)
        for t in failing:
            self.assertFalse(ood.verify_gsm8k(t, meta).passed, t)
        self.assertTrue(ood.verify_gsm8k("<answer>72.0000001</answer>", meta).passed)  # within 1e-6

    def test_subset_is_deterministic_and_prompted_like_the_benchmark(self) -> None:
        rows = [{"question": f"Q{i}: what is {i} + 1?", "answer": f"... #### {i + 1}"} for i in range(50)]
        a, b = ood.build_gsm8k_records(10, rows=rows), ood.build_gsm8k_records(10, rows=rows)
        self.assertEqual(a, b)
        self.assertEqual(len({r["id"] for r in a}), 10)
        self.assertNotEqual([r["id"] for r in a], [f"gsm8k_test_{i:04d}" for i in range(10)])  # shuffled
        self.assertEqual(ood.build_gsm8k_records(5, rows=rows), a[:5])  # first-N of one fixed shuffle
        for r in a:
            idx = int(r["id"].rsplit("_", 1)[1])
            self.assertEqual(r["verifier_meta"]["gold"], idx + 1)
            self.assertEqual(r["prompt"], f"{rows[idx]['question']}\n\n{ood.ANSWER_INSTRUCTION}")
            self.assertEqual(r["tier"], ood.GSM8K_TIER)
        with self.assertRaises(ValueError):
            ood.build_gsm8k_records(51, rows=rows)

    def test_eval_loop_scores_and_summarizes_gsm8k(self) -> None:
        recs = ood.build_gsm8k_records(4, rows=_FAKE_GSM8K)
        gen = {"finished": True, "gen_tokens": 10, "injected_tokens": 0, "sampled_tokens": 10, "think_tokens": 5,
               "calc_fires": 0}
        rows = []
        for r in recs:
            text = f"<think>t</think><answer>{r['verifier_meta']['gold']}</answer>"
            row = score_row(r, {**gen, "text": text})
            self.assertTrue(row["passed"] and row["answer_ok"], row)
            rows.append({**row, "seed": 0})
        res = build_result(rows, recs, [0], {"model": "m", "calc": "on", "split": "test"})
        self.assertEqual(res["accuracy"]["mean"], 1.0)
        self.assertEqual(res["per_seed"][0]["by_tier"][ood.GSM8K_TIER]["n"], 4)


class RunConfigTest(unittest.TestCase):
    def test_geo_adds_nothing_and_ood_is_fingerprinted(self) -> None:
        self.assertEqual(ood.ood_run_config("geo", None), {})
        cfg = ood.ood_run_config("rephrased", None)
        self.assertEqual(cfg["test_set"], "rephrased")
        self.assertEqual(cfg["ood_limit"], ood.DEFAULT_REPHRASED_PER_TIER)
        self.assertEqual(cfg["ood_sha"], ood.ood_code_sha())
        self.assertEqual(ood.ood_run_config("gsm8k", 7)["ood_limit"], 7)

    def test_build_ood_records_rephrased_info(self) -> None:
        recs, info = ood.build_ood_records("rephrased", 3)
        self.assertEqual(len(recs), 3 * len(ood.REPHRASED_TIERS))
        self.assertEqual(sum(info["renderers"].values()), len(recs))
        with self.assertRaises(ValueError):
            ood.build_ood_records("geo")


if __name__ == "__main__":
    unittest.main()
