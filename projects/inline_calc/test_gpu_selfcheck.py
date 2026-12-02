"""CPU tests of gpu_selfcheck.py's torch-free parts: divergence classification, pass/fail rules, injected-span
parity, and the per-job budget wrapper driven through the real scheduler with a fake row backend.

Run with (from projects/inline_calc):
    python3 test_gpu_selfcheck.py
"""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Sequence

import continuous_batching as cb
import gpu_selfcheck as gs

EOS = 0


class FakeRows:
    """Row backend whose row for job k emits k*1000 + 1, k*1000 + 2, ...; EOS after `eos_after[k]` tokens."""

    def __init__(self, eos_after: Dict[Any, int]) -> None:
        self.eos_after = eos_after
        self.ids: List[List[int]] = []
        self.keys: List[Any] = []
        self.admits: List[List[Any]] = []

    def _next(self, r: int) -> int:
        n = len(self.ids[r])
        tok = EOS if n >= self.eos_after.get(self.keys[r], 10**9) else self.keys[r] * 1000 + n + 1
        self.ids[r].append(tok)
        return tok

    def admit(self, jobs: Sequence[cb.Job]) -> List[int]:
        self.admits.append([j.key for j in jobs])
        start = len(self.ids)
        self.ids += [[] for _ in jobs]
        self.keys += [j.key for j in jobs]
        return [self._next(r) for r in range(start, len(self.ids))]

    def step(self) -> List[int]:
        return [self._next(r) for r in range(len(self.ids))]

    def finish(self, row: int, ended_by_eos: bool) -> Dict[str, Any]:
        ids = self.ids[row][:-1] if ended_by_eos else self.ids[row]
        return {"gen_tokens": len(ids), "key": self.keys[row]}

    def evict(self, keep: Sequence[int]) -> None:
        self.ids = [self.ids[i] for i in keep]
        self.keys = [self.keys[i] for i in keep]

    def status(self) -> str:
        return ""


class TestDivergence(unittest.TestCase):
    def test_first_divergence(self) -> None:
        self.assertIsNone(gs.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(gs.first_divergence([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(gs.first_divergence([1, 2, 3], [1, 2]), 2)  # one stopped (EOS) earlier
        self.assertEqual(gs.first_divergence([], [5]), 0)
        self.assertIsNone(gs.first_divergence([], []))

    def test_classify(self) -> None:
        self.assertEqual(gs.classify(None), "identical")
        self.assertEqual(gs.classify(0), "early_likely_bug")
        self.assertEqual(gs.classify(15), "early_likely_bug")
        self.assertEqual(gs.classify(16), "within_64")
        self.assertEqual(gs.classify(63), "within_64")
        self.assertEqual(gs.classify(64), "late_bf16_noise")

    def _seqs(self, div: Dict[str, int], n: int = 200) -> Dict[str, List[int]]:
        return {k: [1] * d + [2] * (n - d) for k, d in div.items()}

    def test_strict_rule_fails_within_64_and_flags_early(self) -> None:
        a = self._seqs({"p0": 200, "p1": 200, "p2": 200, "p3": 200})
        b = self._seqs({"p0": 200, "p1": 5, "p2": 40, "p3": 100})
        summary, fails, warns = gs.compare_runs("x", a, b, fail_before=gs.STRICT_PREFIX)
        per = summary["per_problem"]
        self.assertEqual(per["p0"]["first_divergence"], "identical")
        self.assertEqual((per["p1"]["first_divergence"], per["p1"]["class"]), (5, "early_likely_bug"))
        self.assertEqual((per["p2"]["first_divergence"], per["p2"]["class"]), (40, "within_64"))
        self.assertEqual((per["p3"]["first_divergence"], per["p3"]["class"]), (100, "late_bf16_noise"))
        self.assertEqual(len(fails), 2)
        self.assertIn("likely a positions/mask bug", fails[0])
        self.assertIn("p2", fails[1])
        self.assertEqual(warns, [])
        self.assertEqual((summary["identical"], summary["min_divergence"]), (1, 5))

    def test_lenient_rule_warns_within_64(self) -> None:
        a = self._seqs({"p0": 200, "p1": 200, "p2": 200})
        b = self._seqs({"p0": 40, "p1": 100, "p2": 3})
        _, fails, warns = gs.compare_runs("x", a, b, fail_before=gs.EARLY_BUG)
        self.assertEqual(len(fails), 1)
        self.assertIn("p2", fails[0])
        self.assertEqual(len(warns), 1)
        self.assertIn("p0", warns[0])

    def test_missing_problem_fails(self) -> None:
        _, fails, _ = gs.compare_runs("x", {"a": [1]}, {"a": [1], "b": [2]}, fail_before=64)
        self.assertEqual(len(fails), 1)

    def test_prompt_lengths_are_recorded_and_named(self) -> None:
        a = {"short": list(range(50)), "long": list(range(50))}
        b = {"short": [0, 1, 99], "long": list(range(50))}
        summary, fails, _ = gs.compare_runs("x", a, b, fail_before=64, prompt_tokens={"short": 146, "long": 546})
        self.assertEqual(summary["per_problem"]["short"]["prompt_tokens"], 146)
        self.assertEqual(summary["per_problem"]["long"]["prompt_tokens"], 546)
        self.assertEqual(len(fails), 1)
        self.assertIn("short (prompt 146 tokens) diverges at token 2", fails[0])

    def test_near_tie(self) -> None:
        self.assertEqual(gs.bf16_ulp(20.0), 0.125)
        self.assertEqual(gs.bf16_ulp(1.5), 2.0 ** -7)
        self.assertTrue(gs.is_near_tie(3.0, 0.05))
        self.assertTrue(gs.is_near_tie(20.0, 0.25))  # two bf16 steps at 20
        self.assertFalse(gs.is_near_tie(20.0, 0.5))
        self.assertFalse(gs.is_near_tie(3.0, 0.2))

    def test_divergence_margins_and_admission_in_report_and_messages(self) -> None:
        a = {"tie": [1, 2, 3, 4], "gap": [1, 2, 3, 4], "same": [1, 2]}
        b = {"tie": [1, 2, 9, 9], "gap": [1, 9, 9, 9], "same": [1, 2]}
        da = {"tie": {"margins": [[10.0, 3.0], [12.0, 2.0], [20.0, 0.125]], "admitted": "reference"},
              "gap": {"margins": [[10.0, 3.0], [11.0, 4.5]], "admitted": "reference"}, "same": {}}
        db = {"tie": {"margins": [[10.0, 3.0], [12.0, 2.0], [20.0, 0.0]], "admitted": "mid_run", "cache_len": 675,
                      "running_rows": 1},
              "gap": {"margins": [[10.0, 3.0], [11.0, 4.0]], "admitted": "start", "cache_len": 0},
              "same": {"admitted": "start"}}
        summary, fails, _ = gs.compare_runs("x", a, b, fail_before=64, details_a=da, details_b=db,
                                            labels=("reference", "slots2"))
        tie, gap = summary["per_problem"]["tie"], summary["per_problem"]["gap"]
        self.assertEqual(tie["tie_verdict"], "near_tie")
        self.assertEqual(tie["margin_reference"], {"top": 20.0, "margin": 0.125, "near_tie": True})
        self.assertEqual(tie["margin_slots2"]["margin"], 0.0)
        self.assertIn("mid-run (cache 675 cols", tie["admission_slots2"])
        self.assertEqual(gap["tie_verdict"], "large_margin")
        self.assertEqual(gap["admission_slots2"], "admitted with the first rows")
        self.assertEqual(summary["per_problem"]["same"]["admission_slots2"], "admitted with the first rows")
        self.assertNotIn("tie_verdict", summary["per_problem"]["same"])
        self.assertEqual(len(fails), 2)
        gap_msg, tie_msg = fails  # sorted by key
        self.assertIn("likely a positions/mask bug", gap_msg)
        self.assertIn("top-2 margins reference 4.500, slots2 4.000 (large_margin)", gap_msg)
        self.assertIn("near tie", tie_msg)
        self.assertIn("(near_tie); slots2 row admitted mid-run", tie_msg)

    def test_missing_margins_are_unknown(self) -> None:
        summary, fails, _ = gs.compare_runs("x", {"p": [1, 2]}, {"p": [1, 3]}, fail_before=64,
                                            details_a={"p": {"margins": [[5.0, 1.0]]}}, details_b={})
        self.assertEqual(summary["per_problem"]["p"]["tie_verdict"], "unknown")
        self.assertIn("likely a positions/mask bug", fails[0])

    def test_injection_parity_before_divergence(self) -> None:
        base = {"token_ids": list(range(100)), "calc_fires": 2, "injected_token_spans": [[10, 13], [80, 84]],
                "injected_text": [" 4", " 7.5"]}
        later = {**base, "token_ids": list(range(70)) + [-1] * 30, "injected_token_spans": [[10, 13], [90, 91]],
                 "injected_text": [" 4", " 1"]}
        per, fails = gs.compare_injections("x", {"p": base}, {"p": later})
        self.assertEqual(fails, [])  # spans after the divergence at 70 may differ
        self.assertEqual(per["p"]["spans_compared"], 1)
        bad = {**base, "injected_text": [" 5", " 7.5"]}
        _, fails = gs.compare_injections("x", {"p": base}, {"p": bad})
        self.assertEqual(len(fails), 1)


class TestBudgetBackend(unittest.TestCase):
    def test_staggered_budgets_through_scheduler(self) -> None:
        jobs = [cb.Job(k, f"q{k}", 0) for k in (1, 2, 3, 4)]
        budgets = gs.budgets_for([1, 2, 3, 4], 200, (1.0, 0.5, 0.75, 0.6))
        self.assertEqual(budgets, {1: 200, 2: 100, 3: 150, 4: 120})
        fake = FakeRows(eos_after={3: 80})  # job 3 ends by a real EOS before its budget
        out, _ = gs.run_jobs(fake, jobs, slots=2, eos_ids=[EOS], max_new_tokens=200, budgets=budgets)
        self.assertEqual(sorted(out), [1, 2, 3, 4])
        for k in (1, 2, 4):
            self.assertEqual(out[k]["token_ids"], [k * 1000 + i for i in range(1, budgets[k] + 1)], k)
        self.assertEqual(out[1]["stopped_by"], "budget")  # budget == max_new_tokens: the stop wins first
        self.assertEqual((out[2]["stopped_by"], out[4]["stopped_by"]), ("budget", "budget"))
        self.assertEqual(out[3]["stopped_by"], "eos")
        self.assertEqual(out[3]["token_ids"], [3000 + i for i in range(1, 81)] + [EOS])
        # Rows ended at different steps, so refills were single jobs joining a running row.
        self.assertEqual(fake.admits, [[1, 2], [3], [4]])
        self.assertEqual([out[k]["admission"]["admitted"] for k in (1, 2, 3, 4)],
                         ["start", "start", "mid_run", "mid_run"])
        self.assertEqual(out[3]["admission"]["running_rows"], 1)
        self.assertNotIn("margins", out[1])  # the fake backend records none

    def test_limit_without_budget(self) -> None:
        fake = FakeRows(eos_after={})
        out, _ = gs.run_jobs(fake, [cb.Job(7, "q", 0)], slots=1, eos_ids=[EOS], max_new_tokens=5, budgets={})
        self.assertEqual(out[7]["stopped_by"], "limit")
        self.assertEqual(len(out[7]["token_ids"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
