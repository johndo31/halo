"""CPU tests for continuous batching (no torch): the slot scheduler with a stub model whose rows can be evicted,
the per-sequence calculator injection, and the streaming evaluation / rollout drivers.

Run with (from projects/inline_calc):
    python3 test_continuous_batching.py
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import continuous_batching as cb
from calc_reward import completion_message
import eval_loop
import graft_common

EOS = 0


class CharTokenizer:
    """One token per character (id = code point); id 0 is the EOS."""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(c) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids if i != EOS)


def script_for(job: cb.Job) -> str:
    """What the stub model 'wants' to write for a job: depends only on the job's seed."""
    rng = random.Random(job.seed)
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    filler = "".join(rng.choice("abcdefgh ") for _ in range(rng.randint(0, 40)))
    return f"<think>\n{a}*{b} ={filler}</think><answer>{a * b}</answer>"


class StubBackend:
    """A fake model: each row proposes the next character of its job's script (EOS after it), with the real
    CalcInjector in front. Its 'cache' is the list of active job keys, evicted like the real one."""

    def __init__(self, calc: str = "on") -> None:
        self.tok = CharTokenizer()
        self.calc = calc
        self.rows: List[Dict[str, Any]] = []
        self.cache_keys: List[Any] = []  # stands in for the KV / recurrent state rows
        self.clock = 0  # number of backend calls so far
        self.finished_keys: set = set()
        self.stepped_after_finish: List[Any] = []
        self.ended_at: Dict[Any, int] = {}
        self.max_rows = 0
        self.admit_sizes: List[int] = []
        self.step_sizes: List[int] = []
        self.step_admitted: List[int] = []  # jobs admitted so far, at each step

    def _next(self, row: Dict[str, Any]) -> int:
        forced = row["inj"].forced_token(row["ids"])
        if forced is None:
            script = row["script"]
            forced = ord(script[row["pos"]]) if row["pos"] < len(script) else EOS
            row["pos"] += 1
        row["ids"].append(forced)
        return forced

    def admit(self, jobs: Sequence[cb.Job]) -> List[int]:
        self.clock += 1
        self.admit_sizes.append(len(jobs))
        new = [{"job": j, "script": script_for(j), "pos": 0, "ids": [],
                "inj": cb.CalcInjector(self.tok, self.calc, {ord("=")})} for j in jobs]
        self.rows += new
        self.cache_keys += [j.key for j in jobs]
        self.max_rows = max(self.max_rows, len(self.rows))
        return [self._next(r) for r in new]

    def step(self) -> List[int]:
        self.clock += 1
        self.step_sizes.append(len(self.rows))
        self.step_admitted.append(sum(self.admit_sizes))
        assert self.cache_keys == [r["job"].key for r in self.rows]
        for r in self.rows:
            if r["job"].key in self.finished_keys:
                self.stepped_after_finish.append(r["job"].key)
        return [self._next(r) for r in self.rows]

    def finish(self, row: int, ended_by_eos: bool) -> Dict[str, Any]:
        r = self.rows[row]
        self.finished_keys.add(r["job"].key)
        self.ended_at[r["job"].key] = self.clock
        ids = r["ids"][:-1] if ended_by_eos else r["ids"]
        return cb.build_generation_record(self.tok, ids, ended_by_eos, r["inj"], None)

    def evict(self, keep: Sequence[int]) -> None:
        self.rows = [self.rows[i] for i in keep]
        self.cache_keys = [self.cache_keys[i] for i in keep]

    def status(self) -> str:
        return f"rows {len(self.rows)}"


def _jobs(n: int, seed: int = 0) -> List[cb.Job]:
    return [cb.Job(("s", i), f"prompt {i}", cb.sample_seed(seed, f"p{i}")) for i in range(n)]


def _run(jobs, slots: int, max_new_tokens: int = 200, refill_min: Optional[int] = None, backend=None):
    backend = backend or StubBackend()
    results: Dict[Any, Dict[str, Any]] = {}
    order: List[Any] = []
    written_at: Dict[Any, int] = {}

    def on_result(job: cb.Job, rec: Dict[str, Any]) -> None:
        assert job.key not in results, "a job was reported twice"
        results[job.key] = rec
        order.append(job.key)
        written_at[job.key] = backend.clock

    cb.run_continuous(jobs, backend, slots=slots, eos_ids=[EOS], max_new_tokens=max_new_tokens,
                      on_result=on_result, refill_min=refill_min, log=lambda s: None)
    return backend, results, order, written_at


class TestScheduler(unittest.TestCase):
    def test_finished_rows_are_never_stepped_and_results_are_immediate(self) -> None:
        jobs = _jobs(23)
        backend, results, _, written_at = _run(jobs, slots=5)
        self.assertEqual(set(results), {j.key for j in jobs})
        self.assertEqual(backend.stepped_after_finish, [])
        self.assertEqual(written_at, backend.ended_at)  # reported in the same backend call that produced the EOS
        self.assertEqual(backend.cache_keys, [])
        self.assertLessEqual(backend.max_rows, 5)

    def test_freed_slots_are_refilled(self) -> None:
        jobs = _jobs(20)
        backend, _, _, _ = _run(jobs, slots=4, refill_min=1)
        self.assertGreater(len(backend.admit_sizes), 1)
        self.assertEqual(sum(backend.admit_sizes), 20)
        # With refill_min=1 every step taken while jobs are still queued runs a full batch.
        queued_steps = [n for n, adm in zip(backend.step_sizes, backend.step_admitted, strict=True) if adm < 20]
        self.assertTrue(queued_steps)
        self.assertEqual(set(queued_steps), {4})
        # Default threshold: admissions wait for a quarter of the slots (or the rest of the queue).
        backend, _, _, _ = _run(_jobs(30), slots=8)
        self.assertTrue(all(n >= 2 for n in backend.admit_sizes[:-1]))

    def test_outputs_do_not_depend_on_batch_size(self) -> None:
        jobs = _jobs(17)
        _, ref, _, _ = _run(jobs, slots=1)
        self.assertTrue(any(r["calc_fires"] for r in ref.values()))  # the calculator fired inside the stream
        for slots in (2, 5, 17, 40):
            for refill_min in (None, 1):
                _, got, _, _ = _run(jobs, slots=slots, refill_min=refill_min)
                self.assertEqual(got, ref, f"slots={slots} refill_min={refill_min}")

    def test_injected_spans_follow_their_own_row(self) -> None:
        _, results, _, _ = _run(_jobs(9), slots=4)
        for rec in results.values():
            text = rec["text"]
            a, b = text[len("<think>\n"):].split(" =", 1)[0].split("*")
            self.assertEqual(rec["injected_text"], [f" {int(a) * int(b)}"])
            (s, e), = rec["injected_token_spans"]
            self.assertEqual(text[s:e], f" {int(a) * int(b)}")  # one char per token, no EOS in the record
            self.assertEqual(rec["injected_char_spans"], [[s, e]])
            self.assertEqual(rec["sampled_tokens"], rec["gen_tokens"] - (e - s))
            self.assertTrue(rec["finished"])

    def test_budget_ends_a_row_unfinished(self) -> None:
        _, results, _, _ = _run(_jobs(6), slots=3, max_new_tokens=10)
        for rec in results.values():
            self.assertFalse(rec["finished"])
            self.assertEqual(rec["gen_tokens"], 10)

    def test_calc_off_never_injects(self) -> None:
        _, results, _, _ = _run(_jobs(5), slots=2, backend=StubBackend(calc="off"))
        self.assertTrue(all(r["calc_fires"] == 0 and r["injected_tokens"] == 0 for r in results.values()))

    def test_heartbeat_reports_rows_progress_and_rate(self) -> None:
        lines: List[str] = []
        ticks = iter(range(10_000))
        cb.run_continuous(_jobs(6), StubBackend(), slots=3, eos_ids=[EOS], max_new_tokens=200,
                          on_result=lambda j, r: None, heartbeat_sec=50, log=lines.append,
                          clock=lambda: float(next(ticks)))
        self.assertTrue(lines)
        self.assertRegex(lines[0], r"^\[gen\] step \d+ active \d/3 done \d/6 queued \d+ [\d.]+ tok/s rows \d")


class TestOrdering(unittest.TestCase):
    def test_order_is_deterministic_and_long_tiers_first(self) -> None:
        records = graft_common.build_eval_records(split="test", per_tier=10)
        shuffled = list(records)
        random.Random(3).shuffle(shuffled)
        a = cb.order_by_expected_length(records)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in cb.order_by_expected_length(shuffled)])
        tiers = [r["tier"] for r in a]
        self.assertEqual(tiers, sorted(tiers, key=cb.TIER_LENGTH_ORDER.index))

    def test_sample_seed_is_stable_and_distinct(self) -> None:
        self.assertEqual(cb.sample_seed(0, "x"), cb.sample_seed(0, "x"))
        self.assertNotEqual(cb.sample_seed(0, "x"), cb.sample_seed(1, "x"))
        self.assertNotEqual(cb.sample_seed(0, "x", 0), cb.sample_seed(0, "x", 1))
        self.assertLess(cb.sample_seed(5, "y"), 2**63)


class _Crash(RuntimeError):
    pass


def stream_with_stub(slots: int, crash_after: int = -1, calls: Optional[List[List[cb.Job]]] = None):
    """A StreamFn over the stub model that writes a gradeable answer (gold for the first tiers)."""

    def stream(jobs: Sequence[cb.Job], on_result) -> None:
        if calls is not None:
            calls.append(list(jobs))
        count = [0]

        def deliver(job: cb.Job, rec: Dict[str, Any]) -> None:
            if count[0] == crash_after:
                raise _Crash("simulated crash")
            count[0] += 1
            on_result(job, rec)

        cb.run_continuous(jobs, StubBackend(), slots=slots, eos_ids=[EOS], max_new_tokens=200, on_result=deliver,
                          log=lambda s: None)

    return stream


class TestStreamingDrivers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.records = graft_common.build_eval_records(split="test", per_tier=50, limit=4)  # 12 problems
        self.config = {"protocol": eval_loop.EVAL_PROTOCOL, "model": "m", "calc": "on",
                       "problems": eval_loop.records_digest(self.records)}

    def test_each_row_is_saved_before_a_crash_and_resume_matches(self) -> None:
        out = self.tmp / "p.jsonl"
        with self.assertRaises(_Crash):
            eval_loop.run_eval(self.records, [0, 1], stream_with_stub(4, crash_after=7), self.config,
                               out_preds=out, log=lambda s: None)
        self.assertEqual(len(out.read_text().splitlines()), 7)  # every finished row is on disk, not only batches
        calls: List[List[cb.Job]] = []
        eval_loop.run_eval(self.records, [0, 1], stream_with_stub(4, calls=calls), self.config, out_preds=out,
                           log=lambda s: None)
        self.assertEqual(len(calls[0]), 24 - 7)
        rows = {(r["seed"], r["id"]): r for r in map(json.loads, out.read_text().splitlines())}
        self.assertEqual(len(rows), 24)

        fresh = self.tmp / "fresh.jsonl"
        eval_loop.run_eval(self.records, [0, 1], stream_with_stub(7), self.config, out_preds=fresh,
                           log=lambda s: None)
        ref = {(r["seed"], r["id"]): r for r in map(json.loads, fresh.read_text().splitlines())}
        self.assertEqual(rows, ref)  # resumed with another slot count, same per-problem outputs

    def test_jobs_are_seed_major_and_length_ordered(self) -> None:
        calls: List[List[cb.Job]] = []
        eval_loop.run_eval(self.records, [0, 1], stream_with_stub(3, calls=calls), self.config, out_preds=None,
                           log=lambda s: None)
        ordered = [r["id"] for r in cb.order_by_expected_length(self.records)]
        self.assertEqual([j.key for j in calls[0]], [(s, i) for s in (0, 1) for i in ordered])
        self.assertEqual(calls[0][0].seed, cb.sample_seed(0, ordered[0]))

    def test_rollout_groups_are_written_as_they_complete(self) -> None:
        out = self.tmp / "grpo.jsonl"
        groups: List[Any] = []

        def group_fn(rec, group):
            groups.append((rec["id"], [g["text"] for g in group]))
            row = {"prompt": rec["prompt"], "completions": [g["text"] for g in group]}
            return row, {"completions": []}, {"completions": len(group)}

        records = graft_common.build_eval_records(split="train", per_tier=3)
        summary = eval_loop.run_rollouts(records, 3, 101, stream_with_stub(4), group_fn, {"mode": "rollouts"},
                                         out_path=out, log=lambda s: None)
        self.assertTrue(summary["complete"])
        self.assertEqual(len(groups), 9)
        self.assertEqual(len(out.read_text().splitlines()), 9)
        # Generations of one problem use distinct seeds; the same problem gets the same completions on a rerun.
        self.assertTrue(any(len(set(texts)) > 1 for _, texts in groups))
        again: List[Any] = []

        def group_fn2(rec, group):
            again.append((rec["id"], [g["text"] for g in group]))
            return None, {}, {}

        eval_loop.run_rollouts(records, 3, 101, stream_with_stub(2), group_fn2, {"mode": "rollouts"},
                               out_path=self.tmp / "grpo2.jsonl", log=lambda s: None)
        self.assertEqual(dict(groups), dict(again))


class ChatCharTokenizer(CharTokenizer):
    """CharTokenizer with the MiMo chat template port and offsets, for loss-mask checks."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return graft_common.render_mimo_chat(messages, add_generation_prompt=add_generation_prompt)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        out: Dict[str, Any] = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def drive_injector(script: str, repeat_limit: Optional[int]) -> Dict[str, Any]:
    """Feed `script` (the model's own characters) through one CalcInjector: a forced token replaces sampling, and
    the script resumes after the injection, like a model that ignores the result and keeps its own line."""
    tok = CharTokenizer()
    inj = cb.CalcInjector(tok, "on", {ord("=")}, repeat_limit)
    ids: List[int] = []
    pos = 0
    while pos < len(script):
        forced = inj.forced_token(ids)
        if forced is None:
            forced = ord(script[pos])
            pos += 1
        ids.append(forced)
    while inj.queue:  # an injection still in flight at the end of the script
        ids.append(inj.forced_token(ids))
    return cb.build_generation_record(tok, ids, True, inj, None)


class TestRepeatGuard(unittest.TestCase):
    LOOP = "Let me compute cos(6.04°) =...\n"

    def test_default_limit_is_two(self) -> None:
        self.assertEqual(graft_common.DEFAULT_CALC_REPEAT_LIMIT, 2)
        self.assertEqual(cb.CalcInjector(CharTokenizer(), "on", set()).repeat_limit, 2)

    def test_loop_is_cut_after_the_limit(self) -> None:
        rec = drive_injector("<think>\n" + self.LOOP * 6, repeat_limit=2)
        self.assertEqual(rec["calc_fires"], 2)
        self.assertEqual(rec["calc_suppressed_repeats"], 4)
        self.assertEqual(rec["injected_text"], [" 0.9944487"] * 2)
        self.assertEqual(rec["text"].count("0.9944487"), 2)
        # Suppressed lines keep only the model's own tokens.
        self.assertTrue(rec["text"].endswith(("Let me compute cos(6.04°) =...\n" * 4)))
        self.assertEqual(rec["injected_tokens"], 2 * len(" 0.9944487"))

    def test_guard_disabled(self) -> None:
        for limit in (None, 0):
            rec = drive_injector("<think>\n" + self.LOOP * 6, repeat_limit=limit)
            self.assertEqual((rec["calc_fires"], rec["calc_suppressed_repeats"]), (6, 0), limit)

    def test_whitespace_variants_count_as_one_expression(self) -> None:
        script = "<think>\ncos(6.04°) =\ncos( 6.04° ) =\ncos(6.04°)  =\n"
        rec = drive_injector(script, repeat_limit=2)
        self.assertEqual((rec["calc_fires"], rec["calc_suppressed_repeats"]), (2, 1))
        self.assertEqual(cb.normalize_calc_expr(" cos( 6.04° ) "), "cos(6.04°)")

    def test_other_expressions_still_fire(self) -> None:
        script = "<think>\n" + self.LOOP * 3 + "2*3 =\n7*8 =\n2*3 =\n2*3 =\n"
        rec = drive_injector(script, repeat_limit=2)
        self.assertEqual(rec["injected_text"], [" 0.9944487", " 0.9944487", " 6", " 56", " 6"])
        self.assertEqual(rec["calc_suppressed_repeats"], 2)  # the third cos line and the third 2*3

    def test_limit_one(self) -> None:
        rec = drive_injector("<think>\n" + self.LOOP * 3, repeat_limit=1)
        self.assertEqual((rec["calc_fires"], rec["calc_suppressed_repeats"]), (1, 2))

    def test_negative_limit_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            cb.CalcInjector(CharTokenizer(), "on", set(), -1)

    def test_loss_mask_covers_only_fired_injections(self) -> None:
        gen_script = "<think>\n" + self.LOOP * 4 + "</think><answer>1</answer>"
        rec = drive_injector(gen_script, repeat_limit=2)
        msg = completion_message(rec["text"])
        self.assertIsNotNone(msg)
        tok = ChatCharTokenizer()
        prompt = [{"role": "user", "content": "q"}]
        mask = graft_common.build_completion_loss_mask(tok, prompt, msg, rec["text"], rec["injected_char_spans"])
        full = tok.apply_chat_template(prompt + [msg])
        comp = full[len(tok.apply_chat_template(prompt)):]
        self.assertEqual(len(mask), len(comp))
        masked = "".join(c for c, m in zip(comp, mask, strict=True) if m == 0)
        self.assertEqual(masked, " 0.9944487" * 2)
        self.assertEqual(mask.count(0), rec["injected_tokens"])

    def test_eval_rows_and_summary_count_suppressed_repeats(self) -> None:
        records = graft_common.build_eval_records(split="test", per_tier=1)

        def gen(jobs, on_result):
            for i, job in enumerate(jobs):
                rec = drive_injector("<think>\n" + self.LOOP * (3 + i) + "</think><answer>1</answer>", 2)
                on_result(job, rec)

        result = eval_loop.run_eval(records, [0], gen, {"protocol": eval_loop.EVAL_PROTOCOL}, out_preds=None,
                                    log=lambda s: None)
        s = result["per_seed"][0]
        self.assertEqual(s["calc_suppressed_repeats"], 1 + 2 + 3)
        self.assertEqual(s["problems_with_suppressed_repeat_rate"], 1.0)
        self.assertEqual(s["calc_fires"], 2 * len(records))
        self.assertEqual(result["across_seeds"]["calc_suppressed_repeats"]["mean"], 6)

    def test_rollout_summary_counts_suppressed_repeats(self) -> None:
        records = graft_common.build_eval_records(split="train", per_tier=1)

        def gen(jobs, on_result):
            for job in jobs:
                on_result(job, drive_injector("<think>\n" + self.LOOP * 4 + "</think><answer>1</answer>", 2))

        def group_fn(rec, group):
            return None, {}, {"calc_suppressed_repeats": sum(g["calc_suppressed_repeats"] for g in group)}

        with tempfile.TemporaryDirectory() as d:
            summary = eval_loop.run_rollouts(records, 2, 0, gen, group_fn, {"protocol": eval_loop.EVAL_PROTOCOL},
                                             out_path=Path(d) / "r.jsonl", log=lambda s: None)
        self.assertEqual(summary["calc_suppressed_repeats"], 2 * 2 * len(records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
