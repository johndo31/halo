"""CPU tests for restartability: durable JSONL, config fingerprints, stage markers, the stall watchdog, and the
resumable evaluation / rollout drivers (with a fake generator; no model, no GPU).

Run with (from projects/inline_calc):
    python3 test_resume.py
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

import continuous_batching
import eval_loop
import graft_common
import run_state


def _fake_gen(rec: Dict[str, Any], correct: bool = True) -> Dict[str, Any]:
    gold = rec["verifier_meta"].get("gold")
    if rec["tier"] == "assembly":
        answer = "{}"
    else:
        answer = str(gold if correct else float(gold) + 5.0)
    text = f"<think>\n1 + 1 = 2\n</think>\n<answer>{answer}</answer>"
    return {"text": text, "finished": True, "gen_tokens": 20, "injected_tokens": 1, "sampled_tokens": 19,
            "think_tokens": 10, "calc_fires": 1, "injected_text": [" 2"]}


class _Crash(RuntimeError):
    pass


class FakeGenerator:
    """Streams one generation per job; optionally crashes after `crash_after` results (a killed container)."""

    def __init__(self, records: Sequence[Dict[str, Any]], crash_after: int = -1) -> None:
        self.by_prompt = {r["prompt"]: r for r in records}
        self.calls: List[List[str]] = []
        self.seeds: List[int] = []
        self.crash_after = crash_after
        self.delivered = 0

    def __call__(self, jobs: Sequence[continuous_batching.Job], on_result) -> None:
        self.calls.append([j.prompt for j in jobs])
        for job in jobs:
            if self.delivered == self.crash_after:
                raise _Crash("simulated crash")
            self.seeds.append(job.seed)
            on_result(job, _fake_gen(self.by_prompt[job.prompt]))
            self.delivered += 1


class TestRunState(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_fingerprint_is_order_independent_and_sensitive(self) -> None:
        a = run_state.config_fingerprint({"x": 1, "y": [1, 2]})
        self.assertEqual(a, run_state.config_fingerprint({"y": [1, 2], "x": 1}))
        self.assertNotEqual(a, run_state.config_fingerprint({"x": 2, "y": [1, 2]}))

    def test_torn_last_line_is_cut(self) -> None:
        p = self.tmp / "rows.jsonl"
        p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3, "b": "tor', encoding="utf-8")
        self.assertEqual(run_state.read_jsonl_repair(p), [{"a": 1}, {"a": 2}])
        self.assertEqual(p.read_text(), '{"a": 1}\n{"a": 2}\n')
        p.write_text('{"a": 1}\n{"a": 2}', encoding="utf-8")  # complete row without its newline
        self.assertEqual(run_state.read_jsonl_repair(p), [{"a": 1}, {"a": 2}])
        self.assertEqual(p.read_text(), '{"a": 1}\n{"a": 2}\n')
        p.write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            run_state.read_jsonl_repair(p)

    def test_truncate_lines(self) -> None:
        p = self.tmp / "rows.jsonl"
        p.write_text("1\n2\n3\n", encoding="utf-8")
        run_state.truncate_jsonl_lines(p, 2)
        self.assertEqual(p.read_text(), "1\n2\n")

    def test_prepare_resumable_refuses_other_config_and_restart_archives(self) -> None:
        p = self.tmp / "preds.jsonl"
        self.assertFalse(run_state.prepare_resumable(p, {"model": "a"}))
        p.write_text('{"id": 1}\n', encoding="utf-8")
        self.assertTrue(run_state.prepare_resumable(p, {"model": "a"}))
        with self.assertRaises(run_state.ConfigMismatchError):
            run_state.prepare_resumable(p, {"model": "b"})
        self.assertFalse(run_state.prepare_resumable(p, {"model": "b"}, restart=True))
        self.assertFalse(p.exists())
        self.assertTrue(any(x.name.startswith("preds.jsonl.stale-") for x in self.tmp.iterdir()))
        # results without a sidecar cannot be trusted
        q = self.tmp / "orphan.jsonl"
        q.write_text('{"id": 1}\n', encoding="utf-8")
        with self.assertRaises(run_state.ConfigMismatchError):
            run_state.prepare_resumable(q, {"model": "a"})

    def test_stage_markers(self) -> None:
        m = self.tmp / "markers"
        fp = run_state.config_fingerprint({"k": 1})
        self.assertEqual(run_state.stage_status(m, "sft", fp), "todo")
        run_state.begin_stage(m, "sft", fp, {"k": 1})
        self.assertEqual(run_state.stage_status(m, "sft", fp), "todo")  # started, not done: resume
        with self.assertRaises(run_state.ConfigMismatchError):  # started with another config
            run_state.stage_status(m, "sft", run_state.config_fingerprint({"k": 2}))
        run_state.finish_stage(m, "sft", fp, {"k": 1})
        self.assertEqual(run_state.stage_status(m, "sft", fp), "done")
        with self.assertRaises(run_state.ConfigMismatchError):
            run_state.stage_status(m, "sft", run_state.config_fingerprint({"k": 2}))
        run_state.clear_stage(m, "sft")
        self.assertEqual(run_state.stage_status(m, "sft", run_state.config_fingerprint({"k": 2})), "todo")

    def test_resolve_adapter_dir(self) -> None:
        # Picks highest integer checkpoint-N with adapter_config.json, ignoring incomplete checkpoint-M.
        lora = self.tmp / "lora_multi"
        (lora / "checkpoint-9").mkdir(parents=True)
        (lora / "checkpoint-9" / "adapter_config.json").write_text("{}", encoding="utf-8")
        (lora / "checkpoint-100").mkdir(parents=True)
        (lora / "checkpoint-100" / "adapter_config.json").write_text("{}", encoding="utf-8")
        (lora / "checkpoint-200").mkdir(parents=True)  # incomplete: no adapter_config.json
        (lora / "checkpoint-abc").mkdir(parents=True)  # non-numeric: ignored
        (lora / "checkpoint-abc" / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.assertEqual(run_state.resolve_adapter_dir(lora), str(lora / "checkpoint-100"))

        # Falls back to root adapter_config.json when no complete checkpoint-* subdir exists.
        root_only = self.tmp / "lora_root"
        (root_only / "checkpoint-50").mkdir(parents=True)  # incomplete
        (root_only / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.assertEqual(run_state.resolve_adapter_dir(root_only), str(root_only))

        # Raises FileNotFoundError when neither exists (or dir is missing).
        empty = self.tmp / "lora_empty"
        (empty / "checkpoint-10").mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            run_state.resolve_adapter_dir(empty)
        with self.assertRaises(FileNotFoundError):
            run_state.resolve_adapter_dir(self.tmp / "nonexistent")

    def test_summarize_training_dir(self) -> None:
        lora = self.tmp / "trial_lora"
        for step in (40, 50):
            c = lora / f"checkpoint-{step}"
            c.mkdir(parents=True)
            (c / "adapter_config.json").write_text("{}", encoding="utf-8")
            hist = [{"step": s, "loss": 2.0 - s / 100} for s in range(1, step + 1, 5)]
            hist.append({"step": 25, "eval_loss": 1.5})
            (c / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 50,
                                                             "log_history": hist}), encoding="utf-8")
        (lora / "checkpoint-60").mkdir()  # incomplete: listed, but without an adapter
        (lora / "log").mkdir()
        (lora / "log" / "run.log").write_text(
            "{'loss': '1.99', 'grad_norm': 0.5}\nstuff\n{'loss': 1.53, 'epoch': 0.7}\n{'eval_loss': 1.4}\n"
            "SFT training ended at step 48 of 50.\n", encoding="utf-8")
        got = run_state.summarize_training_dir(lora)
        self.assertEqual(got["checkpoints"], ["checkpoint-40", "checkpoint-50", "checkpoint-60"])
        self.assertEqual(got["checkpoints_with_adapter"], ["checkpoint-40", "checkpoint-50"])
        self.assertEqual(got["last_checkpoint"], "checkpoint-50")  # checkpoint-60 has no trainer_state.json
        self.assertEqual((got["log_loss_count"], got["log_loss_first"], got["log_loss_last"]), (2, 1.99, 1.53))
        self.assertEqual((got["log_completed"], got["log_ended_short"]), (False, [48, 50]))
        self.assertEqual((got["last_checkpoint_global_step"], got["max_steps"]), (50, 50))
        self.assertEqual((got["loss_first"], got["loss_last"]), ([1, 1.99], [46, 1.54]))
        self.assertEqual(run_state.summarize_training_dir(self.tmp / "missing"),
                         {"checkpoints": [], "checkpoints_with_adapter": []})


class TestWatchdog(unittest.TestCase):
    def _run(self, code: str, **kw: Any) -> bytes:
        out = io.BytesIO()
        run_state.run_watched([sys.executable, "-c", code], out=out, poll_seconds=0.1, kill_grace_seconds=1, **kw)
        return out.getvalue()

    def test_silent_child_is_killed_fast(self) -> None:
        pid_file = Path(tempfile.mkdtemp()) / "pid"
        code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        t0 = time.monotonic()
        with self.assertRaises(run_state.StallError):
            self._run(code, stall_seconds=1.0)
        self.assertLess(time.monotonic() - t0, 10)
        pid = int(pid_file.read_text())
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_chatty_child_survives(self) -> None:
        code = "import time\nfor i in range(6):\n    print(i, flush=True); time.sleep(0.4)"
        out = self._run(code, stall_seconds=1.5)
        self.assertIn(b"5", out)

    def test_carriage_return_progress_counts_as_output(self) -> None:
        code = "import sys, time\nfor i in range(6):\n    sys.stderr.write(f'\\r{i}'); sys.stderr.flush(); time.sleep(0.4)"
        self._run(code, stall_seconds=1.5)

    def test_progress_file_counts_as_activity(self) -> None:
        f = Path(tempfile.mkdtemp()) / "progress.jsonl"
        f.write_text("")
        code = (f"import time\nfor i in range(6):\n    open({str(f)!r}, 'a').write('x\\n'); time.sleep(0.4)")
        self._run(code, stall_seconds=1.5, progress_paths=[f])
        with self.assertRaises(run_state.StallError):  # same child, but nobody watches the file
            self._run(code, stall_seconds=1.0)

    def test_tick_runs_and_failures_propagate(self) -> None:
        ticks: List[float] = []
        self._run("import time; time.sleep(1.2); print('x')", stall_seconds=5, tick=lambda: ticks.append(1.0),
                  tick_seconds=0.3)
        self.assertGreaterEqual(len(ticks), 2)
        with self.assertRaises(subprocess.CalledProcessError):
            self._run("import sys; sys.exit(3)", stall_seconds=5)


class TestResumableEval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.records = graft_common.build_eval_records(split="test", per_tier=50, limit=4)  # 12 problems
        self.config = {"protocol": eval_loop.EVAL_PROTOCOL, "model": "m", "calc": "on", "max_new_tokens": 64,
                       "problems": eval_loop.records_digest(self.records)}

    def _run(self, gen: FakeGenerator, config: Dict[str, Any] | None = None, restart: bool = False):
        return eval_loop.run_eval(self.records, [0, 1], gen, config or self.config,
                                  out_preds=self.tmp / "p.jsonl", out_json=self.tmp / "p.json", restart=restart,
                                  log=lambda s: None)

    def test_crash_then_resume_skips_done_and_matches_uninterrupted(self) -> None:
        crashing = FakeGenerator(self.records, crash_after=12)  # the 12 rows of seed 0 survive
        with self.assertRaises(_Crash):
            self._run(crashing)
        saved = [json.loads(l) for l in (self.tmp / "p.jsonl").read_text().splitlines()]
        self.assertEqual(len(saved), 12)
        partial = json.loads((self.tmp / "p.json").read_text())
        self.assertFalse(partial["complete"])

        resumed = FakeGenerator(self.records)
        result = self._run(resumed)
        done_prompts = sum(len(c) for c in resumed.calls)
        self.assertEqual(done_prompts, 12)  # only seed 1 was generated
        rows = [json.loads(l) for l in (self.tmp / "p.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({(r["seed"], r["id"]) for r in rows}), 24)
        self.assertTrue(result["complete"])
        self.assertEqual(json.loads((self.tmp / "p.json").read_text())["per_seed"], result["per_seed"])

        # Same per-problem seeds as an uninterrupted run, so resumed problems sample exactly as before.
        fresh_dir = Path(tempfile.mkdtemp())
        full = FakeGenerator(self.records)
        eval_loop.run_eval(self.records, [0, 1], full, self.config, out_preds=fresh_dir / "p.jsonl",
                           log=lambda s: None)
        self.assertEqual(crashing.seeds + resumed.seeds, full.seeds)

        # A finished run is a no-op on rerun.
        again = FakeGenerator(self.records)
        self._run(again)
        self.assertEqual(again.calls, [])

    def test_torn_row_is_regenerated(self) -> None:
        self._run(FakeGenerator(self.records))
        p = self.tmp / "p.jsonl"
        lines = p.read_text().splitlines(keepends=True)
        p.write_text("".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])  # torn last row
        gen = FakeGenerator(self.records)
        result = self._run(gen)
        self.assertEqual(sum(len(c) for c in gen.calls), 1)
        self.assertTrue(result["complete"])

    def test_config_change_is_refused_or_restarted(self) -> None:
        self._run(FakeGenerator(self.records))
        changed = {**self.config, "max_new_tokens": 128}
        with self.assertRaises(run_state.ConfigMismatchError):
            self._run(FakeGenerator(self.records), config=changed)
        gen = FakeGenerator(self.records)
        result = self._run(gen, config=changed, restart=True)
        self.assertEqual(sum(len(c) for c in gen.calls), 24)
        self.assertEqual(result["config"]["max_new_tokens"], 128)
        self.assertTrue(any(".stale-" in x.name for x in self.tmp.iterdir()))

    def test_summarize_injected_token_fraction(self) -> None:
        self.assertEqual(eval_loop.summarize([])["injected_token_fraction"], 0.0)
        row = {
            "passed": True, "answer_ok": True, "finished": True, "think_tokens": 10,
            "gen_tokens": 20, "sampled_tokens": 17, "injected_tokens": 3,
            "recheck_count": 0, "calc_fires": 1, "reward": 1.0,
        }
        self.assertEqual(eval_loop.summarize([row])["injected_token_fraction"], 0.15)
        zero_row = {**row, "gen_tokens": 0, "sampled_tokens": 0, "injected_tokens": 0}
        self.assertEqual(eval_loop.summarize([zero_row])["injected_token_fraction"], 0.0)


class TestResumableRollouts(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.records = graft_common.build_eval_records(split="train", per_tier=4)  # 12 prompts
        self.config = {"mode": "rollouts", "model": "m"}
        self.out = self.tmp / "grpo.jsonl"

    @staticmethod
    def group_fn(rec, group):
        if rec["id"].endswith("0001"):  # one group per tier is "unusable" (no row), but still recorded as done
            return None, {}, {"completions": 0}
        row = {"prompt": [{"role": "user", "content": rec["prompt"]}],
               "completions": [[{"role": "assistant", "content": g["text"]}] for g in group],
               "rewards": [1.0, 0.0]}
        return row, {"completions": []}, {"completions": len(group), "passed": 1, "gen_tokens": 40,
                                          "injected_tokens": 2}

    def _run(self, gen: FakeGenerator):
        return eval_loop.run_rollouts(self.records, 2, 101, gen, self.group_fn, self.config,
                                      out_path=self.out, log=lambda s: None)

    def test_crash_resume_and_cut_rows_without_progress(self) -> None:
        with self.assertRaises(_Crash):
            self._run(FakeGenerator(self.records, crash_after=12))  # 6 groups x 2 generations survive
        side, prog = eval_loop.rollout_paths(self.out)
        self.assertEqual(len(prog.read_text().splitlines()), 6)
        written = len(self.out.read_text().splitlines())
        # Crash between the GRPO row and its progress record: an extra row with no progress entry.
        with self.out.open("a") as f:
            f.write(json.dumps({"prompt": "orphan"}) + "\n")
        gen = FakeGenerator(self.records)
        summary = self._run(gen)
        self.assertEqual(sum(len(c) for c in gen.calls), 6 * 2)  # 6 remaining prompts x 2 generations
        rows = [json.loads(l) for l in self.out.read_text().splitlines()]
        self.assertNotIn("orphan", [r["prompt"] for r in rows])
        self.assertEqual(len(rows), 9)  # 12 groups, 3 without a row
        self.assertEqual(len(side.read_text().splitlines()), 9)
        self.assertGreaterEqual(written, 4)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["rows_written"], 9)
        again = FakeGenerator(self.records)
        self._run(again)
        self.assertEqual(again.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
