"""Lock and cancel bookkeeping of run_modal.py with fakes (no Modal calls). Needs the `modal` package importable."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import calc_coprocessor
import train_phrasing

try:
    import run_modal
except ImportError as e:  # pragma: no cover - modal not installed in this interpreter
    raise unittest.SkipTest(f"run_modal not importable: {e}")


class FakeDict:
    def __init__(self, log: List[str]) -> None:
        self.d: Dict[str, Any] = {}
        self.log = log
        self.mu = threading.Lock()

    def put(self, key: str, value: Any, skip_if_exists: bool = False) -> bool:
        with self.mu:
            if skip_if_exists and key in self.d:
                return False
            self.d[key] = value
            return True

    def get(self, key: str, default: Any = None) -> Any:
        with self.mu:
            return self.d.get(key, default)

    def pop(self, key: str, default: Any = None) -> Any:
        with self.mu:
            self.log.append(f"release {key}")
            return self.d.pop(key, default)

    def items(self) -> List[Any]:
        with self.mu:
            return list(self.d.items())


class FakeCall:
    """A spawned call: `running` until finished; `cancel` is logged."""

    registry: Dict[str, "FakeCall"] = {}

    def __init__(self, cid: str, log: List[str], on_get: Any = None) -> None:
        self.object_id, self.log, self.on_get = cid, log, on_get
        self.running = True
        FakeCall.registry[cid] = self

    def get(self, timeout: Optional[float] = None) -> Any:
        if timeout == 0:
            if self.running:
                raise TimeoutError
            return None
        if self.on_get:
            self.on_get(self)
        self.running = False
        return None

    def cancel(self, terminate_containers: bool = False) -> None:
        self.log.append(f"cancel {self.object_id} terminate={terminate_containers}")
        self.running = False


class FakeFunctionCall:
    @staticmethod
    def from_id(cid: str) -> FakeCall:
        return FakeCall.registry[cid]


class FakeFn:
    def __init__(self, log: List[str], on_get: Any = None) -> None:
        self.log, self.on_get, self.n = log, on_get, 0

    def with_options(self, **_: Any) -> "FakeFn":
        return self

    def spawn(self, *args: Any) -> FakeCall:
        self.n += 1
        self.log.append(f"spawn child-{self.n}")
        return FakeCall(f"child-{self.n}", self.log, self.on_get)


PLAN = [{"fn": "prep_data", "kind": "data", "key": "a", "cfg": {}},
        {"fn": "prep_data", "kind": "data", "key": "b", "cfg": {}}]
OPTS = {"timeout_min": 0}


class LockCancelTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeCall.registry = {}
        self.log: List[str] = []
        self.locks = FakeDict(self.log)
        patches = [
            mock.patch.object(run_modal, "locks", self.locks),
            mock.patch.object(run_modal.modal, "FunctionCall", FakeFunctionCall),
            mock.patch.object(run_modal, "volume", mock.Mock()),
            mock.patch.object(run_modal, "_ensure_dirs", lambda: None),
            mock.patch.object(run_modal, "_is_done", lambda key, cfg: False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _run(self, fn: FakeFn) -> None:
        with mock.patch.dict(run_modal.STEP_FUNCTIONS, {"prep_data": fn}):
            run_modal._run_plan("data", PLAN, False, OPTS, "orch-1")

    def test_child_recorded_while_waiting_and_locks_released(self) -> None:
        seen: List[Any] = []
        fn = FakeFn(self.log, on_get=lambda c: seen.append({k: v.get("child") for k, v in self.locks.items()}))
        self._run(fn)
        self.assertEqual(seen, [{"a": "child-1", "b": "child-1"}, {"a": "child-2", "b": "child-2"}])
        self.assertEqual(self.locks.d, {})
        self.assertFalse(any(e.startswith("cancel") for e in self.log))

    def test_interrupted_wait_cancels_child_before_release(self) -> None:
        def interrupt(call: FakeCall) -> None:
            raise KeyboardInterrupt  # stands in for modal's InputCancellation (also a BaseException)

        with self.assertRaises(KeyboardInterrupt):
            self._run(FakeFn(self.log, on_get=interrupt))
        cancel_at = self.log.index("cancel child-1 terminate=True")
        release_at = min(i for i, e in enumerate(self.log) if e.startswith("release"))
        self.assertLess(cancel_at, release_at)
        self.assertEqual(self.locks.d, {})

    def test_step_error_stops_chain_without_cancel(self) -> None:
        def fail(call: FakeCall) -> None:
            call.running = False
            raise RuntimeError("stall")

        with self.assertRaises(RuntimeError):
            self._run(FakeFn(self.log, on_get=fail))
        self.assertNotIn("spawn child-2", self.log)
        self.assertFalse(any(e.startswith("cancel") for e in self.log))
        self.assertEqual(self.locks.d, {})

    def test_cli_cancel_order(self) -> None:
        now = time.time()
        for k in ("a", "b"):
            self.locks.put(k, {"owner": "orch-1", "heartbeat_unix": now, "child": "child-1"})
        self.locks.put("other", {"owner": "orch-2", "heartbeat_unix": now, "child": "child-9"})
        FakeCall("child-1", self.log)
        orch = FakeCall("orch-1", self.log)

        def orch_cancel(terminate_containers: bool = False) -> None:
            # Race: the orchestrator had already spawned the next step before seeing the cancel.
            self.log.append("cancel orch-1")
            FakeCall("child-2", self.log)
            for k in ("a", "b"):
                self.locks.put(k, {**self.locks.get(k), "child": "child-2"})

        orch.cancel = orch_cancel  # type: ignore[method-assign]
        children, held = run_modal._cancel_chain("orch-1")
        self.assertEqual(children, ["child-1", "child-2"])
        self.assertEqual(sorted(held), ["a", "b"])
        order = [e for e in self.log if e.startswith(("cancel", "release"))]
        self.assertEqual(order[:3], ["cancel child-1 terminate=True", "cancel orch-1", "cancel child-2 terminate=True"])
        self.assertEqual(set(self.locks.d), {"other"})

    def test_stale_lock_with_running_child_is_refused(self) -> None:
        old = time.time() - run_modal.LOCK_STALE_S - 5
        self.locks.put("a", {"owner": "dead", "heartbeat_unix": old, "child": "child-x"})
        FakeCall("child-x", self.log)
        with self.assertRaisesRegex(RuntimeError, "still running"):
            run_modal._acquire_locks(["a"], "orch-1", "data")
        FakeCall.registry["child-x"].running = False
        self.assertEqual(run_modal._acquire_locks(["a"], "orch-1", "data"), ["a"])
        self.assertEqual(self.locks.get("a")["owner"], "orch-1")

    def test_no_heartbeat_after_close(self) -> None:
        with mock.patch.object(run_modal, "LOCK_HEARTBEAT_S", 0.01):
            keeper = run_modal._LockKeeper(run_modal._acquire_locks(["a"], "orch-1", "data"), "orch-1")
            keeper.start()
            time.sleep(0.05)
            keeper.close()
            self.assertFalse(keeper._thread.is_alive())
            time.sleep(0.05)
        self.assertEqual(self.locks.d, {})


    def test_client_error_means_unknown_so_running(self) -> None:
        call = FakeCall("child-u", self.log)

        def boom(timeout: Optional[float] = None) -> Any:
            raise run_modal.modal.exception.ConnectionError("network down")

        call.get = boom  # type: ignore[method-assign]
        self.assertTrue(run_modal._call_running("child-u"))

    def test_wait_failure_with_step_still_running_cancels_it(self) -> None:
        def lose_connection(call: FakeCall) -> None:
            raise run_modal.modal.exception.ConnectionError("lost while waiting")  # step keeps running

        with self.assertRaises(run_modal.modal.exception.ConnectionError):
            self._run(FakeFn(self.log, on_get=lose_connection))
        cancel_at = self.log.index("cancel child-1 terminate=True")
        release_at = min(i for i, e in enumerate(self.log) if e.startswith("release"))
        self.assertLess(cancel_at, release_at)
        self.assertEqual(self.locks.d, {})

    # A parallel step (onpolicy rollouts): one call per arm, all spawned before any wait, all ids in the locks.
    PAR_PLAN = [{"fn": "eval_arms", "kind": "onpolicy", "parallel": True,
                 "arms": [{"key": f"s{i}", "cfg": {"seed": i}} for i in range(3)]}]

    def _run_par(self, fn: FakeFn) -> List[Any]:
        spawned: List[Any] = []
        orig = fn.spawn

        def spawn(*args: Any) -> FakeCall:
            spawned.append(args)
            return orig(*args)

        fn.spawn = spawn  # type: ignore[method-assign]
        with mock.patch.dict(run_modal.STEP_FUNCTIONS, {"eval_arms": fn}):
            try:
                run_modal._run_plan("onpolicy", self.PAR_PLAN, False, OPTS, "orch-1")
            finally:
                self.spawned = spawned
        return spawned

    def test_parallel_step_spawns_every_arm_then_waits(self) -> None:
        seen: List[Any] = []
        fn = FakeFn(self.log, on_get=lambda c: seen.append(self.locks.get("s0").get("child")))
        spawned = self._run_par(fn)
        self.assertEqual([a[0] for a in spawned], [[arm] for arm in self.PAR_PLAN[0]["arms"]])
        self.assertEqual(self.log[:3], ["spawn child-1", "spawn child-2", "spawn child-3"])
        self.assertEqual(seen, [["child-1", "child-2", "child-3"]] * 3)
        self.assertEqual(self.locks.d, {})
        self.assertFalse(any(e.startswith("cancel") for e in self.log))

    def test_parallel_failure_lets_siblings_finish_then_raises(self) -> None:
        waited: List[str] = []

        def fail_first(call: FakeCall) -> None:
            waited.append(call.object_id)
            if call.object_id == "child-1":
                call.running = False
                raise RuntimeError("stall")

        with self.assertRaisesRegex(RuntimeError, "stall"):
            self._run_par(FakeFn(self.log, on_get=fail_first))
        self.assertEqual(waited, ["child-1", "child-2", "child-3"])
        self.assertFalse(any(e.startswith("cancel") for e in self.log))
        self.assertEqual(self.locks.d, {})

    def test_parallel_interrupt_cancels_every_running_call_before_release(self) -> None:
        def interrupt(call: FakeCall) -> None:
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self._run_par(FakeFn(self.log, on_get=interrupt))
        cancels = [i for i, e in enumerate(self.log) if e.startswith("cancel")]
        self.assertEqual([self.log[i] for i in cancels], [f"cancel child-{i} terminate=True" for i in (1, 2, 3)])
        release_at = min(i for i, e in enumerate(self.log) if e.startswith("release"))
        self.assertLess(max(cancels), release_at)
        self.assertEqual(self.locks.d, {})

    def test_stale_lock_and_cli_cancel_with_parallel_children(self) -> None:
        old = time.time() - run_modal.LOCK_STALE_S - 5
        self.locks.put("a", {"owner": "dead", "heartbeat_unix": old, "child": ["child-p", "child-q"]})
        FakeCall("child-p", self.log).running = False
        FakeCall("child-q", self.log)
        with self.assertRaisesRegex(RuntimeError, "child-q is still running"):
            run_modal._acquire_locks(["a"], "orch-1", "data")
        children, held = run_modal._cancel_chain("dead")
        self.assertEqual(children, ["child-p", "child-q"])
        self.assertEqual(held, ["a"])
        self.assertEqual(run_modal._child_ids(None), [])
        self.assertEqual(run_modal._child_ids("x"), ["x"])

    def test_gpucheck_hold_starts_when_done_with_extra_lock_and_timeout(self) -> None:
        base = {"hf_user": "", "private": True, "smoke_per_tier": 2, "bench_sha": "x", "gen_sha": "y",
                "phrasing_sha": "t", "sft_yaml_sha": "", "grpo_yaml_sha": "", "gpucheck_sha": "abc"}
        plan = run_modal.build_plan("gpucheck", {**base, "hold_min": 5.0})
        step = plan[0]
        self.assertEqual(run_modal._plan_keys(plan), [step["key"], step["lock"]])
        timeouts: List[int] = []
        held: List[List[str]] = []
        fn = FakeFn(self.log, on_get=lambda c: held.append(sorted(self.locks.d)))
        fn.with_options = lambda **kw: (timeouts.append(kw["timeout"]), fn)[1]  # type: ignore[method-assign]
        with mock.patch.object(run_modal, "_is_done", lambda key, cfg: True), \
                mock.patch.dict(run_modal.STEP_FUNCTIONS, {"gpucheck": fn}):
            run_modal._run_plan("gpucheck", plan, False, OPTS, "orch-1")
            self.assertEqual(held, [sorted([step["key"], step["lock"]])])  # done, but the hold still starts
            self.assertEqual(timeouts, [(run_modal.TIMEOUT_MIN["gpucheck"] + 7) * 60])
            no_hold = run_modal.build_plan("gpucheck", base)
            run_modal._run_plan("gpucheck", no_hold, False, OPTS, "orch-1")
            self.assertEqual(fn.n, 1)  # done and no hold: skipped
        self.assertEqual(self.locks.d, {})
        with self.assertRaises(SystemExit):
            run_modal.build_plan("smoke", {**base, "hold_min": 1.0})

    def test_sft_trial_plan_is_separate_from_sft(self) -> None:
        base = {"hf_user": "", "private": True, "bench_sha": "x", "gen_sha": "y", "phrasing_sha": "t",
                "sft_yaml_sha": "s", "grpo_yaml_sha": "", "gpucheck_sha": ""}
        (step,) = run_modal.build_plan("sft-trial", {**base, "trial_steps": 50})
        (sft,) = run_modal.build_plan("sft", base)
        self.assertEqual((step["fn"], step["key"], step["kind"]), ("train_sft_trial", "sft-trial", "sft-trial"))
        self.assertIn(step["kind"], run_modal.TIMEOUT_MIN)
        self.assertEqual((step["cfg"]["max_steps"], step["cfg"]["save_steps"]), (50, 20))
        self.assertEqual(step["requires"], [{"key": "data", "cfg": sft["cfg"]["data"]}])
        arms = step["cfg"]["eval_arms"]
        self.assertEqual([a["stem"] for a in arms], ["sfttrial_sft-trial_off", "sfttrial_sft-trial_on"])
        self.assertEqual({(a["cfg"]["limit"], tuple(a["cfg"]["seeds"]), a["cfg"]["max_new_tokens"]) for a in arms},
                         {(2, (0,), 8192)})
        keys = run_modal._plan_keys([step])
        self.assertNotIn("sft", keys)
        self.assertTrue(all(k.startswith("sft-trial") for k in keys))
        self.assertEqual(run_modal._model_dir("sft-trial"), f"{run_modal.CKPT}/sft-trial-merged")
        self.assertEqual(run_modal.build_plan("sft-trial", {**base, "trial_steps": 10})[0]["cfg"]["save_steps"], 5)
        with self.assertRaises(SystemExit):
            run_modal.build_plan("sft-trial", {**base, "trial_steps": 1})

    def test_sft_trial_refuses_without_data(self) -> None:
        base = {"hf_user": "", "private": True, "bench_sha": "x", "gen_sha": "y", "phrasing_sha": "t",
                "sft_yaml_sha": "s", "grpo_yaml_sha": "", "gpucheck_sha": "", "trial_steps": 50}
        plan = run_modal.build_plan("sft-trial", base)
        fn = FakeFn(self.log)
        with mock.patch.object(run_modal, "_is_done", lambda key, cfg: False), \
                mock.patch.object(run_modal, "stage_status", lambda d, key, fp: "todo"), \
                mock.patch.object(run_modal, "_ensure_dirs", lambda: None), \
                mock.patch.dict(run_modal.STEP_FUNCTIONS, {"train_sft_trial": fn}):
            with self.assertRaisesRegex(RuntimeError, "data"):
                run_modal._run_plan("sft-trial", plan, False, OPTS, "orch-1")
        self.assertEqual(fn.n, 0)  # refused before any GPU call
        self.assertEqual(self.locks.d, {})

    def test_gpucheck_holds_after_a_failed_check_then_raises(self) -> None:
        events: List[str] = []

        def failing_run(cmd: List[str], opts: Dict[str, Any], progress_paths: Any = ()) -> None:
            events.append("run")
            raise RuntimeError("gpu_selfcheck.py exited 1")

        cfg = {"max_new_tokens": 768, "model": "m"}
        with mock.patch.object(run_modal, "_ensure_dirs", lambda: None), \
                mock.patch.object(run_modal, "_begin", lambda key, cfg, force: "fp"), \
                mock.patch.object(run_modal, "_run", failing_run), \
                mock.patch.object(run_modal, "_commit", lambda: events.append("commit")), \
                mock.patch.object(run_modal, "_finish", lambda *a, **k: events.append("finish")), \
                mock.patch.object(run_modal, "_hold", lambda minutes, path: events.append(f"hold {minutes}")):
            with self.assertRaisesRegex(RuntimeError, "exited 1"):
                run_modal._gpucheck_step("k", cfg, False, {"hold_min": 2.0})
            self.assertEqual(events, ["run", "commit", "hold 2.0"])  # report kept, hold run, failure re-raised
            events.clear()
            with self.assertRaisesRegex(RuntimeError, "exited 1"):
                run_modal._gpucheck_step("k", cfg, False, {"hold_min": 0})
            self.assertEqual(events, ["run", "commit"])  # no hold asked: fails at once

            def interrupted(*a: Any, **k: Any) -> None:
                raise KeyboardInterrupt

            events.clear()
            with mock.patch.object(run_modal, "_run", interrupted), self.assertRaises(KeyboardInterrupt):
                run_modal._gpucheck_step("k", cfg, False, {"hold_min": 2.0})
            self.assertEqual(events, ["commit"])  # interrupted (e.g. cancelled): no hold

    def test_wait_stopped_is_bounded(self) -> None:
        FakeCall("child-z", self.log)  # never stops
        t0 = time.time()
        self.assertFalse(run_modal._wait_stopped("child-z", max_s=0.05, poll_s=0.01))
        self.assertLess(time.time() - t0, 1.0)
        FakeCall.registry["child-z"].running = False
        self.assertTrue(run_modal._wait_stopped("child-z", max_s=0.05, poll_s=0.01))


class ProtocolMarkerTest(unittest.TestCase):
    """A DONE marker written under an older eval protocol (v3: no protocol or repeat-guard fields) must not count
    as done for today's config: it is refused with a pointer to --force, never skipped."""

    BASE = {"hf_user": "", "private": True, "smoke_per_tier": 2, "calib_per_tier": 10, "trial_steps": 50,
            "round_idx": 1, "model_tag": "grpo-r1", "bench_sha": "x", "gen_sha": "y", "phrasing_sha": "t",
            "sft_yaml_sha": "s", "grpo_yaml_sha": "g", "gpucheck_sha": "c"}

    def setUp(self) -> None:
        self.markers = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.markers, True)
        p = mock.patch.object(run_modal, "MARKERS", str(self.markers))
        p.start()
        self.addCleanup(p.stop)

    def _arms(self, stage: str) -> List[Dict[str, Any]]:
        return [a for s in run_modal.build_plan(stage, self.BASE) for a in s.get("arms", [])]

    def test_eval_and_rollout_configs_carry_protocol_and_guard(self) -> None:
        for stage in ("calib", "smoke", "sft-trial", "eval", "all"):
            arms = self._arms(stage)
            self.assertTrue(arms, stage)
            for a in arms:
                self.assertEqual(a["cfg"]["eval_protocol"], run_modal.EVAL_PROTOCOL)
                on = a["cfg"]["calc"] != "off"
                self.assertEqual(a["cfg"]["calc_repeat_limit"],
                                 run_modal.DEFAULT_CALC_REPEAT_LIMIT if on else None)
                self.assertEqual(a["cfg"]["calc_repeat_guard"],
                                 (run_modal.DEFAULT_CALC_REPEAT_LIMIT > 0) if on else None)
                # Calculator semantics: recorded for calculator arms only (no key at all when off).
                self.assertEqual(a["cfg"].get("calc_semantics", "absent"),
                                 calc_coprocessor.CALC_SEMANTICS if on else "absent")
        (trial,) = run_modal.build_plan("sft-trial", self.BASE)
        self.assertEqual(trial["cfg"]["eval_arms"], trial["arms"])  # the trial marker changes with them
        roll = next(s for s in run_modal.build_plan("grpo", self.BASE) if s["fn"] == "grpo_rollouts")["cfg"]
        self.assertEqual((roll["eval_protocol"], roll["calc_repeat_limit"], roll["calc_repeat_guard"]),
                         (run_modal.EVAL_PROTOCOL, run_modal.DEFAULT_CALC_REPEAT_LIMIT,
                          run_modal.DEFAULT_CALC_REPEAT_LIMIT > 0))
        self.assertEqual(roll["calc_semantics"], calc_coprocessor.CALC_SEMANTICS)  # rollouts use the calculator
        self.assertEqual(run_modal._calc_guard_args(roll),
                         ["--calc-repeat-limit", str(run_modal.DEFAULT_CALC_REPEAT_LIMIT)])
        # The training phrasings decide the SFT rows and the rollout prompts: both configs carry their digest.
        self.assertEqual(roll["phrasing_sha"], "t")
        (sft,) = run_modal.build_plan("sft", self.BASE)
        self.assertEqual(sft["cfg"]["data"]["phrasing_sha"], "t")
        self.assertEqual(run_modal._code_shas(run_modal.LOCAL_PROJECT_DIR)["phrasing_sha"],
                         train_phrasing.phrasing_sha())
        off = next(a for a in self._arms("smoke") if a["cfg"]["calc"] == "off")
        self.assertEqual(run_modal._calc_guard_args(off["cfg"]), [])

    def test_v3_marker_is_not_done_for_v4_config(self) -> None:
        for stage in ("calib", "smoke"):
            for arm in self._arms(stage):
                key, cfg = arm["key"], arm["cfg"]
                v3 = {k: v for k, v in cfg.items() if k not in ("eval_protocol", "calc_repeat_guard",
                                                                  "calc_repeat_limit")}
                run_modal.finish_stage(self.markers, key, run_modal.config_fingerprint(v3), v3)
                with self.assertRaisesRegex(run_modal.ConfigMismatchError, "--force"):
                    run_modal._is_done(key, cfg)
                with self.assertRaisesRegex(run_modal.ConfigMismatchError, "--force"):
                    run_modal._begin(key, cfg, force=False)
        # A marker from this protocol is done; bumping the protocol or the guard makes it stale again.
        arm = self._arms("smoke")[1]
        run_modal.clear_stage(self.markers, arm["key"])
        run_modal.finish_stage(self.markers, arm["key"], run_modal.config_fingerprint(arm["cfg"]), arm["cfg"])
        self.assertTrue(run_modal._is_done(arm["key"], arm["cfg"]))
        with mock.patch.object(run_modal, "EVAL_PROTOCOL", "inline-calc-eval-v5"):
            newer = self._arms("smoke")[1]["cfg"]
        no_guard = {**arm["cfg"], **run_modal._protocol_cfg("on", 0)}
        for cfg in (newer, no_guard):
            with self.assertRaises(run_modal.ConfigMismatchError):
                run_modal._is_done(arm["key"], cfg)

    def test_calc_semantics_invalidates_only_calculator_arms(self) -> None:
        """The degree-angle calculator fix (CALC_SEMANTICS) changes calc-on generations only. Markers written before
        it (configs without `calc_semantics`) stay done for calc-off arms, whose configs are unchanged, and are refused
        for calc-on arms (and for the sft-trial step, whose config embeds its eval arms)."""
        p = {**self.BASE, "ood_sha": "o", "ood_per_tier": 30, "ood_gsm8k_n": 100, "ood_base": True,
             "eval_base_seeds": 3, "model_tag": "sft", "quick_per_tier": 15}
        arms = [a for stage in ("eval", "ood", "smoke", "calib", "quickeval") for s in run_modal.build_plan(stage, p)
                for a in s.get("arms", [])]
        self.assertTrue(any(a["cfg"]["calc"] == "off" for a in arms) and any(a["cfg"]["calc"] == "on" for a in arms))
        for a in arms:
            key, cfg = a["key"], a["cfg"]
            before = {k: v for k, v in cfg.items() if k != "calc_semantics"}  # the config this arm had before the fix
            run_modal.finish_stage(self.markers, key, run_modal.config_fingerprint(before), before)
            if cfg["calc"] == "off":
                self.assertEqual(cfg, before)
                self.assertTrue(run_modal._is_done(key, cfg), key)
            else:
                self.assertEqual(set(cfg) - set(before), {"calc_semantics"})
                with self.assertRaisesRegex(run_modal.ConfigMismatchError, "--force"):
                    run_modal._is_done(key, cfg)
        (trial,) = run_modal.build_plan("sft-trial", p)
        self.assertEqual([a["cfg"].get("calc_semantics") for a in trial["cfg"]["eval_arms"]],
                         [None, calc_coprocessor.CALC_SEMANTICS])

    def test_ood_plan_is_fingerprinted_and_leaves_geo_configs_alone(self) -> None:
        p = {**self.BASE, "ood_sha": "o", "ood_per_tier": 15, "ood_gsm8k_n": 100}
        plan = run_modal.build_plan("ood", p)
        keys = [a["key"] for s in plan for a in s["arms"]]
        self.assertEqual(keys, ["eval-ood_rephrased_n15_grpo-r1_off", "eval-ood_rephrased_n15_grpo-r1_on",
                                "eval-ood_gsm8k_n100_grpo-r1_off", "eval-ood_gsm8k_n100_grpo-r1_on"])
        for s in plan:
            for a in s["arms"]:
                self.assertEqual(a["cfg"]["ood_sha"], "o")
                self.assertEqual(a["cfg"]["eval_protocol"], run_modal.EVAL_PROTOCOL)
                self.assertEqual((a["cfg"]["seeds"], a["cfg"]["max_new_tokens"]), ([0], 30000))
        self.assertEqual([a["cfg"]["test_set"] for s in plan for a in s["arms"]],
                         ["rephrased", "rephrased", "gsm8k", "gsm8k"])
        with_base = run_modal.build_plan("ood", {**p, "ood_base": True})
        self.assertEqual(len(with_base), 4)
        self.assertEqual(with_base[0]["arms"][0]["key"], "eval-ood_rephrased_n15_base_off")
        # Default eval is unchanged (no test-set fields); --eval-ood appends the same OOD steps for base and model.
        plain = run_modal.build_plan("eval", self.BASE)
        self.assertTrue(all("test_set" not in a["cfg"] for s in plain for a in s["arms"]))
        self.assertEqual(run_modal.build_plan("eval", {**p, "eval_ood": True}), plain + with_base)


if __name__ == "__main__":
    unittest.main()
