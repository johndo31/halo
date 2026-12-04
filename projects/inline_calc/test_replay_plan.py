"""Launch plans of the replay data, the `sftr` / `sftr2` SFT tags and the `val` stage (run_modal.build_plan), and the
existing gpt-oss / Gemma E4B data, sft and eval configs pinned as they were before replay data existed.

Needs the `modal` package importable (no Modal calls). Run from projects/inline_calc:
    python test_replay_plan.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

try:
    import run_modal as rm
except ImportError as e:  # pragma: no cover - modal not installed in this interpreter
    raise unittest.SkipTest(f"run_modal not importable: {e}")

from run_state import config_fingerprint

BASE = dict(hf_user="Johndo3", round_idx=1, model_tag="sft", smoke_per_tier=2, calib_per_tier=10, force=False,
            public=False, stall_min=15.0, commit_min=5.0, timeout_min=0, batch_size=0, hold_min=0.0, trial_steps=50,
            quick_per_tier=15, ood_base=True, ood_per_tier=30, ood_gsm8k_n=500, eval_ood=False, eval_base_seeds=3)

# stage|step key|stem or function -> fingerprint, recorded on multi-model d3cc4bee before replay data existed.
BEFORE = {
    'gemma-e4b|data|data-gemma4|prep_data': 'f370c35f861ea86c',
    'gemma-e4b|data|upload-sft-data-gemma4-Johndo3|upload_file': 'ed13433a89262ed9',
    'gemma-e4b|eval|eval-gemma4e4b_final_s0_base_off|gemma4e4b_final_s0_base_off': '9c7b703535230dc0',
    'gemma-e4b|eval|eval-gemma4e4b_final_s0_base_on|gemma4e4b_final_s0_base_on': '7230bd40d9a8d472',
    'gemma-e4b|eval|eval-gemma4e4b_final_s0_sft_off|gemma4e4b_final_s0_sft_off': 'ddd65bbec3b041e8',
    'gemma-e4b|eval|eval-gemma4e4b_final_s0_sft_on|gemma4e4b_final_s0_sft_on': '5b97cd18ae18b93d',
    'gemma-e4b|eval|eval-gemma4e4b_final_s1_base_off|gemma4e4b_final_s1_base_off': '5f1d2aa5360748d1',
    'gemma-e4b|eval|eval-gemma4e4b_final_s1_base_on|gemma4e4b_final_s1_base_on': '1a5a003e58e02ca4',
    'gemma-e4b|eval|eval-gemma4e4b_final_s1_sft_off|gemma4e4b_final_s1_sft_off': '5756cf3aab53ab83',
    'gemma-e4b|eval|eval-gemma4e4b_final_s1_sft_on|gemma4e4b_final_s1_sft_on': '683b8456cbe52b0f',
    'gemma-e4b|eval|eval-gemma4e4b_final_s2_base_off|gemma4e4b_final_s2_base_off': 'b6c23973d92f42ff',
    'gemma-e4b|eval|eval-gemma4e4b_final_s2_base_on|gemma4e4b_final_s2_base_on': '9d69380571e2b2b1',
    'gemma-e4b|eval|eval-gemma4e4b_final_s2_sft_off|gemma4e4b_final_s2_sft_off': '27ae03522e6afa79',
    'gemma-e4b|eval|eval-gemma4e4b_final_s2_sft_on|gemma4e4b_final_s2_sft_on': 'c1b5857bd8365011',
    'gemma-e4b|ood|eval-gemma4e4b_ood_gsm8k_n500_base_off|gemma4e4b_ood_gsm8k_n500_base_off': 'f0c3ddaf0a532021',
    'gemma-e4b|ood|eval-gemma4e4b_ood_gsm8k_n500_base_on|gemma4e4b_ood_gsm8k_n500_base_on': '9f082b12c10d61dc',
    'gemma-e4b|ood|eval-gemma4e4b_ood_gsm8k_n500_sft_off|gemma4e4b_ood_gsm8k_n500_sft_off': 'e1c8299b3ed63478',
    'gemma-e4b|ood|eval-gemma4e4b_ood_gsm8k_n500_sft_on|gemma4e4b_ood_gsm8k_n500_sft_on': '9e2048e8a7db338f',
    'gemma-e4b|sft|gemma4e4b-sft|train_sft': '94f5563d7608fbd5',
    'gpt-oss|data|data-gptoss|prep_data': '1382a700ecf508e5',
    'gpt-oss|data|upload-sft-data-gptoss-Johndo3|upload_file': '5a7ad56c734d0ffe',
    'gpt-oss|eval|eval-gptoss_final_s0_base_off|gptoss_final_s0_base_off': '6f623516cb6d548c',
    'gpt-oss|eval|eval-gptoss_final_s0_base_on|gptoss_final_s0_base_on': '35b074678a15b1eb',
    'gpt-oss|eval|eval-gptoss_final_s0_sft_off|gptoss_final_s0_sft_off': '12a34791fd4fbc8e',
    'gpt-oss|eval|eval-gptoss_final_s0_sft_on|gptoss_final_s0_sft_on': 'f078dc64ef3e71e1',
    'gpt-oss|eval|eval-gptoss_final_s1_base_off|gptoss_final_s1_base_off': '840c027d83459965',
    'gpt-oss|eval|eval-gptoss_final_s1_base_on|gptoss_final_s1_base_on': 'a60b7749f21de9c4',
    'gpt-oss|eval|eval-gptoss_final_s1_sft_off|gptoss_final_s1_sft_off': '3c8477885bfe20d0',
    'gpt-oss|eval|eval-gptoss_final_s1_sft_on|gptoss_final_s1_sft_on': '10901ce83e7b6818',
    'gpt-oss|eval|eval-gptoss_final_s2_base_off|gptoss_final_s2_base_off': '0c3c2d55e95a41c8',
    'gpt-oss|eval|eval-gptoss_final_s2_base_on|gptoss_final_s2_base_on': 'de4a7745e2c2cbc6',
    'gpt-oss|eval|eval-gptoss_final_s2_sft_off|gptoss_final_s2_sft_off': '0d805aee12fcd5bd',
    'gpt-oss|eval|eval-gptoss_final_s2_sft_on|gptoss_final_s2_sft_on': 'eac2952fb6897eae',
    'gpt-oss|ood|eval-gptoss_ood_gsm8k_n500_base_off|gptoss_ood_gsm8k_n500_base_off': '4f43349a19d737f2',
    'gpt-oss|ood|eval-gptoss_ood_gsm8k_n500_base_on|gptoss_ood_gsm8k_n500_base_on': '64988676a272a162',
    'gpt-oss|ood|eval-gptoss_ood_gsm8k_n500_sft_off|gptoss_ood_gsm8k_n500_sft_off': 'af01bea95aa307c7',
    'gpt-oss|ood|eval-gptoss_ood_gsm8k_n500_sft_on|gptoss_ood_gsm8k_n500_sft_on': 'cff3a7f7f27877ae',
    'gpt-oss|sft|gptoss-sft|train_sft_b200': '8d1b0c31be786bf4',
}
FAMILIES = {"gemma-e4b": "gemma4e4b", "gpt-oss": "gptoss"}


def plan(stage: str, **kw: Any) -> List[Dict[str, Any]]:
    params, _ = rm._make_args(stage=stage, **{**BASE, **kw})
    return rm.build_plan(stage, {**params, **rm._code_shas(rm.LOCAL_PROJECT_DIR)})


def steps(stage: str, **kw: Any) -> List[Dict[str, Any]]:
    out = []
    for s in plan(stage, **kw):
        out += s.get("arms", [])
        if "key" in s:
            out.append(s)
    return out


def fingerprints(fam: str, stage: str, **kw: Any) -> Dict[str, str]:
    return {f"{fam}|{stage}|{s['key']}|{s.get('stem') or s['fn']}": config_fingerprint(s["cfg"])
            for s in steps(stage, model_family=fam, **kw)}


class TestExistingConfigsUnchanged(unittest.TestCase):
    def test_data_sft_eval_ood_fingerprints_as_before(self) -> None:
        got: Dict[str, str] = {}
        for fam in FAMILIES:
            for stage in ("data", "sft", "eval", "ood"):
                got.update(fingerprints(fam, stage))
        self.assertEqual({k: v for k, v in got.items() if k in BEFORE}, BEFORE)
        self.assertEqual(set(BEFORE) - set(got), set())

    def test_base_arms_of_a_replay_tag_are_the_done_base_arms(self) -> None:
        for fam in FAMILIES:
            for stage in ("eval", "ood"):
                sft = {k.split("|", 2)[2]: v for k, v in fingerprints(fam, stage).items() if "_base_" in k}
                for tag in ("sftr", "sftr2"):
                    fps = fingerprints(fam, stage, model_tag=tag)
                    base = {k.split("|", 2)[2]: v for k, v in fps.items() if "_base_" in k}
                    self.assertEqual(base, sft, (fam, stage, tag))
                    self.assertTrue(any(f"_{tag}_on" in k for k in fps), (fam, stage, tag))


class TestReplayPlan(unittest.TestCase):
    def test_replay_steps_per_family(self) -> None:
        for fam, pre in FAMILIES.items():
            p = plan("replay", model_family=fam)
            self.assertEqual([s["fn"] for s in p], ["prep_replay_prompts", "eval_arms", "build_replay", "upload_file"])
            keys = [s.get("key") or [a["key"] for a in s["arms"]] for s in p]
            self.assertEqual(keys, [f"{pre}-replay-prompts", [f"replay-{pre}_replay_gsm8ktrain_n900_base_off"],
                                    f"{pre}-replay-build", f"upload-sft-replay-data-{pre}-Johndo3"])
            replay_dir = f"{rm.DATA}-{pre}-replay"
            arm = p[1]["arms"][0]
            self.assertEqual(arm["dir"], replay_dir)
            cfg = arm["cfg"]
            self.assertEqual((cfg["model_tag"], cfg["calc"], cfg["seeds"], cfg["max_new_tokens"], cfg["limit"]),
                             ("base", "off", [0], 4096, 900))
            self.assertEqual(cfg["records"], f"{replay_dir}/replay_prompts.jsonl")
            self.assertEqual(cfg["model_family"], fam)
            self.assertEqual(p[1]["requires"], [{"key": p[0]["key"], "cfg": p[0]["cfg"]}])
            self.assertEqual(p[2]["cfg"]["n_keep"], 600)
            self.assertEqual({r["key"] for r in p[2]["requires"]}, {arm["key"], "data-gemma4" if pre != "gptoss"
                                                                     else "data-gptoss"})
            self.assertEqual(p[3]["cfg"]["repo_id"], f"Johndo3/inline-calc-sft-{pre}-replay")
            self.assertEqual(p[3]["cfg"]["local"], f"{replay_dir}/sft_train_replay.{pre}.jsonl")
            self.assertTrue(p[3]["cfg"]["private"])

    def test_gemma_sizes_keep_their_own_replay_data(self) -> None:
        a = {s["key"] for s in steps("replay", model_family="gemma-e4b")}
        b = {s["key"] for s in steps("replay", model_family="gemma")}
        self.assertFalse(a & b)

    def test_prompts_do_not_depend_on_the_replay_code_digest(self) -> None:
        params, _ = rm._make_args(stage="replay", **{**BASE, "model_family": "gemma-e4b"})
        shas = rm._code_shas(rm.LOCAL_PROJECT_DIR)
        p1 = rm.build_plan("replay", {**params, **shas})
        p2 = rm.build_plan("replay", {**params, **shas, "replay_sha": "0" * 16})
        self.assertEqual(p1[0]["cfg"], p2[0]["cfg"])
        self.assertEqual(p1[1]["arms"][0]["cfg"], p2[1]["arms"][0]["cfg"])
        self.assertNotEqual(p1[2]["cfg"], p2[2]["cfg"])

    def test_mimo_refused(self) -> None:
        for stage, kw in (("replay", {}), ("val", {}), ("sft", {"model_tag": "sftr"}), ("eval", {"model_tag": "sftr2"}),
                          ("publish", {"model_tag": "sftr"})):
            with self.assertRaises(SystemExit, msg=(stage, kw)):
                plan(stage, **kw)
            with self.assertRaises(SystemExit, msg=(stage, kw)):
                plan(stage, model_family="mimo", **kw)


class TestReplaySFT(unittest.TestCase):
    def test_sftr_and_sftr2(self) -> None:
        for fam, pre in FAMILIES.items():
            build = plan("replay", model_family=fam)[2]
            got = {}
            for tag in ("sftr", "sftr2"):
                (s,) = plan("sft", model_family=fam, model_tag=tag)
                got[tag] = s
                self.assertEqual(s["key"], f"{pre}-{tag}")
                self.assertEqual(s["fn"], "train_sft_b200" if fam == "gpt-oss" else "train_sft")
                self.assertEqual(s["requires"], [{"key": build["key"], "cfg": build["cfg"]}])
                self.assertEqual(s["cfg"]["rows"], f"{rm.DATA}-{pre}-replay/sft_train_replay.{pre}.jsonl")
                self.assertEqual(rm._model_dir(tag, fam), f"{rm.CKPT}/{pre}-{tag}-merged")
            self.assertEqual(got["sftr"]["cfg"]["train_args"], [])
            self.assertEqual(got["sftr2"]["cfg"]["train_args"], ["--num_train_epochs=2"])
            strip = lambda c: {k: v for k, v in c.items() if k not in ("tag", "train_args")}  # noqa: E731
            self.assertEqual(strip(got["sftr"]["cfg"]), strip(got["sftr2"]["cfg"]))
            # Launched together they lock disjoint keys, and neither locks a replay or data step.
            k1, k2 = (set(rm._plan_keys(plan("sft", model_family=fam, model_tag=t))) for t in ("sftr", "sftr2"))
            self.assertFalse(k1 & k2)
            replay_keys = set(rm._plan_keys(plan("replay", model_family=fam)))
            self.assertFalse((k1 | k2) & replay_keys)
            (sft,) = plan("sft", model_family=fam)
            self.assertNotIn("tag", sft["cfg"])
            self.assertEqual(got["sftr"]["cfg"]["yaml_sha"], sft["cfg"]["yaml_sha"])

    def test_sft_recipe_epochs(self) -> None:
        # sftr keeps the recipe's epochs (steps scale with the rows); sftr2 trains 2, so sft must use more than 2.
        for fam in FAMILIES:
            text = (rm.LOCAL_PROJECT_DIR / rm.get_format(fam).sft_yaml).read_text()
            self.assertIn("\nnum_train_epochs: 3.0\n", text)
            self.assertNotIn("max_steps", text)

    def test_other_stages_with_a_replay_tag(self) -> None:
        q = [a["stem"] for a in steps("quickeval", model_family="gemma-e4b", model_tag="sftr")]
        self.assertEqual(q, ["gemma4e4b_quick_n15_sftr_off", "gemma4e4b_quick_n15_sftr_on"])
        ood = [a["stem"] for a in steps("ood", model_family="gpt-oss", model_tag="sftr2", ood_base=False)]
        self.assertEqual(ood, ["gptoss_ood_rephrased_n30_sftr2_off", "gptoss_ood_rephrased_n30_sftr2_on",
                               "gptoss_ood_gsm8k_n500_sftr2_off", "gptoss_ood_gsm8k_n500_sftr2_on"])
        (pub,) = plan("publish", model_family="gemma-e4b", model_tag="sftr2")
        self.assertEqual(pub["key"], "publish-gemma4e4b-sftr2-Johndo3")
        ev = [a["key"] for a in steps("eval", model_family="gemma-e4b", model_tag="sftr", eval_base_seeds=1)]
        self.assertEqual(ev, ["eval-gemma4e4b_final_s0_sftr_off", "eval-gemma4e4b_final_s0_sftr_on",
                              "eval-gemma4e4b_final_s1_sftr_off", "eval-gemma4e4b_final_s1_sftr_on",
                              "eval-gemma4e4b_final_s2_sftr_off", "eval-gemma4e4b_final_s2_sftr_on",
                              "eval-gemma4e4b_final_s0_base_off", "eval-gemma4e4b_final_s0_base_on"])


class TestValPlan(unittest.TestCase):
    def test_val_arms(self) -> None:
        for fam, pre in FAMILIES.items():
            p = plan("val", model_family=fam, model_tag="sftr")
            self.assertEqual(len(p), 2)
            geo, gsm = p
            self.assertEqual([a["stem"] for a in geo["arms"]], [f"{pre}_val_geo_n150_sftr_off", f"{pre}_val_geo_n150_sftr_on"])
            self.assertEqual([a["stem"] for a in gsm["arms"]],
                             [f"{pre}_val_gsm8ktrain_n200_sftr_off", f"{pre}_val_gsm8ktrain_n200_sftr_on"])
            for a in geo["arms"]:
                self.assertEqual((a["cfg"]["split"], a["cfg"]["per_tier"], a["cfg"]["max_new_tokens"]), ("val", 50, 30000))
                self.assertNotIn("test_set", a["cfg"])
            for a in gsm["arms"]:
                self.assertEqual((a["cfg"]["max_new_tokens"], a["cfg"]["limit"]), (4096, 200))
                self.assertEqual(a["cfg"]["records"], f"{rm.DATA}-{pre}-replay/val_gsm8k_train_prompts.jsonl")
                self.assertNotIn("test_set", a["cfg"])
            self.assertEqual(gsm["requires"][0]["key"], f"{pre}-replay-prompts")
            self.assertEqual(gsm["requires"][0]["cfg"], plan("replay", model_family=fam)[0]["cfg"])
            with_base = [a["key"] for s in plan("val", model_family=fam, model_tag="sftr", val_base=True)
                         for a in s["arms"]]
            self.assertEqual(len(with_base), 8)
            self.assertIn(f"val-{pre}_val_gsm8ktrain_n200_base_on", with_base)
            self.assertEqual(len(plan("val", model_family=fam, model_tag="base", val_base=True)), 2)

    def test_val_tags_run_in_parallel(self) -> None:
        keys = [set(rm._plan_keys(plan("val", model_family="gemma-e4b", model_tag=t))) for t in ("sft", "sftr", "sftr2")]
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])


class TestEvalArmCommand(unittest.TestCase):
    """The evaluator command a step config produces (no GPU: _begin/_run/_finish stubbed)."""

    def run_arm(self, arm: Dict[str, Any], tmp: str) -> List[str]:
        cmds: List[List[str]] = []
        saved = rm._begin, rm._run, rm._finish, rm.EVALS
        rm._begin = lambda key, cfg, force: "fp"
        rm._run = lambda cmd, opts, progress_paths=(): cmds.append(cmd)
        rm._finish = lambda *a, **k: None
        rm.EVALS = tmp
        try:
            arm = {**arm, "dir": tmp} if "dir" in arm else arm
            (Path(tmp) / f"{arm['stem']}.json").write_text(json.dumps({"accuracy": None}))
            rm._eval_arm(arm, False, {"batch_size": 0})
        finally:
            rm._begin, rm._run, rm._finish, rm.EVALS = saved
        return cmds[0]

    def test_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gen = plan("replay", model_family="gemma-e4b")[1]["arms"][0]
            cmd = self.run_arm(gen, tmp)
            self.assertEqual(cmd[cmd.index("--records-jsonl") + 1], gen["cfg"]["records"])
            self.assertNotIn("--limit", cmd)
            self.assertNotIn("--test-set", cmd)
            self.assertEqual(cmd[cmd.index("--model") + 1], "google/gemma-4-E4B-it")
            self.assertEqual(cmd[cmd.index("--calc") + 1], "off")
            self.assertEqual(cmd[cmd.index("--max-new-tokens") + 1], "4096")
            self.assertIn(f"{tmp}/{gen['stem']}.jsonl", cmd)
            geo = plan("val", model_family="gpt-oss", model_tag="sftr2")[0]["arms"][1]
            cmd = self.run_arm(geo, tmp)
            self.assertEqual(cmd[cmd.index("--split") + 1:cmd.index("--split") + 4], ["val", "--per-tier", "50"])
            self.assertEqual(cmd[cmd.index("--model") + 1], f"{rm.CKPT}/gptoss-sftr2-merged")
            final = plan("eval", model_family="gpt-oss")[0]["arms"][1]
            cmd = self.run_arm(final, tmp)
            self.assertFalse({"--split", "--records-jsonl", "--test-set", "--limit"} & set(cmd))


if __name__ == "__main__":
    unittest.main(verbosity=2)
