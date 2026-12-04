"""MiMo launch plans unchanged by the model families, and the plans of gpt-oss / Gemma 4 (run_modal.build_plan).

The MiMo fingerprints below were recorded on branch `work` before model_formats.py existed: every MiMo step key, result
stem and step-config fingerprint (hence every DONE marker and result file) must stay exactly as it was. The gpucheck
step is left out on purpose: its key carries a digest of the evaluator code (GPUCHECK_FILES), so any code change gives
a fresh self-check, by design. Needs the `modal` package importable (no Modal calls).
"""

from __future__ import annotations

import unittest
from typing import Any, Dict

try:
    import run_modal as rm
except ImportError as e:  # pragma: no cover - modal not installed in this interpreter
    raise unittest.SkipTest(f"run_modal not importable: {e}")

from run_state import config_fingerprint

BASE = dict(hf_user="Johndo3", round_idx=1, model_tag="sft", smoke_per_tier=2, calib_per_tier=10, force=False,
            public=False, stall_min=15.0, commit_min=5.0, timeout_min=0, batch_size=0, hold_min=0.0, trial_steps=50,
            quick_per_tier=15, ood_base=True, ood_per_tier=15, ood_gsm8k_n=100, eval_ood=True, eval_base_seeds=3)
STAGES = ("smoke", "calib", "data", "sft", "sft-trial", "grpo", "quickeval", "ood", "eval", "publish", "all")
FAMILY_STAGES = ("smoke", "calib", "data", "sft", "sft-trial", "quickeval", "ood", "eval", "publish")

# stage|step key|result stem or step function -> config fingerprint, as on branch `work` (including 01363ab9 deg-angles-v2).
MIMO_WORK = {
    'all|data|prep_data': '39fd41b2a2ba2523',
    'all|eval-base_off|base_off': '2c8e0920b5948346',
    'all|eval-base_on|base_on': 'ff8f57fc2549ddc3',
    'all|eval-grpo-r1_off|grpo-r1_off': '9c1993d0a5cf1f13',
    'all|eval-grpo-r1_on|grpo-r1_on': 'f70d0ac5d9f28d7f',
    'all|grpo-r1|grpo_train': '7190ea8579e3d485',
    'all|rollouts-r1|grpo_rollouts': '5cb045f88d2fc9af',
    'all|sft|train_sft': 'e2292c6a77d9d170',
    'all|upload-grpo-r1-Johndo3|upload_file': 'f0379cf0e85565b7',
    'all|upload-sft-data-Johndo3|upload_file': '0fcb722b223f7c8a',
    'calib|calib-calib_n10_rtxpro6000_base_off|calib_n10_rtxpro6000_base_off': '1fe05859bbeab32b',
    'calib|calib-calib_n10_rtxpro6000_base_on|calib_n10_rtxpro6000_base_on': 'edbe757b74e1a651',
    'data|data|prep_data': '39fd41b2a2ba2523',
    'data|upload-sft-data-Johndo3|upload_file': '0fcb722b223f7c8a',
    'eval|eval-final_s0_base_off|final_s0_base_off': 'c8fd15b8458cd0a8',
    'eval|eval-final_s0_base_on|final_s0_base_on': 'd1bbe1ca36313aef',
    'eval|eval-final_s0_sft_off|final_s0_sft_off': '226f40f14c326160',
    'eval|eval-final_s0_sft_on|final_s0_sft_on': 'f9f92d95ffb91a98',
    'eval|eval-final_s1_base_off|final_s1_base_off': 'bba250228ddccb12',
    'eval|eval-final_s1_base_on|final_s1_base_on': 'b6af6f8690858724',
    'eval|eval-final_s1_sft_off|final_s1_sft_off': 'e20db93e7f3677b8',
    'eval|eval-final_s1_sft_on|final_s1_sft_on': '3408a04d02879ac5',
    'eval|eval-final_s2_base_off|final_s2_base_off': '85550ddd283cca61',
    'eval|eval-final_s2_base_on|final_s2_base_on': 'ecff957d5129bd29',
    'eval|eval-final_s2_sft_off|final_s2_sft_off': '78d94ea30969bdc4',
    'eval|eval-final_s2_sft_on|final_s2_sft_on': '87a74d7de6bd574c',
    'eval|eval-ood_gsm8k_n100_base_off|ood_gsm8k_n100_base_off': '15f9bdfad1cc57cf',
    'eval|eval-ood_gsm8k_n100_base_on|ood_gsm8k_n100_base_on': '847dc294d623bb5a',
    'eval|eval-ood_gsm8k_n100_sft_off|ood_gsm8k_n100_sft_off': '36f38d752723a02c',
    'eval|eval-ood_gsm8k_n100_sft_on|ood_gsm8k_n100_sft_on': 'c65e5e63454b05d9',
    'eval|eval-ood_rephrased_n15_base_off|ood_rephrased_n15_base_off': 'f452644635a7d114',
    'eval|eval-ood_rephrased_n15_base_on|ood_rephrased_n15_base_on': '09af4e7d90ede1e8',
    'eval|eval-ood_rephrased_n15_sft_off|ood_rephrased_n15_sft_off': '9e57f3bbec5ba7c6',
    'eval|eval-ood_rephrased_n15_sft_on|ood_rephrased_n15_sft_on': '371ab8ba93995895',
    'grpo|grpo-r1|grpo_train': '7190ea8579e3d485',
    'grpo|rollouts-r1|grpo_rollouts': '5cb045f88d2fc9af',
    'grpo|upload-grpo-r1-Johndo3|upload_file': 'f0379cf0e85565b7',
    'ood|eval-ood_gsm8k_n100_base_off|ood_gsm8k_n100_base_off': '15f9bdfad1cc57cf',
    'ood|eval-ood_gsm8k_n100_base_on|ood_gsm8k_n100_base_on': '847dc294d623bb5a',
    'ood|eval-ood_gsm8k_n100_sft_off|ood_gsm8k_n100_sft_off': '36f38d752723a02c',
    'ood|eval-ood_gsm8k_n100_sft_on|ood_gsm8k_n100_sft_on': 'c65e5e63454b05d9',
    'ood|eval-ood_rephrased_n15_base_off|ood_rephrased_n15_base_off': 'f452644635a7d114',
    'ood|eval-ood_rephrased_n15_base_on|ood_rephrased_n15_base_on': '09af4e7d90ede1e8',
    'ood|eval-ood_rephrased_n15_sft_off|ood_rephrased_n15_sft_off': '9e57f3bbec5ba7c6',
    'ood|eval-ood_rephrased_n15_sft_on|ood_rephrased_n15_sft_on': '371ab8ba93995895',
    'publish|publish-sft-Johndo3|publish': '251a34ee57f2a512',
    'quickeval|eval-quick_n15_sft_off|quick_n15_sft_off': 'afb9438f9f5e9aee',
    'quickeval|eval-quick_n15_sft_on|quick_n15_sft_on': '9d9c1ffb59c3e90e',
    'sft-trial|sft-trial-eval-sfttrial_sft-trial_off|sfttrial_sft-trial_off': 'bc1a98e55d14a66c',
    'sft-trial|sft-trial-eval-sfttrial_sft-trial_on|sfttrial_sft-trial_on': '1f0f4f7590931e35',
    'sft-trial|sft-trial|train_sft_trial': '91559e707018999b',
    'sft|sft|train_sft': 'e2292c6a77d9d170',
    'smoke|smoke-smoke_n2_rtxpro6000_base_off|smoke_n2_rtxpro6000_base_off': 'd6eece875e40dee4',
    'smoke|smoke-smoke_n2_rtxpro6000_base_on|smoke_n2_rtxpro6000_base_on': '13fdabccd1fbed8c',
}
MIMO_PATHS_WORK = {'APP': 'halo-inline-calc-rtxpro6000', 'BASE_MODEL': 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B', 'DATA': '/mnt/halo/inline_calc/data', 'base': 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B', 'batch': 32, 'sft': '/mnt/halo/inline_calc/checkpoints/sft-merged'}


def plan(stage: str, **kw: Any):
    params, _ = rm._make_args(stage=stage, **{**BASE, **kw})
    return rm.build_plan(stage, {**params, **rm._code_shas(rm.LOCAL_PROJECT_DIR)})


def fingerprints(stage: str, **kw: Any) -> Dict[str, str]:
    out = {}
    for s in plan(stage, **kw):
        for a in s.get("arms", []):
            out[f"{stage}|{a['key']}|{a['stem']}"] = config_fingerprint(a["cfg"])
        if "key" in s:
            out[f"{stage}|{s['key']}|{s['fn']}"] = config_fingerprint(s["cfg"])
    return out


def all_steps(stage: str, **kw: Any):
    for s in plan(stage, **kw):
        yield from s.get("arms", [])
        if "key" in s:
            yield s


class TestMimoUnchanged(unittest.TestCase):
    def test_plan_fingerprints_equal_branch_work(self) -> None:
        got: Dict[str, str] = {}
        for stage in STAGES:
            got.update(fingerprints(stage))
            got.update(fingerprints(stage, model_family="mimo"))  # explicit default: same plan
        self.assertEqual(got, MIMO_WORK)

    def test_paths_and_batch_size(self) -> None:
        expected = {k: v for k, v in MIMO_PATHS_WORK.items() if k != "APP"}
        self.assertEqual({"sft": rm._model_dir("sft"), "base": rm._model_dir("base"), "DATA": rm.DATA,
                          "batch": rm._batch_size({}), "BASE_MODEL": rm.BASE_MODEL}, expected)

    def test_app_separate_from_work(self) -> None:
        # A deploy of this branch must never replace the app the submitted MiMo pipeline spawns its steps from.
        self.assertNotEqual(rm.APP_NAME, MIMO_PATHS_WORK["APP"])
        # The on-policy branch deploys its own app beside the multi-model one (test_onpolicy_plan.py).
        self.assertTrue(rm.APP_NAME.startswith("halo-inline-calc-op-"))

    def test_mimo_configs_name_no_family(self) -> None:
        for stage in STAGES:
            for s in all_steps(stage):
                self.assertNotIn("model_family", s["cfg"])
                self.assertNotIn("data_key", s["cfg"])


class TestOtherFamilies(unittest.TestCase):
    PREFIX = {"gpt-oss": "gptoss", "gemma": "gemma4", "gemma-e4b": "gemma4e4b"}

    def test_keys_stems_and_configs_never_collide_with_mimo(self) -> None:
        mimo_keys = {k.split("|")[1] for k in MIMO_WORK} | {k.split("|")[2] for k in MIMO_WORK}
        for fam, pre in self.PREFIX.items():
            for stage in FAMILY_STAGES:
                for s in all_steps(stage, model_family=fam):
                    self.assertNotIn(s["key"], mimo_keys, (fam, stage))
                    if "stem" in s:
                        self.assertTrue(s["stem"].startswith(pre + "_"), s["stem"])
                    if stage != "data" and s.get("fn") != "upload_file":
                        self.assertEqual(s["cfg"]["model_family"], fam)

    def test_budgets_and_gpus(self) -> None:
        budgets = {"gpt-oss": 30000, "gemma": 8000, "gemma-e4b": 30000}
        for fam, budget in budgets.items():
            arms = [a for a in all_steps("eval", model_family=fam) if "stem" in a]
            self.assertTrue(arms)
            self.assertTrue(all(a["cfg"]["max_new_tokens"] == budget for a in arms))
            sft = [s for s in plan("sft", model_family=fam)]
            self.assertEqual(sft[0]["fn"], "train_sft_b200" if fam == "gpt-oss" else "train_sft")
            trial = plan("sft-trial", model_family=fam)[0]
            self.assertEqual(trial["fn"], "train_sft_trial_b200" if fam == "gpt-oss" else "train_sft_trial")

    def test_gemma_sizes_share_the_data_step_and_dataset(self) -> None:
        def data(fam):
            return {s["key"]: (s["cfg"].get("repo_id"), config_fingerprint(s["cfg"]))
                    for s in plan("data", model_family=fam)}
        self.assertEqual(data("gemma"), data("gemma-e4b"))
        self.assertIn("Johndo3/inline-calc-sft-gemma4", {v[0] for v in data("gemma").values()})
        self.assertIn("Johndo3/inline-calc-sft-gptoss", {v[0] for v in data("gpt-oss").values()})

    def test_publish_repo_and_model_dirs(self) -> None:
        self.assertEqual(rm._model_dir("sft", "gpt-oss"), f"{rm.CKPT}/gptoss-sft-merged")
        self.assertEqual(rm._model_dir("base", "gemma-e4b"), "google/gemma-4-E4B-it")
        self.assertEqual(rm._batch_size({}, rm.get_format("gemma")), 10)
        self.assertEqual(rm._batch_size({"batch_size": 7}, rm.get_format("gemma")), 7)
        pub = plan("publish", model_family="gemma-e4b")[0]
        self.assertEqual(pub["key"], "publish-gemma4e4b-sft-Johndo3")

    def test_mimo_only_stages_refused(self) -> None:
        for stage in ("grpo", "all", "gpucheck"):
            with self.assertRaises(SystemExit):
                plan(stage, model_family="gpt-oss")
        with self.assertRaises(SystemExit):
            plan("eval", model_family="llama")


if __name__ == "__main__":
    unittest.main(verbosity=2)
