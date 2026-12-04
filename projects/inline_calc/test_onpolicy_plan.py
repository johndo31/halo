"""Launch plans of the on-policy rows (`--stage onpolicy`), the `rft` / `rftr` SFT tags and their eval stages
(run_modal.build_plan), the on-policy recipe's difference to the gpt-oss recipe, the separate Modal app, and every
existing plan of every family pinned as it was before on-policy rows existed.

Needs the `modal` package importable (no Modal calls). Run from projects/inline_calc:
    python test_onpolicy_plan.py
"""

from __future__ import annotations

import hashlib
import json
import re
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
            quick_per_tier=15, ood_base=True, ood_per_tier=30, ood_gsm8k_n=500, eval_ood=True, eval_base_seeds=3)

# Every step of every family's existing plans (MiMo, gemma, gemma-e4b, gpt-oss incl. replay, sftr, sftr2 and val):
# family -> (number of steps and arms, digest of their keys, stems and config fingerprints, with the fingerprints of
# what each requires), recorded on multi-model 46372d3c before on-policy rows existed.
EXISTING = {"gemma": (129, "69182601b0576575"), "gemma-e4b": (129, "9d46735808d76354"),
            "gpt-oss": (129, "b16d2efb3762e1dd"), "mimo": (54, "72d6618f6f574007")}
GPTOSS_YAML_SHA = "2e41bda012166521"  # sft_gptoss_20b.yaml, unchanged (part of the sft / sftr step configs)


def existing_cases(fam: str) -> List[Any]:
    stages = ["smoke", "calib", "data", "sft", "sft-trial", "quickeval", "ood", "eval", "publish"]
    if fam == "mimo":
        return [(st, {}) for st in (*stages, "grpo", "all")]
    cases = [(st, {}) for st in stages] + [("replay", {})]
    for tag in ("sftr", "sftr2"):
        cases += [(st, {"model_tag": tag}) for st in ("sft", "eval", "ood", "quickeval", "publish", "val")]
    return cases + [("val", {"model_tag": "sft", "val_base": True}), ("val", {"model_tag": "base"})]


def plan(stage: str, **kw: Any) -> List[Dict[str, Any]]:
    params, _ = rm._make_args(stage=stage, **{**BASE, **kw})
    return rm.build_plan(stage, {**params, **rm._code_shas(rm.LOCAL_PROJECT_DIR)})


def snapshot(fam: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for stage, kw in existing_cases(fam):
        for s in plan(stage, model_family=fam, **kw):
            for a in list(s.get("arms", [])) + ([s] if "key" in s else []):
                req = ""
                if a is s or "requires" in s:
                    req = "|req:" + ",".join(config_fingerprint(r["cfg"]) for r in s.get("requires", []))
                out[f"{fam}|{stage}|{kw.get('model_tag', '')}|{a['key']}|{a.get('stem') or a['fn']}"] = \
                    config_fingerprint(a["cfg"]) + req
    return out


def keys(p: List[Dict[str, Any]]) -> List[Any]:
    return [s.get("key") or [a["key"] for a in s["arms"]] for s in p]


class TestExistingPlansUnchanged(unittest.TestCase):
    def test_every_existing_fingerprint_as_before(self) -> None:
        for fam, (n, digest) in EXISTING.items():
            snap = snapshot(fam)
            self.assertEqual(len(snap), n, fam)
            self.assertEqual(hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()[:16], digest, fam)

    def test_new_params_do_not_reach_existing_configs(self) -> None:
        for stage, kw in existing_cases("gpt-oss"):
            a = plan(stage, model_family="gpt-oss", **kw)
            b = plan(stage, model_family="gpt-oss", onpolicy_n=300, onpolicy_k=5, onpolicy_with_replay=True, **kw)
            self.assertEqual(a, b, (stage, kw))

    def test_existing_steps_stay_sequential(self) -> None:
        # Only the onpolicy rollout step spawns one container per arm; every existing step runs as before.
        for fam in EXISTING:
            for stage, kw in existing_cases(fam):
                self.assertFalse(any(s.get("parallel") for s in plan(stage, model_family=fam, **kw)), (fam, stage))

    def test_gptoss_recipe_unchanged(self) -> None:
        self.assertEqual(rm._code_shas(rm.LOCAL_PROJECT_DIR)["yaml_shas"]["sft_gptoss_20b.yaml"], GPTOSS_YAML_SHA)


class TestApp(unittest.TestCase):
    def test_own_app(self) -> None:
        gpu = rm.GPU_TAG.rstrip("_")
        self.assertEqual(rm.APP_NAME, f"halo-inline-calc-op-{gpu}")
        self.assertNotEqual(rm.APP_NAME, f"halo-inline-calc-{gpu}")  # the MiMo pipeline (branch work)
        self.assertNotEqual(rm.APP_NAME, f"halo-inline-calc-mm-{gpu}")  # the multi-model branch
        self.assertEqual(rm.LOCK_DICT_NAME, "halo-inline-calc-locks")  # locks and markers stay shared

    def test_new_keys_collide_with_no_existing_key(self) -> None:
        existing = set()
        for fam in EXISTING:
            existing |= {k.split("|")[3] for k in snapshot(fam)}
        new = set()
        for stage, kw in (("onpolicy", {"onpolicy_with_replay": True}), ("sft", {"model_tag": "rft"}),
                          ("sft", {"model_tag": "rftr"}), ("val", {"model_tag": "rft"}),
                          ("quickeval", {"model_tag": "rft"}), ("publish", {"model_tag": "rft"})):
            new |= set(rm._plan_keys(plan(stage, model_family="gpt-oss", **kw)))
        self.assertFalse(new & existing)
        # The base arms of eval / ood under rft are the existing (shared, lock-protected) ones.
        for stage in ("eval", "ood"):
            ks = set(rm._plan_keys(plan(stage, model_family="gpt-oss", model_tag="rft")))
            self.assertEqual({k for k in ks if "_base_" in k},
                             {k for k in rm._plan_keys(plan(stage, model_family="gpt-oss")) if "_base_" in k})
            self.assertFalse({k for k in ks if "_rft_" in k} & existing)


class TestOnpolicyPlan(unittest.TestCase):
    def test_steps_and_configs(self) -> None:
        p = plan("onpolicy", model_family="gpt-oss")
        d = f"{rm.DATA}-gptoss-onpolicy"
        self.assertEqual([s["fn"] for s in p], ["prep_onpolicy_prompts", "eval_arms", "build_onpolicy",
                                                "upload_file"])
        self.assertEqual(keys(p), ["gptoss-onpolicy-prompts",
                                   [f"onpolicy-gptoss_onpolicy_geotrain_n600_s{s}_base_on" for s in range(3)],
                                   "gptoss-onpolicy-build", "upload-sft-rft-data-gptoss-Johndo3"])
        # One step whose arms are the seeds, each in its own GPU container at once (run_modal._run_parallel).
        step = p[1]
        self.assertEqual((step["kind"], step["parallel"]), ("onpolicy", True))
        self.assertEqual(step["requires"], [{"key": p[0]["key"], "cfg": p[0]["cfg"]}])
        (eval_main,) = [a for a in plan("eval", model_family="gpt-oss")[3]["arms"] if a["cfg"]["calc"] == "on"]
        for s, arm in enumerate(step["arms"]):
            cfg = arm["cfg"]
            self.assertEqual(arm["dir"], d)
            self.assertEqual((cfg["model_tag"], cfg["calc"], cfg["seeds"], cfg["limit"], cfg["max_new_tokens"]),
                             ("base", "on", [s], 600, 30000))
            self.assertEqual(cfg["records"], f"{d}/onpolicy_prompts_n600.jsonl")
            # The eval protocol, repeat guard and calculator semantics of the main calc-on eval arm.
            for k in ("eval_protocol", "calc_repeat_guard", "calc_repeat_limit", "calc_semantics", "model_family",
                      "formats_sha"):
                self.assertEqual(cfg[k], eval_main["cfg"][k], k)
        self.assertEqual(p[0]["requires"], [{"key": "data-gptoss", "cfg": plan("data", model_family="gpt-oss")[0]["cfg"]}])
        self.assertEqual((p[0]["cfg"]["n"], p[0]["cfg"]["source"]), (600, "geo-train-sft-rows"))
        build = p[2]
        self.assertEqual([r["key"] for r in build["requires"]], [a["key"] for a in step["arms"]])
        self.assertEqual((build["cfg"]["k"], build["cfg"]["n"], build["cfg"]["max_repeated_calc"],
                          build["cfg"]["sft_yaml"]), (3, 600, 3, "sft_gptoss_20b_onpolicy.yaml"))
        up = p[3]["cfg"]
        self.assertEqual((up["repo_id"], up["local"], up["private"]),
                         ("Johndo3/inline-calc-sft-gptoss-onpolicy", f"{d}/rft_train.gptoss.jsonl", True))
        self.assertEqual(p[3]["requires"], [{"key": build["key"], "cfg": build["cfg"]}])
        self.assertNotIn("upload_file", [s["fn"] for s in plan("onpolicy", model_family="gpt-oss", hf_user="")])

    def test_cheaper_option_and_seeds_add_steps(self) -> None:
        p = plan("onpolicy", model_family="gpt-oss", onpolicy_k=2, onpolicy_n=500)
        self.assertEqual(keys(p)[1], ["onpolicy-gptoss_onpolicy_geotrain_n500_s0_base_on",
                                      "onpolicy-gptoss_onpolicy_geotrain_n500_s1_base_on"])
        # A third seed later adds an arm; the first two keep their keys and configs (done arms are skipped).
        p3 = plan("onpolicy", model_family="gpt-oss", onpolicy_k=3, onpolicy_n=500)
        self.assertEqual(p3[1]["arms"][:2], p[1]["arms"])
        for bad in ({"onpolicy_n": 0}, {"onpolicy_n": 1201}, {"onpolicy_k": 0}):
            with self.assertRaises(SystemExit, msg=bad):
                plan("onpolicy", model_family="gpt-oss", **{"onpolicy_n": 600, "onpolicy_k": 3, **bad})

    def test_rollouts_do_not_depend_on_the_onpolicy_code_digest(self) -> None:
        params, _ = rm._make_args(stage="onpolicy", **{**BASE, "model_family": "gpt-oss"})
        shas = rm._code_shas(rm.LOCAL_PROJECT_DIR)
        p1 = rm.build_plan("onpolicy", {**params, **shas})
        p2 = rm.build_plan("onpolicy", {**params, **shas, "onpolicy_sha": "0" * 16})
        self.assertEqual(p1[:2], p2[:2])
        self.assertNotEqual(p1[2]["cfg"], p2[2]["cfg"])

    def test_with_replay(self) -> None:
        p = plan("onpolicy", model_family="gpt-oss", onpolicy_with_replay=True)
        self.assertEqual(keys(p)[2:], ["gptoss-onpolicy-build", "gptoss-rftr-build", "upload-sft-rft-data-gptoss-Johndo3",
                                       "upload-sft-rftr-data-gptoss-Johndo3"])
        replay_build = plan("replay", model_family="gpt-oss")[2]
        self.assertEqual(p[3]["requires"], [{"key": p[2]["key"], "cfg": p[2]["cfg"]},
                                            {"key": replay_build["key"], "cfg": replay_build["cfg"]}])
        self.assertEqual(p[5]["cfg"]["repo_id"], "Johndo3/inline-calc-sft-gptoss-onpolicy-replay")

    def test_refused_for_other_families(self) -> None:
        for fam in ("mimo", "gemma", "gemma-e4b"):
            for stage, kw in (("onpolicy", {}), ("sft", {"model_tag": "rft"}), ("sft", {"model_tag": "rftr"}),
                              ("eval", {"model_tag": "rft"}), ("val", {"model_tag": "rft"}),
                              ("publish", {"model_tag": "rft"})):
                with self.assertRaises(SystemExit, msg=(fam, stage, kw)):
                    plan(stage, model_family=fam, **kw)


class TestRftSFT(unittest.TestCase):
    def test_rft_and_rftr(self) -> None:
        op = plan("onpolicy", model_family="gpt-oss", onpolicy_with_replay=True)
        builds = {"rft": op[2], "rftr": op[3]}
        shas = rm._code_shas(rm.LOCAL_PROJECT_DIR)
        for tag, rows in (("rft", "rft_train.gptoss.jsonl"), ("rftr", "sft_train_rftr.gptoss.jsonl")):
            (s,) = plan("sft", model_family="gpt-oss", model_tag=tag)
            self.assertEqual((s["key"], s["fn"], s["kind"]), (f"gptoss-{tag}", "train_sft_b200", "sft"))
            self.assertEqual(s["requires"], [{"key": builds[tag]["key"], "cfg": builds[tag]["cfg"]}])
            self.assertEqual(s["cfg"]["rows"], f"{rm.DATA}-gptoss-onpolicy/{rows}")
            self.assertEqual((s["cfg"]["sft_yaml"], s["cfg"]["yaml_sha"], s["cfg"]["train_args"]),
                             ("sft_gptoss_20b_onpolicy.yaml", shas["onpolicy_yaml_sha"], []))
            self.assertEqual(rm._model_dir(tag, "gpt-oss"), f"{rm.CKPT}/gptoss-{tag}-merged")
            self.assertEqual(rm._plan_keys([s]), [f"gptoss-{tag}"])
        # The rows must come from the same K / n as the onpolicy stage: another choice is another requirement.
        (other,) = plan("sft", model_family="gpt-oss", model_tag="rft", onpolicy_k=2, onpolicy_n=500)
        self.assertNotEqual(other["requires"][0]["cfg"], builds["rft"]["cfg"])

    def test_train_uses_the_onpolicy_recipe(self) -> None:
        (s,) = plan("sft", model_family="gpt-oss", model_tag="rft")
        calls: List[Any] = []
        saved = (rm._ensure_dirs, rm._begin, rm._render_config, rm._train_and_merge, rm._restore_eos, rm._finish,
                 rm.summarize_training_dir)
        rm._ensure_dirs = lambda: None
        rm._begin = lambda key, cfg, force: "fp"
        rm._render_config = lambda src, dst, rows: calls.append(("render", src, dst, rows)) or dst
        rm._train_and_merge = lambda key, cfg, fp, cmd, lora, merged, opts: calls.append(("train", cmd, lora, merged))
        rm._restore_eos = lambda merged, fmt: None
        rm._finish = lambda *a, **k: None
        rm.summarize_training_dir = lambda d: {}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rows = Path(tmp) / "rft.jsonl"
                rows.write_text("{}\n")
                rm._train_sft(s["key"], {**s["cfg"], "rows": str(rows)}, False, {})
                with self.assertRaises(RuntimeError):  # rows missing: refused before training
                    rm._train_sft(s["key"], {**s["cfg"], "rows": f"{tmp}/missing.jsonl"}, False, {})
        finally:
            (rm._ensure_dirs, rm._begin, rm._render_config, rm._train_and_merge, rm._restore_eos, rm._finish,
             rm.summarize_training_dir) = saved
        self.assertEqual(calls[0][1:3], ("sft_gptoss_20b_onpolicy.yaml", f"{rm.CONFIGS}/gptoss-rft.yaml"))
        self.assertEqual(calls[1][2:], (f"{rm.CKPT}/gptoss-rft-lora", f"{rm.CKPT}/gptoss-rft-merged"))


class TestRftEvalStages(unittest.TestCase):
    def test_val_ood_eval_publish(self) -> None:
        geo, gsm = plan("val", model_family="gpt-oss", model_tag="rft")
        self.assertEqual([a["stem"] for a in geo["arms"] + gsm["arms"]],
                         ["gptoss_val_geo_n150_rft_off", "gptoss_val_geo_n150_rft_on",
                          "gptoss_val_gsm8ktrain_n200_rft_off", "gptoss_val_gsm8ktrain_n200_rft_on"])
        self.assertEqual(gsm["requires"][0]["key"], "gptoss-replay-prompts")
        ood = [a["stem"] for s in plan("ood", model_family="gpt-oss", model_tag="rft", ood_base=False) for a in s["arms"]]
        self.assertEqual(ood, ["gptoss_ood_rephrased_n30_rft_off", "gptoss_ood_rephrased_n30_rft_on",
                               "gptoss_ood_gsm8k_n500_rft_off", "gptoss_ood_gsm8k_n500_rft_on"])
        ev = [a["stem"] for s in plan("eval", model_family="gpt-oss", model_tag="rft", eval_ood=False) for a in s["arms"]]
        self.assertEqual(ev[:6], [f"gptoss_final_s{s}_rft_{c}" for s in range(3) for c in ("off", "on")])
        self.assertEqual(len(ev), 12)
        # Base arms: the very keys and configs of the sft plan (already done arms are skipped).
        for stage in ("eval", "ood"):
            base = lambda tag: {a["key"]: config_fingerprint(a["cfg"])  # noqa: E731
                                for s in plan(stage, model_family="gpt-oss", model_tag=tag) for a in s["arms"]
                                if "_base_" in a["key"]}
            self.assertEqual(base("rft"), base("sft"))
        (pub,) = plan("publish", model_family="gpt-oss", model_tag="rft")
        self.assertEqual(pub["key"], "publish-gptoss-rft-Johndo3")
        self.assertEqual(f"{rm.get_format('gpt-oss').hf_model_prefix}-rft", "inline-calc-gptoss-20b-rft")

    def test_rollout_command(self) -> None:
        arm = plan("onpolicy", model_family="gpt-oss")[1]["arms"][1]
        cmds: List[List[str]] = []
        saved = rm._begin, rm._run, rm._finish
        rm._begin = lambda key, cfg, force: "fp"
        rm._run = lambda cmd, opts, progress_paths=(): cmds.append(cmd)
        rm._finish = lambda *a, **k: None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / f"{arm['stem']}.json").write_text(json.dumps({"accuracy": None}))
                rm._eval_arm({**arm, "dir": tmp}, False, {"batch_size": 0})
        finally:
            rm._begin, rm._run, rm._finish = saved
        cmd = cmds[0]
        get = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
        self.assertEqual((get("--model"), get("--model-family"), get("--calc"), get("--seeds"), get("--max-new-tokens"),
                          get("--calc-repeat-limit"), get("--batch-size")),
                         ("openai/gpt-oss-20b", "gpt-oss", "on", "1", "30000", "2", "16"))
        self.assertEqual(get("--records-jsonl"), arm["cfg"]["records"])
        self.assertFalse({"--limit", "--split", "--test-set", "--train-phrasing"} & set(cmd))


def yaml_blocks(path: Path) -> Dict[str, str]:
    """Top-level key -> its value text (nested lines included), comments and blank lines dropped (no PyYAML here)."""
    out: Dict[str, str] = {}
    key = None
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"^([A-Za-z_][\w]*):(.*)$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(2).split(" #")[0].strip()
        else:
            out[key] += "\n" + line.split(" #")[0].rstrip()
    return out


class TestOnpolicyRecipe(unittest.TestCase):
    def test_only_the_intended_fields_differ(self) -> None:
        a = yaml_blocks(rm.LOCAL_PROJECT_DIR / "sft_gptoss_20b.yaml")
        b = yaml_blocks(rm.LOCAL_PROJECT_DIR / rm.ONPOLICY_YAML)
        self.assertEqual(set(a), set(b))
        diff = {k for k in a if a[k] != b[k]}
        self.assertEqual(diff, {"max_length", "per_device_train_batch_size", "per_device_eval_batch_size",
                                "gradient_accumulation_steps", "dataset", "output_dir"})
        self.assertEqual((b["max_length"], b["per_device_train_batch_size"], b["gradient_accumulation_steps"],
                          b["per_device_eval_batch_size"], b["num_train_epochs"]), ("16384", "1", "16", "1", "3.0"))
        eff = lambda y: int(y["per_device_train_batch_size"]) * int(y["gradient_accumulation_steps"])  # noqa: E731
        self.assertEqual(eff(a), eff(b))
        self.assertEqual(b["dataset"], "\n- Johndo3/inline-calc-sft-gptoss-onpolicy")
        self.assertNotIn("max_steps", b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
