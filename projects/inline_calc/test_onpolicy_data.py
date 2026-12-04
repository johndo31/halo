"""CPU tests of onpolicy_data.py (stdlib only): the prompt subset (the template rows' own prompts), the recheck count,
rollout -> native gpt-oss row (harmony round trip, calculator text kept), the per-prompt selection (shortest valid
correct rollout, tie-breaks, recheck cap, length drop, coverage), the build and rftr mix, and select_variant.py with
rft. With torch, transformers and Halo (the image), a selected row also renders under the real template as the eval
prompt plus the native completion.

Run (from projects/inline_calc): python3 test_onpolicy_data.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import generate_dataset
import geo_bench
import model_formats as mf
import onpolicy_data as od
import replay_data as rd
import select_variant as sv
from train_phrasing import training_prompt

GPTOSS = mf.get_format("gpt-oss")


def harmony(analysis: str, final: str) -> str:
    """What gpt-oss generates after the prompt, and what the harmony template renders for an assistant turn."""
    return f"<|channel|>analysis<|message|>{analysis}<|end|><|start|>assistant<|channel|>final<|message|>{final}"


# A gpt-oss style trace with calculator results (" 16", " 14.5") written by the calculator after each `=`.
REASONING = ("We need the inner width. Width: 12.5 + 3.5 = 16 mm. Then the slot: 2 * 7.25 = 14.5 mm. "
             "So the gap is 16 mm.")
INJECTED = [" 16", " 14.5"]
ANSWER = "The inner width is 16 mm.\n\n<answer>16</answer>"


def record(i: int = 0, tier: str = "stackup") -> Dict[str, Any]:
    return {"id": f"train_{tier}_{i:04d}", "tier": tier, "subtype": "axial_stack", "prompt_style": "port",
            "prompt": f"Problem {i}: find the width.", "verifier_meta": {"tier": tier}}


def pred(rec: Dict[str, Any], seed: int, gen_tokens: int, reasoning: str = REASONING, answer: str = ANSWER,
         passed: bool = True, finished: bool = True, injected: List[str] = INJECTED, refused: int = 0) -> Dict[str, Any]:
    return {"id": rec["id"], "seed": seed, "passed": passed, "finished": finished, "gen_tokens": gen_tokens,
            "prediction": GPTOSS.to_canonical(harmony(reasoning, answer)), "injected_text": list(injected),
            "calc_suppressed_repeats": refused, "calc_fires": len(injected)}


class TestPrompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bench, cls.sft, cls.problems = [], [], {}
        for t in geo_bench.TIERS:  # generate_dataset.py's train split: 400 per tier
            for p in geo_bench.generate_tier(t, split="train", count=400):
                cls.bench.append(p.to_halo_record())
                cls.sft.append(GPTOSS.native_sft_row(generate_dataset.build_sft_row(p)[0]))
                cls.problems[p.id] = p

    def test_subset_uses_the_training_rows_prompts(self) -> None:
        recs, man = od.build_prompt_records(self.bench, self.sft, 600)
        self.assertEqual(len(recs), 600)
        self.assertEqual(man["per_tier"], {"stackup": 200, "trig3d": 200, "assembly": 200})
        self.assertEqual(recs, od.build_prompt_records(self.bench, self.sft, 600)[0])  # deterministic
        sft = {r["id"]: r for r in self.sft}
        bench = {r["id"]: r for r in self.bench}
        order = [r["id"] for r in self.sft]
        self.assertEqual([r["id"] for r in recs], sorted((r["id"] for r in recs), key=order.index))
        for r in recs:
            self.assertEqual(r["prompt"], sft[r["id"]]["messages"][0]["content"])
            self.assertEqual((r["prompt_style"], r["prompt"]), training_prompt(self.problems[r["id"]]))
            self.assertEqual(r["verifier_meta"], bench[r["id"]]["verifier_meta"])
        self.assertGreater(sum(r["prompt"] != bench[r["id"]]["prompt"] for r in recs), 300)  # training wordings
        self.assertNotEqual({r["id"] for r in recs}, {r["id"] for r in od.build_prompt_records(
            self.bench, self.sft, 600, seed=1)[0]})
        self.assertEqual(len(od.build_prompt_records(self.bench, self.sft, 500)[0]), 500)

    def test_refusals(self) -> None:
        with self.assertRaises(ValueError):
            od.build_prompt_records(self.bench, self.sft[:-1], 600)
        for n in (0, 1201):
            with self.assertRaises(ValueError):
                od.build_prompt_records(self.bench, self.sft, n)


class TestRechecks(unittest.TestCase):
    def test_calc_queries_and_markers(self) -> None:
        text = ("<think>Width: 12.5 + 3.5 = 16 mm. Wait, again 12.5+3.5 = 16. Actually 2 * 7.25 = 14.5. Hmm, let me "
                "double-check: 12.5 + 3.5 = 16. Let's verify once more. Waiting is fine.</think>\n<answer>16</answer>")
        exprs, unlocated = od.calc_queries(text, [" 16", " 16", " 14.5"])
        self.assertEqual((exprs, unlocated), (["12.5+3.5", "12.5+3.5", "2*7.25"], 0))
        st = od.recheck_stats({"prediction": text, "injected_text": [" 16", " 16", " 14.5"],
                               "calc_suppressed_repeats": 1})
        # 12.5+3.5 answered twice (1 repeat) + 1 refused repeat; wait, actually, hmm, double-check, let's verify.
        self.assertEqual((st["repeated_calc"], st["doubt_markers"], st["recheck_count"]), (2, 5, 7))
        self.assertEqual(od.doubt_markers("Awaiting; factually; hmmm; double check it; let us verify"), 2)
        # A result the model typed after `= ` (the injection then has no leading space) is still located.
        self.assertEqual(od.calc_queries("<think>a: 2 * 7.25 = 14.5</think>", ["14.5"]), (["2*7.25"], 0))
        self.assertEqual(od.calc_queries("<think>no calc</think>", [" 3"]), ([], 1))

    def test_answer_text_is_not_counted_as_doubt(self) -> None:
        st = od.recheck_stats(pred(record(), 0, 10, answer="Wait for it. Actually <answer>16</answer>"))
        self.assertEqual(st["doubt_markers"], 0)


class TestCandidate(unittest.TestCase):
    def test_round_trip_and_calculator_text_kept(self) -> None:
        rec = record()
        p = pred(rec, 0, 100)
        row, reason, stats = od.candidate_row(GPTOSS, rec, p)
        self.assertEqual(reason, "ok")
        user, msg = row["messages"]
        self.assertEqual(user, {"role": "user", "content": rec["prompt"]})
        self.assertEqual(harmony(msg["thinking"], msg["content"]), harmony(REASONING, ANSWER))
        self.assertEqual(GPTOSS.to_canonical(harmony(msg["thinking"], msg["content"])), p["prediction"])
        self.assertIn("12.5 + 3.5 = 16 mm", msg["thinking"])  # injected results stay as generated
        self.assertEqual((row["id"], row["tier"], row["subtype"], row["prompt_style"]),
                         ("rft_train_stackup_0000", "stackup", "axial_stack", "port"))
        geo = GPTOSS.native_sft_row(generate_dataset.build_sft_row(
            geo_bench.generate_tier("stackup", split="train", count=1)[0])[0])
        self.assertEqual(sorted(row), sorted(geo))  # same fields as the template rows (Hub schema, mixing)
        self.assertEqual([sorted(m) for m in row["messages"]], [sorted(m) for m in geo["messages"]])
        self.assertEqual(stats["repeated_calc"], 0)

    def test_rejections(self) -> None:
        rec = record()
        cases = {
            "unfinished": pred(rec, 0, 10, finished=False),
            "wrong": pred(rec, 0, 10, passed=False),
            "malformed_reasoning": dict(pred(rec, 0, 10), prediction="<think>a</think>b<think>c</think><answer>1</answer>"),
            "empty_reasoning": pred(rec, 0, 10, reasoning="  "),
            "empty_answer": pred(rec, 0, 10, answer=" \n"),
            "recheck_cap": pred(rec, 0, 10, refused=4),
            "lossy_render": pred(rec, 0, 10, reasoning="\n" + REASONING),  # the native message drops this newline
        }
        for reason, p in cases.items():
            self.assertEqual(od.candidate_row(GPTOSS, rec, p)[:2], (None, reason), reason)
        self.assertEqual(od.candidate_row(GPTOSS, rec, pred(rec, 0, 10, refused=3))[1], "ok")  # at the cap: kept
        self.assertEqual(od.candidate_row(GPTOSS, rec, pred(rec, 0, 10, refused=3), max_repeated_calc=2)[1],
                         "recheck_cap")
        for fam in ("mimo", "gemma", "gemma-e4b"):
            with self.assertRaises(ValueError):
                od.candidate_row(mf.get_format(fam), rec, pred(rec, 0, 10))


class TestSelection(unittest.TestCase):
    def test_shortest_valid_correct_with_tie_breaks_cap_length_and_coverage(self) -> None:
        recs = [record(i, tier) for i, tier in enumerate(("stackup", "stackup", "trig3d", "trig3d", "assembly",
                                                          "assembly"))]
        doubt = REASONING + " Wait, actually yes."
        s0 = [pred(recs[0], 0, 900), pred(recs[1], 0, 500, reasoning=doubt), pred(recs[2], 0, 300, passed=False),
              pred(recs[3], 0, 200, refused=5), pred(recs[4], 0, 100, finished=False), pred(recs[5], 0, 400)]
        s1 = [pred(recs[0], 1, 700), pred(recs[1], 1, 500), pred(recs[2], 1, 800),
              pred(recs[3], 1, 900, refused=4), pred(recs[4], 1, 100, passed=False), pred(recs[5], 1, 99999)]
        s2 = [pred(recs[0], 2, 800), pred(recs[1], 2, 500), pred(recs[2], 2, 800),
              pred(recs[3], 2, 1000, passed=False), pred(recs[4], 2, 50, passed=False), pred(recs[5], 2, 400)]
        token_len = lambda row: 20000 if "99999" in row["messages"][1]["content"] else 100  # noqa: E731
        s1[5]["prediction"] = s1[5]["prediction"].replace("<answer>16", "99999 <answer>16")
        rows, side, c = od.select_rows(GPTOSS, recs, [list(reversed(s0)), s1, s2], token_len, 16384)
        picked = {s["id"]: s["picked_seed"] for s in side}
        self.assertEqual(picked, {recs[0]["id"]: 1,   # fewest tokens
                                  recs[1]["id"]: 1,   # tie on tokens: fewer rechecks (seed 0 has 2 markers), lower seed
                                  recs[2]["id"]: 1,   # tie on tokens and rechecks: lower seed
                                  recs[3]["id"]: None,  # its correct rollouts exceed the recheck cap
                                  recs[4]["id"]: None,  # nothing correct and finished
                                  recs[5]["id"]: 0})  # seed 1 over max_length; seeds 0 and 2 tie -> 0
        self.assertEqual([r["id"] for r in rows], [f"rft_{recs[i]['id']}" for i in (0, 1, 2, 5)])
        self.assertEqual((c["prompts"], c["rollouts"], c["prompts_covered"], c["coverage"]), (6, 18, 4, 0.6667))
        self.assertEqual(c["coverage_by_tier"], {"stackup": 1.0, "trig3d": 0.5, "assembly": 0.5})
        self.assertEqual((c["recheck_cap"], c["over_max_length"], c["unfinished"], c["prompts_lost_to_recheck_cap"],
                          c["prompts_with_correct"]), (2, 1, 1, 1, 6))  # graded correct, finished or not
        self.assertEqual(c["valid"], 18 - sum(c[r] for r in od.REASONS))
        self.assertEqual(c["selected_mean_gen_tokens"], (700 + 500 + 800 + 400) / 4)
        with self.assertRaises(RuntimeError):  # a seed's file lacks a prompt: the rollout step did not finish
            od.select_rows(GPTOSS, recs, [s0, s1[:-1]], token_len, 16384)

    def test_build_and_rftr_mix(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            recs = [record(i) for i in range(5)]
            rd.write_jsonl(d / od.prompts_file(5), recs)
            (d / od.PROMPTS_MANIFEST).write_text(json.dumps({"n": 5}))
            paths = []
            for seed in range(2):
                path = d / f"{od.gen_stem(GPTOSS, 5, seed)}.jsonl"
                rd.write_jsonl(path, [pred(r, seed, 100 + 10 * i + seed, passed=i != 4) for i, r in enumerate(recs)])
                path.with_suffix(".json").write_text(json.dumps({
                    "complete": True, "model": "openai/gpt-oss-20b", "seeds": [seed], "accuracy": 0.8,
                    "sampling": {"temperature": 1.0, "max_new_tokens": 30000},
                    "config": {"calc": "on", "protocol": "p", "calc_repeat_limit": 2, "calc_semantics": "s"}}))
                paths.append(path)
            recipe = {"max_length": 16384, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16,
                      "num_train_epochs": 3.0, "test_size": 0.05}
            man = od.build(GPTOSS, d, 5, paths, lambda row: 10, recipe)
            self.assertEqual(man["counts"]["prompts_covered"], 4)
            rows = rd.read_jsonl(d / od.rft_rows_file(GPTOSS))
            self.assertEqual(len(rows), 4)
            self.assertEqual(man["files"]["rft_rows"]["rows"], 4)
            self.assertEqual(man["expected_sft_steps"]["rft_epochs_as_recipe"], 3)
            self.assertEqual([s["picked_seed"] for s in rd.read_jsonl(d / od.selection_file(GPTOSS))],
                             [0, 0, 0, 0, None])
            self.assertEqual(man["sampling"]["calc"], "on")
            replay = [rd.replay_sft_row(GPTOSS, rd.gsm8k_train_record(i, {"question": f"Q {i}?", "answer": "#### 1"}),
                                        "<think>Add.</think><answer>1</answer>")[0] for i in range(3)]
            rd.write_jsonl(d / "replay.jsonl", replay)
            mix = od.build_rftr(GPTOSS, d, d / "replay.jsonl", recipe)
            self.assertEqual(mix["files"]["rftr_rows"]["rows"], 7)
            self.assertEqual(sorted(r["id"] for r in rd.read_jsonl(d / od.rftr_rows_file(GPTOSS))),
                             sorted([r["id"] for r in rows] + [r["id"] for r in replay]))
            paths[1].with_suffix(".json").write_text(json.dumps({"complete": False}))
            with self.assertRaises(RuntimeError):
                od.build(GPTOSS, d, 5, paths, lambda row: 10, recipe)
            paths[1].with_suffix(".json").write_text(json.dumps({"complete": True, "config": {"calc": "off"}}))
            with self.assertRaises(RuntimeError):
                od.build(GPTOSS, d, 5, paths, lambda row: 10, recipe)


class TestSelectVariantWithRft(unittest.TestCase):
    def test_rft_against_sft_and_base(self) -> None:
        def write(d: Path, tag: str, geo_on: float, gsm_on: float, gsm_off: float = 0.9) -> None:
            for kind, on, off in (("geo", geo_on, 0.5), ("gsm8k", gsm_on, gsm_off)):
                for calc, acc in (("on", on), ("off", off)):
                    res = {"complete": True, "per_seed": [{"accuracy": acc, "tokens_per_correct": 1000.0}]}
                    (d / f"gptoss_{rd.val_stem_prefix(kind)}{tag}_{calc}.json").write_text(json.dumps(res))

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write(d, "base", 0.72, 0.94, gsm_off=0.95)
            write(d, "sft", 0.99, 0.82)    # flagged
            write(d, "sftr", 0.99, 0.94)   # best overall, not asked for below
            write(d, "rft", 0.90, 0.94)
            v = sv.load_variants(d, "gptoss", ["rft"])
            self.assertEqual(sorted(v), ["base", "rft", "sft"])  # base and sft read as references
            self.assertEqual(sv.pick(v, ["rft"]), ("rft", "best unflagged"))
            self.assertEqual(sv.pick(sv.load_variants(d, "gptoss"))[0], "sftr")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sv.main(["--results-dir", str(d), "--model-family", "gpt-oss", "--tags", "rft"])
            self.assertIn("pick: rft", out.getvalue())
            self.assertIn("rft vs sft: score +1.5 points", out.getvalue())


HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "yaml", "jinja2"))


@unittest.skipUnless(HAVE_DEPS, "needs torch, transformers, pyyaml, jinja2 and Halo (the image)")
class TestRealTemplate(unittest.TestCase):
    """A selected row under Halo's renderer, the real tokenizer and the on-policy recipe: eval prompt + completion."""

    def test_rft_row_renders_as_prompt_plus_completion(self) -> None:
        sys.path.insert(0, str(mf.REPO_DIR))
        import yaml  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        import eval_inline_calc as ev  # noqa: PLC0415
        from halo.data.chat_render import render_conversation  # noqa: PLC0415
        from halo.model_loading.tokenizer_setup import load_chat_template  # noqa: PLC0415

        r = yaml.safe_load((mf.PROJECT_DIR / od.ONPOLICY_YAML).read_text())
        try:
            tok = AutoTokenizer.from_pretrained(GPTOSS.base_model)
        except Exception as e:  # offline or gated
            self.skipTest(f"cannot fetch the tokenizer of {GPTOSS.base_model}: {type(e).__name__}")
        tok.chat_template = load_chat_template(str(mf.REPO_DIR / r["chat_template"]))
        rec = record()
        row, _, _ = od.candidate_row(GPTOSS, rec, pred(rec, 0, 100))
        text = render_conversation(tok, row["messages"], row, conversation_field="messages")
        self.assertEqual(text, ev.render_generation_prompt(tok, rec["prompt"], GPTOSS) + harmony(REASONING, ANSWER)
                         + "<|return|>")
        self.assertLess(rd.halo_token_length(GPTOSS, r)(row), r["max_length"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
