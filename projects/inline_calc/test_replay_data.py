"""CPU tests of replay_data.py and select_variant.py (stdlib only): GSM8K-train prompt sampling and the contamination
guard, replay predictions -> native SFT rows (gpt-oss harmony, Gemma 4 thought channel) and back, row selection,
the geometry + replay mix, the SFT step count, and the validation-based variant pick. With torch, transformers and
Halo (the image), a replay row also renders under the real template as the eval prompt plus the native completion.

Run (from projects/inline_calc): python3 test_replay_data.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import generate_dataset
import geo_bench
import model_formats as mf
import replay_data as rd
import select_variant as sv
from ood_eval import ANSWER_INSTRUCTION, build_gsm8k_records, verify_gsm8k

GPTOSS = mf.get_format("gpt-oss")
GEMMA = mf.get_format("gemma")
E4B = mf.get_format("gemma-e4b")

_WORDS = ("apples pears boxes coins stamps marbles books pencils cards shells tickets bottles candles "
          "ribbons buttons").split()


def question(i: int) -> str:
    a, b = _WORDS[i % len(_WORDS)], _WORDS[(i // len(_WORDS)) % len(_WORDS)]
    return (f"Shop {i} sells {i + 3} {a} and {2 * i + 1} {b} on day {i % 7}. Each costs {i % 9 + 1} dollars. "
            f"Question number {i}: how much money does shop {i} take?")


def rows(lo: int, hi: int) -> List[Dict[str, str]]:
    return [{"question": question(i), "answer": f"Work.\n#### {i}"} for i in range(lo, hi)]


def harmony(analysis: str, final: str) -> str:
    """What gpt-oss generates after the prompt, and what the harmony template renders for an assistant turn."""
    return f"<|channel|>analysis<|message|>{analysis}<|end|><|start|>assistant<|channel|>final<|message|>{final}"


def gemma(thought: str, answer: str) -> str:
    return f"<|channel>thought\n{thought}\n<channel|>{answer}"


def render_native(fmt: mf.ModelFormat, msg: Dict[str, str]) -> str:
    """The family template's assistant turn (between the generation prompt and the stop token)."""
    if fmt.family == "gpt-oss":
        return harmony(msg["thinking"], msg["content"])
    return gemma(msg["reasoning_content"], msg["content"])


class TestPromptSets(unittest.TestCase):
    def setUp(self) -> None:
        self.train = rows(0, 362)  # 360 to draw + the 2 skipped below: the whole permutation is walked
        self.test = rows(1000, 1600)  # 600 rows: the OOD n100 and n500 subsets exist
        # A train question that is a test question up to case, punctuation and spacing, and a train duplicate.
        self.train[5] = {"question": "  " + question(1003).upper().replace(".", " . "), "answer": "#### 1"}
        self.train[7] = dict(self.train[6])

    def test_disjoint_deterministic_and_guarded(self) -> None:
        replay, val, man = rd.build_prompt_sets(self.train, self.test, 300, 60, seed=3)
        self.assertEqual((len(replay), len(val)), (300, 60))
        again = rd.build_prompt_sets(self.train, self.test, 300, 60, seed=3)
        self.assertEqual((replay, val), again[:2])
        self.assertNotEqual(replay, rd.build_prompt_sets(self.train, self.test, 300, 60, seed=4)[0])
        ids = [r["id"] for r in replay + val]
        self.assertEqual(len(set(ids)), 360)
        norm = {rd.normalize_question(rd.record_question(r)) for r in replay + val}
        self.assertEqual(len(norm), 360)
        self.assertNotIn("gsm8k_train_0005", ids)
        self.assertEqual(man["skipped"]["test_exact"], 1)
        self.assertEqual(man["skipped"]["train_duplicate"], 1)
        self.assertEqual(man["source"]["split"], "train")
        self.assertEqual(man["source"]["sha"], rd.rows_sha(self.train))
        checked = man["contamination"]["reference_questions_checked"]
        self.assertEqual((checked["test_split"], checked["ood_gsm8k_n100"], checked["ood_gsm8k_n500"]), (600, 100, 500))
        self.assertEqual(man["contamination"]["exact_overlap"], 0)

    def test_prompt_format_is_the_ood_gsm8k_format(self) -> None:
        rec = rd.gsm8k_train_record(12, self.train[12])
        ood = build_gsm8k_records(1, rows=[self.train[12]])[0]
        self.assertEqual((rec["prompt"], rec["verifier_meta"], rec["tier"]),
                         (ood["prompt"], ood["verifier_meta"], ood["tier"]))
        self.assertTrue(rec["prompt"].endswith(ANSWER_INSTRUCTION))
        self.assertEqual(rec["id"], "gsm8k_train_0012")

    def test_guard_raises_on_overlap(self) -> None:
        with self.assertRaises(rd.ContaminationError):
            rd.assert_no_overlap("replay", ["What is 2+2?", question(3)], "test", [f"  {question(3).lower()}!"])
        self.assertEqual(rd.assert_no_overlap("replay", [question(1)], "test", [question(2)]), 1)
        # The guard runs on the final sets: a sampler that let a test question through is caught.
        orig = rd.sample_train_indices
        rd.sample_train_indices = lambda tr, te, n, v, s: (list(range(n)), list(range(n, n + v)), {})
        try:
            with self.assertRaises(rd.ContaminationError):
                rd.build_prompt_sets(self.train, self.test, 20, 5)  # train[5] is a test question
            train = rows(0, 362)
            train[22] = dict(train[3])  # a validation question that is also a replay question
            with self.assertRaises(rd.ContaminationError):
                rd.build_prompt_sets(train, self.test, 20, 5)
        finally:
            rd.sample_train_indices = orig

    def test_near_duplicate_report(self) -> None:
        q = f"{question(42)} {question(43)}"
        near = q.replace("dollars", "euros", 1)
        rep = rd.near_duplicates([near, question(3)], [q, question(500)])
        self.assertEqual(rep["pairs_above"], 1)
        self.assertEqual((rep["pairs"][0]["index"], rep["pairs"][0]["ref_index"]), (0, 0))
        self.assertGreater(rep["max_jaccard"], 0.8)

    def test_too_few_questions(self) -> None:
        with self.assertRaises(ValueError):
            rd.build_prompt_sets(rows(0, 50), self.test, 40, 20)


def geometry_row(fmt: mf.ModelFormat) -> Dict[str, Any]:
    prob = geo_bench.generate_tier("stackup", split="train", count=1)[0]
    return fmt.native_sft_row(generate_dataset.build_sft_row(prob)[0])


class TestRowConversion(unittest.TestCase):
    REC = rd.gsm8k_train_record(4, {"question": "Tom has 3 apples and buys 15 more. How many?", "answer": "#### 18"})
    REASONING = "Tom starts with 3.\nHe buys 15, so 3 + 15 = 18.\nCheck: 18 - 15 = 3. Good."
    ANSWER = "Tom has 18 apples.\n\n<answer>18</answer>"

    def test_round_trip_per_family(self) -> None:
        for fmt in (GPTOSS, GEMMA, E4B):
            native = harmony(self.REASONING, self.ANSWER) if fmt.family == "gpt-oss" else gemma(self.REASONING,
                                                                                                 self.ANSWER)
            canonical = fmt.to_canonical(native)  # what the evaluator stores as `prediction`
            self.assertTrue(verify_gsm8k(canonical, self.REC["verifier_meta"]).passed)
            row, reason = rd.replay_sft_row(fmt, self.REC, canonical)
            self.assertEqual(reason, "ok")
            user, msg = row["messages"]
            self.assertEqual(user, {"role": "user", "content": self.REC["prompt"]})
            self.assertEqual(render_native(fmt, msg), native, fmt.family)
            self.assertEqual(fmt.to_canonical(render_native(fmt, msg)), canonical)
            self.assertEqual(sorted(row), sorted(geometry_row(fmt)))
            self.assertEqual([sorted(m) for m in row["messages"]],
                             [sorted(m) for m in geometry_row(fmt)["messages"]])
            self.assertEqual((row["tier"], row["subtype"], row["id"]), ("gsm8k", "gsm8k_replay", "replay_gsm8k_train_0004"))

    def test_rejections(self) -> None:
        cases = {"<think>still thinking": "malformed_reasoning", "<answer>18</answer>": "malformed_reasoning",
                 "<think>\n\n</think><answer>18</answer>": "empty_reasoning", "<think>a</think>\n ": "empty_answer",
                 "<think>a</think>b<think>c</think><answer>18</answer>": "malformed_reasoning"}
        for pred, reason in cases.items():
            self.assertEqual(rd.replay_sft_row(GEMMA, self.REC, pred), (None, reason), pred)
        with self.assertRaises(ValueError):
            rd.replay_sft_row(mf.get_format("mimo"), self.REC, "<think>a</think><answer>18</answer>")


class TestSelectionAndMix(unittest.TestCase):
    def records(self, n: int) -> List[Dict[str, Any]]:
        return [rd.gsm8k_train_record(i, {"question": f"Question {i}?", "answer": f"#### {i}"}) for i in range(n)]

    def pred(self, rec: Dict[str, Any], passed=True, finished=True, think="Add it up. " * 3) -> Dict[str, Any]:
        gold = rec["verifier_meta"]["gold"]
        return {"id": rec["id"], "passed": passed, "finished": finished, "seed": 0,
                "prediction": f"<think>{think}</think><answer>{gold}</answer>"}

    def test_first_kept_in_prompt_order(self) -> None:
        recs = self.records(12)
        preds = [self.pred(r) for r in recs]
        preds[1]["passed"] = False
        preds[2]["finished"] = False
        preds[3]["prediction"] = "<think>x"
        preds[4]["prediction"] = "<think>" + "long " * 50 + "</think><answer>4</answer>"
        kept, counts = rd.select_replay_rows(GPTOSS, recs, list(reversed(preds)), 5,
                                             lambda row: len(row["messages"][1]["thinking"]), 100)
        self.assertEqual([r["id"] for r in kept], [f"replay_gsm8k_train_{i:04d}" for i in (0, 5, 6, 7, 8)])
        self.assertEqual({k: counts[k] for k in ("sampled", "wrong", "unfinished", "malformed_reasoning",
                                                 "over_max_length", "usable", "kept")},
                         {"sampled": 12, "wrong": 1, "unfinished": 1, "malformed_reasoning": 1, "over_max_length": 1,
                          "usable": 8, "kept": 5})
        kept_all, counts_all = rd.select_replay_rows(GPTOSS, recs, preds, 600, lambda row: 0, 100)
        self.assertEqual(counts_all["kept"], 9)  # fewer usable than requested: all of them
        with self.assertRaises(RuntimeError):
            rd.select_replay_rows(GPTOSS, recs, preds[:-1], 5, lambda row: 0, 100)

    def test_mix(self) -> None:
        geo = [geometry_row(GEMMA) | {"id": f"g{i}"} for i in range(20)]
        rep = [rd.replay_sft_row(GEMMA, r, self.pred(r)["prediction"])[0] for r in self.records(8)]
        mixed = rd.mix_rows(geo, rep)
        self.assertEqual(sorted(r["id"] for r in mixed), sorted(r["id"] for r in geo + rep))
        self.assertEqual(mixed, rd.mix_rows(geo, rep))
        self.assertNotEqual([r["id"] for r in mixed], [r["id"] for r in geo + rep])
        with self.assertRaises(ValueError):
            rd.mix_rows(geo, [dict(rep[0], extra=1)])
        with self.assertRaises(ValueError):  # gpt-oss rows in a Gemma mix
            rd.mix_rows(geo, [rd.replay_sft_row(GPTOSS, r, self.pred(r)["prediction"])[0] for r in self.records(2)])


def recipe(fmt: mf.ModelFormat) -> Dict[str, Any]:
    """The step-relevant fields of the family's SFT recipe (no PyYAML here)."""
    text = (mf.PROJECT_DIR / fmt.sft_yaml).read_text()
    get = lambda k: re.search(rf"(?m)^{k}: (\S+)", text).group(1)  # noqa: E731
    return {"per_device_train_batch_size": int(get("per_device_train_batch_size")),
            "gradient_accumulation_steps": int(get("gradient_accumulation_steps")),
            "num_train_epochs": float(get("num_train_epochs")), "test_size": float(get("test_size")),
            "max_length": int(get("max_length")), "chat_template": get("chat_template")}


class TestSteps(unittest.TestCase):
    def test_step_count_scales_with_rows_and_epochs(self) -> None:
        for fmt in (GPTOSS, E4B):
            r = recipe(fmt)
            self.assertEqual((r["per_device_train_batch_size"], r["gradient_accumulation_steps"], r["num_train_epochs"],
                              r["test_size"], r["max_length"]), (4, 4, 3.0, 0.05, 4096))
            # 1140 train rows -> 285 batches -> 72 steps per epoch; 1710 -> 428 -> 107.
            self.assertEqual(rd.expected_sft_steps(1200, r), 216)
            self.assertEqual(rd.expected_sft_steps(1800, r), 321)
            self.assertEqual(rd.expected_sft_steps(1800, r, 2.0), 214)
            self.assertEqual(rd.expected_sft_steps(1650, r), 3 * rd.expected_sft_steps(1650, r, 1.0))


class TestBuild(unittest.TestCase):
    def test_build_writes_rows_mix_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            recs = [rd.gsm8k_train_record(i, {"question": f"Question {i}?", "answer": f"#### {i}"}) for i in range(10)]
            rd.write_jsonl(d / rd.PROMPTS_FILE, recs)
            (d / rd.PROMPTS_MANIFEST).write_text(json.dumps({"seed": 1}))
            preds = [{"id": r["id"], "passed": i % 3 != 0, "finished": True, "seed": 0,
                      "prediction": f"<think>Sum it.</think><answer>{i}</answer>"}
                     for i, r in enumerate(recs)]
            rd.write_jsonl(d / "gen.jsonl", preds)
            (d / "gen.json").write_text(json.dumps({"complete": True, "model": "google/gemma-4-E4B-it", "seeds": [0],
                                                    "sampling": {"temperature": 1.0, "max_new_tokens": 4096},
                                                    "config": {"calc": "off", "protocol": "p"}}))
            geo = [geometry_row(E4B) | {"id": f"g{i}"} for i in range(12)]
            rd.write_jsonl(d / "geo.jsonl", geo)
            man = rd.build(E4B, d, d / "gen.jsonl", d / "geo.jsonl", 4, rd.MIX_SEED, lambda row: 10, recipe(E4B))
            self.assertEqual(man["counts"]["kept"], 4)
            self.assertEqual(man["counts"]["usable"], 6)
            self.assertEqual(man["files"]["mixed_rows"]["rows"], 16)
            self.assertEqual(len(rd.read_jsonl(d / rd.mixed_rows_file(E4B))), 16)
            self.assertEqual([r["id"] for r in rd.read_jsonl(d / rd.replay_rows_file(E4B))],
                             [f"replay_gsm8k_train_{i:04d}" for i in (1, 2, 4, 5)])
            self.assertEqual(man["sampling"]["calc"], "off")
            self.assertEqual(json.loads((d / rd.REPLAY_MANIFEST).read_text())["counts"], man["counts"])
            (d / "gen.json").write_text(json.dumps({"complete": False}))
            with self.assertRaises(RuntimeError):
                rd.build(E4B, d, d / "gen.jsonl", d / "geo.jsonl", 4, rd.MIX_SEED, lambda row: 10, recipe(E4B))


def result(acc: float, tpc: float, complete: bool = True) -> Dict[str, Any]:
    return {"complete": complete, "per_seed": [{"accuracy": acc, "tokens_per_correct": tpc}]}


class TestSelectVariant(unittest.TestCase):
    def write(self, d: Path, tag: str, geo_on: float, gsm_on: float, gsm_off: float = 0.5, tpc: float = 500.0) -> None:
        for kind, on, off in (("geo", geo_on, 0.5), ("gsm8k", gsm_on, gsm_off)):
            for calc, acc in (("on", on), ("off", off)):
                (d / f"gemma4e4b_{rd.val_stem_prefix(kind)}{tag}_{calc}.json").write_text(json.dumps(result(acc, tpc)))

    def test_pick_flag_and_tie_break(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.write(d, "base", 0.40, 0.92, gsm_off=0.94)
            self.write(d, "sft", 0.98, 0.80)            # score 0.89, flagged (0.80 < 0.94 - 0.02)
            self.write(d, "sftr", 0.96, 0.93, tpc=900)   # score 0.945
            self.write(d, "sftr2", 0.97, 0.92, tpc=700)  # score 0.945, fewer tokens per correct
            (d / "gemma4e4b_final_s0_sft_on.json").write_text(json.dumps(result(1.0, 1)))  # a test result: ignored
            v = sv.load_variants(d, "gemma4e4b")
            self.assertEqual(sorted(v), ["base", "sft", "sftr", "sftr2"])
            self.assertTrue(sv.flagged(v["sft"], v["base"]))
            self.assertFalse(sv.flagged(v["sftr"], v["base"]))
            self.assertEqual(sv.pick(v), ("sftr2", "best unflagged"))
            self.assertIn("GSM8K DROP", sv.table(v))
            self.assertEqual(sv.pick(sv.load_variants(d, "gemma4e4b", ["sft"]))[0], "sft")  # only flagged left
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(sv.main(["--results-dir", str(d), "--model-family", "gemma-e4b"]), 0)
            self.assertIn("pick: sftr2", out.getvalue())


HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "yaml", "jinja2"))


@unittest.skipUnless(HAVE_DEPS, "needs torch, transformers, pyyaml, jinja2 and Halo (the image)")
class TestRealTemplates(unittest.TestCase):
    """A replay row under Halo's renderer and the real tokenizer: the eval prompt plus the native completion."""

    def test_replay_row_renders_as_prompt_plus_completion(self) -> None:
        sys.path.insert(0, str(mf.REPO_DIR))
        import yaml  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        import eval_inline_calc as ev  # noqa: PLC0415
        from halo.data.chat_render import render_conversation  # noqa: PLC0415
        from halo.model_loading.tokenizer_setup import load_chat_template  # noqa: PLC0415

        rec = TestRowConversion.REC
        for fmt in (GPTOSS, E4B):
            r = yaml.safe_load((mf.PROJECT_DIR / fmt.sft_yaml).read_text())
            try:
                tok = AutoTokenizer.from_pretrained(fmt.base_model)
            except Exception as e:  # offline or gated
                self.skipTest(f"cannot fetch the tokenizer of {fmt.base_model}: {type(e).__name__}")
            tok.chat_template = load_chat_template(str(mf.REPO_DIR / r["chat_template"]))
            native = (harmony(TestRowConversion.REASONING, TestRowConversion.ANSWER) if fmt.family == "gpt-oss"
                      else gemma(TestRowConversion.REASONING, TestRowConversion.ANSWER))
            row, _ = rd.replay_sft_row(fmt, rec, fmt.to_canonical(native))
            text = render_conversation(tok, row["messages"], row, conversation_field="messages")
            end = "<|return|>" if fmt.family == "gpt-oss" else "<turn|>\n"
            self.assertEqual(text, ev.render_generation_prompt(tok, rec["prompt"], fmt) + native + end)
            self.assertLess(rd.halo_token_length(fmt, r)(row), r["max_length"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
