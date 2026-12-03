"""CPU tests of model_formats.py (stdlib only): the native-marker mapping of gpt-oss and Gemma 4 completions, the
calculator zone rule on native completions (fires in the reasoning, never in `<answer>`, code or JSON), grading of
native completions, native SFT rows, the fixed-date harmony template, and MiMo's unchanged defaults.

Run (from projects/inline_calc): python3 test_model_formats.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence

import generate_dataset
import geo_bench
import graft_common
import model_formats as mf
import render_sft_data
from calc_reward import completion_message, score_completion
from continuous_batching import CalcInjector, build_generation_record

GPTOSS = mf.get_format("gpt-oss")
GEMMA = mf.get_format("gemma")
MIMO = mf.get_format("mimo")


def harmony(analysis: str, final: str, end: str = "<|return|>") -> str:
    return (f"<|channel|>analysis<|message|>{analysis}<|end|>"
            f"<|start|>assistant<|channel|>final<|message|>{final}{end}")


def gemma(thought: str, answer: str, end: str = "<turn|>") -> str:
    return f"<|channel>thought\n{thought}\n<channel|>{answer}{end}"


class StubTokenizer:
    """Characters as ids >= 1000, the format's special tokens as small ids (torch-free)."""

    unk_token_id = None

    def __init__(self, specials: Sequence[str]) -> None:
        self.specials = {t: i + 1 for i, t in enumerate(specials)}
        self.by_id = {i: t for t, i in self.specials.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out, i = [], 0
        while i < len(text):
            hit = next((t for t in self.specials if text.startswith(t, i)), None)
            if hit:
                out.append(self.specials[hit])
                i += len(hit)
            else:
                out.append(1000 + ord(text[i]))
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(("" if skip_special_tokens else self.by_id[i]) if i in self.by_id else chr(i - 1000)
                       for i in ids)

    def convert_tokens_to_ids(self, token: str):
        return self.specials.get(token)


HARMONY_SPECIALS = ("<|return|>", "<|call|>", "<|start|>", "<|end|>", "<|channel|>", "<|message|>")
GEMMA_SPECIALS = ("<turn|>", "<eos>", "<|tool_response>", "<|turn>", "<|channel>", "<channel|>")


def fires_at_end(fmt: mf.ModelFormat, tok: StubTokenizer, native_prefix: str) -> bool:
    """Whether the calculator answers the `=` that ends `native_prefix` (decoded as generated tokens)."""
    ids = tok.encode(native_prefix)
    inj = CalcInjector(tok, "on", {tok.encode("=")[0]}, view=fmt.to_canonical)
    return inj.forced_token(ids) is not None


def in_header(raw: str) -> bool:
    """Whether `raw` ends inside a harmony header (`<|start|>role`, `<|channel|>name`) or Gemma's thought opener."""
    if raw.rfind("<|channel|>") > raw.rfind("<|message|>"):
        return True
    if raw.rfind("<|start|>") > max(raw.rfind("<|channel|>"), raw.rfind("<|message|>")):
        return True
    tail = raw[raw.rfind("<|channel>"):] if "<|channel>" in raw else None
    return tail is not None and len(tail) < len("<|channel>thought\n") and "<|channel>thought\n".startswith(tail)


class TestMarkerMapping(unittest.TestCase):
    def test_harmony_to_canonical(self) -> None:
        self.assertEqual(GPTOSS.to_canonical(harmony("W: 2 + 3 = 5", "<answer>5</answer>")),
                         "<think>W: 2 + 3 = 5</think><answer>5</answer>")
        # Unfinished analysis: still thinking (no answer region).
        self.assertEqual(GPTOSS.to_canonical("<|channel|>analysis<|message|>abc"), "<think>abc")
        # Straight to final: no reasoning at all.
        self.assertEqual(GPTOSS.to_canonical("<|channel|>final<|message|><answer>1</answer><|return|>"),
                         "<answer>1</answer>")
        # A tool-call header and commentary channel are visible text, not reasoning.
        self.assertEqual(GPTOSS.to_canonical("<|channel|>analysis<|message|>a<|end|><|start|>assistant to=functions.x"
                                             "<|channel|>commentary json<|message|>{}<|call|>"),
                         "<think>a</think>{}")

    def test_gemma_to_canonical(self) -> None:
        self.assertEqual(GEMMA.to_canonical(gemma("W: 2 + 3 = 5", "<answer>5</answer>")),
                         "<think>\nW: 2 + 3 = 5\n</think><answer>5</answer>")
        self.assertEqual(GEMMA.to_canonical("<|channel>thought\nabc"), "<think>\nabc")
        self.assertEqual(GEMMA.to_canonical("<answer>1</answer><turn|><eos>"), "<answer>1</answer>")
        self.assertEqual(GEMMA.to_canonical("<|channel>thought\n<channel|>x <|\"|>y<|\"|>"), "<think>\n</think>x y")

    def test_mimo_is_identity(self) -> None:
        text = "<think>\nW: 2 + 3 = 5\n</think>\n<answer>5</answer>"
        self.assertEqual(MIMO.to_canonical(text), text)

    def test_view_of_a_token_prefix_is_a_prefix_of_the_view(self) -> None:
        for fmt, specials, native in ((GPTOSS, HARMONY_SPECIALS, harmony("W: 2 + 3 = 5\nok", "<answer>5</answer>")),
                                      (GEMMA, GEMMA_SPECIALS, gemma("W: 2 + 3 = 5\nok", "<answer>5</answer>"))):
            tok = StubTokenizer(specials)
            ids = tok.encode(native)
            full = fmt.to_canonical(tok.decode(ids))
            checked = 0
            for k in range(len(ids) + 1):
                raw = tok.decode(ids[:k])
                if in_header(raw):  # a cut inside a channel or role header (the trigger and spans read only `=`)
                    continue
                part = fmt.to_canonical(raw)
                self.assertTrue(full.startswith(part), (fmt.family, k, part))
                checked += 1
            self.assertGreater(checked, 20)


class TestTriggerZones(unittest.TestCase):
    def test_fires_in_reasoning_only_as_for_mimo(self) -> None:
        cases = [
            # (gpt-oss native prefix, gemma native prefix, expected)
            ("<|channel|>analysis<|message|>Width: 2 + 3 =", "<|channel>thought\nWidth: 2 + 3 =", True),
            ("<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>final<|message|><answer>2 + 3 =",
             "<|channel>thought\na\n<channel|><answer>2 + 3 =", False),
            ("<|channel|>analysis<|message|>```python\nx = 2 + 3 =",
             "<|channel>thought\n```python\nx = 2 + 3 =", False),
            ("<|channel|>analysis<|message|>Use `2 + 3 =", "<|channel>thought\nUse `2 + 3 =", False),
            ("<|channel|>analysis<|message|>{\"w\": 2 + 3 =", "<|channel>thought\n{\"w\": 2 + 3 =", False),
            # Visible text after the reasoning: allowed, as for MiMo, until an answer tag opens.
            ("<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>final<|message|>Sum: 2 + 3 =",
             "<|channel>thought\na\n<channel|>Sum: 2 + 3 =", True),
            ("<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>final<|message|><answer>5</answer>"
             " then 2 + 3 =", "<|channel>thought\na\n<channel|><answer>5</answer> then 2 + 3 =", False),
        ]
        for g_text, m_text, expected in cases:
            self.assertEqual(fires_at_end(GPTOSS, StubTokenizer(HARMONY_SPECIALS), g_text), expected, g_text)
            self.assertEqual(fires_at_end(GEMMA, StubTokenizer(GEMMA_SPECIALS), m_text), expected, m_text)
            mimo_text = GEMMA.to_canonical(m_text)  # the same canonical text through MiMo's identity view
            self.assertEqual(graft_common.calc_zone_allows(mimo_text) and expected, expected)

    def test_record_spans_index_the_canonical_text(self) -> None:
        tok = StubTokenizer(HARMONY_SPECIALS)
        eq = {tok.encode("=")[0]}
        inj = CalcInjector(tok, "on", eq, view=GPTOSS.to_canonical)
        ids = tok.encode("<|channel|>analysis<|message|>W: 2 + 3 =")
        while True:
            t = inj.forced_token(ids)
            if t is None:
                break
            ids.append(t)
        ids += tok.encode("<|end|><|start|>assistant<|channel|>final<|message|><answer>5</answer>")
        rec = build_generation_record(tok, ids, True, inj, tok.specials["<|end|>"], view=GPTOSS.to_canonical)
        self.assertEqual(rec["text"], "<think>W: 2 + 3 = 5</think><answer>5</answer>")
        (s, e), = rec["injected_char_spans"]
        self.assertEqual(rec["text"][s:e], " 5")
        self.assertEqual(rec["think_tokens"], ids.index(tok.specials["<|end|>"]))
        self.assertIn("<|channel|>analysis", rec["native_text"])


class TestGradingNative(unittest.TestCase):
    def test_native_completions_grade_like_mimo(self) -> None:
        for tier in geo_bench.TIERS:
            prob = geo_bench.generate_tier(tier, split="val", count=1)[0]
            reasoning, answer, _ = generate_dataset.build_sft_trace(prob)
            mimo_text = generate_dataset.render_completion_text(reasoning, answer)
            row = {"messages": [{"role": "user", "content": "q"},
                                {"role": "assistant",
                                 "reasoning_content": generate_dataset.sft_reasoning_text(reasoning),
                                 "content": generate_dataset.sft_content_text(answer)}]}
            g_msg = GPTOSS.native_sft_row(row)["messages"][1]
            m_msg = GEMMA.native_sft_row(row)["messages"][1]
            for fmt, native in ((GPTOSS, harmony(g_msg["thinking"], g_msg["content"])),
                                (GEMMA, gemma(m_msg["reasoning_content"], m_msg["content"]))):
                canonical = fmt.to_canonical(native)
                res = geo_bench.verify_prediction(canonical, prob.verifier_meta)
                self.assertTrue(res.passed, (fmt.family, tier, res.reason))
                self.assertEqual(score_completion(canonical, prob.verifier_meta).passed, True)
                msg = completion_message(canonical)
                self.assertEqual(msg["reasoning_content"].strip(), reasoning.strip())
            self.assertTrue(geo_bench.verify_prediction(mimo_text, prob.verifier_meta).passed)

    def test_unfinished_reasoning_has_no_answer(self) -> None:
        prob = geo_bench.generate_tier("stackup", split="val", count=1)[0]
        canonical = GPTOSS.to_canonical("<|channel|>analysis<|message|><answer>1</answer>")
        self.assertIsNone(geo_bench.final_answer_region(canonical))
        self.assertFalse(geo_bench.verify_prediction(canonical, prob.verifier_meta).passed)


class TestNativeRows(unittest.TestCase):
    def test_native_messages(self) -> None:
        msg = {"role": "assistant", "reasoning_content": "\nA = 1\n", "content": "\n<answer>1</answer>"}
        self.assertEqual(GPTOSS.native_assistant_message(msg),
                         {"role": "assistant", "thinking": "A = 1", "content": "<answer>1</answer>"})
        self.assertEqual(GEMMA.native_assistant_message(msg),
                         {"role": "assistant", "reasoning_content": "A = 1", "content": "<answer>1</answer>"})
        self.assertEqual(MIMO.native_assistant_message(msg), msg)

    def test_render_sft_data_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            probs = geo_bench.generate_tier("stackup", split="train", count=2)
            for split in ("sft_train", "sft_val"):
                with open(Path(d) / f"{split}.jsonl", "w", encoding="utf-8") as f:
                    for p in probs:
                        f.write(json.dumps(generate_dataset.build_sft_row(p)[0]) + "\n")
            counts = render_sft_data.render_all(Path(d), "gpt-oss")
            self.assertEqual(counts, {"sft_train": 2, "sft_val": 2})
            rows = [json.loads(x) for x in (Path(d) / "sft_train.gptoss.jsonl").read_text().splitlines()]
            src = [json.loads(x) for x in (Path(d) / "sft_train.jsonl").read_text().splitlines()]
            for r, s in zip(rows, src):
                self.assertEqual(r["messages"][0], s["messages"][0])
                self.assertEqual(r["messages"][1]["thinking"], s["messages"][1]["reasoning_content"].strip("\n"))
                self.assertNotIn("reasoning_content", r["messages"][1])
            render_sft_data.render_all(Path(d), "gemma")
            self.assertTrue((Path(d) / "sft_val.gemma4.jsonl").is_file())
            with self.assertRaises(ValueError):
                render_sft_data.render_all(Path(d), "mimo")


class TestTemplatesAndDefaults(unittest.TestCase):
    def test_fixed_date_template_is_halo_harmony_with_one_line_changed(self) -> None:
        halo = (mf.REPO_DIR / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
        ours = GPTOSS.chat_template_text()
        self.assertEqual(ours, halo.replace('strftime_now("%Y-%m-%d")', f'"{mf.GPTOSS_FIXED_DATE}"'))
        self.assertNotIn("strftime_now", ours)
        self.assertTrue(GEMMA.chat_template_path().is_file())

    def test_mimo_defaults_are_the_existing_ones(self) -> None:
        self.assertEqual(MIMO.base_model, graft_common.BASE_MODEL)
        self.assertEqual((MIMO.temperature, MIMO.top_p, MIMO.top_k),
                         (graft_common.DEFAULT_TEMPERATURE, graft_common.DEFAULT_TOP_P, graft_common.DEFAULT_TOP_K))
        self.assertEqual((MIMO.max_new_tokens, MIMO.batch_size_rtx6000), (30000, 32))
        self.assertEqual(MIMO.run_config_fields(), {})
        self.assertEqual(MIMO.key_prefix, "")
        self.assertEqual(MIMO.sft_yaml, "sft_mimo_9b.yaml")

    def test_other_defaults(self) -> None:
        self.assertEqual((GPTOSS.max_new_tokens, GEMMA.max_new_tokens), (30000, 8000))
        self.assertEqual((GPTOSS.attn_implementation, GEMMA.attn_implementation), ("eager", "sdpa"))
        self.assertEqual(GPTOSS.run_config_fields()["model_family"], "gpt-oss")
        self.assertEqual(mf.resolve_family("gemma4"), "gemma")
        with self.assertRaises(ValueError):
            mf.resolve_family("llama")

    def test_restore_export_eos(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps({"eos_token_id": [200002, 200007, 200012], "x": 1}))
            (Path(d) / "generation_config.json").write_text(json.dumps({"eos_token_id": [200002, 199999, 200012]}))
            self.assertEqual(mf.restore_export_eos(Path(d), GPTOSS), ["config.json"])
            self.assertEqual(json.loads((Path(d) / "config.json").read_text()), {"eos_token_id": 200002, "x": 1})
            self.assertEqual(mf.restore_export_eos(Path(d), GPTOSS), [])
            self.assertEqual(mf.restore_export_eos(Path(d), GEMMA), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
