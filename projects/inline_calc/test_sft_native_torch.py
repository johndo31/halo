"""SFT rows and prompts of gpt-oss-20b and Gemma 4 (26B-A4B, E4B) under Halo's own data code and the real tokenizers.

For each model, with the recipe's chat template, marker and eos settings (sft_gptoss_20b.yaml, sft_gemma4_26b.yaml):
- the evaluator's generation prompt is byte-identical to the prompt part of the rendered training row, and the
  training row is that prompt plus the native completion the model is asked to generate;
- Halo's completion-only collator (halo.data.collators.factory.select_data_collator, padded route) trains exactly the
  assistant turn(s): the full reasoning and the answer with their markers and terminators, and nothing of the system
  or user turns; the trained text maps back to the canonical `<think>R</think>C` of the SFT trace;
- the canonical view of a native completion decoded from token ids keeps every marker.

Needs torch, transformers 5.24 and the tokenizer files of openai/gpt-oss-20b and google/gemma-4-26B-A4B-it (a few
MB from the Hub, no weights; skipped when they cannot be fetched). Run from projects/inline_calc:
    python3 test_sft_native_torch.py
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from typing import Any, Dict, List

import generate_dataset
import geo_bench
import model_formats as mf

HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "yaml", "jinja2"))
if HAVE_DEPS:
    import yaml

    sys.path.insert(0, str(mf.REPO_DIR))


def load_tokenizer_and_configs(repo: str):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    try:
        tok = AutoTokenizer.from_pretrained(repo)
        cfg = AutoConfig.from_pretrained(repo)
        gen = GenerationConfig.from_pretrained(repo)
    except Exception as e:  # offline or gated
        raise unittest.SkipTest(f"cannot fetch the tokenizer/config of {repo}: {type(e).__name__}") from None
    return tok, cfg, gen


def sft_rows(n_per_tier: int = 1) -> List[Dict[str, Any]]:
    rows = []
    for tier in geo_bench.TIERS:
        for p in geo_bench.generate_tier(tier, split="train", count=n_per_tier):
            rows.append(generate_dataset.build_sft_row(p)[0])
    return rows


@unittest.skipUnless(HAVE_DEPS, "needs torch, transformers, pyyaml and jinja2")
class _NativeSFTBase:
    family = ""

    @classmethod
    def setUpClass(cls) -> None:
        from halo.data.chat_render import render_conversation, tokenize_rendered
        from halo.models.introspection.config_access import apply_config_overrides
        from halo.model_loading.tokenizer_setup import load_chat_template

        cls.fmt = mf.get_format(cls.family)
        cls.recipe = yaml.safe_load((mf.PROJECT_DIR / cls.fmt.sft_yaml).read_text())
        cls.tok, cls.cfg, cls.gen = load_tokenizer_and_configs(cls.fmt.base_model)
        # As Halo's tokenizer setup: the recipe's template replaces the shipped one (force_chat_template: true).
        assert cls.recipe["force_chat_template"] is True
        cls.tok.chat_template = load_chat_template(str(mf.REPO_DIR / cls.recipe["chat_template"]))
        overrides = {k: v for k, v in (cls.recipe.get("model_init_kwargs") or {}).items()}
        apply_config_overrides(cls.cfg, overrides)
        cls.render_conversation = staticmethod(render_conversation)
        cls.tokenize_rendered = staticmethod(tokenize_rendered)

    def _collator(self):
        from halo.data.collators.factory import select_data_collator

        return select_data_collator(self.tok, train_on_completions_only=True,
                                    assistant_message_template=self.recipe["assistant_message_template"],
                                    model_config=self.cfg, generation_config=self.gen)

    def _render(self, row: Dict[str, Any]) -> str:
        native = self.fmt.native_sft_row(row)
        return self.render_conversation(self.tok, native["messages"], native, conversation_field="messages")

    def _completion(self, row: Dict[str, Any]) -> str:
        """The native text the model generates after the generation prompt for this row's assistant turn."""
        msg = self.fmt.native_sft_row(row)["messages"][1]
        if self.family == "gpt-oss":
            return (f"<|channel|>analysis<|message|>{msg['thinking']}<|end|>"
                    f"<|start|>assistant<|channel|>final<|message|>{msg['content']}<|return|>")
        return f"<|channel>thought\n{msg['reasoning_content']}\n<channel|>{msg['content']}<turn|>\n"

    def _gen_prompt(self, prompt: str) -> str:
        import eval_inline_calc as ev

        return ev.render_generation_prompt(self.tok, prompt, self.fmt)

    def test_training_row_is_eval_prompt_plus_native_completion(self) -> None:
        for row in sft_rows():
            text = self._render(row)
            prompt = self._gen_prompt(row["messages"][0]["content"])
            self.assertEqual(text, prompt + self._completion(row))

    def test_loss_mask_covers_exactly_the_assistant_reasoning_and_answer(self) -> None:
        collator = self._collator()
        rows = sft_rows()
        feats, texts = [], []
        for row in rows:
            text = self._render(row)
            texts.append(text)
            enc = self.tokenize_rendered(self.tok, text, truncation=False, padding=False)
            feats.append({"input_ids": list(enc["input_ids"])})
        batch = collator(feats)
        for i, row in enumerate(rows):
            ids = feats[i]["input_ids"]
            n = len(ids)
            labels = batch["labels"][i].tolist()
            ids_b = batch["input_ids"][i].tolist()
            # Real tokens of this row (padding on either side).
            start = next(k for k in range(len(ids_b)) if ids_b[k:k + n] == ids)
            lab = labels[start:start + n]
            trained = [k for k, v in enumerate(lab) if v != -100]
            self.assertTrue(trained, "the row trains no token")
            prompt_len = len(self.tokenize_rendered(self.tok, self._gen_prompt(row["messages"][0]["content"]),
                                                    truncation=False, padding=False)["input_ids"])
            marker = self.tok.encode(self.recipe["assistant_message_template"], add_special_tokens=False)
            # Spans start at the assistant marker that ends the generation prompt and are contiguous to the turn end.
            self.assertEqual(trained[0], prompt_len - len(marker))
            self.assertEqual(ids[trained[0]:prompt_len], marker)
            completion_ids = self.tok.encode(self._completion(row), add_special_tokens=False)
            if self.fmt.is_gemma:  # the template's newline after <turn|> is not part of the turn
                completion_ids = completion_ids[:-1]
            self.assertEqual(trained, list(range(trained[0], prompt_len + len(completion_ids))))
            self.assertEqual(ids[prompt_len:prompt_len + len(completion_ids)], completion_ids)
            # What trains, minus the marker, is the model's whole completion; its canonical view is the trace.
            decoded = self.tok.decode([ids[k] for k in trained[len(marker):]], skip_special_tokens=False)
            canonical = self.fmt.to_canonical(decoded)
            msg = row["messages"][1]
            head = canonical.split("</think>")[0]
            self.assertTrue(head.startswith("<think>"))
            self.assertEqual(head[len("<think>"):].strip("\n"), msg["reasoning_content"].strip("\n"))
            self.assertEqual(canonical.split("</think>", 1)[1].strip(), msg["content"].strip())
            self.assertTrue(geo_bench.extract_answer_block(canonical))

    def test_decoded_completion_keeps_markers(self) -> None:
        row = sft_rows()[0]
        ids = self.tok.encode(self._completion(row), add_special_tokens=False)
        self.assertNotIn("<think>", self.tok.decode(ids, skip_special_tokens=True))
        canonical = self.fmt.to_canonical(self.tok.decode(ids, skip_special_tokens=False))
        self.assertTrue(canonical.startswith("<think>"))
        self.assertEqual(canonical.count("</think>"), 1)
        import eval_inline_calc as ev

        stop = ev.eos_token_ids(self.tok, None, self.fmt)
        self.assertIn(ids[-1] if self.family == "gpt-oss" else ids[-2], stop)
        close = mf.token_id(self.tok, self.fmt.think_close_token)
        self.assertNotIn(close, stop)  # the reasoning close never stops generation


class TestGptOssSFT(_NativeSFTBase, unittest.TestCase):
    family = "gpt-oss"

    def test_end_is_a_training_terminator_only(self) -> None:
        from halo.data.turn_markers import resolve_eos_token_ids

        end = mf.token_id(self.tok, "<|end|>")
        self.assertIn(end, resolve_eos_token_ids(self.tok, self.cfg, self.gen))
        import eval_inline_calc as ev

        self.assertEqual(ev.eos_token_ids(self.tok, None, self.fmt),
                         sorted({mf.token_id(self.tok, "<|return|>"), mf.token_id(self.tok, "<|call|>")}))

    def test_prompt_has_the_fixed_date(self) -> None:
        self.assertIn(f"Current date: {mf.GPTOSS_FIXED_DATE}\n", self._gen_prompt("q"))


class TestGemma4SFT(_NativeSFTBase, unittest.TestCase):
    family = "gemma"

    def test_halo_template_prompt_equals_hub_template_with_thinking(self) -> None:
        from transformers import AutoTokenizer

        hub = AutoTokenizer.from_pretrained(self.fmt.base_model)
        msgs = [{"role": "user", "content": "q"}]
        self.assertEqual(self._gen_prompt("q"),
                         hub.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True))
        self.assertIn("<|think|>", self._gen_prompt("q"))


class TestGemma4E4BSFT(TestGemma4SFT):
    """gemma-4-E4B renders the same rows through the same template (its hub template differs from the 26B's only in
    the thinking-off branch, which is never used here)."""

    family = "gemma-e4b"

    def test_rows_render_like_the_26b(self) -> None:
        other = mf.get_format("gemma")
        self.assertEqual((self.fmt.hf_dataset, self.fmt.data_key), (other.hf_dataset, other.data_key))
        self.assertEqual(self.fmt.chat_template, other.chat_template)
        row = sft_rows()[0]
        self.assertEqual(self.fmt.native_sft_row(row), other.native_sft_row(row))


if __name__ == "__main__":
    unittest.main(verbosity=2)
