"""CPU test: SFT and offline GRPO rows render to exactly one think block under the target model's real template.

Downloads `chat_template.jinja` of XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B from huggingface.co (public, no token;
cached in $INLINE_CALC_CACHE or the system temp dir) and skips if the download is impossible.

Rendering paths, in order of preference:
  1. jinja2, when importable (it is in the Halo image): the downloaded template itself, with the
     `{% generation %}` tag and `tojson(ensure_ascii=...)` that transformers adds.
  2. Always: `graft_common.render_mimo_chat`, a faithful port of the template's no-tools path. The test first
     asserts that every template fragment the port depends on is present verbatim in the downloaded file, and
     when jinja2 is available it asserts the port renders identically.
Halo's own renderer (halo.data.chat_render -> tokenizer.apply_chat_template) needs transformers and is not
importable on a bare CPU Python; it calls the same template with the message dicts unchanged.

Run (from projects/inline_calc): python3 test_chat_template.py
"""

from __future__ import annotations

import os
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import geo_bench
import generate_dataset
import graft_common

TEMPLATE_URL = f"https://huggingface.co/{graft_common.BASE_MODEL}/resolve/main/chat_template.jinja"


def _template_text() -> Optional[str]:
    cache = Path(os.environ.get("INLINE_CALC_CACHE", tempfile.gettempdir())) / "inline_calc_mimo_chat_template.jinja"
    if cache.exists() and cache.stat().st_size > 0:
        return cache.read_text(encoding="utf-8")
    try:
        with urllib.request.urlopen(TEMPLATE_URL, timeout=30) as resp:
            text = resp.read().decode("utf-8")
    except Exception:
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    return text


def _jinja_renderer(template_text: str) -> Optional[Callable[..., str]]:
    try:
        import json

        from jinja2 import nodes
        from jinja2.ext import Extension
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        return None

    class GenerationTag(Extension):  # transformers' {% generation %} marks assistant tokens; it renders its body
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

        def _render(self, caller):
            return caller()

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent)
    template = env.from_string(template_text)

    def render(messages: List[Dict[str, Any]], add_generation_prompt: bool = False, **kw: Any) -> str:
        return template.render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)

    return render


class TestChatTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.template = _template_text()
        if cls.template is None:
            raise unittest.SkipTest(f"could not download {TEMPLATE_URL}")
        r = _jinja_renderer(cls.template)
        cls.jinja = staticmethod(r) if r is not None else None  # plain function, not bound as a method
        cls.renderers = [("port", graft_common.render_mimo_chat)]
        if cls.jinja is not None:
            cls.renderers.insert(0, ("jinja2", cls.jinja))
        print(f"[TEMPLATE] renderers: {[name for name, _ in cls.renderers]}")
        cls.problems = [
            geo_bench.generate_tier(t, split="train", count=3)[2] for t in geo_bench.TIERS
        ]

    def test_01_port_matches_template(self) -> None:
        for frag in graft_common.TEMPLATE_FRAGMENTS:
            self.assertIn(frag, self.template, f"template changed: fragment missing: {frag}")
        if self.jinja is None:
            print("[TEMPLATE] jinja2 not installed: checked the port's fragments against the downloaded template")
            return
        row, _, _ = generate_dataset.build_sft_row(self.problems[0])
        convs = [row["messages"], row["messages"][:1]]
        for conv in convs:
            for gen in (False, True):
                self.assertEqual(
                    graft_common.render_mimo_chat(conv, add_generation_prompt=gen),
                    self.jinja(conv, add_generation_prompt=gen),
                )

    def _assert_single_think(self, rendered_completion: str, reasoning: str) -> None:
        self.assertEqual(rendered_completion.count("<think>"), 1, rendered_completion[:200])
        self.assertEqual(rendered_completion.count("</think>"), 1)
        block = rendered_completion.split("<think>", 1)[1].split("</think>", 1)[0]
        self.assertEqual(block, reasoning)
        self.assertTrue(block.strip())
        self.assertNotIn("<think></think>", rendered_completion)

    def test_02_sft_row(self) -> None:
        for name, render in self.renderers:
            for prob in self.problems:
                row, _, _ = generate_dataset.build_sft_row(prob)
                msgs = row["messages"]
                full = render(msgs)
                gen_prompt = render(msgs[:1], add_generation_prompt=True)
                # Eval's generation prompt is a prefix of the training text ...
                self.assertTrue(full.startswith(gen_prompt), name)
                self.assertTrue(gen_prompt.endswith(graft_common.ASSISTANT_PREFIX))
                completion = full[len(gen_prompt) :]
                # ... and what follows is exactly what the model is taught to emit, ending the turn.
                reasoning = msgs[1]["reasoning_content"]
                self.assertEqual(completion, f"<think>{reasoning}</think>{msgs[1]['content']}<|im_end|>")
                self._assert_single_think(completion, reasoning)
                self.assertIn("<answer>", completion.split("</think>", 1)[1])
                # Halo's SFT completion mask starts after assistant_message_template: one assistant turn.
                self.assertEqual(full.count(graft_common.ASSISTANT_PREFIX), 1)
                self.assertEqual(geo_bench.verify_prediction(completion, prob.verifier_meta).passed, True)

    def test_03_grpo_row(self) -> None:
        """Simulates halo.data.pipeline.prompt_completion.render_prompt_completions on a dumped row."""
        for name, render in self.renderers:
            prob = self.problems[1]
            reasoning, answer, _ = generate_dataset.build_sft_trace(prob)
            sampled = generate_dataset.render_completion_text(reasoning, answer)  # what generate() returns
            row = graft_common.make_offline_grpo_row(prob.prompt, [sampled, sampled.replace("=", "= ", 1)], [1.0, 0.5])
            prompt_text = render(row["prompt"])
            for comp in row["completions"]:
                full = render(row["prompt"] + comp)
                self.assertTrue(full.startswith(prompt_text), name)
                completion_text = full[len(prompt_text) :]
                self.assertTrue(completion_text.startswith(graft_common.ASSISTANT_PREFIX + "<think>"))
                self._assert_single_think(completion_text, comp[0]["reasoning_content"])
                self.assertNotIn("<think>", comp[0]["content"])
            # The eval generation prompt + the sampled text reproduces the rendered training text exactly.
            gen_prompt = render(row["prompt"], add_generation_prompt=True)
            self.assertEqual(gen_prompt + sampled + "<|im_end|>", render(row["prompt"] + row["completions"][0]))

    def test_04_old_format_regression(self) -> None:
        """The previous rows (thinking inside `content`) render an empty think block first: the bug being fixed."""
        for _, render in self.renderers:
            bad = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nx = 1\n</think>\n<answer>1</answer>"}]
            out = render(bad)
            self.assertIn("<think></think><think>", out)
            self.assertEqual(out.count("<think>"), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
