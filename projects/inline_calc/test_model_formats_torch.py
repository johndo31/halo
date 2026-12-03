"""Generation parity of the continuous-batching backend on tiny random gpt-oss and Gemma 4 models (fp32, CPU): the
26B-A4B layout (MoE, k_eq_v) and the E4B layout (dense, KV-shared layers, per-layer inputs).

Both families build `DynamicCache(config)` with sliding-window layers that keep only the last window, which the
left-padded row merge cannot line up with its mask; for these formats HFRowBackend prefills into a config-less
`DynamicCache()` (every layer full length, the sliding mask still applied). The tiny models use a 4-token window, so
every sequence runs far past it. Checked against plain `model.generate` (greedy, the model's own sliding cache):
- each job decoded alone, and the same jobs through row merges, evictions and refills, give generate's tokens;
- with the calculator on, a row whose reasoning ends in `W: 2 + 3 =` gets ` 5` injected inside the reasoning, and its
  continuation after the injection equals generate's continuation from the same prefix; batched rows match alone.

Run with (from projects/inline_calc, in an environment with torch and transformers 5.24):
    python3 test_model_formats_torch.py
"""

from __future__ import annotations

import importlib.util
import unittest
from typing import Any, Dict, List, Sequence

HAVE_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
SKIP_REASON = "needs torch and transformers"
if HAVE_TORCH:
    import torch

    import continuous_batching as cb
    import eval_inline_calc as ev
    from model_formats import get_format

SPECIALS = {
    "gpt-oss": ["<|return|>", "<|call|>", "<|start|>", "<|end|>", "<|channel|>", "<|message|>"],
    "gemma": ["<turn|>", "<eos>", "<|tool_response>", "<|turn>", "<|channel>", "<channel|>"],
}
SPECIALS["gemma-e4b"] = SPECIALS["gemma"]
VOCAB = 128
CHAR0 = 16  # ids of printable characters start here (id 0 is padding, specials follow it)


class StubTokenizer:
    """Characters plus the format's special tokens as single ids, and a one-line native chat template."""

    pad_token_id = 0
    unk_token_id = None

    def __init__(self, family: str) -> None:
        self.family = family
        self.specials = {t: i + 1 for i, t in enumerate(SPECIALS[family])}
        self.by_id = {i: t for t, i in self.specials.items()}

    def __len__(self) -> int:
        return VOCAB

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw) -> str:
        q = messages[0]["content"]
        if self.family == "gpt-oss":
            return f"<|start|>user<|message|>{q}<|end|><|start|>assistant"
        return f"<|turn>user\n{q}<turn|>\n<|turn>model\n"

    def convert_tokens_to_ids(self, token: str):
        return self.specials.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out, i = [], 0
        while i < len(text):
            hit = next((t for t in self.specials if text.startswith(t, i)), None)
            if hit:
                out.append(self.specials[hit])
                i += len(hit)
            else:
                out.append(min(VOCAB - 1, CHAR0 + max(0, ord(text[i]) - 32)) if text[i] != "\n" else CHAR0 - 1)
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            i = int(i)
            if i in self.by_id:
                if not skip_special_tokens:
                    parts.append(self.by_id[i])
            elif i == CHAR0 - 1:
                parts.append("\n")
            elif i >= CHAR0:
                parts.append(chr(i - CHAR0 + 32))
        return "".join(parts)

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False) -> Dict[str, Any]:
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        return {"input_ids": torch.tensor([[0] * (width - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])}


LAYERS = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]


def tiny_model(family: str):
    torch.manual_seed(0)
    if family == "gpt-oss":
        from transformers import GptOssConfig, GptOssForCausalLM

        cfg = GptOssConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=64, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_local_experts=4,
                           num_experts_per_tok=2, sliding_window=4, layer_types=LAYERS, max_position_embeddings=512,
                           pad_token_id=0, eos_token_id=1, attn_implementation="eager",
                           rope_scaling={"rope_type": "yarn", "factor": 4.0, "beta_fast": 32.0, "beta_slow": 1.0,
                                         "original_max_position_embeddings": 128, "truncate": False})
        model = GptOssForCausalLM(cfg)
        with torch.no_grad():  # live, non-trivial attention sinks
            for layer in model.model.layers:
                layer.self_attn.sinks.normal_(0, 1)
    elif family == "gemma-e4b":
        from transformers import Gemma4Config, Gemma4ForConditionalGeneration

        # Dense like gemma-4-E4B: per-layer inputs, and the last 2 of 6 layers KV-shared (they read the keys/values
        # of the last earlier layer of their type and write no cache layer).
        text = dict(vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=1, head_dim=16, global_head_dim=32,
                    attention_k_eq_v=False, enable_moe_block=False, num_kv_shared_layers=2,
                    hidden_size_per_layer_input=8, sliding_window=4,
                    layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                                 "sliding_attention", "full_attention"],
                    max_position_embeddings=512, final_logit_softcapping=30.0,
                    rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                                        "rope_type": "proportional"},
                                     "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
                    pad_token_id=0, eos_token_id=1, bos_token_id=2)
        vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=16, global_head_dim=16)
        model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=vision, audio_config=None))
        model.config._attn_implementation = "sdpa"
        model.config.get_text_config()._attn_implementation = "sdpa"
    else:
        from transformers import Gemma4Config, Gemma4ForConditionalGeneration

        text = dict(vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, hidden_size=64, intermediate_size=64,
                    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                    num_global_key_value_heads=1, attention_k_eq_v=True, enable_moe_block=True, num_experts=4,
                    top_k_experts=2, moe_intermediate_size=32, sliding_window=4, layer_types=LAYERS,
                    max_position_embeddings=512, final_logit_softcapping=30.0, hidden_size_per_layer_input=0,
                    rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                                        "rope_type": "proportional"},
                                     "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
                    pad_token_id=0, eos_token_id=1, bos_token_id=2)
        vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=16, global_head_dim=16)
        model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=vision, audio_config=None))
        model.config._attn_implementation = "sdpa"
        model.config.get_text_config()._attn_implementation = "sdpa"
    model.eval()
    eos = StubTokenizer(family).specials[get_format(family).eos_tokens[0]]
    inputs = torch.randint(CHAR0, VOCAB, (8, 32))
    with torch.no_grad():  # give EOS a near-top logit so rows end at varied steps
        out = model(input_ids=inputs, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1].reshape(-1, 64)
        target = out.logits.reshape(-1, VOCAB).max(-1).values.mean() * 0.9
        row = torch.linalg.lstsq(hidden, torch.full((hidden.shape[0], 1), float(target))).solution[:, 0]
        model.get_output_embeddings().weight[eos] = row
    return model


if HAVE_TORCH:

    class GreedyBackend(ev.HFRowBackend):
        """Argmax instead of sampling; rows listed in `force` first emit those token ids (other logits masked)."""

        force: List[int] = []

        def _choose(self, logits, ids, *a):
            logits = logits.clone()
            for b, row in enumerate(ids):
                if len(row) < len(self.force):
                    keep = logits[b, self.force[len(row)]].clone()
                    logits[b] = float("-inf")
                    logits[b, self.force[len(row)]] = keep
            return super()._choose(logits, ids, *a)

        def _sample(self, logits, gens):
            return logits.argmax(-1).tolist()


@unittest.skipUnless(HAVE_TORCH, SKIP_REASON)
class _ParityBase:
    family = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fmt = get_format(cls.family)
        cls.tok = StubTokenizer(cls.family)
        cls.model = tiny_model(cls.family)
        cls.eos = [cls.tok.specials[t] for t in cls.fmt.eos_tokens]
        cls.jobs = [cb.Job(f"j{i}", "q" * n + str(i), 0) for i, n in enumerate((3, 40, 9, 25, 1, 60))]

    def _backend(self, calc: str = "off", force: Sequence[int] = ()):
        b = GreedyBackend(self.model, self.tok, calc=calc, eq_ids={self.tok.encode("=")[0]} if calc == "on" else set(),
                          gate=None, temperature=1.0, top_p=1.0, top_k=0, device=torch.device("cpu"), fmt=self.fmt)
        b.force = list(force)
        return b

    def _run(self, jobs, slots: int, refill_min: int = 1, max_new: int = 30, calc: str = "off", force=()):
        backend = self._backend(calc, force)
        out: Dict[Any, Any] = {}
        ids_by_key: Dict[Any, List[int]] = {}
        orig = backend.finish

        def finish(row, ended_by_eos):
            ids_by_key[backend_keys[row]] = list(backend.ids[row])
            return orig(row, ended_by_eos)

        backend_keys: List[Any] = []
        orig_admit, orig_evict = backend.admit, backend.evict
        backend.admit = lambda js: (backend_keys.extend(j.key for j in js), orig_admit(js))[1]

        def evict(keep):
            backend_keys[:] = [backend_keys[i] for i in keep]
            orig_evict(keep)

        backend.evict, backend.finish = evict, finish
        with torch.no_grad():
            cb.run_continuous(jobs, backend, slots=slots, eos_ids=self.eos, max_new_tokens=max_new,
                              on_result=lambda j, r: out.__setitem__(j.key, r), refill_min=refill_min,
                              log=lambda s: None)
        return out, ids_by_key

    def _prompt_ids(self, job) -> List[int]:
        return self.tok.encode(ev.render_generation_prompt(self.tok, job.prompt, self.fmt))

    def _generate(self, prefix: List[int], n: int) -> List[int]:
        x = torch.tensor([prefix])
        with torch.no_grad():
            y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False,
                                    eos_token_id=self.eos, pad_token_id=0, top_k=None, top_p=None, temperature=None)
        return y[0, len(prefix):].tolist()

    def test_cache_layers_keep_the_full_sequence(self) -> None:
        backend = self._backend()
        with torch.no_grad():
            backend.admit(self.jobs[:2])
            for _ in range(12):
                backend.step()
        cols = backend.mask.shape[1]
        self.assertGreater(cols, 4 * 4)  # far past the 4-token window
        n_layers = self.model.config.get_text_config().num_hidden_layers
        shared = getattr(self.model.config.get_text_config(), "num_kv_shared_layers", 0) or 0
        self.assertEqual(len(backend.cache.layers), n_layers - shared)  # KV-shared layers add no cache layer
        for layer in backend.cache.layers:
            self.assertEqual(type(layer).__name__, "DynamicLayer")
            self.assertEqual(layer.keys.shape[-2], cols)

    def test_alone_and_batched_match_generate(self) -> None:
        alone, alone_ids = self._run(self.jobs, slots=1)
        self.assertGreater(len({r["gen_tokens"] for r in alone.values()}), 1, "rows should end at different steps")
        for job in self.jobs:
            ref = self._generate(self._prompt_ids(job), 30)
            self.assertEqual(alone_ids[job.key], ref, f"{self.family} {job.key} alone vs generate")
        for slots, refill in ((2, 1), (3, 2), (6, 1)):
            batched, batched_ids = self._run(self.jobs, slots=slots, refill_min=refill)
            self.assertEqual(batched_ids, alone_ids, f"{self.family} slots={slots} refill_min={refill}")
            self.assertEqual(batched, alone)

    def test_calculator_fires_in_reasoning_and_continuation_matches_generate(self) -> None:
        opener = "<|channel|>analysis<|message|>" if self.family == "gpt-oss" else "<|channel>thought\n"
        # A labelled line, as the SFT traces write: an expression glued to the reasoning opener does not parse (the
        # same holds for MiMo's `<think>2 + 3 =`; calc_coprocessor is unchanged).
        force = self.tok.encode(opener + "W: 2 + 3 =")
        res, ids = self._run(self.jobs[:4], slots=1, calc="on", force=force, max_new=40)
        for job in self.jobs[:4]:
            r = res[job.key]
            self.assertGreaterEqual(r["calc_fires"], 1, job.key)
            self.assertEqual(r["injected_text"][0], " 5")
            self.assertTrue(r["text"].startswith("<think>"), r["text"])
            s, e = r["injected_char_spans"][0]
            self.assertEqual(r["text"][s:e], " 5")
            ts, te = r["injected_token_spans"][0]
            self.assertEqual(ts, len(force))
            row = ids[job.key]
            nxt = r["injected_token_spans"][1][0] if r["calc_fires"] > 1 else len(row)
            ref = self._generate(self._prompt_ids(job) + row[:te], nxt - te)
            self.assertEqual(row[te:nxt], ref[: nxt - te], f"{self.family} {job.key} after the injection")
        batched, batched_ids = self._run(self.jobs[:4], slots=2, calc="on", force=force, max_new=40)
        self.assertEqual(batched_ids, ids)
        self.assertEqual(batched, res)


class TestGptOssParity(_ParityBase, unittest.TestCase):
    family = "gpt-oss"


class TestGemma4Parity(_ParityBase, unittest.TestCase):
    family = "gemma"


class TestGemma4E4BParity(_ParityBase, unittest.TestCase):
    """Dense Gemma 4 with KV-shared layers (num_kv_shared_layers > 0) and per-layer inputs."""

    family = "gemma-e4b"

    def test_recipe_lora_regex_targets_the_text_tower_only(self) -> None:
        import re

        import yaml

        from model_formats import PROJECT_DIR

        rx = yaml.safe_load((PROJECT_DIR / self.fmt.sft_yaml).read_text())["lora_target_modules"]
        self.assertIsInstance(rx, str)
        linear = [n for n, m in self.model.named_modules() if isinstance(m, torch.nn.Linear)]
        hit = [n for n in linear if re.fullmatch(rx, n)]
        self.assertTrue(hit)
        self.assertTrue(all(n.startswith("model.language_model.layers.") for n in hit))
        self.assertTrue(any(n.endswith("mlp.down_proj") for n in hit))
        self.assertTrue(any(n.endswith("self_attn.q_proj") for n in hit))
        self.assertFalse([n for n in linear if "vision" in n and n in hit])


if __name__ == "__main__":
    unittest.main(verbosity=2)
