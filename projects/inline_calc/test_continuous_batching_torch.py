"""CPU check of the continuous-batching model backend on a tiny random qwen3_5 model (Gated DeltaNet + full
attention, fp32): per-job tokens are identical whether a job decodes alone or shares a batch where rows are
evicted, prefilled into freed slots and merged (left padding, cache trim). Needs torch and transformers (the image);
skipped elsewhere.

Run with (from projects/inline_calc):
    python3 test_continuous_batching_torch.py
"""

from __future__ import annotations

import importlib.util
import unittest
from typing import Any, Dict, List, Sequence

HAVE_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
if HAVE_TORCH:
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    import continuous_batching as cb
    import eval_inline_calc as ev

EOS = 1


class CharTokenizer:
    """Left-padding character tokenizer over ids 2..127 (0 pad, 1 EOS) with a one-line chat template."""

    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True) -> str:
        return f"U:{messages[0]['content']}\nA:"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [min(127, max(2, ord(c))) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids if i > 1)

    def convert_tokens_to_ids(self, token: str) -> int:
        return -1

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False) -> Dict[str, Any]:
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
        return {"input_ids": ids, "attention_mask": mask}


def tiny_model():
    text = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                max_position_embeddings=512)
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision)).eval()
    with torch.no_grad():  # give EOS a near-top logit (least squares on sample hidden states): rows end at varied steps
        out = model(input_ids=torch.randint(2, 128, (8, 32)), output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1].reshape(-1, 64)
        target = out.logits.reshape(-1, 128).max(-1).values.mean() * 0.9
        model.lm_head.weight[EOS] = torch.linalg.lstsq(hidden, torch.full((hidden.shape[0], 1), target)).solution[:, 0]
    return model


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers (run in the Halo image)")
class TestHFRowBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = tiny_model()
        cls.tok = CharTokenizer()
        # Prompts of different lengths, so rows carry different left padding.
        cls.jobs = [cb.Job(i, "q" * (3 + 7 * (i % 4)) + str(i), cb.sample_seed(0, i)) for i in range(9)]

    def _run(self, slots: int, refill_min: int = 1, max_new_tokens: int = 40) -> Dict[Any, Dict[str, Any]]:
        backend = ev.HFRowBackend(self.model, self.tok, calc="off", eq_ids=set(), gate=None, temperature=0.6,
                                  top_p=0.95, top_k=20, device=torch.device("cpu"))
        out: Dict[Any, Dict[str, Any]] = {}
        with torch.no_grad():
            cb.run_continuous(self.jobs, backend, slots=slots, eos_ids=[EOS], max_new_tokens=max_new_tokens,
                              on_result=lambda j, r: out.__setitem__(j.key, r), refill_min=refill_min,
                              log=lambda s: None)
        return out

    def test_batched_rows_match_decoding_alone(self) -> None:
        alone = self._run(slots=1)
        lengths = {r["gen_tokens"] for r in alone.values()}
        self.assertGreater(len(lengths), 2, "rows should end at different steps")
        self.assertTrue(any(r["finished"] for r in alone.values()))
        for slots, refill_min in ((3, 1), (4, 2), (9, 1)):
            self.assertEqual(self._run(slots, refill_min), alone, f"slots={slots} refill_min={refill_min}")

    def test_cache_alone_matches_full_recompute(self) -> None:
        """Decoding with the cache gives the tokens a cache-free forward over the whole sequence would."""
        job = self.jobs[2]
        rec = self._run_one(job)
        gen = torch.Generator().manual_seed(job.seed)
        backend = ev.HFRowBackend(self.model, self.tok, calc="off", eq_ids=set(), gate=None, temperature=0.6,
                                  top_p=0.95, top_k=20, device=torch.device("cpu"))
        ids = self.tok.encode(self.tok.apply_chat_template([{"content": job.prompt}]))
        generated: List[int] = []
        with torch.no_grad():
            for _ in range(rec["gen_tokens"] + (1 if rec["finished"] else 0)):
                logits = self.model(input_ids=torch.tensor([ids + generated]), use_cache=False).logits[:, -1, :]
                generated += backend._sample(logits.float(), [gen])
        self.assertEqual(self.tok.decode(generated), rec["text"])

    def _run_one(self, job) -> Dict[str, Any]:
        backend = ev.HFRowBackend(self.model, self.tok, calc="off", eq_ids=set(), gate=None, temperature=0.6,
                                  top_p=0.95, top_k=20, device=torch.device("cpu"))
        out: Dict[str, Any] = {}
        with torch.no_grad():
            cb.run_continuous([job], backend, slots=1, eos_ids=[EOS], max_new_tokens=40,
                              on_result=lambda j, r: out.update(r), log=lambda s: None)
        return out

    def test_eviction_trims_padding_and_keeps_states_batch_major(self) -> None:
        backend = ev.HFRowBackend(self.model, self.tok, calc="off", eq_ids=set(), gate=None, temperature=0.6,
                                  top_p=0.95, top_k=20, device=torch.device("cpu"))
        with torch.no_grad():
            backend.admit(self.jobs[:2])  # short and long prompt
            backend.step()
            long_len = backend.mask.shape[1]
            backend.admit([self.jobs[3]])  # longest prompt: the running rows are padded on the left
            self.assertGreater(backend.mask.shape[1], long_len)
            backend.evict([0, 1])  # drop it again: its extra padding columns are trimmed
            self.assertEqual(backend.mask.shape[1], long_len)
            self.assertTrue(bool(backend.mask[:, 0].any()))
            for layer in backend.cache.layers:
                for name in ("keys", "conv_states", "recurrent_states"):
                    v = getattr(layer, name, None)
                    t = v[0] if isinstance(v, dict) else v
                    if t is not None:
                        self.assertEqual(t.shape[0], 2)
            self.assertEqual(len(backend.step()), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
