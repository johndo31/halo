"""Check of the continuous-batching model backend on a tiny random qwen3_5 model (Gated DeltaNet + full attention,
fp32): per-job tokens are identical whether a job decodes alone or shares a batch where rows are evicted, prefilled
into freed slots and merged (left padding, cache trim), with the calculator off and on; and each admitted row's
prefill (logits, linear-attention states, keys/values) is bitwise the batch-1 prefill, whatever its batch-mates' prompt
lengths. Runs on the GPU when there is one (the image installs CUDA-only causal_conv1d / FLA kernels that the model
then calls), on the CPU otherwise; skipped when torch/transformers are missing, or when CUDA-only kernels are
installed without a GPU.

Run with (from projects/inline_calc):
    python3 test_continuous_batching_torch.py
"""

from __future__ import annotations

import importlib.util
import unittest
from typing import Any, Dict, List, Sequence

HAVE_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
CUDA_ONLY_KERNELS = ("causal_conv1d", "fla")  # transformers prefers these over its torch path; they need CUDA tensors
SKIP_REASON = "needs torch and transformers (run in the Halo image)"
DEVICE = None
if HAVE_TORCH:
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    import continuous_batching as cb
    import eval_inline_calc as ev

    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        # fp32 without TF32, so batched and batch-1 forwards agree to float rounding and sampled tokens match exactly.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        installed = [m for m in CUDA_ONLY_KERNELS if importlib.util.find_spec(m) is not None]
        if installed:
            SKIP_REASON = f"CUDA-only kernels installed ({', '.join(installed)}) but no GPU"
        else:
            DEVICE = torch.device("cpu")

EOS = 1
CALC_ALPHABET = "0123456789+*= "  # with the calculator on, sampling is restricted to these (and EOS) so it fires
CALC_PREFIX = "2 + 3 ="  # with the calculator on, every row's first generated tokens: the calculator must fire
CALC_PREFIX_INJECT = " 5"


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
    # On DEVICE before any forward: with CUDA-only causal_conv1d / FLA installed, even this calibration forward runs
    # their kernels, which reject CPU tensors. The random inputs are drawn on the CPU so they are the same everywhere.
    model = model.to(DEVICE)
    inputs = torch.randint(2, 128, (8, 32)).to(DEVICE)
    with torch.no_grad():  # give EOS a near-top logit (least squares on sample hidden states): rows end at varied steps
        out = model(input_ids=inputs, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1].reshape(-1, 64).cpu()
        target = out.logits.reshape(-1, 128).max(-1).values.mean().cpu() * 0.9
        eos_row = torch.linalg.lstsq(hidden, torch.full((hidden.shape[0], 1), float(target))).solution[:, 0]
        model.lm_head.weight[EOS] = eos_row.to(DEVICE)
    return model


if HAVE_TORCH:

    class CalcAlphabetBackend(ev.HFRowBackend):
        """Each row's first generated tokens are CALC_PREFIX (every other logit masked, so the row's generator is
        used exactly as for a sampled token), which the calculator must answer with CALC_PREFIX_INJECT; after it the
        row samples only from CALC_ALPHABET and EOS, so further `12+7=` may fire too."""

        def _choose(self, logits: "torch.Tensor", ids: List[List[int]], *a: Any) -> List[int]:
            logits = logits.clone()
            for b, row in enumerate(ids):
                if len(row) < len(CALC_PREFIX):
                    forced = ord(CALC_PREFIX[len(row)])
                    keep = logits[b, forced].clone()
                    logits[b] = float("-inf")
                    logits[b, forced] = keep
            return super()._choose(logits, ids, *a)

        def _sample(self, logits: "torch.Tensor", gens: Sequence["torch.Generator"]) -> List[int]:
            allowed = torch.full_like(logits, float("-inf"))
            allowed[:, [EOS] + [ord(c) for c in CALC_ALPHABET]] = 0.0
            return super()._sample(logits + allowed, gens)

    class GreedyLoggingBackend(ev.HFRowBackend):
        """Argmax instead of sampling (as gpu_selfcheck's greedy check), logging the logits of every admit/step."""

        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self.logged: List["torch.Tensor"] = []

        def _choose(self, logits: "torch.Tensor", *a: Any) -> List[int]:
            self.logged.append(logits.detach().clone())
            return super()._choose(logits, *a)

        def _sample(self, logits: "torch.Tensor", gens: Sequence["torch.Generator"]) -> List[int]:
            return logits.argmax(-1).tolist()


@unittest.skipUnless(DEVICE is not None, SKIP_REASON)
class TestHFRowBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = tiny_model()
        cls.tok = CharTokenizer()
        # Prompts of different lengths, so rows carry different left padding.
        cls.jobs = [cb.Job(i, "q" * (3 + 7 * (i % 4)) + str(i), cb.sample_seed(0, i)) for i in range(9)]
        # Clearly different prompt lengths (5 to ~160 tokens), admitted together.
        cls.mixed_jobs = [cb.Job(f"m{i}", "x" * n + str(i), cb.sample_seed(1, i))
                          for i, n in enumerate((1, 150, 40, 90, 8))]

    def _backend(self, calc: str = "off") -> "ev.HFRowBackend":
        cls = CalcAlphabetBackend if calc == "on" else ev.HFRowBackend
        return cls(self.model, self.tok, calc=calc, eq_ids={ord("=")} if calc == "on" else set(), gate=None,
                   temperature=0.6, top_p=0.95, top_k=20, device=DEVICE)

    def _run(self, slots: int, refill_min: int = 1, max_new_tokens: int = 40, jobs=None,
             calc: str = "off") -> Dict[Any, Dict[str, Any]]:
        backend = self._backend(calc)
        out: Dict[Any, Dict[str, Any]] = {}
        with torch.no_grad():
            cb.run_continuous(self.jobs if jobs is None else jobs, backend, slots=slots, eos_ids=[EOS],
                              max_new_tokens=max_new_tokens, on_result=lambda j, r: out.__setitem__(j.key, r),
                              refill_min=refill_min, log=lambda s: None)
        return out

    def test_batched_rows_match_decoding_alone(self) -> None:
        alone = self._run(slots=1)
        lengths = {r["gen_tokens"] for r in alone.values()}
        self.assertGreater(len(lengths), 2, "rows should end at different steps")
        self.assertTrue(any(r["finished"] for r in alone.values()))
        for slots, refill_min in ((3, 1), (4, 2), (9, 1)):
            self.assertEqual(self._run(slots, refill_min), alone, f"slots={slots} refill_min={refill_min}")

    def test_mixed_prompt_lengths_admitted_together_match_alone(self) -> None:
        """Short and long prompts admitted in one batch (and refilled into freed slots) give each job exactly its
        batch-1 tokens, with the calculator off and on (on: every row starts with the forced CALC_PREFIX, so the
        calculator fires in every row at a known span, and the injected spans/texts match too)."""
        first_span = [len(CALC_PREFIX), len(CALC_PREFIX) + len(CALC_PREFIX_INJECT)]
        for calc in ("off", "on"):
            alone = self._run(slots=1, jobs=self.mixed_jobs, calc=calc)
            if calc == "on":
                for key, r in alone.items():
                    self.assertGreater(r["calc_fires"], 0, f"the calculator should fire in {key}")
                    self.assertTrue(r["text"].startswith(CALC_PREFIX + CALC_PREFIX_INJECT), key)
                    self.assertEqual((r["injected_token_spans"][0], r["injected_text"][0]),
                                     (first_span, CALC_PREFIX_INJECT), key)
            for slots, refill_min in ((5, 5), (3, 1), (2, 2)):
                batched = self._run(slots, refill_min, jobs=self.mixed_jobs, calc=calc)
                msg = f"calc={calc} slots={slots} refill_min={refill_min}"
                for key in alone:
                    self.assertEqual((batched[key]["calc_fires"], batched[key]["injected_token_spans"],
                                      batched[key]["injected_text"]),
                                     (alone[key]["calc_fires"], alone[key]["injected_token_spans"],
                                      alone[key]["injected_text"]), f"{msg} {key}")
                self.assertEqual(batched, alone, msg)

    def test_admitted_rows_are_bitwise_their_batch1_prefill(self) -> None:
        """Each row of a mixed-length admit has exactly the first-token logits, linear-attention states and (unpadded)
        keys/values of its own batch-1 prefill: no batch-mate or padding enters its prefill."""

        def admit(jobs):
            backend = self._backend()
            seen: List[torch.Tensor] = []
            choose = backend._choose
            backend._choose = lambda logits, *a: (seen.append(logits.clone()), choose(logits, *a))[1]
            with torch.no_grad():
                backend.admit(jobs)
            return backend, seen[0]

        def states(backend, row: int) -> List[torch.Tensor]:
            out: List[torch.Tensor] = []
            n = int(backend.mask[row].sum())
            ev._map_cache_states(backend.cache, lambda name, t: (out.append(
                t[row, ..., -n:, :] if ev._is_seq_state(name) else t[row]), t)[1])
            return out

        batched, logits = admit(self.mixed_jobs)
        for row, job in enumerate(self.mixed_jobs):
            single, single_logits = admit([job])
            self.assertTrue(torch.equal(logits[row], single_logits[0]), f"logits of {job.key}")
            for a, b in zip(states(batched, row), states(single, 0), strict=True):
                self.assertTrue(torch.equal(a, b), f"cache state of {job.key}")
            pad = batched.mask.shape[1] - single.mask.shape[1]
            self.assertFalse(bool(batched.mask[row, :pad].any()))

    def test_rows_admitted_into_a_running_batch_match_decoding_alone(self) -> None:
        """Rows admitted mid-run (after other rows decoded, one was evicted and its padding columns trimmed) into a
        cache longer than their prompt, then shorter than their prompt: right after the merge each new row's cache
        is bitwise its batch-1 prefill (keys/values unpadded, linear-attention states, mask), its first token's logits
        are bitwise the batch-1 ones, its decode logits agree with decoding alone to float rounding and its greedy
        tokens are identical, and the rows already running keep their own tokens."""
        long_a, short_b = cb.Job("a", "y" * 120, 0), cb.Job("b", "z" * 40, 0)
        shorter_c, longer_d = cb.Job("c", "w" * 15, 0), cb.Job("d", "v" * 200, 0)
        steps_after = 12

        def greedy() -> "GreedyLoggingBackend":
            return GreedyLoggingBackend(self.model, self.tok, calc="off", eq_ids=set(), gate=None, temperature=0.6,
                                        top_p=0.95, top_k=20, device=DEVICE)

        def row_states(backend, row: int) -> List["torch.Tensor"]:  # copies: decode updates conv states in place
            out: List[torch.Tensor] = []
            n = int(backend.mask[row].sum())
            ev._map_cache_states(backend.cache, lambda name, t: (out.append(
                (t[row, ..., -n:, :] if ev._is_seq_state(name) else t[row]).clone()), t)[1])
            return out

        def alone(job, n_steps: int):
            b = greedy()
            with torch.no_grad():
                b.admit([job])
                states = row_states(b, 0)
                for _ in range(n_steps):
                    b.step()
            return b.ids[0], [t[0] for t in b.logged], states

        batch = greedy()
        with torch.no_grad():
            batch.admit([long_a, short_b])
            for _ in range(5):
                batch.step()
            batch.evict([1])  # a ends: b's leading padding columns are trimmed
            n_b = len(self.tok.apply_chat_template([{"content": short_b.prompt}])) + 5  # 6th token not yet fed
            self.assertEqual(batch.mask.shape[1], n_b)
            self.assertTrue(bool(batch.mask.all()))
            checks = []
            for job, prompt_is_shorter in ((shorter_c, True), (longer_d, False)):
                cache_len, n_logged = batch.mask.shape[1], len(batch.logged)
                prompt_len = len(self.tok.apply_chat_template([{"content": job.prompt}]))
                self.assertEqual(prompt_len < cache_len, prompt_is_shorter, job.key)
                batch.admit([job])
                row = batch.mask.shape[0] - 1
                self.assertEqual(batch.mask.shape[1], max(cache_len, prompt_len))
                self.assertEqual(int(batch.mask[row].sum()), prompt_len)
                self.assertFalse(bool(batch.mask[row, : batch.mask.shape[1] - prompt_len].any()))
                states = row_states(batch, row)
                for _ in range(steps_after):
                    batch.step()
                checks.append((job, row, n_logged, states))
        for job, row, n_logged, states in checks:
            ids, logits, ref_states = alone(job, len(batch.ids[row]) - 1)  # c also decodes after d's admit
            self.assertEqual(batch.ids[row], ids, f"greedy tokens of {job.key}")
            got = [t[row] for t in batch.logged[n_logged + 1 : n_logged + 1 + steps_after]]
            self.assertTrue(torch.equal(batch.logged[n_logged][0], logits[0]), f"first-token logits of {job.key}")
            for a, b in zip(states, ref_states, strict=True):
                self.assertTrue(torch.equal(a, b), f"cache state of {job.key} after the merge")
            for i, (a, b) in enumerate(zip(got, logits[1 : steps_after + 1], strict=True)):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-4, msg=f"{job.key} decode step {i + 1}")
        b_ids, _, _ = alone(short_b, 5 + 2 * steps_after)
        self.assertEqual(batch.ids[0], b_ids, "the running row b")

    def test_cache_alone_matches_full_recompute(self) -> None:
        """Decoding with the cache gives the tokens a cache-free forward over the whole sequence would."""
        job = self.jobs[2]
        rec = self._run_one(job)
        gen = torch.Generator(device=DEVICE).manual_seed(job.seed)
        backend = self._backend()
        ids = self.tok.encode(self.tok.apply_chat_template([{"content": job.prompt}]))
        generated: List[int] = []
        with torch.no_grad():
            for _ in range(rec["gen_tokens"] + (1 if rec["finished"] else 0)):
                input_ids = torch.tensor([ids + generated], device=DEVICE)
                logits = self.model(input_ids=input_ids, use_cache=False).logits[:, -1, :]
                generated += backend._sample(logits.float(), [gen])
        self.assertEqual(self.tok.decode(generated), rec["text"])

    def _run_one(self, job) -> Dict[str, Any]:
        backend = self._backend()
        out: Dict[str, Any] = {}
        with torch.no_grad():
            cb.run_continuous([job], backend, slots=1, eos_ids=[EOS], max_new_tokens=40,
                              on_result=lambda j, r: out.update(r), log=lambda s: None)
        return out

    def test_eviction_trims_padding_and_keeps_states_batch_major(self) -> None:
        backend = self._backend()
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


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers (run in the Halo image)")
class TestRunConfig(unittest.TestCase):
    def test_calc_semantics_only_for_calculator_arms(self) -> None:
        """Only calculator arms record the calculator semantics: off-arm result fingerprints are unchanged by it."""
        import argparse  # noqa: PLC0415

        from calc_coprocessor import CALC_SEMANTICS  # noqa: PLC0415

        args = argparse.Namespace(dump_offline_grpo=None, model="m", tokenizer="t", calc_repeat_limit=3,
                                  gate_probe=None, split="test", per_tier=None, limit=0, max_new_tokens=64,
                                  temperature=0.6, top_p=0.95, top_k=20, test_set="geo", ood_limit=None,
                                  train_phrasing=False, records_jsonl=None, model_family="mimo")
        for calc, want in (("off", None), ("on", CALC_SEMANTICS), ("gate", CALC_SEMANTICS)):
            args.calc = calc
            cfg = ev.run_config(args, [])
            self.assertEqual(cfg.get("calc_semantics"), want, calc)
            self.assertEqual("calc_semantics" in cfg, calc != "off", calc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
