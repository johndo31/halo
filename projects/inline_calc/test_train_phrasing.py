"""CPU tests for train_phrasing.py: varied training wordings that keep every value, stay disjoint from the
ood_eval.py layouts, are deterministic, keep ~30% original rows, and still make valid SFT chat rows."""

from __future__ import annotations

import copy
import re
import unittest
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import generate_dataset
import graft_common
import ood_eval as ood
import train_phrasing as tp
from geo_bench import _FLOAT_RE, TIERS, generate_tier, verify_prediction

# Words that only state units: excluded from the template-overlap check (numbers are excluded by tokenizing words).
_UNIT_WORDS = {"mm", "deg", "degree", "degrees", "millimetre", "millimetres", "millimeter", "millimeters"}
_NGRAM = 8
_TRAIN_PER_TIER = 400  # generate_dataset's default 1200 training problems over three tiers
_VAL_PER_TIER = 50


def _words(text: str) -> List[str]:
    for instr in tp.ANSWER_INSTRUCTIONS:  # the answer instruction is kept verbatim on purpose
        text = text.replace(instr, " ")
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _UNIT_WORDS]


def _ngrams(words: List[str], k: int = _NGRAM) -> Set[Tuple[str, ...]]:
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _abs_values(text: str) -> Set[float]:
    return {abs(round(float(x), 6)) for x in _FLOAT_RE.findall(text)}


def _ood_renderings(problem) -> List[Tuple[str, str]]:
    """Every ood_eval.py layout of `problem`, with both number styles (2 decimals and trimmed)."""
    meta = problem.verifier_meta
    out = []
    for name, render, inline in ood._RENDERERS:
        for trim in (False, True):
            spec = ood._SPEC_BUILDERS[problem.subtype](meta["inputs"], meta["variant"], ood._Style(trim, inline))
            out.append((f"{name}/{'trim' if trim else '2dp'}", render(spec)))
    return out


class TrainPhrasingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = [p for t in TIERS for p in generate_tier(t, "train", _TRAIN_PER_TIER)]
        cls.val = [p for t in TIERS for p in generate_tier(t, "val", _VAL_PER_TIER)]
        cls.problems = cls.train + cls.val

    def test_every_subtype_has_renderers(self) -> None:
        subtypes = {p.subtype for p in self.problems}
        self.assertEqual(subtypes, set(tp.NUMERIC_SUBTYPES) | set(tp.ASSEMBLY_SUBTYPES))
        for p in self.problems:
            self.assertGreaterEqual(len(tp.renderers_for(p)), 3, p.subtype)
        # The long chains and the OOD-rephrased subtypes get every numeric layout.
        for sub in ood.REPHRASED_SUBTYPES:
            self.assertIn(sub, tp.NUMERIC_SUBTYPES)
        self.assertNotIn(tp.ORIGINAL, tp.NUMERIC_RENDERERS + tp.ASSEMBLY_RENDERERS)

    def test_values_instruction_and_gold_kept_per_renderer(self) -> None:
        """(a) Every renderer keeps every number of the original prompt and its answer-tag instruction (once, at the
        end), changes the wording, and leaves the verifier metadata (gold) untouched."""
        for p in self.problems:
            instr = tp._answer_instruction(p.prompt)
            meta_before = copy.deepcopy(p.verifier_meta)
            for r in tp.renderers_for(p):
                text = tp.render_with(p, r)
                missing = _abs_values(p.prompt) - _abs_values(text)
                self.assertFalse(missing, f"{p.id} ({p.subtype}, {r}) lost values {sorted(missing)}:\n{text}")
                self.assertTrue(text.rstrip().endswith(instr), (p.id, r))
                self.assertEqual(text.count(instr), 1, (p.id, r))
                self.assertEqual(text.count("<answer>"), p.prompt.count("<answer>"), (p.id, r))
                self.assertNotEqual(text.strip(), p.prompt.strip(), (p.id, r))
                if p.tier != "assembly":
                    self.assertNotIn("{", text, (p.id, r))  # no unfilled template field
            self.assertEqual(p.verifier_meta, meta_before)

    def test_gold_trace_verifies_for_each_renderer(self) -> None:
        """(a) The SFT row of a problem in any phrasing carries the verified trace of the unchanged gold."""
        seen: Set[Tuple[str, str]] = set()
        for p in self.problems:
            name = tp.choose_renderer(p)
            if (p.subtype, name) in seen:
                continue
            seen.add((p.subtype, name))
            row, _, _ = generate_dataset.build_sft_row(p)
            self.assertEqual(row["prompt_style"], name)
            self.assertEqual(row["messages"][0]["content"], tp.render_with(p, name))
            reasoning, answer, _ = generate_dataset.build_sft_trace(p)
            self.assertEqual(row["messages"][1]["reasoning_content"], generate_dataset.sft_reasoning_text(reasoning))
            self.assertEqual(row["messages"][1]["content"], generate_dataset.sft_content_text(answer))
            full = generate_dataset.render_completion_text(reasoning, answer)
            self.assertTrue(verify_prediction(full, p.verifier_meta).passed, (p.id, name))
        for sub in tp.NUMERIC_SUBTYPES:
            self.assertGreaterEqual(sum(1 for s, _ in seen if s == sub), 4, sub)

    def test_disjoint_from_ood_layouts(self) -> None:
        """(b) No 8-word span (numbers, unit words and the answer instruction aside) shared between any training
        rendering and any ood_eval.py rendering of the same problem, for every long-chain problem, variant,
        renderer and both OOD number styles; and none of the OOD layouts' markers."""
        markers = ("| --- |", "Question:", "Spec sheet:", "Required:", "Data:", "Design check", "Inputs:")
        checked: Counter = Counter()
        chain = [p for p in self.problems if p.subtype in ood.REPHRASED_SUBTYPES]
        test_sources = {p.id: p for t in ood.REPHRASED_TIERS for p in generate_tier(t, "test", 100)}
        actual = [test_sources[r["source_id"]] for r in ood.build_rephrased_records()]  # the real OOD set
        for p in chain + actual:
            oods = _ood_renderings(p)
            for r in tp.renderers_for(p):
                text = tp.render_with(p, r)
                for m in markers:
                    self.assertNotIn(m, text, (p.id, r))
                grams = _ngrams(_words(text))
                for name, other in oods:
                    shared = grams & _ngrams(_words(other))
                    self.assertFalse(shared, f"{p.id} ({p.subtype}, {r} vs {name}): {sorted(shared)[:3]}")
                checked[(p.subtype, r)] += 1
        for sub in ood.REPHRASED_SUBTYPES:
            for r in tp.NUMERIC_RENDERERS:
                self.assertGreater(checked[(sub, r)], 0, (sub, r))
        # The real OOD records are test problems: never given a training phrasing.
        with self.assertRaises(ValueError):
            tp.training_prompt(actual[0])

    def test_deterministic(self) -> None:
        """(c) Same problem id, same renderer and prompt; regenerated problems give identical rows."""
        again = [p for t in TIERS for p in generate_tier(t, "train", _TRAIN_PER_TIER)]
        self.assertEqual([tp.training_prompt(p) for p in self.train], [tp.training_prompt(p) for p in again])
        p = self.train[5]
        self.assertEqual(generate_dataset.build_sft_row(p)[0], generate_dataset.build_sft_row(again[5])[0])
        # Choices do not depend on Python's per-process hash seed (crc32 of the id).
        self.assertEqual(tp._h("train_stackup_0000", "x"), tp._h("train_stackup_0000", "x"))

    def test_original_share_and_mix(self) -> None:
        """(d) About 30% of training rows keep the geo_bench wording; the rest spread over the renderers."""
        for probs in (self.train, self.val):
            styles = Counter(tp.choose_renderer(p) for p in probs)
            share = styles[tp.ORIGINAL] / len(probs)
            self.assertGreaterEqual(share, 0.25, styles)
            self.assertLessEqual(share, 0.35, styles)
        styles = Counter(tp.choose_renderer(p) for p in self.train)
        for r in tp.NUMERIC_RENDERERS:
            self.assertGreaterEqual(styles[r], 0.05 * len(self.train), styles)
        by_tier: Dict[str, Counter] = defaultdict(Counter)
        for p in self.train:
            by_tier[p.tier][tp.choose_renderer(p)] += 1
        for tier, c in by_tier.items():
            self.assertGreaterEqual(c[tp.ORIGINAL] / sum(c.values()), 0.2, (tier, c))
            self.assertGreaterEqual(len(c), 4, (tier, c))
        for p in self.train:
            name, prompt = tp.training_prompt(p)
            self.assertEqual(prompt == p.prompt, name == tp.ORIGINAL, p.id)

    def test_test_split_refused(self) -> None:
        test_p = generate_tier("stackup", "test", 1)[0]
        with self.assertRaises(ValueError):
            tp.training_prompt(test_p)
        with self.assertRaises(ValueError):
            graft_common.build_eval_records(split="test", per_tier=1, train_phrasing=True)
        # Default eval records keep the benchmark wording; train rollouts get the training phrasings.
        plain = graft_common.build_eval_records(split="train", per_tier=20)
        varied = graft_common.build_eval_records(split="train", per_tier=20, train_phrasing=True)
        probs = {p.id: p for p in self.train}
        self.assertEqual([r["prompt"] for r in plain], [probs[r["id"]].prompt for r in plain])
        self.assertEqual([r["prompt"] for r in varied], [tp.training_prompt(probs[r["id"]])[1] for r in varied])
        self.assertEqual([r["verifier_meta"] for r in plain], [r["verifier_meta"] for r in varied])
        self.assertGreater(sum(a["prompt"] != b["prompt"] for a, b in zip(plain, varied)), len(plain) // 2)

    def test_sft_rows_pass_chat_template(self) -> None:
        """(e) Rows of every renderer render to one user turn + one assistant turn with exactly one think block,
        and eval's generation prompt is a prefix of the training text (as test_chat_template.test_02)."""
        render = graft_common.render_mimo_chat
        done: Set[Tuple[str, str]] = set()
        for p in self.problems:
            name = tp.choose_renderer(p)
            if (p.tier, name) in done:
                continue
            done.add((p.tier, name))
            row, _, _ = generate_dataset.build_sft_row(p)
            msgs = row["messages"]
            full = render(msgs)
            gen_prompt = render(msgs[:1], add_generation_prompt=True)
            self.assertTrue(full.startswith(gen_prompt), (p.id, name))
            self.assertTrue(gen_prompt.endswith(graft_common.ASSISTANT_PREFIX))
            completion = full[len(gen_prompt) :]
            reasoning = msgs[1]["reasoning_content"]
            self.assertEqual(completion, f"<think>{reasoning}</think>{msgs[1]['content']}<|im_end|>")
            self.assertEqual(completion.count("<think>"), 1)
            self.assertEqual(full.count(graft_common.ASSISTANT_PREFIX), 1)
            self.assertEqual(full.count("<|im_start|>user\n"), 1)
        self.assertEqual({n for _, n in done}, {tp.ORIGINAL, *tp.NUMERIC_RENDERERS})


if __name__ == "__main__":
    unittest.main()
