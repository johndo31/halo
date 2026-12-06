---
license: mit
base_model: XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
  - en
datasets:
  - Johndo3/inline-calc-sft
tags:
  - reasoning
  - calculator
  - inline-calculator
  - geometry
  - engineering
  - lora
  - sft
  - halo
---

# inline-calc-mimo-9b-sft

A fine-tune of [XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) that hands its arithmetic to an exact calculator inside its own thinking and accepts the result.

The calculator is ordinary Python code that runs during generation. Each time the model's thinking ends in `expression =`, the code writes the exact result as the next tokens:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" is written by the calculator, not sampled
```

The model was post-trained with [Halo](https://github.com/whitecircle/halo) (LoRA SFT, then merged) to write its calculations in that form and to take the result without re-deriving it.

This model was made for the **White Circle Halo Competition** (track `ft-hf`).

Write-up: https://huggingface.co/spaces/Johndo3/inline-calc-mimo-writeup · Code: https://github.com/johndo31/halo/tree/ft-hf

## This model needs the inline calculator

**Run it with the inline calculator runtime from the code repository (https://github.com/johndo31/halo/tree/ft-hf, `projects/inline_calc/`).** The calculator is not in the weights. Without it the model still writes `expression =`, but the number after the `=` is its own, and results are poor:

| this model, same weights | calculator off | calculator on |
|---|---|---|
| reworded geometry problems (60, 1 seed) | 13/60 (22%) | **51/60 (85%)** |
| trig problems among them | 0/30 | **28/30** |
| held-out geometry benchmark (150, 3 seeds) | 55.8% | **99.3%** |
| trig tier of the benchmark | 0% | **100%** |
| GSM8K (500, 1 seed) | 84.0% | 86.8% |

A plain `transformers`, vLLM or SGLang `generate` call runs the model with the calculator off.

The runtime files:

* `calc_coprocessor.py`: the deterministic evaluator. Arithmetic, powers, square roots, trigonometry with degree signs, and two geometry helpers (`aabb_gap`, the gap between two boxes along an axis, and `rot_extent`, the extent of a rotated rectangle). Results are rounded to 7 significant digits. It fires in the thinking and in visible text before the answer, never inside `<answer>`, code or JSON. A repeat guard answers the same expression at most twice per answer.
* `eval_inline_calc.py`: the continuous-batching generation loop with the calculator, and the evaluation behind every number on this page.

Score this model on the 150 held-out problems (seeds 0, 1 and 2, up to 30,000 new tokens), inside the public Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-sft --calc on --batch-size 32
```

`--calc off` gives the calculator-off arm. `--test-set rephrased --ood-limit 30 --seed 0` and `--test-set gsm8k --ood-limit 500 --seed 0` run the two other test sets.

**Prompt format.** The chat template is the base model's, unchanged. Generation uses thinking mode (`enable_thinking=True`), and the prompt asks for the final number inside `<answer>...</answer>`; only that tag is graded.

## Results

Tokens per correct answer is the cost measure: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. "Base" is the untrained MiMo-V2.6-Distill-Qwen-9B.

### 1. Same weights, calculator off against on

This is the cleanest comparison: one model, one set of weights, only the calculator differs.

| reworded problems (1 seed) | calculator off | calculator on |
|---|---|---|
| correct | 13/60 (22%) | **51/60 (85%)** |
| stack-up | 13/30 | **23/30** |
| trig | 0/30 | **28/30** |
| tokens per correct answer | 960 | **245** |
| finished within 30,000 tokens | 60/60 | 60/60 |

38 problems are solved only with the calculator on, none only with it off.

| held-out benchmark (3 seeds) | calculator off | calculator on |
|---|---|---|
| correct | 55.8% | **99.3%** |
| stack-up | 69% | **100%** |
| trig | 0% | **100%** |
| assembly | 98% | 98% |
| tokens per correct answer | 739 | **415** |
| finished within 30,000 tokens | 450/450 | 450/450 |

With the calculator on, the model scores 99.3% on each of the three seeds; with it off, 56.0%, 55.3% and 56.0%.

### 2. Against the untrained model

**Reworded problems** (60 stack-up and trig test problems in four layouts never used in training: a question-first spec sheet, a table, a reversed data list and a one-line memo; numbers and verifier unchanged):

| reworded problems (1 seed) | correct | stack-up | trig | tokens per correct answer | finished within 30,000 tokens | repeats suppressed |
|---|---|---|---|---|---|---|
| base, calculator off | 38/60 (63%) | 22/30 | 16/30 | 8,347 | 56/60 | – |
| base, calculator on | 30/60 (50%) | 23/30 | 7/30 | 21,633 | 43/60 | 11,709 |
| this model, calculator off | 13/60 (22%) | 13/30 | 0/30 | 960 | 60/60 | – |
| **this model, calculator on** | **51/60 (85%)** | 23/30 | **28/30** | **245** | 60/60 | 0 |

Against the base model as it ships (calculator off), paired on the same 60 problems: 21 are solved only by this model and 8 only by the base model (two-sided sign test, p ≈ 0.02). On the 30 problems both solve, the base model writes 100,610 tokens and this model 5,948, about 17 times fewer. The gain is in trig (28 against 16 of 30); stack-up is level (23 against 22).

Against the base model with the same calculator, where only the training differs: 29 problems are solved only by this model and 8 only by the base model (p < 0.001). Given the calculator untrained, the base model distrusts the injected results and repeats the same line; the repeat guard suppressed 11,709 repeats in its 60 runs.

**Held-out benchmark** (150 new problems from the training generator, 50 per tier):

| held-out benchmark (3 seeds) | correct | stack-up | trig | assembly | tokens per correct answer | finished within 30,000 tokens |
|---|---|---|---|---|---|---|
| base, calculator off | 52.2% | 82% | 69% | 5% | 9,723 | 422/450 |
| base, calculator on | 49.6% | 86% | 58% | 5% | 14,882 | 384/450 |
| this model, calculator off | 55.8% | 69% | 0% | 98% | 739 | 450/450 |
| **this model, calculator on** | **99.3%** | **100%** | **100%** | **98%** | **415** | 450/450 |

These problems share templates with the training data, so part of the gap to the base model is learned task format. The assembly tier shows it most clearly: 33 of its 50 test prompts are near-duplicates of a training prompt (word-trigram Jaccard similarity above 0.8 on normalised text, highest 0.880, no exact duplicate), and this model solves it at 98% with or without the calculator. That gain is mostly template fit, and it is most of the gap in this table. No stack-up or trig prompt is above 0.8 (highest 0.750 and 0.700). On those 100 problems alone:

| stack-up and trig only (3 seeds) | correct | tokens per correct answer |
|---|---|---|
| base, calculator off | 75.7% | 6,901 |
| base, calculator on | 72.0% | 10,912 |
| this model, calculator off | 34.7% | 491 |
| **this model, calculator on** | **100.0%** | **170** |

The reworded set (highest similarity to a training prompt 0.117) is the fairer test of the gap.

**General maths** (GSM8K, 500 test problems, 1 seed):

| GSM8K | correct | tokens per answer, mean (median) |
|---|---|---|
| base, calculator off | 435/500 (87.0%) | 305 (130) |
| base, calculator on | 435/500 (87.0%) | 188 (132) |
| this model, calculator off | 420/500 (84.0%) | 79 (73) |
| this model, calculator on | 434/500 (86.8%) | 79 (74) |

This model with the calculator against the base model without it: 42 against 43 problems solved by only one of the two (p = 1).

## Training

* **Method.** LoRA SFT with Halo (`scripts/training/sft.py`, recipe `projects/inline_calc/sft_mimo_9b.yaml`): rank 64, alpha 128, on the attention and MLP projections, three epochs, learning rate 1e-4, seed 42. 216 steps, about 15 minutes on one RTX PRO 6000. The adapter is merged into this full bf16 checkpoint with Halo's `scripts/after_training/merge_peft_adapters.py`.
* **Data.** [Johndo3/inline-calc-sft](https://huggingface.co/datasets/Johndo3/inline-calc-sft): 1,200 procedurally generated engineering-geometry problems, 400 each of tolerance stack-ups, multi-step trigonometry chains (bolt circles, linkages, rotated parts) and parametric placement of parts in an assembly. Each comes with a short reasoning trace that writes every calculation as `expression =` and accepts the result. The traces are written by the generator code with the same calculator; no language model generated any of the data. Prompts come in seven phrasings, disjoint from the layouts of the reworded test set.
* **No reinforcement learning.** The code contains a per-token loss mask for offline GRPO (calculator-written tokens out of the loss), but no RL round was trained for this model.

## Evaluation setup

| condition | value |
|---|---|
| GPU | one RTX PRO 6000, bf16 |
| sampling | temperature 0.6, top-p 0.95, top-k 20 (the model's `generation_config.json`) |
| budget | up to 30,000 new tokens per problem |
| grading | only the single `<answer>` after the thinking, by a verifier: ±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, a clash check on assembly; exact numeric match on GSM8K |
| runtime | `transformers` 5.24.1 (the Halo image) |

All arms use the same prompts, tokenizer, chat template, sampling, budget and verifier. Seeds: three for all four arms on the held-out benchmark, one on the reworded set and on GSM8K.

## Limitations

* **The calculator is code at inference time.** The model depends on it: with it off, trig accuracy is 0%. Other runtimes need a plugin that does what `calc_coprocessor.py` does.
* **Narrow domain.** Trained and tested on synthetic engineering geometry. GSM8K is level with the base model; other tasks were not measured.
* **Small out-of-distribution set.** The fairer test, the reworded set, has 60 problems and one seed.
* **Same-generator benchmark with near-duplicate assembly prompts.** The held-out benchmark shares its generator with the training data, and 33 of its 50 assembly prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, no exact duplicate). The assembly gain is mostly template fit and is most of the gap to the base model on that benchmark. The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8) and the reworded set (highest 0.117). `--split val` scores 150 further problems that were never used in training; its assembly tier has the same template overlap (26 of 50 above 0.8).
* **SFT only.** No reinforcement learning was run.
* **Text only.** The base checkpoint includes a vision encoder. Training and evaluation used text prompts only; image input was not tested.

## License and attribution

This model is released under the **MIT License**, the license of its base model.

* Base model: [XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) by Xiaomi MiMo, MIT. Its model card adds use restrictions as an informational notice; they apply to derivatives such as this one.
* MiMo-V2.6-Distill-Qwen-9B is a supervised fine-tune of [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), Apache-2.0, on data generated by Xiaomi's MiMo models. The Apache-2.0 license and notices of Qwen3.5-9B continue to apply to the parts derived from it; a copy is in `LICENSE-Qwen3.5`. This repository contains modified weights: a LoRA adapter trained as described above and merged into the base model.
* Trained with Halo (https://github.com/whitecircle/halo) by White Circle.
* Evaluation only: GSM8K ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)), MIT. No GSM8K data was used in training.

Author: Niklas.
