---
license: apache-2.0
base_model: google/gemma-4-E4B-it
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
  - en
datasets:
  - Johndo3/inline-calc-sft-gemma4e4b-replay
  - openai/gsm8k
tags:
  - reasoning
  - calculator
  - inline-calculator
  - geometry
  - engineering
  - gemma4
  - lora
  - sft
  - halo
---

# inline-calc-gemma4-e4b-sftr2

A fine-tune of [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) that hands its arithmetic to an exact calculator inside its own thinking, thinks briefly where the calculator does the arithmetic, and keeps its normal thinking length on general word problems.

The calculator is ordinary Python code that runs during generation. Each time the model's thinking ends in `expression =`, the code writes the exact result as the next tokens:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" is written by the calculator, not sampled
```

The model was post-trained with [Halo](https://github.com/whitecircle/halo) (LoRA SFT, then merged) on calculator traces mixed with replays of the untrained model's own reasoning. `sftr2` is the variant's tag in the training code.

This model was made for the **White Circle Halo Competition** (track `ft-gemma`).

Write-up: https://huggingface.co/spaces/Johndo3/inline-calc-gemma-writeup · Code: https://github.com/johndo31/halo/tree/ft-gemma

## This model needs the inline calculator

**Run it with the inline calculator runtime from the code repository (https://github.com/johndo31/halo/tree/ft-gemma, `projects/inline_calc/`).** The calculator is not in the weights. Without it the model still thinks briefly and writes `expression =`, but supplies the number itself, and geometry results are poor:

| this model, same weights | calculator off | calculator on |
|---|---|---|
| held-out geometry benchmark (150, 3 seeds) | 46.7% | **97.6%** |
| trig tier of the benchmark | 0.0% | **96.7%** |
| reworded geometry problems (60, 1 seed) | 9/60 (15.0%) | **41/60 (68.3%)** |
| GSM8K (500, 1 seed) | 94.6% | 95.4% |

A plain `transformers` or vLLM `generate` call runs the model with the calculator off.

The runtime files:

* `calc_coprocessor.py`: the deterministic evaluator. Arithmetic, powers, square roots, trigonometry with degree signs and two geometry helpers, results rounded to 7 significant digits. It fires in the thought channel and in visible text before the answer, never inside `<answer>`, code or JSON. A repeat guard answers the same expression at most twice per answer.
* `eval_inline_calc.py`: the continuous-batching generation loop with the calculator, and the evaluation behind every number on this page.

Score this model on the 150 held-out problems (seeds 0, 1 and 2, up to 30,000 new tokens), inside the public Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model Johndo3/inline-calc-gemma4-e4b-sftr2 --calc on
```

`--calc off` gives the calculator-off arm. `--test-set rephrased --ood-limit 30 --seed 0` and `--test-set gsm8k --ood-limit 500 --seed 0` run the two other test sets.

**Prompt format and chat template.** This repository ships the chat template used in training and evaluation, Halo's `gemma4-reasoning-effort.jinja`. It renders Gemma 4's native thought channel (`<|channel>thought`, the reasoning, `<channel|>`, then the answer) and turns **thinking on unless `enable_thinking=False`**; the original Gemma 4 template defaults it off. The prompt asks for the final number inside `<answer>...</answer>`; only that tag is graded.

## Results

Tokens per correct answer is the cost measure: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. "Untrained" is google/gemma-4-E4B-it as released. "Traces-only model" is an earlier fine-tune on the calculator traces without replay (not published here).

### 1. Same weights, calculator off against on

This is the cleanest comparison: one model, one set of weights, only the calculator differs.

| this model | calculator off | calculator on |
|---|---|---|
| geometry benchmark, correct (mean of 3 seeds) | 46.7% | **97.6%** |
| per seed | 46.7 / 46.0 / 47.3 | 98.7 / 97.3 / 96.7 |
| reworded set, correct (1 seed) | 9/60 (15.0%) | **41/60 (68.3%)** |

| geometry benchmark, correct (3 seeds) | stack-up | trig | assembly |
|---|---|---|---|
| untrained, calculator on | 92.0% | 38.7% | 24.7% |
| this model, calculator off | 40.0% | 0.0% | 100% |
| this model, calculator on | **96.0%** | **96.7%** | **100%** |

The assembly tier is solved without the calculator as well: it reflects the learned task format, not the calculator.

### 2. Against the untrained model

| | geometry benchmark, correct (3 seeds) | tokens per correct answer | reworded set, correct | tokens per correct answer |
|---|---|---|---|---|
| untrained, calculator off | 49.6% (50.0 / 48.0 / 50.7) | about 5,300 to 5,500 | 33/60 (55.0%) | 4,633 |
| untrained, calculator on | 51.8% (52.7 / 50.0 / 52.7) | about 5,100 to 5,300 | 35/60 (58.3%) | 4,347 |
| **this model, calculator on** | **97.6%** (98.7 / 97.3 / 96.7) | **about 450** | **41/60 (68.3%)** | **294** |

* **Geometry benchmark.** 97.6% against 51.8%, at about 12 times fewer tokens per correct answer (449 against 5,209). The benchmark shares its templates with the training data, so part of this gap is learned task format. The assembly tier shows it most clearly: 33 of its 50 test prompts are near-duplicates of a training prompt (word-trigram Jaccard similarity above 0.8 on normalised text, highest 0.880, no exact duplicate), and this model solves it without the calculator. That gain is mostly template fit, and it is more than half of the gap. No stack-up or trig prompt is above 0.8 (highest 0.750 and 0.700); on those 100 problems alone this model scores 96.3% at 176 tokens per correct answer, against 65.3% at 3,292 for the untrained model with the calculator.
* **Reworded set** (60 stack-up and trig test problems in four layouts never used in training; the fairer test). The accuracy difference is not significant: 21 problems are solved only by this model, 15 only by the untrained model with the calculator (exact two-sided sign test, p = 0.41). It splits by tier: on reworded trig this model solves 24 of 30 against 7 (p = 0.0005); on reworded stack-up it solves **17 of 30 against 28** (p = 0.003), worse than the untrained model. Tokens per correct answer are about 15 times lower. What holds on new wording is the token saving and the trig gain, not a gain in overall accuracy.

### 3. General maths and selective thinking

Trained on calculator traces alone, an earlier variant thought briefly on everything and fell from 94.4% to 83.0% on GSM8K. Mixing 600 of the untrained model's own correct GSM8K-train answers into training brought GSM8K back:

| GSM8K, 500 test problems (1 seed) | correct, calculator off | tokens per correct answer | correct, calculator on | tokens per correct answer |
|---|---|---|---|---|
| untrained | 94.4% | 667 | 93.6% | 681 |
| traces-only model | 83.0% | 104 | 83.0% | 108 |
| **this model** | **94.6%** | 657 | **95.4%** | 648 |

Paired on the same 500 problems (exact two-sided sign test, problems solved by only one of the two): against the traces-only model, 66 against 4 with the calculator on (p = 1.7e-15); against the untrained model, 9 against 8 with both off (p = 1.0) and 13 against 4 with both on (p = 0.049). This model with the calculator against the untrained model as shipped, without it: 9 against 4 (p = 0.27). I read the result against the untrained model as level, not as a gain.

Mean thinking tokens per problem, calculator on (medians in brackets):

| | geometry benchmark (3 seeds) | GSM8K (500 problems) |
|---|---|---|
| untrained | 1,808 (1,784) | 408 (372) |
| traces-only model | 182 (187) | 80 (70.5) |
| **this model** | **181 (187)** | **398 (368)** |

### How this variant was chosen

Two replay variants were trained (3 epochs and 2 epochs). The choice was made on validation data only, by a rule fixed in advance (`select_variant.py`): the mean of geometry-validation and GSM8K-validation accuracy with the calculator on, with a flag for any variant more than 2 points below the untrained model on GSM8K validation. This variant scored 95.0 (98.0% geometry validation, 92.0% GSM8K validation) against 94.8 for the other; neither was flagged. All test numbers above were measured after the choice.

## Training

* **Method.** LoRA SFT with Halo (`scripts/training/sft.py`, recipe `projects/inline_calc/sft_gemma4_e4b_replay.yaml`: `sft_gemma4_e4b.yaml` with the 1,800 mixed rows and 2 epochs): rank 64, alpha 128, learning rate 1e-4, seed 42, on the attention and MLP projections of the text tower only; the vision and audio towers stay frozen. 214 steps, about 16 minutes on one RTX PRO 6000. Merged into this full bf16 checkpoint with Halo's `scripts/after_training/merge_peft_adapters.py`.
* **Data.** [Johndo3/inline-calc-sft-gemma4e4b-replay](https://huggingface.co/datasets/Johndo3/inline-calc-sft-gemma4e4b-replay), 1,800 rows, shuffled:
  * 1,200 procedurally generated engineering-geometry problems (400 each of tolerance stack-ups, trigonometry chains and assembly placement), each with a short reasoning trace that writes every calculation as `expression =` and accepts the result. The traces are written by the generator code with the same calculator; no language model generated them. Prompts come in seven phrasings, disjoint from the reworded test layouts.
  * 600 replay rows: questions from the GSM8K training split, answered by the untrained gemma-4-E4B-it with the calculator off (4,096-token budget), correct and well-formed answers only, reasoning kept as written.
* **Contamination check.** No replay question matches any of the 1,319 GSM8K test questions on normalized text; the highest word-trigram Jaccard similarity to a test question is 0.59.

## Evaluation setup

| condition | value |
|---|---|
| GPU | one RTX PRO 6000, bf16 |
| sampling | temperature 1.0, top-p 0.95, top-k 64 (the model's `generation_config.json`) |
| budget | up to 30,000 new tokens per problem; every answer finished within it (longest 7,139 tokens) |
| grading | only the single `<answer>` after the thinking, by a verifier: ±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, a clash check on assembly; exact numeric match on GSM8K |
| runtime | `transformers` 5.24.1 (the Halo image) |

All arms use the same prompts, tokenizer, chat template, sampling, budget and verifier. Seeds: three for every arm on the geometry benchmark, one on the reworded set, GSM8K and validation.

## Limitations

* **New wording.** On the reworded set this model is not significantly better than the untrained model with the calculator overall, and it is worse on reworded stack-up (17 against 28 of 30).
* **The calculator is code at inference time.** Without it, trig accuracy on the benchmark is 0%. Other runtimes need a plugin that does what `calc_coprocessor.py` does.
* **Replay prompt format.** The replay rows use the same answer instruction as the GSM8K test prompt; part of the GSM8K recovery may come from that.
* **One kind of replay.** Long thinking is measured as kept on GSM8K-style word problems only.
* **Same-generator benchmark with near-duplicate assembly prompts.** The geometry benchmark shares its generator with the training data, and 33 of its 50 assembly prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, no exact duplicate). The assembly gain is mostly template fit and is more than half of the gap to the untrained model on that benchmark. The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8) and the reworded set (highest 0.117), where the gain is not significant. The validation split is 150 further problems that were never used in training; its assembly tier has the same template overlap (26 of 50 above 0.8).
* **Seeds and sample sizes.** The reworded set, GSM8K and validation have one seed each.
* **Text only.** The vision and audio towers are unchanged from the base model and were not evaluated.

## License and attribution

This model is released under the **Apache License 2.0**, the license of its base model ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)). A copy is in `LICENSE`. This repository contains modified weights: a LoRA adapter trained as described above and merged into the base model.

* Base model: [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) by Google DeepMind, Apache-2.0.
* Training data: GSM8K ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)), MIT, Copyright (c) 2021 OpenAI: 600 training-split questions as replay prompts and 200 for validation; 500 test-split problems for evaluation. The replay answers were written by google/gemma-4-E4B-it.
* Trained with Halo (https://github.com/whitecircle/halo) by White Circle. `chat_template.jinja` is Halo's Gemma 4 template, distributed under the Halo License (Apache-2.0 with supplemental terms); a copy is in `LICENSE-Halo`.

Author: Niklas.
