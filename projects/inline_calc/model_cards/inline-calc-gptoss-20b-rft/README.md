---
license: apache-2.0
base_model: openai/gpt-oss-20b
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
  - en
datasets:
  - Johndo3/inline-calc-sft-gptoss-onpolicy
tags:
  - reasoning
  - calculator
  - inline-calculator
  - geometry
  - engineering
  - gpt-oss
  - rejection-sampling
  - negative-result
  - lora
  - sft
  - halo
---

# inline-calc-gptoss-20b-rft

**This fine-tune is not better than its base model.** It is a fine-tune of [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) on 388 of the base model's own best calculator-assisted reasoning traces, and on every test it is level with the untrained gpt-oss-20b, not ahead of it. It is published as the record of a negative result. For practical use, take [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) with the same inline calculator.

The calculator is ordinary Python code that runs during generation. Each time the model's reasoning ends in `expression =`, the code writes the exact result as the next tokens:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" is written by the calculator, not sampled
```

The goal was to make the model trust the injected results: stop re-checking them and answer shorter, without losing accuracy. The untrained gpt-oss-20b already uses the calculator and gains from it, but writes about seven re-check phrases such as "wait" or "double-check" per answer. This fine-tune did not change that.

This model was made for the **White Circle Halo Competition** (track `ft-gpt-oss`).

Write-up: https://huggingface.co/spaces/Johndo3/inline-calc-gptoss-writeup · Code: https://github.com/johndo31/halo/tree/ft-gpt-oss

## Results

Tokens per correct answer is the cost measure: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. "Untrained" is openai/gpt-oss-20b as released. Paired comparisons use an exact two-sided sign test on the problems that only one of the two arms solves.

### 1. Against the untrained model, same calculator

This is the cleanest comparison for this model: same prompts, calculator, sampling, budget and verifier; only the training differs.

| calculator on | untrained | this model |
|---|---|---|
| reworded geometry problems, correct (60, 1 seed) | 51/60 | 48/60 |
| reworded, stack-up / trig | 29/30, 22/30 | 30/30, 18/30 |
| reworded, tokens per correct answer | 2,970 | 3,144 |
| reworded, re-check phrases per answer (mean, median) | 7.35, 6.5 | 6.83, 3 |
| GSM8K, correct (500, 1 seed) | 95.2% | 94.2% |
| GSM8K, tokens per correct answer | 279 | 251 |
| geometry benchmark, correct (150, mean of 3 seeds) | 69.6% | 71.8% |
| geometry benchmark, correct, per seed | 72.7 / 67.3 / 68.7 | 69.3 / 72.7 / 73.3 |
| geometry benchmark, tokens per correct answer, per seed | 3,760 / 4,020 / 3,965 | 3,928 / 3,667 / 3,867 |
| geometry benchmark, re-check phrases per answer, per seed | 7.09 / 6.78 / 6.71 | 6.66 / 7.21 / 7.42 |

No difference in the totals is significant:

* **Reworded set** (stack-up and trig test problems in four layouts never used in training; a fair test of training): 4 problems are solved only by this model and 7 only by the untrained model (p = 0.55).
* **GSM8K:** 9 against 14 (p = 0.40). Against the untrained model as shipped, without the calculator: 10 against 13 (p = 0.68).
* **Geometry benchmark** (held-out problems from the training generator): per seed 10 against 15 (p = 0.42), 18 against 10 (p = 0.18), 22 against 15 (p = 0.32); pooled over seeds, 33 problems solved more often by this model and 25 less often (p = 0.36).

By tier on the benchmark, two shifts cancel (found after the fact, so an observation, not a tested prediction). With the calculator, assembly rose from 39 to 62 of 150 answers, which is answer format: the verifier could not parse 27 of the untrained model's 150 assembly answers and 8 of this model's. The assembly tier is also where test prompts are close to training prompts: 11 of its 50 are near-duplicates of a training prompt (word-trigram Jaccard similarity above 0.8 on normalised text, highest 0.841, no exact duplicate), and no stack-up or trig prompt is (highest 0.738 and 0.639). On those 100 stack-up and trig problems alone this model scores 87.0% against 91.3% for the untrained model, both with the calculator. Trig fell from 131 to 119 of 150 (p = 0.05), and validation agrees (34 against 45 of 50 trig problems, p = 0.003). On the reworded set, trig is 18 against 22 of 30 (p = 0.34).

### 2. Same weights, calculator off against on

| this model | calculator off | calculator on |
|---|---|---|
| geometry benchmark, correct (mean of 3 seeds) | 59.8% | 71.8% |
| per seed | 59.3 / 56.0 / 64.0 | 69.3 / 72.7 / 73.3 |
| tokens per correct answer, per seed | 5,119 / 5,657 / 5,231 | 3,928 / 3,667 / 3,867 |
| re-check phrases per answer, per seed | 8.36 / 9.62 / 9.62 | 6.66 / 7.21 / 7.42 |
| reworded set, correct | 36/60 | 48/60 |
| reworded, stack-up / trig | 27/30, 9/30 | 30/30, 18/30 |
| GSM8K, correct (500) | 95.4% | 94.2% |

Without the calculator this model is also no better than the untrained model without it: 59.8% against 62.2% on the geometry benchmark and 36 against 40 on the reworded set.

### Validation (one seed, before any test set)

| | geometry, calculator off | geometry, calculator on | GSM8K, calculator off | GSM8K, calculator on |
|---|---|---|---|---|
| untrained | 67.3% | 74.7% | 93.5% | 94.5% |
| this model | 66.0% | 68.0% | 93.0% | 94.0% |

## How to run it

The model is meant to be run with the inline calculator runtime from the code repository (https://github.com/johndo31/halo/tree/ft-gpt-oss, `projects/inline_calc/`); every number on this page comes from it. The calculator is not in the weights. Without it, geometry accuracy drops to 59.8% on the benchmark and 36/60 on the reworded set (table above). A plain `transformers` or vLLM `generate` call runs the model with the calculator off.

* `calc_coprocessor.py`: the deterministic evaluator. Arithmetic, powers, square roots, trigonometry with degree signs and two geometry helpers, results rounded to 7 significant digits. It fires in the Harmony analysis channel and in visible text before the answer, never inside `<answer>`, code or JSON. A repeat guard answers the same expression at most twice per answer.
* `eval_inline_calc.py`: the continuous-batching generation loop with the calculator, and the evaluation.

Inside the public Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model Johndo3/inline-calc-gptoss-20b-rft --calc on --batch-size 16
```

`--calc off` gives the calculator-off arm. `--test-set rephrased --ood-limit 30 --seed 0` and `--test-set gsm8k --ood-limit 500 --seed 0` run the two other test sets.

**Format notes.**

* **Weights in bf16.** OpenAI ships the expert weights in MXFP4; they were dequantized to bf16 for training, so this checkpoint is about 42 GB.
* **Chat template.** This repository ships the Harmony template used in training and evaluation: Halo's gpt-oss Harmony template with the system turn's date fixed to 2026-01-01, so prompts match byte for byte. Reasoning effort defaults to medium.
* **Attention.** Evaluation ran with eager attention, which keeps the model's attention sinks.
* **End of sequence.** A training-only terminator was used so that the analysis channel is trained; the released end-of-sequence ids of gpt-oss-20b are restored in `config.json` and `generation_config.json`.
* **Prompt.** The prompt asks for the final number inside `<answer>...</answer>` in the final channel; only that tag is graded.

## Training

Rejection-sampled fine-tuning (Yuan et al., 2023, [arXiv:2308.01825](https://arxiv.org/abs/2308.01825)) with the inline calculator in the loop:

1. **Sample.** The untrained gpt-oss-20b answered 600 of 1,200 procedurally generated engineering-geometry training problems (200 per tier: tolerance stack-ups, trigonometry chains, assembly placement), three times each, with the calculator on: 1,800 attempts.
2. **Reject.** The verifier graded every attempt: 1,283 correct, 517 wrong. Of the correct ones, 468 were dropped for sending more than three repeated expressions to the calculator and 87 because the trace did not render back to exactly the generated text.
3. **Select.** Per problem, the shortest remaining attempt was kept; ties went to fewer re-checks. 388 problems had one: 187 stack-up, 95 trig, 106 assembly.
4. **Fine-tune.** LoRA SFT with Halo (`scripts/training/sft.py`, recipe `projects/inline_calc/sft_gptoss_20b_onpolicy.yaml`) on the 388 unedited traces in the native Harmony format: rank 64, alpha 128, on the attention projections; `max_length` 16,384, batch 1 with gradient accumulation 16, learning rate 1e-4, cosine schedule, three epochs, seed 42. 69 steps, about 5 minutes on one B200. Merged into this full checkpoint with Halo's `scripts/after_training/merge_peft_adapters.py`.

Data: [Johndo3/inline-calc-sft-gptoss-onpolicy](https://huggingface.co/datasets/Johndo3/inline-calc-sft-gptoss-onpolicy). The problems are generated by the code; the traces were written by gpt-oss-20b and the calculator.

**Why it changed so little.** The kept traces were the model's own behaviour at its shorter end (1,659 generated tokens against 2,428 for its average correct attempt), but not trusting traces: 304 of the 388 still contain a re-check phrase. Best of three is a mild filter, and the run was small. These causes were not separated by an ablation.

## Evaluation setup

| condition | value |
|---|---|
| GPU | one RTX PRO 6000 per run |
| sampling | temperature 1.0, top-p 1.0, no top-k (the gpt-oss-20b model card's recommendation) |
| budget | up to 30,000 new tokens per problem; every answer in every arm finished within it |
| grading | only the single `<answer>` in the final channel, by a verifier: ±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, a clash check on assembly; exact numeric match on GSM8K |
| runtime | `transformers` 5.24.1 (the Halo image) |

Test sets: the geometry benchmark (150 held-out problems from the generator, 50 per tier, three seeds), the reworded set (60 problems, one seed) and 500 GSM8K test problems (one seed). Re-check phrases counted: "wait", "double-check", "let me verify", "hold on" and similar, in the reasoning after the first `=` and in visible text outside the answer.

## Limitations

* **Not an improvement.** Level with the untrained model on every test; a format gain on templated assembly problems offsets a trig loss on the benchmark.
* **A negative result for one recipe.** One round, three attempts per problem, 600 of 1,200 training problems, one selection rule, one adapter size. It does not show that training on a model's own traces cannot work.
* **Sample sizes.** The reworded set has 60 problems and one seed; GSM8K and validation have one seed.
* **Same-generator benchmark with near-duplicate assembly prompts.** The geometry benchmark shares its generator with the training problems, and 11 of its 50 assembly prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, no exact duplicate). The assembly gain is template and answer-format fit; without assembly this model is below the untrained model (87.0% against 91.3%, both with the calculator). The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8) and the reworded set (highest 0.105). The validation split is 150 further problems that were never used in training; its assembly tier has the same template overlap (12 of 50 above 0.8).
* **The calculator is code at inference time.** Other runtimes need a plugin that does what `calc_coprocessor.py` does.

## License and attribution

This model is released under the **Apache License 2.0**, the license of its base model. A copy is in `LICENSE`, and OpenAI's usage policy for gpt-oss-20b is in `USAGE_POLICY`. This repository contains modified weights: a LoRA adapter trained as described above and merged into the base model, stored in bf16.

* Base model: [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) by OpenAI, Apache-2.0. It also wrote the training traces.
* Trained with Halo (https://github.com/whitecircle/halo) by White Circle. `chat_template.jinja` is derived from Halo's gpt-oss Harmony template (itself based on Unsloth's Apache-2.0 template) and is distributed under the Halo License (Apache-2.0 with supplemental terms); a copy is in `LICENSE-Halo`.
* Evaluation and validation only: GSM8K ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)), MIT, Copyright (c) 2021 OpenAI. No GSM8K data was used in training.

Author: Niklas.
