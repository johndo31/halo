# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: `modal`
- Team lead: `<<author handle>>`
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

**An inline calculator in gpt-oss-20b's reasoning: the untrained model already gains from it, and fine-tuning on its own best traces did not improve it. This is a negative result; the submitted model is level with the untrained model, not better.**

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the analysis channel ends in `expression =` (never inside `<answer>`, code or JSON) and writes the exact result as the next tokens. Untrained, gpt-oss-20b already gains from it (51 of 60 reworded problems with it, 40 without, p = 0.02), but keeps re-checking, about seven re-check phrases per answer.
2. **Template SFT (`sft`, not submitted).** Halo LoRA SFT on 1,200 generator-written traces (`projects/inline_calc/sft_gptoss_20b.yaml`) scored 97.6% on the benchmark that shares its templates but fell to 34 of 60 on the reworded problems and 85 of 100 on GSM8K.
3. **Rejection-sampled SFT (`rft`, submitted).** The untrained model made three calculator-on attempts on each of 600 training problems; the shortest correct attempt that passed the filters was kept (388 traces). Halo LoRA SFT trained on them in the native Harmony format (`projects/inline_calc/sft_gptoss_20b_onpolicy.yaml`, 69 steps, about 5 minutes on one B200), then merged. Selection and rows: `projects/inline_calc/onpolicy_data.py`.

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2. Untrained model with the inline calculator (its better arm, the same `eval_command`): **69.6%**. Trained model (`rft`) with the calculator: **71.8%**. The difference is not significant.

**Conditions:** evaluation on 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 1.0, top-p 1.0, no top-k (the model card's recommendation), batch size 16, `calc_repeat_limit` 2, Harmony template with a fixed date, SFT seed 42; training on 1x B200. Only the single `<answer>` in the final channel is graded. The main benchmark has 3 seeds for every arm; the reworded set, GSM8K and validation have seed 0.

| | base, calc off | base, calc on | `rft`, calc off | `rft`, calc on | `sft` (not submitted), calc on |
|---|---|---|---|---|---|
| held-out 150, % correct (3 seeds) | 62.2 | 69.6 | 59.8 | **71.8** | 97.6 |
| held-out 150, tokens per correct answer | 4,583 | 3,915 | 5,336 | **3,821** | |
| held-out 150, re-check phrases per answer | | 6.86 | | **7.10** | |
| reworded 60, correct | 40 | 51 | 36 | **48** | 34 |
| GSM8K 500, % correct | 94.8 | 95.2 | 95.4 | **94.2** | 85 of 100 |

- Per seed, held-out 150, calc on: base 72.7 / 67.3 / 68.7, `rft` 69.3 / 72.7 / 73.3.
- Reworded set, calc on: 48 against 51 (p = 0.55); tokens per correct answer 2,970 (base) against 3,144.
- GSM8K 500, calc on: tokens per correct answer 279 (base) against 251.
- Validation, scored before any test set: geometry, calc on, 74.7% (base) against 68.0%; calc off 67.3% against 66.0%. GSM8K-train, calc on, 94.5% against 94.0%; calc off 93.5% against 93.0%.
- Every point is listed in `result.points` of `competition/submission.yaml`. Per-run aggregate summaries and the on-policy manifest (attempt, drop and coverage counts) are in `projects/inline_calc/results/gpt-oss-20b/`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model <<HF model ID>> --calc on --batch-size 16
```

One GPU; measured on RTX 6000 PRO; about 147 minutes for the trained model (three seeds). `--calc off` gives the calculator-off arm, and `--model openai/gpt-oss-20b` scores the untrained model (`finetune.eval_command`). Training on one B200: `python scripts/training/sft.py projects/inline_calc/sft_gptoss_20b_onpolicy.yaml`, then `scripts/after_training/merge_peft_adapters.py` (`run_modal.py` also writes the released eos ids back into the merged checkpoint). The recipe trains on the Hub dataset `Johndo3/inline-calc-sft-gptoss-onpolicy`. The write-up (`projects/inline_calc/writeup/WRITEUP_GPTOSS.md`) lists the full Modal pipeline, including the `onpolicy` sampling stage.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT, adapter merge, Harmony chat template (used with a fixed date).
- `openai/gpt-oss-20b` (Apache-2.0): base model; it also wrote the `rft` training traces. The trained model follows the base model's Apache-2.0 licence.
- GSM8K (`openai/gsm8k`, MIT): 100 and 500 test-split problems for evaluation only, 200 train-split problems for validation.
- Self-generated data: geometry problems from the procedural generator in `projects/inline_calc/`, and the untrained gpt-oss-20b's own on-policy rollouts on them. No other model generated data.
- Method: rejection-sampled fine-tuning, Yuan et al. 2023, "Scaling Relationship on Learning Mathematical Reasoning with Large Language Models" (arXiv:2308.01825).
- Own prior work: inline calculator and circuit-graft experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **A negative result for one recipe.** One round, three attempts per problem, 600 of the 1,200 training problems, one selection rule, one adapter size. It does not show that training on a model's own traces cannot help, and the cause is not isolated.
- **Sample sizes and seeds.** The reworded set has 60 problems and one seed; GSM8K and validation also have one seed, and GSM8K was 100 problems for `sft` and 500 for `rft`.
- **Post hoc by-tier findings.** The assembly format gain and the trig loss of `rft` come from splitting the totals after seeing them.
- **Same-generator benchmark.** The main benchmark shares its generator with the training problems.
- **The calculator is code at inference time, not in the weights.** One model, synthetic engineering geometry, SFT only; a calculator called as a tool was not measured.

## Acknowledgment

- Rules read and accepted by: `<<author handle>>`, `<<date>>`
