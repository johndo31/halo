# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @johndo31
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

**Does on-policy rejection-sampled SFT help a model that already uses an inline calculator? No. This is a negative result: the submitted model is level with the untrained gpt-oss-20b, not better.**

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the analysis channel ends in `expression =` and writes the exact result as the next tokens. Untrained, gpt-oss-20b already gains from it (51 of 60 reworded problems against 40, p = 0.02) but keeps re-checking.
2. **Template SFT (`sft`, not submitted).** 1,200 generator-written traces: 97.6% on the benchmark that shares its templates, 34 of 60 on the reworded problems.
3. **Rejection-sampled SFT (`rft`, submitted).** The untrained model made three calculator-on attempts on each of 600 training problems; the shortest correct one that passed the filters was kept (388 traces, `projects/inline_calc/onpolicy_data.py`). Halo LoRA SFT (`projects/inline_calc/sft_gptoss_20b_onpolicy.yaml`, 69 steps, about 5 minutes on one B200), then merged.

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2, same `eval_command`. Untrained model with the inline calculator: **69.6%**. Trained model (`rft`) with it: **71.8%**. The difference is not significant.

**Conditions:** evaluation on 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 1.0, top-p 1.0, no top-k, batch size 16, `calc_repeat_limit` 2, SFT seed 42; training on 1x B200. Only the single `<answer>` in the final channel is graded.

- **The level total hides two shifts.** Assembly rises from 26.0% to 41.3%, on prompts that overlap with training templates: 11 of the 50 assembly test prompts are near-duplicates of `rft` training prompts (word-trigram Jaccard above 0.8, highest 0.841, no exact duplicate).
- **Low-overlap evidence.** With the calculator, stack-up and trig only (100 problems, none above 0.8): 91.3% untrained, 87.0% `rft`. Reworded set (60 problems, highest similarity 0.105, seed 0): 51 untrained, 48 `rft` (p = 0.55).
- **General maths.** GSM8K, 500 problems, seed 0: 95.2% untrained, 94.2% `rft`.
- All points: `result.points` in `competition/submission.yaml`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model Johndo3/inline-calc-gptoss-20b-rft --calc on --batch-size 16
```

One GPU, RTX 6000 PRO, about 147 minutes for the trained model (three seeds). `--model openai/gpt-oss-20b` scores the untrained model (about 34 to 44 minutes per seed); `--calc off` gives the calculator-off arm. Training needs one B200 (the LoRA keeps the attention sinks live, which needs FA4): `python scripts/training/sft.py projects/inline_calc/sft_gptoss_20b_onpolicy.yaml`, then `scripts/after_training/merge_peft_adapters.py`.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT, adapter merge, Harmony chat template.
- `openai/gpt-oss-20b` (Apache-2.0): base model and author of the `rft` training traces.
- GSM8K (`openai/gsm8k`, MIT): evaluation and validation only.
- Rejection-sampled fine-tuning: Yuan et al. 2023 (arXiv:2308.01825).
- Own geometry generator; own prior experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **A negative result for one recipe.** One round, three attempts per problem, one selection rule; the cause is not isolated.
- **Template overlap,** as above; the by-tier split is post hoc. The validation split is 150 further problems never used in training, with the same assembly overlap (12 of 50 above 0.8).
- **Seeds and scope.** Three seeds on the main benchmark, one elsewhere. One model, synthetic engineering geometry, SFT only; the calculator is code at inference time.

## Acknowledgment

- Rules read and accepted by: @johndo31, 2026-12-05
