# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @johndo31
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

**Does self-replay keep a small model's general reasoning while its thinking is compressed? Yes: Gemma 4 E4B thinks briefly where an inline calculator does the arithmetic, and GSM8K stays level.**

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the thought channel ends in `expression =` and writes the exact result as the next tokens.
2. **The regression.** SFT on 1,200 geometry traces alone (`sft`, not submitted) fell from 94.4% to 83.0% on GSM8K: the model thought briefly on everything.
3. **Self-replay (`sftr2`, submitted).** 600 replay rows join the run: correct answers the untrained model wrote to GSM8K training questions. Recipe `projects/inline_calc/sft_gemma4_e4b_replay.yaml` (`sft_gemma4_e4b.yaml` with the 1,800 mixed rows and 2 epochs): 214 steps, about 16 minutes on one RTX PRO 6000, then merged. `sftr2` was chosen over a 3-epoch variant on validation data only (`projects/inline_calc/select_variant.py`).

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2, the same `eval_command` on both sides. Untrained model with the inline calculator: **51.8%**. Trained model (`sftr2`) with it: **97.6%**.

**Conditions:** 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 1.0, top-p 0.95, top-k 64, batch size 24, `calc_repeat_limit` 2, SFT seed 42. Only the single `<answer>` after the thinking is graded.

- **More than half of that gap is template fit on assembly.** 33 of the 50 assembly test prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, highest 0.880, no exact duplicate), and assembly rises from 24.7% to 100.0% with or without the calculator.
- **Low-overlap evidence.** Stack-up and trig only (100 problems, none above 0.8): 65.3% untrained with the calculator, 96.3% trained. Reworded set (60 problems, highest similarity 0.117, seed 0): 41 against 35, not significant (p = 0.41).
- **General maths.** GSM8K, 500 problems, seed 0, calculator on: 95.4% trained, 93.6% untrained, at 398 against 408 mean thinking tokens per problem.
- All points: `result.points` in `competition/submission.yaml`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model Johndo3/inline-calc-gemma4-e4b-sftr2 --calc on
```

One GPU, RTX 6000 PRO, about 5 minutes for the trained model (three seeds). `--model google/gemma-4-E4B-it` scores the untrained model (about 10 to 16 minutes per seed); `--calc off` gives the calculator-off arm. Training: `python scripts/training/sft.py projects/inline_calc/sft_gemma4_e4b_replay.yaml`, then `scripts/after_training/merge_peft_adapters.py`.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT, adapter merge, Gemma 4 chat template.
- `google/gemma-4-E4B-it` (Apache-2.0): base model and author of the replay answers.
- GSM8K (`openai/gsm8k`, MIT): train-split questions for replay and validation, test-split problems for evaluation.
- Own generator for the geometry problems; own prior experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **Template overlap,** as above. The validation split is 150 further problems never used in training, with the same assembly overlap (26 of 50 above 0.8).
- **New wording.** On reworded stack-up the trained model is below the untrained one (17 against 28 of 30).
- **Seeds and scope.** Three seeds on the geometry benchmark, one elsewhere. One model, synthetic engineering geometry, SFT only; the calculator is code at inference time.

## Acknowledgment

- Rules read and accepted by: @johndo31, 2026-12-05
