# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: `modal`
- Team lead: @johndo31
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

**Gemma 4 E4B thinks briefly where an inline calculator does the arithmetic and at full length elsewhere: 97.6% on held-out geometry with the calculator, GSM8K level with the untrained model.**

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the thought channel ends in `expression =` (never inside `<answer>`, code or JSON) and writes the exact result as the next tokens.
2. **Halo LoRA SFT (`projects/inline_calc/sft_gemma4_e4b.yaml`).** Text tower only, Halo's Gemma 4 reasoning template, eager attention. It teaches the model to write its calculations that way and to accept the result.
3. **Replay against a narrow fine-tune.** Trained on 1,200 procedurally generated geometry traces alone (`sft`, not submitted), the model reached 98.4% on geometry but fell from 94.4% to 83.0% on GSM8K: it learned to think briefly on everything. The submitted model (`sftr2`) adds 600 replay rows to the same run, the untrained model's own correct answers to GSM8K training questions, checked against the GSM8K test split for exact and near duplicates (none). 1,800 rows, 2 epochs, 214 steps, about 16 minutes on one RTX PRO 6000, then merged.
4. **Selection on validation data only.** `sftr2` was chosen over a 3-epoch variant by the fixed rule in `projects/inline_calc/select_variant.py`, before any test set was scored.

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2. Untrained model with the inline calculator (its better arm, the same `eval_command`): **51.8%**. Trained model (`sftr2`) with the calculator: **97.6%**.

**Conditions:** 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 1.0, top-p 0.95, top-k 64 (the model's `generation_config.json`), batch size 24, `calc_repeat_limit` 2, SFT seed 42. Only the single `<answer>` after the thinking is graded. The geometry benchmark has 3 seeds for every arm; the reworded set, GSM8K and validation have seed 0.

| | base, calc off | base, calc on | `sftr2`, calc off | `sftr2`, calc on | `sft` (not submitted), calc on |
|---|---|---|---|---|---|
| held-out 150, % correct (3 seeds) | 49.6 | 51.8 | 46.7 | **97.6** | 98.4 |
| held-out 150, tokens per correct answer | 5,419 | 5,209 | 939 | **449** | |
| held-out 150, mean thinking tokens per problem | | 1,808 | | **181** | |
| reworded 60, correct | 33 | 35 | 9 | **41** | 46 |
| GSM8K 500, % correct | 94.4 | 93.6 | 94.6 | **95.4** | 83.0 |
| GSM8K 500, mean thinking tokens per problem | | 408 | | **398** | |

- Per seed, held-out 150, calc on: base 52.7 / 50.0 / 52.7, `sftr2` 98.7 / 97.3 / 96.7.
- Reworded set, calc on: the gain is not significant (41 against 35, p = 0.41). Trig rises from 7 to 24 of 30; stack-up falls from 28 to 17 of 30. Tokens per correct answer: 4,347 against 294.
- GSM8K 500, calc on: tokens per correct answer 681 (base) against 648 (`sftr2`).
- Validation, calc on: geometry 50.7% (base) against 98.0%; GSM8K-train 92.5% against 92.0% (base with the calculator off: 91.5%).
- Every point is listed in `result.points` of `competition/submission.yaml`. Per-run aggregate summaries and the replay build manifest are in `projects/inline_calc/results/gemma-4-e4b/`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model Johndo3/inline-calc-gemma4-e4b-sftr2 --calc on
```

One GPU; measured on RTX 6000 PRO; about 5 minutes for the trained model (three seeds). `--calc off` gives the calculator-off arm, and `--model google/gemma-4-E4B-it` scores the untrained model (`finetune.eval_command`). Training: `python scripts/training/sft.py projects/inline_calc/sft_gemma4_e4b.yaml --num_train_epochs=2` with the recipe's dataset list replaced by the 1,800 mixed rows (`projects/inline_calc/run_modal.py --model-family gemma-e4b --stage sft --model-tag sftr2` writes that copy), then `scripts/after_training/merge_peft_adapters.py`. The replay rows, the contamination check and the mix come from `projects/inline_calc/replay_data.py`. The write-up (`projects/inline_calc/writeup/WRITEUP_GEMMA.md`) lists the full Modal pipeline.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT, adapter merge, Gemma 4 chat template (`gemma4-reasoning-effort.jinja`).
- `google/gemma-4-E4B-it` (Apache-2.0): base model; it also wrote the 600 replay answers. The trained model follows the base model's Apache-2.0 licence.
- GSM8K (`openai/gsm8k`, MIT): 600 train-split questions as replay prompts, 200 train-split questions for validation, 500 test-split problems for evaluation only.
- Self-generated data: geometry problems and traces from the procedural generator in `projects/inline_calc/`, and replay answers from the untrained `gemma-4-E4B-it` on GSM8K training questions. No other model generated data.
- Own prior work: inline calculator and circuit-graft experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **New wording.** On the 60 reworded problems the gain over the untrained model is not significant (p = 0.41), and the traces-only model solves more (46 against 41). On reworded stack-up the trained model is below the untrained model (17 against 28 of 30). The accuracy gain is shown on the template benchmark and on reworded trig, not on new wording overall.
- **The calculator is code at inference time, not in the weights.**
- **Replay format.** The replay rows use the same instruction line as the GSM8K test prompt, so part of the GSM8K recovery may come from that format; the replay rows are GSM8K-style word problems only.
- **Same-generator benchmark, seeds.** The geometry benchmark shares its generator with the training data. The reworded set, GSM8K and validation have one seed each.
- **Scope.** One model, synthetic engineering geometry, SFT only, `transformers` 5.24.1; a calculator called as a tool was not measured.

## Acknowledgment

- Rules read and accepted by: @johndo31, 2026-12-05
