# Submission

## Track

- Track: `ft-hf`
- Model: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: `modal`
- Team lead: @johndo31
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

**Can SFT make a 9B reasoning model trust results that are injected into its thinking? Yes: on 60 reworded problems the same trained model solves 13 with the calculator off and 51 with it on.**

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the thinking ends in `expression =` (never inside `<answer>`, code or JSON) and writes the exact result as the next tokens.
2. **Halo LoRA SFT (`projects/inline_calc/sft_mimo_9b.yaml`).** 1,200 procedurally generated problems, 216 steps, about 15 minutes on one RTX PRO 6000, then merged: the submitted model.
3. **Halo change for an optional RL step.** A `completion_loss_mask` for offline GRPO (`halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/`) keeps calculator-written tokens out of the loss. It is implemented; the mask builder is unit-tested; the trainer path has no test yet and no RL round has run.

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2, the same `eval_command` on both sides. Base model with the inline calculator: **49.6%**. Trained model with it: **99.3%**. Without the calculator, its better arm, the base model scores 52.2%.

**Conditions:** 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 0.6, top-p 0.95, top-k 20, batch size 32, `calc_repeat_limit` 2, SFT seed 42. Only the single `<answer>` after the thinking is graded.

- **Most of the headline gap is template fit on assembly.** 33 of the 50 assembly test prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, highest 0.880, no exact duplicate), and the trained model scores 98.0% on assembly with or without the calculator.
- **Low-overlap evidence.** Stack-up and trig only (100 problems, none above 0.8): 72.0% base with the calculator, 75.7% without, 100.0% trained. Reworded set (60 problems, highest similarity 0.117, seed 0): 30 base with the calculator, 38 without, 51 trained.
- **General maths.** GSM8K, 500 problems, seed 0: 86.8% trained with the calculator, 87.0% base.
- All points: `result.points` in `competition/submission.yaml`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-sft --calc on --batch-size 32
```

One GPU, measured on RTX 6000 PRO, about 5 minutes for the trained model (three seeds). `--model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` scores the base model (about 60 to 70 minutes per seed); `--calc off` gives the calculator-off arm. Training: `python scripts/training/sft.py projects/inline_calc/sft_mimo_9b.yaml`, then `scripts/after_training/merge_peft_adapters.py`.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT, adapter merge, offline GRPO trainer.
- `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (MIT), built on `Qwen/Qwen3.5-9B` (Apache-2.0).
- GSM8K (`openai/gsm8k`, MIT): evaluation only.
- Own generator for all training and benchmark problems; own prior experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **Template overlap,** as above. `--split val` gives 150 further problems never used in training, with the same assembly overlap (26 of 50 above 0.8).
- **The calculator is code at inference time.** With it off the trained model solves no trig problem.
- **Seeds and scope.** Three seeds on the main benchmark, one elsewhere. One model, synthetic engineering geometry, SFT only.

## Acknowledgment

- Rules read and accepted by: @johndo31, 2026-12-05
