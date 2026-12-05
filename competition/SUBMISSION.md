# Submission

## Track

- Track: `ft-hf`
- Model: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: `modal`
- Team lead: `<<author handle>>`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

**Post-training a reasoning model to trust an exact calculator inside its thinking: on reworded problems in layouts never used in training, the same trained model solves 13 of 60 with the calculator off and 51 of 60 with it on.**

Reasoning models do exact arithmetic as text: on multi-step engineering geometry, `MiMo-V2.6-Distill-Qwen-9B` spends thousands of thinking tokens on hand-derived trig and tolerance stack-ups and still gets numbers wrong. Attaching a calculator alone does not help, because the untrained model distrusts the injected results and writes the same line again.

1. **Inline calculator (`projects/inline_calc/`).** A deterministic Python evaluator fires each time the thinking ends in `expression =` (never inside `<answer>`, code or JSON) and writes the exact result as the next tokens. A repeat guard and a continuous-batching evaluator run all four arms (base / trained x calculator off / on).
2. **Halo LoRA SFT (`projects/inline_calc/sft_mimo_9b.yaml`).** 1,200 procedurally generated problems in seven prompt phrasings, 216 steps, about 25 minutes on one RTX PRO 6000, then merged. The submitted model is this SFT model.
3. **Halo change for an optional RL step.** An optional, backward-compatible `completion_loss_mask` for offline GRPO (`halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/{group_rows,pipeline_loss,trainer}.py`) keeps calculator-written tokens in context but out of the loss. Built and tested; no GRPO round has run.

## Result

**Headline:** 150 held-out engineering-geometry problems (50 stack-up, 50 trig, 50 assembly), % correct, mean of seeds 0, 1 and 2. Base model as shipped (calculator off, its better arm): **52.2%**. Trained model with the inline calculator: **99.3%**.

**Conditions:** 1x RTX 6000 PRO (Modal), bf16, `max_new_tokens` 30000, temperature 0.6, top-p 0.95, top-k 20, batch size 32, `calc_repeat_limit` 2, SFT seed 42. Only the single `<answer>` after the thinking is graded. The main benchmark has 3 seeds for every arm; the reworded set and GSM8K have seed 0.

| | base, calc off | base, calc on | trained, calc off | trained, calc on |
|---|---|---|---|---|
| held-out 150, % correct (3 seeds) | 52.2 | 49.6 | 55.8 | **99.3** |
| held-out 150, tokens per correct answer | 9,723 | 14,882 | 739 | **415** |
| reworded 60, correct | 38 | 30 | 13 | **51** |
| reworded 60, tokens per correct answer | 8,347 | 21,633 | 960 | **245** |
| GSM8K 500, % correct | 87.0 | 87.0 | 84.0 | 86.8 |

- Per seed, held-out 150: base calc off 54.7 / 51.3 / 50.7, base calc on 49.3 / 50.7 / 48.7, trained calc on 99.3 on each seed.
- On the 30 reworded problems both solve, the base model (calc off) writes 100,610 tokens and the trained model (calc on) 5,948.
- Every point is listed in `result.points` of `competition/submission.yaml`. Per-run aggregate summaries are in `projects/inline_calc/results/mimo-9b/`.

## How to reproduce

```bash
python projects/inline_calc/eval_inline_calc.py --model <<HF model ID>> --calc on --batch-size 32
```

One GPU; measured on RTX 6000 PRO; about 5 minutes for the trained model (three seeds). `--calc off` gives the calculator-off arm, and `--model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` scores the base model (`finetune.eval_command`). Training: `python scripts/training/sft.py projects/inline_calc/sft_mimo_9b.yaml`, then `scripts/after_training/merge_peft_adapters.py`. The training rows are the Hub dataset `Johndo3/inline-calc-sft`, written by `projects/inline_calc/generate_dataset.py`. The whole pipeline on Modal is `projects/inline_calc/run_modal.py`; the write-up (`projects/inline_calc/writeup/WRITEUP.md`) lists its commands.

## What it builds on

- Halo (`whitecircle/halo`, `competition` branch `2ffbfc15`): LoRA SFT and adapter merge; offline GRPO trainer extended with the loss mask.
- `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (MIT): base model. It is built on `Qwen/Qwen3.5-9B` (Apache-2.0). The trained model follows the base model's MIT licence.
- GSM8K (`openai/gsm8k`, MIT): 500 test-split problems, evaluation only.
- Self-generated data: all training and benchmark problems come from the procedural geometry generator in `projects/inline_calc/`. No third-party training data, and no model generated any data.
- Own prior work: inline calculator and circuit-graft experiments 04, 07 and 09 in `github.com/johndo31/model-surgery`.

## Limits

- **The calculator is code at inference time, not in the weights.** Running the model as intended needs the generation loop in `projects/inline_calc/` (or a runtime plugin); with the calculator off the trained model solves no trig problem.
- **Seeds.** The main benchmark has three seeds for all four arms; the reworded set and GSM8K have one.
- **Same-generator benchmark.** The main benchmark shares its generator with the training data, so part of the base-vs-trained gap there is learned format; the 60-problem reworded set is the fairer comparison.
- **SFT only.** The GRPO loss mask is built and tested, but no RL round has run.
- **Scope.** One model, synthetic engineering geometry, verified on `transformers` 5.24.1; a calculator called as a tool was not measured.

## Acknowledgment

- Rules read and accepted by: `<<author handle>>`, `<<date>>`
