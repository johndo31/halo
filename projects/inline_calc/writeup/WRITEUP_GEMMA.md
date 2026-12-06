# Inline Calc on Gemma 4 E4B: Selective Thinking Compression via Self-Replay

_An exact calculator fires inside the thinking of Gemma 4 E4B each time the model writes "expression =". After post-training with Halo, the same model solves 46.7% of held-out engineering-geometry problems with the calculator off and 97.6% with it on, at about 450 tokens per correct answer. The untrained model solves 51.8% and needs about 5,200. On GSM8K the trained model still scores 95.4% at its normal thinking length, level with the untrained model (93.6% with the calculator, 94.4% without). A first version, trained on calculator traces alone, reached 98.4% on geometry but fell to 83.0% on GSM8K. Mixing the model's own long answers to word problems into the training data fixed that._

_`google/gemma-4-E4B-it`, Halo LoRA SFT, 214 steps, about 16 minutes on one Modal RTX PRO 6000. Sampled decoding, up to 30,000 new tokens per problem._

**Team lead: @johndo31** (Niklas) · Track `ft-gemma`

Model: [Johndo3/inline-calc-gemma4-e4b-sftr2](https://huggingface.co/Johndo3/inline-calc-gemma4-e4b-sftr2) · Training data: [Johndo3/inline-calc-sft-gemma4e4b-replay](https://huggingface.co/datasets/Johndo3/inline-calc-sft-gemma4e4b-replay) · Code: [github.com/johndo31/halo, branch ft-gemma](https://github.com/johndo31/halo/tree/ft-gemma)

## The short answer

The question of this entry: when a small model is trained to think briefly with a calculator, does replaying its own answers keep its general reasoning? It does. A small reasoning model can learn to shorten its thinking selectively: brief where an exact calculator does the arithmetic, as long as before where it has to reason for itself. The calculator is ordinary Python code: each time the model writes `expression =` in its thinking, it writes the exact result as the next tokens. Post-training with Halo teaches Gemma 4 E4B to write its calculations that way and to accept the result.

Three results support the claim:

* **On geometry, short thinking is enough because the calculator does the arithmetic.** Same model, same weights, only the calculator differs. On 150 held-out problems over three seeds it scores 46.7% with the calculator off and 97.6% with it on. The untrained model with the calculator scores 51.8% and spends about 12 times as many tokens per correct answer.
* **Trained on calculator traces alone, the model thinks briefly on everything.** That first model scored 98.4% on geometry. On GSM8K, which it never trained on, it fell from 93.6% to 83.0% with the calculator, and its tokens per correct answer fell from 681 to 108.
* **Replaying the model's own reasoning keeps the long thinking where it is needed.** I added 600 of the untrained model's own correct answers to GSM8K training problems to the same training run. GSM8K comes back to 95.4% at 648 tokens per correct answer: on the same 500 problems the replay model solves 66 that the first model misses and misses 4 that it solves. Geometry holds at 97.6%. The model now thinks for 181 tokens on a geometry problem and for 398 on a word problem. Untrained, it thinks for 1,808 and 408.

| calculator on | untrained | trained on calculator traces only | trained with replay |
|---|---|---|---|
| geometry benchmark, correct (3 seeds) | 51.8% | 98.4% | **97.6%** |
| geometry benchmark, tokens per correct answer | about 5,100 to 5,300 | about 445 | **about 450** |
| geometry benchmark, mean thinking tokens per problem | 1,808 | 182 | **181** |
| GSM8K, correct (500 problems) | 93.6% | 83.0% | **95.4%** |
| GSM8K, tokens per correct answer | 681 | 108 | **648** |
| GSM8K, mean thinking tokens per problem | 408 | 80 | **398** |

The replay model was chosen from two variants on validation data only, never on a test set.

Tokens per correct answer is the cost measure throughout: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. Over three seeds it is the mean of the three per-seed values.

## What I did and why

### Why a small model

Gemma 4 E4B is one of the two edge-class models of the Gemma 4 family, with 4.5B effective parameters. On modest hardware, thinking tokens are the main cost of a reasoning model, and the untrained E4B spends more than 5,000 tokens per correct answer on my geometry benchmark while solving half of the problems. Such a model gains a lot from handing its arithmetic to exact code. It also turned out to be easy to damage with a narrow fine-tune.

### The problem, measured in real CAD traces

I build AI tools for CAD. Across 38 of my own test designs (1,181 thinking blocks), a large reasoning model called its calculator tool 21 times and worked out roughly 3,200 checkable equations in its head. About 4 to 7% of those intermediate results were wrong, often by fractions of a millimetre, and 97% of the text was thinking. Only these aggregate figures come from those traces. No customer data was analysed, and no prompt or trace from them is in the training data, the benchmark or the repository.

### The idea

A calculator the model has to decide to call goes unused. So I put it where the arithmetic already happens: inline, in the thinking, at the `=`. Then I post-train the model so that it writes its calculations in a form the calculator can answer and takes the answer without checking it again.

![How the inline calculator writes a result inside the thinking](../figures/fig1_how_it_works.png)

The traces that teach this are short. On Gemma that brevity spread to everything the model does. The fix is to train, in the same run, on the model's own long reasoning for problems where no calculator trace applies.

## Method

### The calculator

The calculator is a deterministic Python evaluator, `projects/inline_calc/calc_coprocessor.py`. It is not a set of weights and nothing about it is learned. It injects tokens at inference time:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" was written by the calculator, not sampled
```

It computes arithmetic, powers, square roots and trigonometry with degree signs, plus two geometry helpers, and rounds results to 7 significant digits. It fires in the thinking and in visible text before the final answer, never inside the `<answer>` tag, code or JSON. A repeat guard, on in every calculator-on arm, lets it answer the same expression at most twice per answer.

### Training data: geometry traces plus replay

**Geometry rows (1,200).** Procedurally generated engineering-geometry problems in three tiers: tolerance stack-ups, trigonometry chains (bolt circles, linkages, rotated parts) and placement of parts in an assembly. Each has a short reasoning trace that writes every calculation as `expression =` and accepts the result, written by the generator code with the same calculator. The prompts come in seven phrasings, disjoint from the layouts of the reworded test set.

**Replay rows (600).** The untrained Gemma 4 E4B answered 900 problems from the GSM8K training split with the calculator off, its normal sampling and a 4,096-token budget. 847 answers were correct and finished (94%). 14 of those were discarded because their reasoning block was malformed, and none was over the length limit. That left 833 usable answers. The first 600 in prompt order became training rows, with the model's full reasoning kept as it wrote it.

The two sets are shuffled into 1,800 rows, one third of them replay. The replay rows teach nothing new: the answers are the model's own. Their job is to keep the model's normal reasoning in the training signal next to the short calculator traces.

**Contamination check.** Before any GPU starts, the replay questions are compared with the GSM8K test split on normalized text. No replay question matches any of the 1,319 test questions, including the 100- and 500-problem subsets I evaluate on. The highest word-trigram Jaccard similarity to a test question is 0.59, against a near-duplicate threshold of 0.8.

### Two replay variants, chosen on validation data only

I trained two replay variants on the 1,800 rows, `sftr` and `sftr2`. The table lists them below the first run, `sft`, which trained on the geometry rows alone:

| model tag | training data | epochs | optimizer steps |
|---|---|---|---|
| `sft` (calculator traces only) | 1,200 geometry rows | 3 | 216 |
| `sftr` | 1,200 geometry + 600 replay rows | 3 | 321 |
| `sftr2` | 1,200 geometry + 600 replay rows | 2 | 214 |

`sftr` keeps the epochs of the first run. `sftr2` keeps its number of steps (214 against 216), so against `sft` only the data mix differs.

Only one variant is reported. Picking it by test scores would make the reported score the better of two draws on that test. So both variants were scored on two validation sets that no reported number comes from:

* **GSM8K validation:** 200 further GSM8K training problems, disjoint from the replay questions and from the test split, scored with the replay generation's 4,096-token budget.
* **Geometry validation:** the generator's validation split, 150 problems (50 per tier), never trained on.

The rule is fixed in `projects/inline_calc/select_variant.py`. The score is the mean of geometry-validation and GSM8K-validation accuracy with the calculator on. A variant whose GSM8K-validation accuracy is more than 2 points below the untrained model's (calculator off) is flagged. The best unflagged variant wins, and a tie goes to fewer tokens per correct answer.

### Evaluation

Each comparison has four arms: the untrained model or a trained model, each with the calculator off or on. All arms use the same prompts, tokenizer, chat template, sampling settings, token budget and verifier.

| condition | value |
|---|---|
| GPU | one Modal RTX PRO 6000, bf16 |
| base model | `google/gemma-4-E4B-it` |
| sampling | temperature 1.0, top-p 0.95, top-k 64 (the model's own `generation_config.json`) |
| budget | up to 30,000 new tokens per problem on all three test sets |
| grading | only the single `<answer>` after the thinking, by a verifier (±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, clash check on assembly; exact numeric match on GSM8K) |

| test set | problems | seeds |
|---|---|---|
| Geometry benchmark: held-out problems from the generator | 150 (50 per tier) | 3 for every arm |
| Reworded: stack-up and trig test problems in four layouts never used in training | 60 (30 stack-up, 30 trig) | 1 |
| GSM8K test split: general word-problem maths | 500 | 1 |

On the test sets, every answer in every arm finished within the budget. The longest took 7,139 tokens.

**How close the test prompts are to the training prompts.** I compared every test prompt with all 1,800 training prompts by word-trigram Jaccard similarity on normalised text, the measure of the contamination check above, with the same near-duplicate threshold of 0.8.

| test set | problems | above 0.8 | highest similarity | exact duplicates |
|---|---|---|---|---|
| geometry benchmark, stack-up | 50 | 0 | 0.750 | 0 |
| geometry benchmark, trig | 50 | 0 | 0.700 | 0 |
| geometry benchmark, assembly | 50 | 33 | 0.880 | 0 |
| reworded | 60 | 0 | 0.117 | 0 |

The assembly prompts are long specs from three generator templates, and their shared text dominates the measure: the closest pair differs in only 7 spans, all of them numbers. The numbers differ and no gold answer appears in two splits, but a model that has learned the template has learned most of an assembly prompt. So the low-overlap evidence for geometry is the reworded set and the stack-up and trig tiers of the benchmark, which result 1 reports on their own.

The geometry validation split used for the choice between variants is a separate set of 150 problems that was never used in training. It comes from the same generator, and its assembly tier has the same template overlap (26 of 50 above 0.8).

## Post-training with Halo

Halo is White Circle's open-source post-training framework. I ran its LoRA SFT (`scripts/training/sft.py`). The recipe of the submitted model is `projects/inline_calc/sft_gemma4_e4b_replay.yaml`: the recipe of the traces-only run, `projects/inline_calc/sft_gemma4_e4b.yaml`, with the 1,800 mixed rows and 2 epochs. Both recipes share:

* **LoRA.** Rank 64, alpha 128, learning rate 1e-4, seed 42, on the attention and MLP projections of the text tower only. The vision and audio towers stay frozen.
* **Native chat format.** Gemma 4 keeps its reasoning in a thought channel inside the model turn: `<|channel>thought`, the reasoning, `<channel|>`, then the answer. The training rows carry the reasoning in `reasoning_content` and the answer in `content`, and Halo's Gemma 4 template (`gemma4-reasoning-effort.jinja`) renders them into that channel. Training, replay generation and evaluation all use this format, and the calculator trigger and the grader read the thought channel.
* **Attention.** E4B ships an audio tower whose attention has no SDPA path in transformers 5.24.1, the version in the Halo image, so the recipe trains with eager attention. The evaluator uses eager attention for the audio and vision towers only; they never run on text prompts.
* **Merge.** Halo's `scripts/after_training/merge_peft_adapters.py` merges the adapter into the full checkpoint that is submitted.

The replay variants train `sft_gemma4_e4b.yaml` on the mixed rows. Only the dataset path changes, plus `--num_train_epochs=2` for `sftr2`. For `sftr2` both changes are written out in `sft_gemma4_e4b_replay.yaml`. The chosen variant, `sftr2`, took 214 steps and about 16 minutes on one RTX PRO 6000.

## Results

### 1. On geometry, short thinking is enough because the calculator does the arithmetic

This is the cleanest comparison: one model, one set of weights, and only the calculator differs.

| same weights, calculator off against on | calculator off | calculator on |
|---|---|---|
| replay model, geometry benchmark (mean of 3 seeds) | 46.7% | **97.6%** |
| replay model, per seed | 46.7 / 46.0 / 47.3 | 98.7 / 97.3 / 96.7 |
| replay model, reworded set (1 seed) | 9/60 (15.0%) | **41/60 (68.3%)** |
| traces-only model, geometry benchmark (mean of 3 seeds) | 46.9% | **98.4%** |
| traces-only model, per seed | 46.7 / 46.0 / 48.0 | 98.7 / 98.7 / 98.0 |
| traces-only model, reworded set (1 seed) | 7/60 (11.7%) | **46/60 (76.7%)** |

The short thinking depends on the calculator. With it off, the trained model has to supply the number after each `=` itself. The benchmark by tier shows where that fails:

| geometry benchmark, correct (3 seeds) | stack-up | trig | assembly |
|---|---|---|---|
| untrained, calculator on | 92.0% | 38.7% | 24.7% |
| replay model, calculator off | 40.0% | 0.0% | 100% |
| replay model, calculator on | **96.0%** | **96.7%** | **100%** |

Without the calculator the replay model solves none of the 150 trig problems and 40.0% of the stack-ups. Training moved the arithmetic out of the model's thinking. The calculator is what does it now. The assembly tier is different: the trained model solves all of it with the calculator off as well, so that tier shows the learned task format, not the calculator.

Against the untrained model, the trained model with the calculator is more accurate and far shorter:

| | geometry benchmark, correct (3 seeds) | tokens per correct answer | reworded set, correct | tokens per correct answer |
|---|---|---|---|---|
| untrained, calculator off | 49.6% (50.0 / 48.0 / 50.7) | about 5,300 to 5,500 | 33/60 (55.0%) | 4,633 |
| untrained, calculator on | 51.8% (52.7 / 50.0 / 52.7) | about 5,100 to 5,300 | 35/60 (58.3%) | 4,347 |
| traces-only model, calculator on | 98.4% | about 445 | 46/60 (76.7%) | 280 |
| replay model, calculator on | **97.6%** (98.7 / 97.3 / 96.7) | **about 450** | **41/60 (68.3%)** | **294** |

On the benchmark the replay model solves 97.6% against 51.8% and spends about 12 times fewer tokens per correct answer (449 against 5,209). The calculator alone changes little: the untrained model gains about two points on each seed and solves two more reworded problems. The gain comes from training the model to use it.

More than half of that gap is the assembly tier, and the assembly gain is mostly template fit: 33 of the 50 assembly test prompts are near-duplicates of a training prompt (see Evaluation), and the trained model solves the tier without the calculator. Without assembly, on the 100 stack-up and trig problems, where no test prompt is a near-duplicate, the gap is smaller and still large:

| stack-up and trig only (3 seeds) | correct | tokens per correct answer |
|---|---|---|
| untrained, calculator off | 62.0% | 3,449 |
| untrained, calculator on | 65.3% | 3,292 |
| traces-only model, calculator on | 97.7% | 174 |
| replay model, calculator off | 20.0% | 846 |
| replay model, calculator on | **96.3%** | **176** |

![Geometry benchmark: the trained model scores 46.7% without the calculator and 97.6% with it, at 449 tokens per correct answer against 5,209 for the untrained model with the calculator](../figures/fig_gemma_benchmark.png)

The stack-up and trig problems still come from the training generator and follow its templates, so the reworded set is the fairer test of that gap, and there the result is mixed. The replay model solves 41 of 60 problems against 35 for the untrained model with the calculator, at about 15 times fewer tokens per correct answer. The difference in accuracy is not significant: 21 problems only the replay model solves, 15 only the untrained model (exact two-sided sign test, p = 0.41). It splits by tier. On reworded trig the replay model solves 24 of 30 against 7 (p = 0.0005). On reworded stack-up it solves 17 of 30 against 28 (p = 0.003). It thinks briefly there too, 129 thinking tokens against 1,092, and most of its errors are in the set-up of the expression, such as summing the wrong spacings, not in the arithmetic. What holds on new wording is the token saving and the trig gain, not a gain in overall accuracy.

![Reworded problems by tier: the replay model gains on trig (24 of 30 against 7) and loses on stack-up (17 against 28); the totals, 41 against 35 of 60, are not significantly apart](../figures/fig_gemma_reworded.png)

### 2. Trained on calculator traces alone, the model thinks briefly on everything

The first model (`sft`) trained on the 1,200 geometry rows only. On GSM8K, which has nothing to do with its training data, this happened:

| GSM8K, 500 test problems (1 seed) | correct, calculator off | tokens per correct answer | correct, calculator on | tokens per correct answer |
|---|---|---|---|---|
| untrained | 94.4% | 667 | 93.6% | 681 |
| traces-only model (`sft`) | 83.0% | 104 | 83.0% | 108 |

The model lost 11.4 points and wrote about six times fewer tokens per correct answer. The calculator does not explain the loss: the score is 83.0% with it on and with it off. What changed is the length of the thinking: a mean of 77 tokens per problem, down from 400. Every training row was a short trace, so the model learned to think in short traces, also on word problems that need the steps spelled out.

This is the regression a narrow fine-tune should be checked for, and the reason for the second training run.

### 3. Replaying the model's own reasoning keeps the long thinking where it is needed

**Selection.** Validation results, one seed each:

| validation data | geometry validation, calculator on | GSM8K validation, calculator on | score | tokens per correct answer (mean of both sets) | flagged |
|---|---|---|---|---|---|
| untrained | 50.7% | 92.5% | n/a | 3,142 | n/a |
| `sftr` (3 epochs) | 98.0% | 91.5% | 94.8 | 582 | no |
| `sftr2` (2 epochs) | 98.0% | 92.0% | **95.0** | 576 | no |

The reference for the flag is the untrained model with the calculator off on GSM8K validation: 91.5%. Neither variant is flagged, and the rule picks `sftr2`. The two variants were practically level: the same 98.0% on geometry validation and one GSM8K validation problem apart (184 against 183 of 200). The rule was fixed before the validation runs, so I followed it. Every number below is for `sftr2`, measured on the test sets after the choice was made.

**GSM8K comes back.**

| GSM8K, 500 test problems (1 seed) | correct, calculator off | tokens per correct answer | correct, calculator on | tokens per correct answer |
|---|---|---|---|---|
| untrained | 94.4% | 667 | 93.6% | 681 |
| traces-only model (`sft`) | 83.0% | 104 | 83.0% | 108 |
| replay model | **94.6%** | 657 | **95.4%** | 648 |

![GSM8K with the calculator: 93.6% correct untrained, 83.0% after training on traces alone, 95.4% with replay, at 681, 108 and 648 tokens per correct answer](../figures/fig_gemma_gsm8k.png)

The regression is gone. The comparisons below are paired on the same 500 problems, with an exact two-sided sign test:

| replay model against | calculator | only the replay model correct | only the other model correct | p |
|---|---|---|---|---|
| traces-only model | both on | 66 | 4 | 1.7e-15 |
| traces-only model | both off | 64 | 6 | 2.4e-13 |
| untrained | both off | 9 | 8 | 1.0 |
| untrained | both on | 13 | 4 | 0.049 |

Against the traces-only model the gain is clear. Against the untrained model I read the result as level, not as a gain: the calculator-on difference is borderline and is one of several comparisons. The submitted setup, replay model with the calculator, against the untrained model as shipped, without it, gives 9 against 4 (p = 0.27).

The accuracy returns with the thinking length. This is the selective part of the claim, in mean thinking tokens per problem with the calculator on (medians in brackets):

| | geometry benchmark (3 seeds) | GSM8K (500 problems) |
|---|---|---|
| untrained | 1,808 (1,784) | 408 (372) |
| traces-only model | 182 (187) | 80 (70.5) |
| replay model | **181 (187)** | **398 (368)** |

The traces-only model thinks about ten times less than the untrained model on geometry and five times less on word problems. The replay model keeps the first cut and gives back the second.

![Mean thinking tokens per problem: the replay model thinks briefly on geometry (181 against 1,808 untrained) and at its normal length on GSM8K (398 against 408)](../figures/fig_gemma_post.png)

**Geometry is kept on the benchmark.** With the calculator on, the replay model scores 97.6% at about 450 tokens per correct answer, against 98.4% at about 445 for the traces-only model. That is 439 against 443 of 450 answers.

**Reworded problems.** Here the replay model is slightly behind: it solves 41 of 60 problems (68.3%) and the traces-only model 46. The difference is not significant: 3 problems only the replay model solves, 8 only the traces-only model (p = 0.23). But it points the wrong way, so I looked for a cause. A missing calculation is not it. The replay model wrote an answer with no calculator result at all in 1 of the 60 problems, and the traces-only model failed that problem too. On the benchmark this never happens: the calculator fires in every one of the 450 answers of each model. The replay model does write fewer calculation steps on reworded problems, 232 calculator results against 260. Of the 8 problems it lost, 2 contain a number it wrote itself without the calculator. The other 6 are wrong set-ups that the calculator then computed correctly. With 60 problems I cannot tell this from chance.

So the same weights think briefly where the calculator does the arithmetic and at their normal length on word problems. The compression is selective.

## How to reproduce

Everything runs in the public Halo image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on one GPU. The code is in `projects/inline_calc/` of [github.com/johndo31/halo, branch ft-gemma](https://github.com/johndo31/halo/tree/ft-gemma).

**Score a model (one command):**

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model <MODEL> --calc on
```

`<MODEL>` is `google/gemma-4-E4B-it` for the untrained model or `Johndo3/inline-calc-gemma4-e4b-sftr2` for the trained one. The command runs the 150 held-out problems over seeds 0, 1 and 2 with up to 30,000 new tokens. The test problems are generated in-process. `--calc off` gives the calculator-off arm. Runtime on one RTX PRO 6000: about 5 minutes for the trained model and about 40 minutes for the untrained model, which thinks about ten times longer.

**The reworded set and GSM8K:**

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model <MODEL> --calc on --test-set rephrased --ood-limit 30 --seed 0
python projects/inline_calc/eval_inline_calc.py --model-family gemma-e4b --model <MODEL> --calc on --test-set gsm8k --ood-limit 500 --seed 0
```

**The whole pipeline on Modal** (`<TAG>` is `sftr` or `sftr2`):

```bash
modal deploy projects/inline_calc/run_modal.py        # once, and after every code change
F=gemma-e4b

python projects/inline_calc/run_modal.py launch --model-family $F --stage data --hf-user <HF_USER>     # 1,200 geometry rows
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft                          # traces-only model
python projects/inline_calc/run_modal.py launch --model-family $F --stage replay --hf-user <HF_USER>   # replay rows, contamination check, mix
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag sftr
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag sftr2

python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag base         # validation, then the choice
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag sftr
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag sftr2
modal volume get halo-runs inline_calc/evals runs_modal/evals
python3 projects/inline_calc/select_variant.py --results-dir runs_modal/evals --model-family gemma-e4b

python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag <TAG> --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag <TAG> --ood-base --ood-per-tier 30 --ood-gsm8k-n 500
```

Each `launch` prints a call ID and returns. The run continues on Modal, and finished steps are skipped on a rerun.

**Training the submitted model without Modal, inside the Halo image:**

```bash
python scripts/training/sft.py projects/inline_calc/sft_gemma4_e4b_replay.yaml
python scripts/after_training/merge_peft_adapters.py --adapter_dir <lora>/checkpoint-<step> --output_dir <merged>
```

**The training data of the traces-only model.** `sft` is an ablation and is not submitted. Its dataset, `Johndo3/inline-calc-sft-gemma4`, stays private, and these commands regenerate it byte for byte (the `data` stage of the Modal pipeline above runs the same two scripts):

```bash
python projects/inline_calc/generate_dataset.py --out data/inline_calc_gemma4 --n-train 1200 --n-val 150 --n-test 150
python projects/inline_calc/render_sft_data.py --model-family gemma --data-dir data/inline_calc_gemma4
```

CPU tests in the same folder cover the replay data, the contamination guard and the selection rule (`test_replay_data.py`) and the Gemma chat format (`test_model_formats.py`).

## Third-party materials

| material | version | use | licence |
|---|---|---|---|
| [Halo](https://github.com/whitecircle/halo) by White Circle, `competition` branch | commit `2ffbfc15`; image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (transformers 5.24.1) | SFT, LoRA merge, Gemma 4 chat template | Halo License |
| `google/gemma-4-E4B-it` | snapshot `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | base model; it also wrote the replay answers | Apache 2.0 |
| GSM8K (`openai/gsm8k`), training split | config `main`, snapshot `740312add88f781978c0658806c59bc2815b9866` | 600 questions as replay prompts, 200 for validation | MIT |
| GSM8K (`openai/gsm8k`), test split | the same config and snapshot | evaluation only, 500 problems | MIT |

The code does not pin a revision of the base model or of GSM8K. The hashes are the snapshots used (Hugging Face cache of the runs).

All geometry rows and test problems are generated by the code in `projects/inline_calc/`. The replay rows pair GSM8K training questions with answers written by the untrained Gemma 4 E4B. No other model generated any data. The trained model is released under Apache 2.0, the licence of its base model.

Own earlier work this builds on: experiments 04, 07 and 09 in [github.com/johndo31/model-surgery](https://github.com/johndo31/model-surgery), which grafted exact arithmetic into the thinking of frozen models.

## Platforms used

**Modal.** All GPU work for this track ran on Modal, on RTX PRO 6000 GPUs at $3.39 per hour, one per container: the untrained-model runs, the replay generation, three SFT runs with their merges, the validation runs and every evaluation in this write-up. The Gemma track took about 5 GPU-hours, about $17 at that rate. This is summed from the step timestamps, because the Modal app is shared with another model and its bill does not split by track.

How Modal was used:

* **Detached steps.** Every step is a detached Modal function call from a CPU orchestrator: replay generation, the replay build, both SFT variants, validation and the test evaluations. My laptop can sleep, and idle time costs nothing.
* **Parallel variants.** `sftr` and `sftr2` trained in parallel in separate GPU containers and were validated in parallel. At one point the project ran 7 GPU containers and 5 orchestrators at once across two apps, with Gemma evaluations alongside gpt-oss runs.
* **Safe reruns.** Results and DONE markers sit on a Modal Volume with a config fingerprint: a relaunch skips finished work and refuses a changed config. Each step has a lock, a watchdog stops stalled steps, and outdated results are archived, not deleted.

A short video shows the pipeline running three models at once: [modal-halo-video.mp4](https://huggingface.co/spaces/Johndo3/inline-calc-mimo-writeup/resolve/main/modal-halo-video.mp4).

## Limits

* **New wording.** On the 60 reworded problems the replay model solves 41, the traces-only model 46 and the untrained model with the calculator 35. Neither difference is significant (p = 0.23 and p = 0.41). On reworded stack-up problems both trained models are below the untrained model (17 and 19 of 30 against 28): the short thinking carries over to geometry in new wording, where the set-up needs more care. The accuracy gain over the untrained model is shown on the template benchmark and on reworded trig, not on new wording overall.
* **The calculator is code at inference time.** It is not in the weights. Running the trained model as intended needs the generation loop in this repository, or a plugin in other runtimes.
* **Replay prompt format.** The replay rows use the same instruction line as the GSM8K test prompt ("Give your final numeric answer inside <answer>...</answer>."). The questions are disjoint, but the replay-trained model has seen this instruction format and the traces-only model has not. Part of the GSM8K recovery may come from that.
* **One kind of replay.** The replay rows are GSM8K-style word problems. Long thinking is measured as kept there, not in other domains.
* **Same-generator benchmark with near-duplicate assembly prompts.** The geometry benchmark shares its generator with the training data, and 33 of its 50 assembly prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, no exact duplicate; see Evaluation). The assembly gain is mostly template fit: the trained model solves that tier without the calculator. It is more than half of the gap to the untrained model on the benchmark. The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8; 96.3% against 65.3%) and the reworded set, with 60 problems, where the gain is not significant.
* **Seeds and sample sizes.** The reworded set, GSM8K and the validation runs have one seed each; the geometry benchmark has three for every arm. The choice was between two variants on 200 and 150 validation problems, and they ended one problem apart.
* **Scope.** One model, synthetic engineering geometry, SFT only, evaluated on transformers 5.24.1. I did not measure a calculator called as a tool on this benchmark.
