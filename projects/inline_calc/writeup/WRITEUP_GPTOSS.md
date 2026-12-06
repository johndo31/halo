# Inline Calc on gpt-oss-20b: Where Off-Policy and On-Policy SFT Stop Helping

_An exact calculator fires inside the reasoning of gpt-oss-20b each time the model writes "expression =". Untrained, the model already gains from it: it solves 51 of 60 reworded engineering-geometry problems with the calculator and 40 without. Two fine-tunes with Halo did not improve on that. Training on short templated traces scored 97.6% on the benchmark that shares its templates and fell to 34 of 60 on the reworded problems. Training on the model's own best calculator-assisted attempts left the totals where they were: 48 of 60, with answers as long and as full of re-checks as before. This is a negative result. The submitted model is level with the untrained one, not better._

_`openai/gpt-oss-20b`, Halo LoRA SFT on 388 of the model's own traces, 69 steps, about 5 minutes on one Modal B200. Sampled decoding, up to 30,000 new tokens per problem._

**Team lead: @johndo31** (Niklas) · Track `ft-gpt-oss`

Model: [Johndo3/inline-calc-gptoss-20b-rft](https://huggingface.co/Johndo3/inline-calc-gptoss-20b-rft) · Training data: [Johndo3/inline-calc-sft-gptoss-onpolicy](https://huggingface.co/datasets/Johndo3/inline-calc-sft-gptoss-onpolicy) · Code: [github.com/johndo31/halo, branch ft-gpt-oss](https://github.com/johndo31/halo/tree/ft-gpt-oss)

## The short answer

The question of this entry: can fine-tuning improve a model that already uses an inline calculator, in particular on-policy fine-tuning on its own best attempts? With the two methods I tried, it did not. gpt-oss-20b gains from an inline calculator as released, and neither of two fine-tunes made it better: templates damaged it, and its own best attempts left its totals unchanged. The calculator is ordinary Python code that runs during generation. Each time the model writes `expression =` in its reasoning, the code writes the exact result as the next tokens.

Three results support the claim:

* **The untrained model already gains from the calculator.** Same weights, only the calculator differs. On 60 problems in unfamiliar wording it solves 40 with the calculator off and 51 with it on (p = 0.02). On the 150-problem main benchmark it scores 62.2% against 69.6% over three seeds. The models in my two other entries did not gain from the calculator before training. This one does.
* **Template fine-tuning won its own benchmark and broke the rest.** Trained on 1,200 generator-written traces, the model scores 97.6% on the benchmark that shares their templates. With the same calculator it solves 34 of 60 reworded problems where the untrained model solves 51 (p = 0.0015), and 85 of 100 GSM8K problems where the untrained model solves 95.
* **Fine-tuning on the model's own best attempts changed no total.** I sampled three calculator-on attempts per training problem from the untrained model, kept the shortest correct one and fine-tuned on the 388 traces that resulted. With the same calculator the trained model solves 48 of 60 reworded problems against 51 (p = 0.55), 71.8% of the main benchmark against 69.6% (not significant on any seed) and 94.2% of GSM8K against 95.2%. Answer length and re-checking did not move: about seven re-check phrases per answer before and after. By tier, a format gain on assembly and a loss on trig cancel on the main benchmark.

| calculator on | untrained | template SFT (`sft`) | own best attempts (`rft`) |
|---|---|---|---|
| reworded, correct | 51/60 | 34/60 | 48/60 |
| GSM8K, correct | 95/100; 95.2% of 500 | 85/100 | 94.2% of 500 |
| main benchmark, correct (3 seeds) | 69.6% | 97.6% | 71.8% |
| main benchmark, tokens per correct answer (mean of 3 seeds) | 3,915 | 370 | 3,821 |
| main benchmark, re-check phrases per answer (mean of 3 seeds) | 6.86 | 0 | 7.10 |

The submitted model is the second fine-tune, `rft`. It is level with the untrained model and I do not claim it is better.

What I take from this:

* **Template SFT overfits a model that already reasons well.** The short script fits the problems it was written for and replaces the model's own reasoning everywhere else.
* **Imitating its own best attempts did not improve a model that already uses the tool.** The kept traces were the model's own behaviour at its shorter end. Training on them changed no total.
* **Correct and short is not the same as trusting.** 304 of the 388 kept traces still contain a re-check phrase. A rule that allows at most one re-check phrase would have found a correct attempt for only 37 of the 200 trig problems.

Tokens per correct answer is the cost measure throughout: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. Over three seeds it is the mean of the three per-seed values.

## What I did and why

### The problem, measured in real CAD traces

I build AI tools for CAD. Across 38 of my own test designs (1,181 thinking blocks), a large reasoning model called its calculator tool 21 times and worked out roughly 3,200 checkable equations in its head. About 4 to 7% of those intermediate results were wrong, often by fractions of a millimetre, and 63% of thinking blocks contain self-correction phrases. Only these aggregate figures come from those traces. No customer data was analysed, and no prompt or trace from them is in the training data, the benchmark or the repository.

### The idea

A calculator the model has to decide to call goes unused. So I put it where the arithmetic already happens: inline, in the reasoning, at the `=`. The plan was to post-train the model so that it writes its calculations in a form the calculator can answer and takes the answer without checking it again.

### Where gpt-oss-20b stands before training

In my two other entries (MiMo 9B in track `ft-hf`, Gemma 4 E4B in track `ft-gemma`) the untrained model gets no measurable gain from the calculator, and training has to supply it. gpt-oss-20b is a different case. As released, it writes its calculations in a form the calculator answers, takes the results and finishes every answer. The repeat guard, which stops the calculator from answering the same expression a third time, stepped in 107, 124 and 160 times in three runs of 150 problems.

What the untrained model does not do is trust the results fully. Its answers stay long, and it writes about seven re-check phrases such as "wait" or "double-check" per answer. So the question for this track was narrower than for the other two: can post-training remove the re-checking and shorten the answers without costing accuracy? With the two methods I tried, the answer is no.

## Method

### The calculator

The calculator is a deterministic Python evaluator, `projects/inline_calc/calc_coprocessor.py`. It is not a set of weights and nothing about it is learned. It writes tokens at inference time:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" was written by the calculator, not sampled
```

* **What it computes.** Arithmetic, powers, square roots and trigonometry with degree signs, plus two geometry helpers, rounded to 7 significant digits.
* **Where it fires.** gpt-oss speaks the Harmony format. The calculator fires in the analysis channel, where the model reasons, and in visible text before the answer. It never fires inside the `<answer>` tag, code or JSON.
* **Repeat guard.** It answers the same expression at most twice in one answer. After that the model's own tokens pass through. The guard is on in every calculator-on arm.

### Test sets, and which comparisons are fair

| test set | problems | seeds |
|---|---|---|
| Main benchmark: held-out problems from the generator | 150 (50 each of stack-up, trig, assembly) | 3 for every arm |
| Reworded: stack-up and trig test problems in four layouts never used in training | 60 (30 stack-up, 30 trig) | 1 |
| GSM8K test split: general word-problem maths | 500 for the untrained model and `rft`, 100 for `sft` | 1 |

The three tiers are tolerance stack-ups, multi-step trigonometry chains and the placement of parts in an assembly.

The main benchmark is fair for comparing one model with the calculator off and on. It is not a fair test of what training did, because its problems follow the templates of the training problems. The reworded set and GSM8K are the fair tests of training. In the reworded set only the layout is new; the numbers and the verifier are unchanged.

**How close the test prompts are to the training prompts.** I compared every test prompt with all training prompts of each fine-tune by word-trigram Jaccard similarity on normalised text (NFKC, lower case, every run of non-alphanumeric characters to one space). A pair above 0.8 counts as a near-duplicate. No test prompt is an exact duplicate of a training prompt.

| test set | problems | above 0.8, against the 388 `rft` prompts (highest) | above 0.8, against the 1,200 `sft` prompts (highest) |
|---|---|---|---|
| main benchmark, stack-up | 50 | 0 (0.738) | 0 (0.750) |
| main benchmark, trig | 50 | 0 (0.639) | 0 (0.700) |
| main benchmark, assembly | 50 | 11 (0.841) | 33 (0.880) |
| reworded | 60 | 0 (0.105) | 0 (0.117) |

The assembly prompts are long specs from three generator templates, and their shared text dominates the measure: the closest pair, at 0.880, differs in only 7 spans, all of them numbers. The numbers differ and no gold answer appears in two splits, but a model that has learned the template has learned most of an assembly prompt. So a gain on the assembly tier is mostly template fit, and the low-overlap evidence is the reworded set and the stack-up and trig tiers of the main benchmark. Sections 2 and 3 give those two tiers on their own.

The validation split is a separate set of 150 problems that was never used in training. It comes from the same generator, and its assembly tier has the same template overlap (12 of 50 above 0.8 against the `rft` prompts, 26 of 50 against the `sft` prompts).

| condition | value |
|---|---|
| GPU | one Modal RTX PRO 6000 per run |
| base model | `openai/gpt-oss-20b` |
| sampling | temperature 1.0, top-p 1.0, no top-k (the model card's recommendation) |
| budget | up to 30,000 new tokens per problem; every answer in every arm finished within it |
| grading | only the single `<answer>` in the final channel, by a verifier (±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, clash check on assembly; exact numeric match on GSM8K) |

All arms use the same prompts, Harmony template, sampling settings, token budget and verifier.

**Paired tests.** Comparisons of two arms on the same problems use an exact two-sided sign test on the problems that only one of the two arms solves. On the main benchmark I give it per seed. Where I pool the three seeds, I count for each problem on how many seeds each arm solves it and apply the sign test to the problems where the counts differ.

**Re-check phrases.** The result tables count phrases such as "wait", "double-check", "let me verify" and "hold on" in the reasoning after the first `=` and in visible text outside the answer.

### First fine-tune: template SFT (`sft`)

This is the recipe of my MiMo entry. The generator code writes a short reasoning trace for each of 1,200 training problems, with every calculation as `expression =` and the result accepted. The prompts come in seven phrasings, disjoint from the layouts of the reworded test set. No language model generated any of this data.

### Second fine-tune: the model's own best attempts (`rft`)

This is rejection-sampled fine-tuning (Yuan et al., 2023, "Scaling Relationship on Learning Mathematical Reasoning with Large Language Models", [arXiv:2308.01825](https://arxiv.org/abs/2308.01825)) with an inline calculator in the loop.

1. **Sample.** The untrained gpt-oss-20b answers 600 of the 1,200 training problems, 200 per tier, three times each: 1,800 attempts with the calculator on, under the evaluation settings.
2. **Reject.** The verifier grades every attempt. 1,283 are correct and 517 are wrong. Of the correct ones, 468 are dropped because they send more than three repeated expressions to the calculator, and 87 because the trace does not render back to exactly the generated text.
3. **Select.** Per problem, the shortest remaining attempt is kept. Ties go to the attempt with fewer re-checks.
4. **Fine-tune.** Halo LoRA SFT on the kept traces, in the model's native Harmony format. The traces are not edited.

515 of the 600 problems had at least one correct attempt, and 388 had one that passed the filters. Those 388 traces are the training set: 187 stack-up, 95 trig and 106 assembly (93.5%, 47.5% and 53% of the 200 problems per tier).

The reasoning behind the method: the traces are the model's own, so nothing has to be unlearned, and the only intervention is which attempts are kept. The first part held: the model was not damaged as under `sft`. The second part was too weak an intervention: the model's behaviour did not change, as section 3 shows.

### Validation

Only one `rft` model was trained, so there was no choice to make between variants. I still scored it on validation data before any test set: the generator's validation split (150 problems, never trained on) and 200 held-out GSM8K training problems with a 4,096-token budget.

| validation, one seed | geometry, calculator off | geometry, calculator on | GSM8K, calculator off | GSM8K, calculator on |
|---|---|---|---|---|
| untrained | 67.3% | 74.7% | 93.5% | 94.5% |
| `rft` | 66.0% | 68.0% | 93.0% | 94.0% |

Validation already showed no gain. I ran the test sets anyway, because a result has to be reported either way. `sft` predates the validation stage and was not scored on it.

## Post-training with Halo

Halo is White Circle's open-source post-training framework. Both fine-tunes use its LoRA SFT (`scripts/training/sft.py`) and its merge script (`scripts/after_training/merge_peft_adapters.py`). Four things are specific to gpt-oss:

* **Harmony format.** Each training row carries the reasoning in the `thinking` field, which Halo's Harmony template renders as the analysis channel, and only the `<answer>` in `content`, the final channel. Training and evaluation use the same template file with a fixed date, so prompts match byte for byte.
* **A training-only terminator.** Halo's completion mask ends a span at the next turn's `<|start|>`. Without `<|end|>` as an extra terminator, the analysis turn would train nothing and only the final answer would be learned. After the merge, the released end-of-sequence ids are written back into the checkpoint.
* **Weights and GPU.** OpenAI ships the expert weights in MXFP4. For training they are dequantized to bf16, about 42 GB. The LoRA (rank 64, alpha 128, on the attention projections) keeps the model's attention sinks live and frozen. That needs an attention kernel that does not run on the RTX PRO 6000, so training runs on one B200. Trace sampling and all evaluation run on RTX PRO 6000s.
* **Two recipes.** The template recipe, `sft_gptoss_20b.yaml`, has `max_length` 4,096 and batch 4 with gradient accumulation 4. The model's own traces are longer, up to 10,772 generated tokens, so `rft` has its own recipe, `sft_gptoss_20b_onpolicy.yaml`: `max_length` 16,384 and batch 1 with gradient accumulation 16. The effective batch stays 16. Everything else is the same: learning rate 1e-4, cosine schedule, three epochs, seed 42.

In both recipes the calculator-written results stay in the traces and are trained on like every other token.

| run | rows | optimizer steps | time on one B200 |
|---|---|---|---|
| `sft` | 1,200 generator-written traces | 216 | about 14 minutes |
| `rft` | 388 of the model's own traces | 69 | about 5 minutes |

## Results

### 1. The untrained model already gains from the calculator

This is the cleanest comparison: one model, its released weights, and only the calculator differs.

| untrained gpt-oss-20b, reworded problems (1 seed) | calculator off | calculator on |
|---|---|---|
| correct | 40/60 (67%) | **51/60 (85%)** |
| stack-up | 29/30 | 29/30 |
| trig | 11/30 | **22/30** |
| tokens per correct answer | 3,623 | **2,970** |
| re-check phrases per answer (mean, median) | 5.50, 4 | 7.35, 6.5 |

15 problems are solved only with the calculator on and 4 only with it off (p = 0.02).

| untrained gpt-oss-20b, main benchmark (3 seeds) | calculator off | calculator on |
|---|---|---|
| correct, mean | 62.2% | **69.6%** |
| correct, per seed | 60.7 / 60.7 / 65.3 | 72.7 / 67.3 / 68.7 |
| stack-up | 93.3% | 95.3% |
| trig | 66.0% | **87.3%** |
| assembly | 27.3% | 26.0% |
| tokens per correct answer, per seed | 4,732 / 4,410 / 4,606 | 3,760 / 4,020 / 3,965 |
| re-check phrases per answer, per seed | 6.46 / 5.67 / 6.95 | 7.09 / 6.78 / 6.71 |
| finished within 30,000 tokens | 450/450 | 450/450 |
| repeats suppressed, per seed | – | 107 / 124 / 160 |

On the main benchmark the calculator-on arm is ahead on every seed, but the paired test is significant on the first seed only: 24 problems solved only with the calculator against 6 only without (p = 0.0014), then 25 against 15 (p = 0.15) and 19 against 14 (p = 0.49). Pooled over the three seeds, 44 problems are solved more often with the calculator and 20 less often (p = 0.004).

The gain is in trigonometry on both sets. Stack-up is above 93% without help, and assembly stays near 26% either way.

![Untrained gpt-oss-20b with the calculator off and on: 40 to 51 of 60 reworded problems and 62.2% to 69.6% on the main benchmark, with the gain in trig](../figures/fig_gptoss_calc.png)

General maths is level. On 500 GSM8K problems the untrained model scores 94.8% without the calculator and 95.2% with it, at 283 and 279 tokens per correct answer.

The calculator buys accuracy, not brevity and not trust. On the main benchmark the answers are about as long with it as without it: about 2,720 tokens per problem against about 2,850. Tokens per correct answer fall because more answers are correct. The model also keeps re-checking. Nearly nine in ten answers contain a re-check phrase with the calculator and without it, and the count per answer is no lower with the calculator on.

### 2. Template fine-tuning won its own benchmark and broke the rest

Judged on the main benchmark alone, template SFT is a clear success. With the calculator it scores 98.0%, 96.7% and 98.0% on three seeds, 97.6% on average, at about 370 tokens per correct answer, about a tenth of the untrained model's cost. The two fair tests say otherwise.

| same evaluation for all arms | untrained, off | untrained, on | `sft`, off | `sft`, on |
|---|---|---|---|---|
| main benchmark, correct (3 seeds) | 62.2% | 69.6% | 41.3% | 97.6% |
| main benchmark, tokens per correct answer, per seed | 4,732 / 4,410 / 4,606 | 3,760 / 4,020 / 3,965 | 890 / 858 / 874 | 369 / 373 / 368 |
| reworded, correct | 40/60 | **51/60** | 9/60 | 34/60 |
| reworded, stack-up | 29/30 | **29/30** | 9/30 | 17/30 |
| reworded, trig | 11/30 | **22/30** | 0/30 | 17/30 |
| reworded, tokens per correct answer | 3,623 | 2,970 | 1,098 | 291 |
| GSM8K (100 problems), correct | 94/100 | **95/100** | 81/100 | 85/100 |
| GSM8K (100 problems), tokens per correct answer | 260 | 285 | 81 | 77 |

* **Reworded problems.** With the same calculator, the trained model solves 34 of 60 where the untrained model solves 51. 22 problems are solved only by the untrained model and 5 only by the trained one (p = 0.0015). The largest loss is in stack-up, 17 against 29 of 30, a tier the untrained model had nearly solved.
* **GSM8K.** 85 of 100 against 95 with the calculator: 11 problems solved only by the untrained model, 1 only by the trained one (p = 0.006). Training on geometry cost ten points on general maths.
* **Without the calculator.** The trained model solves 9 of 60 reworded problems and no trig problem on either geometry set.

The 97.6% was misleading because the test problems share their templates with the training data, and the model learned the templates. Assembly shows it: 33 of the 50 assembly test prompts are near-duplicates of a training prompt, and the trained model solves every assembly problem with the calculator off, so training alone solves that tier. With the calculator, assembly rises from 26.0% to 99.3%. On the 100 stack-up and trig problems alone, the gain over the untrained model shrinks to 96.7% against 91.3%. Away from the templates the model thinks briefly on everything: about 150 thinking tokens on geometry and about 50 on GSM8K, where the untrained model thinks for about 250. It writes no re-check phrase at all. The templates replaced the model's own reasoning with a script that fits only the problems it was written for.

### 3. Fine-tuning on the model's own best attempts changed no total

Same prompts, sampling, budget and verifier as above. Here only the training differs: both models run with the same calculator.

| calculator on | untrained | `rft` | `sft`, for reference |
|---|---|---|---|
| reworded, correct | 51/60 | 48/60 | 34/60 |
| reworded, stack-up | 29/30 | 30/30 | 17/30 |
| reworded, trig | 22/30 | 18/30 | 17/30 |
| reworded, tokens per correct answer | 2,970 | 3,144 | 291 |
| reworded, re-check phrases per answer (mean, median) | 7.35, 6.5 | 6.83, 3 | 0 |
| GSM8K, correct | 95.2% (500) | 94.2% (500) | 85/100 |
| GSM8K, tokens per correct answer | 279 | 251 | 77 |
| main benchmark, correct, mean of 3 seeds | 69.6% | 71.8% | 97.6% |
| main benchmark, correct, per seed | 72.7 / 67.3 / 68.7 | 69.3 / 72.7 / 73.3 | 98.0 / 96.7 / 98.0 |
| main benchmark, tokens per correct answer, per seed | 3,760 / 4,020 / 3,965 | 3,928 / 3,667 / 3,867 | 369 / 373 / 368 |
| main benchmark, re-check phrases per answer, per seed | 7.09 / 6.78 / 6.71 | 6.66 / 7.21 / 7.42 | 0 |
| main benchmark, repeats suppressed, per seed | 107 / 124 / 160 | 77 / 82 / 110 | 0 |

In the totals, no difference between `rft` and the untrained model is significant:

* **Reworded problems.** 48 of 60 against 51. 4 problems are solved only by the trained model and 7 only by the untrained one (p = 0.55).
* **Main benchmark.** 71.8% against 69.6%. Per seed, the trained model is behind once and ahead twice: 10 against 15 (p = 0.42), 18 against 10 (p = 0.18), 22 against 15 (p = 0.32). Pooled over the three seeds, 33 problems are solved more often by the trained model and 25 less often (p = 0.36).
* **GSM8K.** 94.2% against 95.2% on 500 problems: 9 solved only by the trained model, 14 only by the untrained one (p = 0.40). Against the untrained model without the calculator, the model as shipped, it is 10 against 13 (p = 0.68).
* **Length and re-checks.** Tokens per correct answer and re-check phrases per answer stay in the untrained model's range on both geometry sets. Two smaller signs point to less re-checking: on the reworded set the median fell from 6.5 to 3 while the mean stayed, and on validation the trained model wrote 6.25 re-check phrases per answer against 8.08. The main benchmark shows neither. On GSM8K the trained model writes about 10% fewer tokens per correct answer, 251 against 279.

`rft` did not lose what `sft` lost. It also gained nothing.

![Correct answers on 60 reworded problems: untrained 40 without and 51 with the calculator, template fine-tune 34, fine-tune on own best attempts 48](../figures/fig_gptoss_post.png)

The same trained weights with the calculator off and on:

| `rft` | calculator off | calculator on |
|---|---|---|
| main benchmark, correct, mean of 3 seeds | 59.8% | 71.8% |
| main benchmark, correct, per seed | 59.3 / 56.0 / 64.0 | 69.3 / 72.7 / 73.3 |
| main benchmark, tokens per correct answer, per seed | 5,119 / 5,657 / 5,231 | 3,928 / 3,667 / 3,867 |
| main benchmark, re-check phrases per answer, per seed | 8.36 / 9.62 / 9.62 | 6.66 / 7.21 / 7.42 |
| reworded, correct | 36/60 | 48/60 |
| reworded, stack-up / trig | 27/30, 9/30 | 30/30, 18/30 |
| GSM8K, correct (500) | 95.4% | 94.2% |

The trained model gains from the calculator as the untrained model does. Without it, it is not better than the untrained model either: 59.8% against 62.2% on the main benchmark and 36 against 40 on the reworded set.

**By tier, two shifts cancel on the main benchmark.** I found this after the fact, by splitting the totals by tier, so it is an observation and not a tested prediction.

| main benchmark, correct of 150 answers per tier (3 seeds) | untrained, on | `rft`, on | untrained, off | `rft`, off |
|---|---|---|---|---|
| stack-up | 143 | 142 | 140 | 144 |
| trig | 131 | 119 | 99 | 69 |
| assembly | 39 | 62 | 41 | 56 |
| all tiers, of 450 | 313 | 323 | 280 | 269 |

* **Assembly rose.** With the calculator, 24 assembly problems are solved more often by the trained model and 6 less often (p = 0.001); without it, 18 against 4 (p = 0.004). The gain is answer format. The verifier could not parse 27 of the untrained model's 150 assembly answers and 8 of the trained model's. The training problems come from the same generator as this benchmark, so I read this as the template effect of section 2 on a small scale. The reworded set has no assembly tier to check it on.
* **Trig fell.** With the calculator, 6 trig problems are solved more often by the trained model and 16 less often (p = 0.05); without it, 8 against 27 (p = 0.002). Validation agrees: 34 against 45 of 50 trig problems with the calculator (p = 0.003). On the reworded set trig is 18 against 22 of 30, which is not significant (p = 0.34). Without the calculator the trained model also re-checks more than the untrained one on the main benchmark, 9.2 phrases per answer against 6.4.

So the level total on the main benchmark is a format gain on templated assembly problems set against a loss on trig. The assembly tier is also where test prompts are near-duplicates of training prompts (11 of 50 against the `rft` prompts), so I count its gain as template and answer-format fit. Without it, on the 100 stack-up and trig problems, the trained model is behind:

| stack-up and trig only (3 seeds) | correct | tokens per correct answer |
|---|---|---|
| untrained, calculator off | 79.7% | 3,137 |
| untrained, calculator on | 91.3% | 2,512 |
| `rft`, calculator off | 71.0% | 4,089 |
| `rft`, calculator on | 87.0% | 2,393 |

On the two fair tests, where the format gain cannot help, the trained model is level at best.

![Main benchmark by tier with the calculator: assembly rises from 39 to 62 of 150, trig falls from 131 to 119, and the total stays level at 313 against 323 of 450](../figures/fig_gptoss_tiers.png)

### Why the second fine-tune changed so little

The kept traces were the model's own behaviour at its shorter end. They were shorter than its average correct attempt, 1,659 generated tokens against 2,428, and they contained fewer re-check phrases, 3.3 per trace against 6.2 for all correct attempts. But they were not trusting traces. 304 of the 388 still contain at least one re-check phrase. The selection rule used a different count: repeated calculator expressions plus doubt words such as "wait", "actually" and "hmm". By that count the kept traces average 5.97 re-checks, against 14.7 for all correct attempts.

![Re-check phrases per answer: 6.7 in all sampled attempts, 6.2 in the correct ones and 3.3 in the 388 kept traces; on the main benchmark the untrained model writes 6.86 and the trained model 7.10](../figures/fig_gptoss_rechecks.png)

Three properties of the method made the push weak. The runs I have cannot separate them.

* **The rule did not ask for trust.** It asked for a correct answer, then for the shortest trace. Re-checks entered only as a cap on repeated calculator expressions and as a tie-break.
* **Best of three is a mild filter.** The shortest of three attempts is still an ordinary attempt of this model. On the 388 problems themselves, the model's three attempts average 2,013 tokens and 4.5 re-check phrases, and the kept attempt has 1,659 and 3.3. Imitating it mostly teaches the model what it already does.
* **The run was small.** 388 rows and 69 optimizer steps, with almost half of the rows from stack-up, the tier the model had already solved.

A stricter rule runs out of data where it matters. Requiring a correct attempt with at most one re-check phrase leaves 233 of the 600 problems: 153 stack-up, 43 assembly and 37 trig. Requiring none leaves 125, of them 15 trig. Trig is the tier where the calculator helps and where the model doubts most.

## How to reproduce

Everything runs in the public Halo image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). Evaluation and trace sampling need one RTX PRO 6000 per run, the two SFT runs one B200. The code is in `projects/inline_calc/` of [github.com/johndo31/halo, branch ft-gpt-oss](https://github.com/johndo31/halo/tree/ft-gpt-oss).

**Score a model (one command):**

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model <MODEL> --calc on --batch-size 16
```

`<MODEL>` is `openai/gpt-oss-20b` for the untrained model or `Johndo3/inline-calc-gptoss-20b-rft` for the trained one. The command runs the 150 held-out problems over seeds 0, 1 and 2 with up to 30,000 new tokens. The test problems are generated in-process. `--calc off` gives the calculator-off arm. One seed of the untrained model with the calculator on took about 43 minutes on one RTX PRO 6000.

**The reworded set and GSM8K:**

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model <MODEL> --calc on --test-set rephrased --ood-limit 30 --seed 0
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model <MODEL> --calc on --test-set gsm8k --ood-limit 500 --seed 0
```

**The whole pipeline on Modal:**

```bash
modal deploy projects/inline_calc/run_modal.py        # once, and after every code change
F=gpt-oss

python projects/inline_calc/run_modal.py launch --model-family $F --stage data --hf-user <HF_USER>       # 1,200 geometry problems and template rows
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft                            # template SFT (`sft`), then merge
python projects/inline_calc/run_modal.py launch --model-family $F --stage onpolicy --hf-user <HF_USER>   # 1,800 attempts on three GPUs, selection, rft rows
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag rft            # after onpolicy is done: SFT on the rft rows, then merge

python projects/inline_calc/run_modal.py launch --model-family $F --stage replay --hf-user <HF_USER>     # writes the GSM8K validation prompts; its replay rows are not used here
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag rft --val-base

python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag rft --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag rft --ood-base --ood-per-tier 30 --ood-gsm8k-n 500
python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag sft --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag sft --ood-base --ood-per-tier 30 --ood-gsm8k-n 100
```

Each `launch` prints a call ID and returns. The run continues on Modal, and finished steps are skipped on a rerun. The `onpolicy` stage writes `onpolicy_manifest.json` with the counts given in the method section: attempts, drops per reason, coverage per tier and the token statistics of the kept traces.

**Training without Modal, inside the Halo image on one B200:**

```bash
python scripts/training/sft.py projects/inline_calc/sft_gptoss_20b.yaml             # sft
python scripts/training/sft.py projects/inline_calc/sft_gptoss_20b_onpolicy.yaml    # rft
python scripts/after_training/merge_peft_adapters.py --adapter_dir <lora>/checkpoint-<step> --output_dir <merged>
```

**The training data of the template fine-tune.** `sft` is an ablation and is not submitted. Its dataset, `Johndo3/inline-calc-sft-gptoss`, stays private, and these commands regenerate it byte for byte (the `data` stage of the Modal pipeline above runs the same two scripts):

```bash
python projects/inline_calc/generate_dataset.py --out data/inline_calc_gptoss --n-train 1200 --n-val 150 --n-test 150
python projects/inline_calc/render_sft_data.py --model-family gpt-oss --data-dir data/inline_calc_gptoss
```

CPU tests in the same folder cover the selection rule and the re-check count (`test_onpolicy_data.py`), the Modal plan for the new stage (`test_onpolicy_plan.py`), the Harmony format (`test_model_formats.py`) and the loss mask of the analysis turn (`test_sft_native_torch.py`).

## Third-party materials

| material | version | use | licence |
|---|---|---|---|
| [Halo](https://github.com/whitecircle/halo) by White Circle, `competition` branch | commit `2ffbfc15`; image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (transformers 5.24.1) | SFT, LoRA merge, Harmony template | Halo License |
| `openai/gpt-oss-20b` | snapshot `6cee5e81ee83917806bbde320786a8fb61efebee` | base model; it also wrote the `rft` training traces | Apache-2.0 |
| GSM8K (`openai/gsm8k`), test split | config `main`, snapshot `740312add88f781978c0658806c59bc2815b9866` | evaluation only, 100 and 500 problems | MIT |
| GSM8K (`openai/gsm8k`), training split | the same config and snapshot | 200 problems for validation | MIT |

The code does not pin a revision of the base model or of GSM8K. The hashes are the snapshots used (Hugging Face cache of the runs).

There is no third-party training data. The training problems are generated by the code in `projects/inline_calc/`. The `sft` traces are written by the generator code, the `rft` traces by the untrained gpt-oss-20b and the calculator. The trained model is released under Apache-2.0, the licence of its base model.

Own earlier work this builds on: experiments 04, 07 and 09 in [github.com/johndo31/model-surgery](https://github.com/johndo31/model-surgery), which grafted exact arithmetic into the thinking of frozen models. Related work cited above, not reused: Yuan et al., 2023 ([arXiv:2308.01825](https://arxiv.org/abs/2308.01825)).

## Platforms used

**Modal.** All GPU work for this track ran on Modal: RTX PRO 6000 GPUs at $3.39 per hour for the trace sampling and every evaluation, and one B200 at $7.49 per hour for the two SFT runs. GPU spend for this track: about $100, all paid from Modal credits. Most of it went to the three-seed evaluations of a model that writes long answers, and to the 1,800 sampled attempts.

How Modal was used:

* **Parallel sampling.** The three attempts per problem are three sampling seeds. They ran in parallel, one RTX PRO 6000 container each, for 2.3 to 3 hours per seed, about 8 GPU-hours in all. That costs the same as running them one after another and takes about a third of the wall time. The slowest seed sets the wall time, and a relaunch reruns only unfinished seeds.
* **Detached steps.** Each step is a detached Modal function call from a CPU orchestrator: sampling, selection, training on the B200, validation and the test evaluations. My laptop can sleep, and idle time costs nothing.
* **Its own app.** The sampling and `rft` work is deployed as a separate app, so it could start while other models' runs were live on another app. At one point 7 GPU containers and 5 orchestrators ran at once across the two apps, among them the three sampling workers of this track.
* **Safe reruns.** Results and DONE markers sit on a Modal Volume with a config fingerprint: a relaunch skips finished work and refuses a changed config. Each step has a lock, a watchdog stops stalled steps, and outdated results are archived, not deleted.

A short video shows the pipeline running three models at once: [modal-halo-video.mp4](https://huggingface.co/spaces/Johndo3/inline-calc-mimo-writeup/resolve/main/modal-halo-video.mp4).

## Limits

* **A negative result for one recipe.** One round, three attempts per problem, 600 of the 1,200 training problems, one selection rule, one adapter size. The result says that this recipe did not improve gpt-oss-20b. It does not say that training on a model's own traces cannot.
* **The cause is not isolated.** I did not run an ablation that separates the selection rule, the number of attempts and the size of the run.
* **Sample sizes.** The reworded set has 60 problems and one seed. A difference of a few problems is noise there, so the test can miss a small gain or loss. The 17-problem gap between the untrained model and `sft` is not noise. GSM8K and the validation runs also have one seed.
* **The untrained model's gain on the main benchmark.** It is significant on one of three seeds and in the pooled test. The reworded set is the stronger evidence for it.
* **By-tier findings are post hoc.** The assembly gain and the trig loss of `rft` come from splitting the totals after seeing them, across six tier-by-calculator comparisons.
* **Same-generator benchmark with near-duplicate assembly prompts.** The main benchmark shares its generator with the training problems of both fine-tunes, and its assembly prompts overlap with them: 11 of 50 are near-duplicates of an `rft` training prompt and 33 of 50 of an `sft` training prompt (word-trigram Jaccard above 0.8, no exact duplicate; see the method section). Any comparison of a trained with an untrained model on it includes learned task format, and the assembly gains are mostly template fit. The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8) and the reworded set.
* **GSM8K sizes differ.** `sft` was measured on 100 problems, `rft` on 500 and the untrained model on both.
* **Two re-check counts.** The result tables count re-check phrases. The selection rule used its own count of repeated calculator expressions plus doubt words. The two are not interchangeable, and I name the count wherever I give a number.
* **The calculator is code at inference time.** It is not in the weights. Running the model as intended needs the generation loop in this repository, or a plugin in other runtimes.
* **Scope.** One model, synthetic engineering geometry, SFT only. I did not measure a calculator called as a tool on this benchmark.

## What I would try next

None of this has been run, and I do not know whether it works.

* **Select for trust directly, with the tiers balanced.** Keep only correct attempts with no or almost no re-check, and sample until every tier has enough of them. Trig needs far more than three attempts per problem for that: three gave a correct attempt with at most one re-check phrase for 37 of 200 trig problems.
* **More attempts per problem.** With more attempts, the best one lies further from the model's average, and the training target differs more from what the model already does.
* **Reinforcement learning with a re-check penalty.** Reward a correct answer and subtract for re-check phrases and repeated calculator expressions, with calculator-written tokens masked out of the loss. This rewards the behaviour itself instead of hoping that selection finds it.
