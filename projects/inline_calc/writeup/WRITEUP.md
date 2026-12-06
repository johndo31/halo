# Inline Calc: Teaching a Reasoning Model to Trust Exact Arithmetic Mid-Thought

_An exact calculator fires inside the thinking of MiMo-V2.6-Distill-Qwen-9B each time the model writes "expression =". Post-training with Halo teaches the model to hand its arithmetic over and accept the result. On engineering-geometry problems in wording it never saw in training, the same trained model solves 13 of 60 with the calculator off and 51 of 60 with it on._

_`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`, Halo LoRA SFT, 216 steps, about 15 minutes on one Modal RTX PRO 6000. Sampled decoding, up to 30,000 new tokens per problem._

**Team lead: @johndo31** (Niklas) · Track `ft-hf` · Best-use track `modal`

Model: [Johndo3/inline-calc-mimo-9b-sft](https://huggingface.co/Johndo3/inline-calc-mimo-9b-sft) · Training data: [Johndo3/inline-calc-sft](https://huggingface.co/datasets/Johndo3/inline-calc-sft) · Code: [github.com/johndo31/halo, branch ft-hf](https://github.com/johndo31/halo/tree/ft-hf)

## The short answer

The question of this entry: can supervised fine-tuning make a 9B reasoning model trust results that are injected into its thinking? It can. Teaching a reasoning model to trust an inline calculator makes it far more accurate and far shorter in its thinking on engineering geometry. The calculator is ordinary Python code that runs during generation. Each time the model writes `expression =` in its thinking, the code writes the exact result as the next tokens. Post-training with Halo teaches the model to write its calculations that way and to accept the result.

Three results support the claim:

* **The calculator is what makes the trained model right.** Same model, same weights, only the calculator differs. On 60 problems in unfamiliar wording it solves 13 with the calculator off and 51 with it on. On the 150-problem benchmark it scores 55.8% against 99.3%, over three seeds.
* **The trained model with the calculator beats the untrained model and thinks far shorter.** On the unfamiliar problems it solves 51 of 60. The untrained model solves 38 without the calculator, which is its better arm. On the 30 problems both solve, the trained model writes 5,948 tokens against 100,610, about 17 times fewer.
* **The calculator alone does not help. The training does.** The untrained model with the same calculator solves 30 of 60, fewer than the 38 it solves without it, and its tokens per correct answer rise from 8,347 to 21,633. It distrusts the injected results and writes the same line again and again.

General maths is unchanged: on 500 GSM8K problems the trained model with the calculator scores 86.8%, the untrained model without it 87.0%.

Tokens per correct answer is the cost measure throughout: all tokens generated in a test, wrong answers and calculator-written tokens included, divided by the number of correct answers. Over three seeds it is the mean of the three per-seed values.

## What I did and why

### The problem, measured in real CAD traces

I build AI tools for CAD. When a large reasoning model designs a part, it works out dimensions, angles and positions in its thinking, and every one of those numbers ends up in geometry. I counted what happens in those traces across 38 of my own test designs (1,181 thinking blocks):

* **The calculator tool goes unused.** The model called the calculator tool 21 times. In the same traces it worked out roughly 3,200 checkable equations in its head.
* **Almost everything the model writes is thinking.** 97% of the text is thinking, 36.4 times the visible answer.
* **The thinking doubts itself.** 63% of thinking blocks contain self-correction phrases such as "wait", "actually" or "hmm".
* **Some of the numbers are wrong.** About 4 to 7% of intermediate results are wrong, often by fractions of a millimetre. One example: 110·cos(2°) written as 108.98, where the correct value is 109.93.

A part that is 0.95 mm off does not fit. So the model pays for long thinking, has a calculator it does not call, and still gets numbers wrong.

Only these aggregate figures come from those traces. No customer data was analysed, and no prompt or trace from them is in the training data, the benchmark or the repository.

### The idea

A calculator the model has to decide to call goes unused. So I put the calculator where the arithmetic already happens: inline, in the thinking, at the `=`. Then I post-train the model with Halo so that it writes its calculations in a form the calculator can answer, and takes the answer without checking it again.

This builds on my earlier experiments 04, 07 and 09 in [github.com/johndo31/model-surgery](https://github.com/johndo31/model-surgery), which grafted exact arithmetic circuits into the thinking of a frozen model ([article](https://x.com/Niklas_Sikorra/status/2127079488919876010)). The circuits were exact. The main limit was the model: it distrusted correct results and re-derived them by hand. A frozen model cannot unlearn that. A post-trained one can, and that is what this project tests.

![How the inline calculator writes a result inside the thinking](../figures/fig1_how_it_works.png)

## Method

### The calculator

The calculator is a deterministic Python evaluator, `projects/inline_calc/calc_coprocessor.py`. It is not a set of weights and nothing about it is learned. It injects tokens at inference time:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" was written by the calculator, not sampled
```

* **What it computes.** Addition, subtraction, multiplication, division, powers, square roots and trigonometry with degree signs, plus two geometry helpers: `aabb_gap` (the gap between two boxes along an axis) and `rot_extent` (the extent of a rotated rectangle).
* **Angles.** A number with a degree sign stays in degrees: `30.90° + 20.45° =` gives `51.35`. Mixes with no clear meaning, such as an angle plus a plain number, get no result. A first version of the calculator returned such angle sums in radians. I fixed that and reran every calculator-on arm, so all calculator-on numbers in the result tables come from the fixed calculator. The trained model never writes a degree sign and its results did not change. The untrained model's calculator-on results did.
* **Result format.** Results are rounded to 7 significant digits. In a first smoke run, a result with many more digits made the model start re-deriving it by hand.
* **Where it fires.** In the thinking and in visible text before the final answer. Never inside the `<answer>` tag, inside code, or inside JSON.
* **Repeat guard.** The calculator answers the same expression at most twice in one answer. After that the model's own tokens pass through. The guard is on in every calculator-on arm.

### Training data

The training set has 1,200 procedurally generated engineering-geometry problems in three tiers:

* **Stack-up:** tolerance stack-ups.
* **Trig:** multi-step trigonometry chains such as bolt circles, linkages and rotated parts.
* **Assembly:** parametric placement of parts in an assembly.

Each problem comes with a short reasoning trace that writes every calculation as `expression =` and accepts the result. The traces are produced by the generator code with the same calculator, so training and inference look alike. No language model generated any of the data.

The prompts come in seven phrasings, and about 30% keep the generator's original wording. The phrasings are deliberately disjoint from the layouts of the out-of-distribution test below; a unit test checks this.

### Post-training with Halo

Halo is White Circle's open-source post-training framework. I ran its LoRA SFT (`scripts/training/sft.py` with `projects/inline_calc/sft_mimo_9b.yaml`: rank 64, three epochs, learning rate 1e-4, seed 42). The run took 216 steps, about 15 minutes on one RTX PRO 6000. The adapter is then merged into a full checkpoint with Halo's `scripts/after_training/merge_peft_adapters.py`.

### A change to Halo: a per-token loss mask for offline GRPO

Injected tokens are not the model's choices, so a reinforcement-learning loss should not credit or blame the model for them. I added an optional `completion_loss_mask` column to Halo's offline GRPO trainer: 0 on calculator-written tokens, 1 on sampled tokens. Masked tokens are left out of the loss and stay in the context, so later tokens still see the results. Rows without the column train exactly as before. The change is in `halo/data/collators/offline_grpo.py` and `halo/trainers/grpo/offline/` (`group_rows.py`, `pipeline_loss.py`, `trainer.py`), and the rollout writer in `eval_inline_calc.py` produces the mask.

The mask is implemented. The mask builder is unit-tested; the trainer path has no test yet, and no RL round has run. Every result below comes from SFT alone.

### Evaluation

Four arms: the base model or the trained model, each with the calculator off or on. All arms use the same prompts, tokenizer, chat template, sampling settings, token budget and verifier.

| condition | value |
|---|---|
| GPU | one Modal RTX PRO 6000, bf16 |
| base model | `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` |
| sampling | temperature 0.6, top-p 0.95, top-k 20 |
| budget | up to 30,000 new tokens per problem, so no cap decides a score |
| grading | only the single `<answer>` after the thinking, by a verifier (±0.01 mm on stack-up, ±0.02 mm or ±0.05° on trig, clash check on assembly) |

Three test sets:

| test set | problems | seeds |
|---|---|---|
| Main benchmark: held-out problems from the generator | 150 (50 per tier) | 3, all four arms |
| Reworded: stack-up and trig test problems in four layouts never used in training | 60 (30 stack-up, 30 trig) | 1 |
| GSM8K: general word-problem maths | 500 | 1 |

The four reworded layouts are a question-first spec sheet, a table, a reversed data list and a one-line memo. The numbers and the verifier are unchanged.

**How close the test prompts are to the training prompts.** I compared every test prompt with all 1,200 training prompts by word-trigram Jaccard similarity on normalised text (NFKC, lower case, every run of non-alphanumeric characters to one space). A pair above 0.8 counts as a near-duplicate.

| test set | problems | above 0.8 | highest similarity | exact duplicates |
|---|---|---|---|---|
| main benchmark, stack-up | 50 | 0 | 0.750 | 0 |
| main benchmark, trig | 50 | 0 | 0.700 | 0 |
| main benchmark, assembly | 50 | 33 | 0.880 | 0 |
| reworded | 60 | 0 | 0.117 | 0 |

The assembly prompts are long specs from three generator templates, and their shared text dominates the measure: the closest pair differs in only 7 spans, all of them numbers. The numbers differ and no gold answer appears in two splits, but a model that has learned the template has learned most of an assembly prompt. So the low-overlap evidence in this write-up is the reworded set and the stack-up and trig tiers of the main benchmark, and section 2 reports those two tiers on their own.

`--split val` scores a separate set of 150 problems from the same generator that was never used in training. Its assembly tier has the same template overlap (26 of 50 above 0.8). I did not score it for this model.

## Results

### 1. The calculator is what makes the trained model right

This is the cleanest comparison in the project: one model, one set of weights, and only the calculator differs.

| trained model, reworded problems (1 seed) | calculator off | calculator on |
|---|---|---|
| correct | 13/60 (22%) | **51/60 (85%)** |
| stack-up | 13/30 | **23/30** |
| trig | 0/30 | **28/30** |
| tokens per correct answer | 960 | **245** |
| finished within 30,000 tokens | 60/60 | 60/60 |

38 problems are solved only with the calculator on. None is solved only with it off.

![Correct answers on 60 reworded problems, four arms](../figures/fig2_correct_answers.png)

| trained model, main benchmark (3 seeds) | calculator off | calculator on |
|---|---|---|
| correct | 55.8% | **99.3%** |
| stack-up | 69% | **100%** |
| trig | 0% | **100%** |
| assembly | 98% | 98% |
| tokens per correct answer | 739 | **415** |
| finished within 30,000 tokens | 450/450 | 450/450 |

The result is the same on every seed: 99.3% on each of the three with the calculator on, and 56.0%, 55.3% and 56.0% with it off.

With the calculator off, the trained model gets no trig problem right. It still thinks briefly and still writes `expression =`, but the number after the `=` is now its own, and on a chain of sines and cosines that is not enough. Training moved the arithmetic out of the model's thinking. The calculator is what does it now.

Assembly is the exception: 98% with or without the calculator. Those problems are about placing parts by rule, and training alone solves them.

### 2. The trained model with the calculator beats the untrained model and thinks far shorter

On the reworded problems the trained model with the calculator solves 51 of 60. The untrained model solves 38 without the calculator and 30 with it.

| reworded problems (1 seed) | correct | stack-up | trig | tokens per correct answer | finished within 30,000 tokens | repeats suppressed |
|---|---|---|---|---|---|---|
| base, calculator off | 38/60 (63%) | 22/30 | 16/30 | 8,347 | 56/60 | – |
| base, calculator on | 30/60 (50%) | 23/30 | 7/30 | 21,633 | 43/60 | 11,709 |
| trained, calculator off | 13/60 (22%) | 13/30 | 0/30 | 960 | 60/60 | – |
| trained, calculator on | **51/60 (85%)** | 23/30 | **28/30** | **245** | 60/60 | 0 |

I compare against the base model with the calculator off. That is the model as it ships, and it is the stronger of the two untrained arms. Paired on the same 60 problems:

* **Accuracy.** 21 problems are solved only by the trained model and 8 only by the base model (two-sided sign test, p ≈ 0.02).
* **Tokens.** On the 30 problems both solve, the base model writes 100,610 tokens and the trained model 5,948, about 17 times fewer.
* **Where the gain is.** It comes from trig: 28 of 30 against 16 of 30. Stack-up is level, 23 against 22.
* **Against the base model with the calculator.** Here only the training differs, and the gap is wider: 29 problems are solved only by the trained model and 8 only by the base model (p < 0.001). On the 22 problems both solve, the trained model writes 3,983 tokens against 91,679, about 23 times fewer.

![Tokens on the 30 problems both models solve](../figures/fig3_tokens_shared.png)


Varied training wording is what made this transfer. An earlier SFT run on uniformly worded data scored 17 of 30 on a 30-problem version of this set; with the seven phrasings in the training data the score rose to 24 of 30 (both runs predate the angle fix).

**Main benchmark.** The gap is larger on the held-out problems from the generator, but most of it is template fit on the assembly tier, as the caveat below the table explains:

| main benchmark (3 seeds) | correct | stack-up | trig | assembly | tokens per correct answer | finished within 30,000 tokens | repeats suppressed |
|---|---|---|---|---|---|---|---|
| base, calculator off | 52.2% | 82% | 69% | 5% | 9,723 | 422/450 | – |
| base, calculator on | 49.6% | 86% | 58% | 5% | 14,882 | 384/450 | 34,459 |
| trained, calculator off | 55.8% | 69% | 0% | 98% | 739 | 450/450 | – |
| trained, calculator on | **99.3%** | **100%** | **100%** | **98%** | **415** | 450/450 | 0 |

Per seed, the base model scores 54.7%, 51.3% and 50.7% with the calculator off and 49.3%, 50.7% and 48.7% with it on.

This table needs one caveat when comparing base and trained. Training and test problems come from the same generator. The test problems are new, but they follow the same templates, and 33 of the 50 assembly test prompts are near-duplicates of a training prompt (see Evaluation). The assembly tier, 5% untrained against 98% trained, is therefore mostly template fit. The trained model also scores 98% there with or without the calculator, so that tier is solved by training, not by the calculator. It makes up most of the gap in the table.

The same benchmark without the assembly tier, on the 100 stack-up and trig problems, where no test prompt is a near-duplicate:

| stack-up and trig only (3 seeds) | correct | tokens per correct answer |
|---|---|---|
| base, calculator off | 75.7% | 6,901 |
| base, calculator on | 72.0% | 10,912 |
| trained, calculator off | 34.7% | 491 |
| trained, calculator on | **100.0%** | **170** |

On these two tiers the trained model with the calculator is still ahead: 100.0% against 72.0% for the base model with the same calculator and 75.7% without it. The reworded set above remains the fairer test of the base-against-trained gap, because its wording is new as well.

![Tokens per correct answer, four arms, both test sets](../figures/fig4_tokens_per_correct.png)

**General maths.** Fine-tuning cost nothing measurable on GSM8K (500 test problems, 1 seed):

| GSM8K | correct | tokens per answer, mean (median) | repeats suppressed |
|---|---|---|---|
| base, calculator off | 435/500 (87.0%) | 305 (130) | – |
| base, calculator on | 435/500 (87.0%) | 188 (132) | 38 |
| trained, calculator off | 420/500 (84.0%) | 79 (73) | – |
| trained, calculator on | 434/500 (86.8%) | 79 (74) | 0 |

Problem by problem, the trained model with the calculator and the untrained model without it each solve problems the other misses, 42 against 43 (sign test, p = 1). Without the calculator the trained model is slightly lower, 42 against 57 (p ≈ 0.16, not significant). The base model's mean token counts are driven by a few runaway answers (two runs without the calculator hit the 30,000-token limit); its medians are level. The trained model answers in about 75 tokens either way. An earlier run on 100 problems gave 87, 86, 87 and 88.

### 3. The calculator alone does not help. The training does.

Give the untrained model the same calculator and it gets no better. On both geometry tests it scores lower and spends more tokens. On GSM8K, where there is little to calculate, it is level.

* **Reworded problems.** 30 of 60 with the calculator against 38 without. Trig falls from 16 to 7 of 30. Stack-up is level, 23 against 22. Tokens per correct answer rise from 8,347 to 21,633, and the runs that finish fall from 56 to 43 of 60.
* **Main benchmark.** Accuracy is 49.6% with the calculator against 52.2% without, and lower on each of the three seeds. Stack-up improves, from 82% to 86%. Trig drops, from 69% to 58%. Tokens per correct answer rise from 9,723 to 14,882, and the runs that finish fall from 422 to 384 of 450.

The cost is the firm part of this result. The lower accuracy is a tendency, not a proven loss: on the reworded set, 14 problems are solved only without the calculator and 6 only with it (sign test, p ≈ 0.12). What no test shows is a gain.

The reason is distrust. In the calibration run before any training (base model, 10 problems per tier, before the repeat guard and before the angle fix), the calculator made the model loop. It wrote a line such as `Let me compute cos(6.04°) = 0.9944487...`, received the correct result, and then wrote the same line again, hundreds of times. One answer called the calculator 1,250 times. That line is a single cosine, which the angle fix does not change.

The repeat guard exists because of this. With the guard on, it still suppressed 34,459 repeats in the base model's 450 main-benchmark runs and 11,709 in its 60 reworded runs. The guard stops the calculator, not the model: 16 of the base model's 30 reworded trig runs with the calculator end at the 30,000-token limit, against 4 without it. In all of the trained model's runs the guard suppressed none.

![The untrained model repeating a calculator line](../figures/fig5_loop.png)


The same doubt appears when the calculator is compiled into the weights. Tanmay Sah's "A CPU Inside an LLM" ([arXiv:2611.26450](https://arxiv.org/abs/2611.26450), code at [github.com/tradertanmay/circuit-grafting](https://github.com/tradertanmay/circuit-grafting)) documents it in `docs/KNOWN_BEHAVIOR.md`: after `100420 - 897635 =` the model continues `-797215? Wait compute: 1,420,`. The result was correct and the model questioned it anyway. His work makes the circuit part of the model. This project trains the model to trust the result. The two are complementary.

## How to reproduce

Everything runs in the public Halo image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on one GPU. The code is in `projects/inline_calc/` of [github.com/johndo31/halo, branch ft-hf](https://github.com/johndo31/halo/tree/ft-hf).

**Score a model (one command):**

```bash
python projects/inline_calc/eval_inline_calc.py --model <MODEL> --calc on --batch-size 32
```

`<MODEL>` is a Hub ID or a merged local checkpoint: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` for the base model, `Johndo3/inline-calc-mimo-9b-sft` for the trained one. The command runs the 150 held-out problems over seeds 0, 1 and 2 with up to 30,000 new tokens. The test problems are generated in-process, so no data file is read. `--calc off` gives the calculator-off arm. `--batch-size 32` fits the RTX PRO 6000 (96 GB) at the 30,000-token budget; this is also the code default. Runtime on one RTX PRO 6000, measured on Modal: about 2 minutes per seed and calculator setting for the trained model, and about 40 to 70 minutes for the untrained model, whose answers run up to 30,000 tokens.

**The two out-of-distribution sets:**

```bash
python projects/inline_calc/eval_inline_calc.py --model <MODEL> --calc on --test-set rephrased --ood-limit 30 --seed 0
python projects/inline_calc/eval_inline_calc.py --model <MODEL> --calc on --test-set gsm8k --ood-limit 500 --seed 0
```

**The whole pipeline on Modal:**

```bash
modal deploy projects/inline_calc/run_modal.py        # once, and after every code change

python projects/inline_calc/run_modal.py launch --stage data --hf-user <HF_USER>   # generate the 1,200 problems, publish the SFT rows
python projects/inline_calc/run_modal.py launch --stage sft                        # Halo LoRA SFT, then merge
python projects/inline_calc/run_modal.py launch --stage eval --model-tag sft --eval-base-seeds 3    # main benchmark, four arms, three seeds each
python projects/inline_calc/run_modal.py launch --stage ood --model-tag sft --ood-base --ood-per-tier 30 --ood-gsm8k-n 500
```

The SFT config reads the training rows from the Hub dataset [Johndo3/inline-calc-sft](https://huggingface.co/datasets/Johndo3/inline-calc-sft). Each `launch` prints a call ID and returns. The run continues on Modal, finished steps are skipped on a rerun, and `python projects/inline_calc/run_modal.py status <call-id>` shows progress.

**The training steps without Modal, inside the Halo image:**

```bash
python projects/inline_calc/generate_dataset.py --out data/inline_calc
python scripts/training/sft.py projects/inline_calc/sft_mimo_9b.yaml
python scripts/after_training/merge_peft_adapters.py --adapter_dir <lora>/checkpoint-<step> --output_dir <merged>
```

**The calibration loop.** The repeat guard is now on by default. This reproduces the unguarded run on the base model:

```bash
python projects/inline_calc/eval_inline_calc.py --model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --calc on --limit 10 --seed 0 --no-calc-repeat-guard
```

CPU tests for the benchmark, the verifier, the calculator, the phrasing split and the loss mask are in the same folder (`test_*.py`).

## Third-party materials

| material | version | use | licence |
|---|---|---|---|
| [Halo](https://github.com/whitecircle/halo) by White Circle, `competition` branch | commit `2ffbfc15`; image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (transformers 5.24.1) | SFT, LoRA merge; offline GRPO trainer extended with the loss mask | Halo License |
| `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` | snapshot `4ebd5043501b335f24e4968767f3995ab43e60a4` | base model | MIT |
| `Qwen/Qwen3.5-9B` | not loaded directly | the model MiMo-V2.6-Distill-Qwen-9B is built on | Apache-2.0 |
| GSM8K (`openai/gsm8k`) | config `main`, snapshot `740312add88f781978c0658806c59bc2815b9866` | evaluation only, 500 test problems | MIT |

The code does not pin a revision of the base model or of GSM8K. The hashes are the snapshots used (Hugging Face cache of the runs).

There is no third-party training data. All training and benchmark problems are generated by the code in `projects/inline_calc/`. The trained model is released under MIT, the licence of its base model.

Own earlier work this builds on: experiments 04, 07 and 09 in [github.com/johndo31/model-surgery](https://github.com/johndo31/model-surgery). Related work cited above, not reused: Tanmay Sah, "A CPU Inside an LLM" ([arXiv:2611.26450](https://arxiv.org/abs/2611.26450)).

## Platforms used

**Modal.** All GPU work for this track ran on Modal, on one RTX PRO 6000 at $3.39 per hour: the calibration runs, the SFT run and merge, and every evaluation in this write-up. The GPU spend for this track was about $45, all paid from Modal credits. Across my three tracks, the RTX PRO 6000 ran SFT and evaluation for MiMo and Gemma, and a B200 ran the gpt-oss-20b SFT.

### Why Modal

* **Nothing to keep alive.** Each pipeline step (data, SFT, each evaluation arm) is a detached Modal function call: an orchestrator on CPU spawns the GPU workers. Runs continue while my laptop sleeps, and idle time costs nothing.
* **Safe to relaunch.** Results and DONE markers live on a Modal Volume. Each marker carries a config fingerprint, so a relaunch skips finished work and refuses a changed config. A lock per step stops duplicate launches, a stall watchdog stops hung steps, and outdated results are archived, never deleted.
* **Parallel across models.** Each model has its own deployed app, so deploying one never changes another's running steps. At 19:17 on 2026-12-04, 7 GPU containers and 5 CPU orchestrators ran at once across two apps: three on-policy rollout workers, replay generation and base seeds for gpt-oss, and two Gemma evaluation runs.

My earlier experiments ran on a rented single-GPU machine that needed setup, watching and a manual stop; on Modal the same pipeline scaled to three models and parallel steps with no machine to manage.

A short video shows the pipeline running on Modal: [modal-halo-video.mp4](https://huggingface.co/spaces/Johndo3/inline-calc-mimo-writeup/resolve/main/modal-halo-video.mp4).

## Limits

* **The calculator is code at inference time.** It is not in the weights. Running the trained model as intended needs the custom generation loop in this repository, or a plugin in other runtimes. The trained model depends on it, as section 1 shows.
* **Seeds.** The main benchmark has three seeds for all four arms. The reworded set and GSM8K have one.
* **Same-generator benchmark with near-duplicate assembly prompts.** The main benchmark shares its generator with the training data, and 33 of its 50 assembly prompts are near-duplicates of training prompts (word-trigram Jaccard above 0.8, no exact duplicate; see Evaluation). The assembly gain is mostly template fit, and it is most of the base-against-trained gap on that benchmark. The low-overlap evidence is the stack-up and trig tiers (no prompt above 0.8; 100.0% against 72.0%, section 2) and the reworded set, which has 60 problems.
* **RL not yet run.** The loss mask for offline GRPO is implemented and its mask builder is unit-tested. The trainer path has no test yet, and no RL round has run. The submitted model is SFT only.
* **Evaluator and library version.** The continuous-batching evaluator is verified on transformers 5.24.1, the version in the Halo image.
* **Scope.** One model, synthetic engineering geometry. I did not measure a calculator called as a tool on this benchmark.

## What comes next

* **RL with the loss mask.** One offline GRPO round on the model's own rollouts, rewarded for correct answers and concise thinking, with calculator-written tokens masked out of the loss.
* **A vLLM plugin.** So the calculator runs inside a standard inference server and not only in my generation loop.
* **More seeds** for the two out-of-distribution sets.
