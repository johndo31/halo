# Inline calc: an exact calculator inside the model's thinking

Goal: fewer thinking tokens per correct answer on engineering arithmetic, at equal or better accuracy, for a
reasoning model post-trained with Halo.

This branch (`ft-gpt-oss`) is the entry for track `ft-gpt-oss`: base model `openai/gpt-oss-20b` (`--model-family
gpt-oss`), model tag `rft`, published as `Johndo3/inline-calc-gptoss-20b-rft`. Manifest:
`competition/submission.yaml`; write-up: `writeup/WRITEUP_GPTOSS.md`. The result of this entry is negative: `rft`
is level with the untrained model, not better. The pipeline was built on `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`
(the entry of branch `ft-hf`), which stays the default model family, so the sections up to "Running on Modal" use
MiMo in their examples; "Other models" and "On-policy rejection-sampled SFT (rft, gpt-oss)" cover this branch's
model.

## What the "graft" is

It is not a set of weights. It is `calc_coprocessor.py`, a safe Python AST calculator (arithmetic, trig in
degrees and radians, `sqrt`, `aabb_gap`, `rot_extent`; no names, no attribute access, size limits). During
generation, every time the model's text ends in `=` right after an expression the calculator can evaluate, the
result is injected as the next tokens:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" was injected, not sampled
```

Where it fires (`graft_common.calc_zone_allows`, the same rule for every calculator-on arm and for rollouts):
inside the thinking and in the visible text after `</think>` (the base model often writes `<think></think>` and
calculates in the visible answer), but never inside `<answer>...</answer>` or after an answer tag was opened,
never inside a code fence or inline code, and never inside an unclosed `{...}` of the current paragraph (JSON).

Result format: integers exact; an exact decimal with at most 10 significant digits exact (`35.76`,
`5453.8225`); anything else rounded to 7 significant digits but at least 3 decimal places, fixed-point, no
trailing zeros (`4286.037`, `0.8047902`). The first smoke run injected `4286.361436984312`, which the model then
re-derived by hand until it ran out of tokens. The rounding error (at most 5e-4) is far inside the verifier's
0.01 mm / 0.05 deg tolerances, and the SFT traces are built from the same calculator output, so training data
and inference look alike.

Degree signs (`calc_coprocessor.CALC_SEMANTICS = "deg-angles-v2"`): a postfix `°` (also `º`, `^\circ`,
`^{\circ}`) makes an angle, carried in degrees. `sin`/`cos`/`tan` of an angle evaluate like `sind`/`cosd`/`tand`;
angle ± angle, angle × number and angle ÷ number stay angles, and a result that is still an angle is injected in
degrees (`30.90° + 20.45° =` gives `51.35`); angle ÷ angle is a plain number. Ambiguous uses (angle ± plain number,
angle × angle, angles in powers or in other functions, a bare `30°`) are refused, so nothing is injected. The first
version converted `X°` to radians everywhere, so the base models' angle sums got radian results
(`30.90° + 20.45° =` injected `0.8962266`); expressions without a degree sign, including every expression in the SFT
traces, evaluate exactly as before.

The model is then fine-tuned with Halo (LoRA SFT) to write such expressions and to accept the injected results
instead of re-checking them. The submitted model of this branch is the gpt-oss-20b on-policy model: model family
`gpt-oss`, model tag `rft`, merged checkpoint `inline_calc/checkpoints/gptoss-rft-merged` on the Modal Volume,
published as `Johndo3/inline-calc-gptoss-20b-rft` (see "On-policy rejection-sampled SFT (rft, gpt-oss)"). The MiMo
model (tag `sft`, `Johndo3/inline-calc-mimo-9b-sft`) is the entry of branch `ft-hf`. An offline GRPO round (with
calculator tokens masked out of the loss) is implemented for MiMo but has not been run; it is not used in this
entry.

## Pipeline

| Step | Command (repository root, Halo image) | Output |
| --- | --- | --- |
| 1. Data | `python projects/inline_calc/generate_dataset.py --out data/inline_calc` | `train/val/test.jsonl`, `sft_train.jsonl`, `sft_val.jsonl` |
| 2. Publish data | upload `sft_train.jsonl` as `data/train.jsonl` of `Johndo3/inline-calc-sft` (`run_modal.py --stage data --hf-user ...`) | public HF dataset |
| 3. SFT | `python scripts/training/sft.py projects/inline_calc/sft_mimo_9b.yaml` | LoRA adapter |
| 4. Merge | `python scripts/after_training/merge_peft_adapters.py --adapter_dir <lora>/checkpoint-<step> --output_dir <merged>` | full checkpoint |
| 5. Rollouts (optional RL) | `python projects/inline_calc/eval_inline_calc.py --model <merged> --calc on --split train --per-tier 150 --num-generations 8 --max-new-tokens 8192 --dump-offline-grpo offline_grpo_r1.jsonl` | scored GRPO rows + `offline_grpo_r1.injected.jsonl` |
| 6. GRPO (optional RL) | `python scripts/training/grpo/offline.py projects/inline_calc/grpo_mimo_9b.yaml --model_name_or_path=<merged> --output_dir=<lora>` | LoRA adapter |
| 7. Merge (optional RL) | as step 4 | full checkpoint (`grpo-r1`) |
| 8. Eval | see below | JSON summary |

`run_modal.py` runs all of this on one Modal RTX PRO 6000 (stages below; `INLINE_CALC_GPU=<type>` picks another
GPU type and adds a GPU tag to the smoke file names); see [Running on Modal](#running-on-modal) for resuming and
monitoring. The SFT run takes 216 optimizer steps, about 15 minutes. Optional RL: round N > 1 of GRPO starts from
round N-1's merged model and trains on its own `offline_grpo_r<N>.jsonl` (the launcher writes a per-round copy of
the config, because Halo does not take `dataset` on the command line).

The SFT config reads the public dataset `Johndo3/inline-calc-sft`; the GRPO config reads `Johndo3/inline-calc-grpo-r1`,
which exists only after an RL round.

### Data format

Each SFT row is a chat with the reasoning in `reasoning_content` and only the answer in `content`:

```json
{"messages": [{"role": "user", "content": "..."},
              {"role": "assistant", "reasoning_content": "\n... = 112.5 mm.\n", "content": "\n<answer>112.5</answer>"}]}
```

The model's chat template renders an assistant turn as `<|im_start|>assistant\n<think>` + reasoning_content +
`</think>` + content, and Halo passes message dicts to the template unchanged, so this yields exactly one think
block. (Putting `<think>...</think>` inside `content` would render `<think></think><think>...` and teach the
model to close its thinking at once, so the calculator would never fire.) Offline GRPO rows use the same
assistant message shape. `test_chat_template.py` checks both against the downloaded template.

### Varied training wording (`train_phrasing.py`)

The first SFT run on the generator's fixed sentence templates learned the wording along with the maths: 45/45 on
the in-distribution test with the calculator, but only 17/30 with and 6/30 without it on the `rephrased` OOD set,
where the base model gets 22/30 (GSM8K was unaffected). So the user prompt of every train and val SFT row is now
re-rendered per problem (deterministic in the problem id) by one of several training-only renderers: a
colleague's request in conversational prose, a numbered data list with a task line, one prose paragraph, the
givens as sentences in shuffled order, a terse engineering note, or the question placed mid-text, each with
synonym variants of the subject and of the asked quantity (end play / axial float, web / ligament, offset,
headroom, pitch circle, ...). Every number, unit, the exact quantity asked and the answer-tag instruction are
kept; about 30% of rows keep the original geo_bench wording, so in-distribution behaviour is retained. All
numeric subtypes are covered (long chains from `verifier_meta` inputs, short ones from the signature); assembly
prompts keep their part definitions verbatim and vary only the framing. Only the prompt changes: the reasoning
traces, calculator expressions and verifier metadata stay as they are, the benchmark split files keep the
geo_bench prompts, and the test split is never re-worded (`geo_bench.py` is unchanged, so `bench_sha` and earlier
eval results stay valid). GRPO rollouts on the train split use the same renderers (`eval_inline_calc.py
--train-phrasing`). The four `ood_eval.py` layouts (question-first spec sheet, markdown table, reversed data
list, one-line memo) are held out from training: `test_train_phrasing.py` asserts that no training rendering
shares an 8-word span (numbers, unit words and the answer instruction aside) with any OOD rendering of the same
problem, and that every rendering keeps all input values. The data and rollout steps in `run_modal.py`
fingerprint `train_phrasing.py` (`phrasing_sha`), so a wording change reruns them.

### Benchmark

`geo_bench.py` generates three tiers procedurally (no external data): `stackup` (dimension and tolerance
stack-ups, ±0.01 mm), `trig3d` (2D/3D trigonometry and planar kinematics, ±0.02 mm / ±0.05°) and `assembly`
(parametric clash-free AABB assemblies checked at three slider settings). Assembly problems vary in
arrangement axis, part count (4 to 9 parts) and fixed design constants; the gold answer is the split key, so no
gold appears in two splits. Only the single `<answer>...</answer>` after the thinking is graded, with no
fallback to numbers elsewhere in the text. The assembly prompt states one format (the JSON directly between
answer tags, no code fence). Because the base model habitually ends with a fenced JSON block, the assembly
verifier also accepts, only when no answer tag appears after the thinking, exactly one ```` ```json ```` fence
that is the last thing in the response. A second fence, an unlabelled or other-language fence, text after it,
or a fence only inside the thinking fails; JSON elsewhere is never graded. Both arms use the same verifier.

**Long chains (harder stack-up and trig tiers).** A first smoke run of the base model (5 problems per tier,
calculator off) solved every stack-up problem, failed trig problems through reasoning shortcuts rather than
arithmetic, and made almost no arithmetic errors on the short single-formula problems, so the calculator had
little to fix. Real CAD work goes wrong in long chains of intermediate results, so about 70% of each numeric
tier is now long multi-step chains of realistic 2-decimal millimetre dimensions and angles (not artificially
ugly numbers): `axial_stack` (6 to 12 shaft parts, some repeated, nominal, worst-case or RSS end play),
`chain_dimension` (6 to 12 toleranced chain dimensions: distances, worst-case limits, edge distance, web) and
`hole_groups` (two hole groups located from opposite rail ends) in `stackup`; `rotated_part_clearance`
(rotated extents, then wall clearances or the gap between two parts), `bolt_circle_chain` (hole positions,
then a ligament or edge material), `planar_linkage` (2 or 3 links from an offset base, intermediate joints,
then a distance or clearance) and `rotated_3d_distance` (a point rotated about a vertical or hinge axis, then a
3D sphere clearance) in `trig3d`. The older single-formula subtypes stay in the mix at lower weight; the
assembly tier is unchanged. Gold answers are float64 from the prompt's values; the tests check that a chain
that reuses the calculator's rounded (7 significant digit) intermediates stays far inside tolerance for every
subtype, and that every generated SFT trace passes the verifier. The target difficulty (about 30 to 60%
base-model accuracy on `stackup` and `trig3d` with the calculator off, with most answers finished) is a
guess until measured: calibrate it on the base model with the calculator off before any training, and fix the
mix before any trained-model result is seen. In `run_modal.py` the data step fingerprints `geo_bench.py` and
`generate_dataset.py`, and the eval and rollout steps `geo_bench.py`, so outputs from an older benchmark are
refused (`--force` redoes them) instead of being skipped as done.

### Reward (`calc_reward.py`)

Verifier reward in [0, 1] (credit only for a well-formed answer: the answer tag, or for assembly the single
trailing ```` ```json ```` fence), plus up to +0.10 for concise thinking (full
up to 900 thinking characters, linear to 0 at 8000) only when the answer passes, there is exactly one
non-empty think block, and nothing but `<answer>...</answer>` appears after `</think>`, minus 0.08 per recheck
phrase ("wait", "double-check", ...) after the first `=` inside `<think>` or anywhere in non-answer text
outside `<think>` (at most 3).

## Evaluation: four arms

One command scores one model under one calculator setting over three seeds:

```bash
python projects/inline_calc/eval_inline_calc.py --model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --calc off   # base, calc off
python projects/inline_calc/eval_inline_calc.py --model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --calc on    # base, calc on
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-sft --calc off   # trained, calc off
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-sft --calc on    # trained, calc on
```

This branch's model takes `--model-family gpt-oss` (the manifest's `eval_command`; batch size 16 is the default
for the family):

```bash
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model openai/gpt-oss-20b --calc on --batch-size 16                    # untrained, calc on
python projects/inline_calc/eval_inline_calc.py --model-family gpt-oss --model Johndo3/inline-calc-gptoss-20b-rft --calc on --batch-size 16    # trained, calc on
```

- The test split (150 problems, 50 per tier) is generated in-process; no data file is read.
- Sampling: temperature 0.6, top_p 0.95, top_k 20 (Qwen's thinking settings), seeds 0 1 2 (`--seed N` runs one).
- Budget: `--max-new-tokens 30000` (near the full context, so no cap decides the score). The report includes `hit_limit_rate`, so a cap that decides scores is visible.
- Reported per seed and as mean/std: `accuracy`, `answer_format_ok_rate`, `finished_rate`, `hit_limit_rate`,
  `mean_think_tokens`, `tokens_per_correct` (all generated tokens / correct answers), `sampled_tokens_per_correct`
  (without injected tokens), `recheck_rate`, `calc_fires`, `calc_fires_per_problem` and
  `calc_suppressed_repeats`, plus per-tier numbers.
- Repeat guard (calc on, evaluation and rollouts alike): the calculator answers one whitespace-normalized expression
  at most twice per answer (`--calc-repeat-limit N`), then lets the model's own tokens through. It stops loops where
  the model rewrites the same line after every injected result until the budget. `--no-calc-repeat-guard` turns it
  off for an ablation.
- The trained model must be a merged full checkpoint; the evaluator loads multimodal Qwen3.5 checkpoints with
  `AutoModelForImageTextToText` (as Halo does) and fails if text weights are missing.
- The same tokenizer and chat template (the base model's) are used for every arm.
- `--limit N` keeps N problems per tier for a smoke run.
- Generation uses continuous batching (`continuous_batching.py`): up to `--batch-size` sequences decode together;
  a sequence leaves the batch the step it ends (EOS or budget), its row is scored and saved at once, and queued
  problems are prefilled into the freed slots (once a quarter of the slots are free), each one alone and unpadded,
  then merged into the running cache (only attention keys/values are left-padded, as masked columns; the
  linear-attention states never see a pad token). Problems run seed by seed,
  longest-expected tier first (assembly, trig3d, stackup), then longer prompts, so the tail of a run is short.
  Each sequence samples from its own generator seeded by (seed, problem id[, generation]), so its output does not
  depend on which problems share its batch, except through bf16 numerics of the batched forward pass. Results are
  therefore not token-identical to the earlier static-batch runs, whose seeds were per batch.
- `--out-preds` rows are appended and fsynced as each problem finishes, with a `<file>.config.json` sidecar
  holding the config fingerprint (model, calculator arm, split, problem-set digest, sampling, budget, protocol
  version). A rerun with the same config skips the (seed, problem) pairs already saved and rebuilds the summary
  JSON from the file; a different config is refused (`--restart` archives the old files as `*.stale-<time>`).
  Each problem's seed is fixed by (seed, problem id), so a resumed run samples as an uninterrupted one would.
  `--dump-offline-grpo` resumes the same way, per prompt group (`<out>.progress.jsonl` is the source of truth).

The headline comparison is the same trained model with the calculator off vs on (same weights, only the
calculator differs); then trained vs base, both with the calculator on and against the base model as it ships
(calculator off). The base model with the calculator on shows that the calculator alone does not help.

The predictions JSONL also records the injected strings (`injected_text`) per problem.

GPU: RTX PRO 6000 (96 GB, $3.39/h on Modal; `hardware: RTX 6000 PRO` in `competition/submission.yaml`).
Continuous batching runs 32 slots on it (table `BATCH_SIZE` in `run_modal.py`, override with `--batch-size`); the
KV cache costs about 1 GB per sequence at 30k tokens, so batch 32 needs about 50 GB with the weights. The final
eval of MiMo ran three seeds for all four arms: about 1.5 minutes per seed for the trained model, and for the
base model about 60 to 70 minutes per seed with the calculator and about 40 to 50 without it; the base model
thinks long, the trained model in a few hundred tokens. Smoke results and markers carry the GPU type in their names
(`smoke_n2_rtxpro6000_base_on`).

### Reported numbers: exact commands

```bash
F=gpt-oss   # this branch's model; main benchmark, 4 arms, 3 seeds each, then rephrased 60 and GSM8K 500
python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag rft --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag rft --ood-base --ood-per-tier 30 --ood-gsm8k-n 500
```

For MiMo (branch `ft-hf`) the same two commands run without `--model-family` and with `--model-tag sft`.

`--stage eval` runs one step per (model, seed), both calculator arms: the trained model over seeds 0, 1, 2 and
the base model over `--eval-base-seeds` seeds (1 to 3, default 3), into `evals/final_s<seed>_<tag>_<calc>.json`.
Adding base seeds later (`--eval-base-seeds 3`) runs only the missing steps.

## Out-of-distribution sets (`ood_eval.py`)

Training and test problems come from the same generator, so a gain on the test split can partly be template
learning. Two extra test sets check that, with the same verifier rules (only the single `<answer>` after the last
`</think>` is graded) and the same metrics:

- **`rephrased`**: the first long-chain `stackup` and `trig3d` test-split problems (default 15 per tier; the
  short single-formula subtypes and the assembly tier are not rephrased), with their numbers, gold answers and
  verifier metadata unchanged, re-rendered in wording and layouts the training generator never produces: a
  question-first spec sheet, a markdown table with units stated once, a requirement-first data list in reverse
  order, and a one-line design memo, chosen per problem from its id. Only the answer-tag instruction is kept
  verbatim. The tests check that no 8-word span (numbers and unit words aside) is shared with the problem's
  original prompt, that every number of the original survives, that the source problems are test-split only and
  disjoint from the training problems, and that every gold passes the verifier.
- **`gsm8k`**: a fixed subset (default 100) of the GSM8K test split (`openai/gsm8k`, config `main`, MIT licence),
  loaded from the Hugging Face Hub at eval time (cached under `HF_HOME`; no token needed): the first N rows after
  a fixed-seed shuffle. Prompt: the question plus the benchmark's answer-tag instruction. Gold: the integer after
  `####`. Graded by exact numeric match (tolerance 1e-6; `72`, `72.0`, `$72`, `3,600` and `\boxed{72}` pass,
  `72 clips` does not). The source and licence are recorded in the eval JSON under `test_set`.

What they test: `rephrased` asks whether the calculator habit (and the accuracy, tokens per correct answer and
suppressed repeats) carries over to the same tasks in unfamiliar wording; `gsm8k` asks whether the calculator
transfers to plain word-problem arithmetic, and that fine-tuning did not cost general math accuracy.

```bash
python projects/inline_calc/eval_inline_calc.py --model <merged> --calc on --test-set rephrased --ood-limit 15 --seed 0
python projects/inline_calc/eval_inline_calc.py --model <merged> --calc on --test-set gsm8k --ood-limit 100 --seed 0
python projects/inline_calc/run_modal.py launch --stage ood --model-tag sft --ood-base --ood-per-tier 30   # both arms, base too
python projects/inline_calc/run_modal.py launch --stage eval --model-tag sft --eval-ood   # final eval + OOD sets
```

`--ood-limit` (in `eval_inline_calc.py`) sizes one OOD set: rephrased problems per tier or GSM8K problems.
`--stage ood` runs both calculator arms on both sets for `--model-tag` (and the base model with `--ood-base`),
seed 0, 30k budget, into `evals/ood_rephrased_n<N>_<tag>_<calc>.json` and `evals/ood_gsm8k_n<N>_<tag>_<calc>.json`
(`--ood-per-tier`, default 15, so 30 gives 60 problems; `--ood-gsm8k-n`, default 100). `--stage eval --eval-ood` appends the same steps (same keys, so finished
ones are skipped) for the base model and `--model-tag` after the main eval. Their run configs and step markers
carry the test set name, the `ood_eval.py` digest and the eval protocol, so results of a changed renderer or loader
are refused instead of mixed; geo runs keep their configs unchanged.

## Running on Modal

The chain runs in a small remote orchestrator. For unattended runs, deploy the app once and spawn the
orchestrator on it: the launcher prints a call ID and exits at once, and the orchestrator and every GPU call it
makes run on Modal independently of this machine (sleep, disconnect and exit do not matter). Run from the
repository root, with the Python that has `modal` installed:

```bash
modal deploy projects/inline_calc/run_modal.py                                  # once, and after every code change
python projects/inline_calc/run_modal.py launch --stage gpucheck                # first: batching parity on the GPU
python projects/inline_calc/run_modal.py launch --stage smoke                   # 2 problems/tier, base, calc off+on
python projects/inline_calc/run_modal.py launch --stage calib --calib-per-tier 10
python projects/inline_calc/run_modal.py launch --stage data --hf-user Johndo3  # generate, publish the SFT rows
python projects/inline_calc/run_modal.py launch --stage sft-trial               # after data: 50 SFT steps + mini eval
python projects/inline_calc/run_modal.py launch --stage sft                     # 216 steps (~15 min), then merge
python projects/inline_calc/run_modal.py launch --stage quickeval --model-tag sft --quick-per-tier 15
python projects/inline_calc/run_modal.py launch --stage eval --model-tag sft --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --stage publish --model-tag sft --hf-user Johndo3
```

Stages:

| stage | what it does |
| --- | --- |
| `gpucheck` | continuous-batching parity against stock `generate` on the GPU (below) |
| `smoke` | base model, both arms, `--smoke-per-tier` problems per tier, 4k budget |
| `calib` | difficulty calibration on the base model before training: both arms, `--calib-per-tier` per tier, seed 0, 30k |
| `data` | generate the dataset; with `--hf-user`, upload the SFT rows |
| `sft-trial` | `--trial-steps` SFT steps (default 50), merge, a 2-per-tier eval of both arms |
| `sft` | full LoRA SFT, merge into `checkpoints/sft-merged` (model tag `sft`) |
| `quickeval` | a first look at `--model-tag`: both arms, `--quick-per-tier` per tier, seed 0, 30k |
| `eval` | final eval: `--model-tag` over 3 seeds, base over `--eval-base-seeds`; `--eval-ood` appends `ood` |
| `ood` | rephrased and GSM8K sets, both arms, for `--model-tag` (and base with `--ood-base`) |
| `publish` | upload `--model-tag`'s merged checkpoint as `<hf-user>/inline-calc-mimo-9b-<tag>` (other models below) |
| `grpo` | optional RL: rollouts, upload, offline GRPO round `--round-idx`, merge (`grpo-r<N>`) |
| `all` | data, base eval, SFT, GRPO round 1, eval of `grpo-r1` |

`--model-tag` defaults to `sft`. `launch` also takes `--force`, `--public`, `--stall-min`, `--commit-min`,
`--timeout-min`, `--batch-size` and `--hold-min`, and runs **the code of the last `modal deploy`**, so redeploy
after editing anything in this folder.

**GPU self-check (`--stage gpucheck`).** Run it before trusting calibration or evaluation, and again after
changing the generation code. One GPU step (45 min timeout, stall watchdog as usual) runs `gpu_selfcheck.py` on
the base model in bf16 with the evaluator's own loader and attention implementation, and saves its report to
`inline_calc/evals/gpucheck_<gpu>.json` (e.g. `gpucheck_rtxpro6000.json`); the step fails if the check fails.
It checks: the tiny-model unit test in the image; greedy decoding, calculator off, of 6 test problems (2 per tier)
with stock `model.generate` (batch 1) as reference against our continuous-batching backend with 6 slots and with
2 slots (evictions and refills); greedy with the calculator on, 1 slot vs 3 slots (stock generate has no
calculator); and a sampled run (eval settings, seed 0) of 3 problems, 1 slot vs 3 slots. Each problem has its own
token budget (fractions of 768), so rows end at different steps and refills merge into running caches.
In the report look at `passed`, `failures` and `warnings` first, then, per comparison, `per_problem[...]`
`first_divergence` (`identical` or the first differing token index) and `class`: `early_likely_bug` (before
16 tokens: positions, masks or cache merge), `within_64` (counts as early for the greedy calc-off comparisons, a
warning elsewhere) and `late_bf16_noise` (reported only: batched bf16 kernels differ slightly). An early
divergence fails only if the top-2 logit margin there is clear in both runs (or no margins were recorded); a near
tie in either run is a `bf16 tie` warning, since another batch composition can flip a tied argmax. Each
comparison's `aggregate` reports the mean (absolute) generated-length difference, problems where only one run
stopped by EOS and, if graded, correctness disagreements; it warns when these differ systematically, and fails
only together with a clear-margin early divergence.
`greedy_on.injections` gives calculator fires per problem and whether injected spans match before any divergence;
`env` and `perf` give GPU, torch/transformers versions, attention implementation, load time, tokens/s and peak
memory per run. A finished check is skipped until the code it exercises changes (its marker key carries that
fingerprint); `--force` reruns it.

```bash
python projects/inline_calc/run_modal.py launch --stage gpucheck                # ~15-20 min of GPU
modal volume get halo-runs inline_calc/evals/gpucheck_rtxpro6000.json -
python projects/inline_calc/run_modal.py launch --stage gpucheck --hold-min 20  # then test cancel / sleep
```

`--hold-min N` keeps the GPU step alive for N minutes after the checks (the checks are skipped if already done
for this code), printing `[hold] heartbeat ...` and writing `inline_calc/evals/gpucheck_<gpu>_hold.json` (beats,
last beat time, `completed`) every minute; its timeout grows by N. Use it to test `cancel`: the log should show
the GPU step call cancelled before the orchestrator, `status` should show no locks held afterwards, `modal app
list` no running GPU task, and the hold file should stop at a beat before `planned_end_unix` with
`completed: false`. To test unattended running, launch with a hold, put the Mac to sleep, and afterwards check that
the hold file's beats continued through the sleep and ended with `completed: true`.

**GPU type.** A deploy bakes `INLINE_CALC_GPU` into the functions, so each GPU type is its own app,
`halo-inline-calc-op-<gpu>` on this branch (default `halo-inline-calc-op-rtxpro6000`; temporary, see "On-policy rejection-sampled SFT"; the multi-model branch deploys `halo-inline-calc-mm-<gpu>`, the submitted MiMo pipeline on `ft-hf` `halo-inline-calc-<gpu>`). To use another GPU, deploy and launch with the
same variable: `INLINE_CALC_GPU=H100 modal deploy ...`, then `INLINE_CALC_GPU=H100 python ... launch ...`.
Launching a GPU type that is not deployed fails with a hint.

**One run per step.** At start the orchestrator locks every step of its plan (Modal Dict `halo-inline-calc-locks`,
shared by all GPU apps because they share the Volume) and refreshes the locks every minute. If another live call
holds any of them (heartbeat under 10 minutes old), the new orchestrator refuses before starting anything, so a
double launch never runs duplicate GPU work; wait for or cancel the first call. Each lock also records the id of
the GPU step call the orchestrator is waiting on. Locks are released when the orchestrator ends (also on failure or
cancel), after it has cancelled a step call that is still running. `cancel` cancels the recorded step call
(terminating its container), then the orchestrator, then any step call it started in between, and only then
releases the locks; a step call whose cancel request fails is reported and still ends at its own timeout. A lock
whose heartbeat is older than 10 minutes is stale and taken over, unless its recorded step call is still running.
A stage that overlaps a running one (for example `eval` during `all`) is refused too.

**Interactive (tied to this machine).** `modal run projects/inline_calc/run_modal.py --stage smoke ...` still works
with the same flags, but it is an ephemeral app bound to this session: if the Mac sleeps, disconnects or the
client exits, Modal cancels the orchestrator and then its GPU call, even with `--detach` (which keeps only the
last triggered function alive). Use it only for quick runs you watch.

**Resume.** Rerun the same command. Finished steps are skipped (each writes `markers/<step>.done.json` with its
config fingerprint), evaluation and rollouts continue from the saved rows, and SFT/GRPO continue from the
newest complete `checkpoint-N` (the launcher always passes `--resume_from_checkpoint=true`; the configs save
every 35 / 10 steps, keep 2 checkpoints, and save optimizer state for an exact resume). A step whose settings
changed since it started or finished is refused; `--force` discards that stage's outputs and redoes it (use it
with a single `--stage`, not with `all`). Eval and rollout steps (and `sft-trial`, which embeds its mini eval) also
fingerprint the eval protocol (`EVAL_PROTOCOL` in `eval_loop.py`) and, for calculator-on arms and rollouts, the
calculator repeat guard and the calculator semantics (`CALC_SEMANTICS` in `calc_coprocessor.py`), so a step
finished under an older protocol (e.g. v3 `calib`/`smoke` markers) or an older calculator is refused, not skipped
as done: rerun it with `--force`. Calculator-off arms never call the calculator and do not record its semantics:
the degree-sign fix (`deg-angles-v2`) left their configs, fingerprints and DONE markers unchanged and only
invalidated the calculator-on arms (and `sft-trial`, which embeds its on arm).

**Cost safety.** A child command with no output and no progress-file update for `--stall-min` minutes (default
15; generation prints a heartbeat every minute, training logs every few steps) is killed and its GPU function
fails at once. Each step has its own timeout (`TIMEOUT_MIN` in `run_modal.py`: smoke 45 min, eval 6 h per
model, SFT 4 h, rollouts 6 h, GRPO 4 h); `--timeout-min N` overrides it for every step of a run. A step that
times out resumes on the next run. The Volume is committed every `--commit-min` minutes (default 5) and after
each command, on top of Modal's own background commits. The workspace spend limit (Modal dashboard, Settings,
Usage and limits) is the final backstop: set it before a long run.

**Progress.**

```bash
python projects/inline_calc/run_modal.py status fc-XXXX   # running / finished / failed, plus held step locks
modal app list                                        # deployed halo-inline-calc-op-<gpu> and its running tasks
modal app logs halo-inline-calc-op-rtxpro6000 -f         # live log of all calls: [run]/[skip]/[done], progress, heartbeats
modal app logs halo-inline-calc-op-rtxpro6000 --function-call fc-XXXX   # the orchestrator's own log only
modal volume ls halo-runs inline_calc/markers         # finished (*.done.json) and started steps
modal volume ls halo-runs inline_calc/evals
modal volume get halo-runs inline_calc/evals/base_on.json -   # summary so far ("complete": false while running)
python projects/inline_calc/run_modal.py cancel fc-XXXX   # stop its GPU step call, then the chain, then free its locks; a rerun resumes
modal app stop halo-inline-calc-op-rtxpro6000            # stop everything in that app; undeploys it (deploy again to launch)
```

For a `modal run` session, use its `ap-...` ID from `modal app list` with `modal app logs` / `modal app stop`.

## Other models (gpt-oss-20b, Gemma 4)

The same pipeline runs on three more models. MiMo stays the default, and its prompts, sampling, stop tokens,
step keys, result files and fingerprints are unchanged. `test_multi_model_plan.py` and `test_eval_fingerprints.py`
check this against the values recorded before the change. Each model runs in its own chat format
(`model_formats.py`):

- gpt-oss uses harmony: the analysis channel holds the reasoning, the final channel the answer.
- Gemma 4 uses the thought channel inside the model turn.

The calculator trigger and the grader read a `<think>R</think>C` view mapped from those markers, so they fire and
grade exactly as for MiMo: only inside the reasoning, one `<answer>` after it.

| `--model-family` | base model | budget | batch (RTX PRO 6000) | sampling (T / top-p / top-k) | SFT GPU | SFT data | published as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mimo` (default) | XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B | 30k | 32 | 0.6 / 0.95 / 20 | RTX PRO 6000 | `<hf-user>/inline-calc-sft` | `inline-calc-mimo-9b-<tag>` |
| `gpt-oss` | openai/gpt-oss-20b | 30k | 16 | 1.0 / 1.0 / none | B200 | `<hf-user>/inline-calc-sft-gptoss` | `inline-calc-gptoss-20b-<tag>` |
| `gemma` | google/gemma-4-26B-A4B-it | 8k | 10 | 1.0 / 0.95 / 64 | RTX PRO 6000 | `<hf-user>/inline-calc-sft-gemma4` | `inline-calc-gemma4-26b-<tag>` |
| `gemma-e4b` | google/gemma-4-E4B-it | 30k | 24 | 1.0 / 0.95 / 64 | RTX PRO 6000 | `<hf-user>/inline-calc-sft-gemma4` (shared) | `inline-calc-gemma4-e4b-<tag>` |

Sampling follows each release: the gpt-oss model card, and Gemma's `generation_config.json`.

**Batch sizes** are estimates from the KV cache per sequence. The rule keeps the cache at about half of the memory
left after the weights and about 6 GB of working memory, as MiMo's measured 32 does. The arithmetic is in
`model_formats.py`:

| model | KV cache per token | per sequence at the budget | weights | batch |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 48 KiB | ~1.5 GB | ~42 GB | 16 |
| Gemma 4 26B-A4B | 220 KiB | ~1.8 GB at 8k | ~52 GB | 10 |
| Gemma 4 E4B | 56 KiB (only 24 of 42 layers hold a cache; the rest are KV-shared) | ~1.7 GB | 16 GB | 24 |

For the E4B, 24 slots come to about 64 GB of 96 GB. This is above the half-of-free rule (which gives 21) but
leaves about 32 GB free.

`--batch-size` overrides any of these. Batch size is not part of the result fingerprint.

```bash
F=gpt-oss   # or gemma, gemma-e4b
python projects/inline_calc/run_modal.py launch --model-family $F --stage smoke
python projects/inline_calc/run_modal.py launch --model-family $F --stage calib --calib-per-tier 10
python projects/inline_calc/run_modal.py launch --model-family $F --stage data --hf-user Johndo3
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft-trial
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft
python projects/inline_calc/run_modal.py launch --model-family $F --stage quickeval --model-tag sft --quick-per-tier 15
python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag sft --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage publish --model-tag sft --hf-user Johndo3
# locally, any family:
python projects/inline_calc/eval_inline_calc.py --model-family gemma --model google/gemma-4-26B-A4B-it --calc on
```

**Naming.** A family's step keys, result files and checkpoints carry its prefix:

- step keys: `gptoss-sft`;
- result files: `gptoss_final_s0_sft_on.json`;
- checkpoints: `checkpoints/gptoss-sft-merged`.

Its step configs also carry the family, so nothing collides with MiMo's markers.

**Data.** The `data` stage runs `generate_dataset.py` unchanged, then `render_sft_data.py` into
`data-gptoss/` or `data-gemma4/`. Both Gemma sizes share the rows and the dataset, because they use the same
template and the same messages.

**Stages.** `gpucheck`, `grpo` and `all` are MiMo-only in the Modal launcher. So is `--dump-offline-grpo`.
`gpu_selfcheck.py --model-family F` runs the self-check for any family directly.

**Colab.** `colab_runner.sh` runs a family's base-model checks on one Colab GPU with the `colab` CLI: the self-check,
then a small eval with the calculator off and on (`remote_checks.sh`). It starts and always stops its own session.

```bash
FAMILY=gemma-e4b GPU=A100 LOCAL_OUT=runs_colab/gemma-e4b bash projects/inline_calc/colab_runner.sh
```

**RunPod.** `pod_runner.sh` runs the same checks (`remote_checks.sh`, same files in `LOCAL_OUT`) on a RunPod pod
that already exists, over SSH. The pod needs:

- a PyTorch image with Python 3.11 or newer and torch 2.6 or newer, built for CUDA 12.8 on Blackwell GPUs;
- SSH over exposed TCP on port 22, with the key `~/.ssh/runpod_ed25519`;
- disk under `/workspace` for the download: about 14 GB for gpt-oss-20b, 16 GB for E4B, 52 GB for 26B-A4B.
  gpt-oss downloads in MXFP4; its bf16 copy exists only in GPU memory.

Only transformers 5.24.1 and accelerate 1.11 are installed, and only when missing; the image's torch stays.

- The job runs detached on the pod (`pod_remote.sh`, log `/workspace/ic/pod.log`), capped at `MAX_MIN` - 5 minutes.
- The runner polls, fetches the results, then writes `FETCHED`.
- With `SELF_STOP=1`, the default, the pod then stops itself with `runpodctl`, or through the REST API with its own
  key. Without `FETCHED` it stops anyway 20 minutes after the job ends, and the results stay on its disk.
- `DRY_RUN=1` prints every command; `PACK_ONLY=1` builds the upload locally; `FETCH_ONLY=1` collects a job that is
  running or finished.

```bash
FAMILY=gpt-oss SSH_HOST=<ip> SSH_PORT=<port> LOCAL_OUT=runs_pod/gpt-oss bash projects/inline_calc/pod_runner.sh
```

**Recipes.** The three recipes are `sft_gptoss_20b.yaml`, `sft_gemma4_26b.yaml` and `sft_gemma4_e4b.yaml`. All use
LoRA r64, the same steps and learning rate as MiMo, and 4k rows.

- **gpt-oss.** LoRA on attention, with live frozen sinks (`reset_sinks: false`).
  - It needs FA4 for training, which does not run on the RTX PRO 6000. Its `sft` and `sft-trial` steps
    therefore run on one B200; evaluation runs eager on the RTX PRO 6000.
  - The recipe adds `<|end|>` as a training-only terminator. Without it, Halo's completion mask would drop the
    analysis turn.
  - `run_modal.py` writes the hub eos ids back into the merged checkpoint.
  - Prompts use Halo's harmony template with a fixed date (`chat_templates/`), so training and evaluation see the
    same prompt.
- **Gemma 26B-A4B.** LoRA on attention, sdpa.
- **Gemma E4B.** Dense, plain single-GPU training. LoRA on the text tower's attention and MLP (a module regex);
  the vision and audio towers stay frozen.

**Cost (estimates made before the runs).** Each covers smoke, calib, data, sft-trial, sft, quickeval and eval with
one base seed, at Modal list prices; the write-up's "Platforms used" section gives the measured spend of this entry:

| model | estimate | note |
| --- | --- | --- |
| gpt-oss-20b | ~$60-80 | |
| Gemma 4 26B-A4B | ~$50-80 | at the 8k budget |
| Gemma 4 E4B | ~$30-50 | |

**Verified on a GPU since.** gpt-oss-20b and Gemma 4 E4B have run this pipeline end to end on Modal: real-weight
loading (gpt-oss MXFP4 dequantisation, the Gemma 4 E4B towers), the B200 training path for gpt-oss and the batch
sizes 16 and 24. Gemma 4 26B-A4B is not part of any submission. On the first load of a model, read rank 0's
`LOAD REPORT` (agent-docs/models/adding-a-model.md).

What the CPU tests do cover:

- generation parity with stock `generate` on tiny random gpt-oss, Gemma 4 MoE and Gemma 4 KV-shared models;
- the SFT loss mask, under Halo's own collator and the real tokenizers.

## Replay data (sftr)

The geometry SFT rows are short, templated traces. Trained on them alone, gemma-e4b and gpt-oss learned to think
briefly on everything: in-distribution accuracy rose to about 98%, but GSM8K fell (Gemma, 500 problems: base 94.4%,
`sft` 83.0%; gpt-oss, 100 problems: 94-95% to 81-85%), and so did the reworded geometry set (gpt-oss with the
calculator: 85% to 57%). Replay rows keep the model's normal reasoning outside geometry. The untrained base model of
the same family solves GSM8K TRAIN problems with its own long thinking, and its correct, finished answers are mixed
into the SFT data (`replay_data.py`). Other families only: MiMo plans and fingerprints are unchanged, and the replay
stages and tags are refused for it.

**Replay stage** (`--stage replay`, per family):

1. `<prefix>-replay-prompts` (CPU). One seeded permutation of the GSM8K train split (`openai/gsm8k`, config `main`)
   gives 900 replay prompts and, after them, 200 validation prompts. A question whose normalized text is a test
   question, or one drawn before, is skipped.
2. `replay-<prefix>_replay_gsm8ktrain_n900_base_off` (GPU). The base model answers them through
   `eval_inline_calc.py --records-jsonl`, with the calculator off, its own eval sampling and chat format, one seed and
   a 4096-token budget. The prompt and the `<answer>` format are the GSM8K OOD eval's.
3. `<prefix>-replay-build` (CPU). Only correct and finished answers are kept (stopped by the model, not the
   budget), with exactly one closed reasoning block and a non-empty answer. Each becomes a native SFT row, mapped
   from the canonical `<think>R</think>C` view as the geometry rows are (`native_sft_row`: gpt-oss `thinking` +
   `content`, Gemma `reasoning_content` + `content`). Rows longer than the recipe's `max_length` (4096) under Halo's
   own render are dropped, since Halo would drop them too. The first 600 kept rows in prompt order are used. If fewer
   are kept, all are used, and the manifest says how many. All 1,200 geometry rows plus these are shuffled with a
   fixed seed into `sft_train_replay.<prefix>.jsonl`.
4. With `--hf-user`: the mixed rows go up as the dataset `<hf-user>/inline-calc-sft-<prefix>-replay`, private
   unless `--public` is passed
   (`inline-calc-sft-gemma4e4b-replay`, `inline-calc-sft-gptoss-replay`).

Files are in `inline_calc/data-<prefix>-replay/` (`data-gemma4e4b-replay`, `data-gptoss-replay`): the prompts, the
predictions, `replay_train.<prefix>.jsonl`, the mixed rows, and two manifests. `prompts_manifest.json` holds the
source split, seed, GSM8K digests and the contamination report. `replay_manifest.json` holds the counts per
outcome, model, sampling, files and the expected step counts. The data is keyed by `key_prefix`, not by the shared
Gemma `data_key`: replay rows come from one specific base model. The `data` stage must be done first, since it
provides the geometry rows.

**Contamination guard.** The guard checks normalized text: NFKC, lower case, non-alphanumerics folded to spaces.
Zero exact overlap is asserted between the replay prompts and the whole GSM8K test split, and also the OOD eval's
n100 and n500 subsets. The same holds for the validation prompts, which also may not overlap the replay prompts.
Any overlap raises before a GPU starts. Word-trigram Jaccard pairs above 0.8 (replay vs test, validation vs test,
validation vs replay) are reported in `prompts_manifest.json`.

**Model tags.** Both train the family's recipe unchanged on the mixed rows, except for the dataset path:

| tag | epochs | steps (1,200 + 600 rows) | checkpoint |
| --- | --- | --- | --- |
| `sft` (geometry only) | 3 (recipe) | 216 | `checkpoints/<prefix>-sft-merged` |
| `sftr` | 3 (recipe) | ~321 | `checkpoints/<prefix>-sftr-merged` |
| `sftr2` | 2 (`--num_train_epochs=2`) | ~214 | `checkpoints/<prefix>-sftr2-merged` |

Steps follow from the epochs: the recipes set `num_train_epochs: 3.0` and no `max_steps`. Halo holds out 5%
(`test_size`), then 4 rows per batch and 4 accumulation steps. Fewer replay rows give fewer steps at the same epochs.
`replay_manifest.json` records the expected counts and the DONE marker the steps reached. gpt-oss trains on the B200,
as for `sft`. Step keys are `<prefix>-sftr` and `<prefix>-sftr2`. Result files are
`<prefix>_final_s0_sftr_on.json` and the like. Models publish as `inline-calc-gemma4-e4b-sftr`,
`inline-calc-gptoss-20b-sftr2` and so on.

```bash
F=gemma-e4b   # or gpt-oss
python projects/inline_calc/run_modal.py launch --model-family $F --stage replay --hf-user Johndo3
# after the replay stage is done (sft refuses while its rows are missing); sftr and sftr2 may run in parallel:
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag sftr
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag sftr2
python projects/inline_calc/run_modal.py launch --model-family $F --stage quickeval --model-tag sftr --quick-per-tier 15
# model selection on validation data only (below); base once, then each tag (parallel is fine):
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag base
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag sftr
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag sftr2
# the reported numbers, for the picked tag (base arms already done are skipped):
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag sftr --ood-gsm8k-n 500 --ood-per-tier 30
python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag sftr --eval-base-seeds 3
python projects/inline_calc/run_modal.py launch --model-family $F --stage publish --model-tag sftr --hf-user Johndo3
```

`ood` without `--ood-base`, `quickeval`, `sft` and `val` without `--val-base` lock only the tag's own steps, so two
tags can run at once. `eval`, `ood --ood-base` and `val --val-base` also lock the base arms: launch them for one tag
at a time. A second launch refuses at once, before any GPU starts. The base eval and OOD arms of a replay tag have the
same keys and configs as for `sft`, so arms already done are skipped.

**Validation and selection (`--stage val`).** The model is picked on validation data. Test sets are never used for
selection: not the geometry test split, not the GSM8K test split, not the OOD sets. Each tag (plus `base` with
`--val-base` or `--model-tag base`) is scored with the calculator on and off, one seed, the family's sampling, on:

- `<prefix>_val_geo_n150_<tag>_<on|off>.json`: the geometry `val` split of `generate_dataset.py` (50 per tier,
  benchmark wording, full budget). The SFT rows of these problems are never trained on;
- `<prefix>_val_gsm8ktrain_n200_<tag>_<on|off>.json`: the 200 held-out GSM8K train prompts (4096 tokens), disjoint
  from the replay prompts and the test split.

`select_variant.py` reads these files and prints a table and the pick:

- score = mean(geometry-val accuracy with the calculator on, GSM8K-val accuracy with the calculator on);
- a variant is flagged if its GSM8K-val accuracy with the calculator on is more than 2 points below base with it off;
- the pick is the best unflagged variant, and a tie goes to fewer tokens per correct answer.

```bash
modal volume get halo-runs inline_calc/evals runs_modal/evals
python3 projects/inline_calc/select_variant.py --results-dir runs_modal/evals --model-family gemma-e4b
```

## On-policy rejection-sampled SFT (rft, gpt-oss)

Template SFT hurt gpt-oss-20b. Untrained, with the calculator on, it already scores 69.6% on the main set (three
seeds; 72.7% on seed 0) and 85% on the reworded geometry set. After template SFT it scores 57% on the reworded set, and GSM8K falls from 94-95% to
81-85%: the short templated traces overwrote its native Harmony reasoning. `rft` (rejection-sampled fine-tuning)
trains on the model's own correct calculator-on traces instead, the shortest clean one per problem. It is neither
template SFT nor replay: no template rows, no GSM8K rows (unless `rftr`), and the traces are geometry traces the
model wrote itself with the calculator answering inside them. gpt-oss only: the stage and the `rft`/`rftr` tags are
refused for MiMo and both Gemma sizes (`onpolicy_data.ONPOLICY_FAMILIES`; another family needs a lossless
render check in `round_trip_canonical`).

**Onpolicy stage** (`--stage onpolicy`, `onpolicy_data.py`):

1. `gptoss-onpolicy-prompts` (CPU, after `data-gptoss`). A seeded subset of 600 of the 1,200 geometry train
   problems, 200 per tier. Each record carries the template row's own user prompt (the training wording of
   `train_phrasing.py`, with its prompt style) and the benchmark row's verifier metadata.
2. `onpolicy-gptoss_onpolicy_geotrain_n600_s<seed>_base_on`, seeds 0, 1, 2 (GPU). One plan step whose arms are
   the seeds. Unlike other eval steps, whose arms run one after another in one container, this step is marked
   `parallel`: the orchestrator spawns one GPU container per unfinished seed at once and waits for all of them.
   The GPU cost is the same; the wall time is about 1/K. Each seed keeps its own key, result files and DONE marker, so a
   relaunch runs only the unfinished seeds, and a later run with more seeds adds arms. One seed's failure does not
   stop the others; the step fails after all have ended. The lock entries record every running call, so `cancel`
   stops all of them. The BASE model answers the prompts through `eval_inline_calc.py --records-jsonl`:
   calculator on, the calc-on eval protocol (repeat guard 2, current calculator semantics), the family's sampling
   (temperature 1.0, top-p 1.0) and chat format, the 30,000-token eval budget, batch 16 per container.
3. `gptoss-onpolicy-build` (CPU). One row per prompt, the best of its K rollouts (below), in
   `rft_train.gptoss.jsonl`. `rft_selection.gptoss.jsonl` lists every rollout's outcome and the pick;
   `onpolicy_manifest.json` holds the counts, coverage (overall and per tier), drops per reason, token statistics,
   sampling and expected step count.
4. With `--onpolicy-with-replay`: `gptoss-rftr-build` (CPU) mixes the rft rows with the gpt-oss replay rows
   (`replay_train.gptoss.jsonl` of `--stage replay`, which must be done) into `sft_train_rftr.gptoss.jsonl`.
5. With `--hf-user`: the rft rows go up as the dataset `<hf-user>/inline-calc-sft-gptoss-onpolicy`, private unless
   `--public` is passed
   (rftr: `<hf-user>/inline-calc-sft-gptoss-onpolicy-replay`).

Files are in `inline_calc/data-gptoss-onpolicy/`. `--onpolicy-k 2 --onpolicy-n 500` is the cheaper option (other
stems: `..._n500_s0_...`). Pass the same two flags to `--stage sft --model-tag rft`: its step requires the build of
exactly that choice and refuses otherwise.

**Selection.** A rollout is valid when it is graded correct, finished (stopped by `<|return|>`, not the budget), has
exactly one closed analysis block and a non-empty final answer, renders back through the native message to exactly
the generated text, has at most 3 repeated calculator expressions, and fits the recipe's `max_length` (16,384)
under Halo's own render. Per prompt, the valid rollout with the fewest generated tokens wins (injected tokens
included), then the one with fewer rechecks, then the lower seed. Prompts without a valid rollout get no row; the
manifest reports the coverage and how many prompts were lost to the recheck cap or the length limit.

**Recheck count** = repeated calculator expressions + self-doubt markers.

- Repeated calculator expressions: the same normalized expression (whitespace removed, the repeat guard's key)
  sent to the calculator again. The eval rows record each injected result (`injected_text`) and the refused
  repeats (`calc_suppressed_repeats`), not the expressions, so the build reconstructs them: each injected result
  sits right after the `=` of its expression, and `calc_coprocessor` extracts the expression from the text up to
  it, as the trigger did. Count = sum over expressions of (answered - 1) + refused repeats. The cap (default 3)
  applies to this part.
- Self-doubt markers: case-insensitive whole-word "wait", "actually", "hmm", "let me double-check" and "let's
  verify" (also "double check", "let us verify") in the reasoning only.
- The eval rows' own `recheck_count` (`calc_reward.count_completion_rechecks`, a broader phrase list) is not used.

**Calculator tokens in the loss.** The calculator-written results stay in each trace exactly as generated, and they
are trained on like every other assistant token, as in the template rows. `generate_dataset.py` writes `expr =
result` into the reasoning, and Halo's SFT collator masks only the prompt (the `assistant_message_template` span
mask, plus the training-only `<|end|>` terminator that keeps the analysis channel in it). No SFT row carries a
calculator mask; only offline GRPO rows have a `completion_loss_mask` (see Known limitations).

**Recipe** `sft_gptoss_20b_onpolicy.yaml` is `sft_gptoss_20b.yaml` (unchanged; its digest is part of the `sft` and
`sftr` step configs) except:

- `max_length: 16384` (was 4096). Untrained, gpt-oss spends about 3,700-4,700 tokens per correct geometry answer,
  with a long tail;
- `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 16` (was 4 x 4; the effective batch stays 16)
  and `per_device_eval_batch_size: 1`. Halo has no fused linear cross-entropy for gpt-oss (Liger CE only, its
  default for the family), so each micro-batch materializes its full logits (201,088 vocabulary): about 6.6 GB
  bf16 plus a ~13 GB fp32 copy for the loss per 16k-token row. With one row, the estimated B200 peak is about
  80 GB of 180 GB (42 GB of bf16 weights, LoRA r64 on attention, gradient checkpointing, FA4). Four 16k rows
  would need roughly 150-170 GB, too close. Confidence: fairly sure that batch 1 fits, unmeasured; read the
  first steps' memory;
- `dataset` and `output_dir` name the on-policy data and run (`run_modal.py` overrides both anyway).

**Tags.** Both train `ONPOLICY_YAML` with the recipe's 3 epochs on the B200, as `sft` does:

| tag | rows | steps (3 epochs, 5% held out, effective batch 16) | checkpoint |
| --- | --- | --- | --- |
| `rft` | rft rows only (at most 600) | 3 x ceil(0.95 x rows / 16): 400 rows 72, 510 rows 93, 600 rows 108 | `checkpoints/gptoss-rft-merged` |
| `rftr` | rft rows + 600 replay rows | about 198 at 510 + 600 rows | `checkpoints/gptoss-rftr-merged` |

The submitted run kept 388 rows and trained 69 steps. That is fewer optimizer steps than `sft` (216), but each step carries far more tokens (~16 x 3.5k against
~16 x 0.6k). The build manifest records the expected steps, the DONE marker the steps reached. Step keys are
`gptoss-rft` and `gptoss-rftr`. Result files are `gptoss_final_s0_rft_on.json`, `gptoss_val_geo_n150_rft_on.json`,
`gptoss_ood_gsm8k_n500_rft_on.json` and so on. The model publishes as `inline-calc-gptoss-20b-rft`. The base eval and
OOD arms have the same keys and configs as for `sft`, so arms already done are skipped.

```bash
F=gpt-oss
python projects/inline_calc/run_modal.py launch --model-family $F --stage onpolicy --hf-user Johndo3
# after the onpolicy stage is done (sft refuses while its rows are missing):
python projects/inline_calc/run_modal.py launch --model-family $F --stage sft --model-tag rft
# model selection on validation data only (needs gptoss-replay-prompts, done by `--stage replay`):
python projects/inline_calc/run_modal.py launch --model-family $F --stage val --model-tag rft
modal volume get halo-runs inline_calc/evals runs_modal/evals
python3 projects/inline_calc/select_variant.py --results-dir runs_modal/evals --model-family gpt-oss --tags rft
# the reported numbers, if rft is picked (base arms already done are skipped):
python projects/inline_calc/run_modal.py launch --model-family $F --stage ood --model-tag rft --ood-gsm8k-n 500 --ood-per-tier 30
python projects/inline_calc/run_modal.py launch --model-family $F --stage eval --model-tag rft --eval-base-seeds 3
```

`select_variant.py --tags rft` always reads base and sft as references, prints rft's score difference to sft, and
picks among the given tags only. The cheaper rollouts are `--onpolicy-k 2 --onpolicy-n 500` on both the onpolicy
and the sft launch. `rftr` takes `--onpolicy-with-replay` on the onpolicy launch, then `--stage sft --model-tag rftr`.

**Modal app.** This branch deploys its own app, `halo-inline-calc-op-<gpu>` (default
`halo-inline-calc-op-rtxpro6000`). Its own deploy never replaces the code that running orchestrators of the
multi-model app `halo-inline-calc-mm-<gpu>` spawn their steps from. The volume, markers and step locks are shared;
the new step keys collide with no existing key, and the shared gpt-oss base eval arms stay protected by the locks.
The separate app is temporary until the branches are merged.

```bash
modal deploy projects/inline_calc/run_modal.py   # deploys halo-inline-calc-op-rtxpro6000 from this branch
```

**Cost (estimates, not measured).** Modal list prices: RTX PRO 6000 $3.39/h, B200 $7.49/h.

- Rollouts. One gpt-oss base calc-on arm on the main set (150 problems, one seed) took about 43 min on one
  RTX PRO 6000 at batch 16, so about 0.29 min per rollout.
  - K=3 x 600 = 1,800 rollouts: about 2.9 h of wall time (three RTX PRO 6000 containers in parallel, each
    about 2.9 h) and about 8.6 GPU-hours, so about $29, or roughly $25-35 with model loads and the long tail.
    600-prompt arms keep the 16 slots fuller than a 150-problem arm, which could make it faster; budget-length
    rollouts make it slower. The slowest seed sets the wall time.
  - K=2 x 500 = 1,000 rollouts: about 2.4 h of wall time (two containers), about 4.8 GPU-hours, about $16
    (roughly $14-20).
- Prompt, build and mix steps: CPU, minutes, well under $1.
- `rft` SFT on one B200. Template SFT (1,200 rows of about 600 tokens, 3 epochs at max_length 4096) took about
  14 min. rft at about 510 rows of about 3.5-4k tokens carries 2.5 to 3 times the tokens, so roughly 30-45 min
  including load and merge, about $4-6. `rftr` (plus 600 replay rows): roughly 45-60 min, about $6-8.
- Evaluation of the trained model (val, ood, eval) costs as for `sftr`.

Measured for the submitted run: the three rollout containers took 2.3 to 3 hours each; the `rft` SFT took about
5 minutes on the B200 (about 11 with the merge); one seed of the main benchmark takes about 45 to 52 minutes for
`rft` with the calculator on one RTX PRO 6000.

## Tests (CPU, no GPU, no model download except the chat template)

```bash
cd projects/inline_calc
python3 test_geo_bench.py        # benchmark, verifier, adversarial cases, long-chain rounding margins and shortcuts,
                                 # all SFT traces verified, reward loopholes, data rows, gate data
python3 test_chat_template.py    # SFT and GRPO rows render one think block under the real template
python3 test_inline_fixes.py     # result precision, where the calculator fires, assembly answer format, loss mask
python3 test_resume.py           # durable JSONL, fingerprints, stage markers, stall watchdog, eval/rollout resume
python3 test_continuous_batching.py        # scheduler with a stub model: eviction, immediate saves, refills, order
python3 test_continuous_batching_torch.py  # in the image: tiny qwen3_5, batched rows == decoding alone (skips w/o torch)
python3 test_gpu_selfcheck.py              # gpucheck report logic: divergence rules, span parity, per-job budgets
python3 test_ood_eval.py          # rephrased set (no shared templates, gold verified, test split only), GSM8K parsing
python3 test_train_phrasing.py   # training wordings: values kept, disjoint from OOD layouts, deterministic, ~30% original
python3 test_run_modal_locks.py   # with `modal` installed: locks, cancel order, gpucheck hold plan
python3 test_model_formats.py     # other models: marker mapping, calculator zones and grading on native output, rows
python3 test_model_formats_torch.py  # with torch: tiny gpt-oss / Gemma 4 (MoE, KV-shared) generation parity
python3 test_sft_native_torch.py  # with torch + Halo: native rows, prompts and the SFT loss mask (tokenizer files only)
python3 test_eval_fingerprints.py # with torch: MiMo evaluator fingerprints unchanged
python3 test_multi_model_plan.py  # with `modal`: MiMo plan fingerprints unchanged; other families' plans
python3 test_replay_data.py       # replay prompts and contamination guard, native replay rows, mix, steps, pick
python3 test_replay_plan.py       # with `modal`: replay / sftr / sftr2 / val plans; existing family configs unchanged
python3 test_onpolicy_data.py     # on-policy prompts, recheck count, harmony rows, selection, build, rftr mix
python3 test_onpolicy_plan.py     # with `modal`: onpolicy / rft / rftr plans, recipe diff, own app; all existing plans unchanged
```

## Known limitations

- **Calculator-injected tokens are masked out of GRPO loss (not SFT); no GRPO round has run yet.** `eval_inline_calc.py --dump-offline-grpo`
  aligns injected character spans against the exact chat-rendered completion tokenization and writes an optional
  per-token `completion_loss_mask` (0 on calculator-injected tokens, 1 on model-sampled tokens) that Halo's
  `OfflineGRPOTrainer` uses for both the loss numerator and normalizer while keeping `completion_attention_mask`
  enabled so subsequent tokens still attend to injected results. Injected spans are also recorded in
  `<out>.injected.jsonl` along with `injected_token_fraction`. The SFT data still trains on the results after
  each `=` (which matters for the calc-off arm).
- **Unfinished rollouts are dropped** from the GRPO data (a completion without `</think>` cannot be rendered as a
  chat turn without inventing the close).
- **Gate mode is experimental.** `--calc gate` fits a linear probe on the hidden state at the `=` token from
  procedurally generated positives (benchmark thinking lines) and negatives (code with `=`, assignments, prose),
  held out by problem, and reports held-out accuracy and false-positive rate. It has not been validated on a
  GPU; the default trigger (`--calc on`) is deterministic.
- **Seeds.** The main benchmark ran with three seeds for all four arms (base and trained model, calculator off and
  on); the OOD sets and the validation sets with one.
- **Near-duplicate assembly prompts.** By word-trigram Jaccard similarity on normalised text (the measure of
  `replay_data.py`, near-duplicate above 0.8), 11 of the 50 assembly problems of the test split are near-duplicates
  of one of the 388 `rft` training prompts (highest 0.841), and 33 of 50 of one of the 1,200 template `sft` prompts
  (highest 0.880; the closest pair differs only in 7 numeric spans). No stack-up or trig problem is, against
  either set (highest 0.750), there is no exact duplicate, and the reworded set is far from every training prompt (highest 0.117).
  A gain on the assembly tier is therefore mostly template fit. On the 100 stack-up and trig problems alone `rft`
  scores 87.0% against 91.3% for the untrained model, both with the calculator (71.8% against 69.6% on all 150).
  `--split val` gives a separate set of 150 problems that was never used in training; its assembly tier has the
  same template overlap (12 of 50 above 0.8 against the `rft` prompts, 26 of 50 against the `sft` prompts).
- The benchmark is synthetic and narrow (AABB geometry, closed-form arithmetic); gains here say nothing about
  general reasoning.
- **Batched generation is tied to the transformers version.** The continuous-batching backend (merging and
  evicting rows of the running KV cache) is verified with transformers 5.24.1, the version in the Halo image, and
  breaks with the cache API of 5.25. Outside that image, pin `transformers==5.24.1` (or check the version) and run
  `--stage gpucheck` before trusting results.
