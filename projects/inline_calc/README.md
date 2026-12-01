# Inline calc: an exact calculator inside the model's thinking

Goal: fewer thinking tokens per correct answer on engineering arithmetic, at equal or better accuracy, for
`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` post-trained with Halo.

## What the "graft" is

It is not a set of weights. It is `calc_coprocessor.py`, a safe Python AST calculator (arithmetic, trig in
degrees and radians, `sqrt`, `aabb_gap`, `rot_extent`; no names, no attribute access, size limits). During
generation, while the model is still inside `<think>` (it has not written `</think>`), every time its text ends
in `=` right after an expression the calculator can evaluate, the exact result is injected as the next tokens:

```
Inner width: 120.5 - 2 * 2.5 - 2 * 1.5 = 112.5 mm.     <- "112.5" was injected, not sampled
```

The model is then fine-tuned with Halo (SFT, then offline GRPO) to write such expressions and to accept the
injected results instead of re-checking them.

## Pipeline

| Step | Command (repository root, Halo image) | Output |
| --- | --- | --- |
| 1. Data | `python projects/inline_calc/generate_dataset.py --out data/inline_calc` | `train/val/test.jsonl`, `sft_train.jsonl`, `sft_val.jsonl` |
| 2. Publish data | upload `sft_train.jsonl` as `data/train.jsonl` of `Johndo3/inline-calc-sft` (`run_modal.py --stage data --hf-user ...`) | public HF dataset |
| 3. SFT | `python scripts/training/sft.py projects/inline_calc/sft_mimo_9b.yaml` | LoRA adapter |
| 4. Merge | `python scripts/after_training/merge_peft_adapters.py --adapter_dir <lora> --output_dir <merged>` | full checkpoint |
| 5. Rollouts | `python projects/inline_calc/eval_inline_calc.py --model <merged> --calc on --split train --per-tier 150 --num-generations 8 --max-new-tokens 8192 --dump-offline-grpo offline_grpo_r1.jsonl` | scored GRPO rows + `offline_grpo_r1.injected.jsonl` |
| 6. GRPO | `python scripts/training/grpo/offline.py projects/inline_calc/grpo_mimo_9b.yaml --model_name_or_path=<merged> --output_dir=<lora>` | LoRA adapter |
| 7. Merge | as step 4 | full checkpoint, published as the submission model |
| 8. Eval | see below | JSON summary |

`run_modal.py` runs all of this on one Modal B200 (`--stage smoke|data|sft|grpo|eval|publish`). Round N > 1
of GRPO starts from round N-1's merged model and trains on its own `offline_grpo_r<N>.jsonl` (the launcher
writes a per-round copy of the config, because Halo does not take `dataset` on the command line).

Both configs point at public Hugging Face datasets on the `Johndo3` account, `Johndo3/inline-calc-sft` and
`Johndo3/inline-calc-grpo-r1`; both must be public before a clean-checkout rerun.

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

### Benchmark

`geo_bench.py` generates three tiers procedurally (no external data): `stackup` (dimension and tolerance
stack-ups, ±0.01 mm), `trig3d` (3D trigonometry and 2-link kinematics, ±0.02 mm / ±0.05°) and `assembly`
(parametric clash-free AABB assemblies checked at three slider settings). Assembly problems vary in
arrangement axis, part count (4 to 9 parts) and fixed design constants; the gold answer is the split key, so no
gold appears in two splits. Only the single `<answer>...</answer>` after the thinking is graded, with no
fallback to numbers elsewhere in the text.

### Reward (`calc_reward.py`)

Verifier reward in [0, 1] (credit only for a well-formed answer), plus up to +0.10 for concise thinking (full
up to 900 thinking characters, linear to 0 at 8000) only when the answer passes, there is exactly one
non-empty think block, and nothing but `<answer>...</answer>` appears after `</think>`, minus 0.08 per recheck
phrase ("wait", "double-check", ...) after the first `=` inside `<think>` or anywhere in non-answer text
outside `<think>` (at most 3).

## Evaluation: four arms

One command scores one model under one calculator setting over three seeds:

```bash
python projects/inline_calc/eval_inline_calc.py --model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --calc off   # base, calc off
python projects/inline_calc/eval_inline_calc.py --model XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --calc on    # base, calc on
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-grpo-r1 --calc off   # trained, calc off
python projects/inline_calc/eval_inline_calc.py --model Johndo3/inline-calc-mimo-9b-grpo-r1 --calc on    # trained, calc on
```

- The test split (150 problems, 50 per tier) is generated in-process; no data file is read.
- Sampling: temperature 0.6, top_p 0.95, top_k 20 (Qwen's thinking settings), seeds 0 1 2 (`--seed N` runs one).
- Budget: `--max-new-tokens 16384`. The report includes `hit_limit_rate`, so a cap that decides scores is visible.
- Reported per seed and as mean/std: `accuracy`, `answer_format_ok_rate`, `finished_rate`, `hit_limit_rate`,
  `mean_think_tokens`, `tokens_per_correct` (all generated tokens / correct answers), `sampled_tokens_per_correct`
  (without injected tokens), `recheck_rate`, `calc_fires` and `calc_fires_per_problem`, plus per-tier numbers.
- The trained model must be a merged full checkpoint; the evaluator loads multimodal Qwen3.5 checkpoints with
  `AutoModelForImageTextToText` (as Halo does) and fails if text weights are missing.
- The same tokenizer and chat template (the base model's) are used for every arm.
- `--limit N` keeps N problems per tier for a smoke run.

The headline comparison is base vs trained with the calculator on (the same command for both); the calc-off
arms show how much of the change comes from the calculator and how much from the weights.

Runtime estimate (not measured yet): Hugging Face `generate` on one B200 at batch 75. The base model thinks
long, so a batch runs close to the 16k cap: roughly 15 to 30 minutes per seed, about 1 to 1.5 hours per base
arm for three seeds. A trained model that thinks in a few hundred tokens should take minutes per arm.

## Tests (CPU, no GPU, no model download except the chat template)

```bash
cd projects/inline_calc
python3 test_geo_bench.py        # benchmark, verifier, adversarial cases, reward loopholes, data rows, gate data
python3 test_chat_template.py    # SFT and GRPO rows render one think block under the real template
```

## Known limitations

- **Calculator-injected tokens are masked out of GRPO loss (not SFT).** `eval_inline_calc.py --dump-offline-grpo`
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
- **Not measured yet:** runtime, accuracy, whether the base model writes expressions the calculator parses, and
  whether HF generation of the hybrid-attention Qwen3.5 architecture is fast enough in the image.
- The benchmark is synthetic and narrow (AABB geometry, closed-form arithmetic); gains here say nothing about
  general reasoning.
