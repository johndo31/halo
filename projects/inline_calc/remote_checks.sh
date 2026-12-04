#!/bin/bash
# GPU side of colab_runner.sh (Colab VM) and pod_runner.sh (RunPod pod): base-model checks of one model family.
#   1. environment: needs Python >= 3.11 and a CUDA torch >= 2.6 (transformers 5.24.1's floor), which it never
#      replaces; installs transformers 5.24.1 (the Halo image's version) and accelerate 1.11 only when missing,
#      with the installed torch pinned as a pip constraint; versions to env.json
#   2. model download (Hub, public weights, no token; HF_HOME decides where)
#   3. CPU tests that need torch: test_model_formats_torch.py, test_eval_fingerprints.py
#   4. gpu_selfcheck.py --model-family FAMILY (continuous batching vs stock generate on the real weights)
#   5. eval_inline_calc.py, base model, calculator off then on, seed 0, PER_TIER problems per tier
# Every step writes its log and exit code to OUT; DONE marks the end. GPU memory is sampled to gpu_mem.csv.
# Evaluation runs only when the parity sections of the self-check passed (EVAL_ON_GC_FAIL=1 overrides).
#
#   bash remote_checks.sh FAMILY OUT   (from the repo root's projects/inline_calc; env: PER_TIER, GC_MAX, GC_SMAX,
#                                       BATCH, MAX_NEW (family budget when empty), EVAL_ON_GC_FAIL)
set -u
FAMILY="$1"
OUT="$2"
PER_TIER="${PER_TIER:-2}"
GC_MAX="${GC_MAX:-512}"
GC_SMAX="${GC_SMAX:-256}"
BATCH="${BATCH:-}"
MAX_NEW="${MAX_NEW:-}"
EVAL_ON_GC_FAIL="${EVAL_ON_GC_FAIL:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ts() { date '+%F %T'; }
mark() { echo "$(ts) == $* ==" | tee -a "$OUT/progress.log"; }
run() {  # run NAME CMD...: log to OUT/NAME.log, exit code to OUT/NAME.rc
  local name="$1"; shift
  mark "start $name"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$rc" > "$OUT/$name.rc"
  mark "end $name rc=$rc"
  return $rc
}

nohup bash -c "while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader \
  >> '$OUT/gpu_mem.csv' 2>/dev/null; sleep 20; done" > /dev/null 2>&1 &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

MODEL=$(python3 -c "from model_formats import get_format; print(get_format('$FAMILY').base_model)")
KEY=$(python3 -c "from model_formats import get_format; print(get_format('$FAMILY').key_prefix)")
mark "family $FAMILY model $MODEL key $KEY per_tier $PER_TIER"

PRE=$(python3 - <<'EOF'
import sys
if sys.version_info < (3, 11):
    print(f"FAIL python {sys.version.split()[0]} < 3.11 (transformers 5.24.1 needs 3.11)"); raise SystemExit
try:
    import torch
except Exception as e:
    print(f"FAIL no torch ({e})"); raise SystemExit
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if v < (2, 6):
    print(f"FAIL torch {torch.__version__} < 2.6 (transformers 5.24.1 needs 2.6)")
elif not torch.cuda.is_available():
    print(f"FAIL torch {torch.__version__} sees no CUDA GPU (cuda {torch.version.cuda})")
else:
    print(f"PASS torch=={torch.__version__}")
EOF
)
mark "environment: $PRE"
if [ "${PRE%% *}" != "PASS" ]; then
  echo "env-fail" > "$OUT/DONE"
  exit 1
fi
# Only what is missing: pip skips satisfied pins, and the constraint keeps the image's torch whatever happens.
echo "${PRE#PASS }" > "$OUT/pip-constraints.txt"
if python3 -c "
import importlib.metadata as md, sys
t = md.version('transformers'); a = tuple(int(x) for x in md.version('accelerate').split('.')[:2])
sys.exit(0 if t == '5.24.1' and a == (1, 11) else 1)" 2>/dev/null; then
  mark "transformers 5.24.1 and accelerate 1.11 already installed"
else
  run pip python3 -m pip install -q -c "$OUT/pip-constraints.txt" "transformers==5.24.1" "accelerate>=1.11.0,<1.12.0"
fi
python3 - > "$OUT/env.json" 2>&1 <<'EOF'
import importlib.metadata as md, json, torch
def ver(p):
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return None
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
                  "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
                  if torch.cuda.is_available() else None,
                  **{p: ver(p) for p in ("transformers", "accelerate", "huggingface-hub", "tokenizers", "triton",
                                         "kernels", "flash-attn", "safetensors")}}, indent=1))
EOF
cat "$OUT/env.json" >> "$OUT/progress.log"

run download python3 -c "
from huggingface_hub import snapshot_download
p = snapshot_download('$MODEL', ignore_patterns=['original/*', 'metal/*', '*.gguf'])
print(p)"

run test_model_formats_torch python3 test_model_formats_torch.py
run test_eval_fingerprints python3 test_eval_fingerprints.py

run gpucheck python3 gpu_selfcheck.py --model-family "$FAMILY" --out "$OUT/gpucheck.json" \
  --max-new-tokens "$GC_MAX" --sample-max-new-tokens "$GC_SMAX"

GATE=$(python3 - "$OUT/gpucheck.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"FAIL no report ({e})"); raise SystemExit
bad = [f for f in r.get("failures", []) if f.split()[0].rstrip(":") in ("greedy_off", "greedy_on", "sampled")
       or "raised" in f]
missing = [s for s in ("greedy_off", "greedy_on", "sampled") if s not in r]
print("FAIL " + "; ".join(bad + [f"section {s} missing" for s in missing]) if bad or missing else "PASS")
EOF
)
mark "parity gate: $GATE"
if [ "${GATE%% *}" != "PASS" ] && [ "$EVAL_ON_GC_FAIL" != "1" ]; then
  mark "evaluation skipped (parity gate failed)"
  echo "skipped" > "$OUT/DONE"
  exit 0
fi

for CALC in off on; do
  run "eval_$CALC" python3 eval_inline_calc.py --model-family "$FAMILY" --calc "$CALC" --seed 0 \
    --per-tier "$PER_TIER" ${BATCH:+--batch-size "$BATCH"} ${MAX_NEW:+--max-new-tokens "$MAX_NEW"} \
    --out-preds "$OUT/${KEY}_base_s0_${CALC}.jsonl" --out-json "$OUT/${KEY}_base_s0_${CALC}.json"
done
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
mark "all done"
echo "done" > "$OUT/DONE"
