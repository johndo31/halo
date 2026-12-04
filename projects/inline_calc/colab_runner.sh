#!/bin/bash
# Base-model checks of one model family on a Google Colab GPU, driven from a local machine with the `colab` CLI:
# GPU parity self-check (gpu_selfcheck.py) and a small calibration eval (calculator off and on), see remote_checks.sh.
#
# One session, exactly one GPU type (no fallback list). The session is created here and always stopped here: a cleanup
# trap downloads whatever exists and stops the session on success, failure, the wall-time cap or Ctrl-C. Only the
# session named SESSION is ever touched. The remote job runs detached (nohup), so a sleeping laptop only delays polls.
#
#   FAMILY=gemma-e4b GPU=A100 LOCAL_OUT=/path/to/runs_colab/gemma-e4b bash projects/inline_calc/colab_runner.sh
#   FAMILY=gpt-oss   GPU=G4   LOCAL_OUT=/path/to/runs_colab/gpt-oss   bash projects/inline_calc/colab_runner.sh
#
# Env: FAMILY, GPU, LOCAL_OUT (required); SESSION (ic-FAMILY); MAX_RATE (15, units/hour: above it the session is
# stopped right after it starts); WALL_MIN (90, minutes from session start); POLL_S (60); PER_TIER (2); GC_MAX (512);
# GC_SMAX (256); BATCH (family default); MAX_NEW (family budget); EVAL_ON_GC_FAIL (0); COLAB (~/.local/bin/colab).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
if [ -z "${IC_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export IC_CAFFEINATED=1
  exec caffeinate -i bash "$HERE/$(basename "$0")" "$@"
fi

COLAB="${COLAB:-$HOME/.local/bin/colab}"
FAMILY="${FAMILY:?set FAMILY (gpt-oss, gemma, gemma-e4b)}"
GPU="${GPU:?set GPU (exactly one type, e.g. A100)}"
LOCAL_OUT="${LOCAL_OUT:?set LOCAL_OUT (local result directory)}"
SESSION="${SESSION:-ic-$FAMILY}"
MAX_RATE="${MAX_RATE:-15}"
WALL_MIN="${WALL_MIN:-90}"
POLL_S="${POLL_S:-60}"
case "$GPU" in *" "*|*,*) echo "GPU must be exactly one type, got '$GPU'"; exit 2 ;; esac

R="/content/ic"
ROUT="$R/out/$FAMILY"
mkdir -p "$LOCAL_OUT"
LOG="$LOCAL_OUT/runner.log"
exec > >(tee -a "$LOG") 2>&1
ts() { date '+%F %T'; }
rexec() {  # rexec TIMEOUT < python code
  perl -e 'alarm shift; exec @ARGV' -- $(( $1 + 60 )) "$COLAB" exec -s "$SESSION" --timeout "$1"
}
rate() { "$COLAB" usage 2>&1 | sed -n 's/.*Usage rate: *\([0-9.]*\).*/\1/p' | head -1; }

ALLOCATED=0
T_START=0
fetch() {  # pack OUT on the VM, download, unpack into LOCAL_OUT
  local out
  out=$(cat <<EOF | rexec 240 2>&1
import os, tarfile
with tarfile.open("$R/fetch.tgz", "w:gz") as t:
    t.add("$ROUT", arcname="out")
print("PACKED", sum(len(f) for _, _, f in os.walk("$ROUT")))
EOF
)
  echo "$out" | grep -q PACKED || { echo "$(ts) fetch: pack failed: $(echo "$out" | tail -3)"; return 1; }
  perl -e 'alarm 900; exec @ARGV' -- "$COLAB" download -s "$SESSION" "$R/fetch.tgz" "$LOCAL_OUT/.fetch.tgz" \
    >/dev/null 2>&1 || { echo "$(ts) fetch: download failed"; return 1; }
  local tmp; tmp=$(mktemp -d)
  tar -xzf "$LOCAL_OUT/.fetch.tgz" -C "$tmp" && cp -R "$tmp/out/." "$LOCAL_OUT/" && rm -rf "$tmp" "$LOCAL_OUT/.fetch.tgz"
  echo "$(ts) fetch: $(echo "$out" | grep PACKED) files -> $LOCAL_OUT"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$ALLOCATED" -eq 1 ]; then
    echo "$(ts) == [cleanup] download, then stop '$SESSION' =="
    fetch || fetch || true
    "$COLAB" stop -s "$SESSION" 2>&1 || true
    sleep 5
    "$COLAB" sessions 2>&1 || true
    "$COLAB" usage 2>&1 || true
    [ "$T_START" -gt 0 ] && echo "$(ts) session wall time: $(( ( $(date +%s) - T_START ) / 60 )) min"
  fi
  exit $rc
}
trap cleanup EXIT
trap 'echo "$(ts) == interrupted =="; exit 130' INT TERM

echo "$(ts) == inline_calc on Colab: family=$FAMILY gpu=$GPU session=$SESSION wall_cap=${WALL_MIN}m =="
echo "$(ts) usage before: $("$COLAB" usage 2>&1 | tr '\n' ' ')"
RATE0=$(rate); RATE0="${RATE0:-0}"
if ! COLAB_CLI_ASSIGN_RETRIES=0 "$COLAB" new -s "$SESSION" --gpu "$GPU"; then
  echo "$(ts) == $GPU unavailable: no session started =="
  exit 3
fi
ALLOCATED=1
T_START=$(date +%s)
sleep 15
RATE1=$(rate)
echo "$(ts) usage after start: $("$COLAB" usage 2>&1 | tr '\n' ' ')"
SESSION_RATE=$(python3 -c "print(round(float('${RATE1:-0}') - float('$RATE0'), 2))")
echo "$(ts) == session rate: $SESSION_RATE units/hour (total ${RATE1:-?}, before $RATE0) =="
if python3 -c "import sys; sys.exit(0 if float('$SESSION_RATE') > float('$MAX_RATE') else 1)"; then
  echo "$(ts) == rate above MAX_RATE=$MAX_RATE: stopping =="
  exit 4
fi

# Upload the project (working tree) and Halo's Gemma 4 template, then start the job detached.
TGZ="$(mktemp -d)/ic.tgz"
tar -czf "$TGZ" -C "$REPO" --exclude '__pycache__' --exclude 'projects/inline_calc/runs' \
  --exclude 'projects/inline_calc/data_local' projects/inline_calc jinja-templates/gemma4 || exit 1
"$COLAB" upload -s "$SESSION" "$TGZ" "$R.tgz" || exit 1
rm -f "$TGZ"
cat <<EOF | rexec 300 || exit 1
import os, subprocess, tarfile
os.makedirs("$R/repo", exist_ok=True)
os.makedirs("$ROUT", exist_ok=True)
tarfile.open("$R.tgz").extractall("$R/repo")
env = dict(os.environ, PER_TIER="${PER_TIER:-2}", GC_MAX="${GC_MAX:-512}", GC_SMAX="${GC_SMAX:-256}",
           BATCH="${BATCH:-}", MAX_NEW="${MAX_NEW:-}", EVAL_ON_GC_FAIL="${EVAL_ON_GC_FAIL:-0}")
cmd = "cd $R/repo/projects/inline_calc && bash remote_checks.sh $FAMILY $ROUT >> $ROUT/remote.log 2>&1"
subprocess.Popen(["bash", "-c", cmd], start_new_session=True, env=env, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
print("LAUNCHED", cmd)
EOF

DEADLINE=$(( T_START + WALL_MIN * 60 - 300 ))  # 5 minutes kept for the download and stop
FAILS=0
while true; do
  sleep "$POLL_S"
  OUTP=$(cat <<EOF | rexec 90 2>&1
import os, glob
p = "$ROUT/progress.log"
if os.path.exists(p):
    print("\n".join(open(p).read().splitlines()[-4:]))
for f in sorted(glob.glob("$ROUT/eval_*.log")) + ["$ROUT/gpucheck.log"]:
    if os.path.exists(f):
        lines = [l for l in open(f, errors="replace").read().splitlines() if l.strip()]
        if lines:
            print(os.path.basename(f) + ": " + lines[-1][:220])
print("STATUS=" + (open("$ROUT/DONE").read().strip() if os.path.exists("$ROUT/DONE") else "RUNNING"))
EOF
)
  RC=$?
  MIN=$(( ( $(date +%s) - T_START ) / 60 ))
  if [ "$RC" -ne 0 ]; then
    FAILS=$(( FAILS + 1 )); echo "$(ts) [+${MIN}m] poll failed ($FAILS/5)"
    [ "$FAILS" -ge 5 ] && { echo "$(ts) == session unreachable =="; exit 1; }
    continue
  fi
  FAILS=0
  RATE_NOW=$(rate)
  echo "$(ts) [+${MIN}m] ---- usage rate ${RATE_NOW:-?}/h"; echo "$OUTP"
  if [ -n "$RATE_NOW" ] && python3 -c "import sys; sys.exit(0 if float('$RATE_NOW') - float('$RATE0') > float('$MAX_RATE') else 1)"; then
    echo "$(ts) == session rate above MAX_RATE=$MAX_RATE: stopping =="
    exit 4
  fi
  echo "$OUTP" | grep -q 'STATUS=RUNNING' || { echo "$(ts) == remote job finished =="; break; }
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "$(ts) == wall-time cap (${WALL_MIN}m) reached: stopping (finished problems are in the JSONL files) =="
    exit 5
  fi
done
exit 0
