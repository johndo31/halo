#!/bin/bash
# Base-model checks of one model family on a RunPod GPU pod, driven from a local machine over SSH: the same GPU
# parity self-check and small eval (calculator off and on) as colab_runner.sh, through the same remote_checks.sh,
# with the same files in LOCAL_OUT.
#
# The pod must already exist and expose SSH over TCP (port 22, user root, key SSH_KEY). This script
#   1. packs projects/inline_calc (code, recipes, chat templates) and jinja-templates/gemma4 and copies it to the pod;
#   2. starts pod_remote.sh detached (nohup setsid, own log), so the job never depends on the SSH session;
#   3. polls over SSH (dropped connections are retried until the cap), then fetches R/out/FAMILY into LOCAL_OUT;
#   4. writes R/FETCHED. With SELF_STOP=1 the pod then stops itself (pod_remote.sh); without that marker it stops
#      itself FETCH_WAIT_MIN minutes after the job ends. The job itself is capped at MAX_MIN - 5 minutes on the pod.
#
#   FAMILY=gemma-e4b SSH_HOST=1.2.3.4 SSH_PORT=12345 LOCAL_OUT=runs_pod/gemma-e4b bash projects/inline_calc/pod_runner.sh
#
# Env: FAMILY (gemma-e4b, gpt-oss, gemma), SSH_HOST, SSH_PORT, LOCAL_OUT (required); MAX_MIN (90, minutes from the
# launch); SELF_STOP (1); FETCH_WAIT_MIN (20); POLL_S (60); SSH_KEY (~/.ssh/runpod_ed25519); REMOTE_DIR
# (/workspace/ic); PER_TIER (2); GC_MAX (512); GC_SMAX (256); BATCH (family default); MAX_NEW (family budget);
# EVAL_ON_GC_FAIL (0).
# Modes: DRY_RUN=1 prints every command and runs none; PACK_ONLY=1 builds the tarball locally and lists it;
# FETCH_ONLY=1 skips the upload and launch and only polls and fetches (after a sleep or an interrupted runner).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DRY_RUN="${DRY_RUN:-0}"
PACK_ONLY="${PACK_ONLY:-0}"
FETCH_ONLY="${FETCH_ONLY:-0}"
if [ "$DRY_RUN" != "1" ] && [ "$PACK_ONLY" != "1" ] && [ -z "${IC_CAFFEINATED:-}" ] \
  && command -v caffeinate > /dev/null 2>&1; then
  export IC_CAFFEINATED=1
  exec caffeinate -i bash "$HERE/$(basename "$0")" "$@"
fi

FAMILY="${FAMILY:?set FAMILY (gemma-e4b, gpt-oss, gemma)}"
case "$FAMILY" in gemma-e4b|gpt-oss|gemma) ;; *) echo "FAMILY must be gemma-e4b, gpt-oss or gemma"; exit 2 ;; esac
MAX_MIN="${MAX_MIN:-90}"
SELF_STOP="${SELF_STOP:-1}"
FETCH_WAIT_MIN="${FETCH_WAIT_MIN:-20}"
POLL_S="${POLL_S:-60}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/runpod_ed25519}"
R="${REMOTE_DIR:-/workspace/ic}"
PER_TIER="${PER_TIER:-2}"
GC_MAX="${GC_MAX:-512}"
GC_SMAX="${GC_SMAX:-256}"
BATCH="${BATCH:-}"
MAX_NEW="${MAX_NEW:-}"
EVAL_ON_GC_FAIL="${EVAL_ON_GC_FAIL:-0}"
for v in MAX_MIN SELF_STOP FETCH_WAIT_MIN POLL_S PER_TIER GC_MAX GC_SMAX EVAL_ON_GC_FAIL; do
  case "${!v}" in ''|*[!0-9]*) echo "$v must be a non-negative integer, got '${!v}'"; exit 2 ;; esac
done
for v in BATCH MAX_NEW; do
  case "${!v}" in *[!0-9]*) echo "$v must be empty or an integer, got '${!v}'"; exit 2 ;; esac
done
case "$R" in /*) ;; *) echo "REMOTE_DIR must be an absolute path"; exit 2 ;; esac
case "$R" in *[!A-Za-z0-9/_.-]*) echo "REMOTE_DIR may hold only letters, digits and / _ . -"; exit 2 ;; esac
ROUT="$R/out/$FAMILY"

ts() { date '+%F %T'; }
dry() { [ "$DRY_RUN" = "1" ]; }
x() {  # run a local command, or print it under DRY_RUN=1
  if dry; then printf '+'; printf ' %q' "$@"; printf '\n'; return 0; fi
  "$@"
}

pack() {  # pack TGZ: the code the pod needs, nothing else (no runs, data, checkpoints, caches or .git)
  local files
  files=$(cd "$REPO" && ls -d projects/inline_calc/*.py projects/inline_calc/*.sh projects/inline_calc/*.yaml \
    projects/inline_calc/README.md projects/inline_calc/chat_templates jinja-templates/gemma4) || return 1
  # shellcheck disable=SC2086  # word splitting of the file list is intended (paths have no spaces)
  x env COPYFILE_DISABLE=1 tar -czf "$1" -C "$REPO" --no-xattrs --exclude '__pycache__' --exclude '*.pyc' $files
}

if [ "$PACK_ONLY" = "1" ]; then
  TGZ="${PACK_OUT:-$(mktemp -d)/ic.tgz}"
  pack "$TGZ" || exit 1
  dry && exit 0
  tar -tzf "$TGZ"
  echo "$(tar -tzf "$TGZ" | grep -vc '/$') files, $(du -h "$TGZ" | cut -f1) -> $TGZ"
  exit 0
fi

SSH_HOST="${SSH_HOST:?set SSH_HOST (public IP of the pod, from SSH over exposed TCP)}"
# shellcheck disable=SC2153  # SSH_PORT comes from the environment
SSH_PORT="${SSH_PORT:?set SSH_PORT (external port mapped to 22 on the pod)}"
LOCAL_OUT="${LOCAL_OUT:?set LOCAL_OUT (local result directory)}"
case "$SSH_PORT" in ''|*[!0-9]*) echo "SSH_PORT must be a number"; exit 2 ;; esac
SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=20
          -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
DEST="root@$SSH_HOST"

alarm() { perl -e 'alarm shift; exec @ARGV' -- "$@"; }
rssh() {  # rssh TIMEOUT_S 'remote sh command': runs it on the pod (under DRY_RUN=1 prints it)
  if dry; then
    printf '+ ssh'; printf ' %q' "${SSH_OPTS[@]}" -p "$SSH_PORT" "$DEST"; printf " <<'REMOTE'\n%s\nREMOTE\n" "$2"
    return 0
  fi
  alarm "$1" ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "$DEST" "$2"
}
put() {  # put LOCAL REMOTE (scp; falls back to a cat pipe when the pod's sshd has no scp/sftp)
  x alarm 900 scp -q "${SSH_OPTS[@]}" -P "$SSH_PORT" "$1" "$DEST:$2" && return 0
  echo "$(ts) scp upload failed, trying ssh cat"
  alarm 900 ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "$DEST" "cat > '$2'" < "$1"
}
get() {  # get REMOTE LOCAL
  x alarm 900 scp -q "${SSH_OPTS[@]}" -P "$SSH_PORT" "$DEST:$1" "$2" && return 0
  echo "$(ts) scp download failed, trying ssh cat"
  alarm 900 ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "$DEST" "cat '$1'" > "$2"
}

x mkdir -p "$LOCAL_OUT"
if ! dry; then
  LOG="$LOCAL_OUT/runner.log"
  exec > >(tee -a "$LOG") 2>&1
fi

LAUNCHED=0
FETCHED=0
STATUS=""
T_START=$(date +%s)

fetch() {  # pack R/out/FAMILY on the pod (with pod.log), copy it here, unpack into LOCAL_OUT
  local out tmp
  out=$(rssh 240 "cd '$R/out' && { cp '$R/pod.log' '$FAMILY/pod.log' 2>/dev/null; true; } \
    && tar -czf '$R/fetch.tgz' '$FAMILY' && echo PACKED \$(find '$FAMILY' -type f | wc -l)" 2>&1)
  if dry; then echo "$out"; else
    echo "$out" | grep -q PACKED || { echo "$(ts) fetch: pack failed: $(echo "$out" | tail -3)"; return 1; }
  fi
  get "$R/fetch.tgz" "$LOCAL_OUT/.fetch.tgz" || { echo "$(ts) fetch: download failed"; return 1; }
  dry && return 0
  tmp=$(mktemp -d)
  if ! { tar -xzf "$LOCAL_OUT/.fetch.tgz" -C "$tmp" && cp -R "$tmp/$FAMILY/." "$LOCAL_OUT/"; }; then
    echo "$(ts) fetch: unpack failed"; return 1
  fi
  rm -rf "$tmp" "$LOCAL_OUT/.fetch.tgz"
  echo "$(ts) fetch: $(echo "$out" | grep PACKED) files -> $LOCAL_OUT"
}

release() {  # after a successful fetch: FETCHED lets pod_remote.sh stop the pod; stop it here if that wrapper is gone
  rssh 60 "touch '$R/FETCHED'" || { echo "$(ts) could not write FETCHED: the pod stops itself after ${FETCH_WAIT_MIN}m"; return 1; }
  [ "$SELF_STOP" = "1" ] || { echo "$(ts) == SELF_STOP=0: the pod keeps running and billing; stop it yourself =="; return 0; }
  local alive
  alive=$(rssh 60 "p=\$(cat '$R/pod_remote.pid' 2>/dev/null); [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null && echo ALIVE || echo GONE")
  dry && echo "$alive"
  if dry || [ "$alive" = "GONE" ] || [ "$STATUS" = "RUNNING" ]; then
    echo "$(ts) pod_remote.sh is gone or past its cap: stopping the pod from here"
    rssh 120 "bash '$R/repo/projects/inline_calc/pod_remote.sh' --stop '$R' >> '$R/pod.log' 2>&1"
  else
    echo "$(ts) == FETCHED written: pod_remote.sh stops the pod within ~15 s =="
  fi
}

# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$LAUNCHED" -eq 1 ] && [ "$FETCHED" -eq 0 ]; then
    echo "$(ts) == [cleanup] fetching what exists =="
    if fetch || { sleep 20; fetch; }; then
      case "$STATUS" in ''|RUNNING) ;; *) release ;; esac
    fi
    if [ -z "$STATUS" ] || [ "$STATUS" = "RUNNING" ]; then
      echo "$(ts) == the remote job is still running; it ends by its own cap (${MAX_MIN}m after launch) and the pod"
      echo "   stops ${FETCH_WAIT_MIN}m later. Collect the rest with FETCH_ONLY=1 and the same env. =="
    fi
  fi
  echo "$(ts) runner wall time: $(( ( $(date +%s) - T_START ) / 60 )) min"
  exit "$rc"
}
trap cleanup EXIT
trap 'echo "$(ts) == interrupted =="; exit 130' INT TERM

echo "$(ts) == inline_calc on RunPod: family=$FAMILY pod=$DEST:$SSH_PORT dir=$R cap=${MAX_MIN}m self_stop=$SELF_STOP =="
INFO=$(rssh 90 "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /workspace / 2>/dev/null | tail -n +2; \
  python3 -c 'import sys, torch; print(\"python\", sys.version.split()[0], \"torch\", torch.__version__, \"cuda\", torch.version.cuda)'; \
  echo runpodctl: \$(command -v runpodctl || echo missing); p=\$(cat '$R/pod_remote.pid' 2>/dev/null); \
  [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null && echo JOB_RUNNING; true")
RC=$?
echo "$INFO"
if [ "$RC" -ne 0 ] && ! dry; then
  echo "$(ts) == pod not reachable over SSH (rc=$RC) =="
  exit 3
fi

if [ "$FETCH_ONLY" = "1" ]; then
  echo "$(ts) == FETCH_ONLY: no upload, no launch =="
  LAUNCHED=1
elif echo "$INFO" | grep -qx JOB_RUNNING; then
  echo "$(ts) == a job is already running on this pod: polling it instead of launching another =="
  LAUNCHED=1
else
  if dry; then TGZ="/tmp/<tmpdir>/ic.tgz"; else TGZ="$(mktemp -d)/ic.tgz"; fi
  pack "$TGZ" || exit 1
  rssh 60 "mkdir -p '$R'" || exit 1
  put "$TGZ" "$R/ic.tgz" || exit 1
  x rm -f "$TGZ"
  ENVS="PER_TIER=$PER_TIER GC_MAX=$GC_MAX GC_SMAX=$GC_SMAX BATCH=$BATCH MAX_NEW=$MAX_NEW EVAL_ON_GC_FAIL=$EVAL_ON_GC_FAIL"
  ENVS="$ENVS MAX_MIN=$MAX_MIN SELF_STOP=$SELF_STOP FETCH_WAIT_MIN=$FETCH_WAIT_MIN"
  OUTL=$(rssh 120 "set -e; rm -rf '$R/repo'; mkdir -p '$R/repo' '$ROUT'; tar --no-same-owner -xzf '$R/ic.tgz' -C '$R/repo'; \
    rm -f '$ROUT/DONE' '$R/FETCHED' '$R/pod_remote.pid'; cd '$R/repo/projects/inline_calc'; \
    $ENVS nohup setsid bash pod_remote.sh '$FAMILY' '$R' > '$R/pod.log' 2>&1 < /dev/null & \
    sleep 3; echo LAUNCHED \$(cat '$R/pod_remote.pid' 2>/dev/null)")
  echo "$OUTL"
  if ! dry && ! echo "$OUTL" | grep -q '^LAUNCHED [0-9]'; then
    echo "$(ts) == launch failed =="
    exit 1
  fi
  LAUNCHED=1
  T_START=$(date +%s)
fi

DEADLINE=$(( T_START + MAX_MIN * 60 + 120 ))  # the pod caps the job at MAX_MIN - 5 minutes
FAILS=0
while true; do
  if dry; then
    echo "+ sleep $POLL_S  # poll until STATUS is not RUNNING or the cap"
  else
    sleep "$POLL_S"
  fi
  OUTP=$(rssh 90 "O='$ROUT'; [ -f \"\$O/progress.log\" ] && tail -n 4 \"\$O/progress.log\"; \
    for f in \"\$O\"/eval_*.log \"\$O/gpucheck.log\"; do [ -s \"\$f\" ] && \
      echo \"\$(basename \"\$f\"): \$(grep -v '^[[:space:]]*\$' \"\$f\" | tail -n 1 | cut -c1-220)\"; done; \
    p=\$(cat '$R/pod_remote.pid' 2>/dev/null); \
    if [ -s \"\$O/DONE\" ]; then echo \"STATUS=\$(cat \"\$O/DONE\")\"; \
    elif [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null; then echo STATUS=RUNNING; else echo STATUS=GONE; fi" 2>&1)
  RC=$?
  if dry; then echo "$OUTP"; STATUS="done"; break; fi
  MIN=$(( ( $(date +%s) - T_START ) / 60 ))
  if [ "$RC" -ne 0 ] || ! echo "$OUTP" | grep -q '^STATUS='; then
    FAILS=$(( FAILS + 1 )); echo "$(ts) [+${MIN}m] poll failed ($FAILS in a row): $(echo "$OUTP" | tail -1)"
  else
    FAILS=0
    echo "$(ts) [+${MIN}m] ----"; echo "$OUTP"
    STATUS=$(echo "$OUTP" | sed -n 's/^STATUS=//p' | tail -1)
    [ "$STATUS" != "RUNNING" ] && { echo "$(ts) == remote job ended: $STATUS =="; break; }
  fi
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "$(ts) == cap reached (${MAX_MIN}m): fetching what exists (finished problems are in the JSONL files) =="
    break
  fi
done

for i in 1 2 3; do
  fetch && { FETCHED=1; break; }
  dry && break
  echo "$(ts) fetch attempt $i failed"; sleep 30
done
if [ "$FETCHED" -eq 1 ]; then
  release
  if [ "$SELF_STOP" = "1" ]; then  # a pod that stopped itself no longer answers
    if dry; then echo "+ sleep 60"; else sleep 60; fi
    if ! dry && TAIL=$(rssh 40 "tail -n 3 '$R/pod.log'" 2>/dev/null); then
      echo "$(ts) == WARNING: the pod still answers 60 s after the release; check it in the RunPod console =="
      echo "$TAIL"
    else
      echo "$(ts) == pod no longer answers over SSH (stopped) =="
    fi
  fi
else
  echo "$(ts) == results not fetched: they stay in $ROUT on the pod; the pod stops itself ${FETCH_WAIT_MIN}m after"
  echo "   the job ends. Retry with FETCH_ONLY=1 (restart the pod first if it has stopped; /workspace survives a stop"
  echo "   only when it is the pod's volume). =="
  exit 1
fi
[ -f "$LOCAL_OUT/DONE" ] && echo "$(ts) DONE: $(cat "$LOCAL_OUT/DONE")"
exit 0
