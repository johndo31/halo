#!/bin/bash
# Pod side of pod_runner.sh. Started detached (nohup setsid) so it never depends on an SSH session:
#   1. runs remote_checks.sh FAMILY R/out/FAMILY under a wall-time cap of MAX_MIN - 5 minutes;
#   2. makes sure R/out/FAMILY/DONE exists (done, skipped, env-fail, timeout or failed);
#   3. SELF_STOP=1: waits up to FETCH_WAIT_MIN minutes for R/FETCHED (written by pod_runner.sh after it has the
#      results), then stops its own pod, so billing ends even if the local machine sleeps. Nothing is uploaded
#      anywhere; results the runner did not fetch stay in R on this pod's disk (/workspace survives a stop when it
#      is the pod's volume).
#
#   bash pod_remote.sh FAMILY R         (env: MAX_MIN 90, SELF_STOP 1, FETCH_WAIT_MIN 20, HF_HOME R/hf, and the
#                                        env of remote_checks.sh)
#   bash pod_remote.sh --stop R         (stop this pod now; used by pod_runner.sh when this wrapper is gone)
set -u
ts() { date '+%F %T'; }
log() { echo "$(ts) [pod] $*"; }

# A non-interactive SSH session does not carry the pod's environment (pod id, pod-scoped API key); RunPod writes it
# to /etc/rp_environment, and PID 1 has it in any case.
if [ -r /etc/rp_environment ]; then
  # shellcheck disable=SC1091
  . /etc/rp_environment
fi
for v in RUNPOD_POD_ID RUNPOD_API_KEY; do
  if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
    val=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p" | head -1)
    [ -n "$val" ] && export "$v=$val"
  fi
done

stop_pod() {
  sync
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    log "SELF-STOP NOT POSSIBLE: RUNPOD_POD_ID unknown. Stop the pod in the RunPod console."
    return 1
  fi
  if command -v runpodctl > /dev/null 2>&1; then
    log "stopping pod $RUNPOD_POD_ID with runpodctl"
    runpodctl stop pod "$RUNPOD_POD_ID" && return 0   # the in-pod form in RunPod's docs (runpodctl 1.x)
    runpodctl pod stop "$RUNPOD_POD_ID" && return 0   # runpodctl 2.x
    log "runpodctl could not stop the pod"
  else
    log "runpodctl not found in this pod"
  fi
  if [ -n "${RUNPOD_API_KEY:-}" ] && command -v curl > /dev/null 2>&1; then
    log "stopping pod $RUNPOD_POD_ID through the REST API with the pod's own key"
    curl -fsS -m 60 -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" \
      "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" && return 0
  fi
  log "SELF-STOP FAILED: the pod keeps billing. Stop pod $RUNPOD_POD_ID in the RunPod console."
  return 1
}

if [ "${1:-}" = "--stop" ]; then
  stop_pod
  exit $?
fi

FAMILY="$1"
R="$2"
OUT="$R/out/$FAMILY"
MAX_MIN="${MAX_MIN:-90}"
SELF_STOP="${SELF_STOP:-1}"
FETCH_WAIT_MIN="${FETCH_WAIT_MIN:-20}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
export HF_HOME="${HF_HOME:-$R/hf}"
# Pod images run pip as root into the system Python (PEP 668 on Ubuntu 24.04 images).
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$OUT" "$HF_HOME"
echo $$ > "$R/pod_remote.pid"

JOB_S=$(( MAX_MIN * 60 - 300 ))   # 5 minutes kept for the fetch
[ "$JOB_S" -lt 600 ] && JOB_S=600
log "family=$FAMILY pod=${RUNPOD_POD_ID:-unknown} job cap ${JOB_S}s self_stop=$SELF_STOP fetch_wait=${FETCH_WAIT_MIN}m"
log "runpodctl: $(command -v runpodctl || echo missing); HF_HOME=$HF_HOME"
df -h "$R" 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1

# timeout signals its whole process group (the Python steps and the GPU sampler included).
timeout -k 60 "$JOB_S" bash remote_checks.sh "$FAMILY" "$OUT" >> "$OUT/remote.log" 2>&1
RC=$?
log "remote_checks.sh rc=$RC"
if [ ! -s "$OUT/DONE" ]; then
  if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
    echo "timeout" > "$OUT/DONE"
  else
    echo "failed rc=$RC" > "$OUT/DONE"
  fi
fi
log "DONE: $(cat "$OUT/DONE")"
sync

if [ "$SELF_STOP" != "1" ]; then
  log "SELF_STOP=$SELF_STOP: the pod keeps running (and billing)"
  rm -f "$R/pod_remote.pid"
  exit 0
fi
END=$(( $(date +%s) + FETCH_WAIT_MIN * 60 ))
while [ ! -e "$R/FETCHED" ] && [ "$(date +%s)" -lt "$END" ]; do
  sleep 15
done
if [ -e "$R/FETCHED" ]; then
  log "results fetched"
else
  log "no FETCHED marker after ${FETCH_WAIT_MIN}m: stopping anyway (results stay in $OUT on this pod's disk)"
fi
rm -f "$R/pod_remote.pid"
stop_pod
