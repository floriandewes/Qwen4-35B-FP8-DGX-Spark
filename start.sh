#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B-FP8 with TensorFold on port 8891 (accessible from any LAN).
#
# Usage: ./start.sh [restart] [extra tensorfold serve args]
#   ./start.sh                         # start in background on 0.0.0.0:8891
#   ./start.sh restart                 # stop, then start again
#   ./start.sh restart --parallel 2 --context 65536
#   DRY_RUN=1 ./start.sh               # print the docker command and exit
#   SMOKE=1 ./start.sh                 # also send one completion, which loads the weights
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

# A trailing slash makes "$HF_CACHE/"* miss the snapshot, so start.sh would bind-mount
# only that directory. Hub weights are symlinks into ../blobs and that mount cannot see them.
HF_CACHE="${HF_CACHE%/}"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
# The listener opens after the layers are read. That read is still going at 10 minutes,
# so a 600s models wait exits before the smoke test. This covers a cold load.
WAIT_TIMEOUT="${WAIT_TIMEOUT:-5400}"
# Boot loads the weights before /v1/models answers. The curl stays up through that load.
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-2700}"
# SMOKE=1 sends one chat completion after the API answers. SMOKE=0 skips that chat.
# Weights are already loaded. POST /admin/park is what sheds them.
SMOKE="${SMOKE:-0}"
[[ "$SMOKE" == 0 || "$SMOKE" == 1 ]] || die "SMOKE must be 0 or 1, not $SMOKE"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac
show_park_token() { log "park token: $TF_PARK_TOKEN"; }
trap show_park_token EXIT

# Shed this recipe through the park API and leave the processes up. Prints the HTTP status.
memguard_park() {
  local token="${TF_PARK_TOKEN:-}" auth=() nodes="" body code="" attempt part
  [[ -z "$token" ]] || auth=(-H "Authorization: Bearer $token")
  local parts=()
  IFS=',' read -ra parts <<< "${TF_PARK_NODES:-spark-sgta,spark-s0}"
  for part in "${parts[@]}"; do
    part="${part//[[:space:]]/}"
    [[ -n "$part" ]] || continue
    [[ -z "$nodes" ]] || nodes+=","
    nodes+="\"$part\""
  done
  body="{\"nodes\":[${nodes}],\"holder\":\"memguard\"}"
  for attempt in 1 2 3 4 5; do
    code=$(curl -sS -m 180 -o /dev/null -w "%{http_code}" -X POST "${auth[@]}" \
      -H "Content-Type: application/json" -d "$body" \
      "http://127.0.0.1:${PORT}/admin/park" || true)
    [[ "$code" == 200 ]] && { printf "%s" "$code"; return 0; }
    [[ "$code" == 503 || "$code" == 409 ]] || break
    sleep 3
  done
  printf "%s" "${code:-000}"
}
at_least() { python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$1" "$2"; }
mem_here_gib() { awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo; }

# Sample this Spark. Under the floor, park the weights and leave the container up.
# ./stop.sh only if the shed does not bring MemAvailable back.
start_memguard() {
  [[ "${MEMGUARD:-1}" == 1 ]] || return 0
  if (( DRY )); then
    log "Memory guard: under ${MEMGUARD_FLOOR_GIB} GiB for ${MEMGUARD_HOLD_S} s, park the weights and leave the container up. ./stop.sh only if memory stays under the floor."
    return 0
  fi
  mkdir -p "$STATE_DIR"
  ( trap - EXIT
    under=0
    while sleep "$MEMGUARD_INTERVAL_S"; do
      [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == true ]] || exit 0
      here=$(mem_here_gib)
      if [[ -n "$here" ]] && ! at_least "$here" "$MEMGUARD_FLOOR_GIB"; then
        under=$(( under + MEMGUARD_INTERVAL_S ))
      else
        under=0
        continue
      fi
      (( under >= MEMGUARD_HOLD_S )) || continue
      printf '%s [memguard] %s GiB available, under the %s GiB floor for %s s; parking the weights\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$here" "$MEMGUARD_FLOOR_GIB" "$MEMGUARD_HOLD_S"
      code=$(memguard_park)
      sleep 5
      here=$(mem_here_gib)
      if [[ -n "$here" ]] && at_least "$here" "$MEMGUARD_FLOOR_GIB"; then
        printf '%s [memguard] parked (http %s); memory %s GiB; container stays up\n' \
          "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$code" "$here"
        under=0
        continue
      fi
      printf '%s [memguard] still under the floor after park (http %s: %s GiB); stopping the container\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$code" "${here:-?}"
      MEMGUARD=0 "$PWD/stop.sh" >/dev/null 2>&1 || true
      exit 0
    done
  ) </dev/null >> "$STATE_DIR/memguard.log" 2>&1 &
  log "Memory guard on (pid $!, log $STATE_DIR/memguard.log). Under ${MEMGUARD_FLOOR_GIB} GiB for ${MEMGUARD_HOLD_S} s the weights are parked; ./stop.sh only if that does not free the floor."
}

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
USER_ARGS=("$@")

SERVE_ARGS=(
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --context "$CONTEXT"
  --kv-cache "$KV_DTYPE"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --backend cuda
)
if [[ -n "${PROMPT_CACHE_GIB:-}" ]]; then SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB"); fi
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ "$DRAFTS" == 1 ]] || SERVE_ARGS+=(--no-drafts)
if [[ "${VISION:-1}" == 1 ]]; then SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES"); fi

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

command -v docker >/dev/null || die "docker is not installed"
if (( ! DRY )); then
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Docker image '$IMAGE' not found locally. Build it first with: ./scripts/rebuild.sh"
fi
mkdir -p "$STATE_DIR"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "starting"), port $PORT)."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

# Resolve local model path (MODEL_DIR -> HF hub cache -> $HOME/models/hf/<repo_name>)
SNAPSHOT_DIR=""
if [[ -n "${MODEL_DIR:-}" ]]; then
  SNAPSHOT_DIR="$MODEL_DIR"
else
  MODEL_CACHE_DIR="$HF_CACHE/hub/models--${MODEL_ID//\//--}"
  if [[ -d "$MODEL_CACHE_DIR/snapshots" ]]; then
    SNAPSHOT_DIR="$(find "$MODEL_CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  fi
  if [[ -z "$SNAPSHOT_DIR" && -f "$HOME/models/hf/${MODEL_ID##*/}/config.json" ]]; then
    SNAPSHOT_DIR="$HOME/models/hf/${MODEL_ID##*/}"
  fi
fi
[[ -n "$SNAPSHOT_DIR" && -f "$SNAPSHOT_DIR/config.json" ]] || die "Model $MODEL_ID not found in $HF_CACHE or $HOME/models/hf/${MODEL_ID##*/}. Run: hf download $MODEL_ID (or set MODEL_DIR=/path/to/model)"

if [[ "${RANK_PACK:-1}" == "1" ]]; then
  if [[ -z "${RANK_PACK_DIR:-}" ]]; then
    RANK_PACK_DIR="${SNAPSHOT_DIR%/}.tfrank"
  fi
  if (( ! DRY )); then
    mkdir -p "$RANK_PACK_DIR"
  fi
fi

EXTRA_MOUNTS=()
if [[ "$SNAPSHOT_DIR" == "$HF_CACHE/"* ]]; then
  REL_MODEL_PATH="${SNAPSHOT_DIR#$HF_CACHE/}"
  CONTAINER_MODEL_PATH="/huggingface/$REL_MODEL_PATH"
else
  EXTRA_MOUNTS+=(-v "$SNAPSHOT_DIR:/model:ro")
  CONTAINER_MODEL_PATH="/model"
fi
# If checkpoint lacks tokenizer.json or chat_template.jinja (e.g. tiktoken-only Qwen4/Cyber-Frost), copy from Qwen4's tokenizer-compat/.
if [[ ! -f "$SNAPSHOT_DIR/tokenizer.json" ]]; then
  FALLBACK_TOK=""
  if [[ -f "$SNAPSHOT_DIR/tokenizer-compat/tokenizer.json" ]]; then
    FALLBACK_TOK="$(readlink -f "$SNAPSHOT_DIR/tokenizer-compat/tokenizer.json")"
  else
    FALLBACK_TOK="$(find "$HF_CACHE/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" -maxdepth 3 -name tokenizer.json 2>/dev/null | head -n 1 || true)"
    [[ -n "$FALLBACK_TOK" ]] && FALLBACK_TOK="$(readlink -f "$FALLBACK_TOK")"
  fi
  if [[ -n "$FALLBACK_TOK" && -f "$FALLBACK_TOK" ]]; then
    cp "$FALLBACK_TOK" "$SNAPSHOT_DIR/tokenizer.json" 2>/dev/null || EXTRA_MOUNTS+=(-v "$FALLBACK_TOK:$CONTAINER_MODEL_PATH/tokenizer.json:ro")
  fi
fi
if [[ ! -f "$SNAPSHOT_DIR/chat_template.jinja" ]] && ! grep -q '"chat_template"' "$SNAPSHOT_DIR/tokenizer_config.json" 2>/dev/null; then
  FALLBACK_TPL=""
  if [[ -f "$SNAPSHOT_DIR/tokenizer-compat/chat_template.jinja" ]]; then
    FALLBACK_TPL="$(readlink -f "$SNAPSHOT_DIR/tokenizer-compat/chat_template.jinja")"
  else
    FALLBACK_TPL="$(find "$HF_CACHE/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" -maxdepth 3 -name chat_template.jinja 2>/dev/null | head -n 1 || true)"
    [[ -n "$FALLBACK_TPL" ]] && FALLBACK_TPL="$(readlink -f "$FALLBACK_TPL")"
  fi
  if [[ -n "$FALLBACK_TPL" && -f "$FALLBACK_TPL" ]]; then
    cp "$FALLBACK_TPL" "$SNAPSHOT_DIR/chat_template.jinja" 2>/dev/null || true
  fi
fi

if (( ! DRY )) && [[ "$MODE" == restart ]] && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  ./stop.sh
fi

# DFlash2 external drafter is single-GPU only and incompatible with TF_FLASHNEXT_DECODE_GRAPH=1.
USE_DFLASH=0
if [[ "${DFLASH:-1}" == "1" ]]; then
  IS_TP=0
  for (( i=0; i<${#USER_ARGS[@]}; i++ )); do
    if [[ "${USER_ARGS[$i]}" == "--tp" ]] && (( i + 1 < ${#USER_ARGS[@]} )) && [[ "${USER_ARGS[$((i+1))]}" != "1" ]]; then
      IS_TP=1
    elif [[ "${USER_ARGS[$i]}" == --tp=* ]] && [[ "${USER_ARGS[$i]#--tp=}" != "1" ]]; then
      IS_TP=1
    fi
  done
  if (( IS_TP )); then
    log "Multi-GPU --tp detected; using built-in MTP drafter (DFlash2 is single-GPU only)."
  else
    USE_DFLASH=1
    DECODE_GRAPH=0
  fi
fi

# shellcheck source=scripts/park-peers.sh
source ./scripts/park-peers.sh
park_peers

DOCKER_CMD=(
  docker run -d
  --name "$CONTAINER_NAME"
  --gpus all
  --ipc=host
  --network host
  --restart unless-stopped
  --entrypoint tensorfold-native
  -v "$HF_CACHE:/huggingface:ro"
  "${EXTRA_MOUNTS[@]}"
  -e "HF_HOME=/huggingface"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=$MEMORY_RESERVE_GIB"
  # Unset, the loader re-reads each layer from the USB disk (about 38 GiB a layer).
  # Mapped reads fault each safetensors byte once.
  -e "TF_LOAD_DIRECT=0"
  -e "TF_PARK_BOOT=${TF_PARK_BOOT:-0}"
  -e "TF_PARK_TOKEN=${TF_PARK_TOKEN}"
  -e "TF_PARK_HOLDER=${TF_PARK_HOLDER:-qwen}"
  -e "TF_PARK_NODES=${TF_PARK_NODES:-spark-sgta,spark-s0}"
  -e "TF_PARK_PEERS=${TF_PARK_PEERS:-}"
  -e "TF_PARK_AUTO=${TF_PARK_AUTO:-1}"
  -e "TF_FLASHNEXT_KV_PAGES=$KV_PAGES"
  -e "TF_FLASHNEXT_KV_PAGES_ALL=$KV_PAGES_ALL"
  -e "TF_FLASHNEXT_CONFIDENCE=$MTP_CONFIDENCE"
  -e "TF_FLASHNEXT_DRAFTS=$MTP_DRAFTS"
  -e "TF_FLASHNEXT_DRAFTS_GREEDY=$MTP_DRAFTS_GREEDY"
  -e "TF_FLASHNEXT_GRAPH_TAIL=$GRAPH_TAIL"
  -e "TF_FLASHNEXT_DECODE_GRAPH=$DECODE_GRAPH"
  -e "TF_FLASHNEXT_WINDOW_GRAPH_PARITY=$WINDOW_GRAPH_PARITY"
  -e "TF_FLASHNEXT_GATHER_EARLY=$GATHER_EARLY"
  -e "TF_FLASHNEXT_PREFILL_MTP_LEAN=$PREFILL_MTP_LEAN"
  -e "TF_FLASHNEXT_GDN_CHAIN_TPR=$GDN_CHAIN_TPR"
  -e "TF_FLASHNEXT_WARM_AHEAD=$WARM_AHEAD"
  -e "TF_FLASHNEXT_FUSED_SPLIT=$FUSED_SPLIT"
  -e "TF_FLASHNEXT_ATTN_LANES=$ATTN_LANES"
  -e "TF_FLASHNEXT_DENSE_FP8=$DENSE_FP8"
  -e "TF_FLASHNEXT_HC_FP8=$HC_FP8"
  -e "TF_FLASHNEXT_HEAD_FP8=$HEAD_FP8"
  -e "TF_FLASHNEXT_POOLED_FP8=${POOLED_FP8:-1}"
  -e "TF_FLASHNEXT_MOE_DECODE_FP8=${MOE_DECODE_FP8:-1}"
  -e "TF_QMMF_HALF_BN=$QMMF_HALF_BN"
  -e "TF_FLASHNEXT_CHUNK=$CHUNK"
  -e "TENSORFOLD_PREFILL_SHARE=$PREFILL_SHARE"
)
if [[ "${RANK_PACK:-1}" == "1" ]]; then
  DOCKER_CMD+=(
    -v "$RANK_PACK_DIR:/rankpack:rw"
    -e "TF_FLASHNEXT_RANK_PACK=/rankpack"
    -e "TF_FLASHNEXT_RANK_PACK_WRITE=${RANK_PACK_WRITE:-1}"
    -e "TF_FLASHNEXT_RANK_PACK_THREADS=${RANK_PACK_THREADS:-8}"
    -e "TF_FLASHNEXT_RANK_PACK_VERIFY=${RANK_PACK_VERIFY:-0}"
  )
fi
if [[ -n "${PREFILL_BUDGET:-}" ]]; then
  DOCKER_CMD+=(-e "TENSORFOLD_PREFILL_BUDGET=$PREFILL_BUDGET")
fi
if [[ -n "${LOOP_PASSES:-}" ]]; then
  case "$LOOP_PASSES" in
    1|2|3) ;;
    *) die "Invalid LOOP_PASSES=$LOOP_PASSES (expected: 1, 2, or 3)" ;;
  esac
fi
if [[ "${LOOP_PASSES:-1}" != "1" ]] || [[ -n "${LOOP_DIR:-}" ]]; then
  if [[ -n "${LOOP_DIR:-}" ]]; then
    RESOLVED_LOOP_DIR="$LOOP_DIR"
    if [[ "$RESOLVED_LOOP_DIR" == "$HF_CACHE/"* ]]; then
      RESOLVED_LOOP_DIR="/huggingface/${RESOLVED_LOOP_DIR#$HF_CACHE/}"
    fi
  else
    RESOLVED_LOOP_DIR="/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${LOOP_PASSES}"
  fi
  DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_DIR=$RESOLVED_LOOP_DIR")
  if [[ -n "${LOOP_PASSES:-}" ]]; then
    DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_PASSES=$LOOP_PASSES")
  fi
  if [[ -n "${LOOP_CD_OMEGA:-}" ]]; then
    DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_CD_OMEGA=$LOOP_CD_OMEGA")
  fi
fi
if (( USE_DFLASH )); then
  HOST_DFLASH_DIR=""
  if [[ -n "${DFLASH_DIR:-}" ]]; then
    HOST_DFLASH_DIR="$DFLASH_DIR"
  else
    DFLASH_CACHE_DIR="$HF_CACHE/hub/models--${DFLASH_MODEL//\//--}"
    if [[ -d "$DFLASH_CACHE_DIR/snapshots" ]]; then
      HOST_DFLASH_DIR="$(find "$DFLASH_CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    fi
    if [[ -z "$HOST_DFLASH_DIR" && -f "$HOME/models/hf/${DFLASH_MODEL##*/}/config.json" ]]; then
      HOST_DFLASH_DIR="$HOME/models/hf/${DFLASH_MODEL##*/}"
    fi
    if [[ -z "$HOST_DFLASH_DIR" ]] && (( ! DRY )); then
      log "DFlash2 drafter $DFLASH_MODEL not found locally; downloading..."
      if command -v hf >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 hf download "$DFLASH_MODEL" --max-workers 4
      elif command -v huggingface-cli >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 huggingface-cli download "$DFLASH_MODEL" --max-workers 4
      else
        die "DFlash2 drafter $DFLASH_MODEL not found and neither 'hf' nor 'huggingface-cli' is installed."
      fi
      if [[ -d "$DFLASH_CACHE_DIR/snapshots" ]]; then
        HOST_DFLASH_DIR="$(find "$DFLASH_CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
      fi
    fi
  fi
  [[ -n "$HOST_DFLASH_DIR" && -f "$HOST_DFLASH_DIR/config.json" ]] || die "DFlash2 drafter not found (${DFLASH_DIR:-$DFLASH_MODEL}). Run: hf download $DFLASH_MODEL"
  if [[ "$HOST_DFLASH_DIR" == "$SNAPSHOT_DIR/"* ]]; then
    CONTAINER_DFLASH_PATH="${CONTAINER_MODEL_PATH}/${HOST_DFLASH_DIR#$SNAPSHOT_DIR/}"
  elif [[ "$HOST_DFLASH_DIR" == "$HF_CACHE/"* ]]; then
    CONTAINER_DFLASH_PATH="/huggingface/${HOST_DFLASH_DIR#$HF_CACHE/}"
  else
    DOCKER_CMD+=(-v "$HOST_DFLASH_DIR:/dflash2:ro")
    CONTAINER_DFLASH_PATH="/dflash2"
  fi
  DOCKER_CMD+=(-e "TF_FLASHNEXT_TAP=${DFLASH_TAP:-6}")
  SERVE_ARGS+=(--drafter "$CONTAINER_DFLASH_PATH")
fi
DOCKER_CMD+=(
  "$IMAGE"
  serve "$CONTAINER_MODEL_PATH" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}"
)

if (( DRY )); then
  start_memguard
  printf 'DRY_RUN: %q ' "${DOCKER_CMD[@]}"; echo
  exit 0
fi

if (( ! DRY )) && [[ "${DROP_CACHES:-1}" == "1" ]]; then
  sudo -n sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

log "Starting $CONTAINER_NAME ($MODEL_ID) on $HOST:$PORT..."
"${DOCKER_CMD[@]}" >/dev/null
start_memguard

log "Waiting for $URL/v1/models (timeout ${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
next_note=$((SECONDS + 60))
until curl -sf --max-time 3 "$URL/v1/models" >/dev/null 2>&1; do
  if ! running; then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "$CONTAINER_NAME exited unexpectedly"
  fi
  if (( SECONDS >= deadline )); then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "Timed out waiting for $URL/v1/models"
  fi
  if (( SECONDS >= next_note )); then
    last=$(docker logs --tail 1 "$CONTAINER_NAME" 2>&1 | tr -d "\r" || true)
    log "still loading ($((deadline - SECONDS))s left) ${last}"
    next_note=$((SECONDS + 60))
  fi
  sleep 2
done

log "Ready! Model $(served_name) is serving at http://0.0.0.0:$PORT/v1"
SERVED=$(served_name || echo "$SERVED_NAME")
if [[ "$SMOKE" == 1 ]]; then
log "Smoke test: one chat completion (up to ${SMOKE_TIMEOUT}s)"
body="{\"model\": \"$SERVED\", \"max_tokens\": 16, \"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(curl -s --max-time "$SMOKE_TIMEOUT" "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  die "the smoke test request failed; the server is still running"
fi
else
  log "SMOKE=0: no completion, so the weights stay on disk."
fi
