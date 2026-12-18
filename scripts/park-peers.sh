#!/usr/bin/env bash
# Before this recipe loads weights, park any other recipe that is up.
# One model is served at a time: a peer that is mid-request is waited out
# (its 503 Retry-After), then both of its ranks are parked together.
# The park token is never printed.

park_peers_fail() {
  if declare -F die >/dev/null; then
    die "$*"
  elif declare -F fail >/dev/null; then
    fail E_MEMORY "$*"
  else
    printf '[park] ERROR: %s\n' "$*" >&2
    exit 1
  fi
}

park_peers_log() {
  if declare -F log >/dev/null; then
    log "$*"
  else
    printf '[park] %s\n' "$*"
  fi
}

# name port token holder wait_s
park_peer() {
  local name="$1" port="$2" token="$3" holder="$4" wait_s="$5"
  local url="http://127.0.0.1:${port}"
  local code
  code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 3 "$url/health" 2>/dev/null || true)
  [[ "$code" == "200" ]] || return 0
  if [[ -z "$token" ]]; then
    park_peers_fail "park handshake: $name is up on port $port and TF_PARK_TOKEN is empty, so it cannot be parked"
  fi
  local deadline=$((SECONDS + wait_s))
  local hdr body gen mask retry
  while (( SECONDS < deadline )); do
    hdr=$(mktemp)
    body=$(mktemp)
    code=$(curl -sS -D "$hdr" -o "$body" -w '%{http_code}' --max-time 15 \
      -H "Authorization: Bearer ${token}" \
      "$url/admin/resident" 2>/dev/null || true)
    if [[ "$code" == "404" ]]; then
      rm -f "$hdr" "$body"
      park_peers_fail "park handshake: $name on port $port is up and has no park API; stop it before this recipe loads weights"
    fi
    if [[ "$code" == "401" ]]; then
      rm -f "$hdr" "$body"
      park_peers_fail "park handshake: $name on port $port rejected the park token"
    fi
    if [[ "$code" != "200" ]]; then
      rm -f "$hdr" "$body"
      sleep 5
      continue
    fi
    # A missing generating field is not a request in flight. DeepSeek's resident
    # route reports resident_mask only, so defaulting that field to busy waits
    # forever on a parked peer. A zero mask is already parked.
    gen=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); g=d.get("generating"); print("" if g is None else g)' "$body")
    mask=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("resident_mask", 1))' "$body")
    rm -f "$hdr" "$body"
    if [[ "$mask" =~ ^[0-9]+$ ]] && (( (mask & 3) == 0 )); then
      park_peers_log "park handshake: $name on port $port is already parked"
      return 0
    fi
    if [[ -n "$gen" && "$gen" != "0" ]]; then
      park_peers_log "park handshake: $name on port $port is serving a request; waiting"
      sleep 5
      continue
    fi
    hdr=$(mktemp)
    body=$(mktemp)
    code=$(curl -sS -D "$hdr" -o "$body" -w '%{http_code}' --max-time 600 \
      -H "Authorization: Bearer ${token}" \
      -H 'Content-Type: application/json' \
      -d "{\"nodes\":[\"spark-sgta\",\"spark-s0\"],\"holder\":\"${holder}\"}" \
      "$url/admin/park" 2>/dev/null || true)
    retry=$(awk 'tolower($1)=="retry-after:" {gsub(/\r/, "", $2); print $2}' "$hdr")
    retry=${retry:-5}
    if [[ "$code" == "503" ]]; then
      park_peers_log "park handshake: $name on port $port is busy; retry in ${retry}s"
      rm -f "$hdr" "$body"
      sleep "$retry"
      continue
    fi
    if [[ "$code" == "200" ]]; then
      mask=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("resident_mask", "?"))' "$body")
      rm -f "$hdr" "$body"
      { [[ "$mask" =~ ^[0-9]+$ ]] && (( (mask & 3) == 0 )); } || park_peers_fail "park handshake: $name park left resident_mask=$mask"
      park_peers_log "park handshake: parked $name on port $port (both ranks)"
      return 0
    fi
    rm -f "$hdr" "$body"
    park_peers_log "park handshake: $name on port $port returned HTTP $code; retrying"
    sleep 5
  done
  park_peers_fail "park handshake: $name on port $port was still busy after ${wait_s}s"
}

park_peers() {
  local token="${TF_PARK_TOKEN:-}"
  local self="${TF_PARK_HOLDER:-}"
  local wait_s="${TF_PARK_WAIT_S:-3600}"
  local spec name port
  local -a peers=(glm:8888 inkling:8889 deepseek:8890 qwen:8891)
  for spec in "${peers[@]}"; do
    name="${spec%%:*}"
    port="${spec##*:}"
    [[ "$name" == "$self" || "$port" == "${PORT:-}" ]] && continue
    if [[ "${DRY_RUN:-0}" == 1 || "${DRY:-0}" == 1 ]]; then
      park_peers_log "park handshake: would park $name on port $port when it is resident and idle"
      continue
    fi
    park_peer "$name" "$port" "$token" "$self" "$wait_s"
  done
}
