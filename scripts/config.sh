#!/usr/bin/env bash
# Configuration defaults for Qwen4-35B-A3B-FP8 on TensorFold (overridable via ./.env or environment)

[[ -f ./.env ]] && { set -a; source ./.env; set +a; }

IMAGE="${IMAGE:-tensorfold:source}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-fp8}"

# Optional Cyber-Frost variant: 0 (default, Qwen4-35B-A3B) | 1 (Blackfrost-AI/Cyber-Frost-35B-FP8)
CYBER="${CYBER:-0}"
# Model precision: fp8 (default) | bf16 (opt-in, ignored when CYBER=1)
MODEL_PRECISION="${MODEL_PRECISION:-fp8}"
if [[ "$CYBER" == "1" ]]; then
  MODEL_ID="${MODEL_ID:-Blackfrost-AI/Cyber-Frost-35B-FP8}"
  SERVED_NAME="${SERVED_NAME:-Cyber-Frost-35B-FP8}"
  DFLASH_MODEL="${DFLASH_MODEL:-Blackfrost-AI/Cyber-Frost-35B-DFlash2}"
else
  case "$MODEL_PRECISION" in
    fp8)
      MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
      SERVED_NAME="${SERVED_NAME:-Qwen4-35B-FP8}"
      ;;
    bf16)
      MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
      SERVED_NAME="${SERVED_NAME:-Qwen4-35B-BF16}"
      ;;
    *)
      printf '[%s] ERROR: Invalid MODEL_PRECISION=%s (expected: fp8 | bf16)\n' "$(date +%H:%M:%S)" "$MODEL_PRECISION" >&2
      exit 1
      ;;
  esac
fi
HF_CACHE="${HF_CACHE:-$HOME/models/hf}"
MODEL_DIR="${MODEL_DIR:-}"
STATE_DIR="${STATE_DIR:-./.state}"

# Pre-packed per-rank .tfrank GPU weight slabs (parallel O_DIRECT + 128 MiB pinned ring).
# Defaults to ${SNAPSHOT_DIR}.tfrank beside the model directory; override RANK_PACK_DIR in .env
# (e.g. $HOME/.cache/qwen4-tensorfold/qwen4-35b-fp8.tfrank) to place packs on fast internal NVMe.
RANK_PACK="${RANK_PACK:-1}"
RANK_PACK_DIR="${RANK_PACK_DIR:-}"
RANK_PACK_WRITE="${RANK_PACK_WRITE:-1}"
RANK_PACK_THREADS="${RANK_PACK_THREADS:-8}"
RANK_PACK_VERIFY="${RANK_PACK_VERIFY:-0}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8891}"

CONTEXT="${CONTEXT:-524288}"  # 512K default; up to 1048576 (1M) supported
KV_DTYPE="${KV_DTYPE:-fp8}"
PARALLEL="${PARALLEL:-16}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-2}"
DROP_CACHES="${DROP_CACHES:-1}"
KV_PAGES="${KV_PAGES:-256}"
KV_PAGES_ALL="${KV_PAGES_ALL:-0}"
VISION="${VISION:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB-16}"  # prompt cache budget (GiB); empty = leave to auto/default
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
THINKING="${THINKING:-1}"
DRAFTS="${DRAFTS:-1}"
MTP_CONFIDENCE="${MTP_CONFIDENCE:--0.35}"
MTP_DRAFTS="${MTP_DRAFTS:-6}"
MTP_DRAFTS_GREEDY="${MTP_DRAFTS_GREEDY:-8}"
GRAPH_TAIL="${GRAPH_TAIL:-1}"
DECODE_GRAPH="${DECODE_GRAPH:-1}"
WINDOW_GRAPH_PARITY="${WINDOW_GRAPH_PARITY:-1}"
GATHER_EARLY="${GATHER_EARLY:-1}"
PREFILL_MTP_LEAN="${PREFILL_MTP_LEAN:-1}"
GDN_CHAIN_TPR="${GDN_CHAIN_TPR:-0}"
WARM_AHEAD="${WARM_AHEAD:-1}"
FUSED_SPLIT="${FUSED_SPLIT:-1}"
ATTN_LANES="${ATTN_LANES:-1}"
DENSE_FP8="${DENSE_FP8:-1}"
HC_FP8="${HC_FP8:-1}"
HEAD_FP8="${HEAD_FP8:-1}"
POOLED_FP8="${POOLED_FP8:-1}"
MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
QMMF_HALF_BN="${QMMF_HALF_BN:-1}"
CHUNK="${CHUNK:-4352}"
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
PREFILL_BUDGET="${PREFILL_BUDGET:-}"
LOOP_PASSES="${LOOP_PASSES:-}"
LOOP_DIR="${LOOP_DIR:-}"
LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-}"
DFLASH="${DFLASH:-1}"
DFLASH_MODEL="${DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_DIR="${DFLASH_DIR:-}"
DFLASH_TAP="${DFLASH_TAP:-6}"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

# Boot loads weights. POST /admin/park sheds them and leaves the process up.
# MEMORY_RESERVE_GIB stays at its default. This recipe is one process.
export TF_PARK_BOOT="${TF_PARK_BOOT:-0}"
export TF_PARK_TOKEN="${TF_PARK_TOKEN:-}"
# An explicit token (the environment, local.sh, or .env) is kept. A start with none mints one.
if [[ -z "${TF_PARK_TOKEN//[[:space:]]/}" ]]; then
  TF_PARK_TOKEN=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
  export TF_PARK_TOKEN
fi

# One process on this Spark. The start handshake parks the other recipes (8888, 8889, 8890) first.
export TF_PARK_HOLDER="${TF_PARK_HOLDER:-qwen}"
export TF_PARK_NODES="${TF_PARK_NODES:-spark-sgta}"
export TF_PARK_PEERS="${TF_PARK_PEERS:-}"
export TF_PARK_AUTO="${TF_PARK_AUTO:-1}"

# Under this much free memory for MEMGUARD_HOLD_S, park the weights and leave the containers up.
# ./stop.sh runs only if the shed does not bring MemAvailable back over the floor. MEMGUARD=0 turns it off.
MEMGUARD="${MEMGUARD:-1}"
MEMGUARD_FLOOR_GIB="${MEMGUARD_FLOOR_GIB:-1}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_INTERVAL_S="${MEMGUARD_INTERVAL_S:-2}"
