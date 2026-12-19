#!/usr/bin/env bash
set -eo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")" && pwd)
: "${VIRTUAL_ENV:?Activate the target Python environment}"
: "${MODEL_PATH:?Set the local checkpoint directory}"
: "${TREE:?Set the reconstructed SGLang source directory}"
test -d "$MODEL_PATH"
variant=$(cat "$TREE/.archive-profile")
source "$ROOT/profiles/profile.env"
source "$ROOT/profiles/extra.env"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export CUDA_HOME=${CUDA_HOME:-"$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"}
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/include:$CUDA_HOME/cccl/include:${CPATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/sm120-archive"
export SGLANG_CACHE_DIR="$XDG_CACHE_HOME/sglang" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 SGLANG_RUST_BUILD_MODE=never
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MAX_JOBS=8
export NCCL_P2P_LEVEL=SYS NCCL_MIN_NCHANNELS=16
export DS1216_CHECKPOINT_TOKENS=32768 DS1216_YIELD_MIN_TOKENS=4096 DS1216_NATIVE_MX=1
export SPLIT_COMPACT_DECODE=1 SPLIT_HOST_LAYER=14 TEST_CHUNK=8192
export SGLANG_MAX_NEW_TOKENS_LIMIT=131072 SGLANG_TIMEOUT_KEEP_ALIVE=60
export PYTHONPATH="$TREE/python"
export H_ENGRAM_PREFETCH=0 H_FUSE_PAGES=0 H_DUAL_VERIFY=0 H_PERMUTE_ONLY=0 NIGHT_PACK=0 NIGHT_IPC=0
table=$ROOT/profiles/sps.json
export SGLANG_RAGGED_VERIFY_MODE=compact
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust KM_MM_PREFIX=0
case "$variant" in
 k) export SGLANG_RAGGED_VERIFY_MODE=static ;;
 h) ;;
 managed|mm-prefix|stream-topk)
    if [[ "$variant" == stream-topk ]]; then
      export KM_EXACT_TRIAL="$ROOT/profiles/stream" KM_TOOL_SPANS=1 KM_HANDOFF=1
      for module in km_merged km_pages libkm_topk libkm_block; do
        test -s "$TREE/python/sglang/srt/$module.so" || { echo "Missing $module.so. Run tools/compile.py first.";exit 1; }
      done
    fi
    if [[ "$variant" == mm-prefix || "$variant" == stream-topk ]]; then
      export KM_MM_PREFIX=1 SGLANG_MAX_NEW_TOKENS_LIMIT=393216
    fi
    export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
    : "${KV_CONTROL_FILE:?Provide a private local token file}"
    test -s "$KV_CONTROL_FILE"
    export KV_CONTROL_FILE
    SGLANG_ADMIN_API_KEY=$(cat "$KV_CONTROL_FILE")
    test "${#SGLANG_ADMIN_API_KEY}" -ge 32
    export SGLANG_ADMIN_API_KEY ;;
 dual)
    export H_DUAL_VERIFY=1
    case "$1" in
      fixed) ;;
      overlap) export H_ENGRAM_PREFETCH=1 ;;
      fused|layout) export H_FUSE_PAGES=1 H_ENGRAM_PREFETCH=1
        if [[ "$1" == layout ]];then export H_PERMUTE_ONLY=1;fi ;;
      *) echo 'Select fixed, overlap, fused or layout';exit 2 ;;
    esac ;;
 night)
    export PYTHONPATH="$ROOT/experiments:$PYTHONPATH"
    export H_DUAL_VERIFY=1 H_FUSE_PAGES=1 H_ENGRAM_PREFETCH=1
    case "$1" in
      ipc4) export NIGHT_IPC=1 ;;
      full4|full5|full7|order4)
        export NIGHT_IPC=1 NIGHT_PACK=1 DRAFT_SIZE=${1: -1}
        if [[ "$1" == order4 ]];then export H_PERMUTE_ONLY=1;fi
        if [[ $DRAFT_SIZE != 4 ]];then table="$ROOT/profiles/d$DRAFT_SIZE.json";fi ;;
      *) echo 'Select ipc4, full4, full5, full7 or order4';exit 2 ;;
    esac ;;
 *) exit 2 ;;
esac
opts=()
if [[ "$SHORT_FIRST" == 1 ]];then opts+=(--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.25);fi
if [[ "$variant" != k ]];then
 opts+=(--speculative-dspark-sps-table-path "$table" --speculative-dspark-align-verify-tokens-to-graph-tier)
fi
if [[ "$H_PERMUTE_ONLY" == 1 ]];then
 opts+=(--init-expert-location "$ROOT/profiles/placement.json" --ep-dispatch-algorithm dynamic)
fi
opts+=(--model-path "$MODEL_PATH" --served-model-name deepseek-v4.1-flash-1214 --tp 8 --ep-size 4
 --enable-deepseek-v4-fp4-indexer --context-length "$CONTEXT" --mem-fraction-static "$FRACTION"
 --fp8-gemm-backend flashinfer_cutlass --cuda-graph-max-bs-decode "$CAP" --max-running-requests "$CAP"
 --chunked-prefill-size "$CHUNK" --reasoning-parser auto --tool-call-parser auto --enable-metrics
 --host 127.0.0.1 --port "${PORT:-30000}" --speculative-algorithm DSPARK --speculative-dspark-block-size "$DRAFT_SIZE"
 --engram-config '{"placement":"gpu","replication":"none","lookup":"all_reduce"}'
 --max-total-tokens 8388608 --model-loader-extra-config '{"num_threads":2}' --swa-prefix-tails 512
 --prefill-decode-interval 4 --prefill-decode-interval-min-bs 1)
if [[ ${CHECK_ONLY:-0} == 1 ]];then
 exec python -B -c 'from sglang.srt.server_args import prepare_server_args;import sys; cfg=prepare_server_args(sys.argv[1:]); print("Config OK",cfg.tp_size,cfg.ep_size,cfg.max_total_tokens)' "${opts[@]}"
fi
if ss -H -ltn "sport = :${PORT:-30000}"|grep -q . || [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]];then
 echo 'Port or GPUs already occupied';exit 1
fi
exec sglang serve "${opts[@]}"
