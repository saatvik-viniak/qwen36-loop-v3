#!/usr/bin/env bash
# Serve the V3 (step600) looped model on the Phase 4 build-opt engine:
# 3-GPU TP (GPUs 1,2,3 ONLY — never touch GPU 0), 8 slots x 64K unified q8_0 KV,
# F16-dense native-loop GGUF + V3 LoRA + unfrozen MoE routers + learned loop gates.
set -euo pipefail
PORT="${1:-8103}"

MODEL="/home/svniak/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL-v3-f16dense.gguf"
GATES_FILE="/home/svniak/models/qwen36/v3/step600/gates.txt"
if [ -n "${QWEN_LOOP_GATES:-}" ]; then
  GATES="$QWEN_LOOP_GATES"
elif [ -f "$GATES_FILE" ]; then
  GATES="$(tr -d ' \n\r' < "$GATES_FILE")"
else
  echo "ERROR: QWEN_LOOP_GATES not set and $GATES_FILE missing" >&2
  exit 1
fi

BIN="/home/svniak/llama.cpp-latest/build-opt/bin/llama-server"
echo "serving V3 (step600) with $BIN on port $PORT (gates=$GATES)"

exec env \
  LD_LIBRARY_PATH="/home/svniak/atlas/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}" \
  QWEN_LOOP_NATIVE=1 \
  QWEN_LOOP_GATES="$GATES" \
  GGML_CUDA_ALLREDUCE=internal \
  GGML_CUDA_META_GRAPH=0 \
  GGML_CUDA_FATTN_VOLTA_THRESH=256 \
  CUDA_VISIBLE_DEVICES=1,2,3 \
  "$BIN" \
    -m "$MODEL" \
    --host 127.0.0.1 --port "$PORT" -ngl 99 \
    -c 524288 -np 8 --kv-unified --kv-unified-per-slot 65536 \
    -t 28 -b 4096 -ub 2048 --cache-ram 49152 \
    --split-mode tensor \
    --jinja -fa on --metrics --slots \
    -ctk q8_0 -ctv q8_0
