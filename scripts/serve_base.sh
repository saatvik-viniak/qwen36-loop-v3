#!/usr/bin/env bash
# Serve the STOCK base (UD-Q4_K_XL, 40 layers, no loop, no adapter) with the exact
# Phase 3 build-opt engine + slot shape matching B200: 3-GPU TP, 8 slots x 64K unified q8 KV.
set -euo pipefail
PORT="${1:-8103}"
NEW=/home/svniak/llama.cpp-latest/build-opt/bin/llama-server
OLD=/home/svniak/llama.cpp-latest/build/bin/llama-server
BIN="$OLD"
if [ -x "$NEW" ] && [ "$NEW" -nt "$OLD" ]; then BIN="$NEW"; fi
echo "serving BASE with $BIN on port $PORT"

exec env \
  LD_LIBRARY_PATH="/home/svniak/atlas/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}" \
  GGML_CUDA_ALLREDUCE=internal \
  GGML_CUDA_META_GRAPH=0 \
  GGML_CUDA_FATTN_VOLTA_THRESH=256 \
  CUDA_VISIBLE_DEVICES=1,2,3 \
  "$BIN" \
    -m /home/svniak/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
    --host 127.0.0.1 --port "$PORT" -ngl 99 \
    -c 524288 -np 8 --kv-unified --kv-unified-per-slot 65536 \
    -t 28 -b 4096 -ub 2048 --cache-ram 49152 \
    --split-mode tensor \
    --jinja -fa on --metrics --slots \
    -ctk q8_0 -ctv q8_0
