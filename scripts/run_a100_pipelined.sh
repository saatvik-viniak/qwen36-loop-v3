#!/usr/bin/env bash
# Zero-idle Pipelined A100 80 GB Benchmark Orchestrator (continues seamlessly alongside
# already-running V3 llama-server + eval_lcb.py without dropping a single active slot!).
# Hard deadline: 2026-12-02 09:03:00 UTC (= 03:03 CST, strictly inside the 5.0h budget!).
set -euo pipefail

GATES="${1:-0.39023,0.2784}"
DEADLINE_TS="${2:-1796202180}"   # 2026-12-02T09:03:00Z (03:03 CST, 4h48m from 22:15 CST start)
OUT="/content/bench_out"
WORK="/content/bench"
MODELS="/content/models"
BASE_GGUF="$MODELS/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
V3_GGUF="$MODELS/Qwen3.6-35B-A3B-UD-Q4_K_XL-v3-f16dense.gguf"
LLAMA_BIN="$WORK/llama.cpp-latest/build-a100/bin/llama-server"

time_left() {
  echo $(( DEADLINE_TS - $(date +%s) ))
}

log() {
  local rem
  rem=$(time_left)
  echo "[$(date -Is) | rem=$((rem/60))m] $*"
}

stop_server() {
  pkill -f "llama-serve[r].*--port 8103" 2>/dev/null || true
  sleep 3
}

start_server() {
  local mode="$1"
  local model_path="$2"
  local np_list="${3:-16}"
  stop_server
  for np in $np_list; do
    local ctx=$((np * 65536))
    log "Launching $mode llama-server (np=$np, ctx=$ctx, q8_0 KV, fa=on)..."
    if [ "$mode" = "v3" ]; then
      QWEN_LOOP_NATIVE=1 QWEN_LOOP_GATES="$GATES" \
        "$LLAMA_BIN" -m "$model_path" \
        --host 127.0.0.1 --port 8103 -ngl 99 \
        -c "$ctx" -np "$np" --kv-unified --kv-unified-per-slot 65536 \
        -t 12 -b 4096 -ub 2048 --cache-ram 32768 \
        --jinja -fa on --metrics --slots \
        -ctk q8_0 -ctv q8_0 \
        > "$OUT/server_${mode}_np${np}.log" 2>&1 &
    else
      "$LLAMA_BIN" -m "$model_path" \
        --host 127.0.0.1 --port 8103 -ngl 99 \
        -c "$ctx" -np "$np" --kv-unified --kv-unified-per-slot 65536 \
        -t 12 -b 4096 -ub 2048 --cache-ram 32768 \
        --jinja -fa on --metrics --slots \
        -ctk q8_0 -ctv q8_0 \
        > "$OUT/server_${mode}_np${np}.log" 2>&1 &
    fi
    local pid=$!
    for i in $(seq 1 60); do
      kill -0 "$pid" 2>/dev/null || break
      if curl -sf http://127.0.0.1:8103/health >/dev/null; then
        SLOTS="$np"
        log "READY: $mode server live on :8103 with $SLOTS x 64K slots! $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
        return 0
      fi
      sleep 2
    done
    stop_server
  done
  log "ERROR: Failed to launch $mode server"
  return 1
}

SLOTS=16
log "=== PIPELINED A100 BENCHMARK ORCHESTRATOR ACTIVE (gates=$GATES, v3_slots=16, base_slots=24) ==="

# ================= PHASE 1: V3 PIPELINED (AIME-26 -> HMMT-26 -> GPQA Diamond) =================
cat > "$OUT/plan_v3.json" <<EOF
[
  {"name": "V3 AIME 2026", "kind": "math", "data": "$WORK/data/aime26.jsonl", "out": "$OUT/v3_aime26.jsonl", "temp": 1.0, "presence": 1.5, "max_tokens": 60000, "hard_timeout": 28800},
  {"name": "V3 HMMT Feb 2026", "kind": "math", "data": "$WORK/data/hmmt26.jsonl", "out": "$OUT/v3_hmmt26.jsonl", "temp": 1.0, "presence": 1.5, "max_tokens": 60000, "hard_timeout": 28800},
  {"name": "V3 GPQA Diamond", "kind": "mcq", "data": "$WORK/data/gpqa_diamond.jsonl", "out": "$OUT/v3_gpqa_diamond.jsonl", "temp": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 32768, "hard_timeout": 28800}
]
EOF

start_server v3 "$V3_GGUF" "16"
rem=$(time_left)
log "START V3 Pipelined Queue (AIME-26 -> HMMT-26 -> GPQA Diamond, slots=$SLOTS, rem=${rem}s)"
timeout --signal=TERM "$rem" python3 -u "$WORK/pipeline_runner.py" \
  --base-url http://127.0.0.1:8103/v1 \
  --plan "$OUT/plan_v3.json" \
  --slots "$SLOTS" \
  > "$OUT/v3_pipeline.log" 2>&1 || true

log "PHASE 1 (ALL V3: AIME-26, HMMT-26, GPQA Diamond) COMPLETE!"

# ================= PHASE 2: BASE PIPELINED (GPQA Diamond -> MMLU-Pro 700) =================
rem=$(time_left)
if [ "$rem" -ge 600 ]; then
  start_server base "$BASE_GGUF" "24 16"
  if [ "$(time_left)" -ge 2400 ]; then
    cat > "$OUT/plan_base.json" <<EOF
[
  {"name": "Base GPQA Diamond", "kind": "mcq", "data": "$WORK/data/gpqa_diamond.jsonl", "out": "$OUT/base_gpqa_diamond.jsonl", "temp": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 32768, "hard_timeout": 28800},
  {"name": "Base MMLU-Pro 700", "kind": "mcq", "data": "$WORK/data/mmlu_pro_700.jsonl", "out": "$OUT/base_mmlu_pro_700.jsonl", "temp": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 16384, "hard_timeout": 28800}
]
EOF
  else
    cat > "$OUT/plan_base.json" <<EOF
[
  {"name": "Base GPQA Diamond", "kind": "mcq", "data": "$WORK/data/gpqa_diamond.jsonl", "out": "$OUT/base_gpqa_diamond.jsonl", "temp": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 32768, "hard_timeout": 28800}
]
EOF
  fi

  rem=$(time_left)
  log "START Base Pipelined Queue (GPQA Diamond -> MMLU-Pro 700, slots=$SLOTS, rem=${rem}s)"
  timeout --signal=TERM "$rem" python3 -u "$WORK/pipeline_runner.py" \
    --base-url http://127.0.0.1:8103/v1 \
    --plan "$OUT/plan_base.json" \
    --slots "$SLOTS" \
    > "$OUT/base_pipeline.log" 2>&1 || true

  # ================= PHASE 3: V3 MMLU-Pro (700) IF TIME ALLOWS =================
  if [ -f "$OUT/base_mmlu_pro_700.jsonl.summary.json" ] && [ "$(time_left)" -ge 900 ]; then
    start_server v3 "$V3_GGUF" "24 16"
    cat > "$OUT/plan_v3_mmlu.json" <<EOF
[
  {"name": "V3 MMLU-Pro 700", "kind": "mcq", "data": "$WORK/data/mmlu_pro_700.jsonl", "out": "$OUT/v3_mmlu_pro_700.jsonl", "temp": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 16384, "hard_timeout": 28800}
]
EOF
    rem=$(time_left)
    log "START V3 MMLU-Pro 700 (slots=$SLOTS, rem=${rem}s)"
    timeout --signal=TERM "$rem" python3 -u "$WORK/pipeline_runner.py" \
      --base-url http://127.0.0.1:8103/v1 \
      --plan "$OUT/plan_v3_mmlu.json" \
      --slots "$SLOTS" \
      > "$OUT/v3_mmlu_pipeline.log" 2>&1 || true
  fi
fi

stop_server
log "=== A100_BENCHMARKS_COMPLETE ==="
ls -lh "$OUT"
