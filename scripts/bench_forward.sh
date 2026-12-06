#!/usr/bin/env bash
# Forward-pass baseline sweep for the Vulkan backend.
# Usage: bash scripts/bench_forward.sh [out.tsv]
# Runs each config with a warm-up (GPU clock ramps with load) and enough timed iterations
# for steady state. Configs are listed as NAME|ENVVARS|ARGS. The harness is re-entrant: it
# appends one row per run so repeated invocations interleave naturally.
set -u
BIN=./target/release/yolo-burn.exe
OUT="${1:-/tmp/bench_forward.tsv}"
MODEL="${MODEL:-v8n}"; IMGSZ="${IMGSZ:-640}"; BATCH="${BATCH:-8}"
ITERS="${ITERS:-1000}"; WARMUP="${WARMUP:-150}"

run() {
  local name="$1" envs="$2" args="$3"
  local line
  line=$(env $envs YOLO_WARMUP=$WARMUP $BIN bench --model "$MODEL" --imgsz "$IMGSZ" --batch "$BATCH" --iters "$ITERS" $args 2>/dev/null | grep -E "forward" | tail -1)
  printf '%s\t%s\t%s\t%s\n' "$MODEL" "$name" "$envs$args" "$line" | tee -a "$OUT"
}

echo -e "model\tconfig\tsetting\tresult" > "$OUT"
# f32 default (no matrix units for the GEMM inputs on RDNA4)
run "$MODEL-f32"      ""                          ""
run "$MODEL-f32"      ""                          ""
# f32 with reduced-precision GEMM staging (matrix units, f32 accumulate)
run "$MODEL-f32stage" "CUBEK_F32_STAGE=f16"       ""
run "$MODEL-f32stage" "CUBEK_F32_STAGE=f16"       ""
run "$MODEL-f32bf16"  "CUBEK_F32_STAGE=bf16"      ""
run "$MODEL-f32e4m3"  "CUBEK_F32_STAGE=e4m3"      ""
# f16 everywhere
run "$MODEL-f16"      ""                          "--f16"
run "$MODEL-f16"      ""                          "--f16"
# fp8 inference (e4m3 activations)
run "$MODEL-fp8"      "YOLO_FP8=1"                ""
run "$MODEL-fp8"      "YOLO_FP8=1"                ""
# nosync (pure GPU throughput, no per-iteration readback stall)
run "$MODEL-f32-ns"   "YOLO_BENCH_NOSYNC=1"       ""
run "$MODEL-f16-ns"   "YOLO_BENCH_NOSYNC=1"       "--f16"
run "$MODEL-fp8-ns"   "YOLO_BENCH_NOSYNC=1 YOLO_FP8=1" ""
run "$MODEL-f32stage-ns" "YOLO_BENCH_NOSYNC=1 CUBEK_F32_STAGE=f16" ""