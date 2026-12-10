#!/usr/bin/env bash
# Forward + train benchmark sweep, like-for-like with the Ultralytics comparison
# (README "Benchmarks vs Ultralytics", BENCHMARK_REPORT.md).
#
# Usage:  bash scripts/bench_ultralytics.sh            # full sweep, ~10-15 min
#         MODELS=v8n bash scripts/bench_ultralytics.sh # one model only
#         COLD=1 bash scripts/bench_ultralytics.sh     # also run the cold-start probe test
#
# Stop the local LLM server first (it shares the GPU and skews f32 numbers ~1.5x).
# Requires the release binary: cargo build --release -p yolo-cli
set -u
cd "$(dirname "$0")/.." || exit 1

BIN=./target/release/yolo-burn.exe
IMGSZ=${IMGSZ:-640}
BATCH=${BATCH:-8}
ITERS=${ITERS:-800}
MODELS=${MODELS:-"v8n v11n"}
OUT=${OUT:-bench_ultralytics_$(date +%Y%m%d_%H%M).txt}

[ -x "$BIN" ] || { echo "missing $BIN - run: cargo build --release -p yolo-cli" >&2; exit 1; }

log() { echo "$@" | tee -a "$OUT"; }

# bench MODEL NAME ENVVARS EXTRA-FLAGS
bench() {
  local m=$1 name=$2 envs=$3 flags=$4
  # throwaway tuning pass (cold: 40-120 s, warm: ~10 s)
  env $envs YOLO_WARMUP=100 YOLO_BENCH_NOSYNC=1 "$BIN" bench --model "$m" --imgsz "$IMGSZ" --batch "$BATCH" --iters 100 $flags >/dev/null 2>&1
  for r in 1 2; do
    local line
    line=$(env $envs YOLO_WARMUP=200 YOLO_BENCH_NOSYNC=1 "$BIN" bench --model "$m" --imgsz "$IMGSZ" --batch "$BATCH" --iters "$ITERS" $flags 2>/dev/null | grep "forward " | tail -1)
    log "$m $name rep$r: $line"
  done
}

train() {
  local m=$1
  CUBEK_F32_STAGE=f16 YOLO_AMP=1 YOLO_WARMUP=30 YOLO_BENCH_NOSYNC=1 "$BIN" bench --model "$m" --imgsz "$IMGSZ" --batch "$BATCH" --iters 100 --train >/dev/null 2>&1
  local line
  line=$(CUBEK_F32_STAGE=f16 YOLO_AMP=1 YOLO_WARMUP=30 YOLO_BENCH_NOSYNC=1 "$BIN" bench --model "$m" --imgsz "$IMGSZ" --batch "$BATCH" --iters 200 --train 2>/dev/null | grep -i "train " | tail -1)
  log "$m train AMP: $line"
}

cold() {
  local m=$1
  [ -d target/environment ] && mv target/environment target/environment.backup
  local s e
  s=$(date +%s)
  CUBECL_NO_PROBE=1 CUBECL_PROBE_SCALE=0.1 YOLO_BENCH_NOSYNC=1 YOLO_WARMUP=150 \
    "$BIN" bench --model "$m" --imgsz "$IMGSZ" --batch "$BATCH" --iters 500 --f16 2>/dev/null | grep "forward " | tail -1 | sed "s/^/$m cold (fast switches): /" | tee -a "$OUT"
  e=$(date +%s)
  log "$m cold wall: $((e - s)) s"
  [ -d target/environment ] && mv target/environment "target/environment.cold-$m"
  [ -d target/environment.backup ] && mv target/environment.backup target/environment
}

log "# bench_ultralytics $(date) - models: $MODELS - imgsz $IMGSZ batch $BATCH iters $ITERS"
log "# Ultralytics reference (same GPU, Linux/ROCm, f32): v8n 14.1-14.4 ms, v11n 18.6-20.4 ms; AMP train 47.0 / 59.6 ms"

for m in $MODELS; do
  bench "$m" "f32"           "X=1" ""
  bench "$m" "f32+stage16"   "CUBEK_F32_STAGE=f16" ""
  bench "$m" "f16"           "X=1" "--f16"
  bench "$m" "fp8"           "YOLO_FP8=1" ""
done

for m in $MODELS; do
  train "$m"
done

if [ "${COLD:-0}" = "1" ]; then
  for m in $MODELS; do
    cold "$m"
  done
fi

log "# done. results in $OUT"