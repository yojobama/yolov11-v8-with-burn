# yolo-burn

A Rust command-line tool that trains, validates, runs and exports **YOLOv8** and **YOLO11** detection models
using [Burn](https://burn.dev) 0.23 on the **Vulkan** backend (developed on an AMD RX 9060 XT).

License: **AGPL-3.0-or-later**. The architectures, losses and assigner follow Ultralytics (AGPL-3.0); see `NOTICE`.
Pretrained Ultralytics weights are AGPL too and are never committed; anything trained from them inherits those terms.

## Build

```bash
cargo build --release -p yolo-cli        # binary: target/release/yolo-burn
```

Needs Rust 1.95+, a Vulkan driver, and `mold` + `clang` (see `.cargo/config.toml`).

## Commands

```text
yolo-burn doctor                                   # Vulkan device + matmul smoke test
yolo-burn synth  <dir> [--train N --val N --size S]# synthetic shapes dataset (smoke tests)
yolo-burn train  --model v8n|v8s|...|v11x --data data.yaml --epochs N --batch B --imgsz 640 [--weights w.safetensors]
yolo-burn val    --weights best.safetensors --data data.yaml          # precision/recall/mAP50/mAP50-95
yolo-burn predict --weights best.safetensors --source img_or_dir --conf 0.25   # boxes drawn + .txt + JSON
yolo-burn convert-weights model.pt out.safetensors --python ~/rocm-pytorch-venv/bin/python   # Ultralytics .pt -> this tool
yolo-burn export --weights best.safetensors --opset 17 [--dynamic] [--batch N] [--imgsz S]
yolo-burn bench  --model v8n --imgsz 640 --batch 8 [--train]          # throughput
```

Datasets use the Ultralytics layout: `data.yaml` with `path`, `train`, `val`, `names`; images under
`images/<split>/` and labels (`cls cx cy w h`, normalised) under `labels/<split>/`.

Checkpoints are SafeTensors with a sidecar `.json` (model name, classes, image size).
`convert-weights` imports an Ultralytics `.pt` (needs Python with torch + ultralytics + safetensors; the
converted file inherits Ultralytics' AGPL terms). Checked: `.pt` -> convert -> export -> ONNX Runtime matches
Ultralytics to 3e-5 for v8s and v11s.

`export` writes `output0` of shape `[B, 4 + nc, A]` (centre-xywh pixels + sigmoid scores), the same layout
Ultralytics exports. Opsets **11-24** are supported; the graph is emitted directly from the model
(`crates/yolo-export`) with BatchNorm folded into the convolutions.

## Benchmarks vs Ultralytics

Measured 2026-12-10 on an AMD RX 9060 XT (yolo-burn on Vulkan/Adrenalin, `scripts/bench_ultralytics.sh`;
Ultralytics 8.4.214 on PyTorch 2.15 ROCm, same GPU, `scripts/bench_torch.py` — it could not be re-run on this
Windows machine). 640 px, batch 8, random input, GPU-throughput timing (`YOLO_BENCH_NOSYNC=1`), two rounds
agreeing within 0.3 %. Details and caveats: `BENCHMARK_REPORT.md`.

**Inference, f32 vs f32** (the fair comparison; forward only, no NMS):

| model | yolo-burn | Ultralytics | result |
|---|---|---|---|
| YOLOv8n | 23.3 ms | 14.1-14.4 ms | **1.63x slower** |
| YOLO11n | 19.8 ms | 18.6-20.4 ms | parity |

RDNA4 has no f32 matrix units, so f32 convolutions run on scalar FMA. `CUBEK_F32_STAGE=f16` (f32 activations
and BatchNorm, f16 GEMM inputs, f32 accumulate; ~1e-3 relative error) recovers the gap and then some:

| model | yolo-burn f32 + f16 stage | Ultralytics f32 | result |
|---|---|---|---|
| YOLOv8n | 10.8 ms (741 img/s) | 14.1-14.4 ms | 1.32x faster |
| YOLO11n | 11.6 ms (688 img/s) | 18.6-20.4 ms | 1.66x faster |

f16/fp8 inference go further along the same trade (not iso-accuracy against Ultralytics' f32):

| model | yolo-burn f16 | fp8 (`YOLO_FP8=1`) |
|---|---|---|
| YOLOv8n | 7.1 ms (1131 img/s) | 6.2 ms (1281 img/s) |
| YOLO11n | 7.6 ms (1052 img/s) | 7.1 ms (1125 img/s) |

**Training step** (forward + loss + backward + AdamW; `CUBEK_F32_STAGE=f16 YOLO_AMP=1`, Ultralytics' default is
mixed precision):

| model | yolo-burn, AMP | Ultralytics, AMP | result |
|---|---|---|---|
| YOLOv8n | 31.0 ms (258 img/s) | 47.0 ms (170 img/s) | 1.52x faster |
| YOLO11n | 37.5 ms (213 img/s) | 59.6 ms (134 img/s) | 1.59x faster |

**Accuracy** (African Wildlife, 40 epochs from scratch, b16, 640 px): YOLOv8n mAP50-95 0.64-0.66 against 0.590
for Ultralytics' default recipe, in 194-203 s against 255 s wall time; YOLO11n 0.61-0.62 against 0.593, in 224 s
against 327 s.

Cold start (fresh autotune database) is 115-133 s by default, 37-47 s with `CUBECL_NO_PROBE=1 CUBECL_PROBE_SCALE=0.1`
(both opt-in; steady state unchanged). Compiled kernels and tuning results are cached in `target/environment/`, so
later runs start in seconds.

## Verification

| What | How | Result |
|---|---|---|
| Forward pass vs Ultralytics | `cargo test -p yolo-core --test parity` (random weights, v8/v11 n/s/m/l) | max raw error < 4e-4 |
| Loss vs Ultralytics `v8DetectionLoss` | `cargo test -p yolo-train --test loss_parity` | agrees to ~1e-5 |
| Fused loss vs the tensor-op loss | `cargo test -p yolo-train --test fused_loss` (items and both input gradients) | rel. diff < 3e-6 |
| mAP vs Ultralytics NMS + `ap_per_class` | `scripts/ref_val.py` on the same ONNX outputs | within 0.003 |
| ONNX validity | `scripts/verify_onnx.py` (`onnx.checker` full check + ONNX Runtime vs Ultralytics) | v8n and v11n x opsets 11-24 pass |
| Memory / threading | Miri (`yolo-eval`), ASan (`yolo-data`, `yolo-eval`), TSan (`yolo-data`), valgrind memcheck | clean |
| GPU API usage | `scripts/vk_validate.sh` (Khronos validation + sync validation) | 0 errors / warnings on `val` |

The parity tests need reference data: generate it with
`PYTHONPATH=~/onnx-extra ~/rocm-pytorch-venv/bin/python scripts/make_reference.py yolov8n <dir>/ref_yolov8n 128`
and run the tests with `YOLO_REF_DIR=<dir>`. They skip themselves when it is unset.

## Known limitations

- **The first run compiles and tunes ~1150 GPU kernels (2-3 minutes by default; 37-47 s with the two cold-start
  switches above).** Results are cached in `target/environment/*.db`; `train --fresh-autotune` re-tunes.
- Detection only (no segment / pose / classify / OBB). YOLO "x" sizes follow the same code as "l" but are untested.
- Optimiser is AdamW (not SGD) with cosine LR, warmup, EMA and gradient clipping; optimiser state is not
  saved, so `--weights` resumes from weights only.
- Augmentation: mosaic, random scale/translate, horizontal flip, HSV jitter. No mixup/copy-paste/rotation.
- Box drawing in `predict` has no text labels.
- Training from scratch on tiny data is slow to converge; start from converted pretrained weights for real work.
  Pretrained-weight fine-tuning itself has not been run (no checkpoints were downloaded).
- f16 inference accuracy has not been validated against f32 on a trained model (`val`/`predict --half` is opt-in).

## More

- `HISTORY.md` — the full optimisation history: 31 profiling rounds, every experiment kept and dropped, the
  Vulkan-vs-ROCm comparison, the fp8 work, the vendored Burn/CubeCL patches and their rationale.
- `BENCHMARK_REPORT.md` — the current benchmark methodology and results in detail.
- `vendor/README.md` — the patched Burn/CubeCL/CubeK crates and what each patch does.
- Tooling: `cargo clippy -D warnings`, `cargo nextest`, `cargo llvm-cov`, `cargo deny` (`deny.toml`), criterion,
  valgrind/callgrind, Miri, ASan/TSan.