# yolo-burn � optimisation history

The development log of yolo-burn: 31 profiling/optimisation rounds, every experiment kept and dropped, the
Vulkan-vs-ROCm comparison, the fp8 work, and the design decisions behind the vendored Burn/CubeCL patches.
The current state, commands and benchmark summary are in `README.md`; benchmark methodology in
`BENCHMARK_REPORT.md`; the vendored patches in `vendor/README.md`.

The first half below is the README as it stood before this split (it keeps the early-round context and the
throughput tables of the time); sections are chronological, not re-measured.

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

### ONNX export

`export` writes `output0` of shape `[B, 4 + nc, A]` (centre-xywh pixels + sigmoid scores), the same layout
Ultralytics exports. Opsets **11–24** are supported. Burn's own exporter (burn-onnx) only targets opset 18 and
cannot lower transpose, softmax, max or clamp, so the graph is emitted directly from the model
(`crates/yolo-export`), with BatchNorm folded into the convolutions. Per-opset differences handled: `Split`
sizes (attribute < 13, input ≥ 13), `Resize` `roi` input, IR version.

## Verification

| What | How | Result |
|---|---|---|
| Forward pass vs Ultralytics | `cargo test -p yolo-core --test parity` (random weights, v8/v11 n/s/m/l) | max raw error < 4e-4 |
| Loss vs Ultralytics `v8DetectionLoss` | `cargo test -p yolo-train --test loss_parity` | agrees to ~1e-5 |
| Fused loss vs the tensor-op loss | `cargo test -p yolo-train --test fused_loss` (items and both input gradients) | rel. diff < 3e-6 |
| mAP vs Ultralytics NMS + `ap_per_class` | `scripts/ref_val.py` on the same ONNX outputs | within 0.003 |
| ONNX validity | `scripts/verify_onnx.py` (`onnx.checker` full check + ONNX Runtime vs Ultralytics) | v8n and v11n × opsets 11–24 pass |
| Memory / threading | Miri (`yolo-eval`), ASan (`yolo-data`, `yolo-eval`), TSan (`yolo-data`), valgrind memcheck | clean |
| GPU API usage | `scripts/vk_validate.sh` (Khronos validation + sync validation) | 0 errors / warnings on `val` |

### Throughput (YOLOv8n, 640 px, batch 8, RX 9060 XT)

Re-measured 2026-12-04 (400 timed iterations, two rounds, mean shown; PyTorch is Ultralytics 8.4.214 on PyTorch 2.15 ROCm,
`scripts/bench_torch.py`). Per-iteration cost is the same in both rounds within 1 %.

| | yolo-burn (Vulkan) | PyTorch (ROCm) |
|---|---|---|
| forward, f32 | 326 img/s (24.5 ms) | 554 img/s (14.4 ms) |
| forward, f16 (`bench --f16`, 1000 iters) | 834 img/s (9.6 ms) | not measured |
| train step, f32 | 106 img/s (75.6 ms); 46 img/s (174 ms) with `YOLO_NO_FUSED=1` | 64 img/s (124 ms) |
| train step, `CUBEK_F32_STAGE=f16 YOLO_AMP=1` | 286 img/s (28.0 ms) | 170 img/s (47.0 ms, AMP) |

PyTorch's f32 forward is faster than yolo-burn's f32 forward (cause not investigated); yolo-burn's f16 forward and its
training are faster. An earlier version of this table gave
425 img/s for PyTorch's forward and 114 ms for the f32 train step; neither reproduces on the current stack.

Re-measured 2026-12-10 on the merged pre.3 build (main: cubecl 0.12.0-pre.3, burn 0.23.0-pre.3,
cubek 0.4.0-pre.3 + vendored patches; `YOLO_BENCH_NOSYNC=1`, 800 timed iterations, batch 8, 640 px, local LLM server
stopped; `scripts/bench_ultralytics.sh`; the two rounds agree within 0.3 %):

| | yolo-burn nosync |
|---|---|
| v8n f32 | 23.3 ms (343 img/s) |
| v8n f32 + `CUBEK_F32_STAGE=f16` | 10.8 ms (741 img/s) |
| v8n f16 | **7.1 ms (1131 img/s)** |
| v8n fp8 (`YOLO_FP8=1`) | **6.2 ms (1281 img/s)** |
| v11n f32 | 19.8 ms (404 img/s) |
| v11n f32 + `CUBEK_F32_STAGE=f16` | 11.6 ms (688 img/s) |
| v11n f16 | **7.6 ms (1052 img/s)** |
| v11n fp8 (`YOLO_FP8=1`) | **7.1 ms (1125 img/s)** |
| train step AMP (`CUBEK_F32_STAGE=f16 YOLO_AMP=1`) | v8n 31.0 ms (258 img/s), v11n 37.5 ms (213 img/s) |

Cold start (fresh autotune database) is 115-133 s by default, 37-47 s with `CUBECL_NO_PROBE=1 CUBECL_PROBE_SCALE=0.1`
(both opt-in; steady state unchanged). See `BENCHMARK_REPORT.md`.

History of the train step (img/s, same model and batch; each row is the code at that round, not re-measured): original
f32 step 43 (186 ms); round 8 (AMP) 132 (60.7 ms); round 9 162 (49.5 ms); round 10, fused loss, 223 (35.9 ms).

YOLO11n trained from scratch for 60 epochs on 512 synthetic 128 px images reaches mAP50 0.73 / mAP50-95 0.43 with no NaNs.

The parity tests need reference data: generate it with
`PYTHONPATH=~/onnx-extra ~/rocm-pytorch-venv/bin/python scripts/make_reference.py yolov8n <dir>/ref_yolov8n 128`
and run the tests with `YOLO_REF_DIR=<dir>`. They skip themselves when it is unset.

## Benchmarks vs Ultralytics

Measured 2026-12-04 on the same machine and GPU (AMD RX 9060 XT, 12 CPU threads). Ultralytics 8.4.214 on PyTorch 2.15
(ROCm) via `scripts/bench_torch.py`; yolo-burn is `yolo-burn bench` on Vulkan/RADV (`CUBEK_F32_STAGE=f16`, plus `YOLO_AMP=1`
for training). 640 px, batch 8, random input, 1000 timed forward / 400 timed training iterations after warm-up, the two
tools run alternately for 2 rounds (mean of the two shown; rounds agreed within 4 %).

**Training step** (forward + loss + backward + AdamW; the Ultralytics default is mixed precision, "AMP"):

| model | yolo-burn, AMP | Ultralytics, AMP | speed-up | Ultralytics, f32 |
|---|---|---|---|---|
| YOLOv8n | **28.1 ms (285 img/s)** | 47.0 ms (170 img/s) | 1.68x | 148 ms (54 img/s) |
| YOLO11n | **31.7 ms (253 img/s)** | 59.6 ms (134 img/s) | 1.88x | 141 ms (57 img/s) |

**Inference, f32 vs f32** (the fair comparison; forward only, no NMS; yolo-burn re-measured 2026-12-10 on main,
nosync, LLM server stopped, `scripts/bench_ultralytics.sh`; Ultralytics is the 2026-12-04 same-GPU ROCm measurement):

| model | yolo-burn f32 | Ultralytics f32 | result |
|---|---|---|---|
| YOLOv8n | 23.3 ms | 14.1-14.4 ms | **1.63x slower** |
| YOLO11n | 19.8 ms | 18.6-20.4 ms | parity |

**Inference, f16/fp8 vs Ultralytics f32** (different precision — shown for completeness, not as an iso-accuracy
comparison; yolo-burn 2026-12-10, Ultralytics 2026-12-04):

| model | yolo-burn f16 | vs Ultralytics f32 | yolo-burn fp8 | vs Ultralytics f32 |
|---|---|---|---|---|
| YOLOv8n | 7.1 ms (1131 img/s) | 1.99x faster | 6.2 ms (1281 img/s) | 2.28x faster |
| YOLO11n | 7.6 ms (1052 img/s) | 2.45x faster | 7.1 ms (1125 img/s) | 2.62x faster |

The honest headline is the f32 row: **on equal footing yolo-burn is 1.63x slower on YOLOv8n and at parity on
YOLO11n.** RDNA4 has no f32 matrix units, so the f32 convolutions run on scalar FMA; `CUBEK_F32_STAGE=f16` (f32
activations and BatchNorm, f16 GEMM inputs, f32 accumulate) recovers the gap and then some: v8n 10.8 ms (1.32x
faster), v11n 11.6 ms (1.66x faster), at ~1e-3 relative error on convolution inputs. The f16/fp8 rows above are
further along the same trade. AMP train step (2026-12-10): v8n 31.0 ms (1.52x faster than Ultralytics AMP 47.0),
v11n 37.5 ms (1.59x faster than 59.6). The detect path also gained a GPU confidence compaction before the NMS
readback (~3x faster sequential f16 detect). Ultralytics could not be re-run here (its PyTorch build is CUDA-only,
the GPU is AMD); its numbers are the same-GPU Linux ROCm measurement above. Details and caveats:
`BENCHMARK_REPORT.md`.

Caveats: yolo-burn's f16 and AMP paths round convolution inputs to f16 (gradient error vs f32 about 1e-3 relative, see
Round 4). The training numbers are steady-state step times on a fixed synthetic batch: they exclude the data loader and
kernel compilation (cached autotune results make a real run start in about 7 s; a fresh one takes 1-2 min). One GPU, one
machine, small models only; do not read these as results for other hardware.

**Accuracy and end-to-end training** (African Wildlife, 40 epochs from scratch, b16, 640 px; Round 13 and Round 16 below):
YOLOv8n reaches mAP50-95 0.64-0.66 against 0.590 for Ultralytics' default recipe, in 194-203 s against 255 s wall time;
YOLO11n 0.61-0.62 against 0.593, in 224 s against 327 s.

## Profiling notes

Host profile (`perf`, now enabled) and CubeCL's logger on `bench --train`, YOLOv8n 640 px batch 8:

- The 2-minute first step is the CubeCL kernel compiler (`cubecl_opt` dataflow solver, `pliron`, malloc) running on a
  single thread; ~1150 kernels are compiled. It is an upstream cost and is unaffected by `CUBECL_AUTOTUNE_LEVEL`.
- Steady state is GPU-bound: step time scales linearly with batch (b2 53 ms, b8 185 ms, b16 442 ms), the host threads
  are each 25–40 % busy, and `CUBECL_AUTOTUNE_LEVEL=balanced|extensive` makes no difference (187 ms).
  The remaining gap to PyTorch-ROCm (129 ms) is conv/matmul kernel speed in CubeCL versus MIOpen/rocBLAS.
- Two host-side stalls were removed anyway: the TAL assigner's top-k used Burn's host-side sort (now GPU argmax rounds,
  loss parity unchanged), and the benchmark no longer reads the loss back before the backward pass (~3 ms gain).

Per-layer conv check (`cargo run --release -p yolo-cli --example convbench` vs `scripts/bench_conv_torch.py`, b8):
Burn's conv forward+backward is 1–3 ms for the YOLOv8n shapes, within about 2x of MIOpen on mid-network layers and faster on the
first layers (MIOpen has no tuned database for gfx1200 and takes 14–59 ms there). There is no single slow conv kernel; the
~1.4x step gap is spread across the network, so a hand-written conv kernel is unlikely to close it.

Training-step breakdown (`YOLO_PHASES=1 yolo-burn bench --train`, each phase forced to finish, so it sums to more than the
real step): forward with autodiff 75 ms, loss + assigner 8 ms, backward 56 ms issue + 122 ms to finish with the optimiser (before the fused backward/optimiser below).
The training forward pass was ~3x slower than inference (26 ms), the largest single cost; the fused BatchNorm+SiLU kernels below remove most of that.

f16 (`bench --f16`): inference reaches 14.3 ms/iter (561 img/s, vs 25 ms in f32 and 18.8 ms for PyTorch fp32). Training with
f16 as the default float type gives NaN from the first iteration (no loss scaling, f32 master weights or f32 loss), so it is not
offered in `train`. f16 inference accuracy has not been validated against f32.

### Custom fused kernels (`crates/yolo-kernels`)

Hand-written CubeCL kernels exposed through Burn's backend-extension mechanism, each with a hand-written autodiff
backward and the generated Fusion wrapper:

- `scale_shift_silu(x, scale, shift)`: `silu(x * scale[c] + shift[c])` in one pass.
- `batch_norm_silu_train(x, gamma, beta, eps) -> (y, [mean; var])`: training-mode BatchNorm + SiLU. Per-channel statistics
  come from a two-stage reduction (thousands of threads per channel write partial sums of `x - K`, K being the channel's
  first element so a large mean does not destroy the variance; a tiny kernel combines them), then one kernel normalises,
  scales and applies SiLU. The backward is the full BatchNorm gradient including the paths through the statistics.
- `detection_loss(boxes, scores, anchors, labels, bboxes, mask, ...) -> [box, cls, dfl]`: the whole training loss
  with the task-aligned assigner, 7 kernels forward and 1 analytic backward (round 10 below).

Tests (`cargo test -p yolo-kernels`, on the GPU): forward, statistics and all gradients against composed Burn ops on odd
shapes (including one element per channel and fewer elements than threads); statistics at mean 1000 against an f64 host
reference (a naive variance fails this test: 2.67 vs 1.02); partially tracked inputs. Deliberately breaking the forward,
the statistics-path terms of the backward, or the variance shift each makes the matching tests fail.

Benchmark (`cargo run --release -p yolo-kernels --example bn_silu_bench`, batch 8, autodiff, ms per layer):

| layer | forward composed / apply-only / full | forward+backward composed / apply-only / full | full speedup (fwd, f+b) |
|---|---|---|---|
| 16 ch 320x320 | 3.30 / 2.00 / 1.08 | 12.29 / 7.12 / 4.33 | 3.07x, 2.84x |
| 32 ch 160x160 | 1.74 / 1.06 / 0.62 | 5.60 / 3.22 / 2.03 | 2.82x, 2.76x |
| 64 ch 80x80 | 1.00 / 0.58 / 0.30 | 2.58 / 1.58 / 1.00 | 3.38x, 2.57x |
| 128 ch 40x40 | 0.63 / 0.50 / 0.31 | 1.53 / 1.11 / 0.82 | 2.02x, 1.87x |
| 256 ch 20x20 | 0.50 / 0.43 / 0.24 | 1.11 / 0.98 / 0.59 | 2.14x, 1.87x |

Against Burn's own `BatchNorm` + SiLU (what the model used before) the full op is 2.1-3.0x faster forward and 1.6-1.9x
faster forward+backward per layer.

**Wired into the model.** `ConvBlock` uses `batch_norm_silu_train` for SiLU blocks in training mode on the autodiff device
(running statistics updated exactly as `BatchNorm` does); inference, export and non-SiLU blocks are unchanged.
The backward of that op is also three kernels (two-stage reduction for `dgamma`/`dbeta`, then `dx`) instead of ~20 composed
ops, and `yolo_kernels::optim::FusedAdamW` is a one-kernel-per-tensor AdamW that reproduces Burn's `AdamW` (tested over several
steps against it) and is used by `train` and `bench` with the same weight decay and gradient clipping.
Set `YOLO_NO_FUSED=1` to fall back to the stock BatchNorm+SiLU and AdamW. End-to-end training step, batch 8, 640 px:

| model | stock | + fused BatchNorm+SiLU | + fused backward and AdamW | total speedup |
|---|---|---|---|---|
| v8n | 186.5 ms (42.9 img/s) | 126.2 ms | 113.9 ms (70.2 img/s) | 1.64x |
| v11n | 229.7 ms (34.8 img/s) | 152.3 ms | 113.3 ms (70.6 img/s) | 2.03x |

Phase split for v8n (each phase forced to finish, so it sums to more than the real step): forward 37 ms, loss 9.5 ms,
backward 103 ms, optimiser 8.7 ms (it was 57 ms with Burn's composed AdamW). The remaining time is mostly convolution.
`cargo test -p yolo-core --test fused_bn` and `-p yolo-kernels` check that the fused paths give the same outputs, gradients,
running statistics and optimiser updates as the stock ones. A 15-epoch v8n run on the synthetic set follows the stock loss
curve (final loss 8.74 vs 9.23); both are far from converged at that length. f32 and NCHW only.

Convolution investigation: Burn already autotunes between direct, im2col and implicit-GEMM (CMMA) conv kernels, and the
driver exposes `VK_KHR_cooperative_matrix`. Timing the same YOLOv8n conv shapes with f16 as the default float type
(`CONV_F16=1 cargo run --release -p yolo-cli --example convbench`) gives only 1.3-2x on the mid-network layers (e.g. 128->128
3x3: 3.2 -> 1.8 ms forward+backward), so the remaining conv gap to MIOpen is not just missing matrix-unit use. Mixed-precision
convolutions would need loss scaling and change the numerics, so they were not enabled; a hand-written conv kernel (e.g.
Winograd) would have to beat CubeCL's tuned kernels on every shape and is not attempted.

## Known limitations

- **The very first run compiles ~1150 GPU kernels and tunes them (2-3 minutes, mostly measuring the candidates).**
  Compiled kernels and autotune results are stored (`target/environment/*.db`), so later runs start in seconds and
  only tune new shapes. `train --fresh-autotune` tunes everything again (1-2 min, ~1 ms per step faster afterwards).
  The kernels of a step compile together on all cores (round 21; `YOLO_PRECOMPILE=0` turns that off).
- Detection only (no segment / pose / classify / OBB). YOLO "x" sizes follow the same code as "l" but are untested.
- Optimiser is AdamW (not SGD) with cosine LR, warmup, EMA and gradient clipping; optimiser state is not
  saved, so `--weights` resumes from weights only.
- Augmentation: mosaic, random scale/translate, horizontal flip, HSV jitter. No mixup/copy-paste/rotation.
- Box drawing in `predict` has no text labels.
- Training from scratch on tiny data is slow to converge; start from converted pretrained weights for real work.
  Pretrained-weight fine-tuning itself has not been run (no checkpoints were downloaded).

## Tooling used

`cargo clippy -D warnings`, `cargo nextest`, `cargo llvm-cov`, `cargo deny` (`deny.toml`), criterion
(`cargo bench -p yolo-eval`), valgrind/callgrind, Miri and the AddressSanitizer/ThreadSanitizer (nightly).

### Experiment: f16 convolutions with built-in loss scaling (`YOLO_MIXED_CONV=1`; removed in round 6, replaced by `YOLO_AMP`)

Training-time convolutions can run in f16 while everything else (BatchNorm, SiLU, loss, optimiser, master weights)
stays f32. `ConvBlock::mixed_conv` divides the activation and the weight by 32 each, casts both to f16, convolves,
casts back and multiplies by 32². Backward gradients are therefore 1024x larger inside f16 (no underflow) and come
out exactly unscaled, so no optimiser or clipping changes are needed. `crates/yolo-core/tests/mixed_conv.rs` checks
forward/dx/dw against f32 with gradients of ~1e-6: relative error <= 2e-3.

| YOLOv8n, b8, 640 px | f32 convs | f16 convs |
|---|---|---|
| training step | 115.2 ms (69.4 img/s) | 105.3 ms (76.0 img/s) |
| forward / backward (forced-sync phases) | 34.5 / 97.8 ms | 31.2 / 99.0 ms |

Only ~9% faster: the convolutions are not simply compute-bound in f32, and the extra cast and scale kernels eat
part of the gain. A 15-epoch run on the synthetic set (128 px, batch 16) trains normally (final loss 7.23 vs 8.74 for
f32, mAP50 0.322 vs 0.232; single seed, both far from converged, so treat it as "no sign of instability", not
"better"). Off by default because the gain is small; enable with `YOLO_MIXED_CONV=1` on `train` or `bench`.

**Follow-up (profile of the f16 step, CubeCL logger, one steady-state step):** ~47 % of GPU time is the im2col/implicit-GEMM
matmuls behind the convolutions, ~9 % `CopyPerpendicular` (layout copies inside Burn's conv), ~10 % element-wise
(including my cast and scale ops), ~4 % slice-assign (concats). The single largest kernel was a 4.8 ms f16 matmul of the
first stride-2 layer, which has only 3 to 16 channels. Keeping convolutions with fewer than 32 input or output channels
in f32 (`YOLO_MIXED_MIN_C`, default 32) brings the YOLOv8n step to 100.1 ms (79.9 img/s), 13 % under the f32 step
(min 64: 102.6 ms). Not pursued: fusing the casts into the BatchNorm kernels (the whole element-wise share is ~10 %, so
the ceiling is about 5 % for a lot of dtype-generic plumbing) and a hand-written convolution kernel (`ConvStrategy`
autotune already chooses between direct, im2col and CMMA implicit-GEMM per shape).

**More small wins (same profile):** the six detection-head output convs have a bias whose gradient Burn computes with its
generic reduce (up to 2.2 ms for the 80-channel class branch). `yolo_kernels::channel_bias_add` does the add with a
backward that uses the custom per-channel sum (`tests/bias.rs`, mutation-checked), and the reduction split is capped at
512 partials per channel (was 2048; 256 to 1024 are all within noise). Together: 100.1 -> ~97.5 ms (f16 convs) and
115.2 -> 113.8 ms (f32). A 15-epoch run with the 32-channel cutoff reaches a final loss of 8.70 (f32 fused: 8.74), so
it still converges the same.

Remaining ideas, with rough ceilings from the profile (percent of GPU time): conv matmuls 47 % (only a better GEMM or
fewer/lower-precision FLOPs helps); NCHW<->NHWC layout copies inside Burn's conv 9 % (would need an NHWC model or an
upstream change); slice-assign from concats and C2f splits 4 % (write producers straight into concat slices);
element-wise glue 10 % (cast/scale and the loss; fusion of the casts is ~5 % at best); the optimiser's ~150 tiny
launches (~9 ms when forced to finish; a multi-tensor kernel would cut launch overhead).

### NHWC-native BatchNorm kernels, and what was ruled out

Burn's convolutions run in NHWC and hand back an NCHW *view* of the NHWC buffer. Every non-fused op that read that view as
NCHW paid a layout copy (`CopyPerpendicular`, 9 % of GPU time). The BatchNorm+SiLU forward/backward and the channel-sum
kernels now detect such views, read the NHWC buffer directly (consecutive threads on consecutive channels, so the reads
coalesce) and write their output as an NHWC buffer with an NCHW view, so conv -> BN -> conv chains stay copy-free
(`tests/fused.rs::bn_accepts_nhwc_buffers_for_input_and_gradient`, mutation-checked). Layout copies dropped from 11.8 ms to
1.3 ms per profiled step.

| YOLOv8n, b8, 640 px, training step | before | now |
|---|---|---|
| f32 convs | 113.8 ms (70.3 img/s) | 100.0 ms (80.0 img/s) |
| `YOLO_MIXED_CONV=1` | 97.5 ms (82 img/s) | 87.3 ms (91.7 img/s) |

(PyTorch-ROCm: 129 ms, 62 img/s; the original Burn step was 186.5 ms.) A 15-epoch run with the mixed-precision path still
trains normally (final loss 9.21, stock f32 9.23; single seed).

Measured and not worth doing:
- Multi-tensor optimiser: the 183 AdamW launches take 0.5 ms of GPU time per step in total; the ~9 ms seen with forced syncs is
  host launch latency that overlaps with GPU work in a normal step.
- Fusing the f16 casts into the BatchNorm kernels: the whole cast/scale overhead is ~3.5 ms of a 117 ms profiled step
  (ElemwiseFuse 7.8 ms with f16 convs vs 4.3 ms without), so about 2 ms could be recovered, at the price of two-dtype kernels.
- Fusing concats / writing into concat slices: slice-assign is 4 ms and moves the same bytes however it is launched; only
  producing directly into the slice would remove it.
- Convolution GEMMs (now ~50-60 % of the step): Burn already autotunes direct / im2col / CMMA implicit-GEMM per shape; a
  hand-written kernel would have to beat those on every shape.

### Profiling round 3: the real training loop, host side, loader, start-up

Tools: `YOLO_TRAIN_TIMING=1 yolo-burn train` (per-phase wall and main-thread CPU time), `perf` (with call graphs and
context-switch sampling), `radeontop`, the CubeCL kernel profiler, `heaptrack`, and `examples/loaderbench` (data loader).

| Finding | Change | Effect |
|---|---|---|
| `train` ran at 161 ms/iter while `bench` (no clipping) ran at 100 ms: Burn's per-tensor `clip_by_norm` adds ~6 ops per parameter, ~57 ms/iter of host work on the fusion thread | norm clipping fused into the AdamW kernel (sum-of-squares kernel + coefficient in the update; tested against Burn's clipping) | 161 -> 105 ms/iter, then ~100 ms with the loader changes |
| Every run spent 2-4 min compiling ~1150 kernels (single-threaded) | `persistence` feature + CubeCL compilation cache | `bench --train` start-up 243 s -> 5 s; `val` 39 s -> 0.2 s |
| Stored autotune results gave 3-4 % slower steps than tuning in-process | `train` re-tunes each run (~70 s); other commands reuse stored results (reverted in round 13: stored results are the default, `--fresh-autotune` re-tunes) | |
| Loader: 30 ms/image/worker at 640 px (PNG decode 28 %, affine 19 %, out-of-line `roundf`/`floorf` 13 %, HSV 11 %) | raw-buffer affine/HSV, `x86-64-v3` build, u8 batches scaled on the GPU, default workers = threads - 2 | 18-19 ms/image (letterbox only: 5.4 -> 3.0 ms) |
| Stage-2 BN reductions: one thread per channel looping over up to 512 partials, ~50 us per launch | one workgroup per channel, shared-memory tree | YOLO11n step 96.8 -> 92.6 ms |
| f16 inference unvalidated | `val`/`predict --half` (weights cast after loading) | mAP within 0.003 on three models, -0.022 mAP50 on one 640 px model; opt-in |

Current (YOLOv8n / YOLO11n, b8, 640 px, f32): 98.4 / 92.6 ms per `bench` step; YOLOv8n with `YOLO_MIXED_CONV=1`: 85.2 ms.

Measured and not kept:
- Reading the loss back after queuing the step (instead of before the backward pass): 6.7 -> 9.8 s/epoch, because the
  readback then waits for the whole step. Summing losses on the GPU and reading every 50 iterations: no change. The
  per-iteration readback is not what limits the loop.
- A fused EMA kernel: slower than Burn's own fusion of the three EMA ops.
- Preparing batches ahead on a separate thread (next epoch's loader started early, device tensors created ahead of the
  step): the 3-4 ms/iter of "wait data" went to 0 but reappeared as forward-enqueue time, 6.14 -> 6.28 s/epoch. The wait
  overlaps with GPU work already queued (the backward pass and optimizer step), so it was never on the critical path; the
  upload itself is already asynchronous (queued on Burn's stream, ~10 MB of u8 per batch).
- mimalloc as global allocator: perf showed the device thread blocking in glibc `free` (arena lock), but replacing the
  allocator did not change iteration time.

What limits the step now: the GPU is ~84-90 % busy (radeontop) and no host thread is saturated. The main thread spends most of
its CPU spinning on Burn's fusion queue (`ChannelDeviceHandle::submit_inner`), which in turn waits on the device thread
(memory-pool bookkeeping, Vulkan submission). Burn makes ~1.25 M heap allocations per second (heaptrack; peak heap only 83 MB).
The remaining gains are in fewer ops per step (each op costs host time in three threads) and in the convolution GEMMs.

### Patched Burn/CubeCL (round 4): a gradient bug, and f16 matrix units for f32 training

Two local patches, both in `vendor/` (see `vendor/README.md`; nothing is sent upstream):

- **Bug fix in `burn-cubecl`** (pointwise conv gradients). A whole-model gradient comparison
  (`examples/gradstep` + `scripts/compare_gradstep.py`) traced a wrong gradient to the detection head's 1x1 output
  convs: their upstream gradient is a slice of the concatenated `[B, A, C]` head gradient, and Burn's pointwise im2col
  gradient kernels ignored its batch stride, so batch items 1..B-1 used the wrong rows (input-gradient error 9x its
  norm against an f64 reference; 1.5e-7 after the fix). The box/DFL branch and everything below it trained on
  corrupted gradients whenever autotune picked these kernels. Regression test: `crates/yolo-kernels/tests/conv_sliced_grad.rs`.
- **`CUBEK_F32_STAGE=f16`** (opt-in): RDNA4 has no TF32, so CubeCL never used the matrix units for f32 work. The patch
  lets f32 matmuls/convs round inputs to f16 in shared memory and accumulate in f32 on the cooperative-matrix units.
  Whole-model gradient vs f32: 1.4e-3 relative (bf16: 4 %, so f16 is the one to use).

YOLOv8n on the 512-image synthetic set, 640 px, batch 8, 15 epochs:

| Build | mAP50-95 @5 | @10 | @15 | s/epoch |
|---|---|---|---|---|
| before the fix | 0.091 | 0.523 | 0.804 | 6.6 |
| fixed, f32 | 0.712 | 0.872 | 0.909 | 6.4 |
| fixed, `CUBEK_F32_STAGE=f16` | 0.756 | 0.851 | 0.908 | 5.8 |

`bench --train` (b8, 640 px): YOLOv8n 98.7 -> 78.3 ms/step (forward 34.4 -> 17.9 ms), YOLO11n 91.5 -> 82.5 ms with
`CUBEK_F32_STAGE=f16`. Without loss scaling, f16 inputs flush gradients below ~6e-8 to zero (`examples/convcheck` with
`CONVCHECK_UP_SCALE=1e-7`); this did not show in the model gradients above, but it is why the option stays opt-in.

Other findings this round: a dedicated transfer queue is not used (wgpu opens one queue, family 0; RADV hides the
SDMA queue unless `RADV_PERFTEST=transfer_queue`), and is not worth adding: a batch upload is ~0.4 ms of a ~100 ms
step. `RUST_LOG=cubecl_wgpu=debug yolo-burn doctor` lists the device's cooperative-matrix configurations.

### Round 5: the host side, after the f16 stage

With `CUBEK_F32_STAGE=f16`, `bench --train` (YOLOv8n, b8, 640 px) runs at ~72 ms/step with the GPU **~90 % busy**
(radeontop), so host stalls are now worth at most ~7 ms. `perf` shows the three Burn threads (main, fusion `DSU`, device
`DSD`) each on-CPU only 35-40 % of the time, mostly spinning on each other's queues; the device thread's top function is
the memory pool's `MemoryPage::coalesce`. Tried, each with a patched Burn/CubeCL where needed, none kept:

| Change | Result (ms/step, noise ~±1.5) |
|---|---|
| Device-channel batch 8 / 32 (stock) / 128 tasks (`cubecl-common`) | 74.5 / 72.7 / 75.1 |
| Coalesce memory pages only when a reservation fails (`cubecl-server`) | 72.4 vs 72.1 |
| Sync every 4 steps instead of every step (`YOLO_BENCH_SYNC_EVERY=4`) | 78.1 vs 79.9 (-2 %) |
| EMA as one flat buffer (1 concat + 1 blend instead of 3 ops x ~300 tensors) | EMA enqueue 8.4 -> 4.3 ms, epoch 5.2 -> 5.5 s |

Host time removed from one stage reappears as queue back-pressure in the next, because the GPU is the bottleneck: in
the CubeCL kernel profile, matmul/conv kernels are 61 % of GPU time; 938 of 1430 launches per step run under 20 us.

Kept: `YOLO_BENCH_SYNC_EVERY`, and a separate CubeCL environment (`target/environment/default-f32stage-f16.db`) when
`CUBEK_F32_STAGE` is set. The persisted autotune keys do not record the stage precision, so a shared database made
non-`train` commands reuse kernel choices tuned for f32 (f16 bench with stored results: 90.8 -> 81.5 ms).

### Round 6: f16 activations (`YOLO_AMP=1`), and fewer small kernels

**Mixed precision (`YOLO_AMP=1`, opt-in).** Under AMP, training stores and convolves activations in f16. The image is
cast once at the input. Conv weights are cast per step from the f32 master copy, and the GEMMs accumulate in f32.

What stays f32:
- BatchNorm statistics and parameters, read and written by the fused kernels;
- grouped (depthwise) convolutions, because Burn's direct f16 kernels for them are several times slower;
- the attention softmax;
- the head outputs, the loss and the optimiser.

The loss is scaled dynamically, like PyTorch's `GradScaler`:
- Start at 65536 (`YOLO_LOSS_SCALE`). Halve the scale on overflow; double it after 2000 clean steps
  (`YOLO_LOSS_SCALE_GROWTH`).
- The fused AdamW multiplies gradients by 1/scale before clipping, and leaves a tensor unchanged if its gradient
  norm is not finite.
- AdamW also chains a device-side overflow count through a step's update kernels. The training loop reads it one step
  late, after the next loss readback, so detection adds no extra sync.
- Unlike `GradScaler`, an overflowing step is skipped per tensor rather than as a whole step.

AMP runs use their own autotune database.

Tests: `tests/fused.rs::bn_f16_activations_with_and_without_silu` and `tests/adamw.rs`, which cover unscaling with and
without clipping, non-finite gradients and the overflow count.

| `bench --train`, b8, 640 px, `CUBEK_F32_STAGE=f16`, fresh autotune | f32 activations | `YOLO_AMP=1` |
|---|---|---|
| YOLOv8n | 69.7 ms | 63.9 ms (-8 %) |
| YOLO11n | 73.9 ms | 85.4 ms (+16 %) |

AMP helps YOLOv8n but not YOLO11n, whose narrow layers get slower f16 GEMM choices from autotune (matmul time
36.5 -> 42.9 ms in the kernel profile). Before depthwise convs were kept in f32, YOLO11n under AMP took 116 ms.

Training quality, YOLOv8n, 512-image synthetic set, 640 px, batch 8, 15 epochs:

| Build | mAP50-95 @5 | @10 | @15 | s/epoch |
|---|---|---|---|---|
| `CUBEK_F32_STAGE=f16`, this round's kernels | 0.760 | 0.857 | 0.913 | ~5.1 |
| + `YOLO_AMP=1` | 0.741 | 0.888 | 0.920 | ~4.8 |

The loss scale settled at 4096 after 4 overflow steps in the first epoch. A 5-epoch YOLO11n AMP run also trained
normally: scale 2048, mAP50-95 0.627.

**Fewer small kernels (all modes).**
- **BatchNorm running statistics.** The momentum update now happens in the stage-2 statistics kernel. The non-SiLU
  ConvBlocks (SPPF `cv1`, attention, PSA FFN) also use the fused kernels now, through a compile-time activation flag.
  Each BatchNorm drops two element-wise launches and about 8 host-side ops.
- **AdamW.** Tensors of up to 16384 elements get the sum of squares and the update in a single launch from one
  workgroup. With clipping, sum-of-squares launches go from 183 to 40 per step.
- **C2f.** Instead of `chunk` followed by `cat([a, b, m1, ...])`, the block concatenates `[y, m1, ...]` and slices only
  the half its bottlenecks need. This is the same arithmetic (parity tests pass) with one zero-filled gradient
  buffer, one copy and one add fewer per block.

With them, `bench --train` (f16 stage, fresh autotune) runs at 69.7 ms for YOLOv8n and 73.9 ms for YOLO11n
(round 4: 78.3 / 82.5 ms). Runs that reuse stored autotune results vary by about ±5 ms, so how much each change
contributed is not separated.

Not fixed in round 6 (both done in round 7 below): gradient accumulation adds from Burn's autodiff, and the per-step
weight casts under AMP.

### Round 7: no weight casts under AMP, gradient adds folded into BatchNorm

**f16 weights with f32 masters in the optimiser.** Under AMP the model now holds the dense conv weights in f16
(`yolo_core::blocks::amp_weights`). Depthwise conv weights, BatchNorm parameters and biases stay f32.
- `FusedAdamW` keeps each f16 weight's f32 master copy in its state (`FusedAdamWState::master`, created on the first
  step).
- The update kernel reads the f16 gradient, updates the master and writes the new f16 weight in the same pass. Before,
  each step cast every weight to f16 in the forward pass and its gradient back to f32 in the backward pass.
- The EMA, evaluation and saved weights use an f32 copy.
- Tests: `tests/adamw.rs::f16_parameter_with_f32_master_matches_f32_reference` and
  `crates/yolo-core/tests/amp.rs`.

**Gradient accumulation (local `burn-autodiff` patch, see `vendor/README.md`).** When an activation feeds two ops,
Burn adds the two gradients in a separate kernel as soon as the second arrives. The patch keeps the parts apart until
they are read. The fused BatchNorm backward takes them unsummed and adds two parts inside its own kernels. Most
multiply-used activations here are BatchNorm outputs: C2f `cv1`, the neck's skip connections and the detection-head
inputs. Every other reader still gets the summed gradient. Burn's backward also installed a gradient-sync hook that
does nothing without distributed parameters, but whose presence forced the immediate adds; it is now skipped in
that case.

Kernel profile, YOLOv8n under AMP, one step:

| | before | after |
|---|---|---|
| launches | 1578 | 1406 |
| weight casts | 106 | 16 |
| standalone gradient adds | 69 (1.8 ms) | 37 (0.7 ms) |
| GPU time (serialised) | 102.6 ms | 100.5 ms |

Some of the removed add work reappears inside fused element-wise kernels. Deferral by itself is neutral: YOLO11n base
measured 76.6 / 76.1 ms with deferral against 82.3 / 76.1 ms with Burn's immediate adds.

`bench --train`, b8, 640 px, f16 stage, fresh autotune, two runs each:

| | f32 activations | `YOLO_AMP=1` |
|---|---|---|
| YOLOv8n | 78.0 / 72.4 ms | 65.6 / 67.7 ms |
| YOLO11n | 77.1 / 77.5 ms | 67.0 / 66.4 ms |

YOLO11n now gains from AMP as well; it was 85.4 ms in round 6, when each step still cast its weights. The f32 baseline
reads a few ms above round 6 (69.7 / 73.9). The deferral A/B above shows the patch is not the cause, so this is the
usual run-to-run spread.

15 epochs, 512-image synthetic set, 640 px, batch 8:

| Run | mAP50-95 @5 | @10 | @15 | s/epoch (steady) |
|---|---|---|---|---|
| YOLOv8n, f32 activations | 0.713 | 0.849 | 0.908 | 5.5 |
| YOLOv8n, AMP | 0.760 | 0.894 | 0.916 | 5.2 |
| YOLO11n, f32 activations | 0.678 | 0.878 | 0.919 | 6.3 |
| YOLO11n, AMP | 0.427 | 0.865 | 0.918 | 5.5-6.3 |

The loss scale settled at 4096 (YOLOv8n) and 2048 (YOLO11n) after 4-5 overflow steps in the first epoch. Each row is a
single seed. YOLO11n under AMP started slower but ended level with f32.

### Round 8: matrix-unit tile sizes for RDNA4

The implicit-GEMM convolutions (`MatmulEntry` in the profile) took 54 % of a YOLOv8n AMP step. CubeCL gives each of
them a single tiling from one heuristic, which on this GPU (wave64, f16 stages) works out as:
- 4 planes (waves) per workgroup, each owning a 16x64 strip of the output (1x4 WMMA tiles of 16x16x16);
- a 64x64 workgroup tile and a k step of 64;
- 2 planes and a 32x32 tile when the layer has 64 or fewer output channels, which covers most of YOLOv8n's large
  feature maps (m = 12800-204800 rows).

**No single tiling is better.** With an experimental override (`CUBEK_PLANE_TILING`, see `vendor/README.md`)
applied to every convolution, fresh autotune, YOLOv8n AMP:

| override (rows, planes, n tiles, k tiles) | ms/step |
|---|---|
| heuristic | 65.9 |
| 2 rows per plane | 66.4 |
| 2, 2, 2, 4 | 66.2 |
| k step 128 / 32 | 69.6 / 65.5 |
| 1 plane / 1 n tile | 74.1 / 72.4 |

**Per shape, the heuristic is rarely the best.** So autotune now also gets 8 relative variants of the same kernel
(local burn-cubecl and cubek-matmul patches): 2 or 4 rows of tiles per plane, 2x or 4x the n tiles, half the n
tiles, and a 128-deep k step, plus combinations. The autotune log of a YOLOv8n AMP run shows:
- 3x3 convs mostly take 2-4 rows by 2x n, 10-15 % faster than the heuristic;
- 1x1 convs take 2 rows, about 15 % faster;
- weight gradients (long k, small m and n) take half n with the deep k step;
- the heuristic's own tiling still wins 5 of about 100 shapes.

Every variant is checked against the direct kernels for forward, input and weight gradients
(`crates/yolo-kernels/tests/conv_tiling.rs`; the test covers 20 distinct tilings).

A/B in one binary (`CUBEK_PLANE_TILING_VARIANTS=0` makes the variants repeat the default tiling), `bench --train`,
b8, 640 px, f16 stage, fresh autotune, alternating runs:

| | variants off | variants on |
|---|---|---|
| YOLOv8n, AMP | 64.4 / 65.2 / 67.2 ms | 60.7 / 60.9 / 60.1 ms |
| YOLOv8n, f32 activations | 71.8 / 71.8 ms | 69.8 / 68.4 ms |
| YOLO11n, AMP | 61.7 / 62.3 / 62.1 ms | 63.4 / 60.0 / 60.2 ms |
| YOLOv8n forward only (AMP bench) | 15.6 ms | 13.8 ms |

In a profiled YOLOv8n AMP step (kernels serialised), the implicit-GEMM and matmul kernels went from 73.6 to 60.8 ms,
and the whole step from 112.4 to 99.7 ms.
- Tuning cost: with the kernel cache warm, the first step takes about 58 s either way. The first run after a build
  compiles the new kernels once (1.5-3 min).
- Spread: one earlier YOLO11n AMP run measured 76.5 ms. Fresh autotune occasionally picks a poor kernel on a noisy
  measurement, and more candidates give it more chances. Today's YOLO11n baseline (62 ms) also reads lower than
  round 7's (67 ms), so compare within one A/B rather than across rounds.

Ruled out:
- **Wave32 planes.** CubeCL uses wave64 on this discrete GPU and Burn's runtime offers no way to pin the subgroup
  size, so it was left as is.
- **The convolution crate's own stage-size heuristic** (`cubek-convolution`, `convolution_matmul_selection`). It is
  not called by any of these kernels; they go through cubek-matmul's plane selector.

### Round 9: profiling pass (GPU kernels, host, loader, GPU clocks) and the training recipe

Tools: CubeCL's kernel profiler (`CUBECL_DEBUG_OPTION=profile`), the autotune log (`[autotune.logger]` in a
`cubecl.toml`), `perf` on the host and the loader, a sysfs sampler for GPU busy/clock/power, `YOLO_TRAIN_TIMING`,
`YOLO_PHASES`, and Ultralytics on the same data for accuracy.

**Strided and early-layer convolution gradients (local burn-cubecl patches, see `vendor/README.md`).** Two existing
CubeCL kernels were limited to CUDA and never ran on Vulkan:
- The stride-phase input gradient: stride-2 input gradients fell back to a transposed convolution (YOLOv8n: 3.07 ->
  1.00 ms per step).
- The split-K weight gradient: the early layers have few channels and reduce over 10^5-10^6 pixels; their weight
  gradients took 1.1-2.2 ms each (YOLOv8n: 6.9 -> 2.9 ms per step).

`bench --train`, b8, 640 px, f16 stage, fresh autotune, 100 timed steps, both switches off / on:

| | before | after |
|---|---|---|
| YOLOv8n, AMP | 61.8 / 62.8 ms | 50.9 / 49.5 ms |
| YOLO11n, AMP | 61.9 / 61.2 ms | 54.2 / 50.0 ms |
| YOLOv8n, f32 activations | 68.9 / 68.3 ms | 59.0 / 57.4 ms |

**The training loop was ~20 ms per step slower than the bench**, with the same GPU work (profiled 78 vs 81 ms). The
loader's augmentation used 4-5 of the 6 CPU cores and starved CubeCL's submission threads, leaving the GPU idle in
between; per-step readbacks added a little more.
- The loader went from 31.5 to 14.2 ms per augmented image: SIMD resize (`fast_image_resize`; `image`'s resize was
  45 % of the loader), a scale/translate warp with per-column weights and integer blending, HSV without divisions,
  and a row-wise paste into the mosaic canvas.
- `--cache auto|ram|none` keeps resized images in RAM (`auto`: when they fit in 4 GB); 5.2 ms per image then.
- Default loader workers: a third of the CPU threads, 2 to 4 (was threads - 2, up to 8; 8 workers were slower).
- The loss and the AMP overflow count are read back every 16 steps after warmup (`YOLO_SYNC_EVERY`), not every
  step. The overflow counter accumulates on the GPU, so loss scaling just reacts later; overflowing tensors still
  skip their update in the kernel.
- Each batch's augmentation is now seeded by batch, not by worker thread, so runs with the same seed are
  reproducible.

YOLOv8n AMP on the 512-image synthetic set, b8: 4.4-4.7 s per epoch -> 3.2-3.3 s (about 50 ms per step, as in the
bench).

**Accuracy against Ultralytics.** African Wildlife (Ultralytics' 4-class set, 1052 train / 225 val images,
AGPL-3.0), YOLOv8n from scratch, 40 epochs, b16, 640 px, AMP; final mAP50-95:

| recipe | seed 0 | seed 1 |
|---|---|---|
| Ultralytics 8.4 (PyTorch ROCm, default recipe) | 0.590 | |
| this project, previous defaults | 0.648 | 0.646 |
| + no decay on 1-D parameters, warmup max(3 epochs, 100 steps), close_mosaic 10 (**new defaults**) | 0.661 | 0.644 |
| same, lr 0.00125 (Ultralytics' lr for 4 classes) | 0.659 | 0.654 |
| same, lr 0.00125, without close_mosaic | 0.652 | 0.652 |
| previous defaults + close_mosaic 10 only | 0.637 | |

The gains are small (+0.005 to +0.01 on two seeds) but every Ultralytics-aligned variant beat the old defaults, so
they are the defaults now (`--warmup-epochs`, `--close-mosaic`; BatchNorm parameters and biases are not decayed).
For runs of 10 epochs or fewer, `--close-mosaic 10` means no mosaic at all, as in Ultralytics. Wall time for the
40 epochs: Ultralytics 5.0 min; this tool 4.1 min of training plus 1-3 min of start-up (fresh autotune and, the first
time, kernel compilation).

**GPU clocks are bistable on this workload.** The same binary ran a YOLOv8n step in 49 ms at 3.2 GHz / 102 W or in
85 ms at 1.6-1.8 GHz / 53 W, with the GPU 80-84 % busy in both. The driver's automatic clock management settled on
one or the other; a run that starts with a minute of autotune ends up in the fast state, a run that reuses stored
autotune results in the slow one. That is why stored results looked slower when the kernel cache was added (commit 7869a7a) and why some YOLO11n runs read
70-76 ms instead of ~60 ms; the kernels chosen are not the cause (profiled per kernel, the stored ones were as fast).
The `COMPUTE` power profile (`pp_power_profile_mode`) did not change it. Forcing the clock level
(`power_dpm_force_performance_level=high`, root) was not tried here; it would make step times consistent and allow
reusing stored autotune results (start-up in seconds), at the cost of higher idle power while it is set.

Measurement notes:
- `bench` now times 100 steps by default; 20 steps read a few ms high or low.
- The kernel profiler changes autotune decisions (it chose the transposed-convolution fallback for stride-2 input
  gradients that normal runs never use), so compare profiles only with each other.
- The tile sweep at the start of round 8 ran with stored autotune results enabled and forced (bad) tilings; its
  stored matmul choices stayed valid in `target/environment/default-f32stage-f16-amp.db` and were replayed by later
  cached runs. That database was cleared.

Still open:
- The loss and the task-aligned assigner: ~300 small kernels, about 10 ms of a profiled 80 ms step (done in round 10).
- The first layer's weight gradient (3 -> 16 channels at 640 px) is still 1.7 ms with split-K.
- Start-up: 1-3 min of fresh autotune per `train` run (see the clock note above; stored results are the default since
  round 13).

### Round 10: the loss and the assigner as fused kernels

The detection loss (task-aligned assigner, CIoU box loss, BCE class loss, DFL) was ~300 Burn tensor ops per step,
each a small kernel plus host-side work (autodiff graph, fusion, launches), and its backward about as many again. It
is now a backend-extension op in `crates/yolo-kernels/src/loss.rs`: 7 kernels forward and 1 backward.

- Forward: decode the predicted boxes; CIoU overlap and alignment metric per (image, gt, anchor); top 10 anchors per
  gt (one workgroup per gt, ten rounds of a max reduction; ties go to the lowest index, as the repeated argmax of the
  tensor version); resolve anchors claimed by several gts; per-gt maxima for the score normalisation; per-anchor
  losses; one workgroup sums them.
- Backward: one kernel writes both input gradients analytically (sigmoid minus target for the classes; CIoU through
  the DFL expectation, plus the DFL cross-entropy gradient for the boxes). The forward keeps only the per-anchor
  target (score, class, box), 24 bytes per anchor.
- `YOLO_FUSED_LOSS=0` selects the tensor-op version (`detection_loss_reference`), which stays as the test reference.
- The tensor version could not train a single-class dataset (Burn's `one_hot` rejects one class); the fused one can.

Checks: loss items and both gradients agree with the tensor version to < 3e-6 relative (`tests/fused_loss.rs`, three
shapes including 80 classes, images without boxes and padded targets), and `loss_parity` against Ultralytics gives
the same agreement as before.

`bench --train`, b8, 640 px, f16 stage + AMP, fresh autotune, 100 steps, tensor-op loss / fused:

| | tensor-op loss | fused |
|---|---|---|
| YOLOv8n | 48.8 / 48.6 ms | 36.3 / 35.5 ms |
| YOLO11n | 48.6 / 49.0 ms | 40.8 / 39.6 ms |

The gain (~12 ms on YOLOv8n) is larger than the ~10 ms the loss took in the kernel profile, because the host-side
cost of issuing ~600 ops also went away. African Wildlife, YOLOv8n, 40 epochs (as in round 9): 6.0 -> 4.7 s per
epoch. Final mAP50-95, which varies by ~0.01 between reruns of the same configuration:

| | seed 0 | seed 0, rerun | seed 1 | mean |
|---|---|---|---|---|
| tensor-op loss | 0.661 | 0.652 | 0.644 | 0.652 |
| fused | 0.645 | 0.655 | 0.645 | 0.648 |

The per-epoch loss values follow the same curve (epoch 39: box 0.842 / cls 0.766 / dfl 1.338 fused, 0.838 / 0.771 /
1.358 tensor-op).

### Round 11: command dependencies (barriers) on the Vulkan path

CubeCL submits everything to one Vulkan queue (wgpu exposes one), and each upload ends the current command buffer;
those were left as they are (an image batch is ~10 MB, ~0.5 ms). Between kernels, CubeCL's Vulkan path declared
every buffer of every dispatch read-write to wgpu, which then put a full pipeline barrier before every dispatch:
independent kernels (the two head branches, a layer's input and weight gradients, optimizer updates) never
overlapped.

- Declaring only the written buffers read-write: no measurable change. Nearly every kernel writes, and its output's
  pooled buffer was used before, so nearly every dispatch still got a barrier.
- Byte-range tracking (local `cubecl-wgpu` patch, `vendor/README.md`): a barrier only when a dispatch reads bytes
  written since that buffer's last barrier, or writes bytes read or written since. In steady YOLOv8n training, 75 % of
  dispatches still need one (the step is mostly a chain of dependent kernels); 25 % now run without one.

`bench --train`, b8, 640 px, AMP, fresh autotune, interleaved (`CUBECL_WGPU_BARRIERS=upstream` / default):

| | upstream barriers | range tracking |
|---|---|---|
| YOLOv8n | 36.3 / 35.5 / 35.5 ms | 35.0 / 35.0 / 35.0 ms |
| YOLO11n | 40.2 / 39.6 ms | 40.1 / 39.7 ms |

About 0.6 ms (2 %) on YOLOv8n, nothing measurable on YOLO11n. African Wildlife, 40 epochs, seed 0: mAP50-95 0.633
and 0.660 with range tracking, 0.642 with upstream barriers (the spread of earlier reruns: 0.644-0.661).

Ruled out: bigger command buffers (`CUBECL_WGPU_MAX_TASKS=256`): 39.5 ms instead of 35.5 (the GPU starts later).
A first version kept the records across command buffers; it missed barriers (21 tests failed), because wgpu records
the first transition of a buffer in a command buffer as a barrier before the whole command buffer, not at that
point. The records now restart with each command buffer.

Vulkan synchronization validation reports 0 errors either way, but it cannot see accesses through device addresses,
so it does not check this; the GPU test suite does (it caught the bug above). `bn_f16_activations_with_and_without_silu`
is flaky (random f16 inputs, tolerance 1e-3 on a gradient that sometimes measures 1.2e-3); it failed once with upstream
barriers too.

### Round 12: batch uploads on the transfer queue (opt-in)

An image batch (u8, ~10 MB at b8, ~20 MB at b16) is copied over PCIe on the same queue as the kernels, so the
kernels wait for it. A local `cubecl-wgpu` patch can put uploads of 1 MiB or more on a second queue instead (see
`vendor/README.md`): `CUBECL_WGPU_UPLOAD_QUEUE=transfer` with `RADV_PERFTEST=transfer_queue` (RADV hides its
transfer-only SDMA family otherwise), or `=compute` (the async compute family). Only the final VRAM-to-VRAM copy
into the tensor (~0.1 ms) stays on the main queue.

African Wildlife, YOLOv8n, b16, 640 px, AMP; sum of epochs 3-7 (330 steps), alternating runs:

| uploads | run 1 | run 2 |
|---|---|---|
| main queue (default) | 20.6 s | 20.8 s |
| transfer queue (SDMA) | 20.4 s | 20.4 s |
| async compute queue | 20.5 s | 20.5 s |

About 0.9 ms per step (1-1.5 %) with the transfer queue, as expected for ~20 MB over PCIe; close to the resolution of
the measurement (epoch times are printed to 0.1 s). `bench` cannot show it: it makes its inputs on the GPU. Left
opt-in, because the gain is small and the transfer queue needs a RADV testing flag.

The validation layer caught three bugs in the first version (wgpu emitted invalid queue-family fields in barriers on
the shared slots, two copies into a slot lacked a GPU-side dependency, a slot buffer was destroyed twice); after the
redesign above (wgpu never sees the slots; the second queue waits for the slot's previous copy-out), a training run
under the validation layer gave 0 errors.

### Round 13: against Ultralytics again, stored autotune results by default, and a profile

Full GPU test suite (`cargo test --workspace -- --test-threads=1`, Ultralytics reference data): 66 passed, 0 failed.

**Step time**, b8, 640 px, two alternating rounds; Ultralytics on PyTorch 2.15 ROCm (`scripts/bench_torch.py`, now
with an `amp` option, since Ultralytics trains with autocast):

| | this tool, AMP | PyTorch AMP | PyTorch f32 |
|---|---|---|---|
| YOLOv8n train step | 34.9 / 35.0 ms | 49.9 / 49.8 ms | 141 / 125 ms |
| YOLO11n train step | 40.2 / 40.4 ms | 63.2 / 62.9 ms | 142 / 142 ms |
| YOLOv8n forward | 13.5-13.6 ms | 15.5-15.8 ms | 14.4-15.5 ms |
| YOLO11n forward | 13.6 ms | 20.2-20.6 ms | 20.4-20.6 ms |

**African Wildlife, 40 epochs from scratch**, b16, 640 px, seed 0, validation every epoch (Ultralytics 8.4 default
recipe; its run is deterministic and reproduced its earlier 0.590 exactly):

| | wall time | first epoch | steady epoch | final mAP50-95 |
|---|---|---|---|---|
| YOLOv8n, stored autotune results (2 runs) | 203 / 194 s | 6.9 / 6.8 s | 4.9 / 4.7 s | 0.647 / 0.640 |
| YOLOv8n, fresh autotune | 285 s | 95 s | 4.8 s | 0.662 |
| YOLOv8n, Ultralytics | 255 s | 11 s | 6.0 s | 0.590 |
| YOLO11n, stored autotune results (2 runs) | 224 / 224 s | 8.4 / 8.4 s | 5.4 / 5.4 s | 0.619 / 0.611 |
| YOLO11n, fresh autotune | 344 s | 136 s | 5.2 s | 0.632 |
| YOLO11n, Ultralytics | 327 s | 34 s | 7.1 s | 0.593 |

**Stored autotune results are now the default for `train`** (`--fresh-autotune` re-tunes). Stored results cost
about 1 ms per step (YOLOv8n 35.9 vs 35.0 ms, YOLO11n 41.7 vs 40.3 ms) and save 1-2 min per run, so re-tuning only
pays off after several hours. The GPU clock was logged at 1 Hz in all 10 cached runs: no run fell into the slow
1.6-1.8 GHz state of round 9 (2.5-3.0 GHz while busy), with the clock on `auto`. The two cached YOLO11n runs ended
0.01-0.02 below the fresh one; two runs are not enough to tell whether that is noise.

**Indirect dispatch** is not used on this path: no Burn or cubek kernel used here launches with
`CubeCount::Dynamic`, and every grid size is known on the host. It would not be cheaper: an indirect dispatch costs
the same to record and adds a GPU read of the grid; it only saves a readback when the size depends on GPU results.
The host is not the limit anyway (below).

**Profile**, `bench --train`, b8, YOLOv8n, stored autotune results:
- The GPU is busy 95-97 % of the time in the steady state (sysfs `gpu_busy_percent`, 50 Hz), at 3.0 GHz.
- Host (`perf`): three threads, none saturated; the RADV driver is 1 % of host samples, so Vulkan API calls
  (recording, submits) cost little. The largest host symbol is CubeCL's memory pool `MemoryPage::coalesce` (10 %).
- ~1300 dispatches per step in ~45 command buffers; 79 % of dispatches need a barrier inside the command buffer.

So the step is GPU-bound and the time is in the kernels. Per kernel (`CUBECL_DEBUG_OPTION=profile` times each
dispatch on its own, so the sum, 58 / 60 ms, is above the real 36 / 41 ms step, but the shares hold):

| kernel group | YOLOv8n | YOLO11n |
|---|---|---|
| matmul-unit implicit GEMM (`MatmulEntry`: convs forward + both gradients) | 34.7 ms, 60 % | 27.2 ms, 45 % |
| BatchNorm + SiLU (stats, apply, backward; our fused kernels) | 9.7 ms, 17 % | 11.2 ms, 19 % |
| layout copies, concat (`SliceAssign`), casts | 5.3 ms, 9 % | 5.9 ms, 10 % |
| depthwise conv weight gradient (`DepthwiseWeightPartials`) | | 3.4 ms, 6 % |
| transposed-conv input gradient (`ConvTranspose2dDirectNhwc`) | | 2.4 ms, 4 % |
| first-layer direct conv (3 input channels) | 1.2 ms, 2 % | 1.3 ms, 2 % |
| fused elementwise (Burn fusion) | 2.5 ms, 4 % | 2.5 ms, 4 % |
| optimizer (AdamW, gradient norm) | 1.3 ms, 2 % | 1.9 ms, 3 % |
| loss and assigner (round 10) | 0.7 ms, 1 % | 0.7 ms, 1 % |

Where the remaining time could go, largest first:
- **Fold BatchNorm into the convolutions' epilogues.** The BN statistics and apply passes reread every conv output
  (and the backward rereads it again); computing per-channel partial sums in the GEMM's store stage and applying
  scale/shift + SiLU there would remove 2-3 full passes over each activation. Needs changes inside cubek's matmul
  epilogue (vendored patch); the biggest remaining win, and the most work.
- **YOLO11n's 7 depthwise convolutions** (the classification head's DWConvs and the attention block's positional
  conv): the forward is fast (34 us), but the weight gradient (cubek-convolution's depthwise kernel, 565 us per call)
  and the input gradient (Burn's direct transposed-convolution fallback, 341 us per call) take 5.8 ms per profiled
  step. A tiled depthwise backward kernel (one workgroup per channel tile, shared-memory reduction) is
  self-contained and likely the best effort/gain ratio.
- **Concat and layout copies** (~10 %): the head's and C2f's concatenations are copies (`SliceAssign`); convs that
  write straight into slices of the concatenated buffer would remove them.
- The memory pool's `coalesce` and the per-tensor AdamW launches are host costs; they do not matter while the GPU
  is busy 95 % of the time.

### Round 14: the round-13 profile's targets

`bench --train`, b8, 640 px, AMP, fresh autotune (`CUBECL_AUTOTUNE_CACHE=0`), two alternating runs each:

| | before | after |
|---|---|---|
| YOLOv8n | 34.9 / 35.0 ms | 34.2 / 34.2 ms |
| YOLO11n | 40.1 / 39.5 ms | 38.6 / 38.2 ms |

**Depthwise convolution gradients (YOLO11n; local burn-cubecl patch, see `vendor/README.md`).**
- The input gradient of YOLO11n's seven 3x3 depthwise convolutions had no candidate but Burn's generic transposed
  convolution, a scalar kernel (~340 us per layer). With stride 1 it is a depthwise convolution of the output
  gradient with the flipped filter, so it now runs on the depthwise forward routine (~35-60 us).
- The weight gradient (cubek's kernel reads the input and output gradient once per filter tap: 555 us per layer) has
  a new candidate that keeps all nine tap sums in registers: 100-175 us.
- YOLO11n: 40.1 / 39.5 -> 38.4 / 38.2 ms.
- `YOLO_DW_F16=1` runs grouped convolutions in f16 under AMP (they ran in f32 because Burn's f16 depthwise kernels were
  slow); no gain measured (38.6 / 38.9 ms), so it stays off.

**Concatenation copies (local burn-cubecl patch).**
- A channel `cat` of convolution outputs (NHWC buffers viewed as NCHW) now builds an NHWC buffer with vectorised
  channel-range writes; Burn's default built NCHW with scalar transposing writes, and the next convolution copied it
  back. Copying slices of such tensors stay NHWC too.
- Profiled YOLOv8n step: `SliceAssign` 1.42 -> 0.60 ms, `CopyPerpendicular` 0.47 -> 0.25 ms; YOLOv8n 34.9 / 35.0 ->
  34.2 / 34.2 ms. YOLO11n does not move measurably.
- `CopyKernel` / `CopyKernelPack` (~150 launches, 2.2 ms profiled) are unchanged; they come from other layout changes.

**AdamW in place.** The fused update writes the parameter and both moments in place when nothing else holds them
(three fewer allocations per parameter and step): process CPU time -2-3 %, step time within noise
(`YOLO_ADAMW_INPLACE=0` turns it off).

**Tried and dropped:**
- *Lazy memory-pool coalescing* (cubecl-server: try the pages first, coalesce only when nothing fits). It cut the
  process's CPU time by 13-20 % and YOLO11n steps by ~1 ms (YOLO11n is partly host-bound), but full training runs
  then hit intermittent GPU page faults (shader read of unmapped memory, device lost): 2 of 3 YOLOv8n African Wildlife
  runs, against 0 of 9 runs with only the other changes, and 0 of 3 with all of them off. Without coalescing a freed
  slice is handed out again under its old memory handle (upstream replaces it when merging); the exact failure was not
  pinned down, so the patch was removed. `bench` never showed it: it allocates the same shapes every step.
- *More threads for the BatchNorm statistics kernels* (to reach memory bandwidth): slower (YOLOv8n 34.3 -> 34.5 /
  36.7 ms at 4x / 8x the threads).
- *BatchNorm statistics in the convolution epilogue* (the plan's first item) was not built. The writer of cubek-matmul's
  store stage only sees a stage-relative view of the output; a statistics buffer and absolute coordinates would have
  to be threaded through the matmul argument/state traits, every writer's `init`, and a vendored cubek-convolution
  launch path. The pass it would remove is ~2.2 ms of a profiled step (~1.4 ms of a real 34 ms step).
- *One AdamW launch for all small parameters.* Burn's `ModuleOptimizer` hands the optimiser one parameter at a time;
  a packed update would still need one host op per parameter to pack its gradient and one to hand back its view, so
  the host work it is meant to save does not go away, and the GPU side is ~1 ms of tiny launches in the profile.

Checks:
- GPU test suite 69/69 (new: `conv_tiling.rs` depthwise input/weight gradients, `nhwc_cat.rs`).
- A YOLO11n training benchmark under the validation layer with synchronization validation: 0 errors.
- African Wildlife, 40 epochs, final defaults, no GPU fault in any run: YOLOv8n 0.645 / 0.658 / 0.644 / 0.649
  (seeds 1-4), YOLO11n 0.624 / 0.626 (seeds 1-2), within the earlier spread (v8n 0.633-0.662, v11n 0.61-0.63).

### Int8 deployment: post-training quantization cost

`scripts/ptq_eval.py` quantizes an exported model with ONNX Runtime (static QDQ, int8 weights per channel and int8
activations, MinMax calibration on 200 training images) and scores the f32 and int8 models on the validation set with
Ultralytics' NMS and `ap_per_class`. African Wildlife, models trained here for 40 epochs:

| model | f32 ONNX | int8, everything | int8, box decoding in f32 | int8, decoding + last head convs in f32 |
|---|---|---|---|---|
| YOLOv8n mAP50-95 | 0.656 | 0.000 | 0.651 | 0.652 |
| YOLO11n mAP50-95 | 0.623 | 0.000 | 0.617 | 0.617 |

- Quantizing everything breaks the model: the output tensor concatenates box coordinates in pixels (0-640) with
  class probabilities (0-1) under one int8 scale, so every class score rounds to 0. Keeping the decoding block (the
  23 nodes after the head's last convolutions: DFL softmax, anchor arithmetic, sigmoid, concat) in f32 fixes it, as
  deployment toolchains usually do.
- With that, int8 costs 0.005-0.006 mAP50-95 (under one point); keeping the head's last convolutions in f32 as well
  does not help. Quantization-aware training is not needed for these models.
- Speed is not measured meaningfully here: on this CPU (Zen 3, no VNNI) ONNX Runtime's int8 path is slower than f32
  (45 vs 20 ms per image); the gain shows up on hardware with int8 units (VNNI CPUs, NPUs, TensorRT).
- Training in int8 is not attempted: gradients do not fit int8 ranges, Burn has no int8 training path, and matrix
  multiplications are only ~45-60 % of a training step here.

### Example: FRC 2026 "fuel" detector (YOLO11n, COCO start, 100 epochs)
Dataset:
- Built from nine public Roboflow projects with `scripts/roboflow_download.py` + `scripts/combine_roboflow.py`. Eight are CC BY 4.0, one is MIT; the attribution table is in the dataset's `SOURCES.md`.
- 37,674 files trace back to 8,968 distinct source images (augmented copies of one image and near-duplicates merged) in 2,761 split units (a video counts as one unit).
- Split by unit into 12,000 / 2,250 / 750 images (train / val / test). Each val/test image is a distinct source; the rest of the training images are augmented copies.
- Single class (fuel).

Training command:

```
yolo-burn train --model v11n --data frc2026-fuel/data.yaml --weights yolo11n_coco.safetensors \
  --epochs 100 --batch 16 --imgsz 640 --seed 0        # CUBEK_F32_STAGE=f16 YOLO_AMP=1
```

- COCO weights are loaded by name and shape: 366 tensors loaded. The 51 classification-branch tensors differ in width for one class and are re-initialised, as in Ultralytics.
- Epochs took 54-75 s, 58.9 s on average; total 98 min.
- Best epoch: 100 (mAP50-95 0.499 on val). The validation curve: 0.311 after 1 epoch, 0.450 after 19, 0.480 after 49, 0.499 after 100.

Results (`yolo-burn val` on `best.safetensors`; precision and recall at the scoring threshold, so precision is low by design):

| Split | Images | Boxes | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| val | 2,250 | 11,426 | 0.806 | 0.772 | 0.499 |
| val, crowded images (>10 fuel) | 209 | 9,417 | 0.767 | 0.717 | 0.396 |
| val, other images | 2,041 | 2,009 | 0.988 | 0.978 | 0.886 |
| test | 750 | 888 | 0.979 | 0.952 | 0.784 |
| test, one image per source | 448 | — | 0.980 | 0.959 | 0.802 |

The val and test numbers differ because the two splits contain different scenes:
- Val holds most of the crowded scenes (piles of fuel in hoppers and on the field, about 45 boxes per image). These make up 82 % of its boxes.
- Test has only 13 such images.
- Isolated fuel is close to solved (mAP50 0.98). Remaining gains are in dense, overlapping clusters, where higher input resolution (`--imgsz 800`+) or a larger model would be the next things to try.

### Backend comparison: Vulkan vs ROCm (HIP)

> **Superseded** by "Round 16" below for the Vulkan-vs-ROCm numbers: these were measured with 100-iteration `bench` runs, whose
> timed window is dominated by the GPU clock ramp after each process's compile/autotune phase.

Same source, same GPU (RX 9060 XT), b8, 640 px, 100 timed steps, one run each. The ROCm build is opt-in:
`cargo build --release -p yolo-cli --features rocm`, then `YOLO_BACKEND=rocm yolo-burn ...` (Vulkan stays the default).
It needs a workaround while the installed HIP reports patch version `0` (`cubecl-hip-sys` has no bindings for it): put a
`hipconfig` shim that prints a supported version (e.g. `6.4.60850-0`) on `PATH` and set `HIP_PATH=/opt/rocm` for the build. The bindings load
HIP dynamically, so runtime is unaffected. The `vendor/` patches were written for the wgpu runtime; the cubecl-wgpu ones
(barriers, upload queue) do not apply to HIP.

| | Vulkan | ROCm |
|---|---|---|
| YOLOv8n forward, f32 | 27.8 ms | 24.3 ms |
| YOLOv8n train, f32 | 80.6 ms | 79.8 ms |
| YOLO11n forward, f32 | 23.2 ms | 23.3 ms |
| YOLO11n train, f32 | 71.3 ms | 78.1 ms |
| YOLOv8n forward, `--f16` | 14.7 ms | 10.3 ms |
| YOLO11n forward, `--f16` | 16.5 ms | 10.8 ms |
| YOLOv8n train, `CUBEK_F32_STAGE=f16 YOLO_AMP=1` | 35.5 ms | 38.8 ms |
| YOLO11n train, `CUBEK_F32_STAGE=f16 YOLO_AMP=1` | 40.6 ms | 59.1 ms |
| YOLOv8n AMP train, first step | 18 s | 229 s |
| YOLO11n AMP train, first step | 6 s | 91 s |

ROCm is faster for f16 inference (about 1.4-1.5x) and equal in f32; Vulkan is faster for mixed-precision training,
especially YOLO11n (-31 % step time), and compiles its kernels far faster. Vulkan's first-step times include stored
tuning/compile results from earlier runs; ROCm had none, so they overstate its steady-state start-up. Numerical parity
between the backends was not checked.

### Why ROCm is faster at f16 forward, and what did not close the gap (profile, nothing fixed)

> **Superseded** by "Round 16" below for the Vulkan-vs-ROCm numbers: these were measured with 100-iteration `bench` runs, whose
> timed window is dominated by the GPU clock ramp after each process's compile/autotune phase.

YOLOv8n `bench --f16`, b8, 640 px: Vulkan 14.5 ms, ROCm 10.3 ms (YOLO11n 16.5 vs 10.8). Kernel profile of one steady
forward pass (`CUBECL_DEBUG_OPTION=profile`, repeating kernel sequence taken from the log, so autotune and weight
initialisation are excluded; Mesa 26.2.4 RADV, HIP 7.15):

| per pass | Vulkan | ROCm |
|---|---|---|
| implicit-GEMM / matmul kernels (63 convs) | 9.3 ms | 5.0 ms |
| element-wise fused kernels (72) | 8.2 ms | 10.6 ms |
| direct conv | 1.2 ms (3) | 0.9 ms (1) |

The profiler serialises kernels and adds per-launch time, so the element-wise totals (and the sums, which exceed the real
step) are inflated; the convolution kernels are long enough to compare. Layer by layer the same cubek plane-matmul runs
1.5-2.5x slower on Vulkan (the 128-channel 3x3 convs at 40x40: 123 us against 60 us), and the two 16->16 convs at 160x160
fall back to the direct kernel on Vulkan (330 us each, 118 us as a matrix-unit kernel on ROCm). That 4 ms accounts for the
whole difference; the rest of the graph costs about the same.

Dumping the RADV ISA (`MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=shaders`) shows the Vulkan kernels do use
`v_wmma_f32_16x16x16_f16`, with no register spills, long runs of independent WMMAs and double-buffered fragment loads.
RADV compiles them as **wave64** (the adapter reports 32-64; `subgroupSize` is 64), so each lane holds 4 halves of an
operand (`ds_load_b64`) against 8 on ROCm's wave32 (`<8 x half>` loads in the HIP IR). SPIR-V vectors are capped at 4
components here (`max_vector_size: 4`, no long-vector extension on RADV).

Tried, none helped (fresh autotune cache each time, 100 timed steps, YOLOv8n f16 forward; default 14.3-14.7 ms):

| | forward |
|---|---|
| wave32 for every compute pipeline (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, size 32, via a local wgpu-hal patch, plus plane size 32 in cubecl-wgpu; all WMMA kernels confirmed wave32 in the ISA) | 18.3 ms |
| `RADV_PERFTEST=cswave32` (only the non-matrix kernels become wave32; WMMA kernels stay wave64) with plane 32 | 16.3 ms (and wrong plane size for the WMMA kernels) |
| cooperative-matrix loads declared `Aligned 16` instead of 8 (local cubecl-spirv patch) | ISA unchanged (`ds_load_b64`, the wave64 fragment size) |
| `CUBECL_AUTOTUNE_LEVEL=balanced / extensive` | 14.3-14.5 / 15.2-16.7 ms |
| forced global plane tilings `CUBEK_PLANE_TILING=4,4,4,2 / 4,2,4,2 / 2,4,4,2 / 4,4,2,2 / 4,2,4,4` | 16.7 / 16.9 / 17.0 / 18.7 / 17.6 ms |

So the gap is in how the SPIR-V path is compiled and scheduled (RADV/ACO, wave64 matrix operands) rather than in a tile
choice or a missing kernel; the patches above are not kept. Other things to know: one fresh-autotune run gave 11.7 ms
and could not be reproduced (three repeats, 14.1-14.7 ms), so autotune can occasionally find a much better kernel mix
for these layers; and a standalone f16 matmul benchmark is a poor proxy on Vulkan (2048^3 goes through a non-matrix-unit
kernel at ~10 TFLOP/s, against ~40 TFLOP/s on ROCm) because the plain matmul path and the convolution path pick different
kernels.

### Round 15: 8-component lines on Vulkan (closes part of the f16 gap to ROCm)

> The direction and the mechanism hold; the sizes of the gaps do not (100-iteration runs, see "Round 16" for steady-state numbers).

The previous section left one difference: ROCm's kernels use 8-wide f16 lines (`lhs_size_8`, 128-bit accesses), while the
Vulkan runtime reported `max_vector_size` 4, so kernels were selected with 4-wide lines. To see how much that costs,
`cubecl-hip` was patched to cap ROCm at 4 (`max_vector_size` from an environment variable, local experiment, not kept),
five interleaved pairs, fresh autotune, f16 forward: YOLOv8n 10.1 -> 11.4 ms (+13 %), YOLO11n 10.6 -> 11.7 ms (+10 %). So
line width is worth up to ~1.3 ms of the 4.4 ms gap, a third of it, and the rest is elsewhere.

**Change** (`vendor/README.md`): the Vulkan runtime now reports `max_vector_size` 8, and the compiler's `UnrollPass` splits
wider values into 4-component parts as before. That needed unroll rules for the horizontal sum/dot reductions and for
`cube.copy` on wide vectors (kernels failed to compile without them). `CUBECL_WGPU_MAX_VECTOR=4` restores the old limit,
and the stored autotune database for 8-wide lines is separate (`-vec8` suffix), so the first run of each setting re-tunes.

What it does in the ISA (`RADV_DEBUG=shaders`, YOLOv8n f16 forward): the shared-memory stores become `ds_store_b128`
(15 -> 249; the `ds_store_b64` ones disappear), global accesses stay two 64-bit instructions each (`global_store_b64`
607 -> 1194, `global_load_b64` 518 -> 535) because RADV cannot prove the 16-byte alignment, and the WMMA count is unchanged.

| b8, 640 px, interleaved, fresh autotune, medians | 4-wide (before) | 8-wide |
|---|---|---|
| YOLOv8n f16 forward | 14.4-14.6 ms | 13.2-13.3 ms (-9 %) |
| YOLO11n f16 forward | 15.9 ms | 15.2 ms (-4 %) |
| YOLOv8n f32 forward | 25.8 ms | 25.2-25.8 ms (no change) |
| YOLOv8n train step, `CUBEK_F32_STAGE=f16 YOLO_AMP=1` | 34.8 ms (230 img/s) | 29.9 ms (268 img/s, -14 %) |
| YOLO11n train step, same | 40.2 ms | 38.7 ms (-4 %) |
| YOLOv8n f32 train step | 76.9 ms | 76.8 ms |

A last run of the final build (4 rounds, f16 forward) gave 16.6 -> 14.4 ms (YOLOv8n) and 16.4 -> 15.2 ms (YOLO11n) in every
round, but its 4-wide baseline was ~2 ms slower than in the runs above, so the -9 % / -4 % figures are the ones to trust.
One 8-wide run reached 9.9 ms and was not reproducible (like the 11.7 ms mentioned above).

Checked: the workspace test suite (69 tests, all eight Ultralytics forward-parity and both loss-parity tests with real
reference data, which are silently skipped without `YOLO_REF_DIR`) passes; f16 forward outputs of YOLOv8n and YOLO11n
are bit-identical with 4- and 8-wide lines and within 0.0064 of the Ultralytics reference. `bn_f16_activations_with_and_without_silu`
is flaky independently of this change (3 of 30 runs fail with 4-wide lines, 2 of 30 with 8-wide; it misses a 1e-3 tolerance
by a hair on random inputs).

Tried and dropped: declaring the first half of a split access `Aligned 16` so RADV could fuse the two 64-bit global
accesses (13.2 vs 13.4 ms, no gain; its ISA was not inspected, so the global accesses remain an open lever); a 16-byte
allocation alignment (no effect on speed or f32, not needed without the hint).

### Round 16: steady-state benchmarks; the f16 gap to ROCm is closed

**What was wrong with the numbers above.** `bench` times 100 iterations (about 1 s). Each process first compiles and tunes
kernels, during which the GPU idles and drops its clocks, so a 100-iteration window mostly measures the clock ramp: YOLOv8n
f16 forward reads 15.0 / 11.9 / 10.2 / 10.0 ms at 100 / 300 / 1000 / 3000 iterations (Vulkan) and 13.2 / 10.3 / 10.1 ms at
100 / 1000 / 3000 (ROCm). The ROCm runs happened to start from a warm GPU (cached kernels, no compile phase) and the Vulkan
runs did not, so the "gap" was partly an artifact. Use `--iters 1000` or more when comparing backends. A second artifact: the
CubeCL kernel profiler (`CUBECL_DEBUG_OPTION=profile`) synchronises after every kernel, so on Vulkan the GPU idles between
kernels and the measured times are inflated (the profiled f32 matmul kernels sum to 28 ms in a 24 ms forward pass). The
per-kernel comparison in the previous section ("GEMM kernels 1.5-2x slower on Vulkan") came from that profiler and is not
reliable; `rocprofv3` timestamps on ROCm are not affected. A sysfs sampler (`gpu_busy_percent`, `freq1_input`) during
steady-state runs shows the same clock on both (about 3.3 GHz).

**Steady state** (b8, 640 px, ms/iter; forward 800-2000 iterations, training 300-600; each Vulkan setting with its own fresh
autotune directory):

| | Vulkan, 4-wide lines | Vulkan, 8-wide lines | ROCm (this tool on burn-rocm) |
|---|---|---|---|
| YOLOv8n f16 forward | 11.9 | **10.0** | 10.1 |
| YOLO11n f16 forward | 11.3 | **10.4** | 10.4 |
| YOLOv8n f32 forward | 24.8 | 24.1-24.4 | **23.5** |
| YOLO11n f32 forward | 20.3 | 20.2 | 20.4 |
| YOLOv8n AMP train step (`CUBEK_F32_STAGE=f16 YOLO_AMP=1`) | 34.4 | **29.2** | 40.3 |
| YOLO11n AMP train step | 35.9 | **32.6** | 61.5 |
| YOLOv8n f32 train step | 77.1 | 76.9 | 76.7 |

The 8-wide change of Round 15 is worth more at steady state than the 100-iteration runs showed (f16 forward -15 % on YOLOv8n,
-9 % on YOLO11n; three rounds each, spread about 0.1 ms) and puts Vulkan level with ROCm on f16 forward. Training with
mixed precision is faster on Vulkan than on ROCm (the fused kernels of this project are the same code on both).

**Open lever, inspected.** Declaring the first half of a split global access `Aligned 16` (local cubecl-core/cubecl-spirv patch,
16-byte allocation alignment) reaches the final NIR (849 accesses with `align_mul=16`) but the ISA is unchanged:
`global_load_b64` 535 and `global_store_b64` 1194 either way, so RADV does not fuse the two adjacent, aligned 64-bit accesses
(both are `load_global_amd` on the same address with offsets 0 and 8). Fusing them would need an explicit `uvec4` access
emitted in the SPIR-V lowering. Not pursued: f16 forward is already at parity. (The earlier ISA comparison with the hint was
void because CubeCL's on-disk kernel cache served the SPIR-V compiled without it; set `YOLO_NO_KERNEL_CACHE=1` when
comparing code generation.)

**What remains:** YOLOv8n f32 forward is 3.7 % slower on Vulkan than on ROCm (24.3-24.4 vs 23.5 ms in three alternating
repeats); YOLO11n f32 is level. The Vulkan profile cannot resolve it (see above); the kernel mix differs (Vulkan runs 24
`im2col` kernels there, ROCm 10 plus 4 unit-matmul kernels), so the likely cause is a different autotune choice for some f32
convolutions, not tried yet.

### Round 17: fewer dispatches in BatchNorm

`bench --train`, b8, 640 px, AMP, 1000 iterations, one warm directory, interleaved (3-4 rounds each):

| | YOLOv8n | YOLO11n |
|---|---|---|
| before | 29.3-29.5 ms | 33.3-33.7 ms |
| one-dispatch BatchNorm statistics | 28.0-28.2 ms | 32.7-34.1 ms |
| + gradient slices read in place | 27.9-28.0 ms | 32.9-34.0 ms |

**One-dispatch statistics** (`YOLO_BN_FUSED_STATS=0` turns them off).
- The per-channel statistics of the forward pass and the `dgamma`/`dbeta` sums of the backward pass were two kernels each:
  partial sums, then a second dispatch to combine them. For NHWC buffers this is now one kernel.
- Each workgroup reduces a slice of rows for up to 64 channels in shared memory and publishes its partials. It then
  counts itself in on its channel block's atomic counter, after a device-scope `sync_storage`. The last workgroup to
  arrive combines the partials, writes the result and sets the counter back to zero.
- The counters are one persistent buffer that is always left at zero, so there is no clearing dispatch.
- This removes ~110 dispatches and barriers per step.

**Gradient slices read in place** (`YOLO_BN_PITCHED_GRAD=0` turns it off).
- The gradient of a `cat` is a channel slice of an NHWC buffer: contiguous rows with a larger row stride.
- The BatchNorm backward copied it first. It now reads it through `LinearView`'s strided layout.

**Ceilings measured before building the rest** (timing-only switches that skipped the work entirely and produced
wrong results; removed again):

| | YOLOv8n | YOLO11n |
|---|---|---|
| no statistics pass at all (the most that statistics in the convolution epilogue could save) | -1.0 ms | none |
| no concat copies at all (the most that producers writing straight into the concat buffer could save) | -1.0 ms | -0.3 ms |

- Neither was built. Both are large changes for at most ~3.5 %:
  - The epilogue route needs cubek-convolution vendored, an optional statistics output in cubek-matmul's
    `TensorOutput`, and a separate autotune set (tuning candidates would otherwise all add into one buffer).
  - The direct-write route needs a write-into-slice path through the model, the custom ops and autodiff, and cannot
    cover concat inputs from residual adds, pooling or upsampling.
- YOLO11n does not respond to these GPU-side changes; as in round 14, it is partly host-bound.

Checks:
- GPU test suite 71/71 with the Ultralytics reference data. Two new tests in `fused.rs`: odd channel counts over three
  rounds, which catches a counter not reset to zero; and BatchNorm gradients through a `cat`.
- Both new paths were also tested switched off.
- African Wildlife, YOLOv8n, 40 epochs, AMP, seed 1: mAP50-95 0.657 (0.651 before); no NaN; 3.9 s per epoch.

### Round 18: reordering independent dispatches (built, measured, removed)

**Question.** Can fewer barriers make the step faster? 76 % of dispatches get a barrier inside their command buffer.
Two ways to cut that: group independent dispatches so one barrier covers them all, and let a barrier that drains the
queue anyway clear every buffer's record, not just the one that conflicted.

**How far it could go.**
- `CUBECL_WGPU_DISPATCH_LOG=<file>` (local `cubecl-wgpu` patch) logs every dispatch's byte ranges.
- `scripts/dispatch_deps.py` works out the barriers each policy needs, from the last 6,500 dispatches (5 steps) of
  YOLOv8n AMP training:

| policy | dispatches with a barrier |
|---|---|
| today (range tracking, round 11) | 76 % |
| a barrier clears every buffer's record | 68 % |
| ideal reordering inside each command buffer (depth of the dependency graph) | 62 % |
| the same, true read-after-write dependencies only | 53 % |

- YOLO11n gives the same picture.
- Most of the step really is a chain of dependent kernels.
- The rest of the hazards come from the memory pool reusing memory freed earlier in the same command buffer
  (write-after-read/write). Round 14's allocator patch caused GPU faults, so that was not attempted.

**What was built.**
- A barrier also transitions every buffer written since and clears all records.
- A 32-dispatch window in the stream records held-back dispatches grouped by dependency level. It is emptied before
  any copy, read, profile, graph replay or submission.
- Both reached the predicted counts: 68 % and 63 %.
- The 71 GPU tests passed with both on.

**Timing** (AMP train step, b8, 640 px, 1000 iterations, 3 interleaved rounds):

| | YOLOv8n | YOLO11n |
|---|---|---|
| range tracking (unchanged) | 27.8-27.9 ms | 33.8-34.0 ms |
| + clear-all barriers | 28.0 ms | 33.9 / 33.9 / 37.6 ms |
| + reordering | 27.9 ms | 34.5-34.9 ms |

- 13 % fewer barriers buy nothing: a barrier is cheap on this GPU/driver once the step is a dependent chain.
- The reordering window costs host time, and YOLO11n is partly host-bound.
- A first variant that also transitioned buffers that had only been read was 0.4 ms faster on YOLOv8n and 2-3 ms
  slower on YOLO11n.
- All of it was removed. The log and the script stay.

**Mistake: a no-barrier mode (removed).** A timing-only mode without barriers was tried as a ceiling. It caused GPU
page faults and two ring resets: kernels read index buffers before they were written. Do not measure ceilings that
way.

### Round 19: no memory reuse within a command buffer

Round 18's dependency log showed that much of the barrier count is not data flow. The memory pool hands memory freed
earlier in a command buffer to a later dispatch of the same one, and that write-after-read/write hazard needs a
barrier.

**The change** (local `cubecl-wgpu` patch; `CUBECL_WGPU_PIN_UNTIL_SUBMIT=0` turns it off). Each launch now keeps
clones of its own bindings' memory handles until the command buffer is submitted, the same mechanism that already
pins inputs shared with other streams. This only makes memory live longer, so it cannot cause early reuse. Round 14's
lazy-coalescing patch, which faulted, changed what reuse is allowed.

| | YOLOv8n | YOLO11n |
|---|---|---|
| dispatches with a barrier | 78 % -> 69 % | 77 % -> 70 % |
| process CPU time, 1000 steps | -6 % | -8 % |
| peak VRAM | +100 MiB | +50 MiB |
| AMP train step, b8, 6 interleaved runs | 28.0 -> 28.2-28.4 ms | 34.1-34.6 -> 31.7-32.6 ms |
| African Wildlife, 40 epochs, b16, seed 1: epochs 3-40 | 157.3 -> 160.5 s | 193.1 -> 167.7 s |
| same runs, final mAP50-95 | 0.644 -> 0.651 | 0.622 -> 0.640 |

- YOLO11n is partly host-bound, so its step falls with the host work: fewer barriers and less pool work.
- YOLOv8n is GPU-bound and loses ~1 %, probably because new allocations land on colder memory.
- YOLO11n's gain is much larger, so pinning is on by default.

Reordering (round 18) was tried again on top of pinning. Barriers fell to 65 %, but steps were slower than with
pinning alone (YOLOv8n 28.3-28.5 ms, YOLO11n 32.2-35.9 ms), so it stays out.

Checks:
- GPU test suite 71/71 with pinning on.
- No GPU faults in the kernel log during the four training runs.

### Round 20: kernel compile time

A cold start (stored autotune results, no kernel cache) of `bench --train` YOLOv8n took 27 s. About 25 s of that is
CubeCL's own compiler on one thread; RADV's shader compile is ~2 s (`MESA_SHADER_CACHE_DISABLE=true` vs not). Stack
samples of that thread (gdb, perf is not available here) put ~58 % of it in one pass, `SSCMPre` (partial redundancy
elimination, mostly its dataflow solver), and ~38 % of the leaf frames in malloc/free.

**Changes:**
- Local `cubecl-spirv` patch: `SSCMPre` is skipped unless `CUBECL_SPIRV_PRE=1`. The on-disk SPIR-V cache of the local
  `cubecl-wgpu` patch gets a `_nopre` suffix when it is skipped, so neither setting is served the other's kernels.
- `yolo-burn` uses mimalloc as its global allocator (`mimalloc` cargo feature, on by default;
  `--no-default-features` builds with the system allocator).

| cold compile, `bench --train`, AMP, 2 runs each | glibc, PRE | glibc, no PRE | mimalloc, PRE | mimalloc, no PRE |
|---|---|---|---|---|
| YOLOv8n | 27.0 / 27.3 s | 12.4 / 12.0 s | 25.2 / 25.6 s | 11.8 / 11.8 s |
| YOLO11n | 28.7 / 28.7 s | 13.2 / 13.4 s | 26.6 / 26.5 s | 13.1 / 13.5 s |

Steady state, 1000 iterations, 3 interleaved rounds (the kernel cache was off, so each run compiled its own variant):

| | glibc, PRE | glibc, no PRE | mimalloc, PRE |
|---|---|---|---|
| YOLOv8n AMP train step | 28.5-28.6 ms | 28.6-28.7 ms | 28.5 ms |
| YOLO11n AMP train step | 32.5-32.6 ms | 32.6-32.7 ms | 31.7-31.9 ms |
| YOLOv8n f16 forward | 10.5-10.7 ms | 10.6-10.9 ms | 10.4 ms |

- Without PRE the GPU code is as fast (the driver's own optimiser removes the same redundancy), and compiling is 2.2x faster.
- mimalloc is worth -2 % on the host-bound YOLO11n step and on f16 forward, and ~6 % of compile time with PRE on.
- GPU test suite: 71/71 with PRE off (also with the kernel cache off, so every kernel was compiled without it).

### Round 21: compiling a step's kernels in parallel

After round 20, a cold start still compiled its kernels one at a time, each when first launched (`user` time about
equal to `wall`). CubeCL and Burn already have what is needed to do better: under `device.mode(ProcessMode::CompileOnly)`
every launch is discarded and its kernel queued, and the next real launch compiles the whole queue on all cores
(`[compilation] parallelism`, default: every CPU). Autotune already used this for the candidates of each key, but
nothing used it for a whole step.

**The change.** `yolo_kernels::compile_pass` runs a closure under that mode (`YOLO_PRECOMPILE=0` skips it). It is
called with one throwaway step before the first real one:
- `train`: forward, loss, backward, optimiser and EMA update, on clones of the model, optimiser and EMA;
- `bench`: the forward pass and the training step;
- `detect` (`val`, `predict`, validation during training): the forward pass, the first time an input shape is seen.

Nothing created under the mode may be kept, since its launches never ran. Two things were:
- The fused BatchNorm's arrival counters are created on first use and cached for the process. They were zeroed by a
  fill kernel, which the pass discards, so if they were first created during a pass they kept whatever the pool memory
  held, and every later BatchNorm statistic was wrong. They are now written from host bytes. Test:
  `crates/yolo-kernels/tests/compile_pass.rs`. It leaves dirty memory in the pool first (fresh memory reads as zero,
  which hid the bug in a first version of the test), and fails with the old fill (`y` off by 4.7).
- The AMP overflow counter that the optimiser chains from step to step. The pass's counter is dropped afterwards.

| start-up, `bench --train --iters 20`, AMP, 2 runs each | pass off | pass on |
|---|---|---|
| YOLOv8n, no kernel cache, no Mesa cache | 11.5 / 11.6 s (13 s CPU) | 3.9 / 3.7 s (22 s CPU) |
| YOLO11n, no kernel cache, no Mesa cache | 12.8 / 13.3 s | 4.2 / 4.2 s |
| YOLOv8n, warm caches | 4.0 / 4.0 s | 4.2 / 4.1 s |
| YOLO11n, warm caches | 4.5 / 4.4 s | 4.7 / 4.4 s |
| `train --fresh-autotune --epochs 1`, no kernel cache: YOLOv8n | 166.7 s | 154.5 s |
| same, YOLO11n | 206.7 s | 169.3 s |

- A cold YOLOv8n training step queues 166 kernels (YOLO11n 204), and its first step goes from 6.5-7.6 s to 1.4-1.7 s.
- With fresh autotune the gain is smaller (-7 % / -18 %): most of that time is spent measuring candidates.
- Step time does not change: 1000-iteration AMP benches, two rounds, YOLOv8n 28.5-28.6 ms on / 28.5-28.7 off, YOLO11n
  31.5-31.6 / 31.8-32.0.
- Training: 3 epochs of African Wildlife are not bit-reproducible run to run even without the pass (two runs: final
  mAP50-95 0.056 / 0.032). With the pass it was 0.054, inside that spread.
- GPU test suite 72/72. Not checked on the ROCm build.

### Round 22: Vulkan extensions, part 1: device clock and mixed-precision dot product

The round 21 survey listed Vulkan extensions this GPU offers that CubeCL does not use. Two of them can be ruled out
from their specifications:
- `VK_KHR_shader_expect_assume` does nothing on RADV. Mesa's `spirv_to_nir` drops `OpAssumeTrueKHR` and turns
  `OpExpectKHR` into a copy; NIR has no assume or expect intrinsic.
- `VK_EXT_device_generated_commands` cannot replace this workload's command recording. For compute, the sequences
  of one execute call are always unordered, and there is no barrier token. 69 % of dispatches need a barrier, so a
  barrier-free run is ~1.4 dispatches long.

Two new shader operations (local `cubecl-ir`, `cubecl-core`, `cubecl-spirv`, `cubecl-wgpu` patches):
- **`read_device_clock() -> u64`** (`VK_KHR_shader_clock`, `OpReadClockKHR` at device scope). On this GPU it is a
  constant 100 MHz counter.
- **`dot_mix_acc32(a, b, acc) -> f32`** computes `acc + a·b` for 2 × f16 or 2 × bf16 (or 4 × fp8) in one instruction
  (`VK_VALVE_shader_mixed_float_dot_product`). The ISA shows `v_dot2_f32_f16` / `v_dot2_f32_bf16`.

Each op is lowered to plain code where the device lacks the extension: the clock reads 0, and the dot product becomes
converts and fmas (`v_fmac_f32`). `CUBECL_WGPU_DEVICE_CLOCK=0` / `CUBECL_WGPU_MIXED_DOT=0` force the fallback. The
on-disk SPIR-V cache name records both settings. Test: `crates/yolo-kernels/tests/vk_ext.rs`. Its clock deltas grow
100× with 100× the work, and the dot products are within 1e-7 (relative) of the exact sum, native and fallback.
Enabling the features changes nothing by itself (YOLO11n AMP step 31.6-32.1 ms either way).

**First use of the clock: where the convolution GEMM spends its time.**
- `CUBEK_CLOCK_PROFILE=1` (diagnostic, compiled out otherwise) makes the first unit of every 61st workgroup of the
  `simple_sync` matmul loop time the loop's four phases and print the totals through Vulkan debug printf. Run it under
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_PRINTF_ONLY_PRESET=1 VK_LAYER_PRINTF_TO_STDOUT=1` with
  `YOLO_NO_KERNEL_CACHE=1`.
- YOLOv8n f16 forward, 2549 sampled workgroups:

  | wait for the previous MMA (barrier) | global → shared load | wait for the load (barrier) | MMA |
  |---|---|---|---|
  | 13 % | 53 % | 10 % | 24 % |

  Short-k layers (< 4 loop iterations, 58 % of samples) spend 58 % loading and 18 % computing.
- The barrier waits are a quarter of what one thread sees, yet removing them saved only 1-2 % (round 21's ceiling):
  other waves fill those gaps.
- What the profile does show is that loading takes half the loop and never overlaps the MMA. This kernel is
  single-stage. cubek-matmul has double-buffered global matmuls (`multi_stage/ordered`, `specialized`), but the
  convolutions only use `simple_sync`. That is the lever this points to, not split barriers.

### Round 23: Vulkan extensions, part 2: what the gates said

Each remaining item of the extension plan started with a measurement that decides whether to build it.

**Mixed-precision dot product (`dot_mix_acc32`, round 22): no kernel to use it in.**
- The AMP step's non-matrix-unit kernels with f16 multiply-accumulate add up to well under the 5 % gate.
- Per-kernel profile, `CUBECL_DEBUG_OPTION=profile`, steady step (profiled sums):
  - YOLO11n: implicit GEMM 46 %; the BatchNorm kernels ~15 %; the depthwise weight gradient 2.2 %; the first-layer
    direct conv 1.4 %.
  - YOLOv8n: implicit GEMM 58 %.
- The depthwise and first-layer convs run in f32 (grouped convs stay f32 unless `YOLO_DW_F16`; the input is f32).
- The BatchNorm reductions are memory-bound, so a single dot instruction would save ALU work that is not the limit.
- The op stays available.

**bfloat16 mixed precision: blocked by bf16 arithmetic.**
- The switch (`YOLO_AMP_DTYPE=bf16`: bf16 weights and activations, no loss scaling, its own autotune database) was
  written, but a bf16 training step fails at its first small matmul (m 8192, k 32, n 32): "All autotune operations
  failed".
- Vulkan offers bf16 only for conversion, storage, dot products and cooperative matrices (`SPV_KHR_bfloat16`), so
  CubeCL registers no bf16 arithmetic, and every non-matrix-unit candidate declines.
- Making it work needs a compiler pass that promotes bf16 arithmetic to f32 (convert, compute, convert back) and then
  registers bf16 as an arithmetic type: a generic but large change. The f16 path already trains with dynamic loss
  scaling, and bf16 brings no speed on RDNA4 (same matrix-unit rate), so it is not pursued for now.
- The switch is kept in a git stash.

**fp8 (e4m3) matrix units: 5 % on the compute side.**
- `CUBEK_F32_STAGE=e4m3` (stashed experiment) rounds f32 conv inputs to e4m3 in shared memory and feeds the
  e4m3×e4m3→f32 matrix units. The ISA confirms `v_wmma_f32_16x16x16_fp8_fp8` in every GEMM; accuracy was not looked
  at, since there is no scaling.
- YOLOv8n f32 forward, fresh autotune: 13.2 ms with f16 staging, 12.5 ms with e4m3 (-5 %).
- That fits round 22's clock profile: these GEMMs spend ~half of each loop loading and a quarter in MMA, so a faster
  MMA alone moves little.
- The other half of fp8's promise, halving the bytes loaded, would need fp8 tensors in memory: quantising
  activations with scales and dequantising everywhere they are not a GEMM input. That is not measured, and is far
  larger work.

**Device-generated commands: the host-side measurement already exists.** Round 13's `perf` profile put the RADV
driver at 1 % of host samples, so Vulkan command recording and submission are not where host time goes. With the spec
result of round 22 (no ordering between compute sequences), there is nothing for DGC to save.

**Net result of the extension plan:**
- `read_device_clock`: built; it located the GEMM's real bottleneck.
- `dot_mix_acc32`: built, no user yet.
- expect/assume and DGC: ruled out.
- bf16: blocked on a compiler pass.
- fp8: 5 % compute-side ceiling.

The lever the clock profile points to is overlapping the convolution GEMM's loads with its MMA: double-buffered or
specialised global matmuls for the convolutions, which only use the single-stage `simple_sync` today.

### Round 24: double-buffered convolutions, why fp8 compute alone gave 5 %, and the fp8 storage gate

**Why fp8 matrix units gave only 5 % (round 23).**
- The hardware is not the cause. A register-only micro-kernel (`crates/yolo-kernels/tests/wmma_rate.rs`) runs
  16×16×16 multiply-accumulates at 52.6 TFLOP/s in f16 and 103 TFLOP/s in e4m3 (1.96×).
- In that experiment the inputs were f32. The device-clock profile of the GEMM loop:
  - f16 staging: load 73 %, MMA 15 % (1.18 M ticks).
  - e4m3 staging: load 75 %, MMA 8 % (0.75 M ticks).
- The MMA phase did shrink. GEMM kernel time fell 15 % (10.41 → 8.83 ms, per-kernel profile), slightly more than the
  12.5 % that halving a quarter of the loop would give.
- But GEMMs are only half of a forward pass, so the whole pass gained 5-8 %.
- Autotune picked different tilings for the two staging types, so the pair is not perfectly matched.

**Double-buffered convolutions: no gain.**
- New autotune candidates (forward and both gradients), off by default; `CUBEK_CONV_DOUBLE_BUFFER=1` turns them on:
  - local cubek-convolution patch: `ConvAlgorithm::DoubleBufferCyclic`, cubek-matmul's cyclic double-buffered
    global matmul with the convolution's own bias loader;
  - local cubek-matmul patch: that routine made generic over its accumulator loader;
  - local burn-cubecl patch: the candidates, under the default tiling and the 8 tiling variants, plus
    `ConvStrategy::ImplicitGemmDoubleBuffer`.
- Correctness: `conv_tiling.rs::every_double_buffer_variant_matches_the_direct_convolution`, 94 results checked;
  5 launches exceed the 64 KiB shared-memory budget and are rejected (autotune skips them too).
- Speed, stored autotune results, 1000 iterations, 3 interleaved rounds:

  | | single-stage only | with double-buffered candidates |
  |---|---|---|
  | YOLOv8n AMP train step | 28.2-28.8 ms | 28.2-28.3 ms |
  | YOLO11n AMP train step | 30.9-31.1 ms | 30.8-31.3 ms |
  | YOLOv8n f16 forward | 10.1-10.2 ms | 10.1 ms |
  | YOLO11n f16 forward | 10.2 ms | 10.2-10.3 ms |

- Autotune's measurements show why. On a 64→32 1×1 conv the double-buffered kernel matches the single-stage one
  under the default tiling (161 µs each), and every variant loses to the best single-stage tiling (111 µs).
- That convolution moves ~100 MB in 111 µs, already above DRAM bandwidth (the 32 MB cache serves the rest), so it is
  bandwidth-bound. Other waves on the same compute unit already overlap one wave's loads with another's MMA, which
  is also why removing barriers saved only 1-2 %.
- The round 22 clock profile shows per-thread time, not lost throughput.
- (Fresh in-process autotune is too noisy for this comparison: the same setting ranged 28.3-30.8 ms.)

**fp8 activation storage: the gate passes.**
- `burn_cubecl::kernel::conv::conv_forward_probe` (local patch) runs the implicit-GEMM forward on NHWC tensors whose
  bytes are e4m3 (`U8` tensors read as e4m3, multiplied on the e4m3 units, f32 accumulation).
- `crates/yolo-kernels/tests/fp8_conv_rate.rs` (ignored; run with `--ignored`):
  - checks it against the f16 kernel on the same values (exact in f16; relative error < 2e-3 in every shape);
  - then times both at YOLOv8n's conv shapes (batch 8, 640 px) under the default tiling and each autotune tiling,
    using GPU times from `CUBECL_DEBUG_OPTION=profile` (host timing of a launch loop was not reliable here).

| conv, best tiling of each | f16 | e4m3 in memory | speed-up |
|---|---|---|---|
| 16→32 3×3 s2 320 px | 263 µs | 202 µs | 1.30× |
| 32→32 3×3 s1 160 px | 415 µs | 320 µs | 1.30× |
| 64→64 3×3 s1 80 px | 274 µs | 191 µs | 1.44× |
| 64→128 3×3 s2 80 px | 140 µs | 86 µs | 1.62× |
| 128→128 3×3 s1 40 px | 235 µs | 182 µs | 1.29× |
| 128→256 3×3 s2 40 px | 119 µs | 114 µs | 1.05× |
| 256→256 3×3 s1 20 px | 227 µs | 151 µs | 1.51× |
| 128→64 1×1 80 px | 66 µs | 52 µs | 1.26× |
| 256→128 1×1 40 px | 62 µs | 40 µs | 1.53× |
| 64→80 1×1 80 px | 74 µs | 41 µs | 1.79× |
| **total** | **1877 µs** | **1380 µs** | **1.36×** |

Halving the bytes is what these bandwidth-bound kernels respond to. GEMMs are about half of an f16 forward pass, so
fp8 activations should make inference ~13 % faster, more if the producers (BatchNorm + SiLU) also write one byte
instead of two.

### Round 25: fp8 plan, phase 0: bf16 / fp8 arithmetic on Vulkan

This round starts full fp8 support, training and inference (plan: e4m3 activations, e4m3 weights with power-of-two
scales, e5m2 gradients riding on the existing loss scaling, BatchNorm saving the normalised input in e4m3).

The foundation is arithmetic. SPIR-V has none on bf16, e4m3 or e5m2 (only conversion, storage, dot products and
cooperative matrices), and Burn's kernels, fused ones included, compute in the tensor's own type. That is also what
blocked bf16 mixed precision in round 23.

**`PromoteMinifloat`** (local cubecl-core patch, run in the SPIR-V pipeline before unrolling):
- Every pure, memory-free, region-free operation that reads or produces a bf16/e4m3/e5m2 scalar or vector is
  rewritten: convert to f32, the same operation on f32, convert back.
- Loads, stores, copies, casts, bit reinterpretations, constants, cooperative-matrix operations and `dot_mix_acc32`
  are left alone, so storage stays narrow.
- The Vulkan runtime now registers these types for arithmetic (`CUBECL_WGPU_MINIFLOAT_ARITH=0` turns that off).

**A RADV rounding bug found on the way.** RADV converts f32 → bf16 by **truncation**: `−6.5625 × −6.1875 − 6.5625`
came out 33.75 instead of 34.0. Every bf16 cast on Vulkan was affected, including round 6's `CUBEK_F32_STAGE=bf16`.
`RoundBf16Cast` (same patch) rewrites f32 → bf16 casts as integer round-to-nearest-even (NaN stays NaN). fp8
conversions round correctly.

Test: `crates/yolo-kernels/tests/minifloat_arith.rs`. A kernel with a runtime-defined element type (as Burn's are)
computes `x·y + x`, max, `exp(x/4)` and a compare-select on 4096 values, at vector widths 1 and 4. Results match the
host's f32 results rounded to the type after each operation, exactly (exp within one unit in the last place), for
bf16, e4m3 and e5m2. GPU test suite 76/76.

### Round 26: fp8 plan, phase 1: fp8 tensor dtypes in Burn

`DType::F8E4M3` / `DType::F8E5M2` and the matching `FloatDType` values now exist (local patches). Tensors can be
cast to and from fp8, and fp8 tensors flow through fusion, the data-movement ops and autodiff like f16 does.

**Changes:**
- **`burn-std`** (newly vendored): the enum variants with size, finfo and name; `e4m3`/`e5m2` (CubeCL's host types)
  as Burn elements, through f32 for host arithmetic; TensorData conversion, random, full, compare and Display.
- **`burn-backend`**: the CubeCL dtype mapping (`E4M3`/`E5M2`); sort dispatch.
- **`burn-cubecl-fusion`**:
  - `FuseType::F8E4M3/F8E5M2`, stored as fp8 and computed in f32 (`FuseType::compute`); the reduce paths
    accumulate them in f32.
  - Locals of these types have their own f32 registries and are rounded to fp8 when written, so a fused chain keeps
    unfused semantics. Two bugs were caught by the test while doing this: an unrounded local, and two fp8 locals
    sharing a slot with f32 locals, which swapped two fused casts' outputs.
- **`burn-tensor`**, **`burn-instrument`**, **`burn-store`** (safetensors `F8_E4M3`/`F8_E5M2`): their exhaustive
  matches.
- **`burn-cubecl`**: the full-tensor sum of an fp8 tensor runs on an f32 copy. The chained sum keeps partial sums in
  the output dtype, which in fp8 lost the result: 0.0625 for an exact −0.295.

Test `crates/yolo-kernels/tests/fp8_dtype.rs` (fusion device, both types), against f32 references on the same values:
- casts;
- a fused chain reading fp8 and computing in f32;
- add; cat, narrow and permute (exact);
- nearest 2× upsample and 3×3 max pool (exact);
- the sum;
- autodiff through an fp8 cast.

GPU test suite 78/78. The f16 AMP step is unchanged (YOLOv8n 28.4/28.9 vs 28.4/28.5 ms).

A side note found while writing the test: a lazily generated `Tensor::random` read through two consumers is not
one draw under fusion, so tests build their inputs from host data.

### Round 27: fp8 plan, phase 2: fp8 inference (`YOLO_FP8=1`)

Inference (`val`, `predict`, `bench`; not validation during training) can keep activations in e4m3 between
ConvBlocks.

**How it works:**
- **Dense ConvBlocks** run `yolo_kernels::conv_affine_act`:
  - the e4m3 input times an e4m3 copy of the weight on the e4m3 matrix units;
  - the convolution output in f16 (it is not normalised, so it does not fit unscaled fp8);
  - then BatchNorm, folded into a per-channel affine, and SiLU in one kernel that writes e4m3.
- **The convolution** is a new autotuned entry point (`burn_cubecl::kernel::conv::conv_forward_out_dtype`, local
  patch: the matrix-unit kernel under the tiling variants), because Burn's convolution always outputs its input's
  dtype.
- **Weights** get one scale per output channel, putting the channel's largest weight at 8, which the affine
  undoes. They are converted once per process and cached by parameter id. Values computed inside a compile pass are
  not cached, since that pass's launches are discarded; that mistake made a first version return mAP 0.
- **Concatenations, splits, nearest upsampling, max pooling and residual adds** run on e4m3 tensors (phase 1).
- **Other layers:**
  - The first layer (3 input channels) takes Burn's own f16 convolution, with the cast to e4m3 fused into its
    BatchNorm and SiLU. The implicit GEMM took 6× longer there.
  - Depthwise convolutions run as before and store e4m3.
  - The attention block (C2PSA) runs in f16.
  - The head's final convolutions read their input in the weight's dtype.

**Two lessons from getting the accuracy right:**
- **Storing activations as unscaled e4m3 is nearly free.** e4m3 activations with f16 weights gave mAP50-95 0.653 vs
  0.656.
- **Weight scaling was where it went wrong.** Scaling each channel's weights so the largest sat at 240, the top of
  e4m3's range, multiplied the f16 convolution output by the same factor and overflowed it: mAP 0.25.
  - e4m3's relative step is the same over its whole normal range, so the scale only has to keep a channel's weights
    out of the subnormals.
  - A per-tensor scale left small channels there.
  - Scaling to 8 does both.

| 40-epoch African Wildlife weights, `val --half` | f32 | f16 | fp8 |
|---|---|---|---|
| YOLOv8n mAP50-95 | 0.6557 | 0.6563 | 0.6519 (−0.44 points) |
| YOLO11n mAP50-95 | 0.6399 | 0.6406 | 0.6342 (−0.64 points) |
| YOLOv8n forward, b8 640 px, 3 interleaved rounds | | 10.3-10.5 ms | **8.5-8.6 ms (−18 %)** |
| YOLO11n forward | | 10.3-10.4 ms | **8.7-8.9 ms (−15 %)** |

**Where the time went** (YOLOv8n, per-kernel profile, before the first-layer fix):
- The BatchNorm/SiLU passes shrank from ~6 ms of f16 fusion kernels to 1.3 ms of the fp8-writing affine kernel.
- The GEMMs did not get faster. With f16 inputs, the new conv entry point is itself ~10 % slower than Burn's
  autotune (7.85 vs 7.08 ms; Burn also offers im2col and other kernels that win some layers), and fp8 inputs gained
  nothing within it (7.82 ms).
- The 1.36× of round 24's probe did not carry over. Its absolute times were also about twice the model's for
  similar convolutions, so that probe needs revisiting before training work leans on it (plan gate G2).

Tests:
- `crates/yolo-kernels/tests/fp8_infer.rs`: the op against an f32 convolution + affine + SiLU of the same values,
  rounded to e4m3. 0.3 % of values are one e4m3 step off, from the f16 rounding in between.
- GPU suite 79/79.

### Round 28: why fp8 convolutions were not faster in the model; Burn's other kernels for fp8 inputs

**Gate G2, per convolution.** `crates/yolo-kernels/tests/fp8_conv_g2.rs` (ignored; `G2_CONFIG`, `G2_SHAPE`) runs one
shape per process the way the model does: the activation an NCHW view of an NHWC buffer, the weight an NCHW
parameter. GPU times come from the kernel profiler. Batch 8:

| conv, µs | Burn's f16 autotune | `conv_forward_out_dtype`, f16 in | same, e4m3 in | round 24 probe f16 | probe e4m3 |
|---|---|---|---|---|---|
| 64→64 3×3, 80 px | 308 | 311 | 299 | 473 | 627 |
| 64→128 3×3 s2, 80 px | 149 | 243 | 115 | 163 | 180 |
| 128→64 1×1, 80 px | 106 | 105 | 101 | 274 | 238 |

- **These convolutions are not bandwidth-bound.**
  - 64→64 3×3 at 80 px is 3.8 GFLOP on 6.5 MB of input, run at ~12 TFLOP/s.
  - That is far from the matrix units (52 f16 / 103 e4m3 TFLOP/s) and from DRAM bandwidth, and the data fits in the
    32 MB cache.
  - Halving the bytes gains 3-5 % at the same tiling (more on the stride-2 convolution). The limit is the kernel's
    efficiency (latency, occupancy), as round 22's clock profile suggested.
- **Round 24's probe misled.** It ran the default tiling, 1.5-2.6× slower than the tuned kernels, and its 1.36×
  compared best-of-variants on that slower baseline.
- (Run to run, in-process autotune can pick different winners for one shape: out_f16 on 64→64 read 311 µs in one
  process and 407 µs in another. Single-shape numbers carry that noise.)

**Burn's other algorithms for fp8 inputs.** `conv_forward_out_dtype` (local burn-cubecl patch) now also offers
the direct, im2col-gather and 1×1-im2col convolutions, run on f16 copies of e4m3 inputs. The f16 model tunes over
these, so the fp8 path is never worse for lack of them. End to end, it changed little because the e4m3
matrix-unit kernels already won nearly every layer:

| forward, b8 640 px, 3 interleaved rounds | f16 | fp8 (round 27) | fp8, with the extra candidates |
|---|---|---|---|
| YOLOv8n | 10.2-10.4 ms | 8.5-8.6 ms | 8.6 ms |
| YOLO11n | 10.3-10.5 ms | 8.7-9.4 ms | 8.6-9.0 ms |

(A first try at this measurement ran while another application's GPU process was active: f16 read 11-21 ms. Timings
need an otherwise idle GPU.)

**Why fp8 values are computed in f32 rather than in packed f16** (RDNA has double-rate `v_pk_*` f16 math):
- The f32 compute is only in the elementwise kernels: the BatchNorm-affine + SiLU kernel and fused chains. Per value
  they read 2 bytes, do ~5 operations and write 1 byte, so they are bandwidth-bound, not ALU-bound.
- The convolutions run on the e4m3 matrix units with f32 accumulation and use neither.
- RDNA4's fp8 conversions convert to and from f32 (`v_cvt_*_fp8` with f32 operands, not yet confirmed in this GPU's
  shader dump), so f16 would add a conversion each way.
- BatchNorm's affine, SiLU's `exp` and reductions are safer in f32.
- If the affine kernel ever turns ALU-bound in a profile, packed f16 there is a contained change.

So fp8's value is in the bytes it removes from the bandwidth-bound kernels around the convolutions (BatchNorm,
activations, gradients), which is where fp8 training (phase 3) should aim.

### Round 29: fp8 training (phase 3a), and why it was slower than f16

**What it is.** `YOLO_FP8=1` with `YOLO_AMP=1` (for `train` and `bench --train`) stores activations as e4m3 between
ConvBlocks, while weights and gradients stay f16:
- **ConvBlock.** A dense ConvBlock convolves its e4m3 input with its f16 weight (`yolo_kernels::conv_mixed`: the
  e4m3 operand is widened to f16 while the GEMM stages it). Its fused BatchNorm + SiLU writes e4m3.
- **Gradients.** The backward keeps them f16: the data gradient is Burn's (f16 × f16), and the weight gradient
  reads the e4m3 activation (e4m3 × f16).
- **f16 boundaries.** The first layer, depthwise convolutions, C2PSA and the head's final convolutions run in
  f16. They are crossed with `yolo_kernels::storage_cast`, whose gradient stays f16; Burn's cast would give an e4m3
  tensor an e4m3 gradient, which a scaled loss overflows.
- **Validation.** While fp8 training is on, the fp8 inference path is off, because it caches converted weights by
  parameter id. Validation during training runs in f16.
- **Tests.** `fp8_mixed_conv.rs` checks the mixed convolutions against the direct f32 kernels. `fp8_train_ops.rs`
  checks an autodiff graph with fusion on (`storage_cast`, add / max pool / cat on e4m3, `conv_mixed`, BatchNorm
  writing e4m3, upsample): its gradients are f16 and match f32 to ~6e-4.

**Bugs found on the way:**
- **Weight gradient: NaN in every second output channel.** cubek's implicit-GEMM weight gradient takes the output
  gradient as its lhs and the input as its rhs. Its dtype labels, layout correction, vector sizes and channel
  alignment said the opposite. This only shows when the two dtypes differ.
- **fp8 gradients from pooling and upsampling.** Max-pool and nearest-upsample backward gave the gradient the
  *input's* dtype (burn-cubecl, and burn-ir for the fused graph). They now keep the gradient's dtype.

**Why the first version was slower** (v8n +5-17 %, v11n +15-29 %; GPU utilisation ~70 % vs ~90 %):
- **Not a CPU stall.** gdb stack samples of the steady state show every thread waiting on the GPU (fence waits,
  readback); the high CPU % in `top` is spin-waiting.
- **The kernel profile showed where the time went.** ~2.3 ms more kernel time per v8n step: matmuls +1.3 ms, and
  ~63 extra standalone casts per step.
- **The autotune database showed why.** The same named kernel with an e4m3 × f16 input was 17-29 % slower (median,
  45 shapes) than with f16 × f16. The weight-gradient tuner therefore preferred "cast to f16, then the f16 split-K
  kernel", which is where the extra casts came from.
- **RADV's shader dump (`RADV_DEBUG=shaders`) showed the cause.**
  - The mixed kernel had ~500 more instructions, including *narrowing* conversions (`v_cvt_pk_fp8_f32`) and 128
    `v_minimummaximum` clamps.
  - The im2col reader zeroes out-of-bounds (padding) elements with a select in the operand's dtype.
    `PromoteMinifloat` (round 25) promoted that select like arithmetic: widen to f32, select, then a saturating
    narrowing back to e4m3, and only then the widening for the f16 stage.
- **Fix** (`vendor/cubecl-core/src/post_processing/promote.rs`). A select on bf16/e4m3/e5m2 now runs on the
  same-width unsigned integers (reinterpreted, exact, no instructions). The mixed GEMM is now only the expected
  widening longer (+108 instructions).
  - This also affected every fp8 kernel with a select, including round 27's e4m3 × e4m3 inference GEMMs, so those
    numbers include that overhead.
  - The SPIR-V cache name gains a codegen version (`_lp2`), so stale kernels are not served.
- **The split-K weight gradient** (cubek `split.rs`, burn-cubecl `split_implicit.rs`) now accepts an fp8 input next
  to a half-precision output gradient. It runs on the e4m3 input directly and wins on 48 of 59 shapes.

**After the fixes**, same-shape kernel times (profiler, steady state, batch 8): the mixed forward is within ±5 % of
f16 at the same tiling, and the mixed split-K weight gradient is +4-5 %. Training step, 3 interleaved rounds of 500
iterations, warm tune database, idle GPU:

| train step, b8 640 px | AMP f16 | fp8 (phase 3a) |
|---|---|---|
| YOLOv8n | 28.4-28.5 ms | 28.5 ms |
| YOLO11n | 31.4-31.5 ms | 31.9-32.3 ms |

**Conclusion.**
- The slowdown is gone, but fp8 activations do not make training faster here.
- The GEMMs are latency-bound (round 28), so halving one operand's bytes saves nothing.
- The BatchNorm apply kernel writing 1 byte instead of 2 measured the same (39.1 vs 39.2 ms over the profiled run).
- v11n keeps ~2 % of extra casts at its f16 boundaries (depthwise, C2PSA).
- Accuracy runs are not worth doing until a phase shows a speed gain.

**A note on the tune database.** It is a Turso file (`~/.cache/cubecl/*.db`, with Turso's own `-tshm` WAL index).
Editing it with the C sqlite library (a checkpoint, then deletes) left the `-tshm` pointing at WAL frames that no
longer existed. CubeCL then opened the file read-only, silently: nothing new was saved, and every run re-tuned.
Removing that `-tshm` (with an empty WAL) fixed it. Read copies of the file instead.

### Round 30: fp8 inference re-measured, and where the GEMM time goes

**fp8 inference after the select fix (round 29)**, forward, b8 640 px, 3 interleaved rounds of 1000 iterations:

| forward | f16 | fp8 before (round 28) | fp8 now |
|---|---|---|---|
| YOLOv8n | 10.2-10.4 ms | 8.5-8.6 ms | 7.6-7.7 ms (-26 % vs f16) |
| YOLO11n | 10.2-10.3 ms | 8.6-9.0 ms | 8.0-8.3 ms (-22 %) |

The select fix (e4m3 padding selects through f32) was costing the inference GEMMs ~10 %.

**Why fp8 training is not faster: the GEMMs.** Matrix-unit peak on this GPU is 52 TFLOP/s f16 and 104 e4m3
(`wmma_rate`). The convolution GEMMs reach 9-12 TFLOP/s. Measured, one shape per process (`fp8_conv_g2`):
- **Bandwidth is not the limit.** Halving the inputs' bytes (e4m3) gained ≤ 5 % (round 28). Halving the *output's*
  bytes (e4m3 output, 33 MB less written for 64→128 1×1 at 128 px) changed nothing (233 → 235 µs).
  (An e4m3 output needs `MatmulElems::from_globals` to accumulate in f32; it took the output type for the
  accumulator.)
- **Load and math do not overlap.** Ablation with `CUBEK_SKIP_LOAD=1` / `CUBEK_SKIP_MMA=1` (diagnostic switches in
  the simple matmul loop; results are wrong, only the time is read), µs, steady state; "neither" is the
  launch/epilogue floor:

  | shape (b8) | normal | no load | no MMA | neither |
  |---|---|---|---|---|
  | 64→64 3×3, 128 px | 692 | 316 | 429 | 52 |
  | 128→128 3×3, 64 px | 613 | 325 | 373 | 40 |
  | 256→128 1×1, 64 px | 186 | 103 | 107 | 34 |

  The load part (normal - no load) and the math part (normal - no MMA) add up to normal - floor (376 + 263 = 639
  against 640): serialised. Their `max` would be ~40 % lower. The math part alone is already ~36 TFLOP/s, 70 % of
  the f16 peak, so the *load side* is what is far from its limit, and an fp8 GEMM cannot show its 2× until it is.
- **The loop, per workgroup** (`CUBEK_CLOCK_PROFILE=1`, now also timing prologue and epilogue): ≥ 3 k-stages: 90-98 %
  of a workgroup's time in the loop, ~700 clock ticks per iteration whatever the shape; 1-2 stages: prologue and
  epilogue are 20-30 %. Inside the loop: global→LDS load 51 %, wait for the previous MMA 14 %, wait for the load 11 %,
  MMA issue 19 % (WMMA issues asynchronously, so "MMA" is issue time, not completion).
- **Occupancy** (`RADV_DEBUG=shaderstats`): the GEMM kernel is 180 VGPRs, 28 KB LDS, no spills, 8 waves per SIMD.
- **The ISA** (`RADV_DEBUG=shaders`): per iteration, 24 `global_load_b64` (never `b128`), wait for all of them, barrier,
  12 `ds_store_b128`, barrier, 64 `ds_load_b64`, 64 WMMA. A wave cannot overlap its own loads with its own math.

**Tried, no gain** (patch kept in `vendor/patches-not-applied/`):
- **Register prefetch** (AMD's RDNA4 conv PRs use it): next tile's global reads into registers before the current
  math, stored after the next barrier. With the bounds-select kept (`read_checked`), ACO waits for the load right at
  the select (it consumes the loaded register), so the loads are never in flight across the math. With an unchecked
  load (valid only without padding), the ISA does keep them in flight, yet it was 5-10 % *slower* on 8-16 iteration
  1×1 shapes (and 40 % slower on one), after peeling the prologue duplicated the address arithmetic (+500
  instructions).
- **128-bit global accesses.** An 8 × f16 vector is split into two 64-bit accesses (Vulkan SPIR-V vectors have at most
  4 components); declaring 16-byte alignment on the first piece changes nothing, the driver does not merge them. A
  native `Vector<u32, 4>` does compile to `dwordx4`, but a 128 MiB copy runs at the same ~292 GB/s either way
  (`vec_load.rs`), so merging would not help bandwidth-bound kernels.

**Open.** The serialised load/math phases are a ~40 % GEMM ceiling. Getting it needs loads in flight across the
math *with* bounds masking deferred past the wait (a raw masked view read in cubecl-std, applied at the store), or
a different loop structure (producer/consumer planes). Part 2 below has the wave-level evidence (a GPU trace).

#### Round 30, part 2: a GPU trace (SQTT) of the GEMM, and why the micro-timings disagreed

Captured with `MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 RADV_THREAD_TRACE_BUFFER_SIZE=268435456` (Mesa 26.2,
RADV; the capture lands in `/tmp`) on `fp8_conv_g2` (64→64 3×3, 128 px, batch 8, f16), and read with
[OpenRGP](https://github.com/FireBurn/OpenRGP)'s CLI (built with `-DOPENRGP_GUI=OFF`; it needs `llvm-objdump` on the
`PATH` for kernel identification; `openrgp kernels|cycles|dispatches|occupancy` and `export waves|dispatches|occupancy`).

- **Residency is two waves per SIMD.** Every compute unit runs exactly two workgroups at a time (slots 0 and 1; the
  next starts as one ends, no idle gap): the kernel uses 26.6 KB of the unit's 64 KB LDS, and 240 VGPRs. A wave
  lives ~27 µs and has one other wave on its SIMD to overlap with. That is why load and math serialise (part 1),
  and why round 24's "other waves already hide the load latency" was wrong.
- **Instruction mix** (`openrgp cycles`, per-instruction cycles summed over the traced waves): `v_wmma` 27 %; integer
  index arithmetic (`v_mul_lo/hi_u32`, adds, shifts, `v_sub`, `v_cndmask`, `v_cmp`, `v_bfe`, ...) ≈ 52 %; LDS 13 %;
  `s_wait_loadcnt` 1.9 %; global loads 1.2 %. The im2col gather recomputes its coordinates with magic-number
  divisions for every vector of every iteration; this is the "uniform K decode" AMD's RDNA4 conv PR removes.
  `CUBECL_SPIRV_PRE=1` (partial redundancy elimination) cuts the static integer instructions by 12 % but the time
  is unchanged (686 vs 687 µs), so the count is not the limit by itself.
- **The shader clock under load is ~1.7 GHz**, not the 2677 MHz maximum the capture reports: the GEMM window is
  1.156 M cycles, which is 680 µs at 1.7 GHz (profile mode and a synchronised wall clock say 680-718 µs).
  Convert SQTT cycles with the real clock.
- **Smaller tiles are mostly worse** (`CUBEK_PLANE_TILING=rows,stage_m,part_n,part_k` overrides): only a half-size k
  stage (`part_k=2`, 12 KB) helped (64→64 3×3: 687 → 594 µs). The autotune set (`PLANE_TILING_VARIANTS`) now has
  `k2`, `rows4_k2` and `n2x_k2`. Training step, 3 interleaved rounds of 400 iterations, warm tune databases:
  v8n 28.5 → 27.9 ms, v11n 31.5 → 31.1 ms (f16; fp8 within 0.1-0.5 ms of f16 both before and after).

**Why the micro-timings disagreed.**
- `let _ = into_data_sync(x)` does **not** wait for the GPU: the read is lazy. Timing a loop of matmuls with it
  measured the enqueue (4096³ in 30 µs, 4,000 TFLOP/s). Consuming the result, or `block_on(client.sync())`, is
  the way (`gemm_probe.rs` shows the difference).
- With `client.sync()`, the wall clock matches the kernel profiler within 10 %:

  | shape (b8) | profile mode | wall, `client.sync()` |
  |---|---|---|
  | 64→64 3×3, 128 px | 680 µs | 718 |
  | 128→128 3×3, 64 px | 611 | 646 |
  | 256→128 1×1, 64 px | 187 | 163 |
  | 64→128 1×1, 128 px | 229 | 248 |

  The profiler's per-kernel sum for a training step (45 ms) exceeds the step's wall time (28.5 ms) because kernels
  overlap their ramp-up and tail when run back to back.
- The 52 TFLOP/s `wmma_rate` figure is a *loop-limited* peak (one dependent chain per wave), not the card's matrix
  peak.

### Round 31: fp8 training with an e4m3 forward GEMM and e5m2 gradients (paused)

**Status: paused by the user; opt-in (`YOLO_FP8=1` with `YOLO_AMP=1`), inference (`YOLO_FP8=1` without it) is untouched.**
Training measurements below were taken while the GPU clock was dropping to ~1.5 GHz on some runs, so treat the step
times as indicative.

**Kernel level** (`fp8_conv_g2`, profile mode, µs, batch 8; the tuned kernels in one process each):

| GEMM | f16 | fp8 | change |
|---|---|---|---|
| forward, e4m3 × e4m3 → f16 (64→64 3×3 128 px / 128→128 3×3 64 px / 256→128 1×1 / 64→128 1×1) | 672 / 482 / 166 / 211 | 464 / 322 / 108 / 153 | -31 … -36 % |
| data gradient, e5m2 gradient × e4m3 weight → f16 | 692 / 717 / 216 / 346 | 496 / 509 / 128 / 252 | -28 … -41 % |
| weight gradient, e4m3 activation × e5m2 gradient → f16 (split-K) | 1075 / 703 / 150 / 317 | 1035 / 639 / 138 / 307 | -4 … -9 % |

The mixed e4m3 × f16 kernel of round 29 gets none of it (it widens to f16 in shared memory, so it keeps f16's LDS use
and matrix rate); a one-byte stage with widening on fragment load does not work (`cmma::load` does not convert).

**What is implemented:**
- `yolo_kernels::conv_fp8` (autodiff op): the weight is stored as e4m3, scaled per output channel by a power of two
  (`fp8_weight_prep`: one kernel, writes the NHWC order the convolutions read); the forward is the e4m3 × e4m3 GEMM
  with an f16 output `y = scale[co] * conv(x, w)`.
- `batch_norm_act_train(..., wscale)`: the BatchNorm after it is exact for the scaled output. The stats kernels store
  `var + eps * (scale² - 1)` (so every later kernel's `var + eps` is the true one) and convert the running statistics
  back (test: `fp8_forward_convolution_matches_f32`, running variance within 1 %).
- Gradients: the BN backward writes the gradient of the convolution output as e5m2 (`dx_fp8`, `YOLO_FP8_GRAD=0` keeps
  f16); `conv_fp8_backward` runs the data gradient on e5m2 × e4m3 and the weight gradient on e4m3 × e5m2, then
  rescales the weight gradient by the channel scale (`scale_rows`, one kernel). Gradients of x and w match f32
  within ~6 % (2-bit mantissa); with f16 gradients 2-3 %.
- burn-cubecl: mixed / fp8 data-gradient tuner (`dgrad_autotune_mixed`) and an fp8-gradient weight-gradient tuner
  (separate tuners: the key holds one dtype only); both write an f16 gradient for an fp8 output gradient.
  `YOLO_FP8_CONV=0` falls back to round 29's mixed convolution.

**Training step** (b8, 640 px, interleaved rounds, warm databases, before the clock problem):

| | f16 AMP | fp8, f16 gradients | fp8, e5m2 gradients |
|---|---|---|---|
| YOLOv8n | 28.0 ms | 27.6-27.7 | **26.3-26.5 (-6 %)** |
| YOLOv11n | 31.0-31.6 ms | 34.0-34.8 | 33.0-33.7 (+6 %) |

v8n is GPU-bound (96 % busy either way) and gains; v11n is not: its GPU busy time falls from 93 % to 85 % with fp8
(more small kernels, ~180 more launches per step: prep, rescale, casts for stride-2 data gradients), so the CPU
enqueue side limits it. Not yet done: fold the weight prep into the optimiser's weight write, a stride-2 data-gradient
path on fp8, accuracy runs (40 epochs, vs f16 AMP).

**Task A (gather-index hoisting), measured but not implemented.** `CUBEK_NO_DECODE=1|m|k` (diagnostic, wrong data)
replaces the im2col coordinate decode: 64→64 3×3 at 128 px: 680 µs normal, 549 none (-19 %), 608 without the
`m` decode (-10 %, loop-invariant output-pixel decode), 659 without the `k` decode (-3 %). Hoisting the `m` decode
needs per-task state that survives the k loop (the layouts are stateless functions), which the loaders do not offer.

**The GPU clock.** The shader clock varies (1.5 to 2.7 GHz) with load and power state; compare only interleaved runs
and check the clock first.

