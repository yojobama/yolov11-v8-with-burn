# yolo-burn

A Rust command-line tool that trains, validates, runs and exports **YOLOv8** and **YOLO11** detection models
using [Burn](https://burn.dev) 0.23 on the **Vulkan** backend (developed on an AMD RX 9060 XT / RADV).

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
| mAP vs Ultralytics NMS + `ap_per_class` | `scripts/ref_val.py` on the same ONNX outputs | within 0.003 |
| ONNX validity | `scripts/verify_onnx.py` (`onnx.checker` full check + ONNX Runtime vs Ultralytics) | v8n and v11n × opsets 11–24 pass |
| Memory / threading | Miri (`yolo-eval`), ASan (`yolo-data`, `yolo-eval`), TSan (`yolo-data`), valgrind memcheck | clean |
| GPU API usage | `scripts/vk_validate.sh` (Khronos validation + sync validation) | 0 errors / warnings on `val` |

### Throughput (YOLOv8n, 640 px, batch 8, RX 9060 XT)

| | yolo-burn (Vulkan) | PyTorch (ROCm) |
|---|---|---|
| forward | 318 img/s | 425 img/s |
| train step | 40 img/s (199 ms; first step 129 s) | 62 img/s (129 ms) |

YOLO11n trained from scratch for 60 epochs on 512 synthetic 128 px images reaches mAP50 0.73 / mAP50-95 0.43 with no NaNs.

The parity tests need reference data: generate it with
`PYTHONPATH=~/onnx-extra ~/rocm-pytorch-venv/bin/python scripts/make_reference.py yolov8n <dir>/ref_yolov8n 128`
and run the tests with `YOLO_REF_DIR=<dir>`. They skip themselves when it is unset.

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
real step): forward with autodiff 75 ms, loss + assigner 8 ms, backward 56 ms issue + 122 ms to finish with the optimiser.
The training forward pass is ~3x slower than inference (26 ms), the largest single cost.

f16 (`bench --f16`): inference reaches 14.3 ms/iter (561 img/s, vs 25 ms in f32 and 18.8 ms for PyTorch fp32). Training with
f16 as the default float type gives NaN from the first iteration (no loss scaling, f32 master weights or f32 loss), so it is not
offered in `train`. f16 inference accuracy has not been validated against f32.

### Custom fused kernel (`crates/yolo-kernels`)

`scale_shift_silu(x, scale, shift) = silu(x * scale[c] + shift[c])` is a hand-written CubeCL kernel exposed through Burn's
backend-extension mechanism, with a hand-written autodiff backward (recomputes `z` instead of storing it) and the generated
Fusion wrapper. With batch statistics from ordinary ops it is a fused BatchNorm(train)+SiLU. Tests (`cargo test -p
yolo-kernels`, run on the GPU) compare forward and all three gradients against the composed ops on odd shapes. Benchmark
(`cargo run --release -p yolo-kernels --example bn_silu_bench`, batch 8, autodiff): forward 1.3-1.65x and forward+backward
1.06-1.74x faster than composed ops per layer (largest gain on the high-resolution early layers). It is **not yet wired
into the model**; the end-to-end step time is unchanged.

## Known limitations

- **First training step takes ~2.5 minutes** while ~950 GPU kernels compile; later steps are fast. CubeCL's
  persistent cache did not help in testing. Inference commands compile far less.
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
