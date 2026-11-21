# Cross-model benchmarks: upstream Burn vs. the patched stack

Does the work in this repository (vendored patches to Burn / CubeCL / cubek, README rounds 1-31) help models that are
*not* YOLO? Every model is built from the same sources twice, against **upstream Burn 0.23.0-pre.2 as published**
("stock") and with **this repository's `[patch.crates-io]` entries** ("patched"), on the same GPU (RX 9060 XT, Vulkan/RADV),
with separate tuning databases, and the two builds are run interleaved (order alternating per round).

What this tests: the library-level changes only (compiler passes, convolution / matmul tilings and tuners, fusion,
autodiff). It does **not** include anything from `crates/yolo-*` (fused BatchNorm+SiLU, `FusedAdamW`, loss scaler, AMP
weight handling, fp8 paths): those are YOLO-specific code and would have to be ported to each model.

## Layout
- `scripts/ab.sh build | run <bin> <args>`: builds both stacks (targets in `/tmp/bench-target-{stock,patched}`; every
  vendored crate of the root `Cargo.toml` is passed as a `--config patch.crates-io...`), runs a binary on each.
- `scripts/compare.py <name> <bin> <rounds> -- "<args>" ...`: untimed warm-up, then interleaved rounds; appends every run
  to `results/<name>.jsonl`, prints a markdown table.
- `scripts/export_vision.py`: torchvision ResNet-50 / MobileNetV2 (ImageNet weights) to ONNX at fixed batch, plus a PyTorch
  reference output. Artifacts in `$BENCH_ARTIFACTS` (default `/tmp/burn-artifacts/bench`; tmpfs, regenerate after a reboot).
  Needs `onnx`, `onnxruntime`, `onnxscript` in `~/rocm-pytorch-venv` (installed).
- `models/vision`: ONNX-imported models through `burn-onnx 0.23.0-pre.2` (build.rs); `infer` binary.
- `models/native`: native Burn ResNet-18/50 and MobileNetV2 with real BatchNorm; `train` binary (forward, loss, backward,
  AdamW, loss read back each step; synthetic fixed batch).
- `common`: device, timing (synchronised latency, back-to-back throughput), reference comparison, shader-clock sampling.

## Results so far
Outputs match the PyTorch reference in both builds (relative L2 error ~1e-6 in f32, ~2e-3 in f16) and are identical
between stock and patched. Latency = median of synchronised calls, 5 interleaved rounds. `results/infer_vision.md`:

| model | dtype | batch | stock ms | patched ms | speedup |
|---|---|---|---|---|---|
| ResNet-50 | f32 | 1 / 32 | 5.56 / 62.3 | 5.72 / 62.2 | 0.97x / 1.00x |
| ResNet-50 | f16 | 1 / 32 | 4.00 / 31.7 | 2.90 / 21.1 | **1.38x / 1.50x** |
| MobileNetV2 | f32 | 1 / 32 | 2.67 / 15.6 | 2.70 / 14.9 | 0.99x / 1.05x |
| MobileNetV2 | f16 | 1 / 32 | 2.38 / 9.22 | 2.28 / 8.52 | 1.05x / 1.08x |

Training, native models, batch 32 at 224 px, step time (`results/train_native.md`; interrupted, partial):

| model | dtype | stock ms | patched ms | speedup | notes |
|---|---|---|---|---|---|
| ResNet-18 | f32 | 234.7 | 235.4 | 1.00x | identical loss curve |
| ResNet-18 | f16 | 132.0 | 114.0 | **1.16x** | loss is NaN from step 4 in both (plain f16 AdamW, no loss scaling): timing only |
| ResNet-50 | f32 | 1262 | 1264 | 1.00x | 3 / 2 rounds only |

Findings:
- The gains are **f16-specific** and largest on dense 3x3 / 1x1 convolutions (ResNet-50 f16 up to 1.5x inference, 1.16x
  ResNet-18 training); f32 is unchanged (the f32 path was not touched for speed). Depthwise-heavy MobileNetV2 gains little.
- Patched uses more VRAM in some runs (f32 ResNet-50 batch 32: 2.8 vs 2.3 GB; ResNet-18 training 4.6 vs 3.9 GB).
- The shader clock varies run to run (1.5-3.2 GHz); the JSON lines carry its loaded (90th percentile) value.

## Not done yet
Training: remaining native sets (ResNet-50 f16, MobileNetV2), Burn's text-classification (AG News) and WGAN examples;
a proper f16 training setup (loss scaling, f32 master weights) is what the YOLO code has and Burn does not.
Inference: BERT-class (RoBERTa / ModernBERT), Qwen2.5-0.5B or SmolLM2-135M decode, Depth-Anything-v2-Small, YOLOX, RF-DETR
(its export script pins torch 2.6, conflicting with the ROCm torch 2.15 venv), SDXL UNet (about 10 GB of weights: does
not fit this disk, which has ~21 GB free, and the 28,000-node import is heavy).
