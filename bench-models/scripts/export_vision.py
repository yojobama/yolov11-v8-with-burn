#!/usr/bin/env python
"""Export a torchvision classifier (ImageNet weights) to ONNX at fixed batch sizes, plus a PyTorch (CPU, f32)
reference output for a fixed random input. Artifacts: $BENCH_ARTIFACTS (default /tmp/burn-artifacts/bench):
  <name>_b<batch>.onnx, <name>_b<batch>_input.bin, <name>_b<batch>_ref.bin (little-endian f32).
usage: export_vision.py resnet50|mobilenet_v2 [batch ...]"""
import os, sys
import numpy as np
import onnx
import torch
from onnx import shape_inference
import torchvision.models as models

name = sys.argv[1]
batches = [int(b) for b in sys.argv[2:]] or [1, 32]
out = os.environ.get("BENCH_ARTIFACTS", "/tmp/burn-artifacts/bench")
os.makedirs(out, exist_ok=True)
weights = {"resnet50": models.ResNet50_Weights.IMAGENET1K_V1, "mobilenet_v2": models.MobileNet_V2_Weights.IMAGENET1K_V1}[name]
model = getattr(models, name)(weights=weights).eval()
for b in batches:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(b, 3, 224, 224, generator=g)
    with torch.no_grad():
        ref = model(x)
    path = f"{out}/{name}_b{b}.onnx"
    torch.onnx.export(model, x, path, input_names=["input"], output_names=["output"], dynamic_axes=None, opset_version=18)
    # weights inline (burn-onnx's reader takes a single file) and static shapes inferred
    m = onnx.load(path, load_external_data=True)
    m = shape_inference.infer_shapes(m)
    onnx.save(m, path, save_as_external_data=False)
    if os.path.exists(path + ".data"):
        os.remove(path + ".data")
    x.numpy().astype("<f4").tofile(f"{out}/{name}_b{b}_input.bin")
    ref.numpy().astype("<f4").tofile(f"{out}/{name}_b{b}_ref.bin")
    print(name, "batch", b, "->", path, os.path.getsize(path) // 1024, "KiB; top1 of first sample", int(ref[0].argmax()))
