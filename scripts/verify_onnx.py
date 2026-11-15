#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check an exported ONNX file: onnx.checker, then ONNX Runtime output vs the Ultralytics reference.
  ~/onnx-check-venv/bin/python scripts/verify_onnx.py <ref_dir> <model.onnx> [more.onnx ...]
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load_file


def main():
    ref = load_file(f"{sys.argv[1]}/ref.safetensors")
    x, want = ref["input"], ref["decoded"]
    scale = max(1.0, float(np.abs(want).max()))
    bad = 0
    for path in sys.argv[2:]:
        m = onnx.load(path)
        onnx.checker.check_model(m, full_check=True)
        opset = m.opset_import[0].version
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"images": x})[0]
        d = float(np.abs(got - want).max())
        ok = got.shape == want.shape and d <= 2e-4 * scale
        bad += not ok
        print(f"{path.split('/')[-1]:<34} opset {opset:<3} ir {m.ir_version:<3} max|Δ| {d:.3e} {'OK' if ok else 'FAIL'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
