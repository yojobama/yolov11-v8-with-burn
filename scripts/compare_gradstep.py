#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare gradients from `gradstep` runs: grad = start - after (one SGD step with lr 1).

usage: compare_gradstep.py <start.safetensors> <reference_after.safetensors> <other_after.safetensors> [...]
Prints, per run, the relative L2 error of the whole gradient and the worst tensors. Needs only numpy.
"""
import json, struct, sys
import numpy as np

DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64}

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__" or v["dtype"] not in DT:
            continue
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(data[a:b], dtype=DT[v["dtype"]]).astype(np.float64)
    return out

start, ref = load(sys.argv[1]), load(sys.argv[2])
keys = [k for k in start if "running" not in k and k in ref]
gref = {k: start[k] - ref[k] for k in keys}
for path in sys.argv[3:]:
    other = load(path)
    num = den = 0.0
    rows = []
    for k in keys:
        g = start[k] - other[k]
        d = g - gref[k]
        num += float(d @ d); den += float(gref[k] @ gref[k])
        rn = np.linalg.norm(gref[k])
        if rn > 0:
            rows.append((np.linalg.norm(d) / rn, k))
    rows.sort(reverse=True)
    rel = [r for r, _ in rows]
    print(f"{path}: total rel L2 {np.sqrt(num / den):.3e}; per tensor median {np.median(rel):.2e}, "
          f"p90 {np.percentile(rel, 90):.2e}, max {rows[0][0]:.2e} ({rows[0][1]})")
    for r, k in rows[1:4]:
        print(f"    {r:.2e} {k}")
