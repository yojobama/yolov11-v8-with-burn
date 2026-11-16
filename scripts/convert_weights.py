#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Convert an Ultralytics YOLOv8 / YOLO11 detection checkpoint (.pt) to yolo-burn SafeTensors + .json metadata.
  ~/rocm-pytorch-venv/bin/python scripts/convert_weights.py yolov8n.pt out/yolov8n.safetensors
The input weights are AGPL-3.0 (Ultralytics); the converted file inherits those terms.
"""
import json
import re
import sys
from pathlib import Path


def rename(key: str, last: int, v11: bool):
    """Map an Ultralytics state_dict key to the yolo-core (Burn) module path, or None to drop it."""
    m = re.match(r"model\.(\d+)\.(.*)", key)
    i, rest = int(m.group(1)), m.group(2)
    if rest.endswith("num_batches_tracked") or rest == "dfl.conv.weight":
        return None
    rest = re.sub(r"\bbn\.weight$", "bn.gamma", rest)
    rest = re.sub(r"\bbn\.bias$", "bn.beta", rest)
    if i != last:
        return f"layers.{i}.{rest}"
    d = re.match(r"cv([23])\.(\d+)\.(\d+)\.(.*)", rest)
    br, lvl, stage, tail = d.group(1), d.group(2), int(d.group(3)), d.group(4)
    if stage == 2:
        return f"detect.cv{br}.{lvl}.out.{tail}"
    if br == "3" and v11:  # tail like "0.conv.weight": DWConv/Conv pair
        return f"detect.cv3.{lvl}.s{stage}.{tail}"
    return f"detect.cv{br}.{lvl}.s{stage}.0.{tail}"


def convert_state_dict(sd, v11: bool):
    from collections import OrderedDict

    last = max(int(k.split(".")[1]) for k in sd)
    out = OrderedDict()
    for k, t in sd.items():
        nk = rename(k, last, v11)
        if nk:
            out[nk] = t.detach().float().contiguous().cpu()
    return out


def main():
    from safetensors.torch import save_file
    from ultralytics import YOLO

    src, dst = sys.argv[1], Path(sys.argv[2])
    net = YOLO(src).model.float().eval()
    yaml = getattr(net, "yaml", {}) or {}
    v11 = "C3k2" in json.dumps(yaml.get("backbone", []))
    scale = yaml.get("scale") or re.search(r"(?:yolo)?(?:v?8|11)([nsmlx])", Path(src).stem).group(1)
    names = [net.names[i] for i in sorted(net.names)] if isinstance(net.names, dict) else list(net.names)
    w = convert_state_dict(net.state_dict(), v11)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(w, str(dst))
    meta = {"model": ("v11" if v11 else "v8") + scale, "num_classes": len(names), "names": names, "imgsz": 640, "epoch": 0}
    dst.with_suffix(".json").write_text(json.dumps(meta))
    print(f"{src}: {len(w)} tensors, model {meta['model']}, {len(names)} classes -> {dst}")


if __name__ == "__main__":
    main()
