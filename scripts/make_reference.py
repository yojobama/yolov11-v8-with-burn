#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a random-weight Ultralytics YOLO from its YAML and dump:
  <out>/weights.safetensors  - weights renamed to the yolo-core (Burn) module paths
  <out>/ref.safetensors      - input, raw head outputs and decoded output for parity tests
No pretrained download is needed. Run with:
  PYTHONPATH=~/onnx-extra ~/rocm-pytorch-venv/bin/python scripts/make_reference.py yolov8n out/ [imgsz]
"""
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from ultralytics import YOLO


def rename(key: str, last: int, v11: bool):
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


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    y = YOLO(f"{name}.yaml")
    net = y.model.eval()
    for mod in net.modules():  # random BN stats so the test is meaningful
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
    sd = net.state_dict()
    last = max(int(k.split(".")[1]) for k in sd)
    v11 = "11" in name
    w = {}
    for k, t in sd.items():
        nk = rename(k, last, v11)
        if nk:
            w[nk] = t.detach().float().contiguous()
    save_file(w, str(out / "weights.safetensors"))
    import json

    short = ("v11" if "11" in name else "v8") + name[-1]
    (out / "weights.json").write_text(json.dumps({"model": short, "num_classes": 80, "names": [f"c{i}" for i in range(80)], "imgsz": imgsz, "epoch": 0}))
    x = torch.rand(2, 3, imgsz, imgsz)
    with torch.no_grad():
        res = net(x)
    dec, raw = res if isinstance(res, tuple) else (res, None)
    ref = {"input": x, "decoded": dec.contiguous()}
    if raw is not None:
        ref["boxes"] = raw["boxes"].contiguous()
        ref["scores"] = raw["scores"].contiguous()
    # --- reference loss on random targets (normalised xywh), batch of 2 images
    from types import SimpleNamespace

    g = torch.Generator().manual_seed(1)
    n_t = 6
    batch_idx = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
    cls = torch.randint(0, 80, (n_t,), generator=g).float()
    cxy = 0.2 + 0.6 * torch.rand(n_t, 2, generator=g)
    wh = 0.05 + 0.4 * torch.rand(n_t, 2, generator=g)
    bxs = torch.cat([cxy, wh], 1)
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    crit = net.init_criterion()
    with torch.no_grad():
        _, items = crit(raw, {"batch_idx": batch_idx, "cls": cls, "bboxes": bxs})
    ref["tgt_batch_idx"] = batch_idx
    ref["tgt_cls"] = cls
    ref["tgt_bboxes"] = bxs
    ref["loss_items"] = torch.stack([items[k].detach().float().reshape(()) for k in ("box_loss", "cls_loss", "dfl_loss")]) if "box_loss" in items else torch.stack([v.detach().float().reshape(()) for v in items.values()])
    save_file(ref, str(out / "ref.safetensors"))
    print(f"{name}: {len(w)} tensors, decoded {tuple(dec.shape)}, loss items {ref['loss_items'].tolist()}")


if __name__ == "__main__":
    main()
