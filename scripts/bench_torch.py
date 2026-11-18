#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PyTorch (ROCm) + Ultralytics throughput for comparison with `yolo-burn bench`.
  ~/rocm-pytorch-venv/bin/python scripts/bench_torch.py yolov8n 640 8 20 [amp]
With `amp`, the training step runs under autocast(float16) with a GradScaler, as Ultralytics trains.
"""
import sys
import time
from types import SimpleNamespace

import torch
from ultralytics import YOLO


def main():
    name, imgsz, batch, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    amp = len(sys.argv) > 5 and sys.argv[5] == "amp"
    dev = torch.device("cuda")
    net = YOLO(f"{name}.yaml").model.to(dev)
    x = torch.rand(batch, 3, imgsz, imgsz, device=dev)

    net.eval()
    with torch.no_grad():
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(iters):
            net(x)
        torch.cuda.synchronize()
    dt = time.time() - t
    print(f"{name} forward  b{batch} {imgsz}px: {dt * 1e3 / iters:.1f} ms/iter, {iters * batch / dt:.1f} img/s")

    net.train()
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    bi = torch.arange(batch).repeat_interleave(4).float()
    cls = torch.arange(4).repeat(batch).float()
    bx = torch.tensor([[0.3, 0.3, 0.3, 0.25]]).repeat(batch * 4, 1)
    b = {"img": x, "batch_idx": bi.to(dev), "cls": cls.to(dev), "bboxes": bx.to(dev)}

    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def step():
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, _ = net.loss(b, net(x))
        scaler.scale(loss.sum()).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = time.time() - t
    print(f"{name} train{' amp' if amp else ''}    b{batch} {imgsz}px: {dt * 1e3 / iters:.1f} ms/iter, {iters * batch / dt:.1f} img/s")


if __name__ == "__main__":
    main()
