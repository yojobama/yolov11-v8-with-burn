#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent mAP check: ONNX Runtime outputs -> Ultralytics NMS + ap_per_class, to compare with `yolo-burn val`.

  step 1 (onnx-check-venv):  ref_val.py infer <model.onnx> <images_dir> <imgsz> <out.npz>
  step 2 (rocm venv):        ref_val.py score <out.npz>
Assumes square images already at <imgsz> (so letterboxing is the identity) and 1 image per label txt.
"""
import sys
from pathlib import Path


def infer(onnx_path, images_dir, imgsz, out):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    files = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    preds, labels, counts = [], [], []
    for f in files:
        im = Image.open(f).convert("RGB")
        assert im.size == (imgsz, imgsz), f"{f} is {im.size}"
        x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        preds.append(sess.run(None, {"images": x})[0][0])
        lp = Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt")
        rows = [list(map(float, l.split())) for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        labels.extend(rows)
        counts.append(len(rows))
    np.savez(out, preds=np.stack(preds), labels=np.array(labels, dtype=np.float32).reshape(-1, 5), counts=np.array(counts), imgsz=imgsz)
    print(f"{len(files)} images -> {out}")


def score(npz):
    import numpy as np
    import torch
    from ultralytics.utils.metrics import ap_per_class, box_iou
    from ultralytics.utils.nms import non_max_suppression

    d = np.load(npz)
    preds, labels, counts, imgsz = d["preds"], d["labels"], d["counts"], int(d["imgsz"])
    thr = torch.linspace(0.5, 0.95, 10)
    stats_tp, stats_conf, stats_cls, target_cls = [], [], [], []
    off = 0
    out = non_max_suppression(torch.from_numpy(preds), conf_thres=0.001, iou_thres=0.7, multi_label=True, max_det=300)
    for i, det in enumerate(out):
        lab = labels[off : off + counts[i]]
        off += counts[i]
        cls = torch.from_numpy(lab[:, 0]).long()
        xywh = torch.from_numpy(lab[:, 1:5]) * imgsz
        gt = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        target_cls.append(cls.numpy())
        correct = np.zeros((det.shape[0], 10), dtype=bool)
        if det.shape[0] and gt.shape[0]:
            iou = box_iou(gt, det[:, :4]).numpy() * (cls[:, None] == det[:, 5].long()[None]).numpy()
            for k, t in enumerate(thr.numpy()):
                m = np.array(np.nonzero(iou >= t)).T
                if m.shape[0]:
                    if m.shape[0] > 1:
                        m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                        m = m[np.unique(m[:, 1], return_index=True)[1]]
                        m = m[np.unique(m[:, 0], return_index=True)[1]]
                    correct[m[:, 1].astype(int), k] = True
        stats_tp.append(correct)
        stats_conf.append(det[:, 4].numpy())
        stats_cls.append(det[:, 5].numpy())
    tp = np.concatenate(stats_tp)
    conf = np.concatenate(stats_conf)
    pcls = np.concatenate(stats_cls)
    tcls = np.concatenate(target_cls)
    res = ap_per_class(tp, conf, pcls, tcls)
    ap = res[5]  # [nc, 10]
    print(f"ultralytics: mAP50 {ap[:, 0].mean():.4f} mAP50-95 {ap.mean():.4f} ({len(conf)} detections)")


if __name__ == "__main__":
    if sys.argv[1] == "infer":
        infer(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        score(sys.argv[2])
