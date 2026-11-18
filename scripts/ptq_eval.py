#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-training int8 quantization of an exported model (ONNX Runtime, static QDQ) and its mAP cost.

  step 1 (onnx-check-venv):  ptq_eval.py run <model.onnx> <dataset_dir> <out_dir> [calib_images]
      letterboxes images like Ultralytics (scale to fit, grey 114 padding, centred), calibrates on training images,
      writes int8 variants (A: everything, B: box decoding kept in f32, C: B + the head's final convs in f32), and
      runs the f32 model and each variant over the validation images (CPU) into <out_dir>/<name>.npz
  step 2 (rocm venv):        ptq_eval.py score <out_dir>
      Ultralytics NMS + ap_per_class on every .npz (as scripts/ref_val.py)
"""
import sys
import time
from pathlib import Path

IMGSZ = 640


def letterbox(path):
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    r = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * r), round(h * r)
    left, top = round((IMGSZ - nw) / 2 - 0.1), round((IMGSZ - nh) / 2 - 0.1)
    canvas = Image.new("RGB", (IMGSZ, IMGSZ), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (left, top))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, (w, h, r, left, top)


def images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def head_nodes(model):
    """(decode nodes, final head convs): the convs that are reshaped and have no other conv downstream (the last conv
    of each head branch), and every node downstream of those reshapes (the reshapes included)."""
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for x in n.input:
            consumers.setdefault(x, []).append(n)

    def downstream(start):
        seen, todo, nodes = set(), [start], []
        while todo:
            n = todo.pop()
            if n.name in seen:
                continue
            seen.add(n.name)
            nodes.append(n)
            for o in n.output:
                todo.extend(consumers.get(o, []))
        return nodes

    final_convs, decode = [], set()
    for n in g.node:
        if n.op_type != "Reshape" or producer.get(n.input[0]) is None or producer[n.input[0]].op_type != "Conv":
            continue
        below = downstream(n)
        if any(m.op_type == "Conv" for m in below):
            continue
        final_convs.append(producer[n.input[0]].name)
        decode.update(m.name for m in below)
    return sorted(decode), final_convs


def run(onnx_path, data, out_dir, n_calib=200):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pre = out / "pre.onnx"
    quant_pre_process(onnx_path, str(pre))
    decode, final_convs = head_nodes(onnx.load(str(pre)))
    print(f"decode block: {len(decode)} nodes; final head convs: {final_convs}")

    calib = images(Path(data) / "images" / "train")
    step = max(1, len(calib) // n_calib)
    calib = calib[::step][:n_calib]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"images": letterbox(p)[0]}

    variants = {
        "int8_A_all": [],
        "int8_B_f32_decode": decode,
        "int8_C_f32_decode_headconvs": decode + final_convs,
    }
    models = {"f32": str(pre)}
    for name, exclude in variants.items():
        path = out / f"{name}.onnx"
        t = time.time()
        quantize_static(str(pre), str(path), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude)
        print(f"{name}: quantized in {time.time() - t:.0f} s, {path.stat().st_size / 1e6:.1f} MB")
        models[name] = str(path)

    val = images(Path(data) / "images" / "val")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    for name, path in models.items():
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        preds, gts, counts, secs = [], [], [], []
        for f in val:
            x, (w, h, r, left, top) = letterbox(f)
            t = time.perf_counter()
            preds.append(sess.run(None, {"images": x})[0][0])
            secs.append(time.perf_counter() - t)
            lp = Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt")
            rows = [list(map(float, l.split())) for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
            for c, cx, cy, bw, bh in rows:
                cx, cy, bw, bh = cx * w * r + left, cy * h * r + top, bw * w * r, bh * h * r
                gts.append([c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            counts.append(len(rows))
        ms = 1e3 * float(np.median(secs[5:]))
        np.savez(out / f"{name}.npz", preds=np.stack(preds), gts=np.array(gts, dtype=np.float32).reshape(-1, 5),
                 counts=np.array(counts), ms=ms)
        print(f"{name}: {len(val)} images, median {ms:.1f} ms/image (CPU)")


def score(out_dir):
    import numpy as np
    import torch
    from ultralytics.utils.metrics import ap_per_class, box_iou
    from ultralytics.utils.nms import non_max_suppression

    thr = np.linspace(0.5, 0.95, 10)
    for npz in sorted(Path(out_dir).glob("*.npz")):
        d = np.load(npz)
        preds, gts, counts = d["preds"], d["gts"], d["counts"]
        dets = non_max_suppression(torch.from_numpy(preds), conf_thres=0.001, iou_thres=0.7, multi_label=True,
                                   max_det=300)
        tps, confs, pcls, tcls = [], [], [], []
        off = 0
        for i, det in enumerate(dets):
            g = gts[off: off + counts[i]]
            off += counts[i]
            cls = torch.from_numpy(g[:, 0]).long()
            tcls.append(cls.numpy())
            correct = np.zeros((det.shape[0], 10), dtype=bool)
            if det.shape[0] and g.shape[0]:
                iou = box_iou(torch.from_numpy(g[:, 1:5]), det[:, :4]).numpy() * (
                    cls[:, None] == det[:, 5].long()[None]).numpy()
                for k, t in enumerate(thr):
                    m = np.array(np.nonzero(iou >= t)).T
                    if m.shape[0]:
                        if m.shape[0] > 1:
                            m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                            m = m[np.unique(m[:, 1], return_index=True)[1]]
                            m = m[np.unique(m[:, 0], return_index=True)[1]]
                        correct[m[:, 1].astype(int), k] = True
            tps.append(correct)
            confs.append(det[:, 4].numpy())
            pcls.append(det[:, 5].numpy())
        ap = ap_per_class(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls))[5]
        print(f"{npz.stem:32s} mAP50 {ap[:, 0].mean():.4f}  mAP50-95 {ap.mean():.4f}  CPU {float(d['ms']):.1f} ms/image")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 200)
    else:
        score(sys.argv[2])
