// SPDX-License-Identifier: AGPL-3.0-or-later
use anyhow::Result;
use burn::prelude::*;
use std::sync::Arc;
use yolo_core::decode::decode;
use yolo_core::Yolo;
use yolo_data::{Loader, LoaderConfig, YoloDataset};
use yolo_eval::metrics::{MapAccumulator, Metrics};
use yolo_eval::nms::{NmsParams, non_max_suppression};
use yolo_eval::{Detection, GtBox};

/// `[B, 3, S, S]` 8-bit CHW images -> float tensor in [0, 1]; the scaling runs on the GPU.
pub fn images_tensor(images: Vec<u8>, b: usize, s: usize, device: &Device) -> Tensor<4> {
    let opts = burn::tensor::TensorCreationOptions::new(device.clone()).with_dtype(burn::tensor::DType::U8);
    Tensor::<4, Int>::from_data(TensorData::new(images, [b, 3, s, s]), opts).float().div_scalar(255.0)
}

/// Queue the forward pass and decode of `x`; returns the decoded `[B, 4 + nc, A]` tensor.
fn forward_decode(yolo: &Yolo, x: Tensor<4>) -> Tensor<3> {
    // The first time an input shape and precision is seen, its kernels compile together, on all cores.
    static SEEN: std::sync::Mutex<Vec<([usize; 4], burn::tensor::DType)>> = std::sync::Mutex::new(Vec::new());
    let key = (x.dims(), x.dtype());
    let new = {
        let mut seen = SEEN.lock().unwrap();
        !seen.contains(&key) && {
            seen.push(key);
            true
        }
    };
    if new {
        yolo_kernels::compile_pass(&x.device(), "forward", || {
            let _ = decode(&yolo.forward(x.clone()), &yolo.strides, yolo.cfg.reg_max);
        });
    }
    let raw = yolo.forward(x);
    decode(&raw, &yolo.strides, yolo.cfg.reg_max)
}

/// Anchors kept per image by the on-device pre-selection (`YOLO_NMS_TOPK`, default 1024; 0 turns it off).
fn topk_anchors() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("YOLO_NMS_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(1024))
}

/// Wait for the decoded output, copy it to the host and run NMS per image.
///
/// The anchors above the confidence threshold are compacted on the device first, so only those are read back (the
/// readback is the slow part of `val` / `predict`): exact, since NMS only ever sees anchors above the threshold. If an
/// image has more than `YOLO_NMS_TOPK` (default 1024; 0 turns this off) of them the whole output is read instead.
fn read_and_nms(dec: Tensor<3>, b: usize, p: &NmsParams) -> Vec<Vec<Detection>> {
    let [_, c, a] = dec.dims();
    let nc = c - 4;
    let read = |t: Tensor<3>| -> Vec<f32> {
        // `convert` handles an f16 model (`--half`); it is a no-op for f32
        t.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 output")
    };
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("YOLO_NMS_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(1024));
    if cap > 0 && cap * 2 <= a {
        let data = read(yolo_kernels::anchor_compact(dec.clone(), cap, p.conf_thres));
        let stride = (cap + 1) * c;
        let counts: Vec<usize> = (0..b).map(|i| data[i * stride] as usize).collect();
        if counts.iter().all(|&n| n <= cap) {
            return (0..b)
                .map(|i| {
                    // `[n, c]` row-major -> the `[c, n]` layout NMS reads
                    let n = counts[i];
                    let rows = &data[i * stride + c..i * stride + c + n * c];
                    let mut t = vec![0f32; c * n];
                    for (j, row) in rows.chunks_exact(c).enumerate() {
                        for (r, v) in row.iter().enumerate() {
                            t[r * n + j] = *v;
                        }
                    }
                    non_max_suppression(&t, nc, n, p)
                })
                .collect();
        }
    }
    let data = read(dec);
    (0..b).map(|i| non_max_suppression(&data[i * c * a..(i + 1) * c * a], nc, a, p)).collect()
}

/// Decode, NMS and return detections per image (in the model-input pixel frame).
pub fn detect(yolo: &Yolo, x: Tensor<4>, p: &NmsParams) -> Vec<Vec<Detection>> {
    let b = x.dims()[0];
    read_and_nms(forward_decode(yolo, x), b, p)
}

/// A batch whose forward pass is queued on the device and whose readback and NMS run on a worker thread.
///
/// Copying the decoded output out of the mapped staging buffer is slow on some drivers (about 1 GB/s on the
/// Windows Adrenalin Vulkan driver, 14x slower than a host memcpy: 24 ms for a 640 px batch of 8, three times the f16
/// forward pass), and it is the largest part of `val` / `predict`. Doing it, and the NMS, off the main thread lets the
/// main thread queue the next batches meanwhile, so the GPU never waits for the host.
pub struct PendingDetect(std::thread::JoinHandle<Vec<Vec<Detection>>>);

/// [`detect`] without waiting: the forward pass is queued here, the rest happens on a worker thread.
pub fn detect_start(yolo: &Yolo, x: Tensor<4>, p: &NmsParams) -> PendingDetect {
    let b = x.dims()[0];
    let dec = forward_decode(yolo, x);
    let p = p.clone();
    PendingDetect(std::thread::spawn(move || read_and_nms(dec, b, &p)))
}

impl PendingDetect {
    /// Waits for the worker and returns the detections per image.
    pub fn finish(self) -> Vec<Vec<Detection>> {
        self.0.join().expect("detection worker panicked")
    }
}

/// mAP of `yolo` (already on the inference device) over `ds`.
pub fn evaluate(yolo: &Yolo, ds: Arc<YoloDataset>, imgsz: usize, batch: usize, workers: usize, device: &Device) -> Result<Metrics> {
    let nc = yolo.cfg.num_classes;
    let loader = Loader::new(ds, LoaderConfig { batch, imgsz, shuffle: false, augment: None, workers, seed: 0, drop_last: false });
    let mut acc = MapAccumulator::new(nc);
    let p = NmsParams { conf_thres: 0.001, iou_thres: 0.7, max_det: 300, multi_label: true, ..Default::default() };
    // Up to `YOLO_EVAL_PIPELINE` batches (default 3) are in flight: queued on the GPU, with their readback and NMS on
    // worker threads, while the host collects the oldest. `YOLO_EVAL_PIPELINE=0` handles one batch at a time.
    let depth: usize = std::env::var("YOLO_EVAL_PIPELINE").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let mut update = |dets: Vec<Vec<Detection>>, labels: &[Vec<yolo_data::Label>]| {
        for (d, l) in dets.iter().zip(labels) {
            let gts: Vec<GtBox> = l.iter().map(|g| GtBox { x1: g.x1, y1: g.y1, x2: g.x2, y2: g.y2, cls: g.cls }).collect();
            acc.update(d, &gts);
        }
    };
    let mut pending: std::collections::VecDeque<(PendingDetect, Vec<Vec<yolo_data::Label>>)> = std::collections::VecDeque::new();
    for b in loader.epoch(0) {
        let b = b?;
        let n = b.labels.len();
        let x = images_tensor(b.images, n, b.size, device);
        if depth == 0 {
            update(detect(yolo, x, &p), &b.labels);
            continue;
        }
        pending.push_back((detect_start(yolo, x, &p), b.labels));
        while pending.len() > depth {
            let (pd, labels) = pending.pop_front().unwrap();
            update(pd.finish(), &labels);
        }
    }
    for (pd, labels) in pending {
        update(pd.finish(), &labels);
    }
    Ok(acc.compute())
}
