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

/// Decode, NMS and return detections per image (in the model-input pixel frame).
pub fn detect(yolo: &Yolo, x: Tensor<4>, p: &NmsParams) -> Vec<Vec<Detection>> {
    let [b, _, _, _] = x.dims();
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
    let dec = decode(&raw, &yolo.strides, yolo.cfg.reg_max);
    let [_, c, a] = dec.dims();
    let nc = c - 4;
    // `convert` handles an f16 model (`--half`); it is a no-op for f32
    let data: Vec<f32> = dec.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 output");
    (0..b).map(|i| non_max_suppression(&data[i * c * a..(i + 1) * c * a], nc, a, p)).collect()
}

/// mAP of `yolo` (already on the inference device) over `ds`.
pub fn evaluate(yolo: &Yolo, ds: Arc<YoloDataset>, imgsz: usize, batch: usize, workers: usize, device: &Device) -> Result<Metrics> {
    let nc = yolo.cfg.num_classes;
    let loader = Loader::new(ds, LoaderConfig { batch, imgsz, shuffle: false, augment: None, workers, seed: 0, drop_last: false });
    let mut acc = MapAccumulator::new(nc);
    let p = NmsParams { conf_thres: 0.001, iou_thres: 0.7, max_det: 300, multi_label: true, ..Default::default() };
    for b in loader.epoch(0) {
        let b = b?;
        let n = b.labels.len();
        let dets = detect(yolo, images_tensor(b.images, n, b.size, device), &p);
        for (d, l) in dets.iter().zip(&b.labels) {
            let gts: Vec<GtBox> = l.iter().map(|g| GtBox { x1: g.x1, y1: g.y1, x2: g.x2, y2: g.y2, cls: g.cls }).collect();
            acc.update(d, &gts);
        }
    }
    Ok(acc.compute())
}
