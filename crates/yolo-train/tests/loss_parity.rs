// SPDX-License-Identifier: AGPL-3.0-or-later
//! Loss parity against Ultralytics' v8DetectionLoss on random weights/targets.
//!   YOLO_REF_DIR=<dir with ref_yolov8n/...> cargo test -p yolo-train --test loss_parity -- --nocapture
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use safetensors::SafeTensors;
use std::path::PathBuf;
use yolo_core::{Yolo, YoloConfig};
use yolo_train::loss::{LossConfig, Targets, detection_loss};

fn read(st: &SafeTensors, name: &str) -> (Vec<usize>, Vec<f32>) {
    let t = st.tensor(name).unwrap();
    (t.shape().to_vec(), t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn run(model: &str, cfg_name: &str) {
    let Ok(root) = std::env::var("YOLO_REF_DIR") else {
        eprintln!("YOLO_REF_DIR not set; skipping");
        return;
    };
    let dir = PathBuf::from(root).join(format!("ref_{model}"));
    let device = Device::vulkan(Default::default());
    let cfg = YoloConfig::parse(cfg_name, 80).unwrap();
    let mut yolo = Yolo::new(cfg, &device);
    let mut store = SafetensorsStore::from_file(dir.join("weights.safetensors")).skip_enum_variants(true);
    yolo.net.load_from(&mut store).unwrap();

    let bytes = std::fs::read(dir.join("ref.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (ish, input) = read(&st, "input");
    let x = Tensor::<4>::from_data(TensorData::new(input, [ish[0], ish[1], ish[2], ish[3]]), &device);
    let imgsz = ish[2] as f32;
    let raw = yolo.forward(x);

    let (_, bi) = read(&st, "tgt_batch_idx");
    let (_, cl) = read(&st, "tgt_cls");
    let (_, bx) = read(&st, "tgt_bboxes");
    let (bsz, m) = (ish[0], 3usize);
    let mut labels = vec![0.0f32; bsz * m];
    let mut boxes = vec![0.0f32; bsz * m * 4];
    let mut mask = vec![0.0f32; bsz * m];
    let mut cnt = vec![0usize; bsz];
    for i in 0..bi.len() {
        let b = bi[i] as usize;
        let j = cnt[b];
        cnt[b] += 1;
        let k = b * m + j;
        labels[k] = cl[i];
        mask[k] = 1.0;
        let (cx, cy, w, h) = (bx[i * 4] * imgsz, bx[i * 4 + 1] * imgsz, bx[i * 4 + 2] * imgsz, bx[i * 4 + 3] * imgsz);
        boxes[k * 4..k * 4 + 4].copy_from_slice(&[cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]);
    }
    let t = Targets {
        labels: Tensor::<3>::from_data(TensorData::new(labels, [bsz, m, 1]), &device),
        bboxes: Tensor::<3>::from_data(TensorData::new(boxes, [bsz, m, 4]), &device),
        mask: Tensor::<3>::from_data(TensorData::new(mask, [bsz, m, 1]), &device),
    };
    let (_, items) = detection_loss(&LossConfig::new(80), &raw, &yolo.strides, &t);
    let got: Vec<f32> = items.iter().map(|i| i.clone().into_scalar()).collect();
    let (_, want) = read(&st, "loss_items");
    println!("{model}: got {got:?} want {want:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 2e-3 * w.abs().max(1.0), "loss mismatch: {got:?} vs {want:?}");
    }
}

#[test]
fn v8n_loss_matches_ultralytics() {
    run("yolov8n", "v8n");
}

#[test]
fn v11n_loss_matches_ultralytics() {
    run("yolo11n", "v11n");
}
