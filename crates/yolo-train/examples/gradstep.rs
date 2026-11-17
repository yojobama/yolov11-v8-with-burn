// SPDX-License-Identifier: AGPL-3.0-or-later
//! One deterministic training step for precision comparisons: loads `weights`, takes the first (unaugmented) batch of
//! the training set, and applies one plain SGD step with learning rate 1e6, so `weights - out` is 1e6 x the gradient.
//! Run it under different settings (e.g. `CUBEK_F32_STAGE=f16`) and compare the outputs with
//! `scripts/compare_gradstep.py`.
//!
//! usage: gradstep <data.yaml> <weights.safetensors> <out.safetensors> [batch] [imgsz]
use anyhow::Result;
use burn::optim::{GradientsParams, SgdConfig};
use burn::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use yolo_core::io::{load_weights, read_meta, save_weights};
use yolo_core::{Yolo, YoloConfig};
use yolo_data::{DataConfig, Loader, LoaderConfig, YoloDataset};
use yolo_train::eval::images_tensor;
use yolo_train::loss::{LossConfig, detection_loss};
use yolo_train::train::targets_from;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 4, "usage: gradstep <data.yaml> <weights> <out> [batch] [imgsz]");
    let (data, weights, out) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let batch: usize = a.get(4).map_or(Ok(8), |s| s.parse())?;
    let imgsz: usize = a.get(5).map_or(Ok(640), |s| s.parse())?;
    yolo_kernels::configure_cubecl(true);
    if std::env::var_os("YOLO_NO_FUSED").is_some() {
        yolo_core::blocks::set_fused_bn(false);
    }

    let meta = read_meta(&weights)?;
    let device = Device::vulkan(Default::default()).autodiff();
    let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
    load_weights(&mut yolo, &weights)?;

    let cfg = DataConfig::load(&data)?;
    let ds = Arc::new(YoloDataset::open(&cfg.train, meta.num_classes)?);
    let loader = Loader::new(ds, LoaderConfig { batch, imgsz, shuffle: false, augment: None, workers: 1, seed: 0, drop_last: true });
    let b = loader.epoch(0).recv()??;
    let n = b.labels.len();
    let mut x = images_tensor(b.images, n, b.size, &device);
    // GRADSTEP_SCALE=1.00001 perturbs the input slightly, to tell precision loss from sensitivity of the loss itself
    if let Some(s) = std::env::var("GRADSTEP_SCALE").ok().and_then(|s| s.parse::<f32>().ok()) {
        x = x.mul_scalar(s);
    }
    // GRADSTEP_NOISE=1e-3 adds uniform noise (scaling alone is undone by the first BatchNorm)
    if let Some(e) = std::env::var("GRADSTEP_NOISE").ok().and_then(|s| s.parse::<f64>().ok()) {
        let noise = Tensor::<4>::random(x.shape(), burn::tensor::Distribution::Uniform(-e, e), &device);
        x = x + noise;
    }
    let t = targets_from(&b.labels, &device);

    // two warm-up steps on a throwaway copy so autotune has finished before the measured step
    for _ in 0..2 {
        let (loss, _) = detection_loss(&LossConfig::new(meta.num_classes), &yolo.forward(x.clone()), &yolo.strides, &t);
        let _ = loss.backward();
    }
    let raw = yolo.forward(x);
    let (loss, items) = detection_loss(&LossConfig::new(meta.num_classes), &raw, &yolo.strides, &t);
    let vals: Vec<f32> = items.iter().map(|i| i.clone().into_scalar()).collect();
    println!("loss items (box, cls, dfl): {vals:?}");
    // GRADSTEP_LOSS_SCALE=65536 multiplies the loss (and so every gradient) to keep f16 gradients from underflowing
    let scale: f64 = std::env::var("GRADSTEP_LOSS_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let g = loss.mul_scalar(scale).backward();
    let grads = GradientsParams::from_grads(g, &yolo.net);
    let mut sgd = SgdConfig::new().init();
    // lr 1e6: the step must dominate the weights, or rounding `w - g` to f32 swamps small gradients
    yolo.net = sgd.step(1e6 / scale, yolo.net, grads);
    save_weights(&yolo, &out, &meta)?;
    Ok(())
}
