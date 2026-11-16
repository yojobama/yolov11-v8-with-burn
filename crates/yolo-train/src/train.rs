// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::ema::Ema;
use crate::eval::{evaluate, images_tensor};
use crate::loss::{LossConfig, Targets, detection_loss};
use anyhow::Result;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use yolo_core::io::{Meta, load_weights, model_name, save_weights};
use yolo_core::{Yolo, YoloConfig};
use yolo_data::augment::AugmentConfig;
use yolo_data::{DataConfig, Label, Loader, LoaderConfig, YoloDataset};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub model: String,
    pub data: PathBuf,
    pub out_dir: PathBuf,
    pub epochs: usize,
    pub batch: usize,
    pub imgsz: usize,
    pub lr0: f64,
    pub lrf: f64,
    pub weight_decay: f64,
    pub warmup_iters: usize,
    pub workers: usize,
    pub seed: u64,
    pub weights: Option<PathBuf>,
    pub augment: bool,
    pub val_every: usize,
    pub ema: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model: "v8n".into(),
            data: PathBuf::new(),
            out_dir: PathBuf::from("runs/train"),
            epochs: 100,
            batch: 16,
            imgsz: 640,
            lr0: 1e-3,
            lrf: 0.01,
            weight_decay: 5e-4,
            warmup_iters: 100,
            workers: 4,
            seed: 0,
            weights: None,
            augment: true,
            val_every: 1,
            ema: true,
        }
    }
}

pub fn targets_from(labels: &[Vec<Label>], device: &Device) -> Targets {
    let b = labels.len();
    let m = labels.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let (mut l, mut bx, mut mk) = (vec![0f32; b * m], vec![0f32; b * m * 4], vec![0f32; b * m]);
    for (i, ls) in labels.iter().enumerate() {
        for (j, g) in ls.iter().enumerate() {
            let k = i * m + j;
            l[k] = g.cls as f32;
            bx[k * 4..k * 4 + 4].copy_from_slice(&[g.x1, g.y1, g.x2, g.y2]);
            mk[k] = 1.0;
        }
    }
    Targets {
        labels: Tensor::<3>::from_data(TensorData::new(l, [b, m, 1]), device),
        bboxes: Tensor::<3>::from_data(TensorData::new(bx, [b, m, 4]), device),
        mask: Tensor::<3>::from_data(TensorData::new(mk, [b, m, 1]), device),
    }
}

fn lr_at(cfg: &TrainConfig, epoch: usize, iter: usize) -> f64 {
    let t = epoch as f64 / cfg.epochs.max(1) as f64;
    let cos = (1.0 - (std::f64::consts::PI * t).cos()) / 2.0 * (cfg.lrf - 1.0) + 1.0;
    let warm = if iter < cfg.warmup_iters { (iter + 1) as f64 / cfg.warmup_iters as f64 } else { 1.0 };
    cfg.lr0 * cos * warm
}

pub struct TrainSummary {
    pub final_loss: f32,
    pub best_map50_95: f64,
    pub last_weights: PathBuf,
    pub best_weights: PathBuf,
}

pub fn train(cfg: &TrainConfig) -> Result<TrainSummary> {
    let data = DataConfig::load(&cfg.data)?;
    let nc = data.names.len();
    let train_ds = Arc::new(YoloDataset::open(&data.train, nc)?);
    let val_ds = Arc::new(YoloDataset::open(&data.val, nc)?);
    let mcfg = YoloConfig::parse(&cfg.model, nc)?;
    std::fs::create_dir_all(&cfg.out_dir)?;

    let device = Device::vulkan(Default::default()).autodiff();
    let inner = device.clone().inner();
    let mut yolo = Yolo::new(mcfg, &device);
    if let Some(w) = &cfg.weights {
        load_weights(&mut yolo, w)?;
    }
    let clip = Some(GradientClippingConfig::Norm(10.0));
    let mut optim = if yolo_kernels::optim::fused_optimizer_enabled() {
        yolo_kernels::optim::FusedAdamW::default().with_weight_decay(cfg.weight_decay as f32).init(clip)
    } else {
        AdamWConfig::new().with_weight_decay(cfg.weight_decay as f32).with_grad_clipping(clip).init()
    };
    let mut ema = cfg.ema.then(|| Ema::new(&yolo.net, &inner, 0.9999, 2000.0));
    let lcfg = LossConfig::new(nc);

    let loader = Loader::new(
        train_ds,
        LoaderConfig {
            batch: cfg.batch,
            imgsz: cfg.imgsz,
            shuffle: true,
            augment: cfg.augment.then(AugmentConfig::default),
            workers: cfg.workers,
            seed: cfg.seed,
            drop_last: true,
        },
    );
    let nb = loader.num_batches();
    anyhow::ensure!(nb > 0, "dataset smaller than one batch ({} < {})", 0, cfg.batch);

    let meta = |epoch| Meta { model: model_name(&mcfg), num_classes: nc, names: data.names.clone(), imgsz: cfg.imgsz, epoch };
    let (last, best) = (cfg.out_dir.join("last.safetensors"), cfg.out_dir.join("best.safetensors"));
    let (mut best_map, mut final_loss, mut iter) = (-1.0f64, f32::NAN, 0usize);
    let mut log = std::fs::File::create(cfg.out_dir.join("results.csv"))?;
    use std::io::Write;
    writeln!(log, "epoch,box,cls,dfl,lr,map50,map50_95")?;

    for epoch in 0..cfg.epochs {
        let t0 = Instant::now();
        let (mut sums, mut n) = ([0f32; 3], 0usize);
        let lr = lr_at(cfg, epoch, iter);
        for batch in loader.epoch(epoch as u64) {
            let batch = batch?;
            let b = batch.labels.len();
            let lr_now = lr_at(cfg, epoch, iter);
            let x = images_tensor(batch.images, b, batch.size, &device);
            let t = targets_from(&batch.labels, &device);
            let raw = yolo.forward(x);
            let (loss, items) = detection_loss(&lcfg, &raw, &yolo.strides, &t);
            let vals: Vec<f32> = items.iter().map(|i| i.clone().into_scalar()).collect();
            if !vals.iter().all(|v| v.is_finite()) {
                anyhow::bail!("non-finite loss {vals:?} at epoch {epoch} iter {iter}");
            }
            for k in 0..3 {
                sums[k] += vals[k];
            }
            n += 1;
            let grads = GradientsParams::from_grads(loss.backward(), &yolo.net);
            yolo.net = optim.step(lr_now, yolo.net, grads);
            if let Some(e) = ema.as_mut() {
                e.update(&yolo.net);
            }
            iter += 1;
        }
        let avg: Vec<f32> = sums.iter().map(|s| s / n as f32).collect();
        final_loss = avg.iter().sum();

        let mut metrics = None;
        if cfg.val_every > 0 && ((epoch + 1) % cfg.val_every == 0 || epoch + 1 == cfg.epochs) {
            let eval_net = match &ema {
                Some(e) => yolo.with_net(e.net.clone()),
                None => yolo.with_net(yolo.net.valid().to_device(&inner)),
            };
            metrics = Some(evaluate(&eval_net, val_ds.clone(), cfg.imgsz, cfg.batch, cfg.workers, &inner)?);
        }
        let (m50, m5095) = metrics.as_ref().map(|m| (m.map50, m.map50_95)).unwrap_or((f64::NAN, f64::NAN));
        println!(
            "epoch {:>3}/{} box {:.3} cls {:.3} dfl {:.3} lr {:.2e} mAP50 {:.3} mAP50-95 {:.3} ({:.1}s)",
            epoch + 1, cfg.epochs, avg[0], avg[1], avg[2], lr, m50, m5095, t0.elapsed().as_secs_f32()
        );
        writeln!(log, "{},{},{},{},{},{},{}", epoch + 1, avg[0], avg[1], avg[2], lr, m50, m5095)?;

        let save_net = match &ema {
            Some(e) => yolo.with_net(e.net.clone()),
            None => yolo.clone(),
        };
        save_weights(&save_net, &last, &meta(epoch + 1))?;
        if metrics.is_some() && m5095 >= best_map {
            best_map = m5095;
            save_weights(&save_net, &best, &meta(epoch + 1))?;
        }
    }
    if !best.exists() {
        std::fs::copy(&last, &best)?;
        std::fs::copy(yolo_core::io::meta_path(&last), yolo_core::io::meta_path(&best))?;
    }
    Ok(TrainSummary { final_loss, best_map50_95: best_map, last_weights: last, best_weights: best })
}
