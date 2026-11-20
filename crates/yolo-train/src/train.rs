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
use yolo_core::io::{Meta, model_name, save_weights};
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
    /// Linear LR warmup over `max(warmup_iters, warmup_epochs * batches per epoch)` steps.
    pub warmup_iters: usize,
    pub warmup_epochs: f64,
    /// Turn mosaic off for the last N epochs (Ultralytics' `close_mosaic`).
    pub close_mosaic: usize,
    /// Weight decay on 1-D parameters (BatchNorm scales/shifts, biases) too; Ultralytics decays conv weights only.
    pub decay_1d: bool,
    pub workers: usize,
    pub seed: u64,
    pub weights: Option<PathBuf>,
    pub augment: bool,
    pub val_every: usize,
    pub ema: bool,
    /// RAM cache of resized images: `Some(true)` always, `Some(false)` never, `None` when they fit in 4 GB.
    pub cache: Option<bool>,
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
            warmup_epochs: 3.0,
            close_mosaic: 10,
            decay_1d: false,
            workers: 4,
            seed: 0,
            weights: None,
            augment: true,
            val_every: 1,
            ema: true,
            cache: None,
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

fn lr_at(cfg: &TrainConfig, epoch: usize, iter: usize, warmup_iters: usize) -> f64 {
    let t = epoch as f64 / cfg.epochs.max(1) as f64;
    let cos = (1.0 - (std::f64::consts::PI * t).cos()) / 2.0 * (cfg.lrf - 1.0) + 1.0;
    let warm = if iter < warmup_iters { (iter + 1) as f64 / warmup_iters as f64 } else { 1.0 };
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
    let (train_ds, val_ds) = (YoloDataset::open(&data.train, nc)?, YoloDataset::open(&data.val, nc)?);
    // a resized image takes about 3 * imgsz^2 * 3/4 bytes (most photos are not square)
    let cache_bytes = (train_ds.len() + val_ds.len()) as f64 * (cfg.imgsz * cfg.imgsz * 3) as f64 * 0.75;
    let cache = cfg.cache.unwrap_or(cache_bytes <= 4e9);
    if cache {
        println!("caching resized images in RAM (~{:.1} GB)", cache_bytes / 1e9);
    }
    let cached = |ds: YoloDataset| Arc::new(if cache { ds.with_ram_cache(cfg.imgsz) } else { ds });
    let (train_ds, val_ds) = (cached(train_ds), cached(val_ds));
    let mcfg = YoloConfig::parse(&cfg.model, nc)?;
    std::fs::create_dir_all(&cfg.out_dir)?;

    let device = Device::vulkan(Default::default()).autodiff();
    let inner = device.clone().inner();
    let mut yolo = Yolo::new(mcfg, &device);
    if let Some(w) = &cfg.weights {
        // tensors that do not fit (another class count) keep their initialisation, as in Ultralytics' transfer
        let (loaded, mismatched, fresh) = yolo_core::io::load_weights_transfer(&mut yolo, w)?;
        println!("weights {}: {loaded} tensors loaded, {} shape mismatches ({fresh} model tensors keep their initialisation)", w.display(), mismatched.len());
    }
    let clip = Some(GradientClippingConfig::Norm(10.0));
    // Mixed precision (YOLO_AMP): dynamic loss scaling like PyTorch's GradScaler (halve on overflow, double after
    // `growth_interval` clean steps). Overflowing tensors are left unchanged by the fused AdamW.
    let amp = yolo_core::blocks::amp_enabled();
    let env_f = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    // bf16 has f32's exponent range: no loss scaling (the scale stays 1 and is never adjusted).
    let bf16 = amp && yolo_core::blocks::amp_dtype() == burn::tensor::FloatDType::BF16;
    let scaled = amp && !bf16;
    let scaler = yolo_kernels::optim::LossScale::new(if scaled { env_f("YOLO_LOSS_SCALE", 65536.0) as f32 } else { 1.0 });
    let growth_interval = env_f("YOLO_LOSS_SCALE_GROWTH", 2000.0) as usize;
    let (mut clean_steps, mut overflow_steps) = (0usize, 0usize);
    let (decay_1d, close_mosaic, warmup_epochs) = (cfg.decay_1d, cfg.close_mosaic, cfg.warmup_epochs);
    // Reading the loss (and the AMP overflow count) back waits for the GPU; doing it every step cost ~10 ms of a
    // 60 ms step. During warmup it is still done every step, so the loss scale settles while overflows are common.
    let sync_every_steady = (env_f("YOLO_SYNC_EVERY", 16.0) as usize).max(1);
    let mut optim = if yolo_kernels::optim::fused_optimizer_enabled() {
        yolo_kernels::optim::FusedAdamW::default()
            .with_weight_decay(cfg.weight_decay as f32)
            .with_decay_1d(decay_1d)
            .with_loss_scale(scaler.clone())
            .init(clip)
    } else {
        AdamWConfig::new().with_weight_decay(cfg.weight_decay as f32).with_grad_clipping(clip).init()
    };
    let mut ema = cfg.ema.then(|| Ema::new(&yolo.net, &inner, 0.9999, 2000.0));
    if amp {
        // f16 conv weights in the model; the optimiser keeps the f32 masters
        yolo.net = yolo_core::blocks::amp_weights(yolo.net, true);
    }
    // an f32 inference copy of the live network (for evaluation/saving without EMA)
    let f32_net = |net: &yolo_core::model::Net| yolo_core::blocks::amp_weights(net.valid(), false);
    let lcfg = LossConfig::new(nc);

    let mut loader = Loader::new(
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
    let warmup_iters = cfg.warmup_iters.max((warmup_epochs * nb as f64).round() as usize);

    let meta = |epoch| Meta { model: model_name(&mcfg), num_classes: nc, names: data.names.clone(), imgsz: cfg.imgsz, epoch };
    let (last, best) = (cfg.out_dir.join("last.safetensors"), cfg.out_dir.join("best.safetensors"));
    let (mut best_map, mut final_loss, mut iter) = (-1.0f64, f32::NAN, 0usize);
    let mut log = std::fs::File::create(cfg.out_dir.join("results.csv"))?;
    use std::io::Write;
    writeln!(log, "epoch,box,cls,dfl,lr,map50,map50_95")?;

    for epoch in 0..cfg.epochs {
        if close_mosaic > 0 && cfg.augment && epoch == cfg.epochs.saturating_sub(close_mosaic) {
            loader.set_augment(Some(AugmentConfig { mosaic: 0.0, ..AugmentConfig::default() }));
            println!("mosaic off for the last {close_mosaic} epochs");
        }
        let t0 = Instant::now();
        let (mut sums, mut n) = ([0f32; 3], 0usize);
        // loss items summed on the device since the last readback, and how many steps they cover
        let (mut pending, mut pending_n): (Option<Tensor<1>>, usize) = (None, 0);
        let lr = lr_at(cfg, epoch, iter, warmup_iters);
        let timing = std::env::var_os("YOLO_TRAIN_TIMING").is_some();
        let mut tacc = [0f64; 6];
        let mut cacc = [0f64; 6];
        let thread_cpu_ms = || {
            let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            // SAFETY: valid pointer to a timespec; CLOCK_THREAD_CPUTIME_ID is always available on Linux.
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            ts.tv_sec as f64 * 1e3 + ts.tv_nsec as f64 * 1e-6
        };
        let (mut tmark, mut cmark) = (Instant::now(), thread_cpu_ms());
        let mut lap = |slot: usize, tacc: &mut [f64; 6], cacc: &mut [f64; 6]| {
            if timing {
                let (now, c) = (Instant::now(), thread_cpu_ms());
                tacc[slot] += (now - tmark).as_secs_f64() * 1e3;
                cacc[slot] += c - cmark;
                (tmark, cmark) = (now, c);
            }
        };
        for batch in loader.epoch(epoch as u64) {
            let batch = batch?;
            lap(0, &mut tacc, &mut cacc);
            let b = batch.labels.len();
            let lr_now = lr_at(cfg, epoch, iter, warmup_iters);
            let x = images_tensor(batch.images, b, batch.size, &device);
            let t = targets_from(&batch.labels, &device);
            lap(5, &mut tacc, &mut cacc);
            if iter == 0 {
                // One throwaway step with every launch discarded: its kernels then compile together, on all cores,
                // in the real step below. It works on clones and keeps nothing (its tensors hold garbage).
                yolo_kernels::compile_pass(&device, "train step", || {
                    let (mut y, mut o, mut e) = (yolo.clone(), optim.clone(), ema.clone());
                    let raw = y.forward(x.clone());
                    let (loss, _) = detection_loss(&lcfg, &raw, &y.strides, &t);
                    let loss = if scaled { loss.mul_scalar(scaler.scale()) } else { loss };
                    let grads = GradientsParams::from_grads(loss.backward(), &y.net);
                    y.net = o.step(lr_now, y.net, grads);
                    if let Some(e) = e.as_mut() {
                        e.update(&y.net);
                    }
                });
                // the pass's AMP overflow counter is garbage too
                drop(scaler.take_overflow());
            }
            let raw = yolo.forward(x);
            let (loss, items) = detection_loss(&lcfg, &raw, &yolo.strides, &t);
            lap(1, &mut tacc, &mut cacc);
            // Each readback waits for this step's forward pass, so it is done every `sync_every` steps (and at the
            // end of the epoch) on sums kept on the device.
            let cur = Tensor::cat(items.iter().map(|i| i.clone().detach()).collect(), 0);
            pending = Some(match pending.take() { Some(p) => p + cur, None => cur });
            pending_n += 1;
            n += 1;
            let last_of_epoch = n == nb;
            let sync_every = if iter < warmup_iters { 1 } else { sync_every_steady };
            if pending_n >= sync_every || last_of_epoch {
                let vals: Vec<f32> = pending.take().unwrap().into_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
                if !vals.iter().all(|v| v.is_finite()) {
                    anyhow::bail!("non-finite loss {vals:?} (sum of {pending_n} steps) at epoch {epoch} iter {iter}");
                }
                for k in 0..3 {
                    sums[k] += vals[k];
                }
                pending_n = 0;
            }
            if scaled && (pending_n == 0) {
                // the previous step's overflow count; it finished before this forward pass could (its weights)
                if let Some(f) = scaler.take_overflow() {
                    // the overflow count of the steps since the last readback (up to `sync_every`)
                    if f.into_scalar::<f32>() > 0.0 {
                        scaler.set_scale((scaler.scale() * 0.5).max(1.0));
                        (clean_steps, overflow_steps) = (0, overflow_steps + 1);
                    } else {
                        clean_steps += sync_every;
                        if clean_steps >= growth_interval {
                            scaler.set_scale((scaler.scale() * 2.0).min(16_777_216.0));
                            clean_steps = 0;
                        }
                    }
                }
            }
            lap(2, &mut tacc, &mut cacc);
            let loss = if scaled { loss.mul_scalar(scaler.scale()) } else { loss };
            let grads = GradientsParams::from_grads(loss.backward(), &yolo.net);
            yolo.net = optim.step(lr_now, yolo.net, grads);
            lap(3, &mut tacc, &mut cacc);
            if let Some(e) = ema.as_mut() {
                e.update(&yolo.net);
            }
            lap(4, &mut tacc, &mut cacc);
            iter += 1;
        }
        if timing {
            let k = n.max(1) as f64;
            eprintln!(
                "timing (ms/iter, host side): wait data {:.1}  upload {:.1}  forward+loss enqueue {:.1}  loss readback {:.1}  backward+optim enqueue {:.1}  ema {:.1}",
                tacc[0] / k, tacc[5] / k, tacc[1] / k, tacc[2] / k, tacc[3] / k, tacc[4] / k
            );
            eprintln!(
                "   main-thread CPU (ms/iter):  wait data {:.1}  upload {:.1}  forward+loss enqueue {:.1}  loss readback {:.1}  backward+optim enqueue {:.1}  ema {:.1}",
                cacc[0] / k, cacc[5] / k, cacc[1] / k, cacc[2] / k, cacc[3] / k, cacc[4] / k
            );
        }
        let avg: Vec<f32> = sums.iter().map(|s| s / n as f32).collect();
        final_loss = avg.iter().sum();

        let mut metrics = None;
        if cfg.val_every > 0 && ((epoch + 1) % cfg.val_every == 0 || epoch + 1 == cfg.epochs) {
            let eval_net = match &ema {
                Some(e) => yolo.with_net(e.net.clone()),
                None => yolo.with_net(f32_net(&yolo.net).to_device(&inner)),
            };
            metrics = Some(evaluate(&eval_net, val_ds.clone(), cfg.imgsz, cfg.batch, cfg.workers, &inner)?);
        }
        let (m50, m5095) = metrics.as_ref().map(|m| (m.map50, m.map50_95)).unwrap_or((f64::NAN, f64::NAN));
        let amp_note = if amp { format!(" [loss scale {}, {} overflow steps]", scaler.scale(), overflow_steps) } else { String::new() };
        println!(
            "epoch {:>3}/{} box {:.3} cls {:.3} dfl {:.3} lr {:.2e} mAP50 {:.3} mAP50-95 {:.3} ({:.1}s){amp_note}",
            epoch + 1, cfg.epochs, avg[0], avg[1], avg[2], lr, m50, m5095, t0.elapsed().as_secs_f32()
        );
        writeln!(log, "{},{},{},{},{},{},{}", epoch + 1, avg[0], avg[1], avg[2], lr, m50, m5095)?;

        let save_net = match &ema {
            Some(e) => yolo.with_net(e.net.clone()),
            None => yolo.with_net(f32_net(&yolo.net)),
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
