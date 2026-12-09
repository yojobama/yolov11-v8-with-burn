// SPDX-License-Identifier: AGPL-3.0-or-later
use anyhow::Result;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
use burn::prelude::*;
use burn::tensor::Distribution;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use yolo_core::io::{load_weights, read_meta};
use yolo_core::{Yolo, YoloConfig};
use yolo_data::{DataConfig, YoloDataset};
use yolo_train::eval::evaluate;
use yolo_train::train::{TrainConfig, train};

#[derive(Parser)]
#[command(name = "yolo-burn", version, about = "YOLOv8/YOLO11 on Burn (Vulkan)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show the GPU backend and run a small matmul smoke test.
    Doctor,
    /// Generate a small synthetic detection dataset (shapes) for smoke tests.
    Synth {
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        train: usize,
        #[arg(long, default_value_t = 16)]
        val: usize,
        #[arg(long, default_value_t = 128)]
        size: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Train a model.
    Train {
        /// v8n..v8x or v11n..v11x
        #[arg(long)]
        model: String,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value_t = 100)]
        epochs: usize,
        #[arg(long, default_value_t = 16)]
        batch: usize,
        #[arg(long, default_value_t = 640)]
        imgsz: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, default_value = "runs/train")]
        out: PathBuf,
        /// Start from these weights (SafeTensors made by this tool or convert_weights.py).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Data-loader threads (default: a third of the CPU threads, 2 to 4)
        #[arg(long, default_value_t = default_workers())]
        workers: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Disable mosaic/affine/flip/HSV augmentation.
        #[arg(long)]
        no_augment: bool,
        #[arg(long)]
        no_ema: bool,
        /// LR warmup: the longer of this many steps and `--warmup-epochs` epochs.
        #[arg(long, default_value_t = 100)]
        warmup_iters: usize,
        #[arg(long, default_value_t = 3.0)]
        warmup_epochs: f64,
        /// Turn mosaic augmentation off for the last N epochs.
        #[arg(long, default_value_t = 10)]
        close_mosaic: usize,
        /// Validate every N epochs (0 = only never).
        #[arg(long, default_value_t = 1)]
        val_every: usize,
        /// Keep decoded, resized images in RAM after their first use: `auto` does so when they fit in 4 GB.
        #[arg(long, default_value = "auto", value_parser = ["auto", "ram", "none"])]
        cache: String,
        /// Ignore autotune results stored by earlier runs and tune every kernel again (1-2 min at start-up; about
        /// 1 ms per step faster afterwards). By default stored results are reused and only new shapes are tuned.
        #[arg(long)]
        fresh_autotune: bool,
    },
    /// Convert an Ultralytics .pt checkpoint to this tool's SafeTensors (runs scripts/convert_weights.py).
    ConvertWeights {
        pt: PathBuf,
        out: PathBuf,
        /// Python with torch + ultralytics + safetensors installed
        #[arg(long, default_value = "python3")]
        python: String,
        #[arg(long, default_value = "scripts/convert_weights.py")]
        script: PathBuf,
    },
    /// Measure forward (and optionally train-step) throughput with random data.
    Bench {
        #[arg(long, default_value = "v8n")]
        model: String,
        #[arg(long, default_value_t = 640)]
        imgsz: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        /// Timed steps (after warm-up). Shorter runs read a few ms high or low depending on GPU clock ramp-up.
        #[arg(long, default_value_t = 100)]
        iters: usize,
        #[arg(long, default_value_t = 80)]
        classes: usize,
        /// Also time a full training step (loss + backward + AdamW)
        #[arg(long)]
        train: bool,
        /// Run with f16 as the default float type (forward timing only; training in f16 produces NaN)
        #[arg(long)]
        f16: bool,
    },
    /// Export weights to ONNX at a chosen opset.
    Export {
        #[arg(long)]
        weights: PathBuf,
        /// Output file (default: next to the weights, with the opset in the name)
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "onnx")]
        format: String,
        /// ONNX opset, 11..=24
        #[arg(long, default_value_t = 17)]
        opset: i64,
        #[arg(long)]
        imgsz: Option<usize>,
        /// Make the batch axis dynamic (otherwise fixed to --batch)
        #[arg(long)]
        dynamic: bool,
        #[arg(long, default_value_t = 1)]
        batch: usize,
    },
    /// Run detection on an image or a directory of images.
    Predict {
        #[arg(long)]
        weights: PathBuf,
        /// Image file or directory
        #[arg(long)]
        source: PathBuf,
        #[arg(long, default_value = "runs/predict")]
        out: PathBuf,
        #[arg(long)]
        imgsz: Option<usize>,
        #[arg(long, default_value_t = 0.25)]
        conf: f32,
        #[arg(long, default_value_t = 0.7)]
        iou: f32,
        #[arg(long, default_value_t = 300)]
        max_det: usize,
        /// Run in f16 (about 1.8x faster forward; mAP checked against f32 in the README)
        #[arg(long)]
        half: bool,
    },
    /// Compute mAP on the validation split.
    Val {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        imgsz: Option<usize>,
        #[arg(long, default_value_t = 16)]
        batch: usize,
        /// Data-loader threads (default: a third of the CPU threads, 2 to 4)
        #[arg(long, default_value_t = default_workers())]
        workers: usize,
        /// Run in f16 (about 1.8x faster forward; mAP checked against f32 in the README)
        #[arg(long)]
        half: bool,
    },
}

/// One augmenting worker produces ~55 images/s at 640 px, so 4 can starve a fast GPU step.
/// A third of the CPU threads, 2 to 4: the loader shares the CPU with CubeCL's submission threads, and more workers
/// slowed training down (6-core CPU: 8 workers 4.1 s/epoch, 4 workers 3.8 s).
fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get() / 3).clamp(2, 4)
}

fn main() -> Result<()> {
    // RUST_LOG=<target>=debug shows library logs (e.g. cubecl_wgpu device capabilities)
    env_logger::init();
    let cli = Cli::parse();
    yolo_kernels::configure_cubecl(matches!(cli.cmd, Cmd::Train { fresh_autotune: true, .. }));
    // YOLO_NO_FUSED=1 falls back to Burn's stock BatchNorm + SiLU in training (for A/B comparison).
    if std::env::var_os("YOLO_NO_FUSED").is_some() {
        yolo_core::blocks::set_fused_bn(false);
    }
    // YOLO_CAT_INFER=0: inference C2f blocks copy their concatenation parts as before
    if std::env::var("YOLO_CAT_INFER").is_ok_and(|v| v == "0") {
        yolo_core::blocks::set_cat_infer(false);
    }
    // YOLO_AMP=1: mixed-precision training (f16 activations and convolutions, f32 statistics/loss/optimiser).
    if std::env::var_os("YOLO_AMP").is_some_and(|v| v != "0") {
        anyhow::ensure!(yolo_kernels::optim::fused_optimizer_enabled(), "YOLO_AMP needs the fused kernels (unset YOLO_NO_FUSED)");
        yolo_core::blocks::set_amp(true);
    }
    // YOLO_FP8=1 with YOLO_AMP=1 when training (or `bench --train`): e4m3 activations (see `yolo_core::blocks::set_fp8_train`); without
    // training it selects fp8 inference (`yolo_core::blocks::fp8_inference`)
    if matches!(cli.cmd, Cmd::Train { .. } | Cmd::Bench { train: true, .. }) && yolo_core::blocks::fp8_inference() {
        anyhow::ensure!(yolo_core::blocks::amp_enabled(), "fp8 training (YOLO_FP8=1) needs YOLO_AMP=1");
        yolo_core::blocks::set_fp8_train(true);
    }
    match cli.cmd {
        Cmd::Doctor => doctor(),
        Cmd::Synth { out, train, val, size, seed } => {
            yolo_data::synth::generate(&out, train, val, size, seed)?;
            println!("wrote synthetic dataset to {}", out.join("data.yaml").display());
            Ok(())
        }
        Cmd::Train { model, data, epochs, batch, imgsz, lr, out, weights, workers, seed, no_augment, no_ema, warmup_iters, warmup_epochs, close_mosaic, val_every, cache, fresh_autotune: _ } => {
            let cache = match cache.as_str() { "ram" => Some(true), "none" => Some(false), _ => None };
            let cfg = TrainConfig {
                model, data, out_dir: out, epochs, batch, imgsz, lr0: lr, workers, seed, weights,
                augment: !no_augment, ema: !no_ema, warmup_iters, warmup_epochs, close_mosaic, val_every, cache, ..Default::default()
            };
            let s = train(&cfg)?;
            println!("done: final loss {:.4}, best mAP50-95 {:.4}, weights {}", s.final_loss, s.best_map50_95, s.best_weights.display());
            Ok(())
        }
        Cmd::ConvertWeights { pt, out, python, script } => {
            let status = std::process::Command::new(&python).arg(&script).arg(&pt).arg(&out).status()?;
            anyhow::ensure!(status.success(), "{python} {} failed", script.display());
            Ok(())
        }
        Cmd::Bench { model, imgsz, batch, iters, classes, train, f16 } => bench(&model, imgsz, batch, iters, classes, train, f16),
        Cmd::Export { weights, out, format, opset, imgsz, dynamic, batch } => {
            anyhow::ensure!(format == "onnx", "only --format onnx is supported");
            let meta = read_meta(&weights)?;
            let device = gpu_device();
            let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
            load_weights(&mut yolo, &weights)?;
            let opts = yolo_export::ExportOptions { imgsz: imgsz.unwrap_or(meta.imgsz), opset, dynamic_batch: dynamic, batch };
            let bytes = yolo_export::export_onnx(&yolo, &opts)?;
            let out = out.unwrap_or_else(|| weights.with_extension(format!("opset{opset}.onnx")));
            std::fs::write(&out, &bytes)?;
            println!("wrote {} ({} bytes, opset {opset}, {}x{}, {} batch)", out.display(), bytes.len(), opts.imgsz, opts.imgsz, if dynamic { "dynamic".to_string() } else { batch.to_string() });
            Ok(())
        }
        Cmd::Predict { weights, source, out, imgsz, conf, iou, max_det, half } => predict(weights, source, out, imgsz, conf, iou, max_det, fp8_implies_half(half)),
        Cmd::Val { weights, data, imgsz, batch, workers, half } => {
            let half = fp8_implies_half(half);
            let meta = read_meta(&weights)?;
            let dc = DataConfig::load(&data)?;
            anyhow::ensure!(dc.names.len() == meta.num_classes, "dataset has {} classes, weights have {}", dc.names.len(), meta.num_classes);
            let device = inference_device(half)?;
            let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
            load_weights(&mut yolo, &weights)?;
            if half {
                to_half(&mut yolo);
            }
            let ds = Arc::new(YoloDataset::open(&dc.val, meta.num_classes)?);
            let t0 = std::time::Instant::now();
            let m = evaluate(&yolo, ds, imgsz.unwrap_or(meta.imgsz), batch, workers, &device)?;
            eprintln!("val took {:.2}s", t0.elapsed().as_secs_f64());
            println!("precision {:.4} recall {:.4} mAP50 {:.4} mAP50-95 {:.4}", m.precision, m.recall, m.map50, m.map50_95);
            for (c, a50, a) in &m.per_class {
                println!("  {:<12} AP50 {:.4} AP50-95 {:.4}", dc.names.get(*c).map(String::as_str).unwrap_or("?"), a50, a);
            }
            Ok(())
        }
    }
}

fn doctor() -> Result<()> {
    let device = gpu_device();
    println!("device: {device:?}");
    let a = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let b = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let sum: f32 = a.matmul(b).sum().into_scalar();
    println!("matmul ok, checksum = {sum}");
    Ok(())
}

/// Casts every float parameter and BatchNorm running statistic (loaded as f32) to f16 for `--half`.
fn to_half(yolo: &mut Yolo) {
    use burn::module::{Module, ModuleMapper, Param};
    struct Half;
    impl ModuleMapper for Half {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            param.map(|t| t.cast(burn::tensor::FloatDType::F16))
        }
    }
    yolo.net = yolo.net.clone().map(&mut Half);
}

/// fp8 inference (`YOLO_FP8=1`) runs on an f16 device: its attention block and first layer re-enter the plain f16 path,
/// which needs f16 weights (on an f32 device YOLO11's C2PSA panicked with a conv2d dtype mismatch).
fn fp8_implies_half(half: bool) -> bool {
    if !half && yolo_core::blocks::fp8_inference() {
        eprintln!("fp8 inference: f16 device enabled automatically");
        return true;
    }
    half
}

/// The Vulkan device, with f16 as the default float type when `half` (must happen before any tensor exists).
fn inference_device(half: bool) -> Result<Device> {
    let mut device = gpu_device();
    if half {
        device.configure(burn::tensor::FloatDType::F16).map_err(|e| anyhow::anyhow!("f16 not available: {e:?}"))?;
    }
    Ok(device)
}

#[allow(clippy::too_many_arguments)]
fn predict(weights: PathBuf, source: PathBuf, out: PathBuf, imgsz: Option<usize>, conf: f32, iou: f32, max_det: usize, half: bool) -> Result<()> {
    use yolo_eval::nms::NmsParams;
    use yolo_train::predict::{draw, predict_image};
    let meta = read_meta(&weights)?;
    let device = inference_device(half)?;
    let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
    load_weights(&mut yolo, &weights)?;
    if half {
        to_half(&mut yolo);
    }
    let files: Vec<PathBuf> = if source.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&source)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(), Some("jpg" | "jpeg" | "png")))
            .collect();
        v.sort();
        v
    } else {
        vec![source]
    };
    std::fs::create_dir_all(&out)?;
    let p = NmsParams { conf_thres: conf, iou_thres: iou, max_det, ..Default::default() };
    let mut json = Vec::new();
    for f in &files {
        let (mut img, dets) = predict_image(&yolo, f, imgsz.unwrap_or(meta.imgsz), &p, &device)?;
        let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
        let mut txt = String::new();
        let mut items = Vec::new();
        for d in &dets {
            let name = meta.names.get(d.cls).cloned().unwrap_or_default();
            txt.push_str(&format!("{} {:.4} {:.1} {:.1} {:.1} {:.1}\n", d.cls, d.conf, d.x1, d.y1, d.x2, d.y2));
            items.push(serde_json::json!({"class": d.cls, "name": name, "conf": d.conf, "box_xyxy": [d.x1, d.y1, d.x2, d.y2]}));
        }
        std::fs::write(out.join(format!("{stem}.txt")), txt)?;
        draw(&mut img, &dets);
        img.save(out.join(format!("{stem}.png")))?;
        println!("{}: {} detections", f.display(), dets.len());
        json.push(serde_json::json!({"image": f.display().to_string(), "detections": items}));
    }
    std::fs::write(out.join("predictions.json"), serde_json::to_string_pretty(&json)?)?;
    Ok(())
}

fn bench(model: &str, imgsz: usize, batch: usize, iters: usize, classes: usize, train: bool, f16: bool) -> Result<()> {
    use std::time::Instant;
    use yolo_train::loss::{LossConfig, detection_loss};
    use yolo_train::train::targets_from;
    let cfg = YoloConfig::parse(model, classes)?;
    let rate = |label: &str, secs: f64| println!("{label}: {:.1} ms/iter, {:.1} img/s", secs * 1e3 / iters as f64, (iters * batch) as f64 / secs);

    // inference
    let f16 = if train { f16 } else { fp8_implies_half(f16) };
    let mut device = gpu_device();
    if f16 {
        device.configure(burn::tensor::FloatDType::F16).map_err(|e| anyhow::anyhow!("f16 not available: {e:?}"))?;
    }
    let yolo = Yolo::new(cfg, &device);
    let x = Tensor::<4>::random([batch, 3, imgsz, imgsz], Distribution::Default, &device);
    let run = |x: Tensor<4>| -> f32 { yolo.forward(x).scores.sum().into_scalar() };
    yolo_kernels::compile_pass(&device, "forward", || {
        let _ = yolo.forward(x.clone()).scores.sum();
    });
    // YOLO_WARMUP=n: warm-up iterations before the timed window (default 3). The GPU clock ramps with load,
    // so a longer warm-up makes the first timed iteration comparable to the later ones.
    let warmup: usize = std::env::var("YOLO_WARMUP").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    for _ in 0..warmup {
        run(x.clone());
    }
    // Diagnostics: YOLO_BENCH_CHUNK=n reports the mean of each n-iteration chunk (clock-ramp curves);
    // YOLO_BENCH_NOSYNC=1 reads back only at the end, so the loop measures enqueue + GPU time without a
    // per-iteration sync stall (the intermediate results are dropped, their memory recycled by the pool).
    let chunk: usize = std::env::var("YOLO_BENCH_CHUNK").ok().and_then(|s| s.parse().ok()).filter(|&c| c > 0).unwrap_or(0);
    let nosync = std::env::var_os("YOLO_BENCH_NOSYNC").is_some_and(|v| v != "0");
    // YOLO_BENCH_GRAPH=1: the forward pass is captured once and replayed (cubecl's software graph: pipeline lookups,
    // bind groups and uniforms are resolved at capture, replay only re-encodes), to measure the host launch overhead
    // it removes; with the per-iteration sync (the default) or without (YOLO_BENCH_NOSYNC=1).
    if std::env::var_os("YOLO_BENCH_GRAPH").is_some_and(|v| v != "0") {
        let no_sum = std::env::var_os("YOLO_BENCH_GRAPH_NOSUM").is_some();
        let mut g = burn::tensor::capture(&device, || { let s = yolo.forward(x.clone()).scores; if no_sum { s.reshape([1, 1, -1]).slice([0..1, 0..1, 0..1]) } else { s.sum().reshape([1, 1, 1]) } });
        println!("graph: hardware replay = {} ({:?})", g.is_hardware(), g.capture_error());
        for _ in 0..warmup {
            let _ = unsafe { g.replay() }.clone().into_data();
        }
        let t = Instant::now();
        if nosync {
            for _ in 0..iters {
                let _ = unsafe { g.replay() };
            }
            let _ = g.output().clone().into_data();
        } else {
            for _ in 0..iters {
                let _ = unsafe { g.replay() }.clone().into_data();
            }
        }
        rate(&format!("{model} forward-graph  b{batch} {imgsz}px"), t.elapsed().as_secs_f64());
    }
    let t = Instant::now();
    if nosync {
        let mut last: Option<Tensor<1>> = None;
        for _ in 0..iters {
            last = Some(yolo.forward(x.clone()).scores.sum());
        }
        // host time to enqueue everything (the GPU may still be running): an upper bound of what graph replay can save
        println!("  nosync enqueue only: {:.2} ms/iter", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
        let _ = last.unwrap().into_scalar::<f32>();
    } else if chunk > 0 {
        let mut t0 = Instant::now();
        for i in 0..iters {
            run(x.clone());
            if (i + 1) % chunk == 0 || i + 1 == iters {
                let dt = t0.elapsed().as_secs_f64();
                println!("  iters {}-{}: {:.2} ms/iter", i + 1 - chunk.min(i + 1), i + 1, dt * 1e3 / chunk.min(i + 1) as f64);
                t0 = Instant::now();
            }
        }
    } else {
        for _ in 0..iters {
            run(x.clone());
        }
    }
    rate(&format!("{model} forward  b{batch} {imgsz}px"), t.elapsed().as_secs_f64());

    // YOLO_BENCH_DETECT=1: the `val` / `predict` inner loop without the data loader (forward + decode + readback + NMS at a
    // confidence of 0.9, so NMS is cheap), batch by batch (sequential) or with up to 3 batches in flight (pipelined, what
    // `evaluate` does). Also checks that both give the same detections (confidence 0 on 3 batches).
    if std::env::var_os("YOLO_BENCH_DETECT").is_some_and(|v| v != "0") {
        use yolo_eval::nms::NmsParams;
        use yolo_train::eval::{detect, detect_start};
        let check = NmsParams { conf_thres: 0.0, max_det: 100, ..Default::default() };
        let seq: Vec<_> = (0..3).map(|_| detect(&yolo, x.clone(), &check)).collect();
        let pipe: Vec<_> = (0..3).map(|_| detect_start(&yolo, x.clone(), &check)).collect::<Vec<_>>().into_iter().map(|d| d.finish()).collect();
        println!("detect check: sequential and pipelined detections {} ({} boxes)", if format!("{seq:?}") == format!("{pipe:?}") { "identical" } else { "DIFFER" }, seq.iter().flatten().map(Vec::len).sum::<usize>());
        let p = NmsParams { conf_thres: 0.9, ..Default::default() };
        let n = iters.min(300);
        for pipelined in [false, true, false, true] {
            let t = Instant::now();
            if pipelined {
                let mut q = std::collections::VecDeque::new();
                for _ in 0..n {
                    q.push_back(detect_start(&yolo, x.clone(), &p));
                    while q.len() > 3 {
                        let _ = q.pop_front().unwrap().finish();
                    }
                }
                for d in q {
                    let _ = d.finish();
                }
            } else {
                for _ in 0..n {
                    let _ = detect(&yolo, x.clone(), &p);
                }
            }
            println!("detect loop {}: {:.2} ms/batch", if pipelined { "pipelined" } else { "sequential" }, t.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
    }

    if train {
        let device = gpu_device().autodiff();
        let mut yolo = Yolo::new(cfg, &device);
        if yolo_core::blocks::amp_enabled() {
            // f16 conv weights; the optimiser keeps the f32 masters
            yolo.net = yolo_core::blocks::amp_weights(yolo.net, true);
        }
        // mixed precision: a fixed loss scale (training uses a dynamic one)
        let scale = if yolo_core::blocks::amp_enabled() { 1024.0 } else { 1.0 };
        let loss_scale = yolo_kernels::optim::LossScale::new(scale);
        let mut optim = if yolo_kernels::optim::fused_optimizer_enabled() {
            yolo_kernels::optim::FusedAdamW::default().with_loss_scale(loss_scale.clone()).init(None)
        } else {
            burn::optim::AdamWConfig::new().init()
        };
        let lcfg = LossConfig::new(classes);
        let labels: Vec<Vec<yolo_data::Label>> = (0..batch)
            .map(|i| (0..4).map(|k| {
                let o = (8 + 20 * k + i) as f32 % (imgsz as f32 * 0.5);
                yolo_data::Label { cls: k % classes, x1: o, y1: o, x2: o + imgsz as f32 * 0.3, y2: o + imgsz as f32 * 0.25 }
            }).collect())
            .collect();
        let step = |yolo: &mut Yolo, optim: &mut burn::optim::ModuleOptimizer| -> Tensor<1> {
            let x = Tensor::<4>::random([batch, 3, imgsz, imgsz], Distribution::Default, &device);
            let t = targets_from(&labels, &device);
            let raw = yolo.forward(x);
            let (loss, _) = detection_loss(&lcfg, &raw, &yolo.strides, &t);
            let v = loss.clone().detach();
            let loss = if scale != 1.0 { loss.mul_scalar(scale) } else { loss };
            let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &yolo.net);
            yolo.net = optim.step(1e-4, yolo.net.clone(), grads);
            v
        };
        // YOLO_BENCH_SYNC_EVERY=n: read the loss back every n steps (default 1, i.e. a full sync per step)
        let sync_every: usize = std::env::var("YOLO_BENCH_SYNC_EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
        let mut pending = Vec::new();
        let mut step = |yolo: &mut Yolo, optim: &mut burn::optim::ModuleOptimizer| -> f32 {
            pending.push(step(yolo, optim));
            if pending.len() >= sync_every {
                pending.drain(..).map(|v| v.into_scalar::<f32>()).sum()
            } else {
                0.0
            }
        };
        println!("compiling training kernels (first step is slow)...");
        let t0 = Instant::now();
        yolo_kernels::compile_pass(&device, "train step", || {
            let (mut y, mut o) = (yolo.clone(), optim.clone());
            let x = Tensor::<4>::random([batch, 3, imgsz, imgsz], Distribution::Default, &device);
            let t = targets_from(&labels, &device);
            let raw = y.forward(x);
            let (loss, _) = detection_loss(&lcfg, &raw, &y.strides, &t);
            let loss = if scale != 1.0 { loss.mul_scalar(scale) } else { loss };
            let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &y.net);
            y.net = o.step(1e-4, y.net.clone(), grads);
        });
        // the pass's overflow counter is garbage (its launches did not run)
        drop(loss_scale.take_overflow());
        step(&mut yolo, &mut optim);
        println!("first step: {:.1}s", t0.elapsed().as_secs_f64());
        for _ in 0..2 {
            step(&mut yolo, &mut optim);
        }
        let t = Instant::now();
        for i in 0..iters {
            let v = step(&mut yolo, &mut optim);
            if i + 1 == iters && sync_every > 1 {
                let _ = v + Tensor::<1>::zeros([1], &device).into_scalar::<f32>();
            }
        }
        rate(&format!("{model} train    b{batch} {imgsz}px"), t.elapsed().as_secs_f64());

        // Optional breakdown: each phase is forced to finish (scalar readback) so its time is isolated.
        if std::env::var_os("YOLO_PHASES").is_some() {
            let mut acc = [0f64; 4];
            let n = iters.min(10);
            let sync = || {
                // a readback of a fresh tensor queues behind everything already submitted
                let _ = Tensor::<1>::zeros([1], &device).into_scalar::<f32>();
            };
            for _ in 0..n {
                let x = Tensor::<4>::random([batch, 3, imgsz, imgsz], Distribution::Default, &device);
                let tg = targets_from(&labels, &device);
                let _ = x.clone().sum().into_scalar::<f32>();
                let t0 = Instant::now();
                let raw = yolo.forward(x);
                let _ = raw.scores.clone().detach().sum().into_scalar::<f32>();
                let t1 = Instant::now();
                let (loss, _) = detection_loss(&lcfg, &raw, &yolo.strides, &tg);
                let _ = loss.clone().detach().into_scalar::<f32>();
                let loss = if scale != 1.0 { loss.mul_scalar(scale) } else { loss };
                let t2 = Instant::now();
                let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &yolo.net);
                sync();
                let t3 = Instant::now();
                yolo.net = optim.step(1e-4, yolo.net.clone(), grads);
                sync();
                let t4 = Instant::now();
                for (a, d) in acc.iter_mut().zip([t1 - t0, t2 - t1, t3 - t2, t4 - t3]) {
                    *a += d.as_secs_f64() * 1e3 / n as f64;
                }
            }
            println!("phases (ms, each forced to finish): forward {:.1}  loss {:.1}  backward {:.1}  optimiser {:.1}", acc[0], acc[1], acc[2], acc[3]);
        }
    }
    Ok(())
}

/// The GPU device: Vulkan by default; `YOLO_BACKEND=rocm` selects the HIP/ROCm runtime (needs `--features rocm`).
fn gpu_device() -> Device {
    match std::env::var("YOLO_BACKEND").as_deref() {
        #[cfg(feature = "rocm")]
        Ok("rocm") => Device::rocm(0usize),
        #[cfg(not(feature = "rocm"))]
        Ok("rocm") => panic!("YOLO_BACKEND=rocm needs a build with --features rocm"),
        _ => Device::vulkan(Default::default()),
    }
}
