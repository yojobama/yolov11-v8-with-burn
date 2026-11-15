// SPDX-License-Identifier: AGPL-3.0-or-later
use anyhow::Result;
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
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Disable mosaic/affine/flip/HSV augmentation.
        #[arg(long)]
        no_augment: bool,
        #[arg(long)]
        no_ema: bool,
        #[arg(long, default_value_t = 100)]
        warmup_iters: usize,
        /// Validate every N epochs (0 = only never).
        #[arg(long, default_value_t = 1)]
        val_every: usize,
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
        #[arg(long, default_value_t = 4)]
        workers: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Doctor => doctor(),
        Cmd::Synth { out, train, val, size, seed } => {
            yolo_data::synth::generate(&out, train, val, size, seed)?;
            println!("wrote synthetic dataset to {}", out.join("data.yaml").display());
            Ok(())
        }
        Cmd::Train { model, data, epochs, batch, imgsz, lr, out, weights, workers, seed, no_augment, no_ema, warmup_iters, val_every } => {
            let cfg = TrainConfig {
                model, data, out_dir: out, epochs, batch, imgsz, lr0: lr, workers, seed, weights,
                augment: !no_augment, ema: !no_ema, warmup_iters, val_every, ..Default::default()
            };
            let s = train(&cfg)?;
            println!("done: final loss {:.4}, best mAP50-95 {:.4}, weights {}", s.final_loss, s.best_map50_95, s.best_weights.display());
            Ok(())
        }
        Cmd::Export { weights, out, format, opset, imgsz, dynamic, batch } => {
            anyhow::ensure!(format == "onnx", "only --format onnx is supported");
            let meta = read_meta(&weights)?;
            let device = Device::vulkan(Default::default());
            let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
            load_weights(&mut yolo, &weights)?;
            let opts = yolo_export::ExportOptions { imgsz: imgsz.unwrap_or(meta.imgsz), opset, dynamic_batch: dynamic, batch };
            let bytes = yolo_export::export_onnx(&yolo, &opts)?;
            let out = out.unwrap_or_else(|| weights.with_extension(format!("opset{opset}.onnx")));
            std::fs::write(&out, &bytes)?;
            println!("wrote {} ({} bytes, opset {opset}, {}x{}, {} batch)", out.display(), bytes.len(), opts.imgsz, opts.imgsz, if dynamic { "dynamic".to_string() } else { batch.to_string() });
            Ok(())
        }
        Cmd::Predict { weights, source, out, imgsz, conf, iou, max_det } => predict(weights, source, out, imgsz, conf, iou, max_det),
        Cmd::Val { weights, data, imgsz, batch, workers } => {
            let meta = read_meta(&weights)?;
            let dc = DataConfig::load(&data)?;
            anyhow::ensure!(dc.names.len() == meta.num_classes, "dataset has {} classes, weights have {}", dc.names.len(), meta.num_classes);
            let device = Device::vulkan(Default::default());
            let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
            load_weights(&mut yolo, &weights)?;
            let ds = Arc::new(YoloDataset::open(&dc.val, meta.num_classes)?);
            let m = evaluate(&yolo, ds, imgsz.unwrap_or(meta.imgsz), batch, workers, &device)?;
            println!("precision {:.4} recall {:.4} mAP50 {:.4} mAP50-95 {:.4}", m.precision, m.recall, m.map50, m.map50_95);
            for (c, a50, a) in &m.per_class {
                println!("  {:<12} AP50 {:.4} AP50-95 {:.4}", dc.names.get(*c).map(String::as_str).unwrap_or("?"), a50, a);
            }
            Ok(())
        }
    }
}

fn doctor() -> Result<()> {
    let device = Device::vulkan(Default::default());
    println!("device: {device:?}");
    let a = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let b = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let sum: f32 = a.matmul(b).sum().into_scalar();
    println!("matmul ok, checksum = {sum}");
    Ok(())
}

fn predict(weights: PathBuf, source: PathBuf, out: PathBuf, imgsz: Option<usize>, conf: f32, iou: f32, max_det: usize) -> Result<()> {
    use yolo_eval::nms::NmsParams;
    use yolo_train::predict::{draw, predict_image};
    let meta = read_meta(&weights)?;
    let device = Device::vulkan(Default::default());
    let mut yolo = Yolo::new(YoloConfig::parse(&meta.model, meta.num_classes)?, &device);
    load_weights(&mut yolo, &weights)?;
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
