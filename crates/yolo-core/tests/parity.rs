// SPDX-License-Identifier: AGPL-3.0-or-later
//! Forward parity against Ultralytics. Needs reference dirs made by scripts/make_reference.py:
//!   YOLO_REF_DIR=<dir containing ref_yolov8n/, ref_yolo11n/, ...> cargo test -p yolo-core --test parity -- --nocapture
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use safetensors::SafeTensors;
use std::path::PathBuf;
use yolo_core::{YoloConfig, decode::decode, Yolo};

fn read(st: &SafeTensors, name: &str) -> (Vec<usize>, Vec<f32>) {
    let t = st.tensor(name).unwrap();
    let v = t.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (t.shape().to_vec(), v)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn run(model: &str, cfg_name: &str) {
    let Ok(root) = std::env::var("YOLO_REF_DIR") else {
        eprintln!("YOLO_REF_DIR not set; skipping {model}");
        return;
    };
    let dir = PathBuf::from(root).join(format!("ref_{model}"));
    let device = Device::vulkan(Default::default());
    let cfg = YoloConfig::parse(cfg_name, 80).unwrap();
    let mut yolo = Yolo::new(cfg, &device);
    let mut store = SafetensorsStore::from_file(dir.join("weights.safetensors")).skip_enum_variants(true);
    let res = yolo.net.load_from(&mut store).expect("load weights");
    assert!(res.errors.is_empty(), "load errors: {:?}", res.errors);
    assert!(res.missing.is_empty(), "missing: {:?}", res.missing);

    let bytes = std::fs::read(dir.join("ref.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (ishape, input) = read(&st, "input");
    let x = Tensor::<4>::from_data(TensorData::new(input, [ishape[0], ishape[1], ishape[2], ishape[3]]), &device);
    let raw = yolo.forward(x);
    let strides = yolo.strides;
    let dec = decode(&raw, &strides, cfg.reg_max);

    let got = |t: Tensor<3>| t.into_data().try_to_vec::<f32>().unwrap();
    let d_box = max_diff(&got(raw.boxes.clone()), &read(&st, "boxes").1);
    let d_sc = max_diff(&got(raw.scores.clone()), &read(&st, "scores").1);
    let ref_dec = read(&st, "decoded").1;
    let d_dec = max_diff(&got(dec), &ref_dec);
    // decoded boxes are in input pixels, so compare relative to the output magnitude
    let dec_scale = ref_dec.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
    println!("{model}: max|Δ| boxes={d_box:e} scores={d_sc:e} decoded={d_dec:e}");
    assert!(d_box < 1e-3 && d_sc < 1e-3, "raw outputs diverge");
    assert!(d_dec < 2e-4 * dec_scale, "decoded output diverges (scale {dec_scale})");
}

macro_rules! parity {
    ($($test:ident: $model:literal, $cfg:literal;)*) => {$(
        #[test]
        fn $test() {
            run($model, $cfg);
        }
    )*};
}

parity! {
    v8n_matches_ultralytics: "yolov8n", "v8n";
    v8s_matches_ultralytics: "yolov8s", "v8s";
    v8m_matches_ultralytics: "yolov8m", "v8m";
    v8l_matches_ultralytics: "yolov8l", "v8l";
    v11n_matches_ultralytics: "yolo11n", "v11n";
    v11s_matches_ultralytics: "yolo11s", "v11s";
    v11m_matches_ultralytics: "yolo11m", "v11m";
    v11l_matches_ultralytics: "yolo11l", "v11l";
}
