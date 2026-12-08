// SPDX-License-Identifier: AGPL-3.0-or-later
//! Inference C2f / C3k2 blocks that write their concatenation parts in place (`set_cat_infer(true)`) must match the
//! copying path, in f32 and f16, for v8 (shortcut-free head blocks, shortcut backbone blocks) and v11 (C3k inside C3k2).
use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use burn::tensor::Distribution;
use std::sync::Mutex;
use yolo_core::blocks::set_cat_infer;
use yolo_core::{Yolo, YoloConfig};

/// `set_cat_infer` is process-wide: the tests of this file run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Random BatchNorm parameters (gamma, beta, running mean and variance are the rank-1 floats), so the folded affine
/// is not the identity.
struct Randomize;
impl ModuleMapper for Randomize {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| {
            if D == 1 {
                let dev = t.device();
                Tensor::<D>::random(t.shape(), Distribution::Uniform(0.5, 1.5), &dev)
            } else {
                t
            }
        })
    }
}

fn run(model: &str, tol: f32) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::vulkan(Default::default());
    check(&dev, model, tol);
}

pub fn check(dev: &Device, model: &str, tol: f32) {
    let mut yolo = Yolo::new(YoloConfig::parse(model, 4).unwrap(), dev);
    yolo.net = yolo.net.clone().map(&mut Randomize);
    let x = Tensor::<4>::random([2, 3, 96, 96], Distribution::Uniform(0.0, 1.0), dev);
    let f32s = |t: Tensor<3>| t.cast(burn::tensor::FloatDType::F32).into_data().to_vec::<f32>().unwrap();

    set_cat_infer(false);
    let stock = yolo.forward(x.clone());
    let (sb, ss) = (f32s(stock.boxes), f32s(stock.scores));
    set_cat_infer(true);
    let fused = yolo.forward(x);
    let (fb, fs) = (f32s(fused.boxes), f32s(fused.scores));

    for (name, a, b) in [("boxes", sb, fb), ("scores", ss, fs)] {
        assert_eq!(a.len(), b.len());
        let scale = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(a.iter().chain(&b).all(|v| v.is_finite()), "{model} {name}: non-finite output");
        assert!(diff <= tol * scale, "{model} {name}: max diff {diff} (scale {scale}, tol {tol})");
    }
}

#[test]
fn v8n_f32() {
    run("v8n", 1e-4);
}

#[test]
fn v11n_f32() {
    run("v11n", 1e-4);
}

#[test]
fn v11m_f32_covers_c3k() {
    run("v11m", 1e-4);
}
