// SPDX-License-Identifier: AGPL-3.0-or-later
//! Per-shape conv2d forward / forward+backward timing (YOLOv8n shapes, batch 8, 640 px input).
use burn::tensor::{Distribution, Tensor, module::conv2d, ops::ConvOptions};
use burn::prelude::*;
use std::time::Instant;

fn main() {
    // (cin, cout, k, stride, hw_in)
    let shapes = [(3, 16, 3, 2, 640), (16, 32, 3, 2, 320), (32, 32, 1, 1, 160), (32, 32, 3, 1, 160), (64, 64, 3, 1, 80), (64, 128, 3, 2, 80),
        (128, 128, 3, 1, 40), (128, 256, 3, 2, 40), (256, 256, 3, 1, 20), (128, 64, 1, 1, 80), (256, 128, 1, 1, 40), (64, 80, 1, 1, 80)];
    let b = 8;
    let mut base = Device::vulkan(Default::default());
    // `CONV_F16=1` makes f16 the default float type, to see whether the matrix units are used
    if std::env::var_os("CONV_F16").is_some() {
        base.configure(burn::tensor::FloatDType::F16).expect("f16 device");
    }
    let dev = base.autodiff();
    println!("{:<28} {:>9} {:>9}", "cin->cout kxk sS hw", "fwd ms", "fwd+bwd ms");
    for (ci, co, k, s, hw) in shapes {
        let x = Tensor::<4>::random([b, ci, hw, hw], Distribution::Default, &dev).require_grad();
        let w = Tensor::<4>::random([co, ci, k, k], Distribution::Default, &dev).require_grad();
        let opt = || ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let fwd = || conv2d(x.clone(), w.clone(), None, opt()).sum().into_scalar::<f32>();
        let both = || {
            let y = conv2d(x.clone(), w.clone(), None, opt()).sum();
            let g = y.backward();
            let _ = (x.grad(&g).unwrap().sum().into_scalar::<f32>(), w.grad(&g).unwrap().sum().into_scalar::<f32>());
        };
        for _ in 0..3 { fwd(); both(); }
        let n = 20;
        let t = Instant::now(); for _ in 0..n { fwd(); } let f = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        let t = Instant::now(); for _ in 0..n { both(); } let fb = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!("{ci:>4}->{co:<4} {k}x{k} s{s} {hw:>3}px     {f:9.2} {fb:9.2}");
    }
}
