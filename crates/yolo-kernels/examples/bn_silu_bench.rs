// SPDX-License-Identifier: AGPL-3.0-or-later
//! Composed BatchNorm(train)+SiLU vs batch stats + the fused `scale_shift_silu` kernel (autodiff device).
use burn::tensor::{Device, Distribution, Tensor, activation::silu};
use std::time::Instant;
use yolo_kernels::{batch_norm_silu_train, scale_shift_silu};

fn stats(x: &Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let mean = x.clone().mean_dim(0).mean_dim(2).mean_dim(3);
    let var = (x.clone() - mean.clone()).powi_scalar(2).mean_dim(0).mean_dim(2).mean_dim(3);
    (mean, var)
}

fn composed(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>) -> Tensor<4> {
    let c = g.dims()[0];
    let (mean, var) = stats(&x);
    let xhat = (x - mean) / (var + 1e-5).sqrt();
    silu(xhat * g.reshape([1, c, 1, 1]) + b.reshape([1, c, 1, 1]))
}

fn fused(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>) -> Tensor<4> {
    let c = g.dims()[0];
    let (mean, var) = stats(&x);
    let scale = g * (var + 1e-5).sqrt().recip().reshape([c]);
    let shift = b - mean.reshape([c]) * scale.clone();
    scale_shift_silu(x, scale, shift)
}

/// What the model actually runs today: Burn's `BatchNorm` training path followed by SiLU.
fn burn_bn(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>) -> Tensor<4> {
    silu(burn::tensor::module::batch_norm_train(x, g, b, 1e-5).output)
}

fn full(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>) -> Tensor<4> {
    batch_norm_silu_train(x, g, b, 1e-5).0
}

fn main() {
    let dev = Device::vulkan(Default::default()).autodiff();
    println!("ms per layer, batch 8, autodiff: Burn BatchNorm+SiLU (model today) | hand-composed | fused apply | fused + custom reduction");
    println!("{:<14} {:>26} {:>26} {:>20}", "layer", "forward", "forward+backward", "speedup vs composed");
    for (c, hw) in [(16, 320), (32, 160), (64, 80), (128, 40), (256, 20)] {
        let x = Tensor::<4>::random([8, c, hw, hw], Distribution::Normal(0.0, 1.0), &dev).require_grad();
        let g = Tensor::<1>::ones([c], &dev).require_grad();
        let b = Tensor::<1>::zeros([c], &dev).require_grad();
        let time = |f: &dyn Fn(Tensor<4>, Tensor<1>, Tensor<1>) -> Tensor<4>, backward: bool| {
            let run = || {
                let y = f(x.clone(), g.clone(), b.clone());
                if backward {
                    let gr = y.sum().backward();
                    x.grad(&gr).unwrap().sum().into_scalar::<f32>();
                } else {
                    y.sum().into_scalar::<f32>();
                }
            };
            for _ in 0..3 { run(); }
            let n = 20;
            let t = Instant::now();
            for _ in 0..n { run(); }
            t.elapsed().as_secs_f64() * 1e3 / n as f64
        };
        let (fm, f0, f1, f2) = (time(&burn_bn, false), time(&composed, false), time(&fused, false), time(&full, false));
        let (bm, b0, b1, b2) = (time(&burn_bn, true), time(&composed, true), time(&fused, true), time(&full, true));
        println!("{c:>4}ch {hw:>3}x{hw:<3} {fm:7.2} {f0:7.2} {f1:7.2} {f2:7.2}   {bm:7.2} {b0:7.2} {b1:7.2} {b2:7.2}   vs model: fwd {:.2}x f+b {:.2}x", fm / f2, bm / b2);
    }
}
