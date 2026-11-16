// SPDX-License-Identifier: AGPL-3.0-or-later
//! Composed BatchNorm(train)+SiLU vs batch stats + the fused `scale_shift_silu` kernel (autodiff device).
use burn::tensor::{Device, Distribution, Tensor, activation::silu};
use std::time::Instant;
use yolo_kernels::scale_shift_silu;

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

fn main() {
    let dev = Device::vulkan(Default::default()).autodiff();
    println!("{:<18} {:>16} {:>16} {:>9}", "shape (b8)", "fwd composed/fused", "f+b composed/fused", "speedup");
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
        let (fc, ff) = (time(&composed, false), time(&fused, false));
        let (bc, bf) = (time(&composed, true), time(&fused, true));
        println!("{c:>4}ch {hw:>3}x{hw:<3}     {fc:7.2} / {ff:6.2}   {bc:7.2} / {bf:6.2}   fwd {:.2}x  f+b {:.2}x", fc / ff, bc / bf);
    }
}
