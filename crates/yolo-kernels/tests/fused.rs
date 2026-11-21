// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::tensor::{Device, Distribution, Tensor, activation::silu};
use yolo_kernels::scale_shift_silu;

fn reference(x: Tensor<4>, s: Tensor<1>, t: Tensor<1>) -> Tensor<4> {
    let c = s.dims()[0];
    silu(x * s.reshape([1, c, 1, 1]) + t.reshape([1, c, 1, 1]))
}

fn max_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
    (a - b).abs().max().into_scalar::<f32>()
}

fn inputs(dev: &Device, shape: [usize; 4]) -> (Tensor<4>, Tensor<1>, Tensor<1>) {
    let c = shape[1];
    (
        Tensor::random(shape, Distribution::Normal(0.0, 2.0), dev),
        Tensor::random([c], Distribution::Normal(1.0, 0.5), dev),
        Tensor::random([c], Distribution::Normal(0.0, 0.5), dev),
    )
}

#[test]
fn forward_matches_composed_ops() {
    let dev = Device::vulkan(Default::default());
    // odd sizes exercise the bounds check and the channel index
    for shape in [[1, 1, 1, 1], [2, 5, 7, 6], [3, 16, 9, 11], [8, 64, 40, 40]] {
        let (x, s, t) = inputs(&dev, shape);
        let d = max_diff(scale_shift_silu(x.clone(), s.clone(), t.clone()), reference(x, s, t));
        assert!(d < 1e-5, "{shape:?}: max diff {d}");
    }
}

#[test]
fn forward_with_autodiff_but_untracked_inputs() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let (x, s, t) = inputs(&dev, [2, 7, 5, 5]);
    let d = max_diff(scale_shift_silu(x.clone(), s.clone(), t.clone()), reference(x, s, t));
    assert!(d < 1e-5, "max diff {d}");
}

#[test]
fn gradients_match_composed_ops() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for shape in [[2, 5, 7, 6], [4, 32, 20, 20]] {
        let (x, s, t) = inputs(&dev, shape);
        let (x, s, t) = (x.require_grad(), s.require_grad(), t.require_grad());
        let w = Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev);

        let g1 = (scale_shift_silu(x.clone(), s.clone(), t.clone()) * w.clone()).sum().backward();
        let g2 = (reference(x.clone(), s.clone(), t.clone()) * w).sum().backward();

        let rel = |a: Tensor<1>, b: Tensor<1>| {
            let scale = b.clone().abs().max().into_scalar::<f32>().max(1.0);
            max_diff(a, b) / scale
        };
        let dx = max_diff(x.grad(&g1).unwrap(), x.grad(&g2).unwrap());
        let ds = rel(s.grad(&g1).unwrap(), s.grad(&g2).unwrap());
        let dt = rel(t.grad(&g1).unwrap(), t.grad(&g2).unwrap());
        assert!(dx < 1e-4, "{shape:?}: dx {dx}");
        assert!(ds < 1e-4, "{shape:?}: dscale (relative) {ds}");
        assert!(dt < 1e-4, "{shape:?}: dshift (relative) {dt}");
    }
}

#[test]
fn only_some_inputs_tracked() {
    // x tracked, scale/shift constants: the backward must skip the missing parents without panicking
    let dev = Device::vulkan(Default::default()).autodiff();
    let (x, s, t) = inputs(&dev, [2, 4, 5, 5]);
    let x = x.require_grad();
    let g = scale_shift_silu(x.clone(), s.clone(), t.clone()).sum().backward();
    let g2 = reference(x.clone(), s, t).sum().backward();
    assert!(max_diff(x.grad(&g).unwrap(), x.grad(&g2).unwrap()) < 1e-4);
}

// ---- fused BatchNorm(train) + SiLU with the custom statistics kernel ----------------------------

use yolo_kernels::batch_norm_silu_train;

fn bn_stats(x: &Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let mean = x.clone().mean_dim(0).mean_dim(2).mean_dim(3);
    let var = (x.clone() - mean.clone()).powi_scalar(2).mean_dim(0).mean_dim(2).mean_dim(3);
    (mean, var)
}

fn bn_reference(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>, eps: f32) -> Tensor<4> {
    let c = g.dims()[0];
    let (mean, var) = bn_stats(&x);
    silu((x - mean) / (var + eps).sqrt() * g.reshape([1, c, 1, 1]) + b.reshape([1, c, 1, 1]))
}

#[test]
fn bn_forward_and_stats_match() {
    let dev = Device::vulkan(Default::default());
    // includes a single element per channel, hw smaller than the thread split, and a large one
    for shape in [[1, 1, 1, 1], [2, 5, 7, 6], [3, 16, 9, 11], [1, 3, 1, 50], [8, 64, 40, 40], [4, 8, 160, 160]] {
        let (x, g, b) = inputs(&dev, shape);
        let c = shape[1];
        let (y, stats) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
        let (mean, var) = bn_stats(&x);
        let dm = max_diff(stats.clone().narrow(0, 0, 1).reshape([c]), mean.clone().reshape([c]));
        let dv = max_diff(stats.narrow(0, 1, 1).reshape([c]), var.clone().reshape([c]));
        let dy = max_diff(y, bn_reference(x, g, b, 1e-5));
        assert!(dm < 1e-4 && dv < 1e-4 && dy < 1e-4, "{shape:?}: mean {dm} var {dv} y {dy}");
    }
}

#[test]
fn bn_stats_are_stable_with_a_large_mean() {
    // mean 1000, std 1: a naive E[x^2] - E[x]^2 in f32 is off by tens of percent here. The truth is computed
    // in f64 on the host (the composed Burn reductions are not accurate enough at this offset to compare with).
    let dev = Device::vulkan(Default::default());
    let (n, c, hw) = (4usize, 8usize, 32 * 32usize);
    let x = Tensor::<4>::random([n, c, 32, 32], Distribution::Normal(1000.0, 1.0), &dev);
    let (g, b) = (Tensor::<1>::ones([c], &dev), Tensor::<1>::zeros([c], &dev));
    let (_, stats) = batch_norm_silu_train(x.clone(), g, b, 1e-5);
    let stats = stats.into_data().try_to_vec::<f32>().unwrap();
    let data = x.into_data().try_to_vec::<f32>().unwrap();
    for ch in 0..c {
        let vals: Vec<f64> = (0..n).flat_map(|i| data[(i * c + ch) * hw..(i * c + ch + 1) * hw].iter().map(|&v| v as f64)).collect();
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
        let (gm, gv) = (stats[ch] as f64, stats[c + ch] as f64);
        assert!((gm - mean).abs() < 1e-2, "channel {ch}: mean {gm} vs {mean}");
        assert!(((gv - var) / var).abs() < 2e-3, "channel {ch}: variance {gv} vs {var}");
    }
}

#[test]
fn bn_gradients_match_composed_bn() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for shape in [[2, 5, 7, 6], [4, 32, 20, 20], [3, 16, 9, 11], [1, 3, 1, 50], [8, 64, 40, 40], [2, 16, 80, 80]] {
        let (x, g, b) = inputs(&dev, shape);
        let (x, g, b) = (x.require_grad(), g.require_grad(), b.require_grad());
        let w = Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev);

        let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
        let g1 = (y * w.clone()).sum().backward();
        let g2 = (bn_reference(x.clone(), g.clone(), b.clone(), 1e-5) * w).sum().backward();

        let rel = |a: Tensor<4>, c: Tensor<4>| {
            let s = c.clone().abs().max().into_scalar::<f32>().max(1.0);
            max_diff(a, c) / s
        };
        let rel1 = |a: Tensor<1>, c: Tensor<1>| {
            let s = c.clone().abs().max().into_scalar::<f32>().max(1.0);
            max_diff(a, c) / s
        };
        let dx = rel(x.grad(&g1).unwrap(), x.grad(&g2).unwrap());
        let dg = rel1(g.grad(&g1).unwrap(), g.grad(&g2).unwrap());
        let db = rel1(b.grad(&g1).unwrap(), b.grad(&g2).unwrap());
        assert!(dx < 1e-3, "{shape:?}: dx (relative) {dx}");
        assert!(dg < 1e-3, "{shape:?}: dgamma (relative) {dg}");
        assert!(db < 1e-3, "{shape:?}: dbeta (relative) {db}");
    }
}

#[test]
fn bn_untracked_and_partially_tracked() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let (x, g, b) = inputs(&dev, [2, 4, 5, 5]);
    // nothing tracked: plain forward
    let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
    assert!(max_diff(y, bn_reference(x.clone(), g.clone(), b.clone(), 1e-5)) < 1e-4);
    // only x tracked
    let x = x.require_grad();
    let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
    let g1 = y.sum().backward();
    let g2 = bn_reference(x.clone(), g, b, 1e-5).sum().backward();
    assert!(max_diff(x.grad(&g1).unwrap(), x.grad(&g2).unwrap()) < 1e-3);
}

/// A random NCHW-shaped tensor whose buffer is NHWC, like the output of Burn's convolutions.
fn nhwc_view(dev: &Device, shape: [usize; 4], mean: f32, std: f32) -> Tensor<4> {
    let [n, c, h, w] = shape;
    Tensor::<4>::random([n, h, w, c], Distribution::Normal(mean as f64, std as f64), dev).permute([0, 3, 1, 2])
}

#[test]
fn bn_accepts_nhwc_buffers_for_input_and_gradient() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for shape in [[2, 5, 7, 6], [3, 16, 9, 11], [8, 64, 40, 40], [2, 16, 80, 80]] {
        let c = shape[1];
        let x = nhwc_view(&dev, shape, 0.5, 2.0).require_grad();
        let (_, g, b) = inputs(&dev, shape);
        let (g, b) = (g.require_grad(), b.require_grad());
        // one weight with an NHWC buffer (same layout as x) and one with an NCHW buffer (forces a layout change)
        for w in [nhwc_view(&dev, shape, 0.0, 1.0), Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev)] {
            let (y, stats) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
            let g1 = (y.clone() * w.clone()).sum().backward();
            let g2 = (bn_reference(x.clone(), g.clone(), b.clone(), 1e-5) * w).sum().backward();
            let (mean, var) = bn_stats(&x.clone().detach());
            let dm = max_diff(stats.clone().narrow(0, 0, 1).reshape([c]), mean.reshape([c]));
            let dv = max_diff(stats.narrow(0, 1, 1).reshape([c]), var.reshape([c]));
            let dy = max_diff(y.detach(), bn_reference(x.clone().detach(), g.clone().detach(), b.clone().detach(), 1e-5));
            let rel = |a: Tensor<4>, r: Tensor<4>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
            let rel1 = |a: Tensor<1>, r: Tensor<1>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
            let dx = rel(x.grad(&g1).unwrap(), x.grad(&g2).unwrap());
            let dg = rel1(g.grad(&g1).unwrap(), g.grad(&g2).unwrap());
            let db = rel1(b.grad(&g1).unwrap(), b.grad(&g2).unwrap());
            assert!(dm < 1e-4 && dv < 1e-4 && dy < 1e-4, "{shape:?}: mean {dm} var {dv} y {dy}");
            assert!(dx < 1e-3 && dg < 1e-3 && db < 1e-3, "{shape:?}: dx {dx} dgamma {dg} dbeta {db}");
        }
    }
}

/// The one-dispatch NHWC reductions (last-arrival): channel counts that are not a multiple of the 64-channel block,
/// a single block, many blocks, one and many slices; run three times in a row so a counter that is not reset to
/// zero would give wrong results on the second round.
#[test]
fn bn_nhwc_fused_reductions_over_many_shapes() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for round in 0..3 {
        for shape in [[1, 1, 3, 3], [2, 3, 5, 7], [2, 48, 10, 10], [2, 65, 9, 9], [4, 100, 20, 20], [2, 257, 6, 6], [1, 640, 4, 5], [8, 16, 80, 80]] {
            let c = shape[1];
            let x = nhwc_view(&dev, shape, 3.0, 2.0).require_grad();
            let (_, g, b) = inputs(&dev, shape);
            let (g, b) = (g.require_grad(), b.require_grad());
            let w = nhwc_view(&dev, shape, 0.0, 1.0);
            let (y, stats) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
            let g1 = (y.clone() * w.clone()).sum().backward();
            let g2 = (bn_reference(x.clone(), g.clone(), b.clone(), 1e-5) * w).sum().backward();
            let (mean, var) = bn_stats(&x.clone().detach());
            let dm = max_diff(stats.clone().narrow(0, 0, 1).reshape([c]), mean.reshape([c]));
            let dv = max_diff(stats.narrow(0, 1, 1).reshape([c]), var.reshape([c]));
            let dy = max_diff(y.detach(), bn_reference(x.clone().detach(), g.clone().detach(), b.clone().detach(), 1e-5));
            let rel = |a: Tensor<4>, r: Tensor<4>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
            let rel1 = |a: Tensor<1>, r: Tensor<1>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
            let dx = rel(x.grad(&g1).unwrap(), x.grad(&g2).unwrap());
            let dg = rel1(g.grad(&g1).unwrap(), g.grad(&g2).unwrap());
            let db = rel1(b.grad(&g1).unwrap(), b.grad(&g2).unwrap());
            assert!(dm < 1e-4 && dv < 1e-3 && dy < 1e-4, "round {round} {shape:?}: mean {dm} var {dv} y {dy}");
            assert!(dx < 1e-3 && dg < 1e-3 && db < 1e-3, "round {round} {shape:?}: dx {dx} dgamma {dg} dbeta {db}");
        }
    }
}

/// Two BatchNorms whose outputs are concatenated: the gradient each one gets back is a channel slice of the cat's
/// gradient. With an NHWC gradient buffer that slice is a pitched view, which the backward reads in place (no copy).
#[test]
fn bn_backward_reads_cat_gradient_slices_in_place() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for (c1, c2, h, w) in [(16, 16, 20, 20), (5, 11, 7, 9), (64, 32, 10, 10)] {
        let n = 2;
        let x1 = nhwc_view(&dev, [n, c1, h, w], 0.5, 2.0).require_grad();
        let x2 = nhwc_view(&dev, [n, c2, h, w], -1.0, 1.0).require_grad();
        let (_, g1, b1) = inputs(&dev, [n, c1, h, w]);
        let (_, g2, b2) = inputs(&dev, [n, c2, h, w]);
        // NHWC weight: the cat's gradient is NHWC, so each slice is pitched; NCHW weight: the old copying path
        for wt in [nhwc_view(&dev, [n, c1 + c2, h, w], 0.0, 1.0), Tensor::<4>::random([n, c1 + c2, h, w], Distribution::Normal(0.0, 1.0), &dev)] {
            let (y1, _) = batch_norm_silu_train(x1.clone(), g1.clone(), b1.clone(), 1e-5);
            let (y2, _) = batch_norm_silu_train(x2.clone(), g2.clone(), b2.clone(), 1e-5);
            let ga = (Tensor::cat(vec![y1, y2], 1) * wt.clone()).sum().backward();
            let r1 = bn_reference(x1.clone(), g1.clone(), b1.clone(), 1e-5);
            let r2 = bn_reference(x2.clone(), g2.clone(), b2.clone(), 1e-5);
            let gb = (Tensor::cat(vec![r1, r2], 1) * wt).sum().backward();
            let rel = |a: Tensor<4>, r: Tensor<4>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
            let d1 = rel(x1.grad(&ga).unwrap(), x1.grad(&gb).unwrap());
            let d2 = rel(x2.grad(&ga).unwrap(), x2.grad(&gb).unwrap());
            assert!(d1 < 1e-3 && d2 < 1e-3, "({c1}, {c2}, {h}, {w}): dx1 {d1} dx2 {d2}");
        }
    }
}

/// Mixed precision: f16 activations (NCHW and NHWC buffers) with f32 parameters, with and without SiLU, against the
/// composed f32 BatchNorm on the same (f16-representable) values; also the fused running-statistics update.
#[test]
fn bn_f16_activations_with_and_without_silu() {
    use burn::tensor::{DType, FloatDType};
    use yolo_kernels::batch_norm_act_train;
    let dev = Device::vulkan(Default::default()).autodiff();
    for act in [true, false] {
        for (shape, nhwc) in [([2, 5, 7, 6], false), ([8, 64, 40, 40], false), ([3, 16, 9, 11], true), ([8, 64, 40, 40], true)] {
            let c = shape[1];
            let x16 = if nhwc { nhwc_view(&dev, shape, 0.5, 2.0) } else { inputs(&dev, shape).0 }.cast(FloatDType::F16);
            let x32 = x16.clone().cast(FloatDType::F32).detach().require_grad();
            let x16 = x16.detach().require_grad();
            let (_, g, b) = inputs(&dev, shape);
            let (g, b) = (g.require_grad(), b.require_grad());
            // gradients of order 1, as under loss scaling (unscaled ~1e-3 gradients would be f16 subnormals)
            let w = Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev);
            let (rm, rv) = (Tensor::<1>::random([c], Distribution::Normal(0.0, 1.0), &dev), Tensor::<1>::random([c], Distribution::Uniform(0.5, 2.0), &dev));

            let (y, _, rm1, rv1) = batch_norm_act_train(x16.clone(), g.clone(), b.clone(), rm.clone(), rv.clone(), 1e-3, 0.1, act, false, None);
            assert_eq!(y.dtype(), DType::F16);
            let y = y.cast(FloatDType::F32);
            let g1 = (y.clone() * w.clone()).sum().backward();
            let (mean_t, var_t) = bn_stats(&x32); // tracked: the reference dx includes the statistics' dependence on x
            let (mean, var) = (mean_t.clone().detach(), var_t.clone().detach());
            let z = (x32.clone() - mean_t) / (var_t + 1e-3).sqrt() * g.clone().reshape([1, c, 1, 1]) + b.clone().reshape([1, c, 1, 1]);
            let reference = if act { silu(z) } else { z };
            let g2 = (reference.clone() * w).sum().backward();

            let rel = |a: Tensor<4>, r: Tensor<4>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1e-12);
            let rel1 = |a: Tensor<1>, r: Tensor<1>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1e-12);
            let dy = rel(y.detach(), reference.detach());
            let dx16 = x16.grad(&g1).unwrap();
            let dx = rel(dx16.cast(FloatDType::F32), x32.grad(&g2).unwrap());
            let dg = rel1(g.grad(&g1).unwrap(), g.grad(&g2).unwrap());
            let db = rel1(b.grad(&g1).unwrap(), b.grad(&g2).unwrap());
            let drm = max_diff(rm1, rm.mul_scalar(0.9) + mean.reshape([c]).mul_scalar(0.1));
            let drv = max_diff(rv1, rv.mul_scalar(0.9) + var.reshape([c]).mul_scalar(0.1));
            let tag = format!("{shape:?} nhwc {nhwc} act {act}");
            assert!(dy < 2e-3, "{tag}: y {dy}");
            assert!(dx < 1e-2 && dg < 1e-3 && db < 1e-3, "{tag}: dx {dx} dgamma {dg} dbeta {db}");
            assert!(drm < 1e-4 && drv < 1e-4, "{tag}: running mean {drm} var {drv}");
        }
    }
}

/// The activation feeds two (or three) consumers, so its gradient arrives in parts that the fused backward adds
/// itself (local burn-autodiff patch); one part has an NHWC buffer, one NCHW. Also covers a gradient registered for a
/// leaf twice (summed as usual).
#[test]
fn bn_backward_with_gradient_in_several_parts() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for (shape, consumers) in [([2, 5, 7, 6], 2), ([8, 64, 40, 40], 2), ([3, 16, 9, 11], 3)] {
        let (x, g, b) = inputs(&dev, shape);
        let (x, g, b) = (x.require_grad(), g.require_grad(), b.require_grad());
        let ws: Vec<Tensor<4>> = (0..consumers)
            .map(|k| if k % 2 == 0 { nhwc_view(&dev, shape, 0.0, 1.0) } else { Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev) })
            .collect();
        let loss = |y: Tensor<4>| ws.iter().map(|w| (y.clone() * w.clone()).sum()).reduce(|a, c| a + c).unwrap();
        let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
        let g1 = (loss(y) + x.clone().sum()).backward();
        let g2 = (loss(bn_reference(x.clone(), g.clone(), b.clone(), 1e-5)) + x.clone().sum()).backward();
        let rel = |a: Tensor<4>, r: Tensor<4>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
        let rel1 = |a: Tensor<1>, r: Tensor<1>| max_diff(a, r.clone()) / r.abs().max().into_scalar::<f32>().max(1.0);
        let dx = rel(x.grad(&g1).unwrap(), x.grad(&g2).unwrap());
        let dg = rel1(g.grad(&g1).unwrap(), g.grad(&g2).unwrap());
        let db = rel1(b.grad(&g1).unwrap(), b.grad(&g2).unwrap());
        assert!(dx < 1e-3 && dg < 1e-3 && db < 1e-3, "{shape:?} x{consumers}: dx {dx} dgamma {dg} dbeta {db}");
    }
}
