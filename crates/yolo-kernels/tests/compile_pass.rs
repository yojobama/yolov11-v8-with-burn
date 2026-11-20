// SPDX-License-Identifier: AGPL-3.0-or-later
//! A compile pass (`yolo_kernels::compile_pass`) discards every kernel launch. Nothing created inside one may be kept:
//! here the fused BatchNorm's persistent arrival counters are first needed inside the pass, and BatchNorm run for
//! real afterwards must still be correct. Its own test binary (one process): the counters are a per-process static.
use burn::tensor::{Device, Distribution, Tensor, activation::silu};
use yolo_kernels::batch_norm_silu_train;

fn nhwc_view(dev: &Device, shape: [usize; 4], mean: f32, std: f32) -> Tensor<4> {
    let [n, c, h, w] = shape;
    Tensor::<4>::random([n, h, w, c], Distribution::Normal(mean as f64, std as f64), dev).permute([0, 3, 1, 2])
}

fn bn_reference(x: Tensor<4>, g: Tensor<1>, b: Tensor<1>, eps: f32) -> Tensor<4> {
    let c = g.dims()[0];
    let mean = x.clone().mean_dim(0).mean_dim(2).mean_dim(3);
    let var = (x.clone() - mean.clone()).powi_scalar(2).mean_dim(0).mean_dim(2).mean_dim(3);
    silu((x - mean) / (var + eps).sqrt() * g.reshape([1, c, 1, 1]) + b.reshape([1, c, 1, 1]))
}

fn max_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
    (a - b).abs().max().into_scalar::<f32>()
}

#[test]
fn batch_norm_is_correct_after_a_compile_pass() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let shapes = [[2, 48, 10, 10], [2, 65, 9, 9], [8, 16, 80, 80]];
    let inputs: Vec<_> = shapes
        .iter()
        .map(|&s| {
            let c = s[1];
            let g = Tensor::<1>::random([c], Distribution::Normal(1.0, 0.5), &dev).require_grad();
            let b = Tensor::<1>::random([c], Distribution::Normal(0.0, 0.5), &dev).require_grad();
            (nhwc_view(&dev, s, 3.0, 2.0).require_grad(), g, b, nhwc_view(&dev, s, 0.0, 1.0))
        })
        .collect();
    // Leave non-zero bytes in the memory pool, so memory handed out inside the pass is not fresh (zeroed) memory.
    // (16 KiB f32 tensors: the size of the counters, so they come from the same pool slots)
    // (all alive at once, so many slots are dirty, not one reused 64 times)
    let dirty: Vec<Tensor<1>> = (0..256).map(|_| Tensor::<1>::ones([4096], &dev) * 7.0).collect();
    let _ = Tensor::cat(dirty.clone(), 0).sum().into_scalar::<f32>();
    drop(dirty);
    let queued = yolo_kernels::compile_pass(&dev, "test", || {
        for (x, g, b, w) in &inputs {
            let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
            let _ = (y * w.clone()).sum().backward();
        }
    });
    assert!(queued > 0, "the pass queued no kernel (YOLO_PRECOMPILE=0?)");
    for round in 0..3 {
        for (x, g, b, w) in &inputs {
            let (y, _) = batch_norm_silu_train(x.clone(), g.clone(), b.clone(), 1e-5);
            let g1 = (y.clone() * w.clone()).sum().backward();
            let r = bn_reference(x.clone(), g.clone(), b.clone(), 1e-5);
            let g2 = (r.clone() * w.clone()).sum().backward();
            let dy = max_diff(y.detach(), r.detach());
            let dx = max_diff(x.grad(&g1).unwrap(), x.grad(&g2).unwrap()) / x.grad(&g2).unwrap().abs().max().into_scalar::<f32>().max(1.0);
            assert!(dy < 1e-4 && dx < 1e-3, "round {round} {:?}: y {dy} dx {dx}", x.dims());
        }
    }
}
