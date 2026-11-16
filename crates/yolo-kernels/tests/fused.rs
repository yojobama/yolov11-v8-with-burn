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
