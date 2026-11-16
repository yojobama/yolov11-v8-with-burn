// SPDX-License-Identifier: AGPL-3.0-or-later
//! `channel_bias_add` and its custom channel-sum gradient against Burn's composed ops.
use burn::prelude::*;
use burn::tensor::Distribution;

#[test]
fn channel_bias_add_matches_composed_forward_and_gradients() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for shape in [[1, 1, 1, 1], [2, 5, 7, 6], [3, 16, 9, 11], [8, 80, 40, 40], [2, 64, 80, 80], [4, 8, 20, 20]] {
        let c = shape[1];
        let [n, ch, h, wd] = shape;
        // alternate between an NCHW buffer and an NHWC buffer (what Burn's convs return)
        let x = if (n + h) % 2 == 0 {
            Tensor::<4>::random([n, h, wd, ch], Distribution::Normal(1.0, 2.0), &dev).permute([0, 3, 1, 2])
        } else {
            Tensor::<4>::random(shape, Distribution::Normal(1.0, 2.0), &dev)
        }
        .require_grad();
        let b = Tensor::<1>::random([c], Distribution::Normal(0.0, 1.0), &dev).require_grad();
        let w = if (n + h) % 2 == 0 {
            Tensor::<4>::random([n, h, wd, ch], Distribution::Normal(0.0, 1.0), &dev).permute([0, 3, 1, 2])
        } else {
            Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &dev)
        };

        let g0 = ((x.clone() + b.clone().reshape([1, c, 1, 1])) * w.clone()).sum().backward();
        let y1 = yolo_kernels::channel_bias_add(x.clone(), b.clone());
        let g1 = (y1.clone() * w.clone()).sum().backward();

        let y0 = (x.clone() + b.clone().reshape([1, c, 1, 1])).detach();
        let dy = (y1.detach() - y0).abs().max().into_scalar::<f32>();
        let dx = (x.grad(&g1).unwrap() - x.grad(&g0).unwrap()).abs().max().into_scalar::<f32>();
        let db0 = b.grad(&g0).unwrap();
        let scale = db0.clone().abs().max().into_scalar::<f32>().max(1.0);
        let db = (b.grad(&g1).unwrap() - db0).abs().max().into_scalar::<f32>() / scale;
        assert!(dy < 1e-5 && dx < 1e-6 && db < 1e-4, "{shape:?}: y {dy} dx {dx} db {db}");
    }
}
