// SPDX-License-Identifier: AGPL-3.0-or-later
//! The experimental f16 convolution path (with built-in loss scaling) must track the f32 path closely.
use burn::prelude::*;
use burn::tensor::Distribution;
use std::sync::Mutex;
use yolo_core::blocks::{ConvBlock, set_mixed_conv};

static SERIAL: Mutex<()> = Mutex::new(());

fn rel(a: Tensor<4>, b: Tensor<4>) -> f32 {
    let num = (a - b.clone()).abs().max().into_scalar::<f32>();
    let den = b.abs().max().into_scalar::<f32>().max(1e-30);
    num / den
}

#[test]
fn mixed_conv_matches_f32_forward_and_gradients_even_for_tiny_gradients() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::vulkan(Default::default()).autodiff();
    for (c1, c2, k, s) in [(8, 16, 3, 1), (16, 32, 3, 2), (32, 16, 1, 1)] {
        let block = ConvBlock::new(c1, c2, k, s, 1, true, &dev);
        let x = Tensor::<4>::random([4, c1, 24, 24], Distribution::Normal(0.0, 1.0), &dev).require_grad();
        // gradients of ~1e-6 would underflow a plain f16 backward; the built-in scaling must keep them
        let up = Tensor::<4>::random([4, c2, 24 / s, 24 / s], Distribution::Normal(0.0, 1e-6), &dev);
        let run = |mixed: bool| {
            set_mixed_conv(mixed);
            let y = block.forward(x.clone());
            let g = (y.clone() * up.clone()).sum().backward();
            (y.detach(), x.grad(&g).unwrap(), block.conv.weight.val().grad(&g).unwrap())
        };
        let (y0, dx0, dw0) = run(false);
        let (y1, dx1, dw1) = run(true);
        set_mixed_conv(false);
        let (ey, edx, edw) = (rel(y1, y0), rel(dx1, dx0), rel(dw1, dw0));
        println!("k{k} s{s}: y {ey:.2e}  dx {edx:.2e}  dw {edw:.2e}");
        assert!(ey < 2e-2 && edx < 5e-2 && edw < 5e-2, "mixed-precision error too large");
    }
}
