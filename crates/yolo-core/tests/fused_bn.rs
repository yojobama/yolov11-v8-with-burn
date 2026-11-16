// SPDX-License-Identifier: AGPL-3.0-or-later
//! The fused BatchNorm+SiLU training path must be indistinguishable from the stock path.
use burn::prelude::*;
use burn::tensor::Distribution;
use std::sync::Mutex;
use yolo_core::blocks::{ConvBlock, set_fused_bn};

/// `set_fused_bn` is a process-wide switch, so the tests in this file must not run concurrently.
static SERIAL: Mutex<()> = Mutex::new(());

fn max_abs(a: Tensor<1>, b: Tensor<1>) -> f32 {
    (a - b).abs().max().into_scalar::<f32>()
}

fn flat<const D: usize>(t: Tensor<D>) -> Tensor<1> {
    let n = t.shape().num_elements();
    t.reshape([n])
}

#[test]
fn fused_matches_stock_forward_gradients_and_running_stats() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::vulkan(Default::default()).autodiff();
    let block = ConvBlock::new(8, 16, 3, 1, 1, true, &dev);
    let x = Tensor::<4>::random([4, 8, 20, 20], Distribution::Normal(0.5, 1.5), &dev).require_grad();
    let w = Tensor::<4>::random([4, 16, 20, 20], Distribution::Normal(0.0, 1.0), &dev);

    let run = |fused: bool| {
        set_fused_bn(fused);
        let rm0 = block.bn.running_mean.value_sync();
        let rv0 = block.bn.running_var.value_sync();
        let y = block.forward(x.clone());
        let grads = (y.clone() * w.clone()).sum().backward();
        let rm1 = block.bn.running_mean.value_sync();
        let rv1 = block.bn.running_var.value_sync();
        // restore the running state so both runs start from the same point
        block.bn.running_mean.update(rm0);
        block.bn.running_var.update(rv0);
        (
            y.detach(),
            x.grad(&grads).unwrap(),
            block.bn.gamma.val().grad(&grads).unwrap(),
            block.bn.beta.val().grad(&grads).unwrap(),
            block.conv.weight.val().grad(&grads).unwrap(),
            rm1,
            rv1,
        )
    };
    let stock = run(false);
    let fused = run(true);
    set_fused_bn(true);

    let rel = |a: Tensor<1>, b: Tensor<1>| max_abs(a.clone(), b.clone()) / b.abs().max().into_scalar::<f32>().max(1.0);
    assert!(rel(flat(fused.0), flat(stock.0)) < 1e-4, "output differs");
    assert!(rel(flat(fused.1), flat(stock.1)) < 1e-3, "input gradient differs");
    assert!(rel(flat(fused.2), flat(stock.2)) < 1e-3, "gamma gradient differs");
    assert!(rel(flat(fused.3), flat(stock.3)) < 1e-3, "beta gradient differs");
    assert!(rel(flat(fused.4), flat(stock.4)) < 1e-3, "conv weight gradient differs");
    assert!(rel(flat(fused.5), flat(stock.5)) < 1e-4, "running mean differs");
    assert!(rel(flat(fused.6), flat(stock.6)) < 1e-4, "running variance differs");
}

#[test]
fn running_stats_actually_move() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // guards against a fused path that silently stops updating the running statistics
    let dev = Device::vulkan(Default::default()).autodiff();
    let block = ConvBlock::new(4, 8, 3, 1, 1, true, &dev);
    set_fused_bn(true);
    let before = block.bn.running_mean.value_sync();
    let x = Tensor::<4>::random([2, 4, 12, 12], Distribution::Normal(1.0, 1.0), &dev);
    let _ = block.forward(x);
    let after = block.bn.running_mean.value_sync();
    assert!(max_abs(before, after) > 1e-4, "running mean did not change");
}

#[test]
fn inference_path_is_untouched() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::vulkan(Default::default());
    let block = ConvBlock::new(4, 8, 3, 1, 1, true, &dev);
    let x = Tensor::<4>::random([2, 4, 12, 12], Distribution::Normal(0.0, 1.0), &dev);
    set_fused_bn(true);
    let a = block.forward(x.clone());
    set_fused_bn(false);
    let b = block.forward(x);
    set_fused_bn(true);
    assert!(max_abs(flat(a), flat(b)) < 1e-6);
}
