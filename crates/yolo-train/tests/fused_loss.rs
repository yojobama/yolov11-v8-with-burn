// SPDX-License-Identifier: AGPL-3.0-or-later
//! The fused detection loss (`yolo_kernels::detection_loss`: assigner + losses in a few kernels, analytic backward)
//! must give the same loss items and the same gradients as the tensor-op reference.
use burn::prelude::*;
use burn::tensor::Distribution;
use yolo_core::RawOutput;
use yolo_train::loss::{LossConfig, Targets, detection_loss_fused, detection_loss_reference};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 40) as f32 / (1u64 << 24) as f32
}

/// Random targets in a `size`-pixel image: image `i` gets `i % (m + 1)` boxes (so one has none), the rest padding.
fn targets(b: usize, m: usize, nc: usize, size: f32, seed: u64, dev: &Device) -> Targets {
    let mut s = seed;
    let (mut l, mut bx, mut mk) = (vec![0f32; b * m], vec![0f32; b * m * 4], vec![0f32; b * m]);
    for i in 0..b {
        for j in 0..(i % (m + 1)) {
            let k = i * m + j;
            let (w, h) = (4.0 + lcg(&mut s) * size * 0.6, 4.0 + lcg(&mut s) * size * 0.6);
            let (x, y) = (lcg(&mut s) * (size - w), lcg(&mut s) * (size - h));
            l[k] = (lcg(&mut s) * nc as f32).floor().min(nc as f32 - 1.0);
            bx[k * 4..k * 4 + 4].copy_from_slice(&[x, y, x + w, y + h]);
            mk[k] = 1.0;
        }
    }
    Targets {
        labels: Tensor::<3>::from_data(TensorData::new(l, [b, m, 1]), dev),
        bboxes: Tensor::<3>::from_data(TensorData::new(bx, [b, m, 4]), dev),
        mask: Tensor::<3>::from_data(TensorData::new(mk, [b, m, 1]), dev),
    }
}

type LossFn = fn(&LossConfig, &RawOutput, &[usize], &Targets) -> (Tensor<1>, [Tensor<1>; 3]);

fn rel_diff<const D: usize>(got: Tensor<D>, want: Tensor<D>) -> f32 {
    let scale = want.clone().abs().max().into_scalar::<f32>().max(1e-12);
    (got - want).abs().max().into_scalar::<f32>() / scale
}

fn check(b: usize, m: usize, nc: usize, size: usize, box_std: f64, seed: u64) {
    let dev = Device::vulkan(Default::default()).autodiff();
    let strides = [8usize, 16, 32];
    let feat_hw: Vec<[usize; 2]> = strides.iter().map(|s| [size / s, size / s]).collect();
    let a: usize = feat_hw.iter().map(|h| h[0] * h[1]).sum();
    let cfg = LossConfig::new(nc);
    let boxes = Tensor::<3>::random([b, 4 * cfg.reg_max, a], Distribution::Normal(0.0, box_std), &dev);
    let scores = Tensor::<3>::random([b, nc, a], Distribution::Normal(-2.0, 2.0), &dev);
    let t = targets(b, m, nc, size as f32, seed, &dev);

    let run = |f: LossFn| {
        let (bx, sc) = (boxes.clone().require_grad(), scores.clone().require_grad());
        let raw = RawOutput { boxes: bx.clone(), scores: sc.clone(), feat_hw: feat_hw.clone() };
        let (total, items) = f(&cfg, &raw, &strides, &t);
        // unequal weights on the items, so each item's gradient is checked separately
        let weighted = items[0].clone() * 1.0 + items[1].clone() * 2.0 + items[2].clone() * 3.0;
        let grads = weighted.backward();
        let vals: Vec<f32> = items.iter().map(|i| i.clone().into_scalar::<f32>()).collect();
        (total.into_scalar::<f32>(), vals, bx.grad(&grads).unwrap(), sc.grad(&grads).unwrap())
    };
    let (t_ref, v_ref, gb_ref, gs_ref) = run(detection_loss_reference);
    let (t_got, v_got, gb_got, gs_got) = run(detection_loss_fused);
    let ctx = format!("b{b} m{m} nc{nc} {size}px");
    println!("{ctx}: reference {v_ref:?}, fused {v_got:?}");
    assert!(v_ref[0] > 0.0 && v_ref[2] > 0.0, "{ctx}: no positive anchors, the test checks nothing");
    for (g, w) in v_got.iter().zip(&v_ref) {
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1e-3), "{ctx}: items {v_got:?} vs {v_ref:?}");
    }
    assert!((t_got - t_ref).abs() <= 1e-4 * t_ref.abs(), "{ctx}: total {t_got} vs {t_ref}");
    let (db, ds) = (rel_diff(gb_got, gb_ref), rel_diff(gs_got, gs_ref));
    println!("{ctx}: gradient rel diff boxes {db:.2e} scores {ds:.2e}");
    assert!(db < 1e-3, "{ctx}: boxes gradient rel diff {db}");
    assert!(ds < 1e-4, "{ctx}: scores gradient rel diff {ds}");
}

#[test]
fn fused_loss_matches_reference() {
    check(4, 3, 5, 128, 1.0, 1);
    check(3, 6, 80, 160, 2.0, 2);
    check(8, 2, 2, 64, 0.5, 3);
}

/// One class: the reference cannot run it (Burn's `one_hot` needs at least 2 classes); the fused loss can.
#[test]
fn fused_loss_single_class() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let feat_hw = vec![[8, 8], [4, 4], [2, 2]];
    let a = 84;
    let cfg = LossConfig::new(1);
    let bx = Tensor::<3>::random([4, 64, a], Distribution::Normal(0.0, 0.5), &dev).require_grad();
    let sc = Tensor::<3>::random([4, 1, a], Distribution::Normal(-2.0, 2.0), &dev).require_grad();
    let raw = RawOutput { boxes: bx.clone(), scores: sc.clone(), feat_hw };
    let (total, items) = detection_loss_fused(&cfg, &raw, &[8, 16, 32], &targets(4, 3, 1, 64.0, 7, &dev));
    let vals: Vec<f32> = items.iter().map(|i| i.clone().into_scalar::<f32>()).collect();
    assert!(vals.iter().all(|v| v.is_finite()) && vals[0] > 0.0, "{vals:?}");
    let g = total.backward();
    let gb = bx.grad(&g).unwrap().abs().max().into_scalar::<f32>();
    assert!(gb.is_finite() && gb > 0.0, "boxes gradient {gb}");
}
