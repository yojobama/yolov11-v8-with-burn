// SPDX-License-Identifier: AGPL-3.0-or-later
//! Regression test for the local burn-cubecl patch in `vendor/burn-cubecl/src/kernel/conv/im2col.rs`
//! (`is_spatial_contiguous` ignored the batch stride).
//!
//! The detection head reshapes each level's 1x1 conv output to `[B, HW, C]` and concatenates the levels along the
//! anchor dim. Backward then hands each conv a slice of the `[B, A, C]` gradient: channel-contiguous rows with
//! batch stride `A*C`. The pointwise im2col gradient paths flattened it to `[B*HW, C]` with the row stride only,
//! so every batch item but the first read the wrong rows (input and weight gradients off by ~100 %).
use burn::prelude::*;
use burn::tensor::ops::ConvOptions;

fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn rel(got: &[f32], want: &[f64]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (*g as f64 - w).powi(2);
        den += w * w;
    }
    (num / den).sqrt()
}

#[test]
fn pointwise_conv_gradients_from_a_concatenated_head_slice() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let (b, ci, co, hw) = (4usize, 64usize, 64usize, 40usize);
    let p = hw * hw;
    let xv = lcg(b * ci * p, 3, 1.0);
    let wv = lcg(co * ci, 5, 0.1);
    // gradient for the first level's anchors in [B, 2P, C]; the second level's half is zero
    let gv = lcg(b * p * co, 9, 1e-3);
    let mut wide = vec![0f32; b * 2 * p * co];
    for n in 0..b {
        wide[n * 2 * p * co..n * 2 * p * co + p * co].copy_from_slice(&gv[n * p * co..(n + 1) * p * co]);
    }

    let x = Tensor::<4>::from_data(TensorData::new(xv.clone(), [b, ci, hw, hw]), &dev).require_grad();
    let w = Tensor::<4>::from_data(TensorData::new(wv.clone(), [co, ci, 1, 1]), &dev).require_grad();
    let y = burn::tensor::module::conv2d(x.clone(), w.clone(), None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
    let flat = y.reshape([b, co, p]).swap_dims(1, 2); // [B, P, C]
    let both = Tensor::cat(vec![flat, Tensor::<3>::zeros([b, p, co], &dev)], 1);
    let up = Tensor::<3>::from_data(TensorData::new(wide, [b, 2 * p, co]), &dev);
    let g = (both * up).sum().backward();
    let dx: Vec<f32> = x.grad(&g).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let dw: Vec<f32> = w.grad(&g).unwrap().into_data().try_to_vec::<f32>().unwrap();

    // dy[n, o, s] = gv[n, s, o]
    let (mut rdx, mut rdw) = (vec![0f64; dx.len()], vec![0f64; dw.len()]);
    for n in 0..b {
        for s in 0..p {
            for o in 0..co {
                let d = gv[(n * p + s) * co + o] as f64;
                for c in 0..ci {
                    rdx[(n * ci + c) * p + s] += d * wv[o * ci + c] as f64;
                    rdw[o * ci + c] += d * xv[(n * ci + c) * p + s] as f64;
                }
            }
        }
    }
    let (edx, edw) = (rel(&dx, &rdx), rel(&dw, &rdw));
    assert!(edx < 1e-4 && edw < 1e-4, "dx rel {edx:.2e}, dw rel {edw:.2e}");
}
