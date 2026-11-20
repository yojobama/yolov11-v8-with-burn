// SPDX-License-Identifier: AGPL-3.0-or-later
//! fp8 inference ConvBlock (`yolo_kernels::conv_affine_act`): the convolution of e4m3 (or f16) activations and
//! weights with an f16 output, then the folded BatchNorm affine and SiLU written as e4m3. Checked against an f32
//! convolution of the same values, the same affine and SiLU, rounded once to e4m3; the device rounds the convolution
//! output to f16 in between, so one e4m3 step of difference is allowed.
use burn::tensor::{Device, FloatDType, Tensor, TensorData, activation::silu, module::conv2d, ops::ConvOptions};
use burn_cubecl::cubecl::e4m3;

fn host(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn vals<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap()
}

#[test]
fn conv_affine_act_matches_the_f32_reference() {
    let dev = Device::vulkan(Default::default());
    for (ci, co, k, s, hw, act, fp8_in) in [
        (32, 48, 3, 1, 20, true, true),
        (64, 32, 3, 2, 24, true, true),
        (48, 64, 1, 1, 16, false, true),
        (3, 16, 3, 2, 32, true, false), // first layer: f16 image and weights
    ] {
        let p = k / 2;
        let in_dt = if fp8_in { FloatDType::F8E4M3 } else { FloatDType::F16 };
        let x = Tensor::<4>::from_data(TensorData::new(host(2 * ci * hw * hw, 1, 2.0), [2, ci, hw, hw]), &dev).cast(in_dt);
        // weights scaled up into e4m3's normal range, as the model's power-of-two weight scale does
        let w = Tensor::<4>::from_data(TensorData::new(host(co * ci * k * k, 2, 8.0), [co, ci, k, k]), &dev).cast(in_dt);
        let scale = Tensor::<1>::from_data(TensorData::new(host(co, 3, 0.05).iter().map(|v| v + 0.06).collect::<Vec<_>>(), [co]), &dev);
        let shift = Tensor::<1>::from_data(TensorData::new(host(co, 4, 0.5), [co]), &dev);

        let got = vals(yolo_kernels::conv_affine_act(x.clone(), w.clone(), scale.clone(), shift.clone(), s, p, act, true));
        let opt = ConvOptions::new([s, s], [p, p], [1, 1], 1);
        let y = conv2d(x.cast(FloatDType::F32), w.cast(FloatDType::F32), None, opt);
        let z = y * scale.reshape([1, co, 1, 1]) + shift.reshape([1, co, 1, 1]);
        let z = if act { silu(z) } else { z };
        let want: Vec<f32> = vals(z).into_iter().map(|v| e4m3::from_f32(v).to_f32()).collect();
        assert_eq!(got.len(), want.len());
        let mut off = 0;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            // one e4m3 step at w (subnormals are spaced 2^-9)
            let step = if *w == 0.0 { 2f32.powi(-9) } else { 2f32.powi(w.abs().log2().floor() as i32 - 3).max(2f32.powi(-9)) };
            assert!((g - w).abs() <= step * 1.01, "{ci}->{co} {k}x{k} s{s}: [{i}] {g} vs {w}");
            off += (g != w) as usize;
        }
        eprintln!("{ci}->{co} {k}x{k} s{s} act={act} fp8_in={fp8_in}: {} values, {off} one step off", got.len());
    }
}
