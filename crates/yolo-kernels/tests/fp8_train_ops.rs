// SPDX-License-Identifier: AGPL-3.0-or-later
//! fp8 training (phase 3a) through autodiff, with fusion on: an f16 tensor stored as e4m3 (`storage_cast`), the
//! block-boundary ops on e4m3 tensors (add, max pool, cat), the mixed convolution (`conv_mixed`: e4m3 activation, f16
//! weight), the fused BatchNorm + SiLU writing e4m3, nearest upsampling, and back to f16 for the loss. Gradients must
//! come back f16 (an e4m3 gradient would overflow under a scaled loss) and match the same graph in f32. The input
//! values are e4m3-representable and the e4m3 ops on the way to the convolution are exact (`a + a`, max pool, cat),
//! so the only roundings are of values the gradients do not depend on (the BatchNorm output).
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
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

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (*g as f64 - *w as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num / den).sqrt()
}

struct Grads {
    running: (Vec<f32>, Vec<f32>),
    x: (DType, Vec<f32>),
    w: (DType, Vec<f32>),
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

/// The graph, in fp8 (`fp8`) or in f32; with `conv8` the convolution is the e4m3 x e4m3 one with a scaled e4m3 weight.
fn run(dev: &Device, fp8: bool, conv8: bool, k: usize, s: usize) -> Grads {
    let (b, ci, co, hw) = (2, 16, 24, 12);
    let p = k / 2;
    let xv: Vec<f32> = host(b * ci * hw * hw, 1, 3.0).into_iter().map(|v| e4m3::from_f32(v).to_f32()).collect();
    let (half, full) = if fp8 { (FloatDType::F16, FloatDType::F16) } else { (FloatDType::F32, FloatDType::F32) };
    let t4 = |v: Vec<f32>, shape: [usize; 4], dt: FloatDType| Tensor::<4>::from_data(TensorData::new(v, shape), dev).cast(dt);
    let x = t4(xv, [b, ci, hw, hw], half).require_grad();
    let w = t4(host(co * 2 * ci * k * k, 2, 0.3), [co, 2 * ci, k, k], full).require_grad();
    let gamma = Tensor::<1>::from_data(TensorData::new(host(co, 3, 0.3).iter().map(|v| v + 1.0).collect::<Vec<_>>(), [co]), dev).require_grad();
    let beta = Tensor::<1>::from_data(TensorData::new(host(co, 4, 0.3), [co]), dev).require_grad();
    let (rm, rv) = (Tensor::<1>::zeros([co], dev), Tensor::<1>::ones([co], dev));
    let pool = burn::nn::pool::MaxPool2dConfig::new([3, 3])
        .with_strides([1, 1])
        .with_padding(burn::nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
        .init();
    let up = burn::nn::interpolate::Interpolate2dConfig::new().with_scale_factor(Some([2.0, 2.0])).init();

    let a = if fp8 { yolo_kernels::storage_cast(x.clone(), true) } else { x.clone() };
    if fp8 {
        assert_eq!(a.dtype(), DType::F8E4M3);
    }
    let c = Tensor::cat(vec![a.clone() + a.clone(), pool.forward(a)], 1);
    let mut wscale = None;
    let y = if fp8 && conv8 {
        let (y, scale) = yolo_kernels::conv_fp8(c, w.clone(), s, p);
        wscale = Some(scale);
        y
    } else if fp8 {
        yolo_kernels::conv_mixed(c, w.clone(), s, p)
    } else {
        burn::tensor::module::conv2d(c, w.clone(), None, burn::tensor::ops::ConvOptions::new([s, s], [p, p], [1, 1], 1))
    };
    let (z, _, new_rm, new_rv) = yolo_kernels::batch_norm_act_train(y, gamma.clone(), beta.clone(), rm, rv, 1e-3, 0.1, true, fp8, wscale);
    if fp8 {
        assert_eq!(z.dtype(), DType::F8E4M3, "BatchNorm output stored as e4m3");
    }
    let u = up.forward(z);
    let h = if fp8 { yolo_kernels::storage_cast(u, false) } else { u };
    let r = Tensor::<4>::from_data(TensorData::new(host(h.shape().num_elements(), 5, 1.0), h.dims()), dev);
    let loss = (h.cast(FloatDType::F32) * r).sum();
    let g = loss.backward();
    let gx = x.grad(&g).expect("x gradient");
    let gw = w.grad(&g).expect("w gradient");
    Grads {
        running: (vals(new_rm), vals(new_rv)),
        x: (gx.dtype(), vals(gx)),
        w: (gw.dtype(), vals(gw)),
        gamma: vals(gamma.grad(&g).unwrap()),
        beta: vals(beta.grad(&g).unwrap()),
    }
}

#[test]
fn fp8_storage_through_autodiff_keeps_f16_gradients() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for (k, s) in [(3, 1), (3, 2), (1, 1)] {
        let f = run(&dev, true, false, k, s);
        let r = run(&dev, false, false, k, s);
        assert_eq!(f.x.0, DType::F16, "{k}x{k} s{s}: input gradient dtype");
        assert_eq!(f.w.0, DType::F16, "{k}x{k} s{s}: weight gradient dtype");
        for (name, got, want) in [("x", &f.x.1, &r.x.1), ("w", &f.w.1, &r.w.1), ("gamma", &f.gamma, &r.gamma), ("beta", &f.beta, &r.beta)] {
            assert!(got.iter().all(|v| v.is_finite()), "{k}x{k} s{s}: {name} gradient not finite");
            let e = rel(got, want);
            eprintln!("{k}x{k} s{s}: {name} gradient rel error {e:.2e}");
            assert!(e < 1e-2, "{k}x{k} s{s}: {name} gradient rel error {e}");
        }
    }
}

/// The fp8 convolution: the e4m3 weight (scaled per output channel by a power of two) and the e4m3 output of the
/// BatchNorm add rounding, so the tolerances are those of 3 mantissa bits; the BatchNorm sees the scaled output and
/// must still produce the unscaled running statistics and gradients.
#[test]
fn fp8_forward_convolution_matches_f32() {
    let dev = Device::vulkan(Default::default()).autodiff();
    for (k, s) in [(3, 1), (3, 2), (1, 1)] {
        let f = run(&dev, true, true, k, s);
        let r = run(&dev, false, false, k, s);
        assert_eq!(f.x.0, DType::F16, "{k}x{k} s{s}: input gradient dtype");
        assert_eq!(f.w.0, DType::F16, "{k}x{k} s{s}: weight gradient dtype");
        // running statistics are of the unscaled convolution output (momentum 0.1)
        for (name, got, want) in [("running mean", &f.running.0, &r.running.0), ("running var", &f.running.1, &r.running.1)] {
            let e = rel(got, want);
            eprintln!("{k}x{k} s{s}: {name} rel error {e:.2e}");
            assert!(e < 8e-2, "{k}x{k} s{s}: {name} rel error {e}");
        }
        for (name, got, want) in [("x", &f.x.1, &r.x.1), ("w", &f.w.1, &r.w.1), ("gamma", &f.gamma, &r.gamma), ("beta", &f.beta, &r.beta)] {
            assert!(got.iter().all(|v| v.is_finite()), "{k}x{k} s{s}: {name} gradient not finite");
            let e = rel(got, want);
            eprintln!("{k}x{k} s{s}: {name} gradient rel error {e:.2e}");
            assert!(e < 8e-2, "{k}x{k} s{s}: {name} gradient rel error {e}");
        }
    }
}
