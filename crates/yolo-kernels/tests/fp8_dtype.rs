// SPDX-License-Identifier: AGPL-3.0-or-later
//! fp8 tensor dtypes (`FloatDType::F8E4M3` / `F8E5M2`, local Burn patches) through the Burn API on the Vulkan
//! device the trainer uses (fusion on): casts, a fused elementwise chain, the data-movement ops the YOLO blocks use
//! between convolutions, a reduction, and autodiff through a cast. References are the same computations in f32 on
//! the same (fp8-representable) values, rounded once to the type where the result is stored in it.
use burn::tensor::{Device, Distribution, FloatDType, Tensor, activation::silu};
use burn_cubecl::cubecl::{e4m3, e5m2};

fn vals<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap()
}

/// f32 -> type -> f32 on the host.
fn round(kind: FloatDType, v: f32) -> f32 {
    match kind {
        FloatDType::F8E4M3 => e4m3::from_f32(v).to_f32(),
        FloatDType::F8E5M2 => e5m2::from_f32(v).to_f32(),
        _ => v,
    }
}

fn close(kind: FloatDType, got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{kind:?} {what}: length");
    // the device and the host may round a value that lies within an f32 ulp of a tie differently: allow one fp8 step
    let mant = if kind == FloatDType::F8E4M3 { 3 } else { 2 };
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let ulp = if *w == 0.0 { 2f32.powi(-9) } else { 2f32.powi(w.abs().log2().floor() as i32 - mant) };
        assert!((g - w).abs() <= ulp, "{kind:?} {what}[{i}]: {g} vs {w}");
    }
}

#[test]
fn fp8_tensors_through_burn() {
    let dev = Device::vulkan(Default::default());
    for kind in [FloatDType::F8E4M3, FloatDType::F8E5M2] {
        // host data (a lazily generated random tensor read through two consumers is not one draw under fusion)
        let host = |seed: u64| {
            let mut st = seed;
            let v: Vec<f32> = (0..2 * 8 * 6 * 6)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 3.0
                })
                .collect();
            Tensor::<4>::from_data(burn::tensor::TensorData::new(v, [2, 8, 6, 6]), &dev)
        };
        let (x32, y32) = (host(1), host(2));
        let x = x32.clone().cast(kind);
        let y = y32.clone().cast(kind);
        assert_eq!(x.dtype(), kind.into(), "cast keeps the dtype");
        let (xv, yv) = (vals(x.clone()), vals(y.clone()));
        // cast: every value is the host rounding of the f32 input
        let x32v = vals(x32);
        close(kind, &xv, &x32v.iter().map(|v| round(kind, *v)).collect::<Vec<_>>(), "cast");

        // fused chain reading fp8 and writing fp8, computed in f32 in between (rounded once, at the final cast)
        let z = silu(x.clone().cast(FloatDType::F32) * 2.0 + y.clone().cast(FloatDType::F32) * 0.5 - 1.0).cast(kind);
        assert_eq!(z.dtype(), kind.into());
        let want: Vec<f32> = xv
            .iter()
            .zip(&yv)
            .map(|(a, b)| {
                let t = a * 2.0 + b * 0.5 - 1.0;
                round(kind, t / (1.0 + (-t).exp()))
            })
            .collect();
        close(kind, &vals(z), &want, "fused chain");

        // add, as a residual connection does
        let want: Vec<f32> = xv.iter().zip(&yv).map(|(a, b)| round(kind, a + b)).collect();
        close(kind, &vals(x.clone() + y.clone()), &want, "add");

        // data movement: cat, narrow, permute (exact)
        let c = Tensor::cat(vec![x.clone(), y.clone()], 1);
        assert_eq!(c.dims(), [2, 16, 6, 6]);
        let back = c.clone().narrow(1, 8, 8);
        close(kind, &vals(back), &yv, "cat + narrow");
        let p = x.clone().permute([0, 2, 3, 1]).permute([0, 3, 1, 2]);
        close(kind, &vals(p), &xv, "permute");

        // nearest upsample (each output is one input) and max pooling (exact)
        let up = burn::nn::interpolate::Interpolate2dConfig::new().with_scale_factor(Some([2.0, 2.0])).init().forward(x.clone());
        let upv = vals(up);
        for n in 0..2 {
            for ch in 0..8 {
                for i in 0..12 {
                    for j in 0..12 {
                        let o = ((n * 8 + ch) * 12 + i) * 12 + j;
                        let s = ((n * 8 + ch) * 6 + i / 2) * 6 + j / 2;
                        assert_eq!(upv[o], xv[s], "{kind:?} upsample");
                    }
                }
            }
        }
        let mp = burn::nn::pool::MaxPool2dConfig::new([3, 3]).with_strides([1, 1]).with_padding(burn::nn::PaddingConfig2d::Explicit(1, 1, 1, 1)).init().forward(x.clone());
        let mpv = vals(mp);
        for n in 0..2 {
            for ch in 0..8 {
                for i in 0..6usize {
                    for j in 0..6usize {
                        let mut m = f32::NEG_INFINITY;
                        for di in 0..3 {
                            for dj in 0..3 {
                                let (ii, jj) = (i as i64 + di - 1, j as i64 + dj - 1);
                                if (0..6).contains(&ii) && (0..6).contains(&jj) {
                                    m = m.max(xv[((n * 8 + ch) * 6 + ii as usize) * 6 + jj as usize]);
                                }
                            }
                        }
                        assert_eq!(mpv[((n * 8 + ch) * 6 + i) * 6 + j], m, "{kind:?} max pool");
                    }
                }
            }
        }

        // reduction (accumulated in f32, the sum stored in the type)
        let s: f32 = xv.iter().sum();
        let got = vals(x.clone().sum())[0];
        assert!((got - round(kind, s)).abs() <= 2f32.powi(s.abs().log2().floor() as i32 - 1), "{kind:?} sum {got} vs {s}");

        eprintln!("{kind:?}: cast, fused chain, add, cat/narrow/permute, upsample, max pool, sum: ok");
    }
}

#[test]
fn autodiff_through_fp8() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let w = Tensor::<2>::random([16, 16], Distribution::Normal(0.0, 1.0), &dev).require_grad();
    // the activation is stored in fp8 between two f32 operations; the gradient flows back through the cast
    let a = (w.clone() * 3.0).cast(FloatDType::F8E4M3);
    let loss = (a.cast(FloatDType::F32) * 2.0).sum();
    let g = w.grad(&loss.backward()).unwrap();
    let gv = g.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
    // d/dw of sum(2 * 3w) = 6 everywhere (the gradient is cast back through fp8 and then to f32: 6 is exact)
    assert!(gv.iter().all(|v| *v == 6.0), "gradient {:?}", &gv[..4]);
}
