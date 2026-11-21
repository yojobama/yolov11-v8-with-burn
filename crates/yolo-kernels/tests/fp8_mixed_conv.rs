// SPDX-License-Identifier: AGPL-3.0-or-later
//! fp8 training (phase 3a): convolutions with an e4m3 activation and an f16 weight or f16 output gradient (local
//! cubek-matmul patch: the e4m3 operand is converted to f16 while it is staged). Forward and weight gradient against
//! the direct f32 kernels on the same values. The weight gradient caught a local patch: cubek's implicit-GEMM wgrad
//! labelled its operands' dtypes the wrong way round (harmless while both were the same type).
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData, ops::ConvOptions};
use burn_cubecl::{
    CubeBackend, CubeDevice,
    kernel::conv::{ConvStrategy, conv_forward, conv_forward_out_dtype, conv_weight_backward},
    ops::into_data_sync,
    tensor::CubeTensor,
};

fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_vec(t: CubeTensor) -> Vec<f32> {
    into_data_sync(burn_cubecl::kernel::cast(t, DType::F32)).try_to_vec::<f32>().unwrap()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (*g as f64 - *w as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num / den).sqrt()
}

#[test]
fn e4m3_activation_with_f16_weight_and_gradient() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        burn_cubecl::kernel::cast(CubeBackend::float_from_data(TensorData::new(v, shape), &dev), dtype)
    };
    for (b, ci, co, k, s, hw) in [(2, 64, 48, 3, 1, 20), (2, 32, 64, 3, 2, 24), (2, 96, 64, 1, 1, 16)] {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let ho = (hw + 2 * (k / 2) - k) / s + 1;
        let (xs, ws, gs) = ([b, ci, hw, hw], [co, ci, k, k], [b, co, ho, ho]);
        let x8 = up(lcg(xs.iter().product(), 1, 2.0), xs, DType::F8E4M3);
        let w16 = up(lcg(ws.iter().product(), 2, 0.2), ws, DType::F16);
        let g16 = up(lcg(gs.iter().product(), 3, 1.0), gs, DType::F16);
        // references: the direct kernels in f32 on the same (already rounded) values
        let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
        let (x32, w32, g32) = (f32_of(&x8), f32_of(&w16), f32_of(&g16));
        let y_ref = to_vec(conv_forward(x32.clone(), w32, None, opt.clone(), ConvStrategy::Direct).unwrap());
        let dw_ref = to_vec(conv_weight_backward(x32, g32, ws.into(), opt.clone(), ConvStrategy::Direct).unwrap());

        let y = conv_forward_out_dtype::<2>(x8.clone(), w16.clone(), opt.clone(), DType::F16);
        assert_eq!(y.dtype, DType::F16);
        let e = rel(&to_vec(y), &y_ref);
        assert!(e < 2e-3, "{ci}->{co} {k}x{k} s{s}: forward rel error {e}");

        // the split-K kernel directly (no fallback)
        let dw = burn_cubecl::kernel::conv::conv_weight_backward_split(x8.clone(), g16.clone(), ws.into(), opt.clone())
            .unwrap_or_else(|e| panic!("{ci}->{co} {k}x{k} s{s}: split weight gradient rejected: {e:?}"));
        assert_eq!(dw.dtype, DType::F16);
        let e = rel(&to_vec(dw), &dw_ref);
        assert!(e < 2e-3, "{ci}->{co} {k}x{k} s{s} split: weight gradient rel error {e}");
        // the implicit GEMM directly, then whatever the autotuner picks (what the training op calls)
        for (name, strategy) in [("implicit", ConvStrategy::ImplicitGemm), ("autotune", ConvStrategy::Autotune)] {
            let dw = conv_weight_backward(x8.clone(), g16.clone(), ws.into(), opt.clone(), strategy)
                .unwrap_or_else(|e| panic!("{ci}->{co} {k}x{k} s{s}: weight gradient rejected: {e:?}"));
            assert_eq!(dw.dtype, DType::F16);
            let e = rel(&to_vec(dw), &dw_ref);
            assert!(e < 2e-3, "{ci}->{co} {k}x{k} s{s} {name}: weight gradient rel error {e}");
        }
        eprintln!("{ci}->{co} {k}x{k} s{s}: forward and weight gradient ok");
    }
}
