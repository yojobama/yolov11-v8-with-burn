// SPDX-License-Identifier: AGPL-3.0-or-later
//! Each extra tiling of the matrix-unit (cmma) implicit-GEMM convolution that the local burn-cubecl patch offers to
//! autotune (`vendor/burn-cubecl/src/kernel/conv/mod.rs`, `PLANE_TILING_VARIANTS`) must compute the same forward,
//! input-gradient and weight-gradient results as the direct reference kernels. Autotune only measures speed, so a
//! wrong tiling would otherwise be picked whenever it is fastest.
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData, ops::ConvOptions};
use burn_cubecl::kernel::conv::{
    ConvStrategy, conv_data_backward, conv_forward, conv_weight_backward, double_buffer_variant_names,
    plane_tiling_variant_names, with_double_buffer_variant, with_plane_tiling_variant,
};
use burn_cubecl::{CubeBackend, CubeDevice, ops::into_data_sync, tensor::CubeTensor};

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
    let t = burn_cubecl::kernel::cast(t, DType::F32);
    into_data_sync(t).try_to_vec::<f32>().unwrap()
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

/// Whether a launch was refused because the tiling needs more shared memory than the device reports (pre.3 enforces
/// the budget; autotune skips such a candidate). Any other refusal is a bug.
fn over_budget<E: std::fmt::Debug>(e: &E) -> bool {
    format!("{e:?}").contains("Shared memory budget exceeded")
}

#[test]
fn every_cmma_tiling_variant_matches_the_direct_convolution() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, c_in, c_out, kernel, stride, size): a 3x3, a strided 3x3 and a pointwise conv; channel counts that
    // are not multiples of the stage widths, so the bounds checks are exercised too
    let shapes = [(2, 64, 48, 3, 1, 20), (2, 32, 64, 3, 2, 24), (2, 96, 64, 1, 1, 16), (1, 16, 32, 3, 1, 40)];
    let names = plane_tiling_variant_names();
    let mut checked = 0;
    let mut skipped = 0;
    for (b, ci, co, k, s, hw) in shapes {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let ho = (hw + 2 * (k / 2) - k) / s + 1;
        let (xs, ws, gs) = ([b, ci, hw, hw], [co, ci, k, k], [b, co, ho, ho]);
        let xv = lcg(xs.iter().product(), 1, 1.0);
        let wv = lcg(ws.iter().product(), 2, 0.2);
        let gv = lcg(gs.iter().product(), 3, 1.0);
        let (x, w, g) = (up(xv, xs, DType::F16), up(wv, ws, DType::F16), up(gv, gs, DType::F16));
        // f32 references from the direct kernels, on the same f16-rounded values
        let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
        let (x32, w32, g32) = (f32_of(&x), f32_of(&w), f32_of(&g));
        let y_ref = to_vec(conv_forward(x32.clone(), w32.clone(), None, opt.clone(), ConvStrategy::Direct).unwrap());
        let dw_ref = to_vec(conv_weight_backward(x32.clone(), g32.clone(), ws.into(), opt.clone(), ConvStrategy::Direct).unwrap());
        let dx_ref = (s == 1).then(|| {
            to_vec(conv_data_backward(g32.clone(), w32.clone(), xs.into(), opt.clone(), ConvStrategy::Direct).unwrap())
        });

        for (i, name) in names.iter().enumerate() {
            let ctx = format!("{name}, {ci}->{co} {k}x{k} s{s} {hw}px");
            let y = with_plane_tiling_variant(i, || {
                conv_forward(x.clone(), w.clone(), None, opt.clone(), ConvStrategy::ImplicitGemm)
            });
            match y {
                Ok(y) => {
                    let e = rel(&to_vec(y), &y_ref);
                    assert!(e < 2e-3, "{ctx}: forward rel error {e}");
                }
                Err(e) if over_budget(&e) => {
                    skipped += 1;
                    continue;
                }
                Err(e) => panic!("{ctx}: forward rejected: {e:?}"),
            }

            let dw = with_plane_tiling_variant(i, || {
                conv_weight_backward(x.clone(), g.clone(), ws.into(), opt.clone(), ConvStrategy::ImplicitGemm)
            })
            ;
            match dw {
                Ok(dw) => {
                    let e = rel(&to_vec(dw), &dw_ref);
                    assert!(e < 2e-3, "{ctx}: weight gradient rel error {e}");
                }
                Err(e) if over_budget(&e) => {
                    skipped += 1;
                    continue;
                }
                Err(e) => panic!("{ctx}: weight gradient rejected: {e:?}"),
            }

            if let Some(dx_ref) = &dx_ref {
                let dx = with_plane_tiling_variant(i, || {
                    conv_data_backward(g.clone(), w.clone(), xs.into(), opt.clone(), ConvStrategy::ImplicitGemm)
                })
                ;
                match dx {
                    Ok(dx) => {
                        let e = rel(&to_vec(dx), dx_ref);
                        assert!(e < 2e-3, "{ctx}: input gradient rel error {e}");
                    }
                    Err(e) if over_budget(&e) => {
                        skipped += 1;
                        continue;
                    }
                    Err(e) => panic!("{ctx}: input gradient rejected: {e:?}"),
                }
            }
            checked += 1;
        }
    }
    eprintln!("cmma tilings: {checked} fully checked, {skipped} skipped (over the shared-memory budget)");
    assert_eq!(checked + skipped, shapes.len() * names.len());
    assert!(checked >= skipped, "most tilings must fit the device: {checked} checked, {skipped} skipped");
}

/// The double-buffered implicit GEMM (local cubek-convolution patch) under each tiling autotune may give it.
#[test]
fn every_double_buffer_variant_matches_the_direct_convolution() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, c_in, c_out, kernel, stride, size): a 3x3, a strided 3x3 and a pointwise conv; channel counts that
    // are not multiples of the stage widths, so the bounds checks are exercised too
    let shapes = [(2, 64, 48, 3, 1, 20), (2, 32, 64, 3, 2, 24), (2, 96, 64, 1, 1, 16), (1, 16, 32, 3, 1, 40)];
    let names = double_buffer_variant_names();
    let (mut checked, mut rejected) = (0, 0);
    for (b, ci, co, k, s, hw) in shapes {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let ho = (hw + 2 * (k / 2) - k) / s + 1;
        let (xs, ws, gs) = ([b, ci, hw, hw], [co, ci, k, k], [b, co, ho, ho]);
        let xv = lcg(xs.iter().product(), 1, 1.0);
        let wv = lcg(ws.iter().product(), 2, 0.2);
        let gv = lcg(gs.iter().product(), 3, 1.0);
        let (x, w, g) = (up(xv, xs, DType::F16), up(wv, ws, DType::F16), up(gv, gs, DType::F16));
        // f32 references from the direct kernels, on the same f16-rounded values
        let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
        let (x32, w32, g32) = (f32_of(&x), f32_of(&w), f32_of(&g));
        let y_ref = to_vec(conv_forward(x32.clone(), w32.clone(), None, opt.clone(), ConvStrategy::Direct).unwrap());
        let dw_ref = to_vec(conv_weight_backward(x32.clone(), g32.clone(), ws.into(), opt.clone(), ConvStrategy::Direct).unwrap());
        let dx_ref = (s == 1).then(|| {
            to_vec(conv_data_backward(g32.clone(), w32.clone(), xs.into(), opt.clone(), ConvStrategy::Direct).unwrap())
        });

        for (i, name) in names.iter().enumerate() {
            let ctx = format!("{name}, {ci}->{co} {k}x{k} s{s} {hw}px");
            let y = with_double_buffer_variant(i, || {
                conv_forward(x.clone(), w.clone(), None, opt.clone(), ConvStrategy::ImplicitGemmDoubleBuffer)
            })
            ;
            match y {
                Ok(y) => {
                    let e = rel(&to_vec(y), &y_ref);
                    assert!(e < 2e-3, "{ctx}: forward rel error {e}");
                    checked += 1;
                }
                // a tiling the kernel cannot run (e.g. over the shared-memory budget): autotune skips it too
                Err(e) => {
                    assert!(over_budget(&e), "{ctx}: forward rejected: {e:?}");
                    eprintln!("{ctx}: forward rejected: {e:?}");
                    rejected += 1;
                }
            }

            let dw = with_double_buffer_variant(i, || {
                conv_weight_backward(x.clone(), g.clone(), ws.into(), opt.clone(), ConvStrategy::ImplicitGemmDoubleBuffer)
            })
            ;
            match dw {
                Ok(dw) => {
                    let e = rel(&to_vec(dw), &dw_ref);
                    assert!(e < 2e-3, "{ctx}: weight gradient rel error {e}");
                    checked += 1;
                }
                // a tiling the kernel cannot run (e.g. over the shared-memory budget): autotune skips it too
                Err(e) => {
                    assert!(over_budget(&e), "{ctx}: weight gradient rejected: {e:?}");
                    eprintln!("{ctx}: weight gradient rejected: {e:?}");
                    rejected += 1;
                }
            }

            if let Some(dx_ref) = &dx_ref {
                let dx = with_double_buffer_variant(i, || {
                    conv_data_backward(g.clone(), w.clone(), xs.into(), opt.clone(), ConvStrategy::ImplicitGemmDoubleBuffer)
                })
                ;
                match dx {
                    Ok(dx) => {
                        let e = rel(&to_vec(dx), dx_ref);
                        assert!(e < 2e-3, "{ctx}: input gradient rel error {e}");
                        checked += 1;
                    }
                    Err(e) => {
                        assert!(over_budget(&e), "{ctx}: input gradient rejected: {e:?}");
                        eprintln!("{ctx}: input gradient rejected: {e:?}");
                        rejected += 1;
                    }
                }
            }
        }
    }
    eprintln!("double buffer: {checked} results checked, {rejected} launches rejected");
    // The device reports 32 KiB of shared memory and pre.3 enforces it, so the double-buffered stages (twice the
    // memory) often do not fit: only budget refusals are allowed, and enough combinations must still run.
    assert!(checked >= 20, "{checked} checked, {rejected} rejected");
}

/// The stride-phase input gradient (local burn-cubecl patch: enabled on Vulkan with the cmma kernel) must match the
/// direct kernel for strided convolutions, including odd sizes where the phases differ in size.
#[test]
fn stride_phase_input_gradient_matches_the_direct_kernel() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, c_in, c_out, kernel, stride, size)
    for (b, ci, co, k, s, hw) in [(2, 32, 64, 3, 2, 24), (2, 16, 32, 3, 2, 25), (1, 64, 128, 3, 2, 40)] {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let ho = (hw + 2 * (k / 2) - k) / s + 1;
        let (xs, ws, gs) = ([b, ci, hw, hw], [co, ci, k, k], [b, co, ho, ho]);
        let w = up(lcg(ws.iter().product(), 2, 0.2), ws, DType::F16);
        let g = up(lcg(gs.iter().product(), 3, 1.0), gs, DType::F16);
        let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
        let want = to_vec(conv_data_backward(f32_of(&g), f32_of(&w), xs.into(), opt.clone(), ConvStrategy::Direct).unwrap());
        let got = burn_cubecl::kernel::conv::conv_data_backward_stride_phases(g, w, xs.into(), opt)
            .unwrap_or_else(|e| panic!("{ci}->{co} {k}x{k} s{s} {hw}px: stride phases rejected: {e:?}"));
        let e = rel(&to_vec(got), &want);
        assert!(e < 2e-3, "{ci}->{co} {k}x{k} s{s} {hw}px: rel error {e}");
    }
}

/// The split-K weight gradient (local burn-cubecl patch: the cmma tile matmul on Vulkan) must match the direct
/// kernel, including the early-layer shapes it is for: few channels and a long reduction over pixels.
#[test]
fn split_k_weight_gradient_matches_the_direct_kernel() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, c_in, c_out, kernel, stride, size)
    for (b, ci, co, k, s, hw) in [(4, 3, 16, 3, 2, 96), (4, 16, 32, 3, 2, 64), (4, 16, 16, 3, 1, 48), (2, 64, 64, 1, 1, 32)] {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        let ho = (hw + 2 * (k / 2) - k) / s + 1;
        let (xs, ws, gs) = ([b, ci, hw, hw], [co, ci, k, k], [b, co, ho, ho]);
        let x = up(lcg(xs.iter().product(), 1, 1.0), xs, DType::F16);
        let g = up(lcg(gs.iter().product(), 3, 1.0), gs, DType::F16);
        let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
        let want = to_vec(conv_weight_backward(f32_of(&x), f32_of(&g), ws.into(), opt.clone(), ConvStrategy::Direct).unwrap());
        let got = burn_cubecl::kernel::conv::conv_weight_backward_split(x, g, ws.into(), opt)
            .unwrap_or_else(|e| panic!("{ci}->{co} {k}x{k} s{s} {hw}px: split-K rejected: {e:?}"));
        let e = rel(&to_vec(got), &want);
        assert!(e < 2e-3, "{ci}->{co} {k}x{k} s{s} {hw}px: rel error {e}");
    }
}

/// The depthwise input gradient as a depthwise convolution with the flipped filter (local burn-cubecl patch) must
/// match the direct kernel: YOLO11's 3x3 / pad 1 shapes, a channel count that is not a multiple of the lane width,
/// an odd size, an unpadded 3x3 (flipped padding 2) and a 5x5.
#[test]
fn depthwise_input_gradient_matches_the_direct_kernel() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, channels, kernel, padding, size)
    for (b, c, k, p, hw) in [(2, 64, 3, 1, 40), (2, 80, 3, 1, 37), (1, 128, 3, 1, 20), (2, 32, 3, 0, 24), (2, 48, 5, 2, 21)] {
        let opt = ConvOptions::new([1, 1], [p, p], [1, 1], c);
        let ho = hw + 2 * p - k + 1;
        let (xs, ws, gs) = ([b, c, hw, hw], [c, 1, k, k], [b, c, ho, ho]);
        for dtype in [DType::F32, DType::F16] {
            let ctx = format!("{c}ch {k}x{k} p{p} {hw}px {dtype:?}");
            let w = up(lcg(ws.iter().product(), 2, 0.3), ws, dtype);
            let g = up(lcg(gs.iter().product(), 3, 1.0), gs, dtype);
            let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
            let want =
                to_vec(conv_data_backward(f32_of(&g), f32_of(&w), xs.into(), opt.clone(), ConvStrategy::Direct).unwrap());
            let got = burn_cubecl::kernel::conv::conv_data_backward_depthwise(g, w, xs.into(), opt.clone())
                .unwrap_or_else(|e| panic!("{ctx}: rejected: {e:?}"));
            let e = rel(&to_vec(got), &want);
            assert!(e < 2e-3, "{ctx}: rel error {e}");
        }
    }
}

/// The depthwise weight gradient with all taps in registers (local burn-cubecl patch) must match the direct kernel:
/// YOLO11's 3x3 / pad 1 shapes at batch 8, channel counts that leave lanes idle (80, 48), odd sizes, a strided
/// conv, an unpadded 3x3 and a 5x5; f32 and f16 inputs.
#[test]
fn depthwise_weight_gradient_matches_the_direct_kernel() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let up = |v: Vec<f32>, shape: [usize; 4], dtype: DType| {
        let t = CubeBackend::float_from_data(TensorData::new(v, shape), &dev);
        burn_cubecl::kernel::cast(t, dtype)
    };
    // (batch, channels, kernel, stride, padding, size)
    for (b, c, k, s, p, hw) in
        [(8, 64, 3, 1, 1, 80), (8, 80, 3, 1, 1, 40), (8, 256, 3, 1, 1, 20), (2, 48, 3, 2, 1, 37), (2, 32, 3, 1, 0, 24), (2, 48, 5, 1, 2, 21)]
    {
        let opt = ConvOptions::new([s, s], [p, p], [1, 1], c);
        let ho = (hw + 2 * p - k) / s + 1;
        let (xs, ws, gs) = ([b, c, hw, hw], [c, 1, k, k], [b, c, ho, ho]);
        for dtype in [DType::F32, DType::F16] {
            let ctx = format!("b{b} {c}ch {k}x{k} s{s} p{p} {hw}px {dtype:?}");
            let x = up(lcg(xs.iter().product(), 1, 1.0), xs, dtype);
            let g = up(lcg(gs.iter().product(), 3, 1.0), gs, dtype);
            let f32_of = |t: &CubeTensor| burn_cubecl::kernel::cast(t.clone(), DType::F32);
            let want =
                to_vec(conv_weight_backward(f32_of(&x), f32_of(&g), ws.into(), opt.clone(), ConvStrategy::Direct).unwrap());
            let got = burn_cubecl::kernel::conv::conv_weight_backward_depthwise_taps(x, g, ws.into(), opt.clone())
                .unwrap_or_else(|e| panic!("{ctx}: rejected: {e:?}"));
            let e = rel(&to_vec(got), &want);
            assert!(e < 2e-3, "{ctx}: rel error {e}");
        }
    }
}
