// SPDX-License-Identifier: AGPL-3.0-or-later
//! Why fp8 convolutions were not faster inside the model (README round 27): one convolution shape, run the way the
//! model runs it, under one configuration per process (`G2_CONFIG`), for `CUBECL_DEBUG_OPTION=profile` to time.
//! `G2_SHAPE=ci,co,k,s,hw` (batch 8). A measurement: `cargo test --release --test fp8_conv_g2 -- --ignored`.
//!
//! Configurations: `burn_f16` (Burn's autotuned convolution, what the f16 model uses), `out_f16` / `out_fp8`
//! (`conv_forward_out_dtype` with f16 or e4m3 inputs, f16 output, what fp8 inference uses), `probe_f16` /
//! `probe_fp8` (round 24's probe, NHWC inputs, default tiling), `out_mixed` (e4m3 activation, f16 weight: fp8
//! training's forward), `wgrad_f16` / `wgrad_mixed` (the split-K weight gradient with an f16 or e4m3 input and an f16
//! output gradient).
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData, ops::ConvOptions};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::conv, tensor::CubeTensor};

fn up(dev: &CubeDevice, v: Vec<f32>, shape: [usize; 4], dtype: DType) -> CubeTensor {
    burn_cubecl::kernel::cast(CubeBackend::float_from_data(TensorData::new(v, shape), dev), dtype)
}

fn vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
#[ignore]
fn g2() {
    let cfg = std::env::var("G2_CONFIG").unwrap_or_else(|_| "out_fp8".into());
    let shape: Vec<usize> =
        std::env::var("G2_SHAPE").unwrap_or_else(|_| "64,64,3,1,80".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let (ci, co, k, s, hw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    let b = 8;
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
    let dt = if cfg.ends_with("fp8") || cfg.ends_with("mixed") || cfg == "out_mixed_to8" { DType::F8E4M3 } else { DType::F16 };
    // for `bw_wgrad_fp8` the activation is e4m3 (`dt`); `bw_dgrad_*` builds its own operands
    // as in the model: the activation is an NHWC buffer viewed as NCHW, the weight an NCHW parameter
    let x_nhwc = up(&dev, vals(b * hw * hw * ci, 1, 2.0), [b, hw, hw, ci], dt);
    let x = burn_cubecl::ops::permute_nhwc_to_nchw(x_nhwc.clone());
    let w = up(&dev, vals(co * ci * k * k, 2, 4.0), [co, ci, k, k], if cfg == "out_mixed" || cfg == "out_mixed_to8" { DType::F16 } else { dt });
    let run = || -> CubeTensor {
        match cfg.as_str() {
            "burn_f16" => conv::conv_forward(x.clone(), w.clone(), None, opt.clone(), conv::ConvStrategy::Autotune).unwrap(),
            "out_f16" | "out_fp8" | "out_mixed" => conv::conv_forward_out_dtype::<2>(x.clone(), w.clone(), opt.clone(), DType::F16),
            // f16 inputs, e4m3 output / e4m3 activation with an f16 weight, e4m3 output (is the GEMM output-bound?)
            "out_to8" | "out_mixed_to8" => conv::conv_forward_out_dtype::<2>(x.clone(), w.clone(), opt.clone(), DType::F8E4M3),
            "probe_f16" | "probe_fp8" => {
                let w_nhwc = burn_cubecl::kernel::into_contiguous(burn_cubecl::ops::permute_nchw_to_nhwc(w.clone()));
                let (xx, ww) = if dt == DType::F8E4M3 {
                    // the probe reads e4m3 bytes from U8 tensors
                    let re = |t: CubeTensor| CubeTensor { dtype: DType::U8, ..t };
                    (re(x_nhwc.clone()), re(w_nhwc))
                } else {
                    (x_nhwc.clone(), w_nhwc)
                };
                conv::conv_forward_probe::<2>(xx, ww, opt.clone(), DType::F16, dt == DType::F8E4M3, false).unwrap()
            }
            // backward GEMMs through the autotuner: `bw_dgrad_f16` (f16 gradient and weight), `bw_dgrad_fp8` (e5m2 gradient,
            // e4m3 weight), `bw_wgrad_f16`, `bw_wgrad_fp8` (e4m3 activation, e5m2 gradient)
            "bw_dgrad_f16" | "bw_dgrad_fp8" => {
                let ho = (hw + 2 * (k / 2) - k) / s + 1;
                let (gdt, wdt) = if cfg.ends_with("fp8") { (DType::F8E5M2, DType::F8E4M3) } else { (DType::F16, DType::F16) };
                let g = up(&dev, vals(b * co * ho * ho, 3, 1.0), [b, co, ho, ho], gdt);
                let w = up(&dev, vals(co * ci * k * k, 2, 4.0), [co, ci, k, k], wdt);
                conv::conv_data_backward::<2>(g, w, [b, ci, hw, hw].into(), opt.clone(), conv::ConvStrategy::Autotune).unwrap()
            }
            "bw_wgrad_f16" | "bw_wgrad_fp8" => {
                let ho = (hw + 2 * (k / 2) - k) / s + 1;
                let gdt = if cfg.ends_with("fp8") { DType::F8E5M2 } else { DType::F16 };
                let g = up(&dev, vals(b * co * ho * ho, 3, 1.0), [b, co, ho, ho], gdt);
                conv::conv_weight_backward::<2>(x.clone(), g, [co, ci, k, k].into(), opt.clone(), conv::ConvStrategy::Autotune).unwrap()
            }
            "wgrad_f16" | "wgrad_mixed" => {
                let ho = (hw + 2 * (k / 2) - k) / s + 1;
                // G2_GRAD=e5m2: the gradient is e5m2 (fp8 training), else f16
                let gdt = if std::env::var("G2_GRAD").is_ok_and(|v| v == "e5m2") { DType::F8E5M2 } else { DType::F16 };
                let g = up(&dev, vals(b * co * ho * ho, 3, 1.0), [b, co, ho, ho], gdt);
                conv::conv_weight_backward_split::<2>(x.clone(), g, [co, ci, k, k].into(), opt.clone())
                    .unwrap_or_else(|e| panic!("split-K weight gradient rejected: {e:?}"))
            }
            other => panic!("unknown G2_CONFIG {other}"),
        }
    };
    // tune / compile, then the timed launches (the profiler times each kernel)
    for _ in 0..3 {
        let _ = burn_cubecl::ops::into_data_sync(run());
    }
    for _ in 0..20 {
        let _ = run();
    }
    let _ = burn_cubecl::ops::into_data_sync(run());
    // wall clock with `client.sync()` (a discarded `into_data_sync` does not wait for the GPU): back-to-back launches
    let client = run().client.clone();
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let n = 20;
        for _ in 0..n {
            let _ = run();
        }
        burn_cubecl::cubecl::future::block_on(client.sync()).unwrap();
        eprintln!("WALL_US {:.1}", t.elapsed().as_secs_f64() / n as f64 * 1e6);
    }
}
