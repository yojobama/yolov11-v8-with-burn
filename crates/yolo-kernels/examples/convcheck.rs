// SPDX-License-Identifier: AGPL-3.0-or-later
//! Checks f32 conv2d forward, input gradient and weight gradient against an f64 host reference, for the conv shapes
//! of a YOLO detection head, in several memory layouts. Used to validate the local patches in `vendor/`.
//! Env: `CUBEK_F32_STAGE=f16|bf16`, `CONVCHECK_UP_SCALE=1e-7` (upstream gradient magnitude, for f16 underflow),
//! `CONVCHECK_SLICED_DY=1` (upstream gradient as a slice of a wider tensor).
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

fn main() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let mut worst = 0f64;
    // (batch, cin, cout, hw, k, stride)
    let shapes = [(8, 64, 64, 80, 1, 1), (8, 64, 64, 80, 3, 1), (8, 64, 64, 40, 1, 1), (4, 64, 64, 40, 3, 1), (4, 64, 64, 40, 1, 1), (4, 128, 64, 20, 3, 1), (4, 32, 64, 40, 3, 2), (4, 64, 16, 40, 3, 1)];
    // nhwc: input / upstream gradient are NHWC buffers seen as NCHW views, as produced by the fused BatchNorm kernels
    let layouts = [(false, false), (true, true), (true, false), (false, true)];
    for ((nhwc, up_nhwc), &(b, ci, co, hw, k, s)) in layouts.into_iter().flat_map(|l| shapes.iter().map(move |sh| (l, sh))) {
        let p = k / 2;
        let ho = (hw + 2 * p - k) / s + 1;
        let xv = lcg(b * ci * hw * hw, 3, 1.0);
        let wv = lcg(co * ci * k * k, 5, 0.1);
        // upstream gradient with a tiny scale, like real backward passes
        let up_scale: f32 = std::env::var("CONVCHECK_UP_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-4);
        let uv = lcg(b * co * ho * ho, 9, up_scale);
        let nchw_to_nhwc = |v: &[f32], c: usize, h: usize| -> Vec<f32> {
            let mut o = vec![0f32; v.len()];
            for n in 0..b {
                for ch in 0..c {
                    for i in 0..h * h {
                        o[(n * h * h + i) * c + ch] = v[(n * c + ch) * h * h + i];
                    }
                }
            }
            o
        };
        let x = if nhwc {
            Tensor::<4>::from_data(TensorData::new(nchw_to_nhwc(&xv, ci, hw), [b, hw, hw, ci]), &dev).permute([0, 3, 1, 2]).require_grad()
        } else {
            Tensor::<4>::from_data(TensorData::new(xv.clone(), [b, ci, hw, hw]), &dev).require_grad()
        };
        let w = Tensor::<4>::from_data(TensorData::new(wv.clone(), [co, ci, k, k]), &dev).require_grad();
        // CONVCHECK_SLICED_DY=1: the upstream gradient is a slice of a wider [B, C, 2*H*W] tensor (as for one level of the
        // concatenated detection head output), so its batch stride is not C*H*W
        let sliced = std::env::var_os("CONVCHECK_SLICED_DY").is_some();
        let up = if sliced && up_nhwc {
            // channel-contiguous rows, batch stride 2*H*W*C: one level of a concatenated [B, A, C] head gradient
            let mut wide = vec![0f32; b * 2 * ho * ho * co];
            let src = nchw_to_nhwc(&uv, co, ho);
            for n in 0..b {
                let dst = (n * 2 * ho * ho + ho * ho) * co;
                wide[dst..dst + ho * ho * co].copy_from_slice(&src[n * ho * ho * co..(n + 1) * ho * ho * co]);
            }
            Tensor::<3>::from_data(TensorData::new(wide, [b, 2 * ho * ho, co]), &dev)
                .narrow(1, ho * ho, ho * ho)
                .reshape([b, ho, ho, co])
                .permute([0, 3, 1, 2])
        } else if sliced {
            let mut wide = vec![0f32; b * co * 2 * ho * ho];
            for n in 0..b {
                for c in 0..co {
                    for i in 0..ho * ho {
                        wide[(n * co + c) * 2 * ho * ho + ho * ho + i] = uv[(n * co + c) * ho * ho + i];
                    }
                }
            }
            Tensor::<3>::from_data(TensorData::new(wide, [b, co, 2 * ho * ho]), &dev).narrow(2, ho * ho, ho * ho).reshape([b, co, ho, ho])
        } else if up_nhwc {
            Tensor::<4>::from_data(TensorData::new(nchw_to_nhwc(&uv, co, ho), [b, ho, ho, co]), &dev).permute([0, 3, 1, 2])
        } else {
            Tensor::<4>::from_data(TensorData::new(uv.clone(), [b, co, ho, ho]), &dev)
        };
        let y = burn::tensor::module::conv2d(x.clone(), w.clone(), None, ConvOptions::new([s, s], [p, p], [1, 1], 1));
        let g = if sliced && up_nhwc {
            // the detection head's path: [B, C, H, W] -> [B, C, HW] -> [B, HW, C], concatenated with other levels
            // along the anchor dim and consumed by elementwise loss terms; the backward pass hands the conv a slice
            // of the [B, A, C] gradient (channel-contiguous rows, batch stride A*C)
            let mut wide = vec![0f32; b * 2 * ho * ho * co];
            let src = nchw_to_nhwc(&uv, co, ho);
            for n in 0..b {
                let dst = (n * 2 * ho * ho) * co;
                wide[dst..dst + ho * ho * co].copy_from_slice(&src[n * ho * ho * co..(n + 1) * ho * ho * co]);
            }
            let up_wide = Tensor::<3>::from_data(TensorData::new(wide, [b, 2 * ho * ho, co]), &dev);
            let flat = y.clone().reshape([b, co, ho * ho]).swap_dims(1, 2);
            let other = Tensor::<3>::zeros([b, ho * ho, co], &dev);
            (Tensor::cat(vec![flat, other], 1) * up_wide).sum().backward()
        } else {
            (y.clone() * up).sum().backward()
        };
        let yv: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        let dx: Vec<f32> = x.grad(&g).unwrap().into_data().try_to_vec::<f32>().unwrap();
        let dw: Vec<f32> = w.grad(&g).unwrap().into_data().try_to_vec::<f32>().unwrap();

        let (mut ry, mut rdx, mut rdw) = (vec![0f64; yv.len()], vec![0f64; dx.len()], vec![0f64; dw.len()]);
        for n in 0..b {
            for o in 0..co {
                for oy in 0..ho {
                    for ox in 0..ho {
                        let yi = ((n * co + o) * ho + oy) * ho + ox;
                        let u = uv[yi] as f64;
                        let mut acc = 0f64;
                        for c in 0..ci {
                            for ky in 0..k {
                                for kx in 0..k {
                                    let (iy, ix) = ((oy * s + ky) as isize - p as isize, (ox * s + kx) as isize - p as isize);
                                    if iy < 0 || ix < 0 || iy >= hw as isize || ix >= hw as isize {
                                        continue;
                                    }
                                    let xi = ((n * ci + c) * hw + iy as usize) * hw + ix as usize;
                                    let wi = ((o * ci + c) * k + ky) * k + kx;
                                    acc += xv[xi] as f64 * wv[wi] as f64;
                                    rdx[xi] += u * wv[wi] as f64;
                                    rdw[wi] += u * xv[xi] as f64;
                                }
                            }
                        }
                        ry[yi] = acc;
                    }
                }
            }
        }
        let (ey, edx, edw) = (rel(&yv, &ry), rel(&dx, &rdx), rel(&dw, &rdw));
        worst = worst.max(ey).max(edx).max(edw);
        let name = |l: bool| if l { "nhwc" } else { "nchw" };
        println!("x {} dy {} b{b} ci{ci:4} co{co:4} hw{hw:3} k{k} s{s}: y {ey:.2e}  dx {edx:.2e}  dw {edw:.2e}", name(nhwc), name(up_nhwc));
    }
    println!("worst {worst:.2e}");
}
