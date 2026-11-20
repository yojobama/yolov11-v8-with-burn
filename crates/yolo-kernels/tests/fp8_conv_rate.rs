// SPDX-License-Identifier: AGPL-3.0-or-later
//! What fp8 activation storage would buy: the implicit-GEMM forward convolution at YOLOv8n shapes (batch 8,
//! 640 px), with f16 inputs vs e4m3 inputs read from memory (1 byte per value, e4m3 matrix units), single-stage and
//! double-buffered. A measurement: `cargo test --release --test fp8_conv_rate -- --ignored --nocapture`.
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData, ops::ConvOptions};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::conv::conv_forward_probe, tensor::CubeTensor};

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    sign * if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

fn codes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (s >> 33) as u8;
            0x20 + (r % 0x30) | (r & 0x80)
        })
        .collect()
}

fn to_vec(t: CubeTensor) -> Vec<f32> {
    let t = burn_cubecl::kernel::cast(t, DType::F32);
    burn_cubecl::ops::into_data_sync(t).try_to_vec::<f32>().unwrap()
}

fn bytes_tensor(dev: &CubeDevice, shape: [usize; 4], seed: u64) -> CubeTensor {
    // e4m3 codes with magnitudes 2^-3 .. 2^3 and both signs (no NaN, no subnormals)
    let v = codes(shape.iter().product(), seed);
    let t = <CubeBackend as burn::backend::ops::IntTensorOps<CubeBackend>>::int_from_data(TensorData::new(v, shape), dev);
    t
}

#[test]
#[ignore]
fn fp8_storage_conv_rate() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let shapes = [(16, 32, 3, 2, 320), (32, 32, 3, 1, 160), (64, 64, 3, 1, 80), (64, 128, 3, 2, 80), (128, 128, 3, 1, 40),
        (128, 256, 3, 2, 40), (256, 256, 3, 1, 20), (128, 64, 1, 1, 80), (256, 128, 1, 1, 40), (64, 80, 1, 1, 80)];
    let b = 8;
    let (mut tot, mut rows) = ([0f64; 4], Vec::new());
    for (ci, co, k, s, hw) in shapes {
        let opt = ConvOptions::new([s, s], [k / 2, k / 2], [1, 1], 1);
        // the same values both ways: e4m3 bytes, and f16 tensors of their decoded values (exact in f16)
        let dec = |shape: [usize; 4], seed: u64| {
            let v: Vec<f32> = codes(shape.iter().product(), seed).into_iter().map(e4m3_to_f32).collect();
            burn_cubecl::kernel::cast(CubeBackend::float_from_data(TensorData::new(v, shape), &dev), DType::F16)
        };
        let (x16, w16) = (dec([b, hw, hw, ci], 3), dec([co, k, k, ci], 4));
        let (x8, w8) = (bytes_tensor(&dev, [b, hw, hw, ci], 3), bytes_tensor(&dev, [co, k, k, ci], 4));
        let want = to_vec(conv_forward_probe::<2>(x16.clone(), w16.clone(), opt.clone(), DType::F16, false, false).unwrap());
        let got = to_vec(conv_forward_probe::<2>(x8.clone(), w8.clone(), opt.clone(), DType::F16, true, false).unwrap());
        let (mut num, mut den) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            num += (*g as f64 - *w as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        let rel = (num / den).sqrt();
        assert!(rel < 2e-3, "{ci}->{co} {k}x{k}: fp8 conv differs from the f16 conv on the same values: {rel}");
        let mut t = [0f64; 4];
        // f16 and fp8, single-stage, under the default tiling (variant None) and each autotune tiling variant
        let nv = burn_cubecl::kernel::conv::plane_tiling_variant_names().len();
        let configs: Vec<(bool, Option<usize>)> =
            [false, true].into_iter().flat_map(|f| std::iter::once((f, None)).chain((0..nv).map(move |v| (f, Some(v))))).collect();
        let _ = &mut t;
        for (fp8, variant) in configs {
            let j = if fp8 { 2 } else { 0 };
            let (x, w) = if fp8 { (x8.clone(), w8.clone()) } else { (x16.clone(), w16.clone()) };
            let run = || {
                let f = || conv_forward_probe::<2>(x.clone(), w.clone(), opt.clone(), DType::F16, fp8, false);
                match variant {
                    Some(v) => burn_cubecl::kernel::conv::with_plane_tiling_variant(v, f),
                    None => f(),
                }
            };
            let db = variant.map_or(-1, |v| v as i64);
            if let Err(e) = run() {
                eprintln!("{ci}->{co} {k}x{k} s{s} {hw}px fp8={fp8} variant={db}: rejected {e:?}");
                continue;
            }
            let _ = to_vec(run().unwrap());
            let it = 20;
            let t0 = std::time::Instant::now();
            let mut last = None;
            for _ in 0..it {
                last = Some(run().unwrap());
            }
            // reading the last output back waits for every launch before it on this stream
            let _ = burn_cubecl::ops::into_data_sync(last.unwrap());
            let _ = (j, t0);
        }
        for j in 0..4 {
            tot[j] += t[j];
        }
        rows.push(format!("{ci:>4}->{co:<4} {k}x{k} s{s} {hw:>3}px  f16 {:7.1}  f16+db {:7.1}  fp8 {:7.1}  fp8+db {:7.1} us", t[0], t[1], t[2], t[3]));
    }
    for r in rows {
        eprintln!("{r}");
    }
    eprintln!("total us: f16 {:.0}  f16+db {:.0}  fp8 {:.0}  fp8+db {:.0}", tot[0], tot[1], tot[2], tot[3]);
}
