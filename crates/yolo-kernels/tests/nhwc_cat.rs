// SPDX-License-Identifier: AGPL-3.0-or-later
//! Channel `cat` and copying `slice` of channel-last tensors (NCHW views of NHWC buffers, as convolutions return)
//! stay channel-last (local burn-cubecl patch, `CUBEK_NHWC_CAT`), and must give the same values as the default
//! path; mixed layouts fall back to it.
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData};
use burn_cubecl::{CubeBackend, CubeDevice, ops::into_data_sync, tensor::CubeTensor};

type B = CubeBackend;

fn vals(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.37 + seed).sin() * 100.0).round() / 8.0).collect()
}

fn to_vec(t: CubeTensor) -> Vec<f32> {
    into_data_sync(burn_cubecl::kernel::cast(t, DType::F32)).try_to_vec::<f32>().unwrap()
}

/// NCHW `[n, c, h, w]` reference values of an NHWC buffer.
fn nchw_of_nhwc(v: &[f32], [n, h, w, c]: [usize; 4]) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for ni in 0..n {
        for ci in 0..c {
            for y in 0..h {
                for x in 0..w {
                    out[((ni * c + ci) * h + y) * w + x] = v[((ni * h + y) * w + x) * c + ci];
                }
            }
        }
    }
    out
}

/// Channel concatenation of NCHW reference values.
fn cat_ref(parts: &[(Vec<f32>, usize)], n: usize, hw: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for ni in 0..n {
        for (v, c) in parts {
            out.extend_from_slice(&v[ni * c * hw..(ni + 1) * c * hw]);
        }
    }
    out
}

#[test]
fn channel_last_cat_and_slice_match_the_default_path() {
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let (n, h, w) = (2, 3, 5);
    for dtype in [DType::F32, DType::F16] {
        // channel-last inputs: NHWC buffers permuted to NCHW views
        let nhwc = |c: usize, seed: f32| {
            let v = vals(n * h * w * c, seed);
            let t = B::float_from_data(TensorData::new(v.clone(), [n, h, w, c]), &dev);
            let t = burn_cubecl::kernel::cast(t, dtype);
            (B::float_permute(t, &[0, 3, 1, 2]), nchw_of_nhwc(&v, [n, h, w, c]))
        };
        let (a, ar) = nhwc(8, 0.0);
        let (b, br) = nhwc(16, 1.0);
        let (c3, c3r) = nhwc(3, 2.0);
        let cv = vals(n * 4 * h * w, 3.0);
        let c = burn_cubecl::kernel::cast(B::float_from_data(TensorData::new(cv.clone(), [n, 4, h, w]), &dev), dtype);

        // all channel-last: NHWC result, values as the reference
        let out = B::float_cat(vec![a.clone(), b.clone(), c3.clone()], 1);
        assert_eq!(out.meta.strides()[1], 1, "{dtype:?}: cat output should be channel-last");
        assert_eq!(to_vec(out), cat_ref(&[(ar.clone(), 8), (br.clone(), 16), (c3r.clone(), 3)], n, h * w), "{dtype:?}: cat");

        // mixed layouts: default path, same values
        let out = B::float_cat(vec![a.clone(), c.clone()], 1);
        assert_eq!(to_vec(out), cat_ref(&[(ar.clone(), 8), (cv.clone(), 4)], n, h * w), "{dtype:?}: mixed cat");

        // a cat along another dim is untouched
        let out = B::float_cat(vec![a.clone(), a.clone()], 0);
        let mut want = ar.clone();
        want.extend_from_slice(&ar);
        assert_eq!(to_vec(out), want, "{dtype:?}: batch cat");

        // copying channel slice of a channel-last tensor (offset 3 channels: not aligned for a view)
        let s = B::float_slice(b.clone(), &[burn::tensor::Slice::new(0, None, 1), burn::tensor::Slice::new(3, Some(11), 1)]);
        assert_eq!(s.meta.strides()[1], 1, "{dtype:?}: slice copy should be channel-last");
        let mut want = Vec::new();
        for ni in 0..n {
            want.extend_from_slice(&br[(ni * 16 + 3) * h * w..(ni * 16 + 11) * h * w]);
        }
        assert_eq!(to_vec(s), want, "{dtype:?}: slice");

        // spatial slice of a channel-last tensor
        let s = B::float_slice(
            a.clone(),
            &[
                burn::tensor::Slice::new(1, Some(2), 1),
                burn::tensor::Slice::new(0, None, 1),
                burn::tensor::Slice::new(1, Some(3), 1),
                burn::tensor::Slice::new(2, Some(5), 1),
            ],
        );
        let mut want = Vec::new();
        for ci in 0..8 {
            for y in 1..3 {
                for x in 2..5 {
                    want.push(ar[((8 + ci) * h + y) * w + x]);
                }
            }
        }
        assert_eq!(to_vec(s), want, "{dtype:?}: spatial slice");
    }
}
