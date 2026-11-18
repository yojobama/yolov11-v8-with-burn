// SPDX-License-Identifier: AGPL-3.0-or-later
//! Large uploads through the second Vulkan queue (local cubecl-wgpu patch, `CUBECL_WGPU_UPLOAD_QUEUE`) must land
//! intact and in stream order: uploads larger than the 1 MiB threshold, more of them than the 3 landing slots,
//! each followed by GPU work that reads it and overwrites the previous result's memory.
//!
//! Run with the second queue: `RADV_PERFTEST=transfer_queue CUBECL_WGPU_UPLOAD_QUEUE=transfer cargo test -p
//! yolo-kernels --test upload_queue -- --nocapture` (stderr then says "uploads ... go through the second queue").
//! Without those variables it checks the ordinary upload path.
use burn::tensor::{Device, Int, Tensor, TensorCreationOptions, TensorData, DType};

#[test]
fn large_uploads_arrive_intact_and_in_order() {
    let dev = Device::vulkan(Default::default());
    let n = 3 * 640 * 640 * 2; // 2.4 MB of u8, above the threshold
    let mut acc: Option<Tensor<1>> = None;
    let mut want_acc = vec![0f64; 4];
    for round in 0..8u32 {
        let bytes: Vec<u8> = (0..n).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(round * 7919) >> 13) as u8).collect();
        let opts = TensorCreationOptions::new(dev.clone()).with_dtype(DType::U8);
        let t = Tensor::<1, Int>::from_data(TensorData::new(bytes.clone(), [n]), opts);
        // exact check of this upload
        let got: Vec<u8> = t.clone().into_data().convert::<u8>().try_to_vec::<u8>().unwrap();
        assert!(got == bytes, "round {round}: upload differs");
        // GPU work depending on the upload, chained across rounds (no readback in between)
        let f = t.float();
        let part = Tensor::cat(
            vec![f.clone().sum(), f.clone().max(), f.clone().narrow(0, 0, 1), f.narrow(0, n - 1, 1)],
            0,
        );
        acc = Some(match acc {
            Some(a) => a + part,
            None => part,
        });
        want_acc[0] += bytes.iter().map(|&b| b as f64).sum::<f64>();
        want_acc[1] += *bytes.iter().max().unwrap() as f64;
        want_acc[2] += bytes[0] as f64;
        want_acc[3] += bytes[n - 1] as f64;
    }
    let got: Vec<f32> = acc.unwrap().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    for (k, (g, w)) in got.iter().zip(&want_acc).enumerate() {
        assert!((*g as f64 - w).abs() <= 1e-5 * w.abs().max(1.0), "accumulated item {k}: {g} vs {w}");
    }
}
