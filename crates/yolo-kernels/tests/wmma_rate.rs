// SPDX-License-Identifier: AGPL-3.0-or-later
//! Matrix-unit throughput: 16×16×16 multiply-accumulates on register-resident fragments, f16 vs e4m3 inputs (f32
//! accumulator), nothing else in the loop. A measurement, not a check: `cargo test --release --test wmma_rate --
//! --ignored --nocapture`.
use burn_cubecl::cubecl::{
    self, __private::Runtime, e4m3, prelude::*,
    wgpu::{WgpuDevice, WgpuRuntime},
};

#[cube(launch_unchecked)]
fn wmma_loop<T: Scalar>(a: &[T], b: &[T], out: &mut [f32], iters: u32) {
    let ma = cmma::Matrix::<T>::from_slice(cmma::MatrixIdent::A, 16usize, 16usize, 16usize, cmma::MatrixLayout::RowMajor, a, 16);
    let mb = cmma::Matrix::<T>::from_slice(cmma::MatrixIdent::B, 16usize, 16usize, 16usize, cmma::MatrixLayout::ColMajor, b, 16);
    // four independent accumulators, so consecutive instructions do not wait on each other
    let c0 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0);
    let c1 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0);
    let c2 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0);
    let c3 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0);
    for _ in 0..iters {
        cmma::execute(&ma, &mb, &c0, &c0);
        cmma::execute(&ma, &mb, &c1, &c1);
        cmma::execute(&ma, &mb, &c2, &c2);
        cmma::execute(&ma, &mb, &c3, &c3);
    }
    let o = CUBE_POS * 4 * 256;
    cmma::store(&mut out[o..o + 256], &c0, 16, cmma::MatrixLayout::RowMajor);
    cmma::store(&mut out[o + 256..o + 512], &c1, 16, cmma::MatrixLayout::RowMajor);
    cmma::store(&mut out[o + 512..o + 768], &c2, 16, cmma::MatrixLayout::RowMajor);
    cmma::store(&mut out[o + 768..o + 1024], &c3, 16, cmma::MatrixLayout::RowMajor);
}

#[test]
#[ignore]
fn matrix_unit_rate_f16_vs_e4m3() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let cubes = 32 * 64u32; // many workgroups per compute unit
    let plane = client.properties().hardware.plane_size_max;
    let run = |is_fp8: bool, iters: u32| -> f64 {
        let bytes = if is_fp8 { 256 } else { 512 };
        let a = client.create_from_slice(&vec![0x3cu8; bytes]);
        let b = client.create_from_slice(&vec![0x3cu8; bytes]);
        let out = client.empty(cubes as usize * 1024 * 4);
        let launch = |iters: u32| unsafe {
            let (a, b, out) = (a.clone(), b.clone(), out.clone());
            if is_fp8 {
                wmma_loop::launch_unchecked::<e4m3>(
                    &client, CubeCount::Static(cubes, 1, 1), CubeDim::new_1d(plane),
                    BufferArg::from_raw_parts(a, 256), BufferArg::from_raw_parts(b, 256),
                    BufferArg::from_raw_parts(out, cubes as usize * 1024), iters,
                )
            } else {
                wmma_loop::launch_unchecked::<burn::tensor::f16>(
                    &client, CubeCount::Static(cubes, 1, 1), CubeDim::new_1d(plane),
                    BufferArg::from_raw_parts(a, 256), BufferArg::from_raw_parts(b, 256),
                    BufferArg::from_raw_parts(out, cubes as usize * 1024), iters,
                )
            }
        };
        launch(iters); // compile and warm up
        cubecl::future::block_on(client.sync()).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..5 {
            launch(iters);
        }
        cubecl::future::block_on(client.sync()).unwrap();
        let secs = t.elapsed().as_secs_f64() / 5.0;
        // 2·16·16·16 flops per instruction, 4 per iteration, per workgroup
        2.0 * 4096.0 * 4.0 * iters as f64 * cubes as f64 / secs / 1e12
    };
    for iters in [256u32, 1024] {
        let (h, q) = (run(false, iters), run(true, iters));
        eprintln!("iters {iters}: f16 {h:.1} TFLOP/s, e4m3 {q:.1} TFLOP/s, ratio {:.2}", q / h);
    }
}
