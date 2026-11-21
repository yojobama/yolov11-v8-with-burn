// SPDX-License-Identifier: AGPL-3.0-or-later
//! Which global load width does the driver emit for a 16-byte vector read? A diagnostic for the SPIR-V backend (run
//! with `RADV_DEBUG=shaders` and count `global_load_b128` vs `global_load_b64`): `cargo test --release --test
//! vec_load -- --ignored --nocapture`.
use burn_cubecl::cubecl::{
    self, __private::Runtime, prelude::*,
    wgpu::{WgpuDevice, WgpuRuntime},
};

#[cube(launch_unchecked)]
fn copy_vec<T: Scalar, N: Size>(input: &[Vector<T, N>], output: &mut [Vector<T, N>]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

#[test]
#[ignore]
fn vec8_f16_load_width() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let n = 4096usize;
    let input = client.create_from_slice(&vec![0u8; n * 16]);
    let output = client.empty(n * 16);
    unsafe {
        copy_vec::launch_unchecked::<burn::tensor::f16>(
            &client,
            CubeCount::Static((n / 64) as u32, 1, 1),
            CubeDim::new_1d(64),
            8,
            BufferArg::from_raw_parts(input, n),
            BufferArg::from_raw_parts(output, n),
        );
    }
    cubecl::future::block_on(client.sync()).unwrap();
}

#[test]
#[ignore]
fn vec4_u32_load_width() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let n = 4096usize;
    let input = client.create_from_slice(&vec![0u8; n * 16]);
    let output = client.empty(n * 16);
    unsafe {
        copy_vec::launch_unchecked::<u32>(
            &client,
            CubeCount::Static((n / 64) as u32, 1, 1),
            CubeDim::new_1d(64),
            4,
            BufferArg::from_raw_parts(input, n),
            BufferArg::from_raw_parts(output, n),
        );
    }
    cubecl::future::block_on(client.sync()).unwrap();
}

/// Copy rates: 8 x f16 (two 64-bit accesses) against 4 x u32 (one 128-bit access), 256 MiB each way.
#[test]
#[ignore]
fn copy_rate_by_access_width() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let n = 8usize << 20; // 8M vectors of 16 bytes (128 MiB each way)
    let input = client.create_from_slice(&vec![1u8; n * 16]);
    let output = client.empty(n * 16);
    let mut time = |wide: bool| -> f64 {
        let launch = || unsafe {
            if wide {
                copy_vec::launch_unchecked::<u32>(&client, CubeCount::Static((n / 256) as u32, 1, 1), CubeDim::new_1d(256), 4,
                    BufferArg::from_raw_parts(input.clone(), n), BufferArg::from_raw_parts(output.clone(), n));
            } else {
                copy_vec::launch_unchecked::<burn::tensor::f16>(&client, CubeCount::Static((n / 256) as u32, 1, 1), CubeDim::new_1d(256), 8,
                    BufferArg::from_raw_parts(input.clone(), n), BufferArg::from_raw_parts(output.clone(), n));
            }
        };
        launch();
        cubecl::future::block_on(client.sync()).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..20 { launch(); }
        cubecl::future::block_on(client.sync()).unwrap();
        t.elapsed().as_secs_f64() / 20.0
    };
    for _ in 0..2 {
        let (a, b) = (time(false), time(true));
        let gb = 2.0 * (n * 16) as f64 / 1e9;
        eprintln!("8 x f16 (2 x b64): {:.0} us {:.0} GB/s    4 x u32 (b128): {:.0} us {:.0} GB/s", a * 1e6, gb / a, b * 1e6, gb / b);
    }
}
