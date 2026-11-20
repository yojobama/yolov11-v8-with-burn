// SPDX-License-Identifier: AGPL-3.0-or-later
//! The device clock and mixed-precision dot product of the local CubeCL patches (`read_device_clock`,
//! `dot_mix_acc32`), run directly on a wgpu client. On a device without the extensions the same kernels compile to
//! the fallbacks (the clock then reads 0 and the clock test fails, which is the point of it).
use burn_cubecl::cubecl::{
    self,
    __private::Runtime,
    prelude::*,
    wgpu::{WgpuDevice, WgpuRuntime},
};

#[cube(launch_unchecked)]
fn clock_kernel(out: &mut [u64], scratch: &mut [u32], iters: u32) {
    let t0 = read_device_clock();
    let mut x = ABSOLUTE_POS as u32;
    for _ in 0..iters {
        x = x * 1664525u32 + 1013904223u32;
    }
    scratch[ABSOLUTE_POS] = x;
    let t1 = read_device_clock();
    out[ABSOLUTE_POS] = t1 - t0;
}

/// Device clock deltas grow with the work between the two reads.
#[test]
fn device_clock_measures_work() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let run = |iters: u32| -> u64 {
        let n = 256usize;
        let out = client.empty(n * 8);
        let scratch = client.empty(n * 4);
        unsafe {
            clock_kernel::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                BufferArg::from_raw_parts(out.clone(), n),
                BufferArg::from_raw_parts(scratch, n),
                iters,
            )
        };
        let bytes = client.read_one_unchecked(out);
        let v = u64::from_bytes(&bytes);
        let mut v = v.to_vec();
        v.sort();
        v[n / 2]
    };
    let (short, long) = (run(1_000), run(100_000));
    eprintln!("device clock: 1e3 iterations {short} ticks, 1e5 iterations {long} ticks");
    assert!(long > 0, "the device clock reads 0 (no VK_KHR_shader_clock?)");
    assert!(long > short * 10, "1e5 iterations ({long}) should take far longer than 1e3 ({short})");
}

#[cube(launch_unchecked)]
fn dot_kernel<F: Float>(a: &[Vector<F, Const<2>>], b: &[Vector<F, Const<2>>], acc: &[f32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = dot_mix_acc32(a[ABSOLUTE_POS], b[ABSOLUTE_POS], acc[ABSOLUTE_POS]);
    }
}

/// `acc + a·b` for 2 × f16 and 2 × bf16, against the f64 sum of the exactly widened inputs.
#[test]
fn mixed_dot_matches_the_widened_sum() {
    use burn::tensor::{bf16, f16};
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let n = 4096usize;
    let vals: Vec<f32> = (0..2 * n).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 97.0).collect();
    let vals_b: Vec<f32> = (0..2 * n).map(|i| ((i * 104729 % 1999) as f32 - 999.0) / 113.0).collect();
    let acc: Vec<f32> = (0..n).map(|i| (i % 37) as f32 - 18.5).collect();
    fn check(kind: &str, a: &[f32], b: &[f32], acc: &[f32], got: &[f32]) {
        let mut worst = 0f64;
        for i in 0..acc.len() {
            let r = acc[i] as f64 + a[2 * i] as f64 * b[2 * i] as f64 + a[2 * i + 1] as f64 * b[2 * i + 1] as f64;
            let scale = r.abs().max(1.0);
            worst = worst.max((got[i] as f64 - r).abs() / scale);
        }
        eprintln!("{kind}: worst relative error {worst:e}");
        assert!(worst < 1e-5, "{kind}: worst relative error {worst:e}");
    }
    let acc_h = client.create_from_slice(f32::as_bytes(&acc));
    // f16
    let a16: Vec<f16> = vals.iter().map(|&v| f16::from_f32(v)).collect();
    let b16: Vec<f16> = vals_b.iter().map(|&v| f16::from_f32(v)).collect();
    let out = client.empty(n * 4);
    unsafe {
        dot_kernel::launch_unchecked::<f16>(
            &client,
            CubeCount::Static((n as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(client.create_from_slice(f16::as_bytes(&a16)), n),
            BufferArg::from_raw_parts(client.create_from_slice(f16::as_bytes(&b16)), n),
            BufferArg::from_raw_parts(acc_h.clone(), n),
            BufferArg::from_raw_parts(out.clone(), n),
        )
    };
    let got = f32::from_bytes(&client.read_one_unchecked(out)).to_vec();
    let (a, b): (Vec<f32>, Vec<f32>) = (a16.iter().map(|v| v.to_f32()).collect(), b16.iter().map(|v| v.to_f32()).collect());
    check("f16", &a, &b, &acc, &got);
    // bf16
    let a16: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let b16: Vec<bf16> = vals_b.iter().map(|&v| bf16::from_f32(v)).collect();
    let out = client.empty(n * 4);
    unsafe {
        dot_kernel::launch_unchecked::<bf16>(
            &client,
            CubeCount::Static((n as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(client.create_from_slice(bf16::as_bytes(&a16)), n),
            BufferArg::from_raw_parts(client.create_from_slice(bf16::as_bytes(&b16)), n),
            BufferArg::from_raw_parts(acc_h, n),
            BufferArg::from_raw_parts(out.clone(), n),
        )
    };
    let got = f32::from_bytes(&client.read_one_unchecked(out)).to_vec();
    let (a, b): (Vec<f32>, Vec<f32>) = (a16.iter().map(|v| v.to_f32()).collect(), b16.iter().map(|v| v.to_f32()).collect());
    check("bf16", &a, &b, &acc, &got);
}
