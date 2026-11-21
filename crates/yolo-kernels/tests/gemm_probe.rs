// SPDX-License-Identifier: AGPL-3.0-or-later
//! One autotuned f16 matmul of a given shape (`GEMM_SHAPE=m,n,k`), repeated, for a GPU trace to time (`MESA_VK_TRACE=rgp
//! MESA_VK_TRACE_PER_SUBMIT=1`): the arbiter between the profiler's and the wall clock's timings (README round 30).
//! `cargo test --release --test gemm_probe -- --ignored --nocapture`.
use burn::backend::ops::FloatTensorOps;
use burn::tensor::{DType, TensorData};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::matmul::{MatmulStrategy, matmul}, ops::into_data_sync};
use std::time::Instant;

#[test]
#[ignore]
fn gemm_probe() {
    let shape: Vec<usize> =
        std::env::var("GEMM_SHAPE").unwrap_or_else(|_| "4096,4096,4096".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let (m, n, k) = (shape[0], shape[1], shape[2]);
    let dev = CubeDevice::vulkan(Default::default()).expect("vulkan device");
    let mk = |r: usize, c: usize, seed: u64, scale: f32| {
        let mut s = seed;
        let v: Vec<f32> = (0..r * c)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect();
        burn_cubecl::kernel::cast(CubeBackend::float_from_data(TensorData::new(v, [r, c]), &dev), DType::F16)
    };
    let (a, b) = (mk(m, k, 1, 0.5), mk(k, n, 2, 1.7 / (k as f32).sqrt()));
    let run = || matmul(a.clone(), b.clone(), None, MatmulStrategy::Autotune, DType::F16).unwrap();
    // is the result right? one element against the host
    {
        let out = into_data_sync(burn_cubecl::kernel::cast(run(), DType::F32)).to_vec::<f32>().unwrap();
        let (ah, bh) = (
            into_data_sync(burn_cubecl::kernel::cast(a.clone(), DType::F32)).to_vec::<f32>().unwrap(),
            into_data_sync(burn_cubecl::kernel::cast(b.clone(), DType::F32)).to_vec::<f32>().unwrap(),
        );
        for (i, j) in [(0usize, 0usize), (m / 2, n / 3), (m - 1, n - 1)] {
            let want: f32 = (0..k).map(|x| ah[i * k + x] * bh[x * n + j]).sum();
            eprintln!("c[{i},{j}] = {} (host {want})", out[i * n + j]);
        }
    }
    for _ in 0..3 {
        let _ = into_data_sync(run());
    }
    // 1: launches back to back, one synchronisation (what a model step does)
    let t = Instant::now();
    let mut last = None;
    for _ in 0..10 {
        last = Some(run());
    }
    let _ = into_data_sync(last.unwrap());
    let async_us = t.elapsed().as_secs_f64() / 10.0 * 1e6;
    // 2: every launch followed by a read-back of its result
    let mut times = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let _ = into_data_sync(run());
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // 3: a dependent chain (each product feeds the next), read back once: cannot overlap or be skipped
    if m == k {
        let steps = 10;
        let t = Instant::now();
        let mut x = run();
        for _ in 1..steps {
            x = matmul(x, b.clone(), None, MatmulStrategy::Autotune, DType::F16).unwrap();
        }
        let _ = into_data_sync(x);
        let chain_us = t.elapsed().as_secs_f64() / steps as f64 * 1e6;
        eprintln!("dependent chain of {steps}: {chain_us:.0} us per matmul ({:.1} TFLOP/s)", 2.0 * (m * n * k) as f64 / chain_us / 1e6);
    }
    // 4: fresh input buffers for every call (a copy), read back each time
    {
        let mut times = Vec::new();
        for _ in 0..6 {
            let a2 = burn_cubecl::kernel::cast(burn_cubecl::kernel::cast(a.clone(), DType::F32), DType::F16);
            let b2 = burn_cubecl::kernel::cast(burn_cubecl::kernel::cast(b.clone(), DType::F32), DType::F16);
            let t = Instant::now();
            let _ = into_data_sync(matmul(a2, b2, None, MatmulStrategy::Autotune, DType::F16).unwrap());
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        eprintln!("fresh inputs each call, read back: {:?} us", times.iter().map(|t| *t as u64).collect::<Vec<_>>());
    }
    // 5: consume the data (sum of the result on the host), so nothing can stay lazy
    {
        let mut times = Vec::new();
        for _ in 0..6 {
            let t = Instant::now();
            let out = into_data_sync(burn_cubecl::kernel::cast(run(), DType::F32)).to_vec::<f32>().unwrap();
            let s: f32 = out.iter().step_by(4099).sum();
            times.push((t.elapsed().as_secs_f64() * 1e6) as u64);
            assert!(s.is_finite());
        }
        eprintln!("result consumed on the host: {:?} us", times);
    }
    let flops = 2.0 * (m * n * k) as f64;
    eprintln!(
        "m{m} n{n} k{k}: back-to-back {async_us:.0} us ({:.1} TFLOP/s); with read-back {:.0} us ({:.1} TFLOP/s)",
        flops / async_us / 1e6,
        times[5],
        flops / times[5] / 1e6
    );
}
