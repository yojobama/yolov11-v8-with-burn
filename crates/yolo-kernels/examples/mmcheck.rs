// SPDX-License-Identifier: AGPL-3.0-or-later
//! Checks f32 matmuls (all lhs/rhs transpose combinations, several shapes) against an f64 host reference.
//! Used to validate the local `CUBEK_F32_STAGE` patch of cubek-matmul (f16/bf16 cooperative-matrix stages for f32).
use burn::prelude::*;

fn lcg(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    let dev = Device::vulkan(Default::default());
    let mut worst = 0f64;
    for &(m, k, n) in &[(64, 64, 64), (256, 576, 64), (4096, 64, 64), (64, 4096, 576), (100, 72, 48), (1600, 256, 64)] {
        for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
            let a = lcg(m * k, 1 + m as u64);
            let b = lcg(k * n, 7 + n as u64);
            // a is [m,k] (stored [k,m] when ta), b is [k,n] (stored [n,k] when tb)
            let at = if ta { Tensor::<2>::from_data(TensorData::new(a.clone(), [k, m]), &dev).transpose() } else { Tensor::<2>::from_data(TensorData::new(a.clone(), [m, k]), &dev) };
            let bt = if tb { Tensor::<2>::from_data(TensorData::new(b.clone(), [n, k]), &dev).transpose() } else { Tensor::<2>::from_data(TensorData::new(b.clone(), [k, n]), &dev) };
            let c: Vec<f32> = at.matmul(bt).into_data().try_to_vec::<f32>().unwrap();
            let ai = |i: usize, p: usize| if ta { a[p * m + i] } else { a[i * k + p] } as f64;
            let bi = |p: usize, j: usize| if tb { b[j * k + p] } else { b[p * n + j] } as f64;
            let (mut num, mut den) = (0f64, 0f64);
            for i in 0..m {
                for j in 0..n {
                    let r: f64 = (0..k).map(|p| ai(i, p) * bi(p, j)).sum();
                    num += (c[i * n + j] as f64 - r).powi(2);
                    den += r * r;
                }
            }
            let rel = (num / den).sqrt();
            worst = worst.max(rel);
            println!("m{m:5} k{k:5} n{n:4} ta {ta:5} tb {tb:5}: rel L2 {rel:.2e}");
        }
    }
    println!("worst {worst:.2e}");
}
