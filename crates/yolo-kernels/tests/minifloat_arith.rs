// SPDX-License-Identifier: AGPL-3.0-or-later
//! Arithmetic on bf16 / e4m3 / e5m2 values (local cubecl-core `PromoteMinifloat` pass: computed in f32, each
//! operation rounded back to the narrow type), on a runtime-defined element type the way Burn's kernels use it.
//! Checked against the same operations on the host in f32, each result rounded to the type.
use burn_cubecl::cubecl::{
    self, __private::Runtime, e4m3, e5m2,
    ir::{ElemType, FloatKind},
    prelude::*,
    wgpu::{WgpuDevice, WgpuRuntime},
};

#[cube(launch_unchecked)]
fn arith_kernel<F: Float, N: Size>(
    a: &[Vector<F, N>],
    b: &[Vector<F, N>],
    fma_out: &mut [Vector<F, N>],
    max_out: &mut [Vector<F, N>],
    exp_out: &mut [Vector<F, N>],
    min_out: &mut [Vector<F, N>],
    #[define(F)] _dtype: ElemType,
) {
    let i = ABSOLUTE_POS;
    if i < fma_out.len() {
        let x = a[i];
        let y = b[i];
        fma_out[i] = x * y + x;
        max_out[i] = select_many(x.greater_than(&y), x, y);
        exp_out[i] = Vector::exp(x * Vector::new(F::new(0.25)));
        min_out[i] = select_many(x.less_than(&y), x, y);
    }
}

/// The narrow types: (element type, f32 -> narrow -> f32 rounding, encode to bytes, mantissa bits).
type Codec = (ElemType, fn(f32) -> f32, fn(&[f32]) -> Vec<u8>, fn(&[u8]) -> Vec<f32>, i32);

fn codecs() -> Vec<(&'static str, Codec)> {
    use burn::tensor::bf16;
    vec![
        (
            "bf16",
            (
                ElemType::Float(FloatKind::BF16),
                |v| bf16::from_f32(v).to_f32(),
                |v| v.iter().flat_map(|x| bf16::from_f32(*x).to_bits().to_le_bytes()).collect(),
                |b| b.chunks(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
                7,
            ),
        ),
        (
            "e4m3",
            (
                ElemType::Float(FloatKind::E4M3),
                |v| e4m3::from_f32(v).to_f32(),
                |v| v.iter().map(|x| e4m3::from_f32(*x).to_bits()).collect(),
                |b| b.iter().map(|x| e4m3::from_bits(*x).to_f32()).collect(),
                3,
            ),
        ),
        (
            "e5m2",
            (
                ElemType::Float(FloatKind::E5M2),
                |v| e5m2::from_f32(v).to_f32(),
                |v| v.iter().map(|x| e5m2::from_f32(*x).to_bits()).collect(),
                |b| b.iter().map(|x| e5m2::from_bits(*x).to_f32()).collect(),
                2,
            ),
        ),
    ]
}

#[test]
fn minifloat_arithmetic_matches_rounded_f32() {
    let client = <WgpuRuntime as Runtime>::client(&WgpuDevice::default());
    let n = 4096usize;
    let mut all = codecs();
    all.rotate_left(1); // fp8 first, bf16 last
    for (name, (elem, round, encode, decode, mant)) in all {
        // inputs exactly representable in the type, moderate magnitudes and both signs
        let a: Vec<f32> = (0..n).map(|i| round(((i * 7919 % 211) as f32 - 105.0) / 16.0)).collect();
        let b: Vec<f32> = (0..n).map(|i| round(((i * 104729 % 199) as f32 - 99.0) / 16.0)).collect();
        let size = elem.size();
        for lanes in [1usize, 4] {
            let outs: Vec<_> = (0..4).map(|_| client.empty(n * size)).collect();
            unsafe {
                arith_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static((n / lanes).div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    lanes,
                    BufferArg::from_raw_parts(client.create_from_slice(&encode(&a)), n),
                    BufferArg::from_raw_parts(client.create_from_slice(&encode(&b)), n),
                    BufferArg::from_raw_parts(outs[0].clone(), n),
                    BufferArg::from_raw_parts(outs[1].clone(), n),
                    BufferArg::from_raw_parts(outs[2].clone(), n),
                    BufferArg::from_raw_parts(outs[3].clone(), n),
                    elem,
                )
            };
            let got: Vec<Vec<f32>> = outs.into_iter().map(|o| decode(&client.read_one_unchecked(o))).collect();
            let ulp = |r: f32| if r == 0.0 { 0.0 } else { 2f32.powi(r.abs().log2().floor() as i32 - mant) };
            for i in 0..n {
                let (x, y) = (a[i], b[i]);
                let fma = round(round(x * y) + x);
                assert_eq!(got[0][i], fma, "{name} x{lanes}: {x} * {y} + {x}");
                assert_eq!(got[1][i], x.max(y), "{name} x{lanes}: max({x}, {y})");
                assert_eq!(got[3][i], if x < y { x } else { y }, "{name} x{lanes}: select({x} < {y})");
                let e = round((round(x * 0.25)).exp());
                // exp in f32 is approximate: allow one unit in the last place of the narrow type
                assert!((got[2][i] - e).abs() <= ulp(e), "{name} x{lanes}: exp({x} / 4) = {} vs {e}", got[2][i]);
            }
        }
        eprintln!("{name}: {n} values x 4 ops, vector sizes 1 and 4: ok");
    }
}
