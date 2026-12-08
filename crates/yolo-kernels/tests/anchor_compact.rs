// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::prelude::*;
use burn::tensor::{FloatDType, TensorData};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32) / (1u64 << 24) as f32
}

fn check(dev: &Device, f16: bool) {
    let (b, nc, a, cap, thr) = (3usize, 5usize, 1000usize, 64usize, 0.995f32);
    let c = 4 + nc;
    let mut seed = 7u64;
    let mut v: Vec<f32> = (0..b * c * a).map(|_| lcg(&mut seed)).collect();
    // image 2 has every anchor above the threshold: overflow
    for j in 0..a {
        v[(2 * c + 4) * a + j] = 0.999;
    }
    let mut t = Tensor::<3>::from_data(TensorData::new(v.clone(), [b, c, a]), dev);
    if f16 {
        // the reference sees the f16-rounded values
        t = t.cast(FloatDType::F16);
        v = t.clone().cast(FloatDType::F32).into_data().to_vec().unwrap();
    }
    let out: Vec<f32> = yolo_kernels::anchor_compact(t, cap, thr).into_data().convert::<f32>().to_vec().unwrap();
    for i in 0..b {
        let kept: Vec<usize> = (0..a).filter(|&j| (4..c).map(|r| v[(i * c + r) * a + j]).fold(f32::MIN, f32::max) > thr).collect();
        let base = i * (cap + 1) * c;
        assert_eq!(out[base] as usize, kept.len(), "image {i}: count");
        for (slot, &j) in kept.iter().take(cap).enumerate() {
            for r in 0..c {
                assert_eq!(out[base + (1 + slot) * c + r], v[(i * c + r) * a + j], "image {i} slot {slot} row {r}");
            }
        }
    }
    assert!(out[2 * (cap + 1) * c] as usize > cap, "image 2 must overflow");
    assert!((out[0] as usize) > 0 && (out[0] as usize) <= cap, "image 0 should be a real compaction");
}

#[test]
fn compaction_matches_the_cpu_reference() {
    let dev = Device::vulkan(Default::default());
    check(&dev, false);
    check(&dev, true);
}
