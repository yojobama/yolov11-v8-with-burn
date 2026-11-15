// SPDX-License-Identifier: AGPL-3.0-or-later
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use yolo_eval::nms::{NmsParams, non_max_suppression};

fn synthetic(nc: usize, n: usize) -> Vec<f32> {
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut v = vec![0.0; (4 + nc) * n];
    for i in 0..n {
        v[i] = rnd() * 640.0;
        v[n + i] = rnd() * 640.0;
        v[2 * n + i] = 10.0 + rnd() * 100.0;
        v[3 * n + i] = 10.0 + rnd() * 100.0;
        for c in 0..nc {
            v[(4 + c) * n + i] = if rnd() < 0.01 { rnd() } else { rnd() * 0.01 };
        }
    }
    v
}

fn bench(c: &mut Criterion) {
    let (nc, n) = (80, 8400);
    let pred = synthetic(nc, n);
    let p = NmsParams { conf_thres: 0.05, ..Default::default() };
    c.bench_function("nms_80cls_8400", |b| b.iter(|| non_max_suppression(black_box(&pred), nc, n, &p)));
}
criterion_group!(benches, bench);
criterion_main!(benches);
