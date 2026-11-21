//! `infer <resnet50|mobilenet_v2> <batch 1|32> <f32|f16> [iters]`: inference latency / throughput, and the output
//! against the PyTorch (CPU, f32) reference for the same input.
use bench_common::*;
use bench_vision::*;
use burn::prelude::*;

macro_rules! run {
    ($m:ident, $device:expr, $x:expr, $dtype:expr) => {{
        let dtype = $dtype;
        let model = $m::Model::from_file(&weights(stringify!($m)), $device);
        let model = if dtype == "f16" { to_f16(model) } else { model };
        let first = model.forward($x.clone());
        let out = first.cast(burn::tensor::FloatDType::F32).into_data().to_vec::<f32>().unwrap();
        (out, Box::new(move |x: Tensor<4>| model.forward(x)) as Box<dyn Fn(Tensor<4>) -> Tensor<2>>)
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (name, batch, dtype) = (args[1].as_str(), args[2].parse::<usize>().unwrap(), args[3].as_str());
    let iters = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(50);
    let device = device(dtype);
    let dir = std::env::var("BENCH_ARTIFACTS").unwrap_or_else(|_| "/tmp/burn-artifacts/bench".into());
    let input = read_f32(&format!("{dir}/{name}_b{batch}_input.bin"));
    let reference = read_f32(&format!("{dir}/{name}_b{batch}_ref.bin"));
    let x = Tensor::<4>::from_data(TensorData::new(input, [batch, 3, 224, 224]), &device);
    let (out, f) = match (name, batch) {
        ("resnet50", 1) => run!(resnet50_b1, &device, x, dtype),
        ("resnet50", 32) => run!(resnet50_b32, &device, x, dtype),
        ("mobilenet_v2", 1) => run!(mobilenet_v2_b1, &device, x, dtype),
        ("mobilenet_v2", 32) => run!(mobilenet_v2_b32, &device, x, dtype),
        _ => panic!("unknown model/batch"),
    };
    let (max_abs, rel_l2) = compare(&out, &reference);
    let classes = reference.len() / batch;
    let top1 = |v: &[f32]| (0..batch).map(|b| v[b * classes..(b + 1) * classes].iter().enumerate().max_by(|a, c| a.1.partial_cmp(c.1).unwrap()).unwrap().0).collect::<Vec<_>>();
    let agree = top1(&out).iter().zip(top1(&reference)).filter(|(a, b)| *a == b).count();
    let t = measure(|| f(x.clone()), 10, iters);
    report(&[
        ("model", name.into()),
        ("mode", "infer".into()),
        ("dtype", dtype.into()),
        ("batch", batch.to_string()),
        ("latency_ms_median", format!("{:.3}", t.latency_ms_median)),
        ("latency_ms_min", format!("{:.3}", t.latency_ms_min)),
        ("throughput_ms_per_iter", format!("{:.3}", t.throughput_ms)),
        ("throughput_img_s", format!("{:.1}", batch as f64 * 1e3 / t.throughput_ms)),
        ("max_abs_diff", format!("{max_abs:.3e}")),
        ("rel_l2", format!("{rel_l2:.3e}")),
        ("top1_agree", format!("{agree}/{batch}")),
        ("sclk_mhz", format!("{:.0}", t.sclk_mhz)),
        ("vram_mib", format!("{:.0}", vram_used_mib().unwrap_or(0.0))),
    ]);
}
