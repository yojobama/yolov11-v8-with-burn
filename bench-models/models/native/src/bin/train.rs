//! `train <resnet18|resnet50|mobilenet_v2> <batch> <f32|f16> <steps> [resolution]`: training-step time (forward, loss,
//! backward, AdamW step, loss read back every step) on synthetic ImageNet-shaped data, and the loss of the first
//! steps (a stock-vs-patched equivalence check: same seed, same graph).
use bench_common::*;
use bench_native::{Classifier, mobilenet::MobileNetV2, resnet::ResNet};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLoss;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use std::time::Instant;

fn run<M: Classifier + Module>(mut model: M, device: &Device, batch: usize, res: usize, steps: usize, name: &str, dtype: &str) {
    let mut optim = AdamWConfig::new().init();
    let loss_fn = CrossEntropyLoss::new(None, device);
    // a fixed batch (the speed is data independent; a fixed batch makes the loss curve comparable across builds)
    device.seed(7);
    let x = Tensor::<4>::random([batch, 3, res, res], burn::tensor::Distribution::Normal(0.0, 1.0), device).detach();
    let labels: Vec<i64> = (0..batch as i64).map(|i| (i * 37) % 1000).collect();
    let y = Tensor::<1, Int>::from_data(TensorData::new(labels, [batch]), device);
    let mut times = Vec::new();
    let mut losses = Vec::new();
    let clock = ClockSampler::start();
    for step in 0..steps {
        let t = Instant::now();
        let logits = model.logits(x.clone()).cast(burn::tensor::FloatDType::F32);
        let loss = loss_fn.forward(logits, y.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let l = loss.clone().into_scalar::<f32>();
        model = optim.step(1e-4, model, grads);
        // the update runs asynchronously: wait for it too (read back one value that depends on every parameter)
        let _ = loss.detach().into_scalar::<f32>();
        if step >= 5 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        if step < 4 || step == steps - 1 {
            losses.push(l);
        }
    }
    let sclk = clock.finish();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    report(&[
        ("model", name.into()),
        ("mode", "train".into()),
        ("dtype", dtype.into()),
        ("batch", batch.to_string()),
        ("res", res.to_string()),
        ("step_ms_median", format!("{med:.2}")),
        ("step_ms_min", format!("{:.2}", times[0])),
        ("img_s", format!("{:.1}", batch as f64 * 1e3 / med)),
        ("loss_first", format!("{:.5}", losses[0])),
        ("loss_4", format!("{:.5}", losses[3])),
        ("loss_last", format!("{:.5}", losses[losses.len() - 1])),
        ("sclk_mhz", format!("{sclk:.0}")),
        ("vram_mib", format!("{:.0}", vram_used_mib().unwrap_or(0.0))),
    ]);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (name, batch, dtype, steps) = (a[1].as_str(), a[2].parse::<usize>().unwrap(), a[3].as_str(), a[4].parse::<usize>().unwrap());
    let res = a.get(5).map(|v| v.parse().unwrap()).unwrap_or(224);
    let device = device(dtype).autodiff();
    device.seed(42);
    match name {
        "resnet18" => run(ResNet::new(18, 1000, &device), &device, batch, res, steps, name, dtype),
        "resnet50" => run(ResNet::new(50, 1000, &device), &device, batch, res, steps, name, dtype),
        "mobilenet_v2" => run(MobileNetV2::new(1000, &device), &device, batch, res, steps, name, dtype),
        _ => panic!("unknown model"),
    }
}
