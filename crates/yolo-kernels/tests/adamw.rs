// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::optim::{AdamWConfig, Optimizer};
use burn::tensor::{Device, Distribution, Tensor};
use yolo_kernels::optim::FusedAdamW;

fn rel_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
    let n = a.shape().num_elements();
    let (a, b) = (a.reshape([n]), b.reshape([n]));
    let scale = b.clone().abs().max().into_scalar::<f32>().max(1e-6);
    (a - b).abs().max().into_scalar::<f32>() / scale
}

fn compare<const D: usize>(shape: [usize; D], wd: f32) {
    let dev = Device::vulkan(Default::default());
    let reference = AdamWConfig::new().with_weight_decay(wd).build();
    let fused = FusedAdamW::default().with_weight_decay(wd);
    let init = Tensor::<D>::random(shape, Distribution::Normal(0.0, 0.5), &dev);
    let (mut p_ref, mut p_fused) = (init.clone(), init);
    let (mut s_ref, mut s_fused) = (None, None);

    for step in 0..6 {
        let grad = Tensor::<D>::random(shape, Distribution::Normal(0.0, 1.0), &dev);
        let lr = 0.01 / (1.0 + step as f64); // the learning rate changes between steps
        let (pr, sr) = reference.step(lr, p_ref, grad.clone(), s_ref);
        let (pf, sf) = fused.step(lr, p_fused, grad, s_fused);
        let (sr_, sf_) = (sr.clone().unwrap(), sf.clone().unwrap());
        assert_eq!(sr_.momentum.time, sf_.momentum.time);
        let dp = rel_diff(pf.clone(), pr.clone());
        let dm = rel_diff(sf_.momentum.moment_1, sr_.momentum.moment_1);
        let dv = rel_diff(sf_.momentum.moment_2, sr_.momentum.moment_2);
        assert!(dp < 1e-5 && dm < 1e-5 && dv < 1e-5, "{shape:?} wd {wd} step {step}: param {dp} m {dm} v {dv}");
        (p_ref, s_ref) = (pr, sr);
        (p_fused, s_fused) = (pf, sf);
    }
}

#[test]
fn matches_burn_adamw_over_several_steps() {
    compare([1], 5e-4);
    compare([7], 5e-4);
    compare([16, 3], 5e-4);
    compare([64, 32, 3, 3], 5e-4);
    compare([5, 1, 1, 1], 5e-4);
    compare([1000], 0.0); // no weight decay: the parameter must not be scaled at all
}
