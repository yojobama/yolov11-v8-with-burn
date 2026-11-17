// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::grad_clipping::GradientClippingConfig;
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
    compare_clipped(shape, wd, 0.0);
}

/// `max_norm > 0`: the reference clips each gradient with Burn's `GradientClipping::Norm` before its AdamW step.
fn compare_clipped<const D: usize>(shape: [usize; D], wd: f32, max_norm: f32) {
    let dev = Device::vulkan(Default::default());
    let reference = AdamWConfig::new().with_weight_decay(wd).build();
    let fused = FusedAdamW { max_norm, ..FusedAdamW::default().with_weight_decay(wd) };
    let clip = GradientClippingConfig::Norm(max_norm).init();
    let init = Tensor::<D>::random(shape, Distribution::Normal(0.0, 0.5), &dev);
    let (mut p_ref, mut p_fused) = (init.clone(), init);
    let (mut s_ref, mut s_fused) = (None, None);

    for step in 0..6 {
        let grad = Tensor::<D>::random(shape, Distribution::Normal(0.0, 1.0), &dev);
        let lr = 0.01 / (1.0 + step as f64); // the learning rate changes between steps
        let g_ref = if max_norm > 0.0 { clip.clip_gradient(grad.clone()) } else { grad.clone() };
        let (pr, sr) = reference.step(lr, p_ref, g_ref, s_ref);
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

#[test]
fn fused_norm_clipping_matches_burn_clipping() {
    // gradients ~N(0,1): small tensors have a norm below 10 (not clipped), large ones far above (clipped);
    // [256, 256, 3, 3] uses the maximum number of partial sums
    compare_clipped([3], 5e-4, 10.0);
    compare_clipped([7, 5], 5e-4, 10.0);
    compare_clipped([64, 32, 3, 3], 5e-4, 10.0);
    compare_clipped([256, 256, 3, 3], 5e-4, 10.0);
    compare_clipped([1000], 0.0, 1.0);
}


/// A gradient scaled by the loss scale gives the same step as the unscaled gradient (with and without clipping), on
/// both the single-workgroup path (small tensors) and the two-kernel path.
#[test]
fn loss_scaled_gradients_are_unscaled_before_clipping_and_update() {
    use yolo_kernels::optim::LossScale;
    let dev = Device::vulkan(Default::default());
    for (shape, max_norm) in [([7usize, 5], 0.0f32), ([7, 5], 1.0), ([300, 200], 0.0), ([300, 200], 10.0)] {
        let plain = FusedAdamW { max_norm, ..FusedAdamW::default() };
        let scaled = FusedAdamW { max_norm, ..FusedAdamW::default().with_loss_scale(LossScale::new(1024.0)) };
        let init = Tensor::<2>::random(shape, Distribution::Normal(0.0, 0.5), &dev);
        let grad = Tensor::<2>::random(shape, Distribution::Normal(0.0, 1.0), &dev);
        let (pa, _) = plain.step(0.01, init.clone(), grad.clone(), None);
        let (pb, _) = scaled.step(0.01, init, grad.mul_scalar(1024.0), None);
        let d = rel_diff(pb, pa);
        assert!(d < 1e-5, "{shape:?} max_norm {max_norm}: {d}");
        assert_eq!(scaled.loss_scale.take_overflow().unwrap().into_scalar::<f32>(), 0.0);
    }
}

/// A non-finite gradient leaves the parameter and moments unchanged and is counted in the overflow flag.
#[test]
fn non_finite_gradients_skip_the_tensor_and_are_counted() {
    use yolo_kernels::optim::LossScale;
    let dev = Device::vulkan(Default::default());
    let opt = FusedAdamW::default().with_loss_scale(LossScale::new(256.0));
    for n in [10usize, 40_000] {
        let init = Tensor::<1>::random([n], Distribution::Normal(0.0, 0.5), &dev);
        let mut g = vec![0.5f32; n];
        g[n / 2] = if n == 10 { f32::INFINITY } else { f32::NAN };
        let grad = Tensor::<1>::from_data(burn::tensor::TensorData::new(g, [n]), &dev);
        let (p, s) = opt.step(0.01, init.clone(), grad, None);
        assert_eq!(rel_diff(p, init), 0.0, "n {n}: parameter changed");
        assert_eq!(s.unwrap().momentum.moment_1.abs().max().into_scalar::<f32>(), 0.0);
    }
    // a finite step in between does not add to the count
    let (_, _) = opt.step(0.01, Tensor::<1>::zeros([4], &dev), Tensor::<1>::ones([4], &dev), None);
    assert_eq!(opt.loss_scale.take_overflow().unwrap().into_scalar::<f32>(), 2.0);
}

/// Mixed precision: an f16 parameter with f16 gradients follows the f32 reference through its f32 master weight
/// (kept in the optimiser state); the returned f16 parameter is the master rounded to f16.
#[test]
fn f16_parameter_with_f32_master_matches_f32_reference() {
    use burn::tensor::{DType, FloatDType};
    let dev = Device::vulkan(Default::default());
    for shape in [[7usize, 5], [300, 200]] {
        let opt = FusedAdamW { max_norm: 10.0, ..FusedAdamW::default().with_weight_decay(5e-4) };
        let init = Tensor::<2>::random(shape, Distribution::Normal(0.0, 0.5), &dev).cast(FloatDType::F16).cast(FloatDType::F32);
        let (mut p32, mut s32) = (init.clone(), None);
        let (mut p16, mut s16) = (init.cast(FloatDType::F16), None);
        for step in 0..5 {
            let grad = Tensor::<2>::random(shape, Distribution::Normal(0.0, 1.0), &dev).cast(FloatDType::F16);
            let lr = 0.01 / (1.0 + step as f64);
            (p32, s32) = opt.step(lr, p32, grad.clone().cast(FloatDType::F32), s32);
            (p16, s16) = opt.step(lr, p16, grad, s16);
            assert_eq!(p16.dtype(), DType::F16);
            let master = s16.as_ref().unwrap().master.clone().expect("f32 master weight");
            assert_eq!(master.dtype(), DType::F32);
            let d = rel_diff(master.clone(), p32.clone());
            assert!(d < 1e-5, "{shape:?} step {step}: master vs f32 {d}");
            let dc = rel_diff(p16.clone().cast(FloatDType::F32), master.cast(FloatDType::F16).cast(FloatDType::F32));
            // within one f16 ulp (2^-11 relative): the in-kernel conversion and Burn's cast kernel may round differently
            assert!(dc < 5e-4, "{shape:?} step {step}: f16 copy vs rounded master {dc}");
        }
        assert!(s32.unwrap().master.is_none());
    }
}
