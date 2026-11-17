// SPDX-License-Identifier: AGPL-3.0-or-later
//! Mixed-precision weights: `amp_weights` keeps parameter ids, makes only dense conv weights f16, and an AMP training
//! step gives f16 gradients for them.
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use burn::tensor::{DType, Distribution};
use yolo_core::blocks::{amp_weights, set_amp};
use yolo_core::{Yolo, YoloConfig};

struct Collect(Vec<(ParamId, DType, Vec<usize>)>);
impl ModuleVisitor for Collect {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        let t = p.val();
        self.0.push((p.id, t.dtype(), t.dims().to_vec()));
    }
}

fn params<M: Module>(m: &M) -> Vec<(ParamId, DType, Vec<usize>)> {
    let mut c = Collect(Vec::new());
    m.visit(&mut c);
    c.0
}

#[test]
fn amp_weights_and_one_training_step() {
    let dev = Device::vulkan(Default::default()).autodiff();
    let yolo = Yolo::new(YoloConfig::parse("v11n", 3).unwrap(), &dev);
    let before = params(&yolo.net);
    let half = amp_weights(yolo.net.clone(), true);
    let after = params(&half);
    assert_eq!(before.len(), after.len());
    let mut n16 = 0;
    for ((id0, _, dims), (id1, dt, _)) in before.iter().zip(&after) {
        assert_eq!(id0, id1, "parameter id changed");
        let want = if dims.len() == 4 && dims[1] > 1 { DType::F16 } else { DType::F32 };
        assert_eq!(*dt, want, "{dims:?}");
        n16 += (*dt == DType::F16) as usize;
    }
    assert!(n16 > 50, "{n16} f16 weights");
    // depthwise convs (YOLO11 head, attention position encoding) stay f32
    assert!(after.iter().any(|(_, dt, d)| d.len() == 4 && d[1] == 1 && *dt == DType::F32));

    set_amp(true);
    let yolo = yolo.with_net(half);
    let x = Tensor::<4>::random([2, 3, 128, 128], Distribution::Default, &dev);
    let raw = yolo.forward(x);
    assert_eq!(raw.scores.dtype(), DType::F32);
    let loss = raw.scores.sum() + raw.boxes.sum();
    let grads = burn::optim::GradientsParams::from_grads(loss.mul_scalar(64.0).backward(), &yolo.net);
    set_amp(false);
    let mut checked = 0;
    for (id, dt, _) in params(&yolo.net) {
        let g = match dt {
            DType::F16 => grads.get::<4>(id),
            _ => continue,
        };
        let g = g.expect("gradient for an f16 weight");
        assert_eq!(g.dtype(), DType::F16);
        assert!(g.cast(burn::tensor::FloatDType::F32).abs().sum().into_scalar::<f32>().is_finite());
        checked += 1;
    }
    assert_eq!(checked, n16);
    // back to f32 for evaluation / saving
    assert!(params(&amp_weights(yolo.net.valid(), false)).iter().all(|(_, dt, _)| *dt == DType::F32));
}
