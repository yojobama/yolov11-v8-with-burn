// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::prelude::*;
use std::any::Any;
use yolo_core::model::Net;

/// Exponential moving average of the network parameters (including BN statistics).
#[derive(Clone)]
pub struct Ema {
    pub net: Net,
    updates: usize,
    decay: f64,
    tau: f64,
}

struct Collect(Vec<Box<dyn Any>>);

impl ModuleVisitor for Collect {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.push(Box::new(param.val().inner()));
    }
}

struct Blend {
    cur: Vec<Box<dyn Any>>,
    i: usize,
    d: f64,
}

impl ModuleMapper for Blend {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let cur = self.cur[self.i].downcast_ref::<Tensor<D>>().expect("parameter order/rank mismatch").clone();
        // mixed precision: the live conv weights are f16, the EMA stays f32
        let cur = if cur.dtype() != param.val().dtype() { cur.cast(param.val().dtype()) } else { cur };
        self.i += 1;
        let d = self.d;
        param.map(move |ema| (ema.mul_scalar(d) + cur.mul_scalar(1.0 - d)).detach())
    }
}

impl Ema {
    /// `net` is the live (autodiff) network; the EMA lives on `inner_device` without gradients.
    pub fn new(net: &Net, inner_device: &Device, decay: f64, tau: f64) -> Self {
        Self { net: yolo_core::blocks::amp_weights(net.valid(), false).to_device(inner_device), updates: 0, decay, tau }
    }

    pub fn update(&mut self, live: &Net) {
        self.updates += 1;
        let d = self.decay * (1.0 - (-(self.updates as f64) / self.tau).exp());
        let mut c = Collect(Vec::new());
        live.visit(&mut c);
        let net = std::mem::replace(&mut self.net, live.valid());
        self.net = net.map(&mut Blend { cur: c.0, i: 0, d });
    }
}
