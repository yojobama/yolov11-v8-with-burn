// SPDX-License-Identifier: AGPL-3.0-or-later
//! AdamW with a fused GPU update: one kernel per parameter tensor instead of ~15 composed element-wise ops.
//! Numerically the same update as Burn's `AdamW` (no AMSGrad / cautious decay).

use burn::backend::Dispatch;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWState, AdaptiveMomentumState, ModuleOptimizer, Optimizer};
use burn::tensor::{Device, Tensor};

use crate::YoloKernels;

#[derive(Clone, Debug)]
pub struct FusedAdamW {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    /// Per-tensor L2-norm gradient clipping done inside the fused update (0 = off).
    pub max_norm: f32,
}

impl Default for FusedAdamW {
    /// Burn's `AdamWConfig` defaults.
    fn default() -> Self {
        Self { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-5, weight_decay: 1e-4, max_norm: 0.0 }
    }
}

impl FusedAdamW {
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Whole-module optimiser, with optional gradient clipping, like `AdamWConfig::init`. Norm clipping is fused into
    /// the update kernels (Burn's composed per-tensor clipping costs ~0.3 ms of host time per parameter tensor);
    /// value clipping uses Burn's.
    pub fn init(mut self, clipping: Option<GradientClippingConfig>) -> ModuleOptimizer {
        let mut burn_clip = None;
        match clipping {
            Some(GradientClippingConfig::Norm(t)) => self.max_norm = t,
            other => burn_clip = other,
        }
        let mut optim = ModuleOptimizer::from(self);
        if let Some(c) = burn_clip {
            optim = optim.with_grad_clipping(c.init());
        }
        optim
    }
}

impl Optimizer for FusedAdamW {
    type State<const D: usize> = AdamWState<D>;

    fn step<const D: usize>(&self, lr: f64, tensor: Tensor<D>, grad: Tensor<D>, state: Option<Self::State<D>>) -> (Tensor<D>, Option<Self::State<D>>) {
        let (m, v, time) = match state {
            Some(s) => (s.momentum.moment_1, s.momentum.moment_2, s.momentum.time + 1),
            None => {
                let device = grad.device();
                (Tensor::zeros(grad.shape(), &device), Tensor::zeros(grad.shape(), &device), 1)
            }
        };
        let t = time as i32;
        let bc1 = 1f32 - self.beta_1.powi(t);
        let bc2 = 1f32 - self.beta_2.powi(t);
        let decay = (lr * self.weight_decay as f64) as f32;
        let (p, m, v) = <Dispatch as YoloKernels>::adamw_step(
            tensor.into_dispatch(), grad.into_dispatch(), m.into_dispatch(), v.into_dispatch(),
            lr as f32, self.beta_1, self.beta_2, self.epsilon, decay, bc1, bc2, self.max_norm,
        );
        let (p, m, v) = (Tensor::from_dispatch(p), Tensor::from_dispatch(m), Tensor::from_dispatch(v));
        (p, Some(AdamWState { momentum: AdaptiveMomentumState { time, moment_1: m, moment_2: v, max_moment_2: None } }))
    }

    fn to_device<const D: usize>(mut state: Self::State<D>, device: &Device) -> Self::State<D> {
        state.momentum = state.momentum.to_device(device);
        state
    }
}

/// `YOLO_NO_FUSED=1` disables the fused kernels everywhere, including the optimiser.
pub fn fused_optimizer_enabled() -> bool {
    std::env::var_os("YOLO_NO_FUSED").is_none()
}
