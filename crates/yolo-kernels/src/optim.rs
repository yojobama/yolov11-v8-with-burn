// SPDX-License-Identifier: AGPL-3.0-or-later
//! AdamW with a fused GPU update: one kernel per parameter tensor instead of ~15 composed element-wise ops.
//! Numerically the same update as Burn's `AdamW` (no AMSGrad / cautious decay), plus optional loss-scale handling.

use burn::backend::Dispatch;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdaptiveMomentumState, ModuleOptimizer, Optimizer, RecordState, StateSink, StateSource, join_path};
use burn::tensor::{Device, Tensor};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::YoloKernels;

/// State shared between the training loop and [`FusedAdamW`] for dynamic loss scaling: the current scale, and a
/// device-side count of parameter tensors whose gradient was not finite, chained through the update kernels of a step.
#[derive(Debug, Default)]
pub struct LossScale {
    scale_bits: AtomicU32,
    overflow: Mutex<Option<Tensor<1>>>,
}

impl LossScale {
    pub fn new(scale: f32) -> Arc<Self> {
        Arc::new(Self { scale_bits: AtomicU32::new(scale.to_bits()), overflow: Mutex::new(None) })
    }

    pub fn scale(&self) -> f32 {
        f32::from_bits(self.scale_bits.load(Ordering::Relaxed))
    }

    pub fn set_scale(&self, s: f32) {
        self.scale_bits.store(s.to_bits(), Ordering::Relaxed);
    }

    /// Takes the overflow counter of the steps run since the last call (`None` if no step ran). Reading it forces
    /// those steps to finish.
    pub fn take_overflow(&self) -> Option<Tensor<1>> {
        self.overflow.lock().unwrap().take()
    }
}

/// [`FusedAdamW`] state of one parameter: Burn's AdamW moments, plus the f32 master weight when the model holds the
/// parameter in f16 (mixed precision); the model's f16 copy is then rewritten from the master after every step.
#[derive(Clone)]
pub struct FusedAdamWState<const D: usize> {
    pub momentum: AdaptiveMomentumState<D>,
    pub master: Option<Tensor<D>>,
}

// (Burn's `RecordState` derive only works inside burn-optim.) Same layout as `AdamWState`, plus `master`.
impl<const D: usize> RecordState for FusedAdamWState<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        self.momentum.state_flatten(&join_path(prefix, "momentum"), out);
        if let Some(m) = &self.master {
            out.push_tensor(prefix, "master", m.to_data());
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let momentum = AdaptiveMomentumState::state_unflatten(&join_path(prefix, "momentum"), src, device)?;
        let master = src.take_tensor(prefix, "master").map(|d| Tensor::from_data(d, device));
        Some(Self { momentum, master })
    }
}

#[derive(Clone, Debug)]
pub struct FusedAdamW {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    /// Per-tensor L2-norm gradient clipping done inside the fused update (0 = off).
    pub max_norm: f32,
    /// Apply weight decay to 1-D parameters too (BatchNorm scales/shifts and biases). Ultralytics does not.
    pub decay_1d: bool,
    /// Gradients are divided by this scale (and checked for overflow) before clipping and the update; also holds the
    /// overflow counter chained through the update kernels.
    pub loss_scale: Arc<LossScale>,
}

impl Default for FusedAdamW {
    /// Burn's `AdamWConfig` defaults.
    fn default() -> Self {
        Self { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-5, weight_decay: 1e-4, max_norm: 0.0, decay_1d: true, loss_scale: LossScale::new(1.0) }
    }
}

impl FusedAdamW {
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_decay_1d(mut self, decay_1d: bool) -> Self {
        self.decay_1d = decay_1d;
        self
    }

    pub fn with_loss_scale(mut self, s: Arc<LossScale>) -> Self {
        self.loss_scale = s;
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
        assert!(burn_clip.is_none() || self.loss_scale.scale() == 1.0, "value clipping would see scaled gradients");
        let mut optim = ModuleOptimizer::from(self);
        if let Some(c) = burn_clip {
            optim = optim.with_grad_clipping(c.init());
        }
        optim
    }
}

impl Optimizer for FusedAdamW {
    type State<const D: usize> = FusedAdamWState<D>;

    fn step<const D: usize>(&self, lr: f64, tensor: Tensor<D>, grad: Tensor<D>, state: Option<Self::State<D>>) -> (Tensor<D>, Option<Self::State<D>>) {
        let device = grad.device();
        let (m, v, time, master) = match state {
            Some(s) => (s.momentum.moment_1, s.momentum.moment_2, s.momentum.time + 1, s.master),
            None => (Tensor::zeros(grad.shape(), &device), Tensor::zeros(grad.shape(), &device), 1, None),
        };
        let t = time as i32;
        let bc1 = 1f32 - self.beta_1.powi(t);
        let bc2 = 1f32 - self.beta_2.powi(t);
        let decay = if D == 1 && !self.decay_1d { 0.0 } else { (lr * self.weight_decay as f64) as f32 };
        let grad_scale = 1.0 / self.loss_scale.scale();
        let mut slot = self.loss_scale.overflow.lock().unwrap();
        let flag = slot.take().unwrap_or_else(|| Tensor::zeros([1], &device));
        let half = tensor.dtype() != burn::tensor::DType::F32;
        let (p, m, v, flag, master) = if half {
            // f16 model weight: update the f32 master (created from the weight on the first step) and rewrite the copy
            let master = master.unwrap_or_else(|| tensor.cast(burn::tensor::FloatDType::F32));
            let (master, m, v, flag, copy) = <Dispatch as YoloKernels>::adamw_step_master(
                master.into_dispatch(), grad.into_dispatch(), m.into_dispatch(), v.into_dispatch(), flag.into_dispatch(),
                lr as f32, self.beta_1, self.beta_2, self.epsilon, decay, bc1, bc2, self.max_norm, grad_scale,
            );
            (copy, m, v, flag, Some(Tensor::from_dispatch(master)))
        } else {
            let (p, m, v, flag) = <Dispatch as YoloKernels>::adamw_step(
                tensor.into_dispatch(), grad.into_dispatch(), m.into_dispatch(), v.into_dispatch(), flag.into_dispatch(),
                lr as f32, self.beta_1, self.beta_2, self.epsilon, decay, bc1, bc2, self.max_norm, grad_scale,
            );
            (p, m, v, flag, None)
        };
        *slot = Some(Tensor::from_dispatch(flag));
        let (p, m, v) = (Tensor::from_dispatch(p), Tensor::from_dispatch(m), Tensor::from_dispatch(v));
        let momentum = AdaptiveMomentumState { time, moment_1: m, moment_2: v, max_moment_2: None };
        (p, Some(FusedAdamWState { momentum, master }))
    }

    fn to_device<const D: usize>(mut state: Self::State<D>, device: &Device) -> Self::State<D> {
        state.momentum = state.momentum.to_device(device);
        state.master = state.master.map(|t| t.to_device(device));
        state
    }
}

/// `YOLO_NO_FUSED=1` disables the fused kernels everywhere, including the optimiser.
pub fn fused_optimizer_enabled() -> bool {
    std::env::var_os("YOLO_NO_FUSED").is_none()
}
