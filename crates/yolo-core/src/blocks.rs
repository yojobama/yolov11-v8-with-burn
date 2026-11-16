// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use std::sync::atomic::{AtomicBool, Ordering};

static FUSED_BN: AtomicBool = AtomicBool::new(true);

/// Enable or disable the fused BatchNorm+SiLU training kernel (on by default). Only affects forward passes on
/// an autodiff device; inference and the stock path are unchanged.
pub fn set_fused_bn(enabled: bool) {
    FUSED_BN.store(enabled, Ordering::Relaxed);
}

static MIXED_CONV: AtomicBool = AtomicBool::new(false);

/// Experimental: run training-time convolutions in f16 (weights and activations cast down, result cast back to f32).
/// Static loss scaling is built into the graph: the input and weight are each divided by `MIX_S` before the f16
/// conv and the output multiplied by `MIX_S^2` after, so backward gradients are `MIX_S^2` times larger inside f16
/// (avoiding underflow) and come out exactly unscaled. Only affects autodiff forward passes.
pub fn set_mixed_conv(enabled: bool) {
    MIXED_CONV.store(enabled, Ordering::Relaxed);
}

const MIX_S: f32 = 32.0;

/// Convolutions with fewer input or output channels than this stay in f32 (default 32, set with `YOLO_MIXED_MIN_C`): f16 only
/// pays off where the matrix units can be fed.
fn mixed_min_channels() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("YOLO_MIXED_MIN_C").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

/// Conv2d (no bias) + BatchNorm + optional SiLU.
#[derive(Module, Debug)]
pub struct ConvBlock {
    pub conv: Conv2d,
    pub bn: BatchNorm,
    pub act: bool,
}

impl ConvBlock {
    pub fn new(c1: usize, c2: usize, k: usize, s: usize, g: usize, act: bool, device: &Device) -> Self {
        let p = k / 2;
        let conv = Conv2dConfig::new([c1, c2], [k, k])
            .with_stride([s, s])
            .with_groups(g)
            .with_padding(PaddingConfig2d::Explicit(p, p, p, p))
            .with_bias(false)
            .init(device);
        // Ultralytics uses eps=1e-3, momentum=0.03 (torch convention) for BN in YOLO models.
        let bn = BatchNormConfig::new(c2).with_epsilon(1e-3).with_momentum(0.03).init(device);
        Self { conv, bn, act }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = if MIXED_CONV.load(Ordering::Relaxed) && self.conv.weight.dims()[0].min(self.conv.weight.dims()[1] * self.conv.groups) >= mixed_min_channels() && x.device().is_autodiff() && self.bn.training.is_enabled() {
            self.mixed_conv(x)
        } else {
            self.conv.forward(x)
        };
        if self.act && FUSED_BN.load(Ordering::Relaxed) && y.device().is_autodiff() && self.bn.training.is_enabled() {
            return self.fused_train(y);
        }
        let y = self.bn.forward(y);
        if self.act { silu(y) } else { y }
    }

    fn mixed_conv(&self, x: Tensor<4>) -> Tensor<4> {
        use burn::tensor::FloatDType;
        use burn::tensor::ops::ConvOptions;
        let c = &self.conv;
        let PaddingConfig2d::Explicit(pt, pl, _, _) = &c.padding else { return c.forward(x) };
        let opts = ConvOptions::new(c.stride, [*pt, *pl], c.dilation, c.groups);
        let xs = x.mul_scalar(1.0 / MIX_S).cast(FloatDType::F16);
        let ws = c.weight.val().mul_scalar(1.0 / MIX_S).cast(FloatDType::F16);
        let z = burn::tensor::module::conv2d(xs, ws, None, opts);
        z.cast(FloatDType::F32).mul_scalar(MIX_S * MIX_S)
    }

    /// Training-mode BatchNorm + SiLU in two fused kernels, with the same running-statistics update as
    /// `BatchNorm::forward`.
    fn fused_train(&self, y: Tensor<4>) -> Tensor<4> {
        let bn = &self.bn;
        let [c] = bn.gamma.dims();
        let (out, stats) = yolo_kernels::batch_norm_silu_train(y, bn.gamma.val(), bn.beta.val(), bn.epsilon as f32);
        let device = out.device();
        let mean = stats.clone().narrow(0, 0, 1).reshape([c]).detach();
        let var = stats.narrow(0, 1, 1).reshape([c]).detach();
        let m = bn.momentum as f32;
        let running_mean = bn.running_mean.value_sync().to_device(&device).mul_scalar(1.0 - m) + mean.mul_scalar(m);
        let running_var = bn.running_var.value_sync().to_device(&device).mul_scalar(1.0 - m) + var.mul_scalar(m);
        bn.running_mean.update(running_mean.detach());
        bn.running_var.update(running_var.detach());
        out
    }
}

#[derive(Module, Debug)]
pub struct Bottleneck {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub add: bool,
}

impl Bottleneck {
    /// `k` = (kernel of cv1, kernel of cv2); `e` = hidden expansion.
    pub fn new(c1: usize, c2: usize, shortcut: bool, k: (usize, usize), e: f64, device: &Device) -> Self {
        let c_ = (c2 as f64 * e) as usize;
        Self {
            cv1: ConvBlock::new(c1, c_, k.0, 1, 1, true, device),
            cv2: ConvBlock::new(c_, c2, k.1, 1, 1, true, device),
            add: shortcut && c1 == c2,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = self.cv2.forward(self.cv1.forward(x.clone()));
        if self.add { x + y } else { y }
    }
}

/// C3 with n bottlenecks of kernels (k, k) and e=1.0 (this is Ultralytics `C3k`).
#[derive(Module, Debug)]
pub struct C3k {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub cv3: ConvBlock,
    pub m: Vec<Bottleneck>,
}

impl C3k {
    pub fn new(c1: usize, c2: usize, n: usize, shortcut: bool, device: &Device) -> Self {
        let c_ = (c2 as f64 * 0.5) as usize;
        Self {
            cv1: ConvBlock::new(c1, c_, 1, 1, 1, true, device),
            cv2: ConvBlock::new(c1, c_, 1, 1, 1, true, device),
            cv3: ConvBlock::new(2 * c_, c2, 1, 1, 1, true, device),
            m: (0..n).map(|_| Bottleneck::new(c_, c_, shortcut, (3, 3), 1.0, device)).collect(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut a = self.cv1.forward(x.clone());
        for b in &self.m {
            a = b.forward(a);
        }
        self.cv3.forward(Tensor::cat(vec![a, self.cv2.forward(x)], 1))
    }
}

/// Inner block of C3k2: a plain Bottleneck or a C3k.
#[allow(clippy::large_enum_variant)] // variants are built once at model construction
#[derive(Module, Debug)]
pub enum Inner {
    Bottleneck(Bottleneck),
    C3k(C3k),
}

impl Inner {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Inner::Bottleneck(b) => b.forward(x),
            Inner::C3k(b) => b.forward(x),
        }
    }
}

/// C2f (v8) and C3k2 (v11) share this structure; only the inner blocks differ.
#[derive(Module, Debug)]
pub struct C2f {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub m: Vec<Inner>,
    pub c: usize,
}

impl C2f {
    pub fn new_c2f(c1: usize, c2: usize, n: usize, shortcut: bool, device: &Device) -> Self {
        let c = (c2 as f64 * 0.5) as usize;
        Self {
            cv1: ConvBlock::new(c1, 2 * c, 1, 1, 1, true, device),
            cv2: ConvBlock::new((2 + n) * c, c2, 1, 1, 1, true, device),
            m: (0..n)
                .map(|_| Inner::Bottleneck(Bottleneck::new(c, c, shortcut, (3, 3), 1.0, device)))
                .collect(),
            c,
        }
    }

    pub fn new_c3k2(c1: usize, c2: usize, n: usize, c3k: bool, e: f64, device: &Device) -> Self {
        let c = (c2 as f64 * e) as usize;
        Self {
            cv1: ConvBlock::new(c1, 2 * c, 1, 1, 1, true, device),
            cv2: ConvBlock::new((2 + n) * c, c2, 1, 1, 1, true, device),
            m: (0..n)
                .map(|_| {
                    if c3k {
                        Inner::C3k(C3k::new(c, c, 2, true, device))
                    } else {
                        Inner::Bottleneck(Bottleneck::new(c, c, true, (3, 3), 0.5, device))
                    }
                })
                .collect(),
            c,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut parts = self.cv1.forward(x).chunk(2, 1);
        for b in &self.m {
            let last = parts.last().unwrap().clone();
            parts.push(b.forward(last));
        }
        self.cv2.forward(Tensor::cat(parts, 1))
    }
}

#[derive(Module, Debug)]
pub struct Sppf {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub pool: MaxPool2d,
}

impl Sppf {
    pub fn new(c1: usize, c2: usize, k: usize, device: &Device) -> Self {
        let c_ = c1 / 2;
        let p = k / 2;
        Self {
            cv1: ConvBlock::new(c1, c_, 1, 1, 1, false, device),
            cv2: ConvBlock::new(c_ * 4, c2, 1, 1, 1, true, device),
            pool: MaxPool2dConfig::new([k, k])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(p, p, p, p))
                .init(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let a = self.cv1.forward(x);
        let b = self.pool.forward(a.clone());
        let c = self.pool.forward(b.clone());
        let d = self.pool.forward(c.clone());
        self.cv2.forward(Tensor::cat(vec![a, b, c, d], 1))
    }
}

#[derive(Module, Debug)]
pub struct Attention {
    pub qkv: ConvBlock,
    pub proj: ConvBlock,
    pub pe: ConvBlock,
    pub num_heads: usize,
    pub key_dim: usize,
    pub head_dim: usize,
}

impl Attention {
    pub fn new(dim: usize, num_heads: usize, attn_ratio: f64, device: &Device) -> Self {
        let head_dim = dim / num_heads;
        let key_dim = (head_dim as f64 * attn_ratio) as usize;
        let h = dim + key_dim * num_heads * 2;
        Self {
            qkv: ConvBlock::new(dim, h, 1, 1, 1, false, device),
            proj: ConvBlock::new(dim, dim, 1, 1, 1, false, device),
            pe: ConvBlock::new(dim, dim, 3, 1, dim, false, device),
            num_heads,
            key_dim,
            head_dim,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let n = h * w;
        let qkv = self
            .qkv
            .forward(x)
            .reshape([b, self.num_heads, self.key_dim * 2 + self.head_dim, n]);
        let parts = qkv.split_with_sizes(vec![self.key_dim, self.key_dim, self.head_dim], 2);
        let (q, k, v) = (parts[0].clone(), parts[1].clone(), parts[2].clone());
        let scale = (self.key_dim as f64).powf(-0.5);
        let attn = softmax(q.mul_scalar(scale).swap_dims(2, 3).matmul(k), 3);
        let out = v.clone().matmul(attn.swap_dims(2, 3)).reshape([b, c, h, w]);
        let pe = self.pe.forward(v.reshape([b, c, h, w]));
        self.proj.forward(out + pe)
    }
}

#[derive(Module, Debug)]
pub struct PsaBlock {
    pub attn: Attention,
    pub ffn: Vec<ConvBlock>,
}

impl PsaBlock {
    pub fn new(c: usize, attn_ratio: f64, num_heads: usize, device: &Device) -> Self {
        Self {
            attn: Attention::new(c, num_heads, attn_ratio, device),
            ffn: vec![ConvBlock::new(c, c * 2, 1, 1, 1, true, device), ConvBlock::new(c * 2, c, 1, 1, 1, false, device)],
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = x.clone() + self.attn.forward(x);
        let mut f = x.clone();
        for l in &self.ffn {
            f = l.forward(f);
        }
        x + f
    }
}

#[derive(Module, Debug)]
pub struct C2psa {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub m: Vec<PsaBlock>,
    pub c: usize,
}

impl C2psa {
    pub fn new(c1: usize, n: usize, device: &Device) -> Self {
        let c = (c1 as f64 * 0.5) as usize;
        Self {
            cv1: ConvBlock::new(c1, 2 * c, 1, 1, 1, true, device),
            cv2: ConvBlock::new(2 * c, c1, 1, 1, 1, true, device),
            m: (0..n).map(|_| PsaBlock::new(c, 0.5, (c / 64).max(1), device)).collect(),
            c,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut parts = self.cv1.forward(x).chunk(2, 1);
        let mut b = parts.pop().unwrap();
        let a = parts.pop().unwrap();
        for blk in &self.m {
            b = blk.forward(b);
        }
        self.cv2.forward(Tensor::cat(vec![a, b], 1))
    }
}
