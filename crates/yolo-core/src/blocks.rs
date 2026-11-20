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

static AMP: AtomicBool = AtomicBool::new(false);

/// Mixed-precision training (`YOLO_AMP=1`): activations are stored and convolved in f16 (convolutions accumulate in
/// f32; BatchNorm statistics, parameters, the loss and the optimiser stay f32). Requires the fused BatchNorm kernels
/// and a scaled loss (see `yolo_kernels::optim::LossScale`). Only affects forward passes on an autodiff device.
pub fn set_amp(enabled: bool) {
    AMP.store(enabled, Ordering::Relaxed);
}

pub fn amp_enabled() -> bool {
    AMP.load(Ordering::Relaxed) && FUSED_BN.load(Ordering::Relaxed)
}

/// The half-precision type of mixed precision: f16 (default) or bf16 (`YOLO_AMP_DTYPE=bf16`). bf16 has the
/// exponent range of f32, so it needs no loss scaling.
pub fn amp_dtype() -> burn::tensor::FloatDType {
    static DT: std::sync::OnceLock<burn::tensor::FloatDType> = std::sync::OnceLock::new();
    *DT.get_or_init(|| match std::env::var("YOLO_AMP_DTYPE").as_deref() {
        Ok("bf16") => burn::tensor::FloatDType::BF16,
        Ok("f16") | Err(_) => burn::tensor::FloatDType::F16,
        Ok(other) => panic!("YOLO_AMP_DTYPE={other}: expected f16 or bf16"),
    })
}

/// Whether a training forward pass starting from `x` runs in mixed precision.
pub fn amp_active(x: &Tensor<4>) -> bool {
    amp_enabled() && x.device().is_autodiff()
}

/// `w` in the dtype of the activation `x` (f16 weights for mixed-precision activations; differentiable cast).
pub fn match_dtype<const D: usize>(w: Tensor<D>, x: &Tensor<4>) -> Tensor<D> {
    if x.dtype() != w.dtype() { w.cast(x.dtype()) } else { w }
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
        if FUSED_BN.load(Ordering::Relaxed) && x.device().is_autodiff() && self.bn.training.is_enabled() {
            let y = if x.dtype() == self.conv.weight.dtype() { self.conv.forward(x) } else { self.half_conv(x) };
            return self.fused_train(y);
        }
        let y = self.conv.forward(x);
        let y = self.bn.forward(y);
        if self.act { silu(y) } else { y }
    }

    /// The convolution with the weight cast to the activation dtype (f16 under mixed precision). Grouped
    /// (depthwise) convolutions have no matrix-unit path and Burn's direct f16 kernels for them are several times
    /// slower than f32 (YOLO11n step 74 -> 116 ms), so those run in f32 and only their output is f16.
    fn half_conv(&self, x: Tensor<4>) -> Tensor<4> {
        use burn::tensor::FloatDType;
        use burn::tensor::ops::ConvOptions;
        let c = &self.conv;
        let PaddingConfig2d::Explicit(pt, pl, pb, pr) = &c.padding else { panic!("ConvBlock uses explicit padding") };
        assert!(pt == pb && pl == pr, "asymmetric padding");
        let opts = ConvOptions::new(c.stride, [*pt, *pl], c.dilation, c.groups);
        // YOLO_DW_F16=1: grouped convs in f16 too (the local burn-cubecl patch added f16-capable depthwise gradients)
        static DW_F16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dw_f16 = *DW_F16.get_or_init(|| std::env::var_os("YOLO_DW_F16").is_some_and(|v| v != "0"));
        if c.groups > 1 && !dw_f16 {
            let dt = x.dtype();
            let y = burn::tensor::module::conv2d(x.cast(FloatDType::F32), c.weight.val(), None, opts);
            return y.cast(dt);
        }
        let w = match_dtype(c.weight.val(), &x);
        burn::tensor::module::conv2d(x, w, None, opts)
    }

    /// Training-mode BatchNorm (+ SiLU) in fused kernels, including the running-statistics update of
    /// `BatchNorm::forward`. The output keeps the dtype of `y`.
    fn fused_train(&self, y: Tensor<4>) -> Tensor<4> {
        let bn = &self.bn;
        let device = y.device();
        let (out, _stats, running_mean, running_var) = yolo_kernels::batch_norm_act_train(
            y,
            bn.gamma.val(),
            bn.beta.val(),
            bn.running_mean.value_sync().to_device(&device),
            bn.running_var.value_sync().to_device(&device),
            bn.epsilon as f32,
            bn.momentum as f32,
            self.act,
        );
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
        // cat(chunk(y, 2) ++ [m1, m2, ...]) == cat([y, m1, m2, ...]): only the second half is sliced out, which saves
        // a zero-filled gradient buffer, a copy and an add per block in the backward pass (and a copy forward)
        let y = self.cv1.forward(x);
        let mut last = y.clone().narrow(1, self.c, self.c);
        let mut parts = vec![y];
        for b in &self.m {
            last = b.forward(last);
            parts.push(last.clone());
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
        let logits = q.mul_scalar(scale).swap_dims(2, 3).matmul(k);
        // mixed precision: softmax in f32
        let attn = if logits.dtype() != burn::tensor::DType::F32 {
            let dt = logits.dtype();
            softmax(logits.cast(burn::tensor::FloatDType::F32), 3).cast(dt)
        } else {
            softmax(logits, 3)
        };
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

/// Mixed precision: `half = true` casts the weights of the dense convolutions (rank 4 with more than one input channel
/// per group, i.e. all but the depthwise ones, which run in f32) to f16, so training needs no per-step weight casts; the
/// f32 master copies live in the optimiser state (`yolo_kernels::optim::FusedAdamW`). `half = false` casts every
/// float parameter back to f32 (for evaluation, saving and the EMA). Parameter ids and `require_grad` are kept.
pub fn amp_weights<M: burn::module::Module>(module: M, half: bool) -> M {
    use burn::module::{ModuleMapper, Param};
    use burn::tensor::{DType, FloatDType};
    struct Cast(bool);
    impl ModuleMapper for Cast {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let half = self.0;
            param.map(move |t| {
                let to = if half && D == 4 && t.dims()[1] > 1 { amp_dtype() } else { FloatDType::F32 };
                if t.dtype() == DType::from(to) {
                    return t;
                }
                let rg = t.is_require_grad();
                let t = t.cast(to).detach();
                if rg { t.require_grad() } else { t }
            })
        }
    }
    module.map(&mut Cast(half))
}
