// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use std::sync::atomic::{AtomicBool, Ordering};

static FUSED_BN: AtomicBool = AtomicBool::new(true);

// ---------------------------------------------------------------------------------------------
// fp8 inference (`YOLO_FP8=1`): activations stored as e4m3 between ConvBlocks.
// ---------------------------------------------------------------------------------------------

/// Whether inference (non-autodiff) forward passes keep activations in e4m3 (`YOLO_FP8=1`).
///
/// Each dense ConvBlock then runs `yolo_kernels::conv_affine_act`: its e4m3 input against an e4m3 copy of its weight
/// (scaled by a power of two into e4m3's range), an f16 convolution output, and the BatchNorm (with the weight scale
/// folded in) and SiLU fused into one kernel that writes e4m3. The first layer convolves the f16 image with f16
/// weights; depthwise convolutions run as before and store their output as e4m3; the attention block (C2PSA) runs in
/// f16; the head's final convolutions read their input in the weight dtype. Concatenations, splits, upsampling,
/// max pooling and residual adds run on e4m3 tensors. Weights are converted once per process (cached by parameter
/// id), so this is for standalone inference (`val`, `predict`, `bench`), not for validation during training.
pub fn fp8_inference() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("YOLO_FP8").is_ok_and(|v| v != "0"))
}

thread_local! {
    static FP8_SUSPENDED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn fp8_active(x: &Tensor<4>) -> bool {
    fp8_inference() && !fp8_train_enabled() && !x.device().is_autodiff() && FP8_SUSPENDED.with(|c| c.get() == 0)
}

static FP8_TRAIN: AtomicBool = AtomicBool::new(false);

/// fp8 training (`YOLO_FP8=1` with `YOLO_AMP=1`): activations stored as e4m3 between ConvBlocks, weights and gradients
/// f16. A dense ConvBlock with an e4m3 input convolves it with its f16 weight (`yolo_kernels::conv_mixed`: the e4m3
/// operand is widened while the GEMM stages it; its backward keeps the gradients f16) and its fused BatchNorm + SiLU
/// writes e4m3. The first layer and depthwise convolutions run as under AMP (the latter on an f16 copy of the input),
/// the attention block (C2PSA) in f16, the head's final convolutions on f16; the crossings are
/// `yolo_kernels::storage_cast`, whose gradient stays f16. It also turns the fp8 inference path off (validation during
/// training runs in f16), since that caches converted weights.
pub fn set_fp8_train(enabled: bool) {
    FP8_TRAIN.store(enabled, Ordering::Relaxed);
}

pub fn fp8_train_enabled() -> bool {
    FP8_TRAIN.load(Ordering::Relaxed)
}

fn fp8_train_active(x: &Tensor<4>) -> bool {
    fp8_train_enabled() && amp_active(x) && FP8_SUSPENDED.with(|c| c.get() == 0)
}

/// While alive, ConvBlocks on this thread take their ordinary path (for a block that runs in f16).
struct Fp8Suspend;

impl Fp8Suspend {
    fn new() -> Self {
        FP8_SUSPENDED.with(|c| c.set(c.get() + 1));
        Self
    }
}

impl Drop for Fp8Suspend {
    fn drop(&mut self) {
        FP8_SUSPENDED.with(|c| c.set(c.get() - 1));
    }
}

const E4M3: burn::tensor::FloatDType = burn::tensor::FloatDType::F8E4M3;

fn is_fp8(x: &Tensor<4>) -> bool {
    x.dtype() == burn::tensor::DType::F8E4M3
}

/// A ConvBlock prepared for fp8 inference: the weight (e4m3 scaled by `s`, or f16 for an f16 input) and the
/// BatchNorm folded into a per-channel affine of the convolution output, `1/s` included.
#[derive(Clone)]
struct Fp8Conv {
    w: Tensor<4>,
    scale: Tensor<1>,
    shift: Tensor<1>,
}

static FP8_CONVS: std::sync::Mutex<Vec<((burn::module::ParamId, bool), Fp8Conv)>> = std::sync::Mutex::new(Vec::new());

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

/// Whether a training forward pass starting from `x` runs in mixed precision.
pub fn amp_active(x: &Tensor<4>) -> bool {
    amp_enabled() && x.device().is_autodiff()
}

/// `w` in the dtype of the activation `x` (f16 weights for mixed-precision activations; differentiable cast).
pub fn match_dtype<const D: usize>(w: Tensor<D>, x: &Tensor<4>) -> Tensor<D> {
    if x.dtype() != w.dtype() { w.cast(x.dtype()) } else { w }
}

static CAT_INFER: AtomicBool = AtomicBool::new(true);

/// Whether inference C2f / C3k2 blocks write their concatenation parts in place (on by default; the CLI's
/// `YOLO_CAT_INFER=0` turns it off).
pub fn set_cat_infer(enabled: bool) {
    CAT_INFER.store(enabled, Ordering::Relaxed);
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
        if fp8_active(&x) {
            return self.forward_fp8(x);
        }
        if FUSED_BN.load(Ordering::Relaxed) && x.device().is_autodiff() && self.bn.training.is_enabled() {
            if fp8_train_active(&x) {
                return self.forward_fp8_train(x);
            }
            let y = if x.dtype() == self.conv.weight.dtype() { self.conv.forward(x) } else { self.half_conv(x) };
            return self.fused_train(y, false, None);
        }
        let y = self.conv.forward(x);
        let y = self.bn.forward(y);
        if self.act { silu(y) } else { y }
    }

    /// fp8 inference (see [`fp8_inference`]): e4m3 (or, for the first layer, f16) in, e4m3 out.
    fn forward_fp8(&self, x: Tensor<4>) -> Tensor<4> {
        use burn::tensor::FloatDType;
        if self.conv.groups != 1 {
            // depthwise: the ordinary path in the weight's dtype, the output stored as e4m3
            let _plain = Fp8Suspend::new();
            let x = x.cast(FloatDType::from(self.conv.weight.dtype()));
            return self.forward(x).cast(E4M3);
        }
        let PaddingConfig2d::Explicit(pt, pl, pb, pr) = &self.conv.padding else { panic!("ConvBlock uses explicit padding") };
        assert!(pt == pb && pl == pr && pt == pl && self.conv.stride[0] == self.conv.stride[1], "square ConvBlock");
        let fp8_in = is_fp8(&x);
        if !fp8_in {
            // the first layer (the f16 image, 3 channels): Burn's own convolution (its autotune picks the direct kernel,
            // 6x faster here than the implicit GEMM) and the fused BatchNorm + SiLU, with the cast to e4m3 fused in
            let _plain = Fp8Suspend::new();
            return self.forward(x).cast(E4M3);
        }
        let c = self.fp8_conv(true);
        yolo_kernels::conv_affine_act(x, c.w, c.scale, c.shift, self.conv.stride[0], *pt, self.act, true)
    }

    /// fp8 training (see [`set_fp8_train`]): e4m3 (or, for the first layer, f16) in, e4m3 out.
    fn forward_fp8_train(&self, x: Tensor<4>) -> Tensor<4> {
        if self.conv.groups != 1 {
            // depthwise: the AMP path on an f16 copy of the input, its output stored as e4m3
            let _plain = Fp8Suspend::new();
            let y = self.forward(yolo_kernels::storage_cast(x, false));
            return yolo_kernels::storage_cast(y, true);
        }
        if !is_fp8(&x) {
            // the first layer (the f16 image): Burn's convolution, the BatchNorm writing e4m3
            let y = if x.dtype() == self.conv.weight.dtype() { self.conv.forward(x) } else { self.half_conv(x) };
            return self.fused_train(y, true, None);
        }
        let PaddingConfig2d::Explicit(pt, pl, pb, pr) = &self.conv.padding else { panic!("ConvBlock uses explicit padding") };
        assert!(pt == pb && pl == pr && pt == pl && self.conv.stride[0] == self.conv.stride[1], "square ConvBlock");
        // e4m3 x e4m3 matrix units (2x the f16 rate, half the shared memory): the weight is stored as e4m3 scaled per output
        // channel by a power of two and the BatchNorm undoes the scale (`YOLO_FP8_CONV=0`: the mixed e4m3 x f16 path)
        static FP8_CONV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FP8_CONV.get_or_init(|| std::env::var("YOLO_FP8_CONV").map(|v| v != "0").unwrap_or(true)) {
            let (y, scale) = yolo_kernels::conv_fp8(x, self.conv.weight.val(), self.conv.stride[0], *pt);
            return self.fused_train(y, true, Some(scale));
        }
        let y = yolo_kernels::conv_mixed(x, self.conv.weight.val(), self.conv.stride[0], *pt);
        self.fused_train(y, true, None)
    }

    /// Inference without autodiff, fp8 or mixed precision: this block's BatchNorm (running statistics), SiLU and an optional
    /// residual applied to the convolution output `y`, written into channels `offset..` of the concatenation buffer
    /// `buf` (`yolo_kernels::cat_buffer`) instead of a tensor of their own. Returns `buf` (use only that handle).
    fn bn_into(&self, y: Tensor<4>, resid: Option<Tensor<4>>, buf: Tensor<4>, offset: usize) -> Tensor<4> {
        let device = y.device();
        let bn = &self.bn;
        yolo_kernels::bn_act_into(
            y,
            bn.gamma.val(),
            bn.beta.val(),
            bn.running_mean.value().to_device(&device),
            bn.running_var.value().to_device(&device),
            resid,
            buf,
            offset,
            bn.epsilon as f32,
            self.act,
        )
    }

    fn fp8_conv(&self, fp8_in: bool) -> Fp8Conv {
        use burn::tensor::FloatDType;
        let key = (self.conv.weight.id, fp8_in);
        if let Some((_, c)) = FP8_CONVS.lock().unwrap().iter().find(|(k, _)| *k == key) {
            return c.clone();
        }
        let w = self.conv.weight.val();
        let co = w.dims()[0];
        let bn = &self.bn;
        let f32_of = |t: Tensor<1>| t.cast(FloatDType::F32);
        let inv = f32_of(bn.gamma.val()) / (f32_of(bn.running_var.value()) + bn.epsilon).sqrt();
        let shift = f32_of(bn.beta.val()) - f32_of(bn.running_mean.value()) * inv.clone();
        let (w, scale) = if fp8_in {
            // one scale per output channel, putting its largest weight at 8: e4m3's relative step is the same over its
            // whole normal range, so the scale only has to keep the channel's weights out of the subnormals (below
            // 2^-6: weights 512x smaller than the largest still are not), and it multiplies the f16 convolution
            // output, so it must stay small (a scale to 240 overflowed f16 there). A per-tensor scale left small
            // channels in the subnormals. The channel's affine undoes the scale, so it costs nothing.
            let w32 = w.cast(FloatDType::F32);
            let amax = w32.clone().abs().max_dim(3).max_dim(2).max_dim(1).reshape([co]).clamp_min(1e-30);
            let s = amax.recip() * 8.0;
            ((w32 * s.clone().reshape([co, 1, 1, 1])).cast(E4M3), inv / s)
        } else {
            (w.cast(FloatDType::F16), inv)
        };
        let c = Fp8Conv { w, scale, shift };
        // values computed in a compile pass are garbage (its launches are discarded): use them, do not keep them
        if !yolo_kernels::in_compile_pass() {
            FP8_CONVS.lock().unwrap().push((key, c.clone()));
        }
        c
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
    /// `BatchNorm::forward`. The output keeps the dtype of `y`, or is e4m3 (`out_fp8`).
    fn fused_train(&self, y: Tensor<4>, out_fp8: bool, wscale: Option<Tensor<1>>) -> Tensor<4> {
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
            out_fp8,
            wscale,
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

    /// The input of `cv3`: the concatenation of the bottleneck chain and the shortcut branch.
    fn pre_cv3(&self, x: Tensor<4>) -> Tensor<4> {
        let mut a = self.cv1.forward(x.clone());
        for b in &self.m {
            a = b.forward(a);
        }
        Tensor::cat(vec![a, self.cv2.forward(x)], 1)
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.cv3.forward(self.pre_cv3(x))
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

    /// Inference path: every part of the concatenation is a ConvBlock output (cv1's, each bottleneck's last block, a
    /// C3k's cv3), so each is written, with its BatchNorm, SiLU and residual add, straight into its channel slice of the
    /// concatenation buffer and the copies of `cat` disappear (`YOLO_CAT_INFER=0` turns this off).
    fn forward_cat(&self, x: Tensor<4>) -> Tensor<4> {
        let pre = self.cv1.conv.forward(x);
        let mut buf = yolo_kernels::cat_buffer(&pre, (2 + self.m.len()) * self.c);
        buf = self.cv1.bn_into(pre, None, buf, 0);
        let mut last = buf.clone().narrow(1, self.c, self.c);
        for (i, b) in self.m.iter().enumerate() {
            let off = (2 + i) * self.c;
            let (conv, block, resid) = match b {
                Inner::Bottleneck(b) => (b.cv2.conv.forward(b.cv1.forward(last.clone())), &b.cv2, b.add.then(|| last.clone())),
                Inner::C3k(k) => (k.cv3.conv.forward(k.pre_cv3(last.clone())), &k.cv3, None),
            };
            buf = block.bn_into(conv, resid, buf, off);
            last = buf.clone().narrow(1, off, self.c);
        }
        self.cv2.forward(buf)
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        if !x.device().is_autodiff() && !fp8_active(&x) && CAT_INFER.load(Ordering::Relaxed) {
            return self.forward_cat(x);
        }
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
        let attn = if logits.dtype() == burn::tensor::DType::F16 {
            softmax(logits.cast(burn::tensor::FloatDType::F32), 3).cast(burn::tensor::FloatDType::F16)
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
        // fp8 inference: the attention block runs in f16 (its logits and softmax need the precision); fp8 again after
        if fp8_active(&x) {
            let _plain = Fp8Suspend::new();
            return self.forward(x.cast(burn::tensor::FloatDType::F16)).cast(E4M3);
        }
        if fp8_train_active(&x) {
            let _plain = Fp8Suspend::new();
            let y = self.forward(yolo_kernels::storage_cast(x, false));
            return yolo_kernels::storage_cast(y, true);
        }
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
                let to = if half && D == 4 && t.dims()[1] > 1 { FloatDType::F16 } else { FloatDType::F32 };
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
