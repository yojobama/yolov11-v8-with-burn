// SPDX-License-Identifier: AGPL-3.0-or-later
//! Custom fused GPU kernels for the YOLO training forward pass.
//!
//! `scale_shift_silu(x, scale, shift) = silu(x * scale[c] + shift[c])` over an NCHW tensor, in a single pass.
//! Together with batch statistics computed by ordinary (differentiable) Burn ops this is a fused
//! BatchNorm + SiLU: the scale/shift are `gamma * invstd` and `beta - mean * gamma * invstd`.

// the backend-extension ops return tuples of up to five tensors
#![allow(clippy::type_complexity)]

use burn::backend::{
    TensorMetadata, Autodiff, Backend, Dispatch, backend_extension,
    autodiff::{
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    tensor::FloatTensor,
};
use burn::backend::fusion::custom::TensorSpec;
use burn::tensor::{Shape, Slice, Tensor};

mod kernel;
mod loss;
pub mod optim;

#[backend_extension(Cube, Autodiff, Fusion)]
pub trait YoloKernels: Backend {
    /// `silu(x * scale[c] + shift[c])`; `x` is `[N, C, H, W]`, `scale` and `shift` are `[C]`.
    #[fusion(dtype = x, shape = x)]
    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self>;

    /// `x + bias[c]` for `x` `[N, C, H, W]`, `bias` `[C]`, with a backward whose bias gradient uses a fast channel sum.
    #[fusion(dtype = x, shape = x)]
    fn channel_bias_add(x: FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self>;

    /// fp8 inference: `act(conv(x, w) * scale[c] + shift[c])` (square kernel, `stride`, `pad`, groups 1; `x` and `w`
    /// e4m3, or f16 for the first layer), the convolution with an f16 output, the rest fused, written as e4m3
    /// (`out_fp8`) or f16. Not differentiable (inference only).
    #[fusion(meta = |x, w, _scale, _shift, stride, pad, _act, out_fp8| {
        let (ho, wo) = ((x.shape[2] + 2 * *pad - w.shape[2]) / *stride + 1, (x.shape[3] + 2 * *pad - w.shape[3]) / *stride + 1);
        TensorSpec::new(Shape::new([x.shape[0], w.shape[0], ho, wo]), if *out_fp8 { burn::tensor::DType::F8E4M3 } else { burn::tensor::DType::F16 })
    })]
    #[allow(clippy::too_many_arguments)]
    fn conv_affine_act(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        shift: FloatTensor<Self>,
        stride: usize,
        pad: usize,
        act: bool,
        out_fp8: bool,
    ) -> FloatTensor<Self>;

    /// Inference: an uninitialised `[N, channels, H, W]` tensor (an NCHW view of a contiguous NHWC buffer) shaped like
    /// `like`, the target of [`bn_act_into`](Self::bn_act_into).
    #[fusion(meta = |like, channels| TensorSpec::new(Shape::new([like.shape[0], *channels, like.shape[2], like.shape[3]]), like.dtype))]
    fn cat_buffer(like: FloatTensor<Self>, channels: usize) -> FloatTensor<Self>;

    /// Inference: writes the BatchNorm (running statistics) + optional SiLU of `y`, plus `resid` when `has_resid`, into
    /// channels `offset..offset + C` of `buf` and returns `buf` (modified in place). Not differentiable.
    #[fusion(dtype = buf, shape = buf)]
    #[allow(clippy::too_many_arguments)]
    fn bn_act_into(
        y: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        var: FloatTensor<Self>,
        resid: FloatTensor<Self>,
        buf: FloatTensor<Self>,
        offset: usize,
        eps: f32,
        act: bool,
        has_resid: bool,
    ) -> FloatTensor<Self>;

    /// Inference: the anchors of the decoded `[B, 4 + nc, A]` output `dec` whose best class score exceeds `thr`, as an f32
    /// `[B, cap + 1, 4 + nc]` tensor: the first `cap` of them per image (anchor order) from row 1, and their number in
    /// `[b, 0, 0]`. Not differentiable.
    #[fusion(meta = |dec, cap, _thr| TensorSpec::new(Shape::new([dec.shape[0], *cap + 1, dec.shape[1]]), burn::tensor::DType::F32))]
    fn anchor_compact(dec: FloatTensor<Self>, cap: usize, thr: f32) -> FloatTensor<Self>;

    /// fp8 training: `conv(x, w)` (square kernel, `stride`, `pad`, groups 1) of an e4m3 activation `x` and an f16 weight
    /// `w`, output in `w`'s dtype (the e4m3 operand is converted to f16 while the GEMM stages it). Its backward keeps the
    /// gradients in `w`'s dtype: [`conv_mixed_backward`](Self::conv_mixed_backward).
    #[fusion(meta = |x, w, stride, pad| {
        let (ho, wo) = ((x.shape[2] + 2 * *pad - w.shape[2]) / *stride + 1, (x.shape[3] + 2 * *pad - w.shape[3]) / *stride + 1);
        TensorSpec::new(Shape::new([x.shape[0], w.shape[0], ho, wo]), w.dtype)
    })]
    fn conv_mixed(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self>;

    /// Backward of [`conv_mixed`](Self::conv_mixed) for the output gradient `dy` (`w`'s dtype): `(dx, dw)`, both in
    /// `dy`'s dtype. Not itself differentiable.
    #[fusion(meta = |x, w, dy, _stride, _pad| (TensorSpec::new(x.shape.clone(), dy.dtype), TensorSpec::new(w.shape.clone(), dy.dtype)))]
    fn conv_mixed_backward(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        dy: FloatTensor<Self>,
        stride: usize,
        pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// fp8 training: `x` stored as e4m3 (`to_fp8`) or f16, with a backward that passes the gradient on in f16 (Burn's
    /// cast would hand an e4m3 tensor an e4m3 gradient, which a scaled loss overflows). The autodiff implementation
    /// runs Burn's own (fusable) cast; this op itself is only the non-autodiff form of it.
    #[fusion(meta = |x, to_fp8| TensorSpec::new(x.shape.clone(), if *to_fp8 { burn::tensor::DType::F8E4M3 } else { burn::tensor::DType::F16 }))]
    fn storage_cast(x: FloatTensor<Self>, to_fp8: bool) -> FloatTensor<Self>;

    /// fp8 training convolution (README round 31): e4m3 activation `x`, f16 or f32 weight `w` (the parameter), which is
    /// scaled per output channel by a power of two and stored as e4m3. Returns `(y, w8, scale)`: the f16 output
    /// `y = scale[co] * conv(x, w)`, the e4m3 weight `w8` and `scale` `[co]` f32. Only `y` is differentiable; its
    /// gradient is the one with respect to `y` itself (the BatchNorm that follows takes `scale`).
    #[fusion(meta = |x, w, stride, pad| {
        let (ho, wo) = ((x.shape[2] + 2 * *pad - w.shape[2]) / *stride + 1, (x.shape[3] + 2 * *pad - w.shape[3]) / *stride + 1);
        (
            TensorSpec::new(Shape::new([x.shape[0], w.shape[0], ho, wo]), burn::tensor::DType::F16),
            TensorSpec::new(w.shape.clone(), burn::tensor::DType::F8E4M3),
            TensorSpec::new(Shape::new([w.shape[0]]), burn::tensor::DType::F32),
        )
    })]
    fn conv_fp8(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// Backward of [`conv_fp8`](Self::conv_fp8): `(dx, dw)` (both f16) from the gradient `dy` with respect to `y`.
    #[fusion(meta = |x, w8, _scale, _dy, _stride, _pad| (
        TensorSpec::new(x.shape.clone(), burn::tensor::DType::F16),
        TensorSpec::new(w8.shape.clone(), burn::tensor::DType::F16),
    ))]
    fn conv_fp8_backward(
        x: FloatTensor<Self>,
        w8: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        dy: FloatTensor<Self>,
        stride: usize,
        pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// Sum over N, H, W of an NCHW tensor, as `[C]`. Not differentiable.
    #[fusion(meta = |x| TensorSpec::new(Shape::new([x.shape[1]]), x.dtype))]
    fn channel_sum(x: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Training-mode BatchNorm with optional SiLU (`act`). `x`: `[N, C, H, W]` (f32 or f16); `gamma`/`beta` and the
    /// running statistics: `[C]` (f32). If `scaled`, `x` is `wscale[c]` times the convolution output the BatchNorm is
    /// defined on (see [`conv_fp8`](Self::conv_fp8)); the result is the same as for the unscaled output (`wscale` is
    /// ignored otherwise). Returns `(y, stats, running_mean, running_var)`: `y` in the dtype of `x` (e4m3 if
    /// `out_fp8`), `stats`
    /// `[2, C]` = batch mean and biased batch variance, and the running statistics after the momentum update. Only `y`
    /// is differentiable (its backward already accounts for the dependence of the statistics on `x`).
    #[fusion(meta = |x, gamma, _beta, rm, rv, _eps, _momentum, _act, out_fp8, _wscale, _scaled| (
        TensorSpec::new(x.shape.clone(), if *out_fp8 { burn::tensor::DType::F8E4M3 } else { x.dtype }),
        TensorSpec::new(Shape::new([2, x.shape[1]]), gamma.dtype), rm.clone(), rv.clone()))]
    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_train(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        running_mean: FloatTensor<Self>,
        running_var: FloatTensor<Self>,
        eps: f32,
        momentum: f32,
        act: bool,
        out_fp8: bool,
        wscale: FloatTensor<Self>,
        scaled: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// Backward of [`batch_norm_act_train`](Self::batch_norm_act_train) given the forward's `stats`.
    /// Returns `(dx, red)` with `red` `[2, C]` = `[dgamma; dbeta]`; `dx` in the dtype of `x`, or e5m2 if `dx_fp8`. Not
    /// itself differentiable.
    #[fusion(meta = |x, gamma, _beta, _stats, _grad, _eps, _act, dx_fp8| (
        TensorSpec::new(x.shape.clone(), if *dx_fp8 { burn::tensor::DType::F8E5M2 } else { x.dtype }),
        TensorSpec::new(Shape::new([2, x.shape[1]]), gamma.dtype)))]
    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_backward(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        stats: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        eps: f32,
        act: bool,
        dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// [`batch_norm_act_backward`](Self::batch_norm_act_backward) for an upstream gradient that arrived in two parts
    /// (`grad + grad2`, added inside the kernels).
    #[fusion(meta = |x, gamma, _beta, _stats, _grad, _grad2, _eps, _act, dx_fp8| (
        TensorSpec::new(x.shape.clone(), if *dx_fp8 { burn::tensor::DType::F8E5M2 } else { x.dtype }),
        TensorSpec::new(Shape::new([2, x.shape[1]]), gamma.dtype)))]
    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_backward2(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        stats: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        grad2: FloatTensor<Self>,
        eps: f32,
        act: bool,
        dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// One AdamW step on a whole tensor. The gradient is first multiplied by `grad_scale` (1 / loss scale), then
    /// clipped to L2 norm `max_norm` if `max_norm > 0` (per tensor, like Burn's `GradientClippingConfig::Norm`).
    /// If the gradient is not finite (only checked when its norm is computed: `max_norm > 0` or `grad_scale != 1`),
    /// the tensor is left unchanged. Returns `(param, moment_1, moment_2, flag_out)`, where `flag` `[1]` is a running
    /// count of tensors with non-finite gradients (`flag_out = flag + 0 or 1`). `decay` is `lr * weight_decay`;
    /// `bc1`/`bc2` are the bias corrections `1 - beta^t`.
    #[fusion(meta = |p, _g, m, v, flag, _lr, _b1, _b2, _eps, _decay, _bc1, _bc2, _max_norm, _gs| (p.clone(), m.clone(), v.clone(), flag.clone()))]
    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        p: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        flag: FloatTensor<Self>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        decay: f32,
        bc1: f32,
        bc2: f32,
        max_norm: f32,
        grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// [`adamw_step`](Self::adamw_step) for an f32 master weight `p` whose model copy (and so its gradient `g`) is
    /// f16: the gradient is read as f16 and the updated weight is also returned as f16, so the model needs no cast
    /// kernels. Returns `(master, moment_1, moment_2, flag_out, copy)`.
    #[fusion(meta = |p, g, m, v, flag, _lr, _b1, _b2, _eps, _decay, _bc1, _bc2, _max_norm, _gs| (p.clone(), m.clone(), v.clone(), flag.clone(), TensorSpec::new(p.shape.clone(), g.dtype)))]
    #[allow(clippy::too_many_arguments)]
    fn adamw_step_master(
        p: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        flag: FloatTensor<Self>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        decay: f32,
        bc1: f32,
        bc2: f32,
        max_norm: f32,
        grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// Fused YOLO detection loss (task-aligned assigner + CIoU, BCE and DFL losses), see [`detection_loss`].
    /// Returns `(items [3], assigned [B, A, 6], denom [1])`; only `items` is differentiable (w.r.t. `boxes` and
    /// `scores`). `gains` are the box, class and DFL gains.
    #[fusion(meta = |boxes, _s, _anc, labels, _bb, _mask, _k, _alpha, _beta, _gb, _gc, _gd| (
        TensorSpec::new(Shape::new([3]), labels.dtype),
        TensorSpec::new(Shape::new([boxes.shape[0], boxes.shape[2], 6]), labels.dtype),
        TensorSpec::new(Shape::new([1]), labels.dtype),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn detection_loss_fwd(
        boxes: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        anchors: FloatTensor<Self>,
        labels: FloatTensor<Self>,
        bboxes: FloatTensor<Self>,
        mask: FloatTensor<Self>,
        topk: u32,
        alpha: f32,
        beta: f32,
        box_gain: f32,
        cls_gain: f32,
        dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// Backward of [`detection_loss_fwd`](Self::detection_loss_fwd): `(d boxes, d scores)` for the upstream
    /// gradient `grad` `[3]` of the items. Not itself differentiable.
    #[fusion(meta = |boxes, scores, _anc, _asg, _den, _g, _gb, _gc, _gd| (boxes.clone(), scores.clone()))]
    #[allow(clippy::too_many_arguments)]
    fn detection_loss_bwd(
        boxes: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        anchors: FloatTensor<Self>,
        assigned: FloatTensor<Self>,
        denom: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        box_gain: f32,
        cls_gain: f32,
        dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl YoloKernels for burn_cubecl::CubeBackend {
    #[allow(clippy::too_many_arguments)]
    fn detection_loss_fwd(
        boxes: FloatTensor<Self>, scores: FloatTensor<Self>, anchors: FloatTensor<Self>, labels: FloatTensor<Self>,
        bboxes: FloatTensor<Self>, mask: FloatTensor<Self>, topk: u32, alpha: f32, beta: f32, box_gain: f32,
        cls_gain: f32, dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        loss::detection_loss_fwd(boxes, scores, anchors, labels, bboxes, mask, topk, alpha, beta, [box_gain, cls_gain, dfl_gain])
    }

    #[allow(clippy::too_many_arguments)]
    fn detection_loss_bwd(
        boxes: FloatTensor<Self>, scores: FloatTensor<Self>, anchors: FloatTensor<Self>, assigned: FloatTensor<Self>,
        denom: FloatTensor<Self>, grad: FloatTensor<Self>, box_gain: f32, cls_gain: f32, dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        loss::detection_loss_bwd(boxes, scores, anchors, assigned, denom, grad, [box_gain, cls_gain, dfl_gain])
    }

    fn channel_bias_add(x: FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        let c = x.shape()[1];
        Self::float_add(x, Self::float_reshape(bias, [1, c, 1, 1].into()))
    }

    fn channel_sum(x: FloatTensor<Self>) -> FloatTensor<Self> {
        kernel::channel_sum(x)
    }

    fn conv_fp8(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        kernel::conv_fp8(x, w, stride, pad)
    }

    fn conv_fp8_backward(
        x: FloatTensor<Self>, w8: FloatTensor<Self>, scale: FloatTensor<Self>, dy: FloatTensor<Self>, stride: usize, pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        kernel::conv_fp8_backward(x, w8, scale, dy, stride, pad)
    }

    fn conv_mixed(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        let dt = w.dtype;
        burn_cubecl::kernel::conv::conv_forward_out_dtype::<2>(x, w, conv_options(stride, pad), dt)
    }

    fn conv_mixed_backward(
        x: FloatTensor<Self>, w: FloatTensor<Self>, dy: FloatTensor<Self>, stride: usize, pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_cubecl::kernel::conv::{ConvStrategy, conv_data_backward, conv_weight_backward};
        let (xs, ws) = (x.shape(), w.shape());
        let o = conv_options(stride, pad);
        // the data gradient is Burn's, all f16; the weight gradient reads the e4m3 activation (see `conv_mixed`)
        let dx = conv_data_backward(dy.clone(), w, xs, o.clone(), ConvStrategy::Autotune).expect("conv data gradient");
        let dw = conv_weight_backward(x, dy, ws, o, ConvStrategy::Autotune).expect("conv weight gradient");
        (dx, dw)
    }

    fn storage_cast(x: FloatTensor<Self>, to_fp8: bool) -> FloatTensor<Self> {
        burn_cubecl::kernel::cast(x, storage_dtype(to_fp8))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_affine_act(
        x: FloatTensor<Self>, w: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>, stride: usize,
        pad: usize, act: bool, out_fp8: bool,
    ) -> FloatTensor<Self> {
        kernel::conv_affine_act(x, w, scale, shift, stride, pad, act, out_fp8)
    }

    fn cat_buffer(like: FloatTensor<Self>, channels: usize) -> FloatTensor<Self> {
        kernel::cat_buffer(like, channels)
    }

    fn anchor_compact(dec: FloatTensor<Self>, cap: usize, thr: f32) -> FloatTensor<Self> {
        kernel::anchor_compact(dec, cap, thr)
    }

    #[allow(clippy::too_many_arguments)]
    fn bn_act_into(
        y: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, mean: FloatTensor<Self>, var: FloatTensor<Self>,
        resid: FloatTensor<Self>, buf: FloatTensor<Self>, offset: usize, eps: f32, act: bool, has_resid: bool,
    ) -> FloatTensor<Self> {
        kernel::bn_act_into(y, gamma, beta, mean, var, resid, buf, offset, eps, act, has_resid)
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        p: FloatTensor<Self>, g: FloatTensor<Self>, m: FloatTensor<Self>, v: FloatTensor<Self>, flag: FloatTensor<Self>,
        lr: f32, beta1: f32, beta2: f32, eps: f32, decay: f32, bc1: f32, bc2: f32, max_norm: f32, grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (p, m, v, f, _) = kernel::adamw_step(p, g, m, v, flag, lr, beta1, beta2, eps, decay, bc1, bc2, max_norm, grad_scale, false);
        (p, m, v, f)
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step_master(
        p: FloatTensor<Self>, g: FloatTensor<Self>, m: FloatTensor<Self>, v: FloatTensor<Self>, flag: FloatTensor<Self>,
        lr: f32, beta1: f32, beta2: f32, eps: f32, decay: f32, bc1: f32, bc2: f32, max_norm: f32, grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        kernel::adamw_step(p, g, m, v, flag, lr, beta1, beta2, eps, decay, bc1, bc2, max_norm, grad_scale, true)
    }

    fn batch_norm_act_backward(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        eps: f32, act: bool, dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        kernel::batch_norm_act_backward(x, gamma, beta, stats, grad, None, eps, act, dx_fp8)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_backward2(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        grad2: FloatTensor<Self>, eps: f32, act: bool, dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        kernel::batch_norm_act_backward(x, gamma, beta, stats, grad, Some(grad2), eps, act, dx_fp8)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_train(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, running_mean: FloatTensor<Self>,
        running_var: FloatTensor<Self>, eps: f32, momentum: f32, act: bool, out_fp8: bool, wscale: FloatTensor<Self>,
        scaled: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        kernel::batch_norm_act_train(x, gamma, beta, running_mean, running_var, eps, momentum, act, out_fp8, scaled.then_some(wscale))
    }

    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self> {
        kernel::scale_shift_silu(x, scale, shift)
    }
}

impl<B: Backend + YoloKernels, C: CheckpointStrategy> YoloKernels for Autodiff<B, C> {
    #[allow(clippy::too_many_arguments)]
    fn detection_loss_fwd(
        boxes: FloatTensor<Self>, scores: FloatTensor<Self>, anchors: FloatTensor<Self>, labels: FloatTensor<Self>,
        bboxes: FloatTensor<Self>, mask: FloatTensor<Self>, topk: u32, alpha: f32, beta: f32, box_gain: f32,
        cls_gain: f32, dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct LossBackward {
            gains: [f32; 3],
        }

        impl<B: Backend + YoloKernels> Backward<B, 2> for LossBackward {
            // boxes, scores, anchors, assigned, denom
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_boxes, node_scores] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (boxes, scores, anchors, assigned, denom) = ops.state;
                let [gb, gc, gd] = self.gains;
                let (dboxes, dscores) = B::detection_loss_bwd(boxes, scores, anchors, assigned, denom, g, gb, gc, gd);
                if let Some(node) = node_boxes {
                    grads.register::<B>(node.id, dboxes);
                }
                if let Some(node) = node_scores {
                    grads.register::<B>(node.id, dscores);
                }
            }
        }

        let (bp, sp) = (boxes.primitive().clone(), scores.primitive().clone());
        let prep = LossBackward { gains: [box_gain, cls_gain, dfl_gain] }
            .prepare::<C>([boxes.node(), scores.node()])
            .compute_bound()
            .stateful();
        let anchors = anchors.into_primitive();
        let (items, assigned, denom) = B::detection_loss_fwd(
            boxes.into_primitive(), scores.into_primitive(), anchors.clone(), labels.into_primitive(), bboxes.into_primitive(),
            mask.into_primitive(), topk, alpha, beta, box_gain, cls_gain, dfl_gain,
        );
        let w = FloatTensor::<Self>::new;
        match prep {
            OpsKind::Tracked(prep) => {
                let items = prep.finish((bp, sp, anchors, assigned.clone(), denom.clone()), items);
                (items, w(assigned), w(denom))
            }
            OpsKind::UnTracked(prep) => (prep.finish(items), w(assigned), w(denom)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn detection_loss_bwd(
        boxes: FloatTensor<Self>, scores: FloatTensor<Self>, anchors: FloatTensor<Self>, assigned: FloatTensor<Self>,
        denom: FloatTensor<Self>, grad: FloatTensor<Self>, box_gain: f32, cls_gain: f32, dfl_gain: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (gb, gs) = B::detection_loss_bwd(
            boxes.into_primitive(), scores.into_primitive(), anchors.into_primitive(), assigned.into_primitive(),
            denom.into_primitive(), grad.into_primitive(), box_gain, cls_gain, dfl_gain,
        );
        (FloatTensor::<Self>::new(gb), FloatTensor::<Self>::new(gs))
    }

    fn channel_sum(x: FloatTensor<Self>) -> FloatTensor<Self> {
        FloatTensor::<Self>::new(B::channel_sum(x.into_primitive()))
    }

    fn conv_mixed(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct ConvBackward {
            stride: usize,
            pad: usize,
        }

        impl<B: Backend + YoloKernels> Backward<B, 2> for ConvBackward {
            // the e4m3 activation and the weight
            type State = (FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_w] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (x, w) = ops.state;
                let (dx, dw) = B::conv_mixed_backward(x, w, g, self.stride, self.pad);
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_w {
                    grads.register::<B>(node.id, dw);
                }
            }
        }

        match (ConvBackward { stride, pad }).prepare::<C>([x.node(), w.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp) = (x.primitive().clone(), w.primitive().clone());
                let y = B::conv_mixed(x.into_primitive(), w.into_primitive(), stride, pad);
                prep.finish((xp, wp), y)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::conv_mixed(x.into_primitive(), w.into_primitive(), stride, pad)),
        }
    }

    fn conv_mixed_backward(
        x: FloatTensor<Self>, w: FloatTensor<Self>, dy: FloatTensor<Self>, stride: usize, pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dw) = B::conv_mixed_backward(x.into_primitive(), w.into_primitive(), dy.into_primitive(), stride, pad);
        (FloatTensor::<Self>::new(dx), FloatTensor::<Self>::new(dw))
    }

    fn conv_fp8(x: FloatTensor<Self>, w: FloatTensor<Self>, stride: usize, pad: usize) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct Fp8ConvBackward {
            stride: usize,
            pad: usize,
        }

        impl<B: Backend + YoloKernels> Backward<B, 2> for Fp8ConvBackward {
            // the e4m3 activation, the e4m3 weight, the per-channel scale
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_w] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (x, w8, scale) = ops.state;
                let (dx, dw) = B::conv_fp8_backward(x, w8, scale, g, self.stride, self.pad);
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_w {
                    grads.register::<B>(node.id, dw);
                }
            }
        }

        let prep = (Fp8ConvBackward { stride, pad }).prepare::<C>([x.node(), w.node()]).compute_bound().stateful();
        let xp = x.primitive().clone();
        let (y, w8, scale) = B::conv_fp8(x.into_primitive(), w.into_primitive(), stride, pad);
        let wrap = FloatTensor::<Self>::new;
        match prep {
            OpsKind::Tracked(prep) => {
                let y = prep.finish((xp, w8.clone(), scale.clone()), y);
                (y, wrap(w8), wrap(scale))
            }
            OpsKind::UnTracked(prep) => (prep.finish(y), wrap(w8), wrap(scale)),
        }
    }

    fn conv_fp8_backward(
        x: FloatTensor<Self>, w8: FloatTensor<Self>, scale: FloatTensor<Self>, dy: FloatTensor<Self>, stride: usize, pad: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dw) = B::conv_fp8_backward(x.into_primitive(), w8.into_primitive(), scale.into_primitive(), dy.into_primitive(), stride, pad);
        (FloatTensor::<Self>::new(dx), FloatTensor::<Self>::new(dw))
    }

    fn storage_cast(x: FloatTensor<Self>, to_fp8: bool) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Backwards;

        impl<B: Backend> Backward<B, 1> for Backwards {
            type State = ();

            fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                if let Some(node) = node_x {
                    // the gradient stays in its own (f16) dtype; an fp8 one (from an op that gave its gradient the
                    // dtype of its fp8 input) is widened
                    let g = if is_fp8_dtype(g.dtype()) { B::float_cast(g, burn::tensor::FloatDType::F16) } else { g };
                    grads.register::<B>(node.id, g);
                }
            }
        }

        let to = if to_fp8 { burn::tensor::FloatDType::F8E4M3 } else { burn::tensor::FloatDType::F16 };
        // compute bound: under checkpointing it is kept, not recomputed (that would need a retro-forward)
        let prep = Backwards.prepare::<C>([x.node()]).compute_bound();
        prep.stateless(B::float_cast(x.into_primitive(), to))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_affine_act(
        x: FloatTensor<Self>, w: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>, stride: usize,
        pad: usize, act: bool, out_fp8: bool,
    ) -> FloatTensor<Self> {
        FloatTensor::<Self>::new(B::conv_affine_act(
            x.into_primitive(), w.into_primitive(), scale.into_primitive(), shift.into_primitive(), stride, pad, act, out_fp8,
        ))
    }

    fn cat_buffer(like: FloatTensor<Self>, channels: usize) -> FloatTensor<Self> {
        FloatTensor::<Self>::new(B::cat_buffer(like.into_primitive(), channels))
    }

    fn anchor_compact(dec: FloatTensor<Self>, cap: usize, thr: f32) -> FloatTensor<Self> {
        FloatTensor::<Self>::new(B::anchor_compact(dec.into_primitive(), cap, thr))
    }

    #[allow(clippy::too_many_arguments)]
    fn bn_act_into(
        y: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, mean: FloatTensor<Self>, var: FloatTensor<Self>,
        resid: FloatTensor<Self>, buf: FloatTensor<Self>, offset: usize, eps: f32, act: bool, has_resid: bool,
    ) -> FloatTensor<Self> {
        FloatTensor::<Self>::new(B::bn_act_into(
            y.into_primitive(), gamma.into_primitive(), beta.into_primitive(), mean.into_primitive(), var.into_primitive(),
            resid.into_primitive(), buf.into_primitive(), offset, eps, act, has_resid,
        ))
    }

    fn channel_bias_add(x: FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Backwards;

        impl<B: Backend + YoloKernels> Backward<B, 2> for Backwards {
            type State = ();

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_b] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                if let Some(node) = node_b {
                    grads.register::<B>(node.id, B::channel_sum(g.clone()));
                }
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, g);
                }
            }
        }

        let prep = Backwards.prepare::<C>([x.node(), bias.node()]).compute_bound();
        prep.stateless(B::channel_bias_add(x.into_primitive(), bias.into_primitive()))
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        p: FloatTensor<Self>, g: FloatTensor<Self>, m: FloatTensor<Self>, v: FloatTensor<Self>, flag: FloatTensor<Self>,
        lr: f32, beta1: f32, beta2: f32, eps: f32, decay: f32, bc1: f32, bc2: f32, max_norm: f32, grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        // Optimiser updates are never differentiated: run on the primitives, untracked.
        let (p, m, v, f) = B::adamw_step(
            p.into_primitive(), g.into_primitive(), m.into_primitive(), v.into_primitive(), flag.into_primitive(),
            lr, beta1, beta2, eps, decay, bc1, bc2, max_norm, grad_scale,
        );
        (FloatTensor::<Self>::new(p), FloatTensor::<Self>::new(m), FloatTensor::<Self>::new(v), FloatTensor::<Self>::new(f))
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step_master(
        p: FloatTensor<Self>, g: FloatTensor<Self>, m: FloatTensor<Self>, v: FloatTensor<Self>, flag: FloatTensor<Self>,
        lr: f32, beta1: f32, beta2: f32, eps: f32, decay: f32, bc1: f32, bc2: f32, max_norm: f32, grad_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (p, m, v, f, c) = B::adamw_step_master(
            p.into_primitive(), g.into_primitive(), m.into_primitive(), v.into_primitive(), flag.into_primitive(),
            lr, beta1, beta2, eps, decay, bc1, bc2, max_norm, grad_scale,
        );
        let w = FloatTensor::<Self>::new;
        (w(p), w(m), w(v), w(f), w(c))
    }

    fn batch_norm_act_backward(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        eps: f32, act: bool, dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        // Only called from backward passes, which are not differentiated again: run on the primitives, untracked.
        let (dx, red) = B::batch_norm_act_backward(
            x.into_primitive(), gamma.into_primitive(), beta.into_primitive(), stats.into_primitive(), grad.into_primitive(), eps, act,
            dx_fp8,
        );
        (FloatTensor::<Self>::new(dx), FloatTensor::<Self>::new(red))
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_backward2(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        grad2: FloatTensor<Self>, eps: f32, act: bool, dx_fp8: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, red) = B::batch_norm_act_backward2(
            x.into_primitive(), gamma.into_primitive(), beta.into_primitive(), stats.into_primitive(), grad.into_primitive(),
            grad2.into_primitive(), eps, act, dx_fp8,
        );
        (FloatTensor::<Self>::new(dx), FloatTensor::<Self>::new(red))
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_norm_act_train(
        x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, running_mean: FloatTensor<Self>,
        running_var: FloatTensor<Self>, eps: f32, momentum: f32, act: bool, out_fp8: bool, wscale: FloatTensor<Self>,
        scaled: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct BnBackward {
            eps: f32,
            act: bool,
            // the gradient of the convolution output is e5m2 (the convolution is `conv_fp8`: `scaled`)
            dx_fp8: bool,
        }

        impl<B: Backend + YoloKernels> Backward<B, 3> for BnBackward {
            // x, gamma, beta, stats
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_g, node_b] = ops.parents;
                // The activation may feed several ops (e.g. a concat and the next block): the gradient parts come
                // unsummed (local burn-autodiff patch) and the first two are added inside the kernels.
                let mut parts = grads.consume_parts::<B>(&ops.node).into_iter();
                let g = parts.next().expect("at least one gradient");
                let g2 = parts.reduce(|a, b| B::float_add(a, b));
                let (x, gamma, beta, stats) = ops.state;
                let c = x.shape()[1];
                let (dx, red) = match g2 {
                    Some(g2) => B::batch_norm_act_backward2(x, gamma, beta, stats, g, g2, self.eps, self.act, self.dx_fp8),
                    None => B::batch_norm_act_backward(x, gamma, beta, stats, g, self.eps, self.act, self.dx_fp8),
                };

                if let Some(node) = node_x {
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_g {
                    let dgamma = B::float_slice(red.clone(), &[Slice::new(0, Some(1), 1), Slice::new(0, Some(c as isize), 1)]);
                    grads.register::<B>(node.id, B::float_reshape(dgamma, [c].into()));
                }
                if let Some(node) = node_b {
                    let dbeta = B::float_slice(red, &[Slice::new(1, Some(2), 1), Slice::new(0, Some(c as isize), 1)]);
                    grads.register::<B>(node.id, B::float_reshape(dbeta, [c].into()));
                }
            }
        }

        let (xp, gp, bp) = (x.primitive().clone(), gamma.primitive().clone(), beta.primitive().clone());
        let prep = BnBackward { eps, act, dx_fp8: scaled && grad_fp8_enabled() }.prepare::<C>([x.node(), gamma.node(), beta.node()]).compute_bound().stateful();
        let (y, stats, rm, rv) = B::batch_norm_act_train(
            x.into_primitive(), gamma.into_primitive(), beta.into_primitive(), running_mean.into_primitive(), running_var.into_primitive(),
            eps, momentum, act, out_fp8, wscale.into_primitive(), scaled,
        );
        let (rm, rv) = (FloatTensor::<Self>::new(rm), FloatTensor::<Self>::new(rv));
        match prep {
            OpsKind::Tracked(prep) => {
                let y = prep.finish((xp, gp, bp, stats.clone()), y);
                (y, FloatTensor::<Self>::new(stats), rm, rv)
            }
            OpsKind::UnTracked(prep) => (prep.finish(y), FloatTensor::<Self>::new(stats), rm, rv),
        }
    }

    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Backwards;

        impl<B: Backend> Backward<B, 3> for Backwards {
            // The forward inputs; `z` is recomputed here instead of being stored.
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_s, node_t] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (x, scale, shift) = ops.state;
                let shape = x.shape();
                let c = shape[1];
                let (s4, t4) = (B::float_reshape(scale, [1, c, 1, 1].into()), B::float_reshape(shift, [1, c, 1, 1].into()));

                // z = x*s + t;  dz = g * sig(z) * (1 + z * (1 - sig(z)))
                let z = B::float_add(B::float_mul(x.clone(), s4.clone()), t4);
                let sig = B::sigmoid(z.clone());
                let one_minus = B::float_add_scalar(B::float_neg(sig.clone()), 1.0.into());
                let slope = B::float_add_scalar(B::float_mul(z, one_minus), 1.0.into());
                let dz = B::float_mul(g, B::float_mul(sig, slope));

                let reduce = |t: FloatTensor<B>| {
                    // sum over N, H, W -> [C]
                    let t = B::float_sum_dim(t, 0);
                    let t = B::float_sum_dim(t, 2);
                    let t = B::float_sum_dim(t, 3);
                    B::float_reshape(t, [c].into())
                };
                if let Some(node) = node_s {
                    grads.register::<B>(node.id, reduce(B::float_mul(dz.clone(), x)));
                }
                if let Some(node) = node_t {
                    grads.register::<B>(node.id, reduce(dz.clone()));
                }
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, B::float_mul(dz, s4));
                }
            }
        }

        match Backwards.prepare::<C>([x.node(), scale.node(), shift.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, sp, tp) = (x.primitive().clone(), scale.primitive().clone(), shift.primitive().clone());
                let out = B::scale_shift_silu(x.into_primitive(), scale.into_primitive(), shift.into_primitive());
                prep.finish((xp, sp, tp), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::scale_shift_silu(x.into_primitive(), scale.into_primitive(), shift.into_primitive())),
        }
    }
}

/// Fused YOLO detection loss: the task-aligned assigner and the gain-weighted box (CIoU), class (BCE) and DFL
/// losses, each divided by the sum of the target scores (at least 1), as `[3]` = (box, cls, dfl). Differentiable
/// with respect to `boxes` `[B, 4*reg_max, A]` and `scores` `[B, nc, A]` (logits). `anchors` `[A, 3]` = anchor
/// centre (x, y) in grid units and its stride; `labels`, `mask` `[B, M]`; `bboxes` `[B, M, 4]` xyxy in pixels.
#[allow(clippy::too_many_arguments)]
pub fn detection_loss(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    anchors: Tensor<2>,
    labels: Tensor<2>,
    bboxes: Tensor<3>,
    mask: Tensor<2>,
    topk: u32,
    alpha: f32,
    beta: f32,
    gains: [f32; 3],
) -> Tensor<1> {
    let (items, _, _) = <Dispatch as YoloKernels>::detection_loss_fwd(
        boxes.into_dispatch(), scores.into_dispatch(), anchors.into_dispatch(), labels.into_dispatch(),
        bboxes.into_dispatch(), mask.into_dispatch(), topk, alpha, beta, gains[0], gains[1], gains[2],
    );
    Tensor::from_dispatch(items)
}

/// Fused `silu(x * scale[c] + shift[c])`. `x`: `[N, C, H, W]`, `scale`/`shift`: `[C]`.
/// fp8 inference ConvBlock: `act(conv(x, w) * scale[c] + shift[c])` with the convolution output in f16 and the result
/// in e4m3 (`out_fp8`) or f16. See [`YoloKernels::conv_affine_act`].
#[allow(clippy::too_many_arguments)]
pub fn conv_affine_act(x: Tensor<4>, w: Tensor<4>, scale: Tensor<1>, shift: Tensor<1>, stride: usize, pad: usize, act: bool, out_fp8: bool) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::conv_affine_act(
        x.into_dispatch(), w.into_dispatch(), scale.into_dispatch(), shift.into_dispatch(), stride, pad, act, out_fp8,
    ))
}

/// fp8 training convolution: e4m3 activation `x`, f16 weight `w`, f16 output; gradients stay f16. See
/// [`YoloKernels::conv_mixed`].
pub fn conv_mixed(x: Tensor<4>, w: Tensor<4>, stride: usize, pad: usize) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::conv_mixed(x.into_dispatch(), w.into_dispatch(), stride, pad))
}

/// fp8 training convolution: `(y, scale)` with `y` (f16) `= scale[co] * conv(x, w)` for an e4m3 activation `x` and the
/// weight `w` (f16 or f32) stored as e4m3 scaled per output channel by the power of two `scale` (`[co]`, f32). Pass
/// `scale` as `wscale` to [`batch_norm_act_train`]. Gradients with respect to `x` and `w` are f16. See
/// [`YoloKernels::conv_fp8`].
pub fn conv_fp8(x: Tensor<4>, w: Tensor<4>, stride: usize, pad: usize) -> (Tensor<4>, Tensor<1>) {
    let (y, _w8, scale) = <Dispatch as YoloKernels>::conv_fp8(x.into_dispatch(), w.into_dispatch(), stride, pad);
    (Tensor::from_dispatch(y), Tensor::from_dispatch(scale))
}

/// `x` stored as e4m3 (`to_fp8`) or f16, its gradient kept f16. On a non-autodiff tensor this is a plain cast (which
/// fusion can fuse); see [`YoloKernels::storage_cast`].
pub fn storage_cast(x: Tensor<4>, to_fp8: bool) -> Tensor<4> {
    let to = if to_fp8 { burn::tensor::FloatDType::F8E4M3 } else { burn::tensor::FloatDType::F16 };
    if x.dtype() == to.into() {
        return x;
    }
    if !x.device().is_autodiff() {
        return x.cast(to);
    }
    Tensor::from_dispatch(<Dispatch as YoloKernels>::storage_cast(x.into_dispatch(), to_fp8))
}

/// Inference: an uninitialised tensor shaped `[N, channels, H, W]` like `like` (see [`bn_act_into`]).
pub fn cat_buffer(like: &Tensor<4>, channels: usize) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::cat_buffer(like.clone().into_dispatch(), channels))
}

/// Inference: the anchors of the decoded output `dec` (`[B, 4 + nc, A]`) whose best class score exceeds `thr`, as an f32
/// `[B, cap + 1, 4 + nc]` tensor: the first `cap` of them per image (in anchor order) from row 1, and the number of such
/// anchors (possibly above `cap`) in element `[b, 0, 0]`.
pub fn anchor_compact(dec: Tensor<3>, cap: usize, thr: f32) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::anchor_compact(dec.into_dispatch(), cap, thr))
}

/// Inference: the BatchNorm (running statistics) + optional SiLU of the convolution output `y`, plus `resid` if given,
/// written into channels `offset..` of `buf` (from [`cat_buffer`]); returns `buf`. `buf` is modified in place, so
/// continue with the returned handle only. Not differentiable.
#[allow(clippy::too_many_arguments)]
pub fn bn_act_into(
    y: Tensor<4>, gamma: Tensor<1>, beta: Tensor<1>, mean: Tensor<1>, var: Tensor<1>, resid: Option<Tensor<4>>,
    buf: Tensor<4>, offset: usize, eps: f32, act: bool,
) -> Tensor<4> {
    let has_resid = resid.is_some();
    let resid = resid.unwrap_or_else(|| y.clone());
    Tensor::from_dispatch(<Dispatch as YoloKernels>::bn_act_into(
        y.into_dispatch(), gamma.into_dispatch(), beta.into_dispatch(), mean.into_dispatch(), var.into_dispatch(),
        resid.into_dispatch(), buf.into_dispatch(), offset, eps, act, has_resid,
    ))
}

pub fn scale_shift_silu(x: Tensor<4>, scale: Tensor<1>, shift: Tensor<1>) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::scale_shift_silu(x.into_dispatch(), scale.into_dispatch(), shift.into_dispatch()))
}

/// Fused training-mode BatchNorm with optional SiLU (`act`), including the running-statistics update
/// (`running = (1 - momentum) * running + momentum * batch`, biased batch variance, as Burn's `BatchNorm`).
/// `x` may be f16 (the statistics and parameters stay f32; the output has the dtype of `x`, or e4m3 if `out_fp8`).
/// Returns `(y, stats [2, C] = [mean; variance], new running mean, new running var)`.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_act_train(
    x: Tensor<4>,
    gamma: Tensor<1>,
    beta: Tensor<1>,
    running_mean: Tensor<1>,
    running_var: Tensor<1>,
    eps: f32,
    momentum: f32,
    act: bool,
    out_fp8: bool,
    wscale: Option<Tensor<1>>,
) -> (Tensor<4>, Tensor<2>, Tensor<1>, Tensor<1>) {
    let scaled = wscale.is_some();
    let wscale = wscale.unwrap_or_else(|| gamma.clone());
    let (y, stats, rm, rv) = <Dispatch as YoloKernels>::batch_norm_act_train(
        x.into_dispatch(), gamma.into_dispatch(), beta.into_dispatch(), running_mean.into_dispatch(), running_var.into_dispatch(),
        eps, momentum, act, out_fp8, wscale.into_dispatch(), scaled,
    );
    (Tensor::from_dispatch(y), Tensor::from_dispatch(stats), Tensor::from_dispatch(rm), Tensor::from_dispatch(rv))
}

/// Fused training-mode BatchNorm + SiLU without running statistics. Returns the activation and `[2, C]` batch statistics
/// (mean, biased variance).
pub fn batch_norm_silu_train(x: Tensor<4>, gamma: Tensor<1>, beta: Tensor<1>, eps: f32) -> (Tensor<4>, Tensor<2>) {
    let (c, dev) = (gamma.dims()[0], gamma.device());
    let (y, stats, _, _) = batch_norm_act_train(x, gamma, beta, Tensor::zeros([c], &dev), Tensor::ones([c], &dev), eps, 0.0, true, false, None);
    (y, stats)
}

/// `x + bias[c]` (`x`: `[N, C, H, W]`, `bias`: `[C]`) whose bias gradient uses a fast custom channel reduction.
pub fn channel_bias_add(x: Tensor<4>, bias: Tensor<1>) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::channel_bias_add(x.into_dispatch(), bias.into_dispatch()))
}

/// Runs `f` once with every kernel launch discarded and its kernel queued (Burn's `CompileOnly` process mode), so
/// the kernels a workload needs compile together, on all cores, at the next real launch, instead of one at a time
/// as each is first launched. `YOLO_PRECOMPILE=0` skips it.
///
/// `f` must not read a tensor back (its values are garbage) and must not keep anything it creates: run it on clones
/// of the model and optimiser and drop the results. Kernels that only show up later (data-dependent paths) still
/// compile when they are first launched. Returns how many kernels it queued.
static IN_COMPILE_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a [`compile_pass`] is running: its launches are discarded, so nothing computed now may be cached.
/// Whether the BatchNorm after an fp8 convolution hands its backward pass an e5m2 gradient (`YOLO_FP8_GRAD=0`: f16, the
/// convolution's data and weight gradients then run through the f16 matrix units).
fn grad_fp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("YOLO_FP8_GRAD").map(|v| v != "0").unwrap_or(true))
}

fn conv_options(stride: usize, pad: usize) -> burn::tensor::ops::ConvOptions<2> {
    burn::tensor::ops::ConvOptions::new([stride, stride], [pad, pad], [1, 1], 1)
}

fn storage_dtype(to_fp8: bool) -> burn::tensor::DType {
    if to_fp8 { burn::tensor::DType::F8E4M3 } else { burn::tensor::DType::F16 }
}

fn is_fp8_dtype(d: burn::tensor::DType) -> bool {
    matches!(d, burn::tensor::DType::F8E4M3 | burn::tensor::DType::F8E5M2)
}

pub fn in_compile_pass() -> bool {
    IN_COMPILE_PASS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn compile_pass(device: &burn::tensor::Device, what: &str, f: impl FnOnce()) -> u64 {
    if std::env::var("YOLO_PRECOMPILE").is_ok_and(|v| v == "0") {
        return 0;
    }
    let t0 = std::time::Instant::now();
    let guard = match device.mode(burn::tensor::ProcessMode::CompileOnly) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("compile pass ({what}) not available: {e:?}");
            return 0;
        }
    };
    IN_COMPILE_PASS.store(true, std::sync::atomic::Ordering::Relaxed);
    f();
    IN_COMPILE_PASS.store(false, std::sync::atomic::Ordering::Relaxed);
    match guard.close() {
        Ok(s) => {
            let c = s.compilation;
            if c.registered > 0 {
                eprintln!(
                    "compile pass ({what}): {} kernels queued ({:.2} s), they compile at the next launch",
                    c.registered,
                    t0.elapsed().as_secs_f64()
                );
            }
            c.registered
        }
        Err(e) => {
            eprintln!("compile pass ({what}): {e:?}");
            0
        }
    }
}

/// Turn on CubeCL's persistent kernel cache (compiled SPIR-V is kept in CubeCL's environment database), so only the
/// first run pays the 2-3 minute kernel compilation; `YOLO_NO_KERNEL_CACHE=1` disables it.
///
/// `fresh_autotune`: ignore autotune results stored by earlier runs and tune again in this process. Re-tuning costs
/// 1-2 min at start-up for ~1 ms (3-4 %) faster training steps than reusing stored results, so it only pays off
/// for runs of several hours (`train --fresh-autotune`). An explicit `CUBECL_AUTOTUNE_CACHE` setting wins.
///
/// Call before any device is created; settings from a `cubecl.toml` and other `CUBECL_*` variables are kept.
pub fn configure_cubecl(fresh_autotune: bool) {
    use burn_cubecl::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
    // Persisted autotune keys do not record the f32 stage precision (local cubek-matmul patch,
    // `CUBEK_F32_STAGE`), so each setting (and mixed precision, below) gets its own CubeCL environment (database
    // file); otherwise kernel choices tuned for one would be reused for the other.
    let mut cfg = CubeClRuntimeConfig::from_current_dir().override_from_env();
    if let Ok(stage) = std::env::var("CUBEK_F32_STAGE")
        && matches!(stage.as_str(), "f16" | "bf16" | "e4m3")
    {
        cfg.environment.name = format!("{}-f32stage-{stage}", cfg.environment.name);
    }
    // The Vulkan runtime lets kernels use 8-component lines by default (local cubecl-wgpu patch, narrowed with
    // `CUBECL_WGPU_MAX_VECTOR=4`). Choices tuned for 4-component lines are not valid for those kernels, so any other
    // width gets its own database; the name for 4 is the one earlier runs stored.
    let width = std::env::var("CUBECL_WGPU_MAX_VECTOR").unwrap_or_else(|_| "8".into());
    if width != "4" {
        cfg.environment.name = format!("{}-vec{width}", cfg.environment.name);
    }
    // Mixed-precision runs (YOLO_AMP) tune different kernels for the same layers; keep their stored choices apart.
    if std::env::var_os("YOLO_AMP").is_some_and(|v| v != "0") {
        cfg.environment.name = format!("{}-amp", cfg.environment.name);
    }
    if std::env::var_os("YOLO_NO_KERNEL_CACHE").is_none() {
        cfg.compilation.cache = true;
    }
    if fresh_autotune && std::env::var_os("CUBECL_AUTOTUNE_CACHE").is_none() {
        cfg.autotune.disable_cache = true;
    }
    CubeClRuntimeConfig::try_set(cfg);
}
