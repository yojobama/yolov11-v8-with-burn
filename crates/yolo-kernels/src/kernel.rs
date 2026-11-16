// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::backend::cubecl::dtype_to_storage_type;
use burn_cubecl::{kernel::into_contiguous, ops::{numeric::empty_device_dtype, permute_nchw_to_nhwc, permute_nhwc_to_nchw}, tensor::CubeTensor};
use burn::backend::TensorMetadata;
use burn_cubecl::cubecl;
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
use cubecl::{calculate_cube_count_elemwise, prelude::*};


/// Burn's convolutions return NHWC buffers viewed as NCHW (a permutation, no copy). Reading such a tensor as NCHW
/// forces a layout copy, so the BatchNorm kernels take either layout directly: this returns a tensor whose buffer
/// can be read linearly, and whether that buffer is NHWC.
fn plain_layout(x: CubeTensor) -> (CubeTensor, bool) {
    if x.meta.shape()[1] > 1 && !x.is_contiguous() {
        let v = permute_nchw_to_nhwc(x.clone());
        if v.is_contiguous() {
            return (v, true);
        }
    }
    (into_contiguous(x), false)
}

/// `t` as a linearly readable buffer in the given layout (a copy only if its layout differs).
fn in_layout(t: CubeTensor, nhwc: bool) -> CubeTensor {
    if nhwc { into_contiguous(permute_nchw_to_nhwc(t)) } else { into_contiguous(t) }
}

/// A new output tensor of NCHW shape `shape`; returns `(buffer to write linearly, tensor to return)`. In NHWC mode
/// the buffer is `[N, H, W, C]` and the returned tensor is its NCHW view.
fn alloc_like(like: &CubeTensor, shape: &burn::tensor::Shape, nhwc: bool) -> (CubeTensor, CubeTensor) {
    let (client, device, dtype) = (like.client.clone(), like.device.clone(), like.dtype);
    if nhwc {
        let buf = empty_device_dtype(client, device, burn::tensor::Shape::new([shape[0], shape[2], shape[3], shape[1]]), dtype);
        let view = permute_nhwc_to_nchw(buf.clone());
        (buf, view)
    } else {
        let buf = empty_device_dtype(client, device, shape.clone(), dtype);
        (buf.clone(), buf)
    }
}

/// `(channel stride, element stride)` of a layout for the per-channel reductions.
fn reduce_strides(channels: usize, hw: usize, nhwc: bool) -> (u32, u32) {
    if nhwc { (1, channels as u32) } else { (hw as u32, 1) }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn scale_shift_silu_kernel<F: Float>(
    x: LinearView<'_, F>,
    scale: LinearView<'_, F>,
    shift: LinearView<'_, F>,
    mut output: LinearViewMut<'_, F>,
    hw: u32,
    channels: u32,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let z = x.read(ABSOLUTE_POS) * scale.read(c) + shift.read(c);
    output.write(ABSOLUTE_POS, z / (F::new(1.0) + F::exp(-z)));
}

pub(crate) fn scale_shift_silu(x: CubeTensor, scale: CubeTensor, shift: CubeTensor) -> CubeTensor {
    let x = into_contiguous(x);
    let scale = into_contiguous(scale);
    let shift = into_contiguous(shift);
    let shape = x.shape();
    assert_eq!(shape.num_dims(), 4, "scale_shift_silu expects NCHW input");
    let (channels, hw) = (shape[1] as u32, (shape[2] * shape[3]) as u32);
    let output = empty_device_dtype(x.client.clone(), x.device.clone(), shape.clone(), x.dtype);

    let n = shape.num_elements();
    let cube_dim = CubeDim::new(&x.client, n);
    let cube_count = calculate_cube_count_elemwise(&x.client, n, cube_dim);
    let dtype = x.dtype;
    let address = [x.required_address_type(), output.required_address_type()].into_iter().max().unwrap_or_default();
    unsafe {
        scale_shift_silu_kernel::launch_unchecked(
            &output.client,
            cube_count,
            cube_dim,
            address,
            x.into_linear_view(),
            scale.into_linear_view(),
            shift.into_linear_view(),
            output.clone().into_linear_view(),
            hw,
            channels,
            dtype_to_storage_type(dtype),
        );
    }
    output
}

// ---------------------------------------------------------------------------------------------
// Batch-norm training forward: per-channel statistics (two-stage reduction) + fused normalise/SiLU.
// ---------------------------------------------------------------------------------------------

/// Stage 1. Thread `t` handles channel `t / p`, striding over its share of the `N*H*W` elements and writing
/// the sum and sum of squares of `x - K` (K = the channel's first element, which keeps the variance
/// numerically stable when the mean is large) plus K itself, into a `[3, C, P]` buffer.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_partial<F: Float>(
    x: LinearView<'_, F>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    channels: u32,
    hw: u32,
    sc: u32,
    sk: u32,
    p: u32,
    #[define(F)] _dtype: ElemType,
) {
    let t = ABSOLUTE_POS;
    let cp = (channels * p) as usize;
    if t >= cp {
        terminate!();
    }
    // NHWC buffers are read with consecutive threads on consecutive channels (coalesced); NCHW with consecutive
    // threads on consecutive positions of one channel.
    let nhwc = sk != 1;
    let mut c = t / (p as usize);
    let mut u = t % (p as usize);
    if nhwc {
        c = t % (channels as usize);
        u = t / (channels as usize);
    }
    let slot = c * (p as usize) + u;
    let hw_u = hw as usize;
    let k0 = x.read(c * (sc as usize));
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    for ni in 0..n {
        let base = ((ni * channels * hw) as usize) + c * (sc as usize);
        let mut k = u;
        while k < hw_u {
            let d = x.read(base + k * (sk as usize)) - k0;
            s1 += d;
            s2 += d * d;
            k += p as usize;
        }
    }
    partial.write(slot, s1);
    partial.write(cp + slot, s2);
    partial.write(2 * cp + slot, k0);
}

/// Threads per workgroup of the stage-2 kernels (one workgroup per channel).
const FINAL_CUBE: u32 = 64;

/// Sum of `sm[0..FINAL_CUBE]` into `sm[0]` (shared-memory tree; every unit of the cube must call it).
#[cube]
fn tree_sum<F: Float>(sm: &mut Shared<[F]>) {
    sync_cube();
    let mut active = CUBE_DIM / 2;
    while active > 0 {
        if UNIT_POS < active {
            let other = sm[(UNIT_POS + active) as usize];
            sm[UNIT_POS as usize] += other;
        }
        sync_cube();
        active /= 2;
    }
}

/// Stage 2. One workgroup per channel (strided loads + shared-memory tree, instead of one thread looping over all
/// partials): combine the partials into `stats = [mean (C), biased variance (C)]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_final<F: Float>(
    partial: LinearView<'_, F>,
    mut stats: LinearViewMut<'_, F>,
    channels: u32,
    p: u32,
    m: u32,
    #[define(F)] _dtype: ElemType,
) {
    let c = CUBE_POS;
    let cp = (channels * p) as usize;
    let mut sm1 = Shared::<[F]>::new_slice(FINAL_CUBE as usize);
    let mut sm2 = Shared::<[F]>::new_slice(FINAL_CUBE as usize);
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    let mut u = UNIT_POS;
    while u < p {
        let i = c * (p as usize) + (u as usize);
        s1 += partial.read(i);
        s2 += partial.read(cp + i);
        u += FINAL_CUBE;
    }
    sm1[UNIT_POS as usize] = s1;
    sm2[UNIT_POS as usize] = s2;
    tree_sum::<F>(&mut sm1);
    tree_sum::<F>(&mut sm2);
    if UNIT_POS == 0 {
        let k0 = partial.read(2 * cp + c * (p as usize));
        let mf = F::cast_from(m);
        let mean_shifted = sm1[0] / mf;
        let mut var = sm2[0] / mf - mean_shifted * mean_shifted;
        if var < F::new(0.0) {
            var = F::new(0.0);
        }
        stats.write(c, k0 + mean_shifted);
        stats.write(channels as usize + c, var);
    }
}

/// `y = silu((x - mean[c]) * rsqrt(var[c] + eps) * gamma[c] + beta[c])`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_apply<F: Float>(
    x: LinearView<'_, F>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    mut output: LinearViewMut<'_, F>,
    hw: u32,
    channels: u32,
    eps: f32,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let mean = stats.read(c);
    let var = stats.read(channels as usize + c);
    let scale = gamma.read(c) / F::sqrt(var + F::cast_from(eps));
    let z = (x.read(ABSOLUTE_POS) - mean) * scale + beta.read(c);
    output.write(ABSOLUTE_POS, z / (F::new(1.0) + F::exp(-z)));
}

/// Number of threads per channel in stage 1: enough total threads to fill the GPU, bounded by the work per channel.
fn threads_per_channel(channels: usize, per_channel_elems: usize) -> usize {
    (32768 / channels).clamp(32, 512).min(per_channel_elems.max(1))
}

/// Returns `(y, stats)` with `stats` of shape `[2, C]` = `[mean; biased variance]`.
pub(crate) fn batch_norm_silu_train(x: CubeTensor, gamma: CubeTensor, beta: CubeTensor, eps: f32) -> (CubeTensor, CubeTensor) {
    let (x, nhwc) = plain_layout(x);
    let gamma = into_contiguous(gamma);
    let beta = into_contiguous(beta);
    let shape = if nhwc { burn_cubecl::ops::permute_nhwc_to_nchw_shape(x.shape()) } else { x.shape() };
    assert_eq!(shape.num_dims(), 4, "batch_norm_silu_train expects NCHW input");
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let dtype = x.dtype;
    let addr = |t: &CubeTensor| t.required_address_type();

    let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([3, channels, p]), dtype);
    let stats = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels]), dtype);
    let (out_buf, output) = alloc_like(&x, &shape, nhwc);
    let (sc, sk) = reduce_strides(channels, hw, nhwc);
    let hw_e = if nhwc { 1 } else { hw as u32 };

    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new_1d(FINAL_CUBE);
    let cc2 = CubeCount::Static(channels as u32, 1, 1);
    let total = shape.num_elements();
    let cd3 = CubeDim::new(&client, total);
    let cc3 = calculate_cube_count_elemwise(&client, total, cd3);

    unsafe {
        channel_stats_partial::launch_unchecked(
            &client, cc1, cd1,
            [addr(&x), addr(&partial)].into_iter().max().unwrap_or_default(),
            x.clone().into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, sc, sk, p as u32,
            dtype_to_storage_type(dtype),
        );
        channel_stats_final::launch_unchecked(
            &client, cc2, cd2,
            [addr(&partial), addr(&stats)].into_iter().max().unwrap_or_default(),
            partial.into_linear_view(),
            stats.clone().into_linear_view(),
            channels as u32, p as u32, (n * hw) as u32,
            dtype_to_storage_type(dtype),
        );
        bn_silu_apply::launch_unchecked(
            &client, cc3, cd3,
            [addr(&x), addr(&out_buf)].into_iter().max().unwrap_or_default(),
            x.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            stats.clone().into_linear_view(),
            out_buf.into_linear_view(),
            hw_e, channels as u32, eps,
            dtype_to_storage_type(dtype),
        );
    }
    (output, stats)
}

// ---------------------------------------------------------------------------------------------
// Batch-norm + SiLU backward.
// ---------------------------------------------------------------------------------------------

/// `dz = grad * sig(z) * (1 + z * (1 - sig(z)))` where `z = xhat * gamma + beta` (SiLU backward).
#[cube]
fn silu_grad<F: Float>(g: F, z: F) -> F {
    let sig = F::new(1.0) / (F::new(1.0) + F::exp(-z));
    g * sig * (F::new(1.0) + z * (F::new(1.0) - sig))
}

/// Stage 1 of the backward reductions: per channel partial sums of `dz` and `dz * xhat`, into `[2, C, P]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_bwd_partial<F: Float>(
    x: LinearView<'_, F>,
    grad: LinearView<'_, F>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    channels: u32,
    hw: u32,
    sc: u32,
    sk: u32,
    p: u32,
    eps: f32,
    #[define(F)] _dtype: ElemType,
) {
    let t = ABSOLUTE_POS;
    let cp = (channels * p) as usize;
    if t >= cp {
        terminate!();
    }
    // NHWC buffers are read with consecutive threads on consecutive channels (coalesced); NCHW with consecutive
    // threads on consecutive positions of one channel.
    let nhwc = sk != 1;
    let mut c = t / (p as usize);
    let mut u = t % (p as usize);
    if nhwc {
        c = t % (channels as usize);
        u = t / (channels as usize);
    }
    let slot = c * (p as usize) + u;
    let hw_u = hw as usize;
    let mean = stats.read(c);
    let invstd = F::new(1.0) / F::sqrt(stats.read(channels as usize + c) + F::cast_from(eps));
    let g_c = gamma.read(c);
    let b_c = beta.read(c);
    let mut sum_dz = F::new(0.0);
    let mut sum_dz_xhat = F::new(0.0);
    for ni in 0..n {
        let base = ((ni * channels * hw) as usize) + c * (sc as usize);
        let mut k = u;
        while k < hw_u {
            let xhat = (x.read(base + k * (sk as usize)) - mean) * invstd;
            let dz = silu_grad::<F>(grad.read(base + k * (sk as usize)), xhat * g_c + b_c);
            sum_dz += dz;
            sum_dz_xhat += dz * xhat;
            k += p as usize;
        }
    }
    partial.write(slot, sum_dz);
    partial.write(cp + slot, sum_dz_xhat);
}

/// Stage 2: `red = [dgamma (C); dbeta (C)]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_bwd_final<F: Float>(
    partial: LinearView<'_, F>,
    mut red: LinearViewMut<'_, F>,
    channels: u32,
    p: u32,
    #[define(F)] _dtype: ElemType,
) {
    let c = CUBE_POS;
    let cp = (channels * p) as usize;
    let mut sm1 = Shared::<[F]>::new_slice(FINAL_CUBE as usize);
    let mut sm2 = Shared::<[F]>::new_slice(FINAL_CUBE as usize);
    let mut sum_dz = F::new(0.0);
    let mut sum_dz_xhat = F::new(0.0);
    let mut u = UNIT_POS;
    while u < p {
        let i = c * (p as usize) + (u as usize);
        sum_dz += partial.read(i);
        sum_dz_xhat += partial.read(cp + i);
        u += FINAL_CUBE;
    }
    sm1[UNIT_POS as usize] = sum_dz;
    sm2[UNIT_POS as usize] = sum_dz_xhat;
    tree_sum::<F>(&mut sm1);
    tree_sum::<F>(&mut sm2);
    if UNIT_POS == 0 {
        red.write(c, sm2[0]); // dgamma
        red.write(channels as usize + c, sm1[0]); // dbeta
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_bwd_dx<F: Float>(
    x: LinearView<'_, F>,
    grad: LinearView<'_, F>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    red: LinearView<'_, F>,
    mut dx: LinearViewMut<'_, F>,
    hw: u32,
    channels: u32,
    m: u32,
    eps: f32,
    #[define(F)] _dtype: ElemType,
) {
    if !dx.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let mean = stats.read(c);
    let invstd = F::new(1.0) / F::sqrt(stats.read(channels as usize + c) + F::cast_from(eps));
    let g_c = gamma.read(c);
    let xhat = (x.read(ABSOLUTE_POS) - mean) * invstd;
    let dz = silu_grad::<F>(grad.read(ABSOLUTE_POS), xhat * g_c + beta.read(c));
    let mf = F::cast_from(m);
    let dgamma = red.read(c);
    let dbeta = red.read(channels as usize + c);
    dx.write(ABSOLUTE_POS, g_c * invstd / mf * (mf * dz - dbeta - xhat * dgamma));
}

/// Returns `(dx, red)` with `red` of shape `[2, C]` = `[dgamma; dbeta]`.
pub(crate) fn batch_norm_silu_backward(
    x: CubeTensor,
    gamma: CubeTensor,
    beta: CubeTensor,
    stats: CubeTensor,
    grad: CubeTensor,
    eps: f32,
) -> (CubeTensor, CubeTensor) {
    let (x, nhwc) = plain_layout(x);
    let grad = in_layout(grad, nhwc);
    let (gamma, beta, stats) = (into_contiguous(gamma), into_contiguous(beta), into_contiguous(stats));
    let shape = if nhwc { burn_cubecl::ops::permute_nhwc_to_nchw_shape(x.shape()) } else { x.shape() };
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let dtype = x.dtype;
    let (sc, sk) = reduce_strides(channels, hw, nhwc);
    let hw_e = if nhwc { 1 } else { hw as u32 };
    let addr = |ts: &[&CubeTensor]| ts.iter().map(|t| t.required_address_type()).max().unwrap_or_default();

    let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels, p]), dtype);
    let red = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels]), dtype);
    let (dx_buf, dx) = alloc_like(&x, &shape, nhwc);

    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new_1d(FINAL_CUBE);
    let cc2 = CubeCount::Static(channels as u32, 1, 1);
    let total = shape.num_elements();
    let cd3 = CubeDim::new(&client, total);
    let cc3 = calculate_cube_count_elemwise(&client, total, cd3);

    unsafe {
        bn_silu_bwd_partial::launch_unchecked(
            &client, cc1, cd1,
            addr(&[&x, &grad, &partial]),
            x.clone().into_linear_view(),
            grad.clone().into_linear_view(),
            gamma.clone().into_linear_view(),
            beta.clone().into_linear_view(),
            stats.clone().into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, sc, sk, p as u32, eps,
            dtype_to_storage_type(dtype),
        );
        bn_silu_bwd_final::launch_unchecked(
            &client, cc2, cd2,
            addr(&[&partial, &red]),
            partial.into_linear_view(),
            red.clone().into_linear_view(),
            channels as u32, p as u32,
            dtype_to_storage_type(dtype),
        );
        bn_silu_bwd_dx::launch_unchecked(
            &client, cc3, cd3,
            addr(&[&x, &grad, &dx_buf]),
            x.into_linear_view(),
            grad.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            stats.into_linear_view(),
            red.clone().into_linear_view(),
            dx_buf.into_linear_view(),
            hw_e, channels as u32, (n * hw) as u32, eps,
            dtype_to_storage_type(dtype),
        );
    }
    (dx, red)
}

// ---------------------------------------------------------------------------------------------
// Fused AdamW step.
// ---------------------------------------------------------------------------------------------

/// One AdamW step for a whole parameter tensor, matching Burn's `AdamW` exactly:
/// `m = b1*m + (1-b1)*g`, `v = b2*v + (1-b2)*g^2`, `p = p*(1-decay) - lr * (m/bc1) / (sqrt(v/bc2) + eps)`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn adamw_kernel<F: Float>(
    p: LinearView<'_, F>,
    g: LinearView<'_, F>,
    m: LinearView<'_, F>,
    v: LinearView<'_, F>,
    mut p_out: LinearViewMut<'_, F>,
    mut m_out: LinearViewMut<'_, F>,
    mut v_out: LinearViewMut<'_, F>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    bc1: f32,
    bc2: f32,
    norm_partial: LinearView<'_, F>,
    n_partial: u32,
    max_norm: f32,
    #[define(F)] _dtype: ElemType,
) {
    if !p_out.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let mut grad = g.read(ABSOLUTE_POS);
    if max_norm > 0.0 {
        // every thread reads the same few partials (broadcast loads), so this is nearly free
        let mut ss = F::new(0.0);
        for i in 0..n_partial {
            ss += norm_partial.read(i as usize);
        }
        // Burn: coef = min(1, max_norm / (norm + f32::MIN_POSITIVE))
        let coef = F::cast_from(max_norm) / (F::sqrt(ss) + F::cast_from(1.1754944e-38f32));
        if coef < F::new(1.0) {
            grad *= coef;
        }
    }
    let b1 = F::cast_from(beta1);
    let b2 = F::cast_from(beta2);
    let m_new = m.read(ABSOLUTE_POS) * b1 + grad * (F::new(1.0) - b1);
    let v_new = v.read(ABSOLUTE_POS) * b2 + grad * grad * (F::new(1.0) - b2);
    let m_hat = m_new / F::cast_from(bc1);
    let v_hat = v_new / F::cast_from(bc2);
    let delta = m_hat / (F::sqrt(v_hat) + F::cast_from(eps));
    p_out.write(ABSOLUTE_POS, p.read(ABSOLUTE_POS) * (F::new(1.0) - F::cast_from(decay)) - delta * F::cast_from(lr));
    m_out.write(ABSOLUTE_POS, m_new);
    v_out.write(ABSOLUTE_POS, v_new);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn adamw_step(
    p: CubeTensor,
    g: CubeTensor,
    m: CubeTensor,
    v: CubeTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    bc1: f32,
    bc2: f32,
    max_norm: f32,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let (p, g, m, v) = (into_contiguous(p), into_contiguous(g), into_contiguous(m), into_contiguous(v));
    let shape = p.shape();
    let client = p.client.clone();
    let dtype = p.dtype;
    let alloc = || empty_device_dtype(client.clone(), p.device.clone(), shape.clone(), dtype);
    let (p_out, m_out, v_out) = (alloc(), alloc(), alloc());
    let n = shape.num_elements();
    if n == 0 {
        return (p_out, m_out, v_out);
    }
    let cd = CubeDim::new(&client, n);
    let cc = calculate_cube_count_elemwise(&client, n, cd);
    // Clipping: one reduction kernel writes per-cube sums of squares, which the update kernel adds up.
    let n_partial = if max_norm > 0.0 { n.div_ceil(SUMSQ_CUBE * 16).clamp(1, 64) } else { 1 };
    let partial = empty_device_dtype(client.clone(), p.device.clone(), burn::tensor::Shape::new([n_partial]), dtype);
    if max_norm > 0.0 {
        let cd = CubeDim::new_1d(SUMSQ_CUBE as u32);
        unsafe {
            sumsq_partial::launch_unchecked(
                &client, CubeCount::Static(n_partial as u32, 1, 1), cd,
                [g.required_address_type(), partial.required_address_type()].into_iter().max().unwrap_or_default(),
                g.clone().into_linear_view(),
                partial.clone().into_linear_view(),
                n as u32, (n_partial * SUMSQ_CUBE) as u32,
                dtype_to_storage_type(dtype),
            );
        }
    }
    let address = [&p, &g, &m, &v, &p_out].iter().map(|t| t.required_address_type()).max().unwrap_or_default();
    unsafe {
        adamw_kernel::launch_unchecked(
            &client, cc, cd, address,
            p.into_linear_view(),
            g.into_linear_view(),
            m.into_linear_view(),
            v.into_linear_view(),
            p_out.clone().into_linear_view(),
            m_out.clone().into_linear_view(),
            v_out.clone().into_linear_view(),
            lr, beta1, beta2, eps, decay, bc1, bc2,
            partial.into_linear_view(),
            n_partial as u32, max_norm,
            dtype_to_storage_type(dtype),
        );
    }
    (p_out, m_out, v_out)
}


/// Stage 1 of a per-channel sum over N, H, W of an NCHW tensor: thread (channel, split) writes a partial sum.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_sum_partial<F: Float>(
    x: LinearView<'_, F>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    channels: u32,
    hw: u32,
    sc: u32,
    sk: u32,
    p: u32,
    #[define(F)] _dtype: ElemType,
) {
    let t = ABSOLUTE_POS;
    if t >= (channels * p) as usize {
        terminate!();
    }
    // NHWC buffers are read with consecutive threads on consecutive channels (coalesced); NCHW with consecutive
    // threads on consecutive positions of one channel.
    let nhwc = sk != 1;
    let mut c = t / (p as usize);
    let mut u = t % (p as usize);
    if nhwc {
        c = t % (channels as usize);
        u = t / (channels as usize);
    }
    let slot = c * (p as usize) + u;
    let hw_u = hw as usize;
    let mut s = F::new(0.0);
    for ni in 0..n {
        let base = ((ni * channels * hw) as usize) + c * (sc as usize);
        let mut k = u;
        while k < hw_u {
            s += x.read(base + k * (sk as usize));
            k += p as usize;
        }
    }
    partial.write(slot, s);
}

/// Stage 2: one workgroup per channel adds up its partials.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_sum_final<F: Float>(
    partial: LinearView<'_, F>,
    mut sums: LinearViewMut<'_, F>,
    _channels: u32,
    p: u32,
    #[define(F)] _dtype: ElemType,
) {
    let c = CUBE_POS;
    let mut sm = Shared::<[F]>::new_slice(FINAL_CUBE as usize);
    let mut acc = F::new(0.0);
    let mut u = UNIT_POS;
    while u < p {
        acc += partial.read(c * (p as usize) + (u as usize));
        u += FINAL_CUBE;
    }
    sm[UNIT_POS as usize] = acc;
    tree_sum::<F>(&mut sm);
    if UNIT_POS == 0 {
        sums.write(c, sm[0]);
    }
}

/// Sum of an NCHW tensor over N, H, W, as `[C]`. Burn's generic reduce is very slow for this shape (a few
/// hundred channels over millions of elements), which is what the bias gradient of the detection-head convs needs.
pub(crate) fn channel_sum(x: CubeTensor) -> CubeTensor {
    let (x, nhwc) = plain_layout(x);
    let shape = if nhwc { burn_cubecl::ops::permute_nhwc_to_nchw_shape(x.shape()) } else { x.shape() };
    assert_eq!(shape.num_dims(), 4, "channel_sum expects NCHW input");
    let (sc, sk) = reduce_strides(shape[1], shape[2] * shape[3], nhwc);
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let dtype = x.dtype;
    let addr = |t: &CubeTensor| t.required_address_type();
    let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([channels, p]), dtype);
    let sums = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([channels]), dtype);
    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new_1d(FINAL_CUBE);
    let cc2 = CubeCount::Static(channels as u32, 1, 1);
    unsafe {
        channel_sum_partial::launch_unchecked(
            &client, cc1, cd1,
            [addr(&x), addr(&partial)].into_iter().max().unwrap_or_default(),
            x.into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, sc, sk, p as u32,
            dtype_to_storage_type(dtype),
        );
        channel_sum_final::launch_unchecked(
            &client, cc2, cd2,
            [addr(&partial), addr(&sums)].into_iter().max().unwrap_or_default(),
            partial.into_linear_view(),
            sums.clone().into_linear_view(),
            channels as u32, p as u32,
            dtype_to_storage_type(dtype),
        );
    }
    sums
}

const SUMSQ_CUBE: usize = 256;

/// Per-cube sum of squares of `g` (grid-stride loop, then a shared-memory tree within the cube) into `partial[cube]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn sumsq_partial<F: Float>(
    g: LinearView<'_, F>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    total_threads: u32,
    #[define(F)] _dtype: ElemType,
) {
    let mut sm = Shared::<[F]>::new_slice(256usize);
    let mut s = F::new(0.0);
    let mut i = ABSOLUTE_POS;
    while i < n as usize {
        let v = g.read(i);
        s += v * v;
        i += total_threads as usize;
    }
    sm[UNIT_POS as usize] = s;
    sync_cube();
    let mut active = 128u32;
    while active > 0 {
        if UNIT_POS < active {
            let other = sm[(UNIT_POS + active) as usize];
            sm[UNIT_POS as usize] += other;
        }
        sync_cube();
        active /= 2;
    }
    if UNIT_POS == 0 {
        partial.write(CUBE_POS, sm[0]);
    }
}

