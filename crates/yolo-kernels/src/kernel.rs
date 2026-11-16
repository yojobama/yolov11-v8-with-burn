// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::backend::cubecl::dtype_to_storage_type;
use burn_cubecl::{kernel::into_contiguous, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn::backend::TensorMetadata;
use burn_cubecl::cubecl;
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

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
    p: u32,
    #[define(F)] _dtype: ElemType,
) {
    let t = ABSOLUTE_POS;
    let cp = (channels * p) as usize;
    if t >= cp {
        terminate!();
    }
    let c = t / (p as usize);
    let u = t % (p as usize);
    let hw_u = hw as usize;
    let k0 = x.read(c * hw_u);
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    for ni in 0..n {
        let base = ((ni * channels) as usize + c) * hw_u;
        let mut k = u;
        while k < hw_u {
            let d = x.read(base + k) - k0;
            s1 += d;
            s2 += d * d;
            k += p as usize;
        }
    }
    partial.write(t, s1);
    partial.write(cp + t, s2);
    partial.write(2 * cp + t, k0);
}

/// Stage 2. One thread per channel: combine the partials into `stats = [mean (C), biased variance (C)]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_final<F: Float>(
    partial: LinearView<'_, F>,
    mut stats: LinearViewMut<'_, F>,
    channels: u32,
    p: u32,
    m: u32,
    #[define(F)] _dtype: ElemType,
) {
    let c = ABSOLUTE_POS;
    if c >= channels as usize {
        terminate!();
    }
    let cp = (channels * p) as usize;
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    for u in 0..p {
        let i = c * (p as usize) + (u as usize);
        s1 += partial.read(i);
        s2 += partial.read(cp + i);
    }
    let k0 = partial.read(2 * cp + c * (p as usize));
    let mf = F::cast_from(m);
    let mean_shifted = s1 / mf;
    let mut var = s2 / mf - mean_shifted * mean_shifted;
    if var < F::new(0.0) {
        var = F::new(0.0);
    }
    stats.write(c, k0 + mean_shifted);
    stats.write(channels as usize + c, var);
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
    (32768 / channels).clamp(32, 2048).min(per_channel_elems.max(1))
}

/// Returns `(y, stats)` with `stats` of shape `[2, C]` = `[mean; biased variance]`.
pub(crate) fn batch_norm_silu_train(x: CubeTensor, gamma: CubeTensor, beta: CubeTensor, eps: f32) -> (CubeTensor, CubeTensor) {
    let x = into_contiguous(x);
    let gamma = into_contiguous(gamma);
    let beta = into_contiguous(beta);
    let shape = x.shape();
    assert_eq!(shape.num_dims(), 4, "batch_norm_silu_train expects NCHW input");
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let dtype = x.dtype;
    let addr = |t: &CubeTensor| t.required_address_type();

    let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([3, channels, p]), dtype);
    let stats = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels]), dtype);
    let output = empty_device_dtype(client.clone(), x.device.clone(), shape.clone(), dtype);

    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new(&client, channels);
    let cc2 = calculate_cube_count_elemwise(&client, channels, cd2);
    let total = shape.num_elements();
    let cd3 = CubeDim::new(&client, total);
    let cc3 = calculate_cube_count_elemwise(&client, total, cd3);

    unsafe {
        channel_stats_partial::launch_unchecked(
            &client, cc1, cd1,
            [addr(&x), addr(&partial)].into_iter().max().unwrap_or_default(),
            x.clone().into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, p as u32,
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
            [addr(&x), addr(&output)].into_iter().max().unwrap_or_default(),
            x.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            stats.clone().into_linear_view(),
            output.clone().into_linear_view(),
            hw as u32, channels as u32, eps,
            dtype_to_storage_type(dtype),
        );
    }
    (output, stats)
}
