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
///
/// A "pitched" view (rows contiguous, a larger row stride: a channel slice of an NHWC buffer, which is what the
/// gradient of a concatenation is) is returned as it is: `LinearView` reads it through a strided layout, which saves
/// a copy of every gradient that flows back through a `cat`. `YOLO_BN_PITCHED_GRAD=0` copies as before.
fn in_layout(t: CubeTensor, nhwc: bool) -> CubeTensor {
    let v = if nhwc { permute_nchw_to_nhwc(t) } else { t };
    static PITCHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let pitched_ok = *PITCHED.get_or_init(|| std::env::var("YOLO_BN_PITCHED_GRAD").map(|v| v != "0").unwrap_or(true));
    if pitched_ok && !v.meta.is_tiled() && cubecl::std::tensor::is_contiguous_pitched(v.meta.shape(), v.meta.strides()) {
        return v;
    }
    into_contiguous(v)
}

/// A new output tensor of NCHW shape `shape`; returns `(buffer to write linearly, tensor to return)`. In NHWC mode
/// the buffer is `[N, H, W, C]` and the returned tensor is its NCHW view.
fn alloc_like(like: &CubeTensor, shape: &burn::tensor::Shape, nhwc: bool) -> (CubeTensor, CubeTensor) {
    alloc_like_dtype(like, shape, nhwc, like.dtype)
}

/// [`alloc_like`] with another dtype.
fn alloc_like_dtype(like: &CubeTensor, shape: &burn::tensor::Shape, nhwc: bool, dtype: burn::tensor::DType) -> (CubeTensor, CubeTensor) {
    let (client, device) = (like.client.clone(), like.device.clone());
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
/// `A` is the activation type (f32 or f16), `F` the statistics/parameter type (f32): sums are taken in `F`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_partial<A: Float, F: Float>(
    x: LinearView<'_, A>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    channels: u32,
    hw: u32,
    sc: u32,
    sk: u32,
    p: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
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
    let k0 = F::cast_from(x.read(c * (sc as usize)));
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    for ni in 0..n {
        let base = ((ni * channels * hw) as usize) + c * (sc as usize);
        let mut k = u;
        while k < hw_u {
            let d = F::cast_from(x.read(base + k * (sk as usize))) - k0;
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
/// partials): combine the partials into `stats = [mean (C), biased variance (C)]`, and update the running statistics
/// (`running = (1 - momentum) * running + momentum * batch`, as Burn's `BatchNorm`).
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_final<F: Float>(
    partial: LinearView<'_, F>,
    running_mean: LinearView<'_, F>,
    running_var: LinearView<'_, F>,
    mut stats: LinearViewMut<'_, F>,
    mut new_mean: LinearViewMut<'_, F>,
    mut new_var: LinearViewMut<'_, F>,
    wscale: LinearView<'_, F>,
    channels: u32,
    p: u32,
    m: u32,
    momentum: f32,
    eps: f32,
    #[comptime] scaled: bool,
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
        let mean = k0 + mean_shifted;
        // `x` is `wscale[c]` times the true value (fp8 weights, see `scaled_stats`): the running statistics are the
        // true ones, the stored variance carries the eps correction
        let mut mean_true = mean;
        let mut var_true = var;
        let mut var_stat = var;
        if comptime!(scaled) {
            let sc = wscale.read(c);
            let inv = F::new(1.0) / sc;
            mean_true = mean * inv;
            var_true = var * inv * inv;
            var_stat = var + F::cast_from(eps) * (sc * sc - F::new(1.0));
        }
        stats.write(c, mean);
        stats.write(channels as usize + c, var_stat);
        let mo = F::cast_from(momentum);
        new_mean.write(c, running_mean.read(c) * (F::new(1.0) - mo) + mean_true * mo);
        new_var.write(c, running_var.read(c) * (F::new(1.0) - mo) + var_true * mo);
    }
}

/// `y = act((x - mean[c]) * rsqrt(var[c] + eps) * gamma[c] + beta[c])`, `act` = SiLU or identity, written as `O`
/// (the dtype of `x`, or e4m3 in fp8 training).
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_apply<A: Float, F: Float, O: Float>(
    x: LinearView<'_, A>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    mut output: LinearViewMut<'_, O>,
    hw: u32,
    channels: u32,
    eps: f32,
    #[comptime] act: bool,
    #[define(A, F, O)] _dtypes: [ElemType; 3],
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let mean = stats.read(c);
    let var = stats.read(channels as usize + c);
    let scale = gamma.read(c) / F::sqrt(var + F::cast_from(eps));
    let z = (F::cast_from(x.read(ABSOLUTE_POS)) - mean) * scale + beta.read(c);
    if act {
        output.write(ABSOLUTE_POS, O::cast_from(z / (F::new(1.0) + F::exp(-z))));
    } else {
        output.write(ABSOLUTE_POS, O::cast_from(z));
    }
}

// ---------------------------------------------------------------------------------------------
// One-dispatch channel reductions for NHWC buffers ("last arrival"): the grid is (channel blocks, slices); each
// workgroup reduces its slice of rows for `CW` channels in shared memory, publishes the result, and counts itself in
// on its channel block's counter. The last workgroup of a block to arrive combines the slices' partials and writes
// the final result, then sets the counter back to zero. This replaces the separate stage-2 dispatch (and the
// barrier before it). The counters live in one persistent buffer that is always left holding zeros.
// ---------------------------------------------------------------------------------------------

/// Sum over the `CUBE_DIM_Y` rows of `sm[(ry, tx)]` (`cw` columns) into row 0; every unit must call it.
#[cube]
fn rows_sum<F: Float>(sm: &mut Shared<[F]>, #[comptime] cw: u32) {
    sync_cube();
    let ry = UNIT_POS_Y;
    let mut half = CUBE_DIM_Y / 2; // == rows / 2 (a runtime value: a comptime one cannot be halved in the loop)
    while half > 0 {
        if ry < half {
            let other = sm[(UNIT_POS + half * cw) as usize];
            sm[UNIT_POS as usize] += other;
        }
        sync_cube();
        half /= 2;
    }
}

/// Fused [`channel_stats_partial`] + [`channel_stats_final`] for an NHWC buffer of `m` rows by `channels`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn channel_stats_fused<A: Float, F: Float>(
    x: LinearView<'_, A>,
    running_mean: LinearView<'_, F>,
    running_var: LinearView<'_, F>,
    partial: &mut [F],
    counters: &mut [Atomic<u32>],
    mut stats: LinearViewMut<'_, F>,
    mut new_mean: LinearViewMut<'_, F>,
    mut new_var: LinearViewMut<'_, F>,
    wscale: LinearView<'_, F>,
    m: u32,
    channels: u32,
    momentum: f32,
    eps: f32,
    #[comptime] cw: u32,
    #[comptime] rows: u32,
    #[comptime] scaled: bool,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let tx = UNIT_POS_X;
    let ry = UNIT_POS_Y;
    let block = CUBE_POS_X;
    let slice = CUBE_POS_Y;
    let slices = CUBE_COUNT_Y;
    let c = block * cw + tx;
    let valid = c < channels;
    let cu = c as usize;
    let chans = channels as usize;
    let mut s1 = F::new(0.0);
    let mut s2 = F::new(0.0);
    let mut k0 = F::new(0.0);
    if valid {
        // shift by the channel's first element (numerically stable variance when the mean is large)
        k0 = F::cast_from(x.read(cu));
        let mut row = slice * rows + ry;
        while row < m {
            let d = F::cast_from(x.read(row as usize * chans + cu)) - k0;
            s1 += d;
            s2 += d * d;
            row += slices * rows;
        }
    }
    let mut sm1 = Shared::<[F]>::new_slice(comptime!((cw * rows) as usize));
    let mut sm2 = Shared::<[F]>::new_slice(comptime!((cw * rows) as usize));
    sm1[UNIT_POS as usize] = s1;
    sm2[UNIT_POS as usize] = s2;
    rows_sum::<F>(&mut sm1, cw);
    rows_sum::<F>(&mut sm2, cw);
    let plane = (slices as usize) * chans;
    if ry == 0 && valid {
        partial[slice as usize * chans + cu] = sm1[tx as usize];
        partial[plane + slice as usize * chans + cu] = sm2[tx as usize];
    }
    let mut arrived = Shared::<u32>::new();
    // release this workgroup's partials, then count in
    sync_storage();
    if UNIT_POS == 0 {
        *arrived = counters[block as usize].fetch_add(1u32);
    }
    // acquire what the workgroups before published (and share `arrived` with the cube)
    sync_storage();
    if *arrived == slices - 1 {
        let mut a1 = F::new(0.0);
        let mut a2 = F::new(0.0);
        if valid {
            let mut s = ry;
            while s < slices {
                a1 += partial[s as usize * chans + cu];
                a2 += partial[plane + s as usize * chans + cu];
                s += rows;
            }
        }
        sm1[UNIT_POS as usize] = a1;
        sm2[UNIT_POS as usize] = a2;
        rows_sum::<F>(&mut sm1, cw);
        rows_sum::<F>(&mut sm2, cw);
        if ry == 0 && valid {
            let mf = F::cast_from(m);
            let mean_shifted = sm1[tx as usize] / mf;
            let mut var = sm2[tx as usize] / mf - mean_shifted * mean_shifted;
            if var < F::new(0.0) {
                var = F::new(0.0);
            }
            let mean = k0 + mean_shifted;
            let mut mean_true = mean;
            let mut var_true = var;
            let mut var_stat = var;
            if comptime!(scaled) {
                let sc = wscale.read(cu);
                let inv = F::new(1.0) / sc;
                mean_true = mean * inv;
                var_true = var * inv * inv;
                var_stat = var + F::cast_from(eps) * (sc * sc - F::new(1.0));
            }
            stats.write(cu, mean);
            stats.write(chans + cu, var_stat);
            let mo = F::cast_from(momentum);
            new_mean.write(cu, running_mean.read(cu) * (F::new(1.0) - mo) + mean_true * mo);
            new_var.write(cu, running_var.read(cu) * (F::new(1.0) - mo) + var_true * mo);
        }
        if UNIT_POS == 0 {
            counters[block as usize].store(0u32);
        }
    }
}

/// Fused [`bn_silu_bwd_partial`] + [`bn_silu_bwd_final`] for NHWC buffers: `red = [dgamma (C); dbeta (C)]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_bwd_fused<A: Float, F: Float>(
    x: LinearView<'_, A>,
    grad: LinearView<'_, A>,
    grad2: LinearView<'_, A>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    partial: &mut [F],
    counters: &mut [Atomic<u32>],
    mut red: LinearViewMut<'_, F>,
    m: u32,
    channels: u32,
    eps: f32,
    #[comptime] act: bool,
    #[comptime] two: bool,
    #[comptime] cw: u32,
    #[comptime] rows: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let tx = UNIT_POS_X;
    let ry = UNIT_POS_Y;
    let block = CUBE_POS_X;
    let slice = CUBE_POS_Y;
    let slices = CUBE_COUNT_Y;
    let c = block * cw + tx;
    let valid = c < channels;
    let cu = c as usize;
    let chans = channels as usize;
    let mut sum_dz = F::new(0.0);
    let mut sum_dz_xhat = F::new(0.0);
    if valid {
        let mean = stats.read(cu);
        let invstd = F::new(1.0) / F::sqrt(stats.read(chans + cu) + F::cast_from(eps));
        let g_c = gamma.read(cu);
        let b_c = beta.read(cu);
        let mut row = slice * rows + ry;
        while row < m {
            let i = row as usize * chans + cu;
            let xhat = (F::cast_from(x.read(i)) - mean) * invstd;
            let dz = act_grad::<F>(read_grad::<A, F>(&grad, &grad2, i, two), xhat * g_c + b_c, act);
            sum_dz += dz;
            sum_dz_xhat += dz * xhat;
            row += slices * rows;
        }
    }
    let mut sm1 = Shared::<[F]>::new_slice(comptime!((cw * rows) as usize));
    let mut sm2 = Shared::<[F]>::new_slice(comptime!((cw * rows) as usize));
    sm1[UNIT_POS as usize] = sum_dz;
    sm2[UNIT_POS as usize] = sum_dz_xhat;
    rows_sum::<F>(&mut sm1, cw);
    rows_sum::<F>(&mut sm2, cw);
    let plane = (slices as usize) * chans;
    if ry == 0 && valid {
        partial[slice as usize * chans + cu] = sm1[tx as usize];
        partial[plane + slice as usize * chans + cu] = sm2[tx as usize];
    }
    let mut arrived = Shared::<u32>::new();
    sync_storage();
    if UNIT_POS == 0 {
        *arrived = counters[block as usize].fetch_add(1u32);
    }
    sync_storage();
    if *arrived == slices - 1 {
        let mut a1 = F::new(0.0);
        let mut a2 = F::new(0.0);
        if valid {
            let mut s = ry;
            while s < slices {
                a1 += partial[s as usize * chans + cu];
                a2 += partial[plane + s as usize * chans + cu];
                s += rows;
            }
        }
        sm1[UNIT_POS as usize] = a1;
        sm2[UNIT_POS as usize] = a2;
        rows_sum::<F>(&mut sm1, cw);
        rows_sum::<F>(&mut sm2, cw);
        if ry == 0 && valid {
            red.write(cu, sm2[tx as usize]); // dgamma
            red.write(chans + cu, sm1[tx as usize]); // dbeta
        }
        if UNIT_POS == 0 {
            counters[block as usize].store(0u32);
        }
    }
}

/// Number of arrival counters in the persistent buffer (one per block of `CW` channels).
const MAX_COUNTERS: usize = 4096;

/// The persistent, zero-holding arrival counters of `like`'s device.
fn arrival_counters(like: &CubeTensor) -> CubeTensor {
    static COUNTERS: std::sync::Mutex<Vec<CubeTensor>> = std::sync::Mutex::new(Vec::new());
    let mut all = COUNTERS.lock().unwrap();
    if let Some(t) = all.iter().find(|t| t.device == like.device) {
        return t.clone();
    }
    // Written from host bytes, not by a fill kernel: a compile pass (`crate::compile_pass`) discards every kernel
    // launch, and counters created during one would keep whatever the memory held.
    let handle = like.client.create_from_slice(&[0u8; MAX_COUNTERS * 4]);
    let t = CubeTensor::new_contiguous(
        like.client.clone(),
        like.device.clone(),
        burn::tensor::Shape::new([MAX_COUNTERS]),
        handle,
        burn::tensor::DType::U32,
    );
    all.push(t.clone());
    t
}

/// Launch geometry of the fused reductions: `(cw, rows, channel blocks, slices)`.
fn fused_geometry(channels: usize, m: usize) -> (u32, u32, u32, u32) {
    let cw = channels.next_power_of_two().clamp(1, 64);
    let rows = 256 / cw;
    let blocks = channels.div_ceil(cw);
    // ~128 workgroups in all (as many threads as the two-stage version), at least `rows` rows per slice
    let slices = 128usize.div_ceil(blocks).min(m.div_ceil(rows)).max(1);
    (cw as u32, rows as u32, blocks as u32, slices as u32)
}

/// Whether the one-dispatch reductions are used (`YOLO_BN_FUSED_STATS=0` turns them off).
fn fused_stats_enabled(channels: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("YOLO_BN_FUSED_STATS").map(|v| v != "0").unwrap_or(true))
        && channels.div_ceil(64) <= MAX_COUNTERS
}

/// Number of threads per channel in stage 1: enough total threads to fill the GPU, bounded by the work per channel.
fn threads_per_channel(channels: usize, per_channel_elems: usize) -> usize {
    (32768 / channels).clamp(32, 512).min(per_channel_elems.max(1))
}

/// Returns `(y, stats, new_running_mean, new_running_var)` with `stats` of shape `[2, C]` = `[mean; biased variance]`
/// in the parameter dtype; `y` has the dtype of `x`, or e4m3 if `out_fp8`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_act_train(
    x: CubeTensor,
    gamma: CubeTensor,
    beta: CubeTensor,
    running_mean: CubeTensor,
    running_var: CubeTensor,
    eps: f32,
    momentum: f32,
    act: bool,
    out_fp8: bool,
    wscale: Option<CubeTensor>,
) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    // `x` is `wscale[c]` times the convolution output the BatchNorm is defined on (fp8 weights scaled by powers of
    // two per output channel): the batch statistics are of `x`, the stored variance gets `eps * (s^2 - 1)` added so
    // that every later kernel's `var + eps` is `var(x) + eps * s^2` (exactly the true normalisation), and the
    // running statistics are converted back. `None`: unscaled.
    let scaled = wscale.is_some();
    let wscale = into_contiguous(wscale.unwrap_or_else(|| gamma.clone()));
    let (x, nhwc) = plain_layout(x);
    let gamma = into_contiguous(gamma);
    let beta = into_contiguous(beta);
    let (running_mean, running_var) = (into_contiguous(running_mean), into_contiguous(running_var));
    let shape = if nhwc { burn_cubecl::ops::permute_nhwc_to_nchw_shape(x.shape()) } else { x.shape() };
    assert_eq!(shape.num_dims(), 4, "batch_norm_act_train expects NCHW input");
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let (adt, pdt) = (x.dtype, gamma.dtype);
    let addr = |ts: &[&CubeTensor]| ts.iter().map(|t| t.required_address_type()).max().unwrap_or_default();
    let alloc = |s: burn::tensor::Shape| empty_device_dtype(client.clone(), x.device.clone(), s, pdt);

    let partial = alloc(burn::tensor::Shape::new([3, channels, p]));
    let stats = alloc(burn::tensor::Shape::new([2, channels]));
    let (new_mean, new_var) = (alloc(burn::tensor::Shape::new([channels])), alloc(burn::tensor::Shape::new([channels])));
    let odt = if out_fp8 { burn::tensor::DType::F8E4M3 } else { adt };
    let (out_buf, output) = alloc_like_dtype(&x, &shape, nhwc, odt);
    let (sc, sk) = reduce_strides(channels, hw, nhwc);
    let hw_e = if nhwc { 1 } else { hw as u32 };
    let apply_dts = [dtype_to_storage_type(adt), dtype_to_storage_type(pdt), dtype_to_storage_type(odt)];

    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new_1d(FINAL_CUBE);
    let cc2 = CubeCount::Static(channels as u32, 1, 1);
    let total = shape.num_elements();
    let cd3 = CubeDim::new(&client, total);
    let cc3 = calculate_cube_count_elemwise(&client, total, cd3);
    let dts = [dtype_to_storage_type(adt), dtype_to_storage_type(pdt)];

    if nhwc && fused_stats_enabled(channels) {
        let m = n * hw;
        let (cw, rows, blocks, slices) = fused_geometry(channels, m);
        let partial = alloc(burn::tensor::Shape::new([2, slices as usize, channels]));
        let counters = arrival_counters(&x);
        unsafe {
            channel_stats_fused::launch_unchecked(
                &client,
                CubeCount::Static(blocks, slices, 1),
                CubeDim::new_2d(cw, rows),
                addr(&[&x, &partial, &stats]),
                x.clone().into_linear_view(),
                running_mean.into_linear_view(),
                running_var.into_linear_view(),
                partial.into_buffer_arg(),
                counters.into_buffer_arg(),
                stats.clone().into_linear_view(),
                new_mean.clone().into_linear_view(),
                new_var.clone().into_linear_view(),
                wscale.clone().into_linear_view(),
                m as u32, channels as u32, momentum, eps, cw, rows, scaled,
                dts,
            );
            bn_silu_apply::launch_unchecked(
                &client, cc3, cd3,
                addr(&[&x, &out_buf]),
                x.into_linear_view(),
                gamma.into_linear_view(),
                beta.into_linear_view(),
                stats.clone().into_linear_view(),
                out_buf.into_linear_view(),
                hw_e, channels as u32, eps, act,
                apply_dts,
            );
        }
        return (output, stats, new_mean, new_var);
    }

    unsafe {
        channel_stats_partial::launch_unchecked(
            &client, cc1, cd1,
            addr(&[&x, &partial]),
            x.clone().into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, sc, sk, p as u32,
            dts,
        );
        channel_stats_final::launch_unchecked(
            &client, cc2, cd2,
            addr(&[&partial, &stats]),
            partial.into_linear_view(),
            running_mean.into_linear_view(),
            running_var.into_linear_view(),
            stats.clone().into_linear_view(),
            new_mean.clone().into_linear_view(),
            new_var.clone().into_linear_view(),
            wscale.into_linear_view(),
            channels as u32, p as u32, (n * hw) as u32, momentum, eps, scaled,
            dtype_to_storage_type(pdt),
        );
        bn_silu_apply::launch_unchecked(
            &client, cc3, cd3,
            addr(&[&x, &out_buf]),
            x.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            stats.clone().into_linear_view(),
            out_buf.into_linear_view(),
            hw_e, channels as u32, eps, act,
            apply_dts,
        );
    }
    (output, stats, new_mean, new_var)
}

// ---------------------------------------------------------------------------------------------
// Batch-norm (+ SiLU) backward.
// ---------------------------------------------------------------------------------------------

/// `dz = grad * act'(z)`: SiLU backward `grad * sig(z) * (1 + z * (1 - sig(z)))`, or `grad` without activation.
#[cube]
fn act_grad<F: Float>(g: F, z: F, #[comptime] act: bool) -> F {
    if act {
        let sig = F::new(1.0) / (F::new(1.0) + F::exp(-z));
        g * sig * (F::new(1.0) + z * (F::new(1.0) - sig))
    } else {
        g
    }
}

/// The upstream gradient at `i`: `grad[i]`, plus `grad2[i]` when the gradient arrived in two parts (two consumers
/// of the activation), which saves the separate accumulation kernel.
#[cube]
fn read_grad<A: Float, F: Float>(grad: &LinearView<'_, A>, grad2: &LinearView<'_, A>, i: usize, #[comptime] two: bool) -> F {
    let mut g = F::cast_from(grad.read(i));
    if two {
        g += F::cast_from(grad2.read(i));
    }
    g
}

/// Stage 1 of the backward reductions: per channel partial sums of `dz` and `dz * xhat`, into `[2, C, P]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_silu_bwd_partial<A: Float, F: Float>(
    x: LinearView<'_, A>,
    grad: LinearView<'_, A>,
    grad2: LinearView<'_, A>,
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
    #[comptime] act: bool,
    #[comptime] two: bool,
    #[define(A, F)] _dtypes: [ElemType; 2],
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
            let i = base + k * (sk as usize);
            let xhat = (F::cast_from(x.read(i)) - mean) * invstd;
            let dz = act_grad::<F>(read_grad::<A, F>(&grad, &grad2, i, two), xhat * g_c + b_c, act);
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
fn bn_silu_bwd_dx<A: Float, F: Float, O: Float>(
    x: LinearView<'_, A>,
    grad: LinearView<'_, A>,
    grad2: LinearView<'_, A>,
    gamma: LinearView<'_, F>,
    beta: LinearView<'_, F>,
    stats: LinearView<'_, F>,
    red: LinearView<'_, F>,
    mut dx: LinearViewMut<'_, O>,
    hw: u32,
    channels: u32,
    m: u32,
    eps: f32,
    #[comptime] act: bool,
    #[comptime] two: bool,
    #[define(A, F, O)] _dtypes: [ElemType; 3],
) {
    if !dx.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let mean = stats.read(c);
    let invstd = F::new(1.0) / F::sqrt(stats.read(channels as usize + c) + F::cast_from(eps));
    let g_c = gamma.read(c);
    let xhat = (F::cast_from(x.read(ABSOLUTE_POS)) - mean) * invstd;
    let dz = act_grad::<F>(read_grad::<A, F>(&grad, &grad2, ABSOLUTE_POS, two), xhat * g_c + beta.read(c), act);
    let mf = F::cast_from(m);
    let dgamma = red.read(c);
    let dbeta = red.read(channels as usize + c);
    dx.write(ABSOLUTE_POS, O::cast_from(g_c * invstd / mf * (mf * dz - dbeta - xhat * dgamma)));
}

/// Returns `(dx, red)` with `red` of shape `[2, C]` = `[dgamma; dbeta]` (parameter dtype); `dx` has the dtype of `x`, or
/// is e5m2 if `dx_fp8` (fp8 training: the gradient the convolution's backward reads as fp8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_act_backward(
    x: CubeTensor,
    gamma: CubeTensor,
    beta: CubeTensor,
    stats: CubeTensor,
    grad: CubeTensor,
    grad2: Option<CubeTensor>,
    eps: f32,
    act: bool,
    dx_fp8: bool,
) -> (CubeTensor, CubeTensor) {
    let (x, nhwc) = plain_layout(x);
    let prep = |g: CubeTensor| in_layout(if g.dtype != x.dtype { burn_cubecl::kernel::cast(g, x.dtype) } else { g }, nhwc);
    let grad = prep(grad);
    let two = grad2.is_some();
    let grad2 = grad2.map(prep).unwrap_or_else(|| grad.clone());
    let (gamma, beta, stats) = (into_contiguous(gamma), into_contiguous(beta), into_contiguous(stats));
    let shape = if nhwc { burn_cubecl::ops::permute_nhwc_to_nchw_shape(x.shape()) } else { x.shape() };
    let (n, channels, hw) = (shape[0], shape[1], shape[2] * shape[3]);
    let p = threads_per_channel(channels, n * hw);
    let client = x.client.clone();
    let (adt, pdt) = (x.dtype, gamma.dtype);
    let (sc, sk) = reduce_strides(channels, hw, nhwc);
    let hw_e = if nhwc { 1 } else { hw as u32 };
    let addr = |ts: &[&CubeTensor]| ts.iter().map(|t| t.required_address_type()).max().unwrap_or_default();

    let red = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels]), pdt);
    let dx_dtype = if dx_fp8 { burn::tensor::DType::F8E5M2 } else { adt };
    let (dx_buf, dx) = alloc_like_dtype(&x, &shape, nhwc, dx_dtype);

    let work1 = channels * p;
    let cd1 = CubeDim::new(&client, work1);
    let cc1 = calculate_cube_count_elemwise(&client, work1, cd1);
    let cd2 = CubeDim::new_1d(FINAL_CUBE);
    let cc2 = CubeCount::Static(channels as u32, 1, 1);
    let total = shape.num_elements();
    let cd3 = CubeDim::new(&client, total);
    let cc3 = calculate_cube_count_elemwise(&client, total, cd3);
    let dts = [dtype_to_storage_type(adt), dtype_to_storage_type(pdt)];
    let dx_dts = [dtype_to_storage_type(adt), dtype_to_storage_type(pdt), dtype_to_storage_type(dx_dtype)];

    if nhwc && fused_stats_enabled(channels) {
        let m = n * hw;
        let (cw, rows, blocks, slices) = fused_geometry(channels, m);
        let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, slices as usize, channels]), pdt);
        let counters = arrival_counters(&x);
        unsafe {
            bn_silu_bwd_fused::launch_unchecked(
                &client,
                CubeCount::Static(blocks, slices, 1),
                CubeDim::new_2d(cw, rows),
                addr(&[&x, &grad, &grad2, &partial]),
                x.clone().into_linear_view(),
                grad.clone().into_linear_view(),
                grad2.clone().into_linear_view(),
                gamma.clone().into_linear_view(),
                beta.clone().into_linear_view(),
                stats.clone().into_linear_view(),
                partial.into_buffer_arg(),
                counters.into_buffer_arg(),
                red.clone().into_linear_view(),
                m as u32, channels as u32, eps, act, two, cw, rows,
                dts,
            );
        }
    } else {
        unsafe {
            let partial = empty_device_dtype(client.clone(), x.device.clone(), burn::tensor::Shape::new([2, channels, p]), pdt);
        bn_silu_bwd_partial::launch_unchecked(
            &client, cc1, cd1,
            addr(&[&x, &grad, &grad2, &partial]),
            x.clone().into_linear_view(),
            grad.clone().into_linear_view(),
            grad2.clone().into_linear_view(),
            gamma.clone().into_linear_view(),
            beta.clone().into_linear_view(),
            stats.clone().into_linear_view(),
            partial.clone().into_linear_view(),
            n as u32, channels as u32, hw as u32, sc, sk, p as u32, eps, act, two,
            dts,
        );
        bn_silu_bwd_final::launch_unchecked(
            &client, cc2, cd2,
            addr(&[&partial, &red]),
            partial.into_linear_view(),
            red.clone().into_linear_view(),
            channels as u32, p as u32,
            dtype_to_storage_type(pdt),
        );
        }
    }
    unsafe {
        bn_silu_bwd_dx::launch_unchecked(
            &client, cc3, cd3,
            addr(&[&x, &grad, &grad2, &dx_buf]),
            x.into_linear_view(),
            grad.into_linear_view(),
            grad2.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            stats.into_linear_view(),
            red.clone().into_linear_view(),
            dx_buf.into_linear_view(),
            hw_e, channels as u32, (n * hw) as u32, eps, act, two,
            dx_dts,
        );
    }
    (dx, red)
}

// ---------------------------------------------------------------------------------------------
// Fused AdamW step.
// ---------------------------------------------------------------------------------------------

/// Update of element `i`: `m = b1*m + (1-b1)*g`, `v = b2*v + (1-b2)*g^2`, `p = p*(1-decay) - lr * (m/bc1) / (sqrt(v/bc2) + eps)`
/// with `g = grad[i] * coef`; if `!ok` (non-finite gradient norm) the state is copied through unchanged. With `copy`,
/// the new parameter is also written to `p_copy` in the gradient dtype (the f16 working copy of an f32 master weight).
#[cube]
#[allow(clippy::too_many_arguments)]
fn adamw_apply<F: Float, G: Float>(
    i: usize,
    p: &LinearView<'_, F>,
    g: &LinearView<'_, G>,
    m: &LinearView<'_, F>,
    v: &LinearView<'_, F>,
    p_out: &mut LinearViewMut<'_, F>,
    m_out: &mut LinearViewMut<'_, F>,
    v_out: &mut LinearViewMut<'_, F>,
    p_copy: &mut LinearViewMut<'_, G>,
    coef: F,
    ok: bool,
    h: &AdamwHyper,
    #[comptime] copy: bool,
) {
    let mut p_new = p.read(i);
    if ok {
        let grad = F::cast_from(g.read(i)) * coef;
        let b1 = F::cast_from(h.beta1);
        let b2 = F::cast_from(h.beta2);
        let m_new = m.read(i) * b1 + grad * (F::new(1.0) - b1);
        let v_new = v.read(i) * b2 + grad * grad * (F::new(1.0) - b2);
        let m_hat = m_new / F::cast_from(h.bc1);
        let v_hat = v_new / F::cast_from(h.bc2);
        let delta = m_hat / (F::sqrt(v_hat) + F::cast_from(h.eps));
        p_new = p_new * (F::new(1.0) - F::cast_from(h.decay)) - delta * F::cast_from(h.lr);
        m_out.write(i, m_new);
        v_out.write(i, v_new);
    } else {
        m_out.write(i, m.read(i));
        v_out.write(i, v.read(i));
    }
    p_out.write(i, p_new);
    if copy {
        p_copy.write(i, G::cast_from(p_new));
    }
}

#[derive(CubeLaunch, CubeType, Clone, Copy)]
pub(crate) struct AdamwHyper {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    bc1: f32,
    bc2: f32,
    /// Multiplier applied to the gradient first (1 / loss scale).
    grad_scale: f32,
    /// L2-norm clipping threshold of the unscaled gradient (0 = off).
    max_norm: f32,
}

/// Gradient multiplier from the sum of squares `ss_raw` of the raw (loss-scaled) gradient: unscales, then clips like
/// Burn (`min(1, max_norm / (norm + f32::MIN_POSITIVE))` on the unscaled norm).
#[cube]
fn adamw_coef<F: Float>(ss_raw: F, grad_scale: f32, max_norm: f32) -> F {
    let gs = F::cast_from(grad_scale);
    let ss = ss_raw * gs * gs;
    let mut coef = gs;
    if max_norm > 0.0 {
        let c = F::cast_from(max_norm) / (F::sqrt(ss) + F::cast_from(1.1754944e-38f32));
        if c < F::new(1.0) {
            coef = gs * c;
        }
    }
    coef
}

/// One AdamW step for a whole parameter tensor (matching Burn's `AdamW`), after the per-cube sums of squares in
/// `norm_partial` (when `use_norm`). Thread 0 writes `flag_out = flag_in + (gradient non-finite)`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn adamw_kernel<F: Float, G: Float>(
    p: LinearView<'_, F>,
    g: LinearView<'_, G>,
    m: LinearView<'_, F>,
    v: LinearView<'_, F>,
    mut p_out: LinearViewMut<'_, F>,
    mut m_out: LinearViewMut<'_, F>,
    mut v_out: LinearViewMut<'_, F>,
    mut p_copy: LinearViewMut<'_, G>,
    norm_partial: LinearView<'_, F>,
    n_partial: u32,
    flag_in: LinearView<'_, F>,
    mut flag_out: LinearViewMut<'_, F>,
    h: AdamwHyper,
    #[comptime] use_norm: bool,
    #[comptime] copy: bool,
    #[define(F, G)] _dtypes: [ElemType; 2],
) {
    if !p_out.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let mut ss = F::new(0.0);
    if use_norm {
        // every thread reads the same few partials (broadcast loads), so this is nearly free
        for i in 0..n_partial {
            ss += norm_partial.read(i as usize);
        }
    }
    // (without `use_norm`: ss = 0, max_norm = 0 and grad_scale = 1, so coef = 1 and ok)
    let coef = adamw_coef::<F>(ss, h.grad_scale, h.max_norm);
    // false for NaN and +inf (comparisons with NaN are false)
    let ok = ss < F::new(3.0e38);
    if ABSOLUTE_POS == 0 {
        let mut f = flag_in.read(0);
        if !ok {
            f += F::new(1.0);
        }
        flag_out.write(0, f);
    }
    adamw_apply::<F, G>(ABSOLUTE_POS, &p, &g, &m, &v, &mut p_out, &mut m_out, &mut v_out, &mut p_copy, coef, ok, &h, copy);
}

/// Small tensors (at most `SMALL_ADAMW` elements): sum of squares and update in one workgroup, one launch.
#[cube(launch_unchecked, address_type = "dynamic")]
fn adamw_small_kernel<F: Float, G: Float>(
    p: LinearView<'_, F>,
    g: LinearView<'_, G>,
    m: LinearView<'_, F>,
    v: LinearView<'_, F>,
    mut p_out: LinearViewMut<'_, F>,
    mut m_out: LinearViewMut<'_, F>,
    mut v_out: LinearViewMut<'_, F>,
    mut p_copy: LinearViewMut<'_, G>,
    n: u32,
    flag_in: LinearView<'_, F>,
    mut flag_out: LinearViewMut<'_, F>,
    h: AdamwHyper,
    #[comptime] use_norm: bool,
    #[comptime] copy: bool,
    #[define(F, G)] _dtypes: [ElemType; 2],
) {
    let mut ss = F::new(0.0);
    if use_norm {
        let mut sm = Shared::<[F]>::new_slice(SUMSQ_CUBE);
        let mut s = F::new(0.0);
        let mut i = UNIT_POS as usize;
        while i < n as usize {
            let x = F::cast_from(g.read(i));
            s += x * x;
            i += SUMSQ_CUBE;
        }
        sm[UNIT_POS as usize] = s;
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
        ss = sm[0];
    }
    let coef = adamw_coef::<F>(ss, h.grad_scale, h.max_norm);
    let ok = ss < F::new(3.0e38);
    if UNIT_POS == 0 {
        let mut f = flag_in.read(0);
        if !ok {
            f += F::new(1.0);
        }
        flag_out.write(0, f);
    }
    let mut i = UNIT_POS as usize;
    while i < n as usize {
        adamw_apply::<F, G>(i, &p, &g, &m, &v, &mut p_out, &mut m_out, &mut v_out, &mut p_copy, coef, ok, &h, copy);
        i += SUMSQ_CUBE;
    }
}

fn adamw_inplace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("YOLO_ADAMW_INPLACE").map_or(true, |v| v != "0"))
}

/// Tensors up to this many elements are updated by a single workgroup in one launch.
const SMALL_ADAMW: usize = 16384;

/// Returns `(param, m, v, flag, copy)`; see [`adamw_kernel`]. `p`, `m`, `v` and `flag` share one dtype (f32); `g`
/// may differ (f16 gradient of an f16 working copy). With `copy`, the last output is the updated parameter in the
/// gradient dtype; otherwise it is the updated parameter itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adamw_step(
    p: CubeTensor,
    g: CubeTensor,
    m: CubeTensor,
    v: CubeTensor,
    flag: CubeTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    bc1: f32,
    bc2: f32,
    max_norm: f32,
    grad_scale: f32,
    copy: bool,
) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let (p, g, m, v, flag) = (into_contiguous(p), into_contiguous(g), into_contiguous(m), into_contiguous(v), into_contiguous(flag));
    let shape = p.shape();
    let client = p.client.clone();
    let (dtype, gdt) = (p.dtype, g.dtype);
    let alloc = |s: burn::tensor::Shape| empty_device_dtype(client.clone(), p.device.clone(), s, dtype);
    // Update p, m and v in place when nothing else holds them (`YOLO_ADAMW_INPLACE=0` turns it off): saves three
    // allocations per parameter and step. Inputs are bound in the order p (0), g (1), m (2), v (3).
    let inplace = adamw_inplace();
    let (p_in, m_in, v_in) = (inplace && p.can_mut(), inplace && m.can_mut(), inplace && v.can_mut());
    let out_or = |t: &CubeTensor, reuse: bool| if reuse { t.clone() } else { alloc(shape.clone()) };
    let (p_out, m_out, v_out) = (out_or(&p, p_in), out_or(&m, m_in), out_or(&v, v_in));
    let view = |t: &CubeTensor, reuse: bool, pos: usize| if reuse { t.as_linear_view_alias(pos) } else { t.clone().into_linear_view() };
    // without `copy` the copy output is a never-written one-element placeholder
    let p_copy = empty_device_dtype(client.clone(), p.device.clone(), if copy { shape.clone() } else { burn::tensor::Shape::new([1]) }, gdt);
    let n = shape.num_elements();
    let ret = |p_out: CubeTensor, m, v, f, p_copy: CubeTensor| if copy { (p_out, m, v, f, p_copy) } else { (p_out.clone(), m, v, f, p_out) };
    if n == 0 {
        return ret(p_out, m_out, v_out, flag, p_copy);
    }
    let flag_out = alloc(burn::tensor::Shape::new([1]));
    let h = AdamwHyperLaunch::new(lr, beta1, beta2, eps, decay, bc1, bc2, grad_scale, max_norm);
    // the gradient norm is needed for clipping and for the overflow check of a scaled loss
    let use_norm = max_norm > 0.0 || grad_scale != 1.0;
    let address = [&p, &g, &m, &v, &p_out].iter().map(|t| t.required_address_type()).max().unwrap_or_default();
    let dts = [dtype_to_storage_type(dtype), dtype_to_storage_type(gdt)];
    if n <= SMALL_ADAMW {
        unsafe {
            adamw_small_kernel::launch_unchecked(
                &client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(SUMSQ_CUBE as u32), address,
                p.clone().into_linear_view(), g.into_linear_view(), m.clone().into_linear_view(), v.clone().into_linear_view(),
                view(&p_out, p_in, 0), view(&m_out, m_in, 2), view(&v_out, v_in, 3),
                p_copy.clone().into_linear_view(),
                n as u32,
                flag.into_linear_view(), flag_out.clone().into_linear_view(),
                h, use_norm, copy,
                dts,
            );
        }
        return ret(p_out, m_out, v_out, flag_out, p_copy);
    }
    let cd = CubeDim::new(&client, n);
    let cc = calculate_cube_count_elemwise(&client, n, cd);
    // Norm: one reduction kernel writes per-cube sums of squares, which the update kernel adds up.
    let n_partial = if use_norm { n.div_ceil(SUMSQ_CUBE * 16).clamp(1, 64) } else { 1 };
    let partial = alloc(burn::tensor::Shape::new([n_partial]));
    if use_norm {
        let cd = CubeDim::new_1d(SUMSQ_CUBE as u32);
        unsafe {
            sumsq_partial::launch_unchecked(
                &client, CubeCount::Static(n_partial as u32, 1, 1), cd,
                [g.required_address_type(), partial.required_address_type()].into_iter().max().unwrap_or_default(),
                g.clone().into_linear_view(),
                partial.clone().into_linear_view(),
                n as u32, (n_partial * SUMSQ_CUBE) as u32,
                [dtype_to_storage_type(gdt), dtype_to_storage_type(dtype)],
            );
        }
    }
    unsafe {
        adamw_kernel::launch_unchecked(
            &client, cc, cd, address,
            p.clone().into_linear_view(), g.into_linear_view(), m.clone().into_linear_view(), v.clone().into_linear_view(),
            view(&p_out, p_in, 0), view(&m_out, m_in, 2), view(&v_out, v_in, 3),
            p_copy.clone().into_linear_view(),
            partial.into_linear_view(), n_partial as u32,
            flag.into_linear_view(), flag_out.clone().into_linear_view(),
            h, use_norm, copy,
            dts,
        );
    }
    ret(p_out, m_out, v_out, flag_out, p_copy)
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
fn sumsq_partial<G: Float, F: Float>(
    g: LinearView<'_, G>,
    mut partial: LinearViewMut<'_, F>,
    n: u32,
    total_threads: u32,
    #[define(G, F)] _dtypes: [ElemType; 2],
) {
    let mut sm = Shared::<[F]>::new_slice(SUMSQ_CUBE);
    let mut s = F::new(0.0);
    let mut i = ABSOLUTE_POS;
    while i < n as usize {
        let v = F::cast_from(g.read(i));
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


// ---------------------------------------------------------------------------------------------
// fp8 inference: convolution (fp8 or f16 in, f16 out) + per-channel affine (+ SiLU) written in any dtype.
// ---------------------------------------------------------------------------------------------

/// `out = act(x * scale[c] + shift[c])` over an NHWC buffer (`c = i % channels`) or an NCHW one
/// (`c = (i / hw) % channels`), computed in f32, written in `O` (e.g. e4m3).
#[cube(launch_unchecked, address_type = "dynamic")]
fn affine_act_kernel<A: Float, F: Float, O: Float>(
    x: LinearView<'_, A>,
    scale: LinearView<'_, F>,
    shift: LinearView<'_, F>,
    mut output: LinearViewMut<'_, O>,
    hw: u32,
    channels: u32,
    #[comptime] nhwc: bool,
    #[comptime] act: bool,
    #[define(A, F, O)] _dtypes: [ElemType; 3],
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = if comptime!(nhwc) {
        (ABSOLUTE_POS as u32 % channels) as usize
    } else {
        ((ABSOLUTE_POS as u32 / hw) % channels) as usize
    };
    let z = f32::cast_from(x.read(ABSOLUTE_POS)) * f32::cast_from(scale.read(c)) + f32::cast_from(shift.read(c));
    let a = if comptime!(act) { z / (1.0f32 + f32::exp(-z)) } else { z };
    output.write(ABSOLUTE_POS, O::cast_from(a));
}

/// Inference ConvBlock for fp8 activations: the convolution of `x` and `w` (same dtype: e4m3, or f16 for the first
/// layer; groups 1, square kernel), computed with an f16 output, then `act(y * scale[c] + shift[c])` (BatchNorm folded,
/// f32 `scale`/`shift`) written as e4m3 (`out_fp8`) or f16. NCHW views of NHWC buffers in and out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_affine_act(
    x: CubeTensor,
    w: CubeTensor,
    scale: CubeTensor,
    shift: CubeTensor,
    stride: usize,
    pad: usize,
    act: bool,
    out_fp8: bool,
) -> CubeTensor {
    use burn::tensor::DType;
    let opts = burn::tensor::ops::ConvOptions::new([stride, stride], [pad, pad], [1, 1], 1);
    let y = burn_cubecl::kernel::conv::conv_forward_out_dtype::<2>(x, w, opts, DType::F16);
    let shape = y.shape();
    let (y, nhwc) = plain_layout(y);
    let out_dtype = if out_fp8 { DType::F8E4M3 } else { DType::F16 };
    let (client, device) = (y.client.clone(), y.device.clone());
    let (buf, view) = if nhwc {
        let buf = empty_device_dtype(client, device, burn::tensor::Shape::new([shape[0], shape[2], shape[3], shape[1]]), out_dtype);
        (buf.clone(), permute_nhwc_to_nchw(buf))
    } else {
        let buf = empty_device_dtype(client, device, shape.clone(), out_dtype);
        (buf.clone(), buf)
    };
    let (scale, shift) = (into_contiguous(scale), into_contiguous(shift));
    let n = shape.num_elements();
    let cube_dim = CubeDim::new(&y.client, n);
    let cube_count = calculate_cube_count_elemwise(&y.client, n, cube_dim);
    let address = [y.required_address_type(), buf.required_address_type()].into_iter().max().unwrap_or_default();
    let dts = [dtype_to_storage_type(y.dtype), dtype_to_storage_type(scale.dtype), dtype_to_storage_type(out_dtype)];
    unsafe {
        affine_act_kernel::launch_unchecked(
            &y.client,
            cube_count,
            cube_dim,
            address,
            y.clone().into_linear_view(),
            scale.into_linear_view(),
            shift.into_linear_view(),
            buf.into_linear_view(),
            (shape[2] * shape[3]) as u32,
            shape[1] as u32,
            nhwc,
            act,
            dts,
        );
    }
    view
}

// ---------------------------------------------------------------------------------------------
// Inference: BatchNorm (running statistics) + SiLU (+ residual) written straight into a channel slice of a
// concatenation buffer, so a producer's output never needs the copy `cat` would make.
// ---------------------------------------------------------------------------------------------

/// An uninitialised `[N, channels, H, W]` tensor (an NCHW view of a contiguous NHWC buffer) shaped like `like`.
pub(crate) fn cat_buffer(like: CubeTensor, channels: usize) -> CubeTensor {
    let s = like.shape();
    alloc_like_dtype(&like, &burn::tensor::Shape::new([s[0], channels, s[2], s[3]]), true, like.dtype).1
}

/// `out[row, offset + c] = act((y[row, c] - mean[c]) * gamma[c] / sqrt(var[c] + eps) + beta[c]) (+ resid[row, c])`,
/// over `y` in NHWC order (any pitch), computed in f32. `out` is a contiguous NHWC buffer of `ctotal` channels.
#[cube(launch_unchecked, address_type = "dynamic")]
fn bn_act_into_kernel<A: Float, P: Float, O: Float, R: Float>(
    y: LinearView<'_, A>,
    resid: LinearView<'_, R>,
    gamma: LinearView<'_, P>,
    beta: LinearView<'_, P>,
    mean: LinearView<'_, P>,
    var: LinearView<'_, P>,
    out: &mut Tensor<O>,
    channels: u32,
    ctotal: u32,
    offset: u32,
    eps: f32,
    #[comptime] act: bool,
    #[comptime] has_resid: bool,
    #[define(A, P, O, R)] _dtypes: [ElemType; 4],
) {
    if !y.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = (ABSOLUTE_POS as u32 % channels) as usize;
    let row = (ABSOLUTE_POS as u32 / channels) as usize;
    let inv = f32::cast_from(gamma.read(c)) / f32::sqrt(f32::cast_from(var.read(c)) + eps);
    let z = (f32::cast_from(y.read(ABSOLUTE_POS)) - f32::cast_from(mean.read(c))) * inv + f32::cast_from(beta.read(c));
    let mut a = if comptime!(act) { z / (1.0f32 + f32::exp(-z)) } else { z };
    if comptime!(has_resid) {
        a += f32::cast_from(resid.read(ABSOLUTE_POS));
    }
    out[row * ctotal as usize + offset as usize + c] = O::cast_from(a);
}

/// Writes the BatchNorm + SiLU (+ `resid`) of the convolution output `y` into channels `offset..offset + C` of `buf`
/// (from [`cat_buffer`]) and returns `buf`. `buf` is modified in place: use it only as the chain's latest handle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bn_act_into(
    y: CubeTensor,
    gamma: CubeTensor,
    beta: CubeTensor,
    mean: CubeTensor,
    var: CubeTensor,
    resid: CubeTensor,
    buf: CubeTensor,
    offset: usize,
    eps: f32,
    act: bool,
    has_resid: bool,
) -> CubeTensor {
    let channels = y.shape()[1];
    let y = in_layout(y, true);
    let resid = in_layout(resid, true);
    let out = permute_nchw_to_nhwc(buf.clone());
    assert!(out.is_contiguous(), "bn_act_into: the concatenation buffer must come from cat_buffer");
    let ctotal = out.shape()[3];
    assert!(offset + channels <= ctotal, "bn_act_into: slice outside the buffer");
    let (gamma, beta, mean, var) = (into_contiguous(gamma), into_contiguous(beta), into_contiguous(mean), into_contiguous(var));
    let n = y.meta.num_elements();
    let cube_dim = CubeDim::new(&y.client, n);
    let cube_count = calculate_cube_count_elemwise(&y.client, n, cube_dim);
    let address = [y.required_address_type(), resid.required_address_type(), out.required_address_type()].into_iter().max().unwrap_or_default();
    let dts = [dtype_to_storage_type(y.dtype), dtype_to_storage_type(gamma.dtype), dtype_to_storage_type(out.dtype), dtype_to_storage_type(resid.dtype)];
    let client = y.client.clone();
    unsafe {
        bn_act_into_kernel::launch_unchecked(
            &client,
            cube_count,
            cube_dim,
            address,
            y.into_linear_view(),
            resid.into_linear_view(),
            gamma.into_linear_view(),
            beta.into_linear_view(),
            mean.into_linear_view(),
            var.into_linear_view(),
            out.into_tensor_arg(),
            channels as u32,
            ctotal as u32,
            offset as u32,
            eps,
            act,
            has_resid,
            dts,
        );
    }
    buf
}

// ---------------------------------------------------------------------------------------------
// On-device confidence threshold + compaction for NMS: only the anchors that can become detections are read back.
// ---------------------------------------------------------------------------------------------

/// Threads per cube of [`anchor_compact_kernel`] (one cube per image).
const COMPACT_CUBE: u32 = 256;

/// `dec` is `[B, c, A]` (rows 0..4 the box, 4..c the class scores). One cube per image scans the anchors in order and
/// copies every anchor whose best class score exceeds `thr` to `out[b, 1 + slot, ..]` (`out` is `[B, cap + 1, c]`, f32),
/// `slot` counting the kept anchors in anchor order (a prefix sum in shared memory, so the output is deterministic).
/// `out[b, 0, 0]` receives the number of anchors above the threshold, which may exceed `cap` (then only the first
/// `cap` are stored and the caller falls back to the full output).
#[cube(launch_unchecked, address_type = "dynamic")]
fn anchor_compact_kernel<A: Float>(
    dec: LinearView<'_, A>,
    mut out: LinearViewMut<'_, f32>,
    anchors: u32,
    c: u32,
    cap: u32,
    thr: f32,
    #[define(A)] _dtype: ElemType,
) {
    let b = CUBE_POS_X;
    let t = UNIT_POS_X;
    let mut sm = Shared::<[u32]>::new_slice(COMPACT_CUBE as usize);
    let mut base = 0u32;
    let mut chunk = 0u32;
    while chunk < anchors {
        let a = chunk + t;
        let mut flag = 0u32;
        if a < anchors {
            let mut best = f32::cast_from(dec.read(((b * c + 4u32) * anchors + a) as usize));
            let mut r = 5u32;
            while r < c {
                let s = f32::cast_from(dec.read(((b * c + r) * anchors + a) as usize));
                if s > best {
                    best = s;
                }
                r += 1u32;
            }
            if best > thr {
                flag = 1u32;
            }
        }
        sm[t as usize] = flag;
        sync_cube();
        let mut off = 1u32;
        while off < COMPACT_CUBE {
            let mut v = 0u32;
            if t >= off {
                v = sm[(t - off) as usize];
            }
            sync_cube();
            sm[t as usize] += v;
            sync_cube();
            off *= 2u32;
        }
        let incl = sm[t as usize];
        let total = sm[(COMPACT_CUBE - 1u32) as usize];
        sync_cube();
        if flag == 1u32 {
            let slot = base + incl - 1u32;
            if slot < cap {
                let mut r = 0u32;
                while r < c {
                    let v = f32::cast_from(dec.read(((b * c + r) * anchors + a) as usize));
                    out.write((((b * (cap + 1u32) + 1u32 + slot) * c) + r) as usize, v);
                    r += 1u32;
                }
            }
        }
        base += total;
        chunk += COMPACT_CUBE;
    }
    if t == 0u32 {
        out.write((b * (cap + 1u32) * c) as usize, f32::cast_from(base));
    }
}

/// `[B, cap + 1, c]` f32: the anchors of `dec` (`[B, c, A]`) whose best class score exceeds `thr`, first `cap` per image
/// in anchor order from row 1, and the number of such anchors in element `[b, 0, 0]`.
pub(crate) fn anchor_compact(dec: CubeTensor, cap: usize, thr: f32) -> CubeTensor {
    let dec = into_contiguous(dec);
    let [b, c, a] = [dec.shape()[0], dec.shape()[1], dec.shape()[2]];
    let out = empty_device_dtype(dec.client.clone(), dec.device.clone(), burn::tensor::Shape::new([b, cap + 1, c]), burn::tensor::DType::F32);
    let address = [dec.required_address_type(), out.required_address_type()].into_iter().max().unwrap_or_default();
    let dts = dtype_to_storage_type(dec.dtype);
    let client = dec.client.clone();
    unsafe {
        anchor_compact_kernel::launch_unchecked(
            &client,
            CubeCount::Static(b as u32, 1, 1),
            CubeDim::new_1d(COMPACT_CUBE),
            address,
            dec.into_linear_view(),
            out.clone().into_linear_view(),
            a as u32,
            c as u32,
            cap as u32,
            thr,
            dts,
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------
// fp8 training convolution (README round 31): e4m3 activation x e4m3 weight -> f16.
// ---------------------------------------------------------------------------------------------

/// Max of `sm[0..FINAL_CUBE]` into `sm[0]` (shared-memory tree; every unit of the cube must call it).
#[cube]
fn tree_max(sm: &mut Shared<[f32]>) {
    sync_cube();
    let mut active = CUBE_DIM / 2;
    while active > 0 {
        if UNIT_POS < active {
            let other = sm[(UNIT_POS + active) as usize];
            if other > sm[UNIT_POS as usize] {
                sm[UNIT_POS as usize] = other;
            }
        }
        sync_cube();
        active /= 2;
    }
}

/// One workgroup per output channel of a contiguous `[co, per_channel]` weight: the channel's largest magnitude
/// `amax`, the power of two `s = 2^round(log2(8 / amax))` (so the channel's largest scaled weight lies in [5.7, 11.3]:
/// far from e4m3's subnormals (below 2^-6) and its maximum 448, with 6 binades of headroom for the optimiser's
/// growth between steps), `scale[c] = s`, and the e4m3 copy `w8 = e4m3(w * s)` (a power of two scales exactly).
#[cube(launch_unchecked, address_type = "dynamic")]
fn fp8_weight_prep_kernel<F: Float, O: Float>(
    w: LinearView<'_, F>,
    mut w8: LinearViewMut<'_, O>,
    mut scale: LinearViewMut<'_, f32>,
    per_channel: u32,
    taps: u32,
    #[define(F, O)] _dtypes: [ElemType; 2],
) {
    let c = CUBE_POS as usize;
    let pc = per_channel as usize;
    let mut sm = Shared::<[f32]>::new_slice(FINAL_CUBE as usize);
    let mut amax = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < pc {
        let v = f32::abs(f32::cast_from(w.read(c * pc + i)));
        if v > amax {
            amax = v;
        }
        i += FINAL_CUBE as usize;
    }
    sm[UNIT_POS as usize] = amax;
    tree_max(&mut sm);
    let m = f32::max(sm[0], 1e-30f32);
    // the power of two nearest to 8 / m in the log domain, from the bit pattern: the exponent, plus one when the
    // mantissa is at least sqrt(2) (0x3504F3 of 2^23)
    let ratio_bits = u32::reinterpret(8.0f32 / m);
    let exp_field = i32::cast_from((ratio_bits >> 23u32) & 255u32);
    let round_up = i32::cast_from(u32::cast_from((ratio_bits & 8388607u32) >= 3474675u32));
    let e = i32::min(i32::max(exp_field + round_up, 127i32 - 60i32), 127i32 + 60i32);
    let s = f32::reinterpret(u32::cast_from(e) << 23u32);
    if UNIT_POS == 0 {
        scale.write(c, s);
    }
    // written in NHWC order, `[co, taps, ci]`: that is the layout the convolutions read (an NCHW weight costs a copy kernel
    // each time it is used); element `j` of the NCHW channel is input channel `j / taps`, tap `j % taps`
    let cin = pc / (taps as usize);
    let mut j = UNIT_POS as usize;
    while j < pc {
        let ci = j / (taps as usize);
        let tap = j % (taps as usize);
        w8.write(c * pc + tap * cin + ci, O::cast_from(f32::cast_from(w.read(c * pc + j)) * s));
        j += FINAL_CUBE as usize;
    }
}

/// `w` (`[co, ci, kh, kw]`, f16 or f32) as `(e4m3 copy scaled per output channel, scales [co] f32)`; the copy is an NCHW
/// view of an NHWC buffer, as Burn's convolutions return their outputs.
pub(crate) fn fp8_weight_prep(w: CubeTensor) -> (CubeTensor, CubeTensor) {
    use burn::tensor::DType;
    let w = into_contiguous(w);
    let shape = w.shape();
    let (co, per_channel) = (shape[0], shape.num_elements() / shape[0]);
    let (client, device) = (w.client.clone(), w.device.clone());
    let taps = shape[2] * shape[3];
    let w8_buf = empty_device_dtype(
        client.clone(),
        device.clone(),
        burn::tensor::Shape::new([shape[0], shape[2], shape[3], shape[1]]),
        DType::F8E4M3,
    );
    let scale = empty_device_dtype(client.clone(), device, burn::tensor::Shape::new([co]), DType::F32);
    let address = [w.required_address_type(), w8_buf.required_address_type()].into_iter().max().unwrap_or_default();
    let dts = [dtype_to_storage_type(w.dtype), dtype_to_storage_type(DType::F8E4M3)];
    unsafe {
        fp8_weight_prep_kernel::launch_unchecked(
            &client,
            CubeCount::Static(co as u32, 1, 1),
            CubeDim::new_1d(FINAL_CUBE),
            address,
            w.into_linear_view(),
            w8_buf.clone().into_linear_view(),
            scale.clone().into_linear_view(),
            per_channel as u32,
            taps as u32,
            dts,
        );
    }
    (permute_nhwc_to_nchw(w8_buf), scale)
}

/// Forward of the fp8 training convolution: `(y, w8, scale)` with `y` (f16) of `x` (e4m3) and the e4m3 weight
/// `w8 = e4m3(w * scale[co])`, so `y = scale[co] * conv(x, w)`.
pub(crate) fn conv_fp8(x: CubeTensor, w: CubeTensor, stride: usize, pad: usize) -> (CubeTensor, CubeTensor, CubeTensor) {
    use burn::tensor::DType;
    let (w8, scale) = fp8_weight_prep(w);
    let opts = burn::tensor::ops::ConvOptions::new([stride, stride], [pad, pad], [1, 1], 1);
    let y = burn_cubecl::kernel::conv::conv_forward_out_dtype::<2>(x, w8.clone(), opts, DType::F16);
    (y, w8, scale)
}

/// Backward of [`conv_fp8`] for `dy` = the gradient with respect to the scaled output `y` (f16): `(dx, dw)` with
/// `dx = dy * w8^T` (the scales cancel: `dL/dy_true = scale * dy` and `w_true = w8 / scale`) and
/// `dw = scale[co] * wgrad(x, dy)`, the gradient with respect to the unscaled weight; both f16.
pub(crate) fn conv_fp8_backward(
    x: CubeTensor,
    w8: CubeTensor,
    scale: CubeTensor,
    dy: CubeTensor,
    stride: usize,
    pad: usize,
) -> (CubeTensor, CubeTensor) {
    use burn::tensor::DType;
    use burn_cubecl::kernel::conv::{ConvStrategy, conv_data_backward, conv_weight_backward};
    let (xs, ws) = (x.shape(), w8.shape());
    let opts = burn::tensor::ops::ConvOptions::new([stride, stride], [pad, pad], [1, 1], 1);
    // an e5m2 gradient (the BatchNorm backward writes one for an fp8 convolution) runs the e5m2 x e4m3 matrix units
    // directly; any other gradient goes through f16 copies of the weight
    let fp8_grad = dy.dtype == DType::F8E5M2;
    let w_for_dgrad = if fp8_grad { w8.clone() } else { burn_cubecl::kernel::cast(w8.clone(), DType::F16) };
    let dx = conv_data_backward(dy.clone(), w_for_dgrad, xs, opts.clone(), ConvStrategy::Autotune).expect("conv data gradient");
    let dw8 = conv_weight_backward(x, dy, ws, opts, ConvStrategy::Autotune).expect("conv weight gradient");
    let dw = scale_rows(dw8, scale);
    (dx, dw)
}

/// `out[c, ...] = in[c, ...] * scale[c]` over a contiguous `[rows, per_row]` tensor, one thread per element.
#[cube(launch_unchecked, address_type = "dynamic")]
fn scale_rows_kernel<F: Float>(
    input: LinearView<'_, F>,
    scale: LinearView<'_, f32>,
    mut output: LinearViewMut<'_, F>,
    per_row: u32,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let row = (ABSOLUTE_POS as u32 / per_row) as usize;
    output.write(ABSOLUTE_POS, F::cast_from(f32::cast_from(input.read(ABSOLUTE_POS)) * scale.read(row)));
}

/// `t` (`[rows, ...]`) with row `r` multiplied by `scale[r]` (f32), in `t`'s dtype: one launch (a cast, a multiply and a
/// cast otherwise).
pub(crate) fn scale_rows(t: CubeTensor, scale: CubeTensor) -> CubeTensor {
    let t = into_contiguous(t);
    let scale = into_contiguous(scale);
    let shape = t.shape();
    let per_row = shape.num_elements() / shape[0];
    let out = empty_device_dtype(t.client.clone(), t.device.clone(), shape.clone(), t.dtype);
    let n = shape.num_elements();
    let cube_dim = CubeDim::new(&t.client, n);
    let cube_count = calculate_cube_count_elemwise(&t.client, n, cube_dim);
    let address = [t.required_address_type(), out.required_address_type()].into_iter().max().unwrap_or_default();
    let dt = dtype_to_storage_type(t.dtype);
    let client = t.client.clone();
    unsafe {
        scale_rows_kernel::launch_unchecked(
            &client,
            cube_count,
            cube_dim,
            address,
            t.into_linear_view(),
            scale.into_linear_view(),
            out.clone().into_linear_view(),
            per_row as u32,
            dt,
        );
    }
    out
}
