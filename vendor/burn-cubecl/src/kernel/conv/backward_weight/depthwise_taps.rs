//! Local patch (burn-test): depthwise weight gradient with every filter tap in registers.
//!
//! cubek's depthwise weight gradient (`wgrad_depthwise_tiled`) gives each filter tap its own workgroups, so a
//! 3x3 layer reads the input and the output gradient 9 times, and it only takes f32. Here one thread owns one
//! channel of a strip of output pixels and keeps all `kh * kw` tap sums in registers: per pixel it reads the
//! output gradient once and the `kh * kw` input taps around it (neighbouring pixels share those, so they come
//! from cache). Lanes of a workgroup are consecutive channels (NHWC reads are coalesced), its 8 rows are
//! interleaved pixels; the rows are summed in shared memory and each workgroup writes one partial per weight,
//! which a second kernel sums. f16 or f32 inputs, f32 sums. `CUBEK_WGRAD_DEPTHWISE_TAPS=0` turns it off.

use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use burn_std::Shape;
use cubecl::prelude::*;
use cubek::convolution::components::ConvSetupError;

use crate::{kernel::utils::address_type, ops::numeric::empty_device_dtype, tensor::CubeTensor};

/// Channels per workgroup (consecutive lanes).
const LANES: u32 = 32;
/// Pixel rows per workgroup (interleaved pixels of the same strip).
const SLOTS: u32 = 8;
/// Largest filter (taps) handled; the sums live in registers.
const MAX_TAPS: usize = 49;

#[cube(launch_unchecked, address_type = "dynamic")]
fn dw_wgrad_partial<E: Float, F: Float>(
    x: &Tensor<E>,
    dy: &Tensor<E>,
    partial: &mut Tensor<F>,
    pix_per_tile: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dil_h: u32,
    dil_w: u32,
    #[comptime] kh: usize,
    #[comptime] kw: usize,
    #[define(E, F)] _dtypes: [ElemType; 2],
) {
    let kk = comptime![kh * kw];
    let lanes = LANES as usize;
    let slots = SLOTS as usize;
    let channels = x.shape(3);
    let (h, w) = (x.shape(1), x.shape(2));
    let (oh, ow) = (dy.shape(1), dy.shape(2));
    let m_total = dy.shape(0) * oh * ow;
    let lane = UNIT_POS_X as usize;
    let slot = UNIT_POS_Y as usize;
    let tile = CUBE_POS_X as usize;
    let c = CUBE_POS_Y as usize * lanes + lane;
    let (sh, sw) = (stride_h as usize, stride_w as usize);
    let (ph, pw) = (pad_h as usize, pad_w as usize);
    let (dh, dw) = (dil_h as usize, dil_w as usize);

    let mut acc = Array::<F>::new(kk);
    #[unroll]
    for t in 0..kk {
        acc[t] = F::new(0.0);
    }
    if c < channels {
        let start = tile * (pix_per_tile as usize);
        let mut end = start + pix_per_tile as usize;
        if end > m_total {
            end = m_total;
        }
        let mut m = start + slot;
        while m < end {
            let ox = m % ow;
            let r = m / ow;
            let oy = r % oh;
            let n = r / oh;
            let g = F::cast_from(dy[n * dy.stride(0) + oy * dy.stride(1) + ox * dy.stride(2) + c * dy.stride(3)]);
            let xb = n * x.stride(0) + c * x.stride(3);
            #[unroll]
            for ky in 0..kh {
                // padded coordinate; valid when pad <= it < pad + size
                let iy = oy * sh + ky * dh;
                #[unroll]
                for kx in 0..kw {
                    let ix = ox * sw + kx * dw;
                    if iy >= ph && iy < ph + h && ix >= pw && ix < pw + w {
                        let v = F::cast_from(x[xb + (iy - ph) * x.stride(1) + (ix - pw) * x.stride(2)]);
                        acc[ky * kw + kx] += g * v;
                    }
                }
            }
            m += slots;
        }
    }

    let mut sm = Shared::<[F]>::new_slice(comptime![kh * kw * (LANES * SLOTS) as usize]);
    #[unroll]
    for t in 0..kk {
        sm[(t * slots + slot) * lanes + lane] = acc[t];
    }
    sync_cube();
    let mut i = slot * lanes + lane;
    while i < kk * lanes {
        let t = i / lanes;
        let l = i % lanes;
        let mut s = F::new(0.0);
        #[unroll]
        for q in 0..SLOTS as usize {
            s += sm[(t * slots + q) * lanes + l];
        }
        let cc = CUBE_POS_Y as usize * lanes + l;
        if cc < channels {
            partial[(tile * kk + t) * channels + cc] = s;
        }
        i += lanes * slots;
    }
}

/// Sums the per-workgroup partials `[tiles, kk, C]` into the `[C, kh, kw, 1]` weight gradient: a workgroup per
/// `LANES` consecutive weights, its `SLOTS` rows splitting the tiles, summed in shared memory.
#[cube(launch_unchecked, address_type = "dynamic")]
fn dw_wgrad_finish<E: Float, F: Float>(
    partial: &Tensor<F>,
    out: &mut Tensor<E>,
    tiles: u32,
    channels: u32,
    kk: u32,
    #[define(E, F)] _dtypes: [ElemType; 2],
) {
    let lanes = LANES as usize;
    let slots = SLOTS as usize;
    let lane = UNIT_POS_X as usize;
    let slot = UNIT_POS_Y as usize;
    let total = (kk * channels) as usize;
    let i = CUBE_POS_X as usize * lanes + lane;
    let mut s = F::new(0.0);
    if i < total {
        let mut p = slot;
        while p < tiles as usize {
            s += partial[p * total + i];
            p += slots;
        }
    }
    let mut sm = Shared::<[F]>::new_slice(comptime![(LANES * SLOTS) as usize]);
    sm[slot * lanes + lane] = s;
    sync_cube();
    if slot == 0 && i < total {
        let mut sum = F::new(0.0);
        #[unroll]
        for q in 0..SLOTS as usize {
            sum += sm[q * lanes + lane];
        }
        let t = i / channels as usize;
        let c = i % channels as usize;
        out[c * kk as usize + t] = E::cast_from(sum);
    }
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBEK_WGRAD_DEPTHWISE_TAPS").map_or(true, |v| v != "0"))
}

/// NHWC input `[N, H, W, C]`, NHWC output gradient `[N, OH, OW, C]`, NHWC weight shape `[C, kh, kw, 1]`.
pub(crate) fn wgrad_depthwise_taps<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_shape: Shape,
    options: ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    if !enabled() {
        return Err(ConvSetupError::Unknown);
    }
    wgrad_depthwise_taps_strict(input, out_grad, weight_shape, options)
}

/// [`wgrad_depthwise_taps`] without the switch (for tests).
pub(crate) fn wgrad_depthwise_taps_strict<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_shape: Shape,
    options: ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    let float = |d: DType| matches!(d, DType::F32 | DType::F16 | DType::BF16);
    if N != 2 || input.meta.shape().num_dims() != 4 {
        return Err(ConvSetupError::Unknown);
    }
    let channels = input.meta.shape()[3];
    let (kh, kw) = (weight_shape[1], weight_shape[2]);
    if options.groups != channels
        || weight_shape[0] != channels
        || weight_shape[3] != 1
        || out_grad.meta.shape()[3] != channels
        || kh * kw > MAX_TAPS
        || !float(input.dtype)
        || out_grad.dtype != input.dtype
    {
        return Err(ConvSetupError::Unknown);
    }
    let out_shape = out_grad.meta.shape().clone();
    let m = out_shape[0] * out_shape[1] * out_shape[2];
    let groups_c = channels.div_ceil(LANES as usize);
    // about 1024 workgroups, at least 64 pixels each
    let target_tiles = (1024 / groups_c).max(1);
    let pix = m.div_ceil(target_tiles).max(64).next_multiple_of(SLOTS as usize);
    let tiles = m.div_ceil(pix);
    let kk = kh * kw;

    let client = input.client.clone();
    let device = input.device.clone();
    let partial = empty_device_dtype(client.clone(), device.clone(), Shape::new([tiles, kk, channels]), DType::F32);
    let weight_grad = empty_device_dtype(client.clone(), device, weight_shape, input.dtype);
    let pad = options.padding_begin();
    let dtypes = [dtype_to_storage_type(input.dtype), dtype_to_storage_type(DType::F32)];
    unsafe {
        dw_wgrad_partial::launch_unchecked(
            &client,
            CubeCount::Static(tiles as u32, groups_c as u32, 1),
            CubeDim::new_2d(LANES, SLOTS),
            address_type!(input, out_grad, partial),
            input.into_tensor_arg(),
            out_grad.into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            pix as u32,
            options.stride[0] as u32,
            options.stride[1] as u32,
            pad[0] as u32,
            pad[1] as u32,
            options.dilation[0] as u32,
            options.dilation[1] as u32,
            kh,
            kw,
            dtypes,
        );
        let total = kk * channels;
        dw_wgrad_finish::launch_unchecked(
            &client,
            CubeCount::Static(total.div_ceil(LANES as usize) as u32, 1, 1),
            CubeDim::new_2d(LANES, SLOTS),
            address_type!(partial, weight_grad),
            partial.into_tensor_arg(),
            weight_grad.clone().into_tensor_arg(),
            tiles as u32,
            channels as u32,
            kk as u32,
            dtypes,
        );
    }
    Ok(weight_grad)
}
