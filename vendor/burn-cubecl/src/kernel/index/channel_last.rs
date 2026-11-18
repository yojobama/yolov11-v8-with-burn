//! Local patch (burn-test): keep channel-last buffers channel-last through `cat` and copying slices.
//!
//! Convolutions return NHWC buffers viewed as NCHW. Burn's default `cat` allocates a contiguous NCHW output and
//! `slice` copies (when the offset is not aligned for a view) into a contiguous NCHW output too. The next
//! convolution then needs NHWC again and copies the whole tensor back (`CopyPerpendicular` / `CopyKernel*`), and
//! the `slice_assign`s of the `cat` run scalar because the NCHW view's last stride is not 1. For rank-4 inputs whose
//! channel stride is 1 these produce NHWC buffers instead (returned as NCHW views, as convolutions do), so each
//! input of a channel `cat` is a contiguous, vectorised channel-range write. `CUBEK_NHWC_CAT=0` turns it off.

use burn_backend::{Shape, Slice};
use std::ops::Range;

use crate::{
    kernel::{slice_assign, slice_on_output},
    ops::{numeric::empty_device_dtype, permute_nchw_to_nhwc, permute_nhwc_to_nchw},
    tensor::CubeTensor,
};

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBEK_NHWC_CAT").map_or(true, |v| v != "0"))
}

/// Rank 4 with more than one channel and channel stride 1, and the width stride spanning the channels (an NCHW
/// view of an NHWC buffer, or a slice of one).
pub(crate) fn is_channel_last(t: &CubeTensor) -> bool {
    let (shape, strides) = (t.meta.shape(), t.meta.strides());
    shape.num_dims() == 4
        && shape[1] > 1
        && strides[1] == 1
        && (shape[3] == 1 || strides[3] >= shape[1])
        && (shape[2] == 1 || strides[2] >= shape[1])
}

/// `cat` along the channels of channel-last tensors into one NHWC buffer; gives the tensors back when it does not
/// apply.
pub(crate) fn cat(tensors: Vec<CubeTensor>, dim: usize) -> Result<CubeTensor, Vec<CubeTensor>> {
    let first = tensors.first().expect("cat of no tensors");
    if !enabled()
        || dim != 1
        || tensors.len() < 2
        || !tensors.iter().all(|t| is_channel_last(t) && t.dtype == first.dtype && t.dtype.is_float())
    {
        return Err(tensors);
    }
    let s = first.meta.shape();
    let (n, h, w) = (s[0], s[2], s[3]);
    let ctot: usize = tensors.iter().map(|t| t.meta.shape()[1]).sum();
    let mut buf = empty_device_dtype(first.client.clone(), first.device.clone(), Shape::new([n, h, w, ctot]), first.dtype);
    let full = |d: usize| Slice::new(0, Some(d as isize), 1);
    let mut c0 = 0usize;
    for t in tensors {
        let v = permute_nchw_to_nhwc(t);
        let cs = v.meta.shape()[3];
        let ranges = [full(n), full(h), full(w), Slice::new(c0 as isize, Some((c0 + cs) as isize), 1)];
        buf = slice_assign(buf, &ranges, v);
        c0 += cs;
    }
    Ok(permute_nhwc_to_nchw(buf))
}

/// The copying branch of `slice` for a channel-last tensor: the copy is an NHWC buffer (an NCHW view is returned).
pub(crate) fn slice_copy(tensor: CubeTensor, indices: &[Range<usize>]) -> Result<CubeTensor, CubeTensor> {
    if !enabled() || !is_channel_last(&tensor) {
        return Err(tensor);
    }
    let shape = tensor.meta.shape().clone();
    let r = |i: usize| indices.get(i).cloned().unwrap_or(0..shape[i]);
    let (rn, rc, rh, rw) = (r(0), r(1), r(2), r(3));
    let out_shape = Shape::new([rn.len(), rh.len(), rw.len(), rc.len()]);
    let out = empty_device_dtype(tensor.client.clone(), tensor.device.clone(), out_shape, tensor.dtype);
    let v = permute_nchw_to_nhwc(tensor);
    let out = slice_on_output(v, out, &[rn, rh, rw, rc]);
    Ok(permute_nhwc_to_nchw(out))
}
