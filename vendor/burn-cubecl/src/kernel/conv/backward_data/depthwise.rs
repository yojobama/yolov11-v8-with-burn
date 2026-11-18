//! Local patch (burn-test): the input gradient of a depthwise convolution as a depthwise convolution.
//!
//! Every dense data-gradient candidate declines `groups != 1`, so a depthwise layer's input gradient
//! fell back to the generic transposed convolution (`ConvTranspose2dDirectNhwc`): one scalar thread per
//! element, a division per tap, ~10x slower than the depthwise forward kernel on the same shape.
//!
//! With stride 1 and dilation 1 the transposed operation is itself a depthwise convolution: the output
//! gradient convolved with the spatially flipped filter, padded by `k - 1 - p` on each side. So this
//! candidate flips the `[C, kh, kw, 1]` filter (a tiny kernel) and runs the depthwise forward routine.
//! `CUBEK_DGRAD_DEPTHWISE=0` turns it off (A/B switch).

use burn_backend::{DType, ops::ConvOptions};
use burn_std::Shape;
use cubek::convolution::{DepthwiseStrategy, components::ConvSetupError};

use crate::{
    kernel::{conv::forward::depthwise::conv_depthwise, index::flip},
    tensor::CubeTensor,
};

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBEK_DGRAD_DEPTHWISE").map_or(true, |v| v != "0"))
}

/// NHWC output gradient `[N, OH, OW, C]`, NHWC filter `[C, kh, kw, 1]`, NHWC input shape; returns the
/// NHWC input gradient. Declines everything but depthwise, stride 1, dilation 1.
pub(crate) fn dgrad_depthwise_flip<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    input_shape: Shape,
    options: ConvOptions<N>,
    strategy: DepthwiseStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    if !enabled() {
        return Err(ConvSetupError::Unknown);
    }
    dgrad_depthwise_flip_strict(out_grad, weights, input_shape, options, strategy)
}

/// [`dgrad_depthwise_flip`] without the switch (for tests).
pub(crate) fn dgrad_depthwise_flip_strict<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    input_shape: Shape,
    options: ConvOptions<N>,
    strategy: DepthwiseStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    let rank = input_shape.num_dims();
    let dim_c = rank - 1;
    let channels = input_shape[dim_c];
    let wshape = weights.meta.shape().clone();
    if N != 2
        || options.groups != channels
        || wshape[0] != channels
        || wshape[dim_c] != 1
        || out_grad.meta.shape()[dim_c] != channels
        || options.stride.iter().any(|&s| s != 1)
        || options.dilation.iter().any(|&d| d != 1)
    {
        return Err(ConvSetupError::Unknown);
    }
    // flipped padding: k - 1 - p on each side (both sides must stay >= 0)
    let mut padding = options.padding;
    for (i, p) in padding.iter_mut().enumerate() {
        let k = wshape[1 + i];
        if p.0 > k - 1 || p.1 > k - 1 {
            return Err(ConvSetupError::Unknown);
        }
        *p = (k - 1 - p.0, k - 1 - p.1);
    }
    let flipped = flip(weights, &[1, 2], DType::U32);
    let opts = ConvOptions { stride: options.stride, padding, dilation: options.dilation, groups: options.groups };
    let grad = conv_depthwise::<N>(out_grad, flipped, None, opts, strategy)?;
    if grad.meta.shape() != &input_shape {
        return Err(ConvSetupError::Unknown);
    }
    Ok(grad)
}
