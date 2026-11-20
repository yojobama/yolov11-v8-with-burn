pub mod depthwise;
pub mod implicit_gemm;

#[cfg(feature = "autotune")]
pub mod tune;

#[cfg(feature = "autotune")]
pub(crate) use tune::*;

/// Local patch (burn-test): convolution with the caller's output dtype (fp8 activations).
#[cfg(feature = "autotune")]
pub mod out_dtype;
