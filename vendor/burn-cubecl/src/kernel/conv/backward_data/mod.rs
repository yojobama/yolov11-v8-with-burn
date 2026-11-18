pub mod fallback;
pub mod implicit_gemm;

#[cfg(feature = "autotune")]
pub(crate) mod stride_phases;

// Local patch (burn-test): depthwise input gradient through the depthwise forward routine
#[cfg(feature = "autotune")]
pub(crate) mod depthwise;

#[cfg(feature = "autotune")]
pub mod tune;

#[cfg(feature = "autotune")]
pub(crate) use tune::*;
