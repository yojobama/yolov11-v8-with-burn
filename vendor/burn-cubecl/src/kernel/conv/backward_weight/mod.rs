#[cfg(feature = "autotune")]
pub mod depthwise;
// Local patch (burn-test): depthwise weight gradient with all taps in registers
#[cfg(feature = "autotune")]
pub(crate) mod depthwise_taps;
pub mod fallback;
pub mod implicit_gemm;

#[cfg(feature = "autotune")]
pub(crate) mod split_implicit;

#[cfg(feature = "autotune")]
pub mod tune;

#[cfg(feature = "autotune")]
pub(crate) use tune::*;
