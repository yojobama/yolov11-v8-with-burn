mod backward_data;
mod backward_weight;
mod base;
mod conv_transpose2d;
mod conv_transpose3d;
mod deform_conv2d;
mod deform_conv_transpose2d;
mod direct;
mod forward;
mod im2col;
#[cfg(feature = "autotune")]
mod tile;

mod tune_key;
#[cfg(any(feature = "autotune", test))]
mod unit;

pub(crate) use backward_data::*;
pub(crate) use conv_transpose2d::*;
pub(crate) use conv_transpose3d::*;
pub(crate) use deform_conv_transpose2d::*;
pub(crate) use deform_conv2d::*;
pub(crate) use direct::*;
pub(crate) use im2col::*;

pub use base::*;
/// Local patch (burn-test): fp8 storage experiment.
pub use forward::implicit_gemm::conv_forward_probe;
/// Local patch (burn-test): fp8 activations.
#[cfg(feature = "autotune")]
pub use forward::out_dtype::conv_forward_out_dtype;
pub use conv_transpose2d::{ConvTranspose2dStrategy, conv_transpose2d};
pub use conv_transpose3d::{ConvTranspose3dStrategy, conv_transpose3d};
#[cfg(feature = "autotune")]
pub use tile::*;

pub(crate) use tune_key::*;

/// Local patch (burn-test): tilings of the plane (matrix-unit) implicit-GEMM convolutions offered to autotune
/// beside the selector's own, as changes relative to it. Its one heuristic fits few of the shapes a CNN
/// trains on, and none of these wins everywhere (see the repository README, RDNA4 tile tuning).
#[cfg(feature = "autotune")]
pub(crate) const PLANE_TILING_VARIANTS: [(&str, cubek::matmul::multi_level::routines::PlaneTilingHint); 11] = {
    use cubek::matmul::multi_level::routines::PlaneTilingHint as H;
    const D: H = H::DEFAULT;
    [
        ("simple_sync_cmma_rows2", H { rows_mul: 2, ..D }),
        ("simple_sync_cmma_k8", H { part_k: 8, ..D }),
        ("simple_sync_cmma_n2x", H { part_n_mul: 2, ..D }),
        ("simple_sync_cmma_rows2_n2x", H { rows_mul: 2, part_n_mul: 2, ..D }),
        ("simple_sync_cmma_n2x_k8", H { part_n_mul: 2, part_k: 8, ..D }),
        ("simple_sync_cmma_nhalf_k8", H { part_n_div: 2, part_k: 8, ..D }),
        ("simple_sync_cmma_rows4_n2x", H { rows_mul: 4, part_n_mul: 2, ..D }),
        ("simple_sync_cmma_rows2_n4x", H { rows_mul: 2, part_n_mul: 4, ..D }),
        // a half-size k stage (round 30): half the shared memory per workgroup, so more workgroups fit a compute unit
        // (SQTT: the default stage's 26 KB of the unit's 64 KB held residency to two waves per SIMD)
        ("simple_sync_cmma_k2", H { part_k: 2, ..D }),
        ("simple_sync_cmma_rows4_k2", H { rows_mul: 4, part_k: 2, ..D }),
        ("simple_sync_cmma_n2x_k2", H { part_n_mul: 2, part_k: 2, ..D }),
    ]
};

/// Local patch (burn-test): the double-buffered implicit GEMM (local cubek-convolution `DoubleBufferCyclic`) under
/// the selector's own tiling and the same relative variants as [`PLANE_TILING_VARIANTS`]. Autotune candidates only
/// with `CUBEK_CONV_DOUBLE_BUFFER=1`: on RDNA4 they never beat the single-stage kernel (these convolutions are
/// bandwidth-bound and other waves already hide load latency; README round 24) and cost tuning time.
#[cfg(feature = "autotune")]
pub(crate) const DOUBLE_BUFFER_VARIANTS: [(&str, cubek::matmul::multi_level::routines::PlaneTilingHint); 9] = {
    use cubek::matmul::multi_level::routines::PlaneTilingHint as H;
    const D: H = H::DEFAULT;
    [
        ("double_buffer_cmma", D),
        ("double_buffer_cmma_rows2", H { rows_mul: 2, ..D }),
        ("double_buffer_cmma_k8", H { part_k: 8, ..D }),
        ("double_buffer_cmma_n2x", H { part_n_mul: 2, ..D }),
        ("double_buffer_cmma_rows2_n2x", H { rows_mul: 2, part_n_mul: 2, ..D }),
        ("double_buffer_cmma_n2x_k8", H { part_n_mul: 2, part_k: 8, ..D }),
        ("double_buffer_cmma_nhalf_k8", H { part_n_div: 2, part_k: 8, ..D }),
        ("double_buffer_cmma_rows4_n2x", H { rows_mul: 4, part_n_mul: 2, ..D }),
        ("double_buffer_cmma_rows2_n4x", H { rows_mul: 2, part_n_mul: 4, ..D }),
    ]
};

/// Local patch (burn-test): whether autotune gets the [`DOUBLE_BUFFER_VARIANTS`] (`CUBEK_CONV_DOUBLE_BUFFER=1`: yes).
#[cfg(feature = "autotune")]
pub(crate) fn double_buffer_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBEK_CONV_DOUBLE_BUFFER").is_ok_and(|v| v != "0"))
}

/// Local patch (burn-test): names of the [`DOUBLE_BUFFER_VARIANTS`], for tests.
#[cfg(feature = "autotune")]
pub fn double_buffer_variant_names() -> Vec<&'static str> {
    DOUBLE_BUFFER_VARIANTS.iter().map(|(n, _)| *n).collect()
}

/// Local patch (burn-test): runs `f` with the tiling hint of double-buffer variant `i` (pair it with
/// `conv_double_buffer` / `conv_data_backward_double_buffer` / `conv_weight_backward_double_buffer`).
#[cfg(feature = "autotune")]
pub fn with_double_buffer_variant<R>(i: usize, f: impl FnOnce() -> R) -> R {
    cubek::matmul::multi_level::routines::with_plane_tiling(DOUBLE_BUFFER_VARIANTS[i].1, f)
}

/// Local patch (burn-test): names of the [`PLANE_TILING_VARIANTS`], for tests.
#[cfg(feature = "autotune")]
pub fn plane_tiling_variant_names() -> Vec<&'static str> {
    PLANE_TILING_VARIANTS.iter().map(|(n, _)| *n).collect()
}

/// Local patch (burn-test): runs `f` (e.g. a [`ConvStrategy::ImplicitGemm`] convolution) with the tiling of
/// variant `i` of [`plane_tiling_variant_names`], so tests can check each one autotune may pick.
#[cfg(feature = "autotune")]
pub fn with_plane_tiling_variant<R>(i: usize, f: impl FnOnce() -> R) -> R {
    cubek::matmul::multi_level::routines::with_plane_tiling(PLANE_TILING_VARIANTS[i].1, f)
}
