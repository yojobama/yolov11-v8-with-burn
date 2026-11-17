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
pub use conv_transpose2d::{ConvTranspose2dStrategy, conv_transpose2d};
pub use conv_transpose3d::{ConvTranspose3dStrategy, conv_transpose3d};

pub(crate) use tune_key::*;

/// Local patch (burn-test): tilings of the plane (matrix-unit) implicit-GEMM convolutions offered to autotune
/// beside the selector's own, as changes relative to it. Its one heuristic fits few of the shapes a CNN
/// trains on, and none of these wins everywhere (see the repository README, RDNA4 tile tuning).
#[cfg(feature = "autotune")]
pub(crate) const PLANE_TILING_VARIANTS: [(&str, cubek::matmul::multi_level::routines::PlaneTilingHint); 8] = {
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
    ]
};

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
