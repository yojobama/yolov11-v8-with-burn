use burn_backend::cubecl::autotune::{RACED_PRIORITY, raced_group};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
use burn_std::Shape;
use cubecl::{
    ir::ElemType,
    tune::{Anchor, LocalTuner, Tunable, TunableSet, local_tuner},
};
use cubek::convolution::{AcceleratedTileKind, UnitStrategy, UnitTiling};

use crate::{
    CubeAutotuneKey, CubeTuneId,
    kernel::conv::{
        ConvAutotuneKey,
        backward_data::{
            fallback::conv_data_backward_fallback, implicit_gemm::*,
            depthwise::dgrad_depthwise_flip, stride_phases::dgrad_stride_phases,
        },
        forward::{DEPTHWISE_2X4_SCALAR, DEPTHWISE_4X2_SCALAR, DEPTHWISE_8X2_LINED, DEPTHWISE_8X4_LINED},
        im2col::{dgrad_im2col, dgrad_im2col_1x1},
        unit::dgrad_unit,
    },
    tensor::CubeTensor,
};

/// Executes autotune on the data gradient of conv operations.
pub fn dgrad_autotune<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    input_shape: Shape,
    options: ConvOptions<N>,
) -> CubeTensor {
    // Local patch (burn-test): fp8 training's e5m2 output gradient with an e4m3 weight (or any dtype mismatch)
    if out_grad.dtype != weights.dtype {
        return dgrad_autotune_mixed::<N>(out_grad, weights, input_shape, options);
    }
    let client = out_grad.client.clone();

    static TUNER: LocalTuner<CubeAutotuneKey, CubeTuneId> = local_tuner!();

    // Note: TMA isn't currently implemented properly, and will always error.
    // It's kept here so it gets automatically enabled as soon as cubek updates.
    // No CMMA for TMA because swizzling will be mandatory for good performance on dgrad.
    let tune_id = CubeTuneId::new(&out_grad.client, &out_grad.device);
    let tunables = TUNER.init(&tune_id, || {
        let raced = raced_group("kernels");
        let mut set = TunableSet::new(create_key::<N>, create_dgrad_input::<N>)
            .with(
                Tunable::new(
                    "dgrad_fallback",
                    |(out_grad, weights, input_shape, options)| {
                        conv_data_backward_fallback::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "dgrad_stride_phases",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_stride_phases::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // Pointwise unit stride only; `dgrad_im2col` declines this shape so
            // the unmaterialised matmul is the dense candidate.
            .with(
                Tunable::new(
                    "dgrad_im2col_1x1",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_im2col_1x1::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // Every other `groups == 1` dense shape, including stride other
            // than 1, which the implicit-GEMM candidates below decline in
            // setup. Materialises `[M, taps * C_in]` and scatter-adds; autotune
            // drops it when that loses.
            .with(
                Tunable::new(
                    "dgrad_im2col",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_im2col::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // The data gradient's matmul has `N = C_in`, `M = batch * input
            // spatial` and `K = taps * C_out`; the same regime span as the
            // forward applies, so it carries the same forced tilings. A cached
            // key that does not fit any of them still falls back in `dgrad_unit`.
            .with(
                Tunable::new("dgrad_unit_narrow", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::NARROW),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_balanced", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::BALANCED),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_wide", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::WIDE),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_deep", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::DEEP),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_tall", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::TALL),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_sync_cmma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_sync(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Cmma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_sync_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_sync(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_async_cmma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_async(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Cmma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_async_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_async(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_tma_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_tma(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            );
        // Local patch (burn-test): more tilings of the matrix-unit kernel
        for (name, hint) in crate::kernel::conv::PLANE_TILING_VARIANTS {
            set = set.with(Tunable::new(name, move |(a, b, c, d)| {
                cubek::matmul::multi_level::routines::with_plane_tiling(hint, || {
                    dgrad_gemm_simple_sync(a, b, c, d, AcceleratedTileKind::Cmma)
                })
            }).group(&raced, |_| RACED_PRIORITY));
        }
        // Local patch (burn-test): the double-buffered implicit GEMM under the same tilings
        if crate::kernel::conv::double_buffer_enabled() {
            for (name, hint) in crate::kernel::conv::DOUBLE_BUFFER_VARIANTS {
                set = set.with(Tunable::new(name, move |(a, b, c, d)| {
                    cubek::matmul::multi_level::routines::with_plane_tiling(hint, || {
                        dgrad_gemm_double_buffer(a, b, c, d, AcceleratedTileKind::Cmma)
                    })
                }).group(&raced, |_| RACED_PRIORITY));
            }
        }
        // Local patch (burn-test): depthwise input gradient as a depthwise convolution with the flipped
        // filter, under the same tilings the forward is tuned over
        for (name, strategy) in [
            ("dgrad_depthwise_flip", cubek::convolution::DepthwiseStrategy::Routine),
            ("dgrad_depthwise_flip_8x4_lined", DEPTHWISE_8X4_LINED),
            ("dgrad_depthwise_flip_2x4_scalar", DEPTHWISE_2X4_SCALAR),
            ("dgrad_depthwise_flip_8x2_lined", DEPTHWISE_8X2_LINED),
            ("dgrad_depthwise_flip_4x2_scalar", DEPTHWISE_4X2_SCALAR),
        ] {
            set = set.with(Tunable::new(name, move |(a, b, c, d)| {
                dgrad_depthwise_flip::<N>(a, b, c, d, strategy)
            }).group(&raced, |_| RACED_PRIORITY));
        }
        set
    });

    TUNER.execute(
        &tune_id,
        &client,
        tunables,
        (out_grad, weights, input_shape, options),
    )
}

type DgradInputs<const N: usize> = (CubeTensor, CubeTensor, Shape, ConvOptions<N>);

/// Local patch (burn-test): the data gradient of an `out_grad` whose dtype differs from the weight's (fp8 training:
/// e5m2 gradient, e4m3 weight; the input gradient is f16), with its own tuner (the key holds only the gradient's
/// dtype): the implicit GEMM on the fp8 operands directly (e5m2 x e4m3 matrix units; stride 1) under the selector's
/// tiling and the plane tilings, and the usual candidates on f16 copies of both operands.
fn dgrad_autotune_mixed<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    input_shape: Shape,
    options: ConvOptions<N>,
) -> CubeTensor {
    let client = out_grad.client.clone();
    static TUNER: LocalTuner<CubeAutotuneKey, CubeTuneId> = local_tuner!("mixed");
    let tune_id = CubeTuneId::new(&out_grad.client, &out_grad.device);
    let tunables = TUNER.init(&tune_id, || {
        // both operands as f16 (no copy when they already are)
        fn halves(g: CubeTensor, w: CubeTensor) -> (CubeTensor, CubeTensor) {
            let f16 = burn_backend::DType::F16;
            let to = |t: CubeTensor| if t.dtype == f16 { t } else { crate::kernel::cast(t, f16) };
            (to(g), to(w))
        }
        let mut set = TunableSet::new(create_key::<N>, create_dgrad_input::<N>)
            .with(Tunable::new("mixed_simple_sync_cmma", |(g, w, shape, options): DgradInputs<N>| {
                dgrad_gemm_simple_sync(g, w, shape, options, AcceleratedTileKind::Cmma)
            }))
            .with(Tunable::new("mixed_f16_simple_sync_cmma", |(g, w, shape, options): DgradInputs<N>| {
                let (g, w) = halves(g, w);
                dgrad_gemm_simple_sync(g, w, shape, options, AcceleratedTileKind::Cmma)
            }))
            .with(Tunable::new("mixed_f16_stride_phases", |(g, w, shape, options): DgradInputs<N>| {
                let (g, w) = halves(g, w);
                dgrad_stride_phases::<N>(g, w, shape, options)
            }))
            .with(Tunable::new("mixed_f16_im2col_1x1", |(g, w, shape, options): DgradInputs<N>| {
                let (g, w) = halves(g, w);
                dgrad_im2col_1x1::<N>(g, w, shape, options)
            }))
            .with(Tunable::new("mixed_f16_im2col_gather", |(g, w, shape, options): DgradInputs<N>| {
                let (g, w) = halves(g, w);
                dgrad_im2col::<N>(g, w, shape, options)
            }))
            .with(Tunable::new("mixed_f16_fallback", |(g, w, shape, options): DgradInputs<N>| {
                let (g, w) = halves(g, w);
                conv_data_backward_fallback::<N>(g, w, shape, options)
            }));
        for (name, hint) in crate::kernel::conv::PLANE_TILING_VARIANTS {
            set = set.with(Tunable::new(name, move |(a, b, c, d)| {
                cubek::matmul::multi_level::routines::with_plane_tiling(hint, || {
                    dgrad_gemm_simple_sync(a, b, c, d, AcceleratedTileKind::Cmma)
                })
            }));
        }
        set
    });
    TUNER.execute(&tune_id, &client, tunables, (out_grad, weights, input_shape, options))
}

pub fn create_dgrad_input<const N: usize>(
    _key: &CubeAutotuneKey,
    (out_grad, weights, input_shape, options): &(CubeTensor, CubeTensor, Shape, ConvOptions<N>),
) -> (CubeTensor, CubeTensor, Shape, ConvOptions<N>) {
    (
        out_grad.clone(),
        weights.clone(),
        input_shape.clone(),
        options.clone(),
    )
}

fn create_key<const N: usize>(
    (out_grad, weights, input_shape, options): &(CubeTensor, CubeTensor, Shape, ConvOptions<N>),
) -> CubeAutotuneKey {
    let dtype = out_grad.dtype;
    let rank = out_grad.meta.num_dims();
    let dim_c = rank - 1;

    let batch_size = out_grad.meta.shape()[0];
    let in_channels = input_shape[dim_c];
    let out_channels = out_grad.meta.shape()[dim_c];

    let kernel_size = weights.meta.shape()[1..dim_c].to_vec();
    let in_shape = input_shape[1..dim_c]
        .iter()
        .map(|shape| Anchor::default().round(*shape))
        .collect();

    let ConvOptions {
        stride,
        padding,
        dilation,
        groups,
    } = options.clone();

    let lhs_stride_align = if out_grad.meta.strides()[dim_c] == 1 {
        stride_align(
            out_grad.meta.strides(),
            dtype_to_storage_type(out_grad.dtype),
        )
    } else {
        0
    };
    let lhs_shape_align = pow2_factor(out_channels).min(lhs_stride_align);
    let rhs_stride_align = if weights.meta.strides()[dim_c] == 1 {
        stride_align(weights.meta.strides(), dtype_to_storage_type(weights.dtype))
    } else {
        0
    };
    let rhs_shape_align = pow2_factor(in_channels).min(rhs_stride_align);

    CubeAutotuneKey::Conv(ConvAutotuneKey::new(
        kernel_size,
        stride.to_vec(),
        padding.to_vec(),
        dilation.to_vec(),
        groups,
        in_channels,
        out_channels,
        in_shape,
        batch_size,
        false,
        dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
    ))
}

/// Maximum factor relevant for strides. Currently set to 2^10 because that's 128-byte swizzle's
/// repeat number, so it's the largest align that can have performance impacts.
const MAX_STRIDE_FACTOR: u32 = 10;

/// Defines the non-contiguous stride alignment in terms of powers of two
fn stride_align(strides: &[usize], elem: ElemType) -> u8 {
    let max = MAX_STRIDE_FACTOR;
    let dim_c = strides.len() - 1;
    let factor = strides[..dim_c]
        .iter()
        .map(|it| (*it * elem.size_bits()) / 8)
        .map(|it| it.trailing_zeros())
        .min()
        .unwrap_or(max);
    factor.min(max) as u8
}

/// Defines the potential vectorization.
fn pow2_factor(axis: usize) -> u8 {
    axis.trailing_zeros().min(4) as u8
}
