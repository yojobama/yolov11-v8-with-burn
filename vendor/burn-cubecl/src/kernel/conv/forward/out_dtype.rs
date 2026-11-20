//! Local patch (burn-test): implicit-GEMM forward convolution whose output dtype is the caller's, for fp8
//! activations: e4m3 input and weight (read from memory as one byte, multiplied on the e4m3 matrix units, f32
//! accumulation) with an f16 output, since the pre-BatchNorm value is not normalised and does not fit unscaled fp8.
//! Burn's convolution always outputs the input dtype, so this has its own autotune set: the matrix-unit kernel
//! under the selector's tiling and the [`PLANE_TILING_VARIANTS`](crate::kernel::conv::PLANE_TILING_VARIANTS).

use burn_backend::{DType, ops::ConvOptions};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::conv::calculate_conv_output_sizes;
use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        components::ConvSetupError, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

use crate::{
    CubeAutotuneKey, CubeTuneId,
    ops::{numeric::empty_device_dtype, permute_nchw_to_nhwc, permute_nhwc_to_nchw},
    tensor::CubeTensor,
};

fn launch_out<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    options: ConvOptions<N>,
    out_dtype: DType,
) -> Result<CubeTensor, ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    let rank = input.meta.shape().num_dims();
    let dim_c = rank - 1;
    let mut out_shape = calculate_conv_output_sizes(
        &weight.meta.shape()[1..dim_c],
        &options.stride,
        &options.padding,
        &options.dilation,
        &input.meta.shape()[1..dim_c],
    );
    out_shape.insert(0, input.meta.shape()[0]);
    out_shape.push(weight.meta.shape()[0]);
    let out = empty_device_dtype(input.client.clone(), input.device.clone(), out_shape.into(), out_dtype);
    let (lhs, rhs) = (dtype_to_storage_type(input.dtype), dtype_to_storage_type(weight.dtype));
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs, rhs, out: dtype_to_storage_type(out_dtype) });
    let client = input.client.clone();
    launch_ref::<N>(
        &Strategy::Inferred { algorithm: ConvAlgorithm::SimpleSyncCyclic, tile_kind: AcceleratedTileKind::Cmma },
        &client,
        ConvolutionInputs::Forward {
            input: InputBinding::new(input.binding(), lhs),
            weight: InputBinding::new(weight.binding(), rhs),
            bias: None,
            out: out.clone().binding(),
        },
        ConvolutionArgs { stride: options.stride, padding: options.padding_begin(), dilation: options.dilation },
        dtypes,
    )?;
    Ok(out)
}

/// The forward convolution of NCHW `input` (a view of an NHWC buffer, as convolutions return them) and `weight`,
/// with an `out_dtype` output (NCHW view of an NHWC buffer). Input and weight must have the same dtype; groups 1.
pub fn conv_forward_out_dtype<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    options: ConvOptions<N>,
    out_dtype: DType,
) -> CubeTensor {
    let input = permute_nchw_to_nhwc(input);
    let weight = permute_nchw_to_nhwc(weight);
    let client = input.client.clone();
    static TUNER: LocalTuner<CubeAutotuneKey, CubeTuneId> = local_tuner!();
    let tune_id = CubeTuneId::new(&input.client, &input.device);
    let tunables = TUNER.init(&tune_id, || {
        let mut set = TunableSet::new(create_key::<N>, create_input::<N>).with(Tunable::new(
            "out_dtype_simple_sync_cmma",
            |(input, weight, options, out_dtype)| launch_out::<N>(input, weight, options, out_dtype),
        ));
        for (name, hint) in crate::kernel::conv::PLANE_TILING_VARIANTS {
            set = set.with(Tunable::new(name, move |(input, weight, options, out_dtype)| {
                cubek::matmul::multi_level::routines::with_plane_tiling(hint, || {
                    launch_out::<N>(input, weight, options, out_dtype)
                })
            }));
        }
        set
    });
    let out = TUNER.execute(&tune_id, &client, tunables, (input, weight, options, out_dtype));
    permute_nhwc_to_nchw(out)
}

type Inputs<const N: usize> = (CubeTensor, CubeTensor, ConvOptions<N>, DType);

fn create_input<const N: usize>(_key: &CubeAutotuneKey, (i, w, o, d): &Inputs<N>) -> Inputs<N> {
    (i.clone(), w.clone(), o.clone(), *d)
}

fn create_key<const N: usize>((input, weight, options, _out): &Inputs<N>) -> CubeAutotuneKey {
    super::tune::conv_key::<N>(input, weight, false, options)
}
