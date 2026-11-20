use crate::{ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        components::ConvSetupError, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

/// Perform a 2D convolution using the implicit GEMM (im2col) algorithm, using cubecl tiling matmul
/// components. Uses [`CmmaLargeMAlgorithm`] for the stage size
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
pub fn conv_gemm_simple_sync<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<CubeTensor, ConvSetupError> {
    let algorithm = match tile_kind {
        AcceleratedTileKind::Cmma => ConvAlgorithm::SimpleSyncCyclic,
        AcceleratedTileKind::Mma => ConvAlgorithm::SimpleSyncStrided,
    };
    launch_convolution_forward::<N>(
        &Strategy::Inferred {
            algorithm,
            tile_kind,
        },
        input,
        weight,
        bias,
        options,
    )
}

pub fn conv_gemm_double_buffer<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<CubeTensor, ConvSetupError> {
    // Local patch (burn-test): the double-buffered implicit GEMM of the local cubek-convolution patch (the next
    // half-stage is loaded while the current one is multiplied).
    let algorithm = ConvAlgorithm::DoubleBufferCyclic;
    launch_convolution_forward::<N>(
        &Strategy::Inferred {
            algorithm,
            tile_kind,
        },
        input,
        weight,
        bias,
        options,
    )
}

pub fn conv_gemm_simple_async<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<CubeTensor, ConvSetupError> {
    let algorithm = match tile_kind {
        AcceleratedTileKind::Cmma => ConvAlgorithm::SimpleAsyncCyclic,
        AcceleratedTileKind::Mma => ConvAlgorithm::SimpleAsyncStrided,
    };
    launch_convolution_forward::<N>(
        &Strategy::Inferred {
            algorithm,
            tile_kind,
        },
        input,
        weight,
        bias,
        options,
    )
}

/// Perform a 2D convolution using the implicit GEMM (im2col) algorithm, using cubecl tiling matmul
/// components. Uses [`CmmaLargeMAlgorithm`] for the stage size
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
pub fn conv_gemm_simple_tma<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<CubeTensor, ConvSetupError> {
    launch_convolution_forward::<N>(
        &Strategy::Inferred {
            algorithm: ConvAlgorithm::SimpleAsyncTma,
            tile_kind,
        },
        input,
        weight,
        bias,
        options,
    )
}

/// Perform a 2D convolution using the implicit GEMM (im2col) algorithm, using cubecl tiling matmul
/// components, using the specified algorithm.
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
pub fn launch_convolution_forward<const N: usize>(
    strategy: &Strategy,
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }

    let out_dtype = input.dtype;
    let rank = input.meta.shape().num_dims();
    let batch_size = input.meta.shape()[0];
    let dim_c = rank - 1;
    let shape = &input.meta.shape()[1..dim_c];

    let out_channels = weight.meta.shape()[0];
    let weight_shape = &weight.meta.shape()[1..dim_c];

    let mut out_shape = calculate_conv_output_sizes(
        weight_shape,
        &options.stride,
        &options.padding,
        &options.dilation,
        shape,
    );

    out_shape.insert(0, batch_size);
    out_shape.push(out_channels);

    let out = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        out_shape.into(),
        out_dtype,
    );

    let bias = bias.map(|bias| {
        let dtype = bias.dtype;
        InputBinding::Normal(bias.binding(), dtype_to_storage_type(dtype))
    });

    let client = input.client.clone();
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(input.dtype),
        rhs: dtype_to_storage_type(weight.dtype),
        out: dtype_to_storage_type(out_dtype),
    });
    let input_dtype = input.dtype;
    let weight_dtype = weight.dtype;
    let input = InputBinding::new(input.binding(), dtype_to_storage_type(input_dtype));
    let weight = InputBinding::new(weight.binding(), dtype_to_storage_type(weight_dtype));

    launch_ref::<N>(
        strategy,
        &client,
        ConvolutionInputs::Forward {
            input,
            weight,
            bias,
            out: out.clone().binding(),
        },
        ConvolutionArgs {
            stride: options.stride,
            padding: options.padding_begin(),
            dilation: options.dilation,
        },
        dtypes,
    )?;

    Ok(out)
}

/// Local patch (burn-test), fp8 experiment: an implicit-GEMM forward convolution on NHWC `input` and `weight`
/// (`[c_out, k.., c_in]`) whose matrix inputs are either their own dtype (`fp8 = false`) or **e4m3 bytes** held in
/// `U8` tensors (`fp8 = true`: read as e4m3 from memory, multiplied on the e4m3 matrix units, f32 accumulation;
/// scales are the caller's). The output is `out_dtype`. `double_buffer` picks the double-buffered routine over the
/// single-stage one. For measuring what fp8 storage buys before building it into a model.
pub fn conv_forward_probe<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    options: ConvOptions<N>,
    out_dtype: burn_backend::DType,
    fp8: bool,
    double_buffer: bool,
) -> Result<CubeTensor, ConvSetupError> {
    use cubecl::ir::{ElemType, FloatKind};
    let rank = input.meta.shape().num_dims();
    let batch_size = input.meta.shape()[0];
    let dim_c = rank - 1;
    let shape = &input.meta.shape()[1..dim_c];
    let out_channels = weight.meta.shape()[0];
    let weight_shape = &weight.meta.shape()[1..dim_c];
    let mut out_shape =
        calculate_conv_output_sizes(weight_shape, &options.stride, &options.padding, &options.dilation, shape);
    out_shape.insert(0, batch_size);
    out_shape.push(out_channels);
    let out = empty_device_dtype(input.client.clone(), input.device.clone(), out_shape.into(), out_dtype);
    let elem = |t: &CubeTensor| if fp8 { ElemType::Float(FloatKind::E4M3) } else { dtype_to_storage_type(t.dtype) };
    let (lhs, rhs) = (elem(&input), elem(&weight));
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs, rhs, out: dtype_to_storage_type(out_dtype) });
    let client = input.client.clone();
    let algorithm = if double_buffer { ConvAlgorithm::DoubleBufferCyclic } else { ConvAlgorithm::SimpleSyncCyclic };
    launch_ref::<N>(
        &Strategy::Inferred { algorithm, tile_kind: AcceleratedTileKind::Cmma },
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
