// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::backend::cubecl::dtype_to_storage_type;
use burn_cubecl::{kernel::into_contiguous, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn::backend::TensorMetadata;
use burn_cubecl::cubecl;
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

#[cube(launch_unchecked, address_type = "dynamic")]
fn scale_shift_silu_kernel<F: Float>(
    x: LinearView<'_, F>,
    scale: LinearView<'_, F>,
    shift: LinearView<'_, F>,
    mut output: LinearViewMut<'_, F>,
    hw: u32,
    channels: u32,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }
    let c = ((ABSOLUTE_POS as u32 / hw) % channels) as usize;
    let z = x.read(ABSOLUTE_POS) * scale.read(c) + shift.read(c);
    output.write(ABSOLUTE_POS, z / (F::new(1.0) + F::exp(-z)));
}

pub(crate) fn scale_shift_silu(x: CubeTensor, scale: CubeTensor, shift: CubeTensor) -> CubeTensor {
    let x = into_contiguous(x);
    let scale = into_contiguous(scale);
    let shift = into_contiguous(shift);
    let shape = x.shape();
    assert_eq!(shape.num_dims(), 4, "scale_shift_silu expects NCHW input");
    let (channels, hw) = (shape[1] as u32, (shape[2] * shape[3]) as u32);
    let output = empty_device_dtype(x.client.clone(), x.device.clone(), shape.clone(), x.dtype);

    let n = shape.num_elements();
    let cube_dim = CubeDim::new(&x.client, n);
    let cube_count = calculate_cube_count_elemwise(&x.client, n, cube_dim);
    let dtype = x.dtype;
    let address = [x.required_address_type(), output.required_address_type()].into_iter().max().unwrap_or_default();
    unsafe {
        scale_shift_silu_kernel::launch_unchecked(
            &output.client,
            cube_count,
            cube_dim,
            address,
            x.into_linear_view(),
            scale.into_linear_view(),
            shift.into_linear_view(),
            output.clone().into_linear_view(),
            hw,
            channels,
            dtype_to_storage_type(dtype),
        );
    }
    output
}
