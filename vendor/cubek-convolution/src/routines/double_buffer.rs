//! Local patch (burn-test): double-buffered implicit-GEMM convolution.
//!
//! The single-stage `SimpleConv` routines load a whole k-stage into shared memory, synchronise, then run the MMA:
//! loading and computing never overlap (device-clock profile, burn-test README round 22: ~half of each loop is
//! loading). This routine uses cubek-matmul's cyclic double-buffered global matmul instead: each stage is split in
//! two halves along k, and the next half is loaded while the current one is multiplied. The bias is loaded with the
//! convolution's own bias loader, as in `SimpleConv`.

use cubecl::{client::Client, ir::ElemType, prelude::TensorBinding, server::LaunchError};
use cubek_matmul::multi_level::{
    args::TensorArgs,
    definition::BatchMatmulBlueprint,
    routines::batch::double_buffering::{CyclicDoubleBufferingAlgorithm, DoubleBufferingArgs},
};

use crate::{
    components::{
        ConvolutionOperation,
        global::{args::RuntimeArgs, read::strategy::sync_bias::SyncBiasLoading},
    },
    routines::{Routine, contiguous_pitched_layout},
};

/// Double-buffered cmma/mma convolution with cyclic readers.
pub struct DoubleBufferCyclicConv;

impl Routine for DoubleBufferCyclicConv {
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = DoubleBufferingArgs;
    type MatmulRoutine = CyclicDoubleBufferingAlgorithm<SyncBiasLoading>;
    type Args = TensorArgs<RuntimeArgs>;

    fn correct_layout(
        client: &Client,
        handle: TensorBinding,
        dtype: ElemType,
        _operation: ConvolutionOperation,
    ) -> Result<TensorBinding, LaunchError> {
        contiguous_pitched_layout(client, handle, dtype)
    }
}
