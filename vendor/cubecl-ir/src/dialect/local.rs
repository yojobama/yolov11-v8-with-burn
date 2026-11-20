//! Local patch (burn-test): operations for Vulkan extensions CubeCL does not use upstream.
//!
//! - [`ReadDeviceClockOp`]: a device-scope timestamp (`VK_KHR_shader_clock`, SPIR-V `OpReadClockKHR`), for
//!   measuring where time goes inside a kernel. Reads 0 where the device has no device clock.
//! - [`DotMixAcc32Op`]: `acc + a·b` of two 2-component f16/bf16 vectors (or 4-component fp8 vectors) with an f32
//!   accumulator and result, in one instruction where `VK_VALVE_shader_mixed_float_dot_product` is available
//!   (`OpFDot2MixAcc32VALVE` / `OpFDot4MixAcc32VALVE`), otherwise as converts and fmas.
//!
//! The SPIR-V lowering (and the fallbacks) live in the local `cubecl-spirv` patch; other backends do not lower them.

use cubecl_macros_internal::cube_op;
use pliron::builtin::types::{IntegerType, Signedness};

use crate::{
    CanMaterialize, HasSideEffects, PropagatesUniformity, Pure,
    interfaces::uniformity::{UniformOpInterface, Uniformity},
    prelude::*,
};

#[cube_op(name = "local.read_device_clock")]
#[result_ty(fixed = IntegerType::get(ctx, 64, Signedness::Unsigned).into())]
#[op_traits(CanMaterialize, HasSideEffects)]
pub struct ReadDeviceClockOp {}

#[op_interface_impl]
impl UniformOpInterface for ReadDeviceClockOp {
    fn uniformity(&self, _ctx: &Context, _operands: &[Uniformity]) -> Uniformity {
        Uniformity::None
    }
}

#[cube_op(name = "local.dot_mix_acc32")]
#[result_ty(same_as = acc)]
#[op_traits(Pure, CanMaterialize, PropagatesUniformity)]
pub struct DotMixAcc32Op {
    pub a: Value,
    pub b: Value,
    pub acc: Value,
}
