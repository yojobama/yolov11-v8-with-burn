//! Local patch (burn-test): device clock and mixed-precision dot product (see `cubecl_ir::dialect::local`).

use super::Vector;
use crate::prelude::*;
use crate::{
    ir::{Scope, dialect::local::*},
    unexpanded,
};

/// A device-scope timestamp in GPU clock ticks (`VK_KHR_shader_clock`). Ticks are only comparable within one
/// device; 0 where the device has no device clock. Not reordered across other side effects.
pub fn read_device_clock() -> u64 {
    unexpanded!()
}

/// Module containing the expand function for [`read_device_clock()`].
pub mod read_device_clock {
    use super::*;

    /// Expand method of [`read_device_clock()`].
    pub fn expand(scope: &Scope) -> NativeExpand<u64> {
        let op = ReadDeviceClockOp::new(scope.ctx_mut());
        scope.register_with_result(&op).into()
    }
}

/// `acc + a[0]*b[0] + a[1]*b[1] (+ a[2]*b[2] + a[3]*b[3])`, products and sum in f32: two f16/bf16 components or
/// four fp8 components. One instruction where `VK_VALVE_shader_mixed_float_dot_product` is supported (the order and
/// rounding of the sum are then the hardware's), converts and fmas otherwise.
#[allow(unused_variables)]
pub fn dot_mix_acc32<P: Scalar, N: Size>(a: Vector<P, N>, b: Vector<P, N>, acc: f32) -> f32 {
    unexpanded!()
}

/// Module containing the expand function for [`dot_mix_acc32()`].
pub mod dot_mix_acc32 {
    use super::*;

    /// Expand method of [`dot_mix_acc32()`].
    pub fn expand<P: Scalar, N: Size>(
        scope: &Scope,
        a: NativeExpand<Vector<P, N>>,
        b: NativeExpand<Vector<P, N>>,
        acc: NativeExpand<f32>,
    ) -> NativeExpand<f32> {
        let (a, b, acc) = (a.read_value(scope), b.read_value(scope), acc.read_value(scope));
        let op = DotMixAcc32Op::new(scope.ctx_mut(), a, b, acc);
        scope.register_with_result(&op).into()
    }
}
