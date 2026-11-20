//! Local patch (burn-test): lowering of `cubecl_ir::dialect::local` (device clock, mixed-precision dot product).
//!
//! Each op becomes its SPIR-V instruction when the device supports it (flags in `VulkanCompilationOptions`, set by
//! the local `cubecl-wgpu` patch), and plain code otherwise: the clock reads 0, the dot product converts to f32 and
//! adds the products.

use cubecl_core::{self as cubecl, WgpuCompilationOptions, prelude::*};
use cubecl_ir::{
    dialect::local,
    interfaces::TypedExt,
    prelude::*,
    types::scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type, Float16Type},
};
use pliron_spirv::ops;
use rspirv::spirv::Scope as SpirvScope;

use crate::{lower::LowerOp, ops::to_spirv_dialect::ToSpirvDialectOp, types::ty_to_spirv_dialect};

fn options(ctx: &Context) -> cubecl_core::VulkanCompilationOptions {
    ctx.aux_ty::<WgpuCompilationOptions>().vulkan
}

#[op_interface_impl]
impl LowerOp for local::ReadDeviceClockOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        !options(ctx).supports_device_clock
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        vec![clock_fallback::expand(scope).read_value(scope)]
    }
}

#[cube]
fn clock_fallback() -> u64 {
    0u64
}

#[op_interface_impl]
impl ToSpirvDialectOp for local::ReadDeviceClockOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let out_ty = ty_to_spirv_dialect(ctx, self.get_result(ctx).get_type(ctx));
        let new_op = ops::khr::ReadClockOp::new(ctx, out_ty, SpirvScope::Device);
        rewriter.append_op(ctx, &new_op);
        rewriter.replace_operation(ctx, op, new_op.get_operation());
        Ok(())
    }
}

/// Whether `op`'s inputs have a native instruction on this device: 2 × f16 or bf16, or 4 × fp8.
fn native_dot(ctx: &Context, op: &local::DotMixAcc32Op) -> bool {
    let opts = options(ctx);
    let a = op.a(ctx);
    let n = a.vector_size(ctx);
    let ty = a.scalar_ty(ctx).deref(ctx);
    match n {
        2 if ty.is::<Float16Type>() => opts.supports_mixed_dot_f16,
        2 if ty.is::<BFloat16Type>() => opts.supports_mixed_dot_bf16,
        4 if ty.is::<Float8E4M3Type>() || ty.is::<Float8E5M2Type>() => opts.supports_mixed_dot_fp8 && opts.supports_float8,
        _ => false,
    }
}

#[op_interface_impl]
impl LowerOp for local::DotMixAcc32Op {
    fn should_lower(&self, ctx: &Context) -> bool {
        !native_dot(ctx, self)
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        define_scalar!(T);
        define_size!(S);
        let (a, b, acc) = (self.a(scope.ctx()), self.b(scope.ctx()), self.acc(scope.ctx()));
        scope.register_value_type::<T, S>(a);
        vec![dot_mix_fallback::expand::<T, S>(scope, a.into(), b.into(), acc.into()).read_value(scope)]
    }
}

#[cube]
fn dot_mix_fallback<P: Scalar, N: Size>(a: Vector<P, N>, b: Vector<P, N>, acc: f32) -> f32 {
    let a = Vector::<f32, N>::cast_from(a);
    let b = Vector::<f32, N>::cast_from(b);
    let mut out = acc;
    #[unroll]
    for i in 0..a.vector_size() {
        out = fma(a.extract(i), b.extract(i), out);
    }
    out
}

#[op_interface_impl]
impl ToSpirvDialectOp for local::DotMixAcc32Op {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let uniformity = cubecl_opt::passes::uniformity::op_dyn_uniformity(ctx, op);
        let (a, b, acc) = (op.operand(ctx, 0), op.operand(ctx, 1), op.operand(ctx, 2));
        let out_ty = ty_to_spirv_dialect(ctx, self.get_result(ctx).get_type(ctx));
        let new_op = if self.a(ctx).vector_size(ctx) == 4 {
            let new_op = ops::valve::FDot4MixAcc32Op::new(ctx, out_ty, a, b, acc);
            rewriter.append_op(ctx, &new_op);
            new_op.get_operation()
        } else {
            let new_op = ops::valve::FDot2MixAcc32Op::new(ctx, out_ty, a, b, acc);
            rewriter.append_op(ctx, &new_op);
            new_op.get_operation()
        };
        crate::compiler::decorate_uniform(ctx, new_op, uniformity);
        rewriter.replace_operation(ctx, op, new_op);
        Ok(())
    }
}

/// `OpFDot2MixAcc32VALVE` lists one capability per input type (f16 or bf16): name the one its inputs need.
#[op_interface_impl]
impl crate::CustomCapabilitiesOp for ops::valve::FDot2MixAcc32Op {
    fn custom_capabilities(&self, ctx: &Context) -> Vec<rspirv::spirv::Capability> {
        use pliron_spirv::{spirv::FPEncoding, types::{FloatType, VectorType}};
        use rspirv::spirv::Capability;
        let op = self.get_operation();
        let ty = op.deref(ctx).get_operand(0).get_type(ctx);
        let ty = ty.deref(ctx);
        let elem = ty.downcast_ref::<VectorType>().map(|v| v.element_type);
        let bf16 = elem.is_some_and(|e| {
            e.deref(ctx).downcast_ref::<FloatType>().is_some_and(|f| f.encoding == Some(FPEncoding::BFloat16KHR))
        });
        vec![if bf16 { Capability::DotProductBFloat16AccVALVE } else { Capability::DotProductFloat16AccFloat32VALVE }]
    }
}
