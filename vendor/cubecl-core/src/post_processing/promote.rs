//! Local patch (burn-test): arithmetic on `bf16` / `e4m3` / `e5m2` computed in `f32`.
//!
//! SPIR-V has no arithmetic on these types (`SPV_KHR_bfloat16` and `VK_EXT_shader_float8` give conversion, storage,
//! dot products and cooperative matrices only), so a kernel that adds two bf16 values, or takes the max of two fp8
//! values, cannot be emitted. [`PromoteMinifloat`] rewrites every pure, memory-free operation that reads or produces
//! such a value (scalar or vector) as: convert the operands to `f32`, run the same operation on `f32`, convert the
//! results back. Loads, stores, copies, casts, bit reinterpretations, constants, cooperative-matrix operations and
//! anything with a side effect are left alone, so storage stays in the narrow type and only the arithmetic is wide.
//!
//! Rounding: each operation rounds once, to the narrow type, as a native implementation would (the f32 result of one
//! operation on two narrow inputs is exact or correctly rounded before the final conversion, apart from functions
//! like `exp` whose f32 result is itself approximate).

use alloc::vec::Vec;
use cubecl_ir::{
    NamedRewrite, Scope,
    dialect::{
        general::{CastOp, CopyOp, ReinterpretCastOp, SelectOp},
        local::DotMixAcc32Op,
    },
    interfaces::{MaterializableOp, side_effects::MemoryEffectsOp},
    prelude::*,
    types::{
        VectorType,
        scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type, Float32Type},
    },
};
use pliron::{opts::dce::SideEffects, r#type::TypeHandle};

use crate::frontend::{cast_value, reinterpret_value};
use pliron::builtin::types::{IntegerType, Signedness};
use crate::{self as cubecl, prelude::*};

pub type PromoteMinifloatPass = MatchRewritePass<PromoteMinifloat>;

#[derive(new, Clone, Copy, Debug, Default, NamedRewrite)]
pub struct PromoteMinifloat;

/// `ty` (a scalar or a vector of one) with its element `bf16`/`e4m3`/`e5m2` replaced by `f32`, or `None` when `ty`
/// is not such a scalar or vector (pointers, matrices, arrays and every other type are not promoted).
fn promoted(ctx: &Context, ty: TypeHandle) -> Option<TypeHandle> {
    let is_minifloat = |t: TypeHandle| {
        let t = t.deref(ctx);
        t.is::<BFloat16Type>() || t.is::<Float8E4M3Type>() || t.is::<Float8E5M2Type>()
    };
    if is_minifloat(ty) {
        return Some(Float32Type::get(ctx).into());
    }
    let vector = ty.deref(ctx).downcast_ref::<VectorType>().copied()?;
    is_minifloat(vector.inner).then(|| VectorType::get(ctx, Float32Type::get(ctx).into(), vector.vectorization).into())
}

/// `ty` (a minifloat scalar or a vector of one) as the unsigned integer of the same width: a select only moves bits,
/// so it runs on those (exact and free) instead of round-tripping through f32, which on fp8 is a widening, the select
/// and a saturating narrowing per element (the im2col readers' padding select in fp8 GEMMs cost 20-30 %).
fn same_width_uint(ctx: &Context, ty: TypeHandle) -> Option<TypeHandle> {
    let uint = |t: TypeHandle| -> Option<TypeHandle> {
        let d = t.deref(ctx);
        let bits = if d.is::<BFloat16Type>() {
            16
        } else if d.is::<Float8E4M3Type>() || d.is::<Float8E5M2Type>() {
            8
        } else {
            return None;
        };
        drop(d);
        Some(IntegerType::get(ctx, bits, Signedness::Unsigned).into())
    };
    if let Some(u) = uint(ty) {
        return Some(u);
    }
    let vector = ty.deref(ctx).downcast_ref::<VectorType>().copied()?;
    uint(vector.inner).map(|u| VectorType::get(ctx, u, vector.vectorization).into())
}

impl MatchRewrite for PromoteMinifloat {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        if op.is_op::<CastOp>(ctx)
            || op.is_op::<ReinterpretCastOp>(ctx)
            || op.is_op::<CopyOp>(ctx)
            || op.is_op::<DotMixAcc32Op>(ctx)
        {
            return false;
        }
        let o = op.deref(ctx);
        // something to promote, and only operands that are values (constants have none and stay narrow)
        let touches = o.operands().any(|v| promoted(ctx, v.get_type(ctx)).is_some())
            || (o.get_num_operands() > 0 && o.results().any(|v| promoted(ctx, v.get_type(ctx)).is_some()));
        if !touches || o.num_regions() > 0 {
            return false;
        }
        let dyn_op = op.dyn_op(ctx);
        let pure = op_cast::<dyn SideEffects>(&*dyn_op).is_some_and(|s| !s.has_side_effects(ctx));
        let no_memory = op_cast::<dyn MemoryEffectsOp>(&*dyn_op).is_some_and(|m| m.memory_effects(ctx).is_empty());
        let materializable = op_cast::<dyn MaterializableOp>(&*dyn_op).is_some();
        pure && no_memory && materializable
    }

    fn rewrite(&mut self, ctx: &mut Context, rewriter: &mut MatchRewriter, op: Ptr<Operation>) -> Result<()> {
        // a select moves bits: on the same-width integers, reinterpreted (see `same_width_uint`)
        let bits_only = op.is_op::<SelectOp>(ctx);
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let widen = |ty: TypeHandle| if bits_only { same_width_uint(scope.ctx(), ty) } else { promoted(scope.ctx(), ty) };
        let operands: Vec<Value> = op.deref(scope.ctx()).operands().collect();
        let operands: Vec<Value> = operands
            .into_iter()
            .map(|v| match widen(v.get_type(scope.ctx())) {
                Some(wide) if bits_only => reinterpret_value(&scope, v, wide),
                Some(wide) => cast_value(&scope, v, wide),
                None => v,
            })
            .collect();
        let narrow_results: Vec<TypeHandle> = op.deref(scope.ctx()).results().map(|r| r.get_type(scope.ctx())).collect();
        let wide_results: Vec<TypeHandle> = narrow_results.iter().map(|&t| widen(t).unwrap_or(t)).collect();
        let attributes = op.deref(scope.ctx()).attributes.clone();
        let new_op = {
            let ctx = scope.ctx_mut();
            let dyn_op = op.dyn_op(ctx);
            let materializable = op_cast::<dyn MaterializableOp>(&*dyn_op).expect("matched as materializable");
            materializable.materialize(ctx, wide_results.clone(), operands, attributes)
        };
        // through the scope's inserter, so it lands after the operand casts and before the result casts
        {
            let op_box = new_op.dyn_op(scope.ctx());
            scope.register(&*op_box);
        }
        let results: Vec<Value> = (0..narrow_results.len())
            .map(|i| {
                let value = new_op.deref(scope.ctx()).get_result(i);
                if wide_results[i] == narrow_results[i] {
                    value
                } else if bits_only {
                    reinterpret_value(&scope, value, narrow_results[i])
                } else {
                    cast_value(&scope, value, narrow_results[i])
                }
            })
            .collect();
        rewriter.replace_operation_with_values(ctx, op, results);
        Ok(())
    }
}

pub type RoundBf16CastPass = MatchRewritePass<RoundBf16Cast>;

/// Local patch (burn-test): `f32 -> bf16` conversion rounded to nearest even in integer code.
///
/// RADV (Mesa 26.2, RDNA4) converts `f32` to `bf16` by truncation (`OpFConvert` carries no rounding mode here), so
/// every bf16 result was rounded toward zero: `40.6055` became `40.5`, and a chain of operations drifted down. This
/// rewrites the conversion as the usual bit trick (add `0x7FFF` plus the lowest kept bit, keep the top half), which
/// is exact round-to-nearest-even for every finite value and overflows to infinity like a correct conversion; NaN
/// stays NaN (quiet). Correct on drivers that already round, too.
#[derive(new, Clone, Copy, Debug, Default, NamedRewrite)]
pub struct RoundBf16Cast;

impl MatchRewrite for RoundBf16Cast {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        if !op.is_op::<CastOp>(ctx) {
            return false;
        }
        let scalar = |t: TypeHandle| match t.deref(ctx).downcast_ref::<VectorType>() {
            Some(v) => v.inner,
            None => t,
        };
        let from = scalar(op.deref(ctx).get_operand(0).get_type(ctx));
        let to = scalar(op.deref(ctx).get_result(0).get_type(ctx));
        from.deref(ctx).is::<Float32Type>() && to.deref(ctx).is::<BFloat16Type>()
    }

    fn rewrite(&mut self, ctx: &mut Context, rewriter: &mut MatchRewriter, op: Ptr<Operation>) -> Result<()> {
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let input = op.deref(scope.ctx()).get_operand(0);
        let result_ty = op.deref(scope.ctx()).get_result(0).get_type(scope.ctx());
        let lanes = match input.get_type(scope.ctx()).deref(scope.ctx()).downcast_ref::<VectorType>() {
            Some(v) => v.vectorization,
            None => 1,
        };
        scope.register_size::<RN>(lanes);
        let bits = round_f32_to_bf16_bits::expand::<RN>(&scope, input.into()).read_value(&scope);
        let value = crate::frontend::reinterpret_value(&scope, bits, result_ty);
        rewriter.replace_operation_with_values(ctx, op, alloc::vec![value]);
        Ok(())
    }
}

define_size!(RN);

#[cube]
fn round_f32_to_bf16_bits<N: Size>(value: Vector<f32, N>) -> Vector<u16, N> {
    let bits = Vector::<u32, N>::reinterpret(value);
    let lsb = (bits >> Vector::new(16u32)) & Vector::new(1u32);
    let rounded = (bits + Vector::new(0x7FFFu32) + lsb) >> Vector::new(16u32);
    let nan = (bits >> Vector::new(16u32)) | Vector::new(0x40u32);
    let out = select_many(value.not_equal(&value), nan, rounded);
    Vector::<u16, N>::cast_from(out)
}
