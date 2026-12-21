use cubecl_ir::{
    ContextExt as _, NamedRewrite,
    dialect::{
        general::ReinterpretCastOp,
        math::{FAddOp, FMulOp, FNegOp, FSubOp, FmaOp},
    },
    interfaces::{MaybeSizedType, TypedExt as _},
    prelude::{Inserter as _, Rewriter as _, *},
    rewrite::MatchRewritePass,
    settings::FloatContraction,
    types::scalar::{Complex32Type, Complex64Type},
};
use pliron::r#type::type_cast;

/// Combine a product and the add or subtract that consumes it into a single FMA operation,
/// unless the kernel turned [float contraction](FloatContraction) off, and simplify exact,
/// bit-preserving chains (`fneg(fneg(x)) -> x` and chained non-pointer same-width
/// `reinterpret_cast`).
///
/// An add takes its left operand's product when both are lone products, else its right one,
/// so which product fuses depends on operand order.
pub type InstCombinePass = MatchRewritePass<InstCombine>;

#[derive(Default, Clone, Copy, NamedRewrite)]
pub struct InstCombine;

/// Which operand a subtraction leaves needing its sign flipped.
#[derive(Clone, Copy)]
enum Negate {
    /// `a * b + c`.
    Nothing,
    /// `a * b - c`.
    Addend,
    /// `c - a * b`, where flipping one factor flips the product.
    Factor,
}

/// The product `value` defines, if this is its only use.
///
/// Fusing one that feeds anything else would leave it computed twice.
fn lone_product(ctx: &Context, value: Value) -> Option<FMulOp> {
    let mul = value.defining_op()?.as_op::<FMulOp>(ctx)?;
    (mul.get_result(ctx).num_uses(ctx) == 1).then_some(mul)
}

/// The product, what is added to it, and what needs negating, for an `op` of the form
/// `a * b + c`, `a * b - c` or `c - a * b`, in either operand order.
fn as_fma(ctx: &Context, op: Ptr<Operation>) -> Option<(FMulOp, Value, Negate)> {
    let candidate = if let Some(add) = op.as_op::<FAddOp>(ctx) {
        let (lhs, rhs) = (add.lhs(ctx), add.rhs(ctx));
        lone_product(ctx, lhs)
            .map(|mul| (mul, rhs, Negate::Nothing))
            .or_else(|| lone_product(ctx, rhs).map(|mul| (mul, lhs, Negate::Nothing)))
    } else {
        let sub = op.as_op::<FSubOp>(ctx)?;
        let (lhs, rhs) = (sub.lhs(ctx), sub.rhs(ctx));
        lone_product(ctx, lhs)
            .map(|mul| (mul, rhs, Negate::Addend))
            .or_else(|| lone_product(ctx, rhs).map(|mul| (mul, lhs, Negate::Factor)))
    }?;

    // `fma` exists for real scalars and real vectors: the backends emit the
    // target's native call (or a vectorized one), and there is no complex
    // overload — a complex FMA does not compile. Test the *scalar* type, since a
    // complex vector's own type is a vector, not a complex scalar.
    let scalar = candidate.0.lhs(ctx).scalar_ty(ctx);
    let scalar = scalar.deref(ctx);
    (!scalar.is::<Complex32Type>() && !scalar.is::<Complex64Type>()).then_some(candidate)
}

fn exact_size_bits(ctx: &Context, value: Value) -> Option<usize> {
    let ty = value.get_type(ctx).deref(ctx);
    type_cast::<dyn MaybeSizedType>(&*ty)?.size_bits(ctx)
}

/// Returns `x` when `op` is `fneg(fneg(x))`, which is bit-preserving for IEEE floats.
fn as_double_fneg(ctx: &Context, op: Ptr<Operation>) -> Option<(FNegOp, Value)> {
    let outer = op.as_op::<FNegOp>(ctx)?;
    let inner = outer.input(ctx).defining_op()?.as_op::<FNegOp>(ctx)?;
    Some((inner, inner.input(ctx)))
}

/// Returns `(inner, source, out_ty)` for chained non-pointer same-bit-width reinterpret casts.
fn as_chained_reinterpret(
    ctx: &Context,
    op: Ptr<Operation>,
) -> Option<(ReinterpretCastOp, Value, TypeHandle)> {
    let outer = op.as_op::<ReinterpretCastOp>(ctx)?;
    let mid = outer.input(ctx);
    let inner = mid.defining_op()?.as_op::<ReinterpretCastOp>(ctx)?;
    let src = inner.input(ctx);
    let out_ty = outer.result_type(ctx);
    if src.is_ptr(ctx) || mid.is_ptr(ctx) || outer.get_result(ctx).is_ptr(ctx) {
        return None;
    }
    let src_bits = exact_size_bits(ctx, src)?;
    let mid_bits = exact_size_bits(ctx, mid)?;
    let out_bits = exact_size_bits(ctx, outer.get_result(ctx))?;
    if src_bits == mid_bits && mid_bits == out_bits {
        Some((inner, src, out_ty))
    } else {
        None
    }
}

impl MatchRewrite for InstCombine {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        as_double_fneg(ctx, op).is_some()
            || as_chained_reinterpret(ctx, op).is_some()
            || (ctx.float_contraction() == FloatContraction::Allowed && as_fma(ctx, op).is_some())
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        if let Some((inner, src)) = as_double_fneg(ctx, op) {
            rewriter.replace_operation_with_values(ctx, op, vec![src]);
            if inner.get_result(ctx).num_uses(ctx) == 0 {
                rewriter.erase_operation(ctx, inner.get_operation());
            }
            return Ok(());
        }

        if let Some((inner, src, out_ty)) = as_chained_reinterpret(ctx, op) {
            if out_ty == src.get_type(ctx) {
                rewriter.replace_operation_with_values(ctx, op, vec![src]);
            } else {
                let collapsed = ReinterpretCastOp::new(ctx, out_ty, src);
                rewriter.insert_op(ctx, &collapsed);
                rewriter.replace_operation(ctx, op, collapsed.get_operation());
            }
            if inner.get_result(ctx).num_uses(ctx) == 0 {
                rewriter.erase_operation(ctx, inner.get_operation());
            }
            return Ok(());
        }

        let Some((mul, addend, negate)) = as_fma(ctx, op) else {
            return Ok(());
        };
        let (mut a, b, mut c) = (mul.lhs(ctx), mul.rhs(ctx), addend);

        let flip = match negate {
            Negate::Nothing => None,
            Negate::Addend => Some(c),
            Negate::Factor => Some(a),
        };
        if let Some(value) = flip {
            let neg = FNegOp::new(ctx, value);
            rewriter.insert_op(ctx, &neg);
            match negate {
                Negate::Addend => c = neg.get_result(ctx),
                _ => a = neg.get_result(ctx),
            }
        }

        let fma = FmaOp::new(ctx, a, b, c);
        rewriter.insert_op(ctx, &fma);
        rewriter.replace_operation(ctx, op, fma.get_operation());
        rewriter.erase_operation(ctx, mul.get_operation());
        Ok(())
    }
}
