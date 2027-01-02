//! The dot product of four packed bytes, lowered to native intrinsics on targets that have them.

use crate::{prelude::*, shared::to_llvm::lower_by_target};
use cubecl_core::ir::dialect::math::Dp4aOp;

lower_by_target!(
    Dp4aOp,
    [
        "nvptx" Nvptx => nvptx,
        "amdgpu" AmdGpu => amdgpu,
    ],
    |_: &Dp4aOp, _: &mut Context, _: &mut DialectConversionRewriter, _| -> Result<()> {
        unreachable!("the polyfill should lower a packed dot product on every other target")
    }
);

#[cfg(feature = "nvptx")]
fn nvptx(
    op: &Dp4aOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    _info: &OperandsInfo,
) -> Result<()> {
    let word = i32_ty(ctx);
    let operands = vec![op.a(ctx), op.b(ctx), op.c(ctx)];
    let sum = call_intrinsic(ctx, rw, "llvm.nvvm.idp4a.s.s", word, operands);
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![sum]);
    Ok(())
}

#[cfg(feature = "amdgpu")]
fn amdgpu(
    op: &Dp4aOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    _info: &OperandsInfo,
) -> Result<()> {
    use crate::shared::to_llvm::vector::{extract_lane, insert_vector_construct};
    let (a, b, c) = (op.a(ctx), op.b(ctx), op.c(ctx));
    let ty = cube_type_to_llvm(ctx, op.result_type(ctx));
    let lanes = ty
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .map(|vector| vector.num_elements() as usize);
    let clamp = insert_bool_const(ctx, rw, false);
    let word = i32_ty(ctx);
    let result = match lanes {
        None => call_intrinsic(ctx, rw, "llvm.amdgcn.sdot4", word, vec![a, b, c, clamp]),
        Some(lanes) => {
            let vals = (0..lanes)
                .map(|lane| {
                    let al = extract_lane(ctx, rw, a, lane);
                    let bl = extract_lane(ctx, rw, b, lane);
                    let cl = extract_lane(ctx, rw, c, lane);
                    call_intrinsic(ctx, rw, "llvm.amdgcn.sdot4", word, vec![al, bl, cl, clamp])
                })
                .collect();
            insert_vector_construct(ctx, rw, ty, vals)
        }
    };
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![result]);
    Ok(())
}
