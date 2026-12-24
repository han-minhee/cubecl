use cubecl_core::{
    frontend::polyfills::expand_dp4a_polyfill,
    ir::{Scope, amd::AmdDp4a, dialect::math::Dp4aOp, prelude::*},
};

use crate::{
    hip::hip_op_with_out,
    shared::{CompilationOptions, lowering::LowerOp},
    target::Hip,
};

hip_op_with_out!(Dp4aOp, |op, ctx| {
    let a = op.a(ctx).name(ctx);
    let b = op.b(ctx).name(ctx);
    let c = op.c(ctx).name(ctx);
    match ctx.aux_ty::<CompilationOptions>().amd_dp4a {
        Some(AmdDp4a::Sudot4) => format!(
            "__builtin_amdgcn_sudot4(true, static_cast<int32_t>({a}), true, static_cast<int32_t>({b}), {c}, false)"
        ),
        Some(AmdDp4a::Sdot4) => format!(
            "__builtin_amdgcn_sdot4(static_cast<int32_t>({a}), static_cast<int32_t>({b}), {c}, false)"
        ),
        None => unreachable!("LowerOp<Hip> lowers Dp4aOp when amd_dp4a is None"),
    }
});

#[op_interface_impl]
impl LowerOp<Hip> for Dp4aOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        ctx.aux_ty::<CompilationOptions>().amd_dp4a.is_none()
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        vec![expand_dp4a_polyfill(
            scope,
            self.a(ctx),
            self.b(ctx),
            self.c(ctx),
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        shared::{CppValue, operation::OpToCPP},
        target::{CtxTarget, Target},
    };
    use cubecl_core::ir::{ConstantValue, ElemType, IntKind};
    use pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp};

    fn emit_dp4a(amd_dp4a: AmdDp4a) -> String {
        let mut ctx = Context::new();
        ctx.set_target(Target::Hip);
        ctx.set_aux_ty(CompilationOptions {
            amd_dp4a: Some(amd_dp4a),
            ..Default::default()
        });
        let mut constant = |value| {
            let attr = ConstantValue::Int(value).as_attribute(&ctx, ElemType::Int(IntKind::I32));
            let attr = boxed_attr_cast(attr).unwrap();
            ConstantOp::new(&mut ctx, attr).get_result(&ctx)
        };
        let (a, b, c) = (constant(1), constant(2), constant(3));
        let names = [
            a.name(&ctx).to_string(),
            b.name(&ctx).to_string(),
            c.name(&ctx).to_string(),
        ];
        let op = Dp4aOp::new(&mut ctx, a, b, c);
        let cpp = OpToCPP::<Hip>::to_cpp(&op, &ctx);
        let expr = cpp.split_once(" = ").unwrap().1;
        expr.replace(&names[0], "a")
            .replace(&names[1], "b")
            .replace(&names[2], "c")
    }

    #[test]
    fn dp4a_emits_sudot4_on_rdna3_and_rdna4() {
        assert_eq!(
            emit_dp4a(AmdDp4a::Sudot4),
            "__builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);\n"
        );
    }

    #[test]
    fn dp4a_emits_sdot4_on_rdna2_and_cdna() {
        assert_eq!(
            emit_dp4a(AmdDp4a::Sdot4),
            "__builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);\n"
        );
    }

    #[test]
    fn dp4a_lowers_to_polyfill_only_when_unsupported() {
        let mut ctx = Context::new();
        ctx.set_target(Target::Hip);
        ctx.set_aux_ty(CompilationOptions {
            amd_dp4a: None,
            ..Default::default()
        });
        let mut constant = |value| {
            let attr = ConstantValue::Int(value).as_attribute(&ctx, ElemType::Int(IntKind::I32));
            let attr = boxed_attr_cast(attr).unwrap();
            ConstantOp::new(&mut ctx, attr).get_result(&ctx)
        };
        let (a, b, c) = (constant(1), constant(2), constant(3));
        let op = Dp4aOp::new(&mut ctx, a, b, c);
        assert!(LowerOp::<Hip>::should_lower(&op, &ctx));
        assert!(!LowerOp::<crate::target::Shared>::should_lower(&op, &ctx));

        ctx.set_aux_ty(CompilationOptions {
            amd_dp4a: Some(AmdDp4a::Sudot4),
            ..Default::default()
        });
        assert!(!LowerOp::<Hip>::should_lower(&op, &ctx));
    }
}
