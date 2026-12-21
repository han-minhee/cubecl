use cubecl_ir::{
    AddressSpace, ContextExt as _,
    dialect::{branch::ReturnOp, general::ReinterpretCastOp, math::FNegOp},
    prelude::*,
    settings::FloatContraction,
    types::{
        PointerType,
        scalar::{Float16Type, Float32Type},
    },
};
use cubecl_opt::passes::inst_combine::InstCombinePass;
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        ops::FuncOp,
        types::{FunctionType, IntegerType, Signedness},
    },
    operation::verify_operation,
    pass::AnalysisManager,
    result::Result,
};

fn build_single_block_func(
    ctx: &mut Context,
    args: Vec<TypeHandle>,
    results: Vec<TypeHandle>,
) -> (FuncOp, Ptr<BasicBlock>) {
    let func_ty = FunctionType::get(ctx, args, results);
    let func = FuncOp::new(ctx, "f".try_into().unwrap(), func_ty);
    let entry = func.get_entry_block(ctx);
    (func, entry)
}

fn run_inst_combine(ctx: &mut Context, func: FuncOp) -> Result<String> {
    let op = func.get_operation();
    verify_operation(op, ctx)?;
    let mut analyses = AnalysisManager::default();
    InstCombinePass::default().run(op, ctx, &mut analyses)?;
    verify_operation(op, ctx)?;
    Ok(Operation::get_op_dyn(op, ctx).disp(ctx).to_string())
}

#[test]
fn collapses_double_fneg_without_float_contraction() -> Result<()> {
    let mut ctx = Context::new();
    ctx.set_aux_ty(FloatContraction::Off);
    let f32_ty: TypeHandle = Float32Type::get(&ctx).into();
    let (func, entry) = build_single_block_func(&mut ctx, vec![f32_ty], vec![f32_ty]);
    let x = entry.deref(&ctx).get_argument(0);

    let neg1 = FNegOp::new(&mut ctx, x);
    neg1.get_operation().insert_at_back(entry, &ctx);
    let v1 = neg1.get_result(&ctx);
    let neg2 = FNegOp::new(&mut ctx, v1);
    neg2.get_operation().insert_at_back(entry, &ctx);
    let v2 = neg2.get_result(&ctx);
    let ret = ReturnOp::new_with_value(&mut ctx, v2);
    ret.get_operation().insert_at_back(entry, &ctx);

    let after = run_inst_combine(&mut ctx, func)?;
    assert!(
        !after.contains("math.f_neg"),
        "expected double fneg removed:\n{after}"
    );
    Ok(())
}

#[test]
fn collapses_chained_same_width_reinterpret_casts() -> Result<()> {
    // u32 -> i32 -> f32 collapses to u32 -> f32.
    let mut ctx = Context::new();
    ctx.set_aux_ty(FloatContraction::Off);
    let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
    let i32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signed).into();
    let f32_ty: TypeHandle = Float32Type::get(&ctx).into();
    let (func, entry) = build_single_block_func(&mut ctx, vec![u32_ty], vec![f32_ty]);
    let x = entry.deref(&ctx).get_argument(0);

    let c1 = ReinterpretCastOp::new(&mut ctx, i32_ty, x);
    c1.get_operation().insert_at_back(entry, &ctx);
    let v1 = c1.get_result(&ctx);
    let c2 = ReinterpretCastOp::new(&mut ctx, f32_ty, v1);
    c2.get_operation().insert_at_back(entry, &ctx);
    let v2 = c2.get_result(&ctx);
    let ret = ReturnOp::new_with_value(&mut ctx, v2);
    ret.get_operation().insert_at_back(entry, &ctx);

    let after = run_inst_combine(&mut ctx, func)?;
    assert_eq!(
        after.matches("cube.reinterpret_cast").count(),
        1,
        "expected chained reinterpret collapsed to one op:\n{after}"
    );

    // f32 -> u32 -> f32 collapses to identity.
    let mut ctx2 = Context::new();
    ctx2.set_aux_ty(FloatContraction::Off);
    let u32_ty2: TypeHandle = IntegerType::get(&ctx2, 32, Signedness::Unsigned).into();
    let f32_ty2: TypeHandle = Float32Type::get(&ctx2).into();
    let (func2, entry2) = build_single_block_func(&mut ctx2, vec![f32_ty2], vec![f32_ty2]);
    let x2 = entry2.deref(&ctx2).get_argument(0);

    let d1 = ReinterpretCastOp::new(&mut ctx2, u32_ty2, x2);
    d1.get_operation().insert_at_back(entry2, &ctx2);
    let vd1 = d1.get_result(&ctx2);
    let d2 = ReinterpretCastOp::new(&mut ctx2, f32_ty2, vd1);
    d2.get_operation().insert_at_back(entry2, &ctx2);
    let vd2 = d2.get_result(&ctx2);
    let ret2 = ReturnOp::new_with_value(&mut ctx2, vd2);
    ret2.get_operation().insert_at_back(entry2, &ctx2);

    let after2 = run_inst_combine(&mut ctx2, func2)?;
    assert!(
        !after2.contains("cube.reinterpret_cast"),
        "expected round-trip reinterpret removed:\n{after2}"
    );
    Ok(())
}

#[test]
fn preserves_pointer_and_mismatched_width_reinterprets() -> Result<()> {
    // Pointer reinterpret casts must not be collapsed.
    let mut ctx = Context::new();
    let f32_ty: TypeHandle = Float32Type::get(&ctx).into();
    let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
    let ptr_f32: TypeHandle = PointerType::get(&ctx, f32_ty, AddressSpace::Global(0)).into();
    let ptr_u32: TypeHandle = PointerType::get(&ctx, u32_ty, AddressSpace::Global(0)).into();
    let (func, entry) = build_single_block_func(&mut ctx, vec![ptr_f32], vec![ptr_f32]);
    let p = entry.deref(&ctx).get_argument(0);

    let p1 = ReinterpretCastOp::new(&mut ctx, ptr_u32, p);
    p1.get_operation().insert_at_back(entry, &ctx);
    let vp1 = p1.get_result(&ctx);
    let p2 = ReinterpretCastOp::new(&mut ctx, ptr_f32, vp1);
    p2.get_operation().insert_at_back(entry, &ctx);
    let vp2 = p2.get_result(&ctx);
    let ret = ReturnOp::new_with_value(&mut ctx, vp2);
    ret.get_operation().insert_at_back(entry, &ctx);

    let after = run_inst_combine(&mut ctx, func)?;
    assert_eq!(
        after.matches("cube.reinterpret_cast").count(),
        2,
        "pointer reinterprets must remain untouched:\n{after}"
    );

    // Mismatched bit widths (f32 -> f16 -> u32) must not be collapsed.
    let mut ctx2 = Context::new();
    let f32_ty2: TypeHandle = Float32Type::get(&ctx2).into();
    let f16_ty2: TypeHandle = Float16Type::get(&ctx2).into();
    let u32_ty2: TypeHandle = IntegerType::get(&ctx2, 32, Signedness::Unsigned).into();
    let (func2, entry2) = build_single_block_func(&mut ctx2, vec![f32_ty2], vec![u32_ty2]);
    let x2 = entry2.deref(&ctx2).get_argument(0);

    let m1 = ReinterpretCastOp::new(&mut ctx2, f16_ty2, x2);
    m1.get_operation().insert_at_back(entry2, &ctx2);
    let vm1 = m1.get_result(&ctx2);
    let m2 = ReinterpretCastOp::new(&mut ctx2, u32_ty2, vm1);
    m2.get_operation().insert_at_back(entry2, &ctx2);
    let vm2 = m2.get_result(&ctx2);
    let ret2 = ReturnOp::new_with_value(&mut ctx2, vm2);
    ret2.get_operation().insert_at_back(entry2, &ctx2);

    let after2 = run_inst_combine(&mut ctx2, func2)?;
    assert_eq!(
        after2.matches("cube.reinterpret_cast").count(),
        2,
        "mismatched-width reinterprets must remain untouched:\n{after2}"
    );
    Ok(())
}
