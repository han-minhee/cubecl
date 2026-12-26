use cubecl_ir::{dialect::ssa_matrix, interfaces::TypedExt, prelude::*, types::MatrixLayout};
use pliron::{
    builtin::{attributes::IntegerAttr, ops::ConstantOp, types::IntegerType},
    utils::apint::{APInt, bw},
};
use pliron_spirv::{
    ops::{
        CompositeConstructOp, ShiftRightLogicalOp,
        ext::{CooperativeMatrixConvertUseOp, CooperativeMatrixPerElementOpOp},
        khr::{CooperativeMatrixLoadOp, CooperativeMatrixMulAddOp, CooperativeMatrixStoreOp},
    },
    types::{PointerType, khr::CooperativeMatrixType},
};
use rspirv::spirv::{
    CooperativeMatrixLayout, CooperativeMatrixOperands, CooperativeMatrixUse, MemoryAccess,
};

use crate::{
    ops::{convert::cast, to_spirv_dialect::ToSpirvDialectOp},
    types::ty_to_spirv_dialect,
};

fn layout_to_spirv(layout: MatrixLayout) -> CooperativeMatrixLayout {
    match layout {
        MatrixLayout::ColMajor => CooperativeMatrixLayout::ColumnMajorKHR,
        MatrixLayout::RowMajor => CooperativeMatrixLayout::RowMajorKHR,
        MatrixLayout::Undefined => CooperativeMatrixLayout::RowMajorKHR,
    }
}

fn adjust_stride(
    ctx: &mut Context,
    rewriter: &mut impl Rewriter,
    stride: Value,
    value_ptr: impl Typed,
) -> Value {
    let vector_size = unwrap_ptr(value_ptr, ctx).vector_size(ctx);
    if vector_size > 1 {
        let ref_ty = TypedHandle::<IntegerType>::from_handle(stride.get_type(ctx), ctx).unwrap();
        let width = bw(ref_ty.deref(ctx).width() as usize);
        let shift = IntegerAttr::new(ref_ty, APInt::from_u32(vector_size.trailing_zeros(), width));
        let shift = ConstantOp::new(ctx, Box::new(shift));
        let shift = rewriter.append_op_with_result(ctx, &shift);
        let shift_op = ShiftRightLogicalOp::new(ctx, stride.get_type(ctx), stride, shift);
        rewriter.append_op_with_result(ctx, &shift_op)
    } else {
        stride
    }
}

pub(super) fn unwrap_ptr(ty: impl Typed, ctx: &Context) -> TypeHandle {
    if let Some(ptr) = ty.get_type(ctx).deref(ctx).downcast_ref::<PointerType>() {
        ptr.element_type
    } else {
        ty.get_type(ctx)
    }
}

fn matrix_ident(ctx: &Context, ty: impl Typed) -> CooperativeMatrixUse {
    let ty = TypedHandle::<CooperativeMatrixType>::from_handle(ty.get_type(ctx), ctx).unwrap();
    ty.deref(ctx).use_
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::FillOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let value = self.value(ctx);
        let matrix_ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));
        let value = CompositeConstructOp::new(ctx, matrix_ty, vec![value]);
        rewriter.append_op(ctx, &value);
        rewriter.replace_operation(ctx, self.get_operation(), value.get_operation());
        Ok(())
    }
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::LoadOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let value_ptr = self.source(ctx);
        let align = unwrap_ptr(value_ptr, ctx).align(ctx) as u32;
        let layout = layout_to_spirv(self.layout(ctx).0);
        let stride = adjust_stride(ctx, rewriter, self.stride(ctx), value_ptr);
        let matrix_ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));

        let load = CooperativeMatrixLoadOp::new(
            ctx,
            matrix_ty,
            value_ptr,
            layout,
            Some(stride),
            MemoryAccess::ALIGNED,
            Some(align),
        );
        rewriter.append_op(ctx, &load);
        rewriter.replace_operation(ctx, self.get_operation(), load.get_operation());
        Ok(())
    }
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::StoreOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let matrix = self.matrix(ctx);
        let value_ptr = self.destination(ctx);
        let align = unwrap_ptr(value_ptr, ctx).align(ctx) as u32;
        let layout = layout_to_spirv(self.layout(ctx).0);
        let stride = adjust_stride(ctx, rewriter, self.stride(ctx), value_ptr);

        let store = CooperativeMatrixStoreOp::new(
            ctx,
            value_ptr,
            matrix,
            layout,
            Some(stride),
            MemoryAccess::ALIGNED,
            Some(align),
        );
        rewriter.append_op(ctx, &store);
        rewriter.erase_operation(ctx, self.get_operation());
        Ok(())
    }
}

pub(super) fn elem_ty_prev(
    value: Value,
    ctx: &Context,
    operands_info: &OperandsInfo,
) -> TypeHandle {
    let info = operands_info.lookup_most_recent_type(value).unwrap();
    info.element_ty(ctx)
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::MultiplyAccumulateOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let mat_a = self.mat_a(ctx);
        let mat_b = self.mat_b(ctx);
        let mat_c = self.mat_c(ctx);
        let out_ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));

        let mut operands = CooperativeMatrixOperands::NONE_KHR;
        if elem_ty_prev(mat_a, ctx, operands_info).is_signed_int(ctx) {
            operands |= CooperativeMatrixOperands::MATRIX_A_SIGNED_COMPONENTS_KHR;
        }
        if elem_ty_prev(mat_b, ctx, operands_info).is_signed_int(ctx) {
            operands |= CooperativeMatrixOperands::MATRIX_B_SIGNED_COMPONENTS_KHR;
        }
        if elem_ty_prev(mat_c, ctx, operands_info).is_signed_int(ctx) {
            operands |= CooperativeMatrixOperands::MATRIX_C_SIGNED_COMPONENTS_KHR;
        }
        if self.result_type(ctx).element_ty(ctx).is_signed_int(ctx) {
            operands |= CooperativeMatrixOperands::MATRIX_RESULT_SIGNED_COMPONENTS_KHR;
        }

        let execute =
            CooperativeMatrixMulAddOp::new(ctx, out_ty, mat_a, mat_b, mat_c, Some(operands.into()));
        rewriter.append_op(ctx, &execute);
        rewriter.replace_operation(ctx, self.get_operation(), execute.get_operation());
        Ok(())
    }
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::CastOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let mat_in = self.input(ctx);

        let elem_in = elem_ty_prev(mat_in, ctx, operands_info);
        let out_ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));
        let elem_out = self.result_type(ctx).element_ty(ctx);

        let input_ident = matrix_ident(ctx, mat_in);
        let output_ident = matrix_ident(ctx, out_ty);

        let value_out = if elem_in == elem_out && input_ident != output_ident {
            let cast = CooperativeMatrixConvertUseOp::new(ctx, out_ty, mat_in);
            rewriter.append_op_with_result(ctx, &cast)
        } else {
            cast(ctx, rewriter, mat_in, elem_in, self.result_type(ctx))
        };

        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value_out]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToSpirvDialectOp for ssa_matrix::ElementwiseOp {
    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let mat_in = self.matrix_in(ctx);
        let closure = self.closure(ctx);
        let captures = self.closure_captures(ctx);

        let out_ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));

        let elemwise = CooperativeMatrixPerElementOpOp::new(ctx, out_ty, mat_in, closure, captures);
        rewriter.append_op(ctx, &elemwise);
        rewriter.replace_operation(ctx, self.get_operation(), elemwise.get_operation());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::SpirvCompiler;
    use cubecl_core as cubecl;
    use cubecl_core::{
        Compiler, VulkanCompilationOptions, WgpuCompilationOptions,
        ir::{
            ElemType, FloatKind, UIntKind,
            features::{MmaConfig, TypeUsage},
        },
        prelude::{
            cmma::{self, MatrixIdent, MatrixLayout},
            *,
        },
        runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;
    use half::f16;
    use rspirv::{
        dr::Operand,
        spirv::{Decoration, MemoryAccess, Op as SpirvOp},
    };
    use std::sync::Arc;

    #[cube(launch)]
    fn cmma_shared_vec4_kernel(out: &mut [f32]) {
        let mut sh_a = Shared::<[Vector<f16, Const<4>>]>::new_slice(64usize);
        let mut sh_b = Shared::<[Vector<f16, Const<4>>]>::new_slice(64usize);
        let mut sh_c = Shared::<[f32]>::new_slice(128usize);
        let tid = UNIT_POS as usize;
        if tid < 64usize {
            sh_a[tid] = Vector::new(f16::cast_from(1.0f32));
            sh_b[tid] = Vector::new(f16::cast_from(1.0f32));
        }
        sync_cube();
        let mut a = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::A,
                8usize,
                16usize,
                16usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut b = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::B,
                8usize,
                16usize,
                16usize,
                MatrixLayout::ColMajor,
            )
        };
        let c = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let d = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut a, sh_a.slice(0usize, 64usize), 16u32);
        cmma::load(&mut b, sh_b.slice(0usize, 64usize), 16u32);
        cmma::execute(&a, &b, &c, &d);
        cmma::store(
            sh_c.slice_mut(0usize, 128usize),
            &d,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        if tid < 128usize {
            out[tid] = sh_c[tid];
        }
    }

    #[cube(launch)]
    fn cmma_shared_vec8_kernel(out: &mut [f32]) {
        let mut sh_a = Shared::<[Vector<f16, Const<8>>]>::new_slice(32usize);
        let mut sh_b = Shared::<[Vector<f16, Const<8>>]>::new_slice(32usize);
        let mut sh_c = Shared::<[f32]>::new_slice(128usize);
        let tid = UNIT_POS as usize;
        if tid < 32usize {
            sh_a[tid] = Vector::new(f16::cast_from(1.0f32));
            sh_b[tid] = Vector::new(f16::cast_from(1.0f32));
        }
        sync_cube();
        let mut a = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::A,
                8usize,
                16usize,
                16usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut b = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::B,
                8usize,
                16usize,
                16usize,
                MatrixLayout::ColMajor,
            )
        };
        let c = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let d = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut a, sh_a.slice(0usize, 32usize), 16u32);
        cmma::load(&mut b, sh_b.slice(0usize, 32usize), 16u32);
        cmma::execute(&a, &b, &c, &d);
        cmma::store(
            sh_c.slice_mut(0usize, 128usize),
            &d,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        if tid < 128usize {
            out[tid] = sh_c[tid];
        }
    }

    #[cube(launch)]
    fn f16_pair_reinterpret_kernel(inp: &[u32], out: &mut [Vector<f32, Const<2>>]) {
        let i = ABSOLUTE_POS;
        if i < inp.len() {
            let h2 = Vector::<f16, Const<2>>::reinterpret(inp[i]);
            out[i] = Vector::<f32, Const<2>>::cast_from(h2);
        }
    }

    fn xmx_properties() -> Arc<DeviceProperties> {
        let mut properties = offline_device_properties(16);
        properties.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::UInt(UIntKind::U32),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            properties.register_type_usage(ty, TypeUsage::all());
        }
        properties.features.matmul.cmma.insert(MmaConfig {
            a_type: ElemType::Float(FloatKind::F16),
            b_type: ElemType::Float(FloatKind::F16),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 8,
            n: 16,
            k: 16,
        });
        Arc::new(properties)
    }

    fn compile_spirv(kernel: &impl CubeKernel, max_vector_size: usize) -> rspirv::dr::Module {
        let options = WgpuCompilationOptions {
            supports_u64: true,
            supports_vulkan_compiler: true,
            supports_msl_compiler: false,
            supports_wgsl_dp4a: false,
            supports_wgsl_fma: true,
            vulkan: VulkanCompilationOptions {
                max_spirv_version: (1, 6),
                max_vector_size,
                supports_explicit_smem: true,
                ..Default::default()
            },
        };
        let compiled = SpirvCompiler.compile(kernel.define(), &options).unwrap();
        Arc::unwrap_or_clone(compiled.module.unwrap())
    }

    fn cmma_load_alignments(module: &rspirv::dr::Module) -> Vec<u32> {
        module
            .all_inst_iter()
            .filter(|inst| inst.class.opcode == SpirvOp::CooperativeMatrixLoadKHR)
            .filter_map(|inst| {
                inst.operands.iter().position(|op| {
                    matches!(op, Operand::MemoryAccess(m) if m.contains(MemoryAccess::ALIGNED))
                }).and_then(|idx| match inst.operands.get(idx + 1) {
                    Some(Operand::LiteralBit32(align)) => Some(*align),
                    _ => None,
                })
            })
            .collect()
    }

    fn has_aliased_decoration(module: &rspirv::dr::Module) -> bool {
        module.annotations.iter().any(|inst| {
            inst.class.opcode == SpirvOp::Decorate
                && inst
                    .operands
                    .iter()
                    .any(|op| matches!(op, Operand::Decoration(Decoration::Aliased)))
        })
    }

    #[test]
    fn shared_vec4_and_vec8_cmma_loads_emit_aligned_and_aliased() {
        let props = xmx_properties();
        let settings = KernelSettings::new(
            *CubeDim::new_1d(16),
            ExecutionMode::Checked,
            AddressType::U32,
        );

        let k4 = cmma_shared_vec4_kernel::CmmaSharedVec4Kernel::new(
            settings.clone(),
            props.clone(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
        );
        let m4 = compile_spirv(&k4, 4);
        assert!(
            has_aliased_decoration(&m4),
            "expected Aliased decoration on explicit smem"
        );
        let a4 = cmma_load_alignments(&m4);
        assert!(
            !a4.is_empty() && a4.iter().all(|&a| a == 8),
            "expected Aligned 8 for Vector<f16, 4> CMMA loads, got {a4:?}"
        );

        let k8 = cmma_shared_vec8_kernel::CmmaSharedVec8Kernel::new(
            settings,
            props,
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
        );
        let m8 = compile_spirv(&k8, 8);
        assert!(
            has_aliased_decoration(&m8),
            "expected Aliased decoration on explicit smem"
        );
        let a8 = cmma_load_alignments(&m8);
        assert!(
            !a8.is_empty() && a8.iter().all(|&a| a == 16),
            "expected Aligned 16 for Vector<f16, 8> CMMA loads, got {a8:?}"
        );
    }

    #[test]
    fn f16_pair_reinterpret_lowers_to_bitcast_and_fconvert() {
        let k = f16_pair_reinterpret_kernel::F16PairReinterpretKernel::new(
            KernelSettings::new(
                *CubeDim::new_1d(32),
                ExecutionMode::Checked,
                AddressType::U32,
            ),
            xmx_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        );
        let module = compile_spirv(&k, 4);
        let has_bitcast = module
            .all_inst_iter()
            .any(|inst| inst.class.opcode == SpirvOp::Bitcast);
        let has_fconvert = module
            .all_inst_iter()
            .any(|inst| inst.class.opcode == SpirvOp::FConvert);
        assert!(
            has_bitcast && has_fconvert,
            "expected OpBitcast + OpFConvert for f16x2 reinterpret"
        );
    }
}
