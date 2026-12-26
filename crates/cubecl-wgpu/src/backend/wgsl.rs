use cubecl_core::{Compiler, prelude::Visibility};
use cubecl_core::{
    WgpuCompilationOptions,
    ir::{ElemType, UIntKind},
};
use cubecl_ir::{DeviceProperties, Type};
use wgpu::Features;

use crate::WgslCompiler;
use crate::compute::pipelines::MetadataLayout;

pub fn bindings(
    repr: &<WgslCompiler as Compiler>::Representation,
    metadata: MetadataLayout,
) -> (Vec<Visibility>, usize) {
    let mut bindings = repr
        .buffers
        .iter()
        .map(|vis| {
            // When slices are shared, it needs to be read-write if ANY of the slices is read-write,
            // and since we can't be sure, we'll assume everything is read-write.
            if cubecl_server::memory_management::EXCLUSIVE_MEMORY_ONLY {
                *vis
            } else {
                Visibility::ReadWrite
            }
        })
        .collect::<Vec<_>>();
    if metadata != MetadataLayout::Absent {
        bindings.push(Visibility::Read);
    }
    (bindings, 0)
}

/// Request a WGSL device, returning device creation failures.
pub async fn try_request_device(
    adapter: &wgpu::Adapter,
) -> Result<(wgpu::Device, wgpu::Queue), crate::WgpuInitError> {
    let limits = adapter.limits();
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: adapter
                .features()
                .difference(Features::MAPPABLE_PRIMARY_BUFFERS),
            required_limits: limits,
            // The default is MemoryHints::Performance, which tries to do some bigger
            // block allocations. However, we already batch allocations, so we
            // can use MemoryHints::MemoryUsage to lower memory usage.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
            // SAFETY: Enabling experimental passthrough shaders.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        })
        .await
        .map_err(|err| crate::WgpuInitError::RequestDevice {
            message: err.to_string(),
        })
}

/// Environment override for WGSL FMA emission: `1`/`true`/`yes`/`on` forces the `fma` builtin,
/// `0`/`false`/`no`/`off` disables it on every WGSL target; unset or invalid keeps the adapter
/// default. Used to A/B the Adreno no-FMA path.
pub const WGSL_FMA_ENV: &str = "CUBECL_WGSL_FMA";

/// PCI vendor id of Qualcomm (Adreno).
const QUALCOMM_VENDOR_ID: u32 = 0x5143;

/// Whether the WGSL target should emit `fma` and allow multiply-add contraction.
///
/// Adreno on Vulkan-WGSL defaults to off: it has no hardware fused multiply-add and Naga lowers
/// WGSL `fma` through `GLSL.std.450 Fma` (a slow path in the Adreno compiler), so separate
/// multiply/add is preferred. Every other WGSL target, and HLSL's `fma` -> `mad` path, keeps it
/// on. `env` is the raw [`WGSL_FMA_ENV`] value, if set.
pub fn resolve_wgsl_fma(backend: wgpu::Backend, vendor: u32, env: Option<&str>) -> bool {
    if let Some(value) = env {
        match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => return true,
            "0" | "false" | "no" | "off" => return false,
            _ => {}
        }
    }
    !(backend == wgpu::Backend::Vulkan && vendor == QUALCOMM_VENDOR_ID)
}

pub fn register_wgsl_features(
    adapter: &wgpu::Adapter,
    props: &mut cubecl_ir::DeviceProperties,
    comp_options: &mut WgpuCompilationOptions,
) {
    register_types(props, adapter);
    if props.supports_type(ElemType::UInt(UIntKind::U64)) {
        comp_options.supports_u64 = true;
    }
    // Native Naga parses `dot4I8Packed` without an enable directive and lowers it to the target's
    // own packed dot product (HLSL `dot4add_i8packed` from shader model 6.4, SPIR-V `OpSDot`).
    // Browser validators gate the builtin behind the `packed_4x8_integer_dot_product` language
    // extension, which Naga rejects, so wasm keeps the polyfill.
    comp_options.supports_wgsl_dp4a = !cfg!(target_family = "wasm");
    let info = adapter.get_info();
    comp_options.supports_wgsl_fma = resolve_wgsl_fma(
        info.backend,
        info.vendor,
        std::env::var(WGSL_FMA_ENV).ok().as_deref(),
    );
}

pub fn register_types(props: &mut DeviceProperties, adapter: &wgpu::Adapter) {
    use cubecl_core::ir::{AddressType, ElemType, FloatKind, IntKind};
    use cubecl_ir::features::*;

    props.register_address_type(AddressType::U32);

    let supported_types = [
        ElemType::Index,
        ElemType::UInt(UIntKind::U32),
        ElemType::Int(IntKind::I32),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::Flex32),
        ElemType::Bool,
    ];

    let supported_atomic_types = [ElemType::Int(IntKind::I32), ElemType::UInt(UIntKind::U32)];

    for ty in supported_types {
        props.register_type_usage(ty, TypeUsage::all())
    }

    // Converted through the software polyfill, packed four to a u32. Buffers of fp8 do work at
    // any multiple of four lanes, but `TypeUsage` is per element type and cannot say "buffer,
    // but never scalar", and a scalar fp8 has no WGSL type at all. Callers that want fp8 in
    // memory bind it as `u32` words and reinterpret, which needs no buffer usage.
    for ty in [FloatKind::E4M3, FloatKind::E5M2, FloatKind::UE8M0] {
        props.register_type_usage(ElemType::Float(ty), TypeUsage::Conversion);
    }

    for ty in supported_atomic_types {
        props.register_atomic_type_usage(
            Type::atomic(ty),
            AtomicUsage::LoadStore | AtomicUsage::Exchange | AtomicUsage::Add,
        );
        props.register_shared_atomic_type_usage(
            Type::atomic(ty),
            AtomicUsage::LoadStore | AtomicUsage::Exchange | AtomicUsage::Add,
        );
    }

    let feats = adapter.features();

    if feats.contains(wgpu::Features::SHADER_INT64) {
        props.register_type_usage(ElemType::Int(IntKind::I64), TypeUsage::all());
        props.register_type_usage(ElemType::UInt(UIntKind::U64), TypeUsage::all());
    }
    if feats.contains(wgpu::Features::SHADER_F64) {
        props.register_type_usage(ElemType::Float(FloatKind::F64), TypeUsage::all());
    }
    if feats.contains(wgpu::Features::SHADER_F16) {
        props.register_type_usage(ElemType::Float(FloatKind::F16), TypeUsage::all());
    }
    // Storage buffers only: workgroup memory takes no float atomic.
    if feats.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC) {
        props.register_atomic_type_usage(
            Type::atomic(ElemType::Float(FloatKind::F32)),
            AtomicUsage::LoadStore | AtomicUsage::Exchange | AtomicUsage::Add,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_fma_defaults_off_only_for_adreno_vulkan() {
        assert!(!resolve_wgsl_fma(
            wgpu::Backend::Vulkan,
            QUALCOMM_VENDOR_ID,
            None
        ));
        assert!(resolve_wgsl_fma(wgpu::Backend::Vulkan, 0x1002, None));
        assert!(resolve_wgsl_fma(
            wgpu::Backend::Dx12,
            QUALCOMM_VENDOR_ID,
            None
        ));
        assert!(resolve_wgsl_fma(wgpu::Backend::Metal, 0, None));
    }

    #[test]
    fn wgsl_fma_env_overrides_adapter_default() {
        let adreno = (wgpu::Backend::Vulkan, QUALCOMM_VENDOR_ID);
        let amd = (wgpu::Backend::Vulkan, 0x1002);
        for truthy in ["1", "true", "TRUE", " yes ", "on"] {
            assert!(resolve_wgsl_fma(adreno.0, adreno.1, Some(truthy)));
            assert!(resolve_wgsl_fma(amd.0, amd.1, Some(truthy)));
        }
        for falsy in ["0", "false", "FALSE", " no ", "off"] {
            assert!(!resolve_wgsl_fma(adreno.0, adreno.1, Some(falsy)));
            assert!(!resolve_wgsl_fma(amd.0, amd.1, Some(falsy)));
        }
        for ignored in ["", " ", "maybe", "2"] {
            assert!(!resolve_wgsl_fma(adreno.0, adreno.1, Some(ignored)));
            assert!(resolve_wgsl_fma(amd.0, amd.1, Some(ignored)));
        }
    }
}
