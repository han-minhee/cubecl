// Metal itself only exists on Apple platforms: the runtime modules and the
// Metal bindings they need are target-gated so workspace-wide builds and
// clippy work on any host. The platform-independent dispatch-barrier tracker
// and batch-limit resolution compile and are unit-tested everywhere.
pub mod batch_limits;
pub mod dispatch_barriers;

#[cfg(target_vendor = "apple")]
pub mod compute;
#[cfg(target_vendor = "apple")]
pub mod device;
#[cfg(target_vendor = "apple")]
pub mod memory;
#[cfg(target_vendor = "apple")]
pub mod runtime;

#[cfg(target_vendor = "apple")]
pub use device::{MetalDevice, register_device};
#[cfg(target_vendor = "apple")]
pub use runtime::MetalRuntime;

#[cfg(target_vendor = "apple")]
pub(crate) type MetalCompiler = cubecl_cpp::shared::CppCompiler<cubecl_cpp::target::Metal>;

#[cfg(all(test, target_vendor = "apple"))]
mod tests_bf16_cast;
#[cfg(all(test, target_vendor = "apple"))]
mod tests_expm1;
#[cfg(all(test, target_vendor = "apple"))]
mod tests_multistream;

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    pub type TestRuntime = crate::MetalRuntime;

    use half::{bf16, f16};

    cubecl_core::testgen_all!(f32: [f16, bf16, f32], i32: [i8, i16, i32, i64], u32: [u8, u16, u32, u64]);
    cubecl_std::testgen!();
    cubecl_std::testgen_tensor_identity!([f16, flex32, f32, u32]);
    cubecl_std::testgen_quantized_view!(f16);
    cubecl_core::testgen_profiling!();
    cubecl_core::testgen_profiling_nested!();
    cubecl_core::testgen_complex_validation!();
}
