//! Graph-level choices are made before queuing Burn ops. Per-projection
//! tiling and buffer alignment are checked later by the packed backend.
use super::{DenseConfig, DenseLayout};
use crate::target::Target;
use burn::tensor::Device;

pub(super) struct DensePlan {
    pub(super) native_attention: bool,
    pub(super) flash_prefill: bool,
    pub(super) fused_prefill: bool,
    pub(super) vulkan_fused: bool,
    pub(super) maxwell_attention: bool,
    pub(super) fused_pointwise: bool,
    pub(super) fuse_residual: bool,
}

impl DensePlan {
    pub(super) fn select(
        c: &DenseConfig,
        layout: DenseLayout,
        d: &Device,
        seq: usize,
        cached: bool,
        autodiff: bool,
    ) -> Self {
        let target = Target::of(d);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let metal_decode = seq == 1 && c.head_dim == 128 && !autodiff && target == Target::Metal;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let native_attention = cached
            && metal_decode
            && c.kv_f16
            && std::env::var("BURN_GGUF_METAL_ATTENTION").map_or(true, |s| s != "0");
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let native_attention = false;
        let flash_flags = match target {
            Target::Cuda => Some((
                "BURN_GGUF_CUDA_TURNSENSE_FLASH",
                "BURN_GGUF_CUDA_TURNSENSE_FUSION",
            )),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Target::Metal => Some((
                "BURN_GGUF_METAL_TURNSENSE_FLASH",
                "BURN_GGUF_METAL_TURNSENSE_FUSION",
            )),
            _ => None,
        };
        let flash_prefill = !cached
            && matches!(layout, DenseLayout::TurnSense)
            && c.head_dim == 64
            && seq >= 128
            && seq.is_multiple_of(32)
            && !autodiff
            && flash_flags.is_some_and(|(flash, _)| std::env::var(flash).as_deref() == Ok("1"));
        let fused_prefill = flash_prefill
            && c.hidden.is_multiple_of(4)
            && c.intermediate.is_multiple_of(4)
            && flash_flags.is_some_and(|(_, fusion)| std::env::var(fusion).as_deref() != Ok("0"));
        let vulkan_fused = cfg!(feature = "vulkan")
            && matches!(layout, DenseLayout::Llama)
            && c.hidden.is_multiple_of(4)
            && c.intermediate.is_multiple_of(4)
            && !autodiff
            && std::env::var("BURN_GGUF_VULKAN_FUSED").as_deref() != Ok("0")
            && matches!(
                d.clone().without_autodiff().as_dispatch(),
                burn::backend::DispatchDevice::Cube(device @ burn_cubecl::CubeDevice::Wgpu(_))
                    if target == Target::Vulkan
                        && matches!(device.client().properties().hardware.plane_size_min, 16 | 32)
                        && device.client().properties().hardware.plane_size_max
                            == device.client().properties().hardware.plane_size_min
            );
        let maxwell_attention = !cached
            && matches!(layout, DenseLayout::TurnSense)
            && c.head_dim == 64
            && seq <= 256
            && !flash_prefill
            && !autodiff
            && std::env::var("BURN_GGUF_CUDA_MAXWELL_ATTENTION").as_deref() != Ok("0")
            && matches!(
                d.clone().without_autodiff().as_dispatch(),
                burn::backend::DispatchDevice::Cube(device @ burn_cubecl::CubeDevice::Cuda(_))
                    if device.client().properties().identity.fingerprint == "ptx_sm53"
            );
        let fused_pointwise = vulkan_fused
            || fused_prefill
            || (maxwell_attention
                && c.intermediate.is_multiple_of(4)
                && std::env::var("BURN_GGUF_CUDA_TURNSENSE_FUSION").as_deref() != Ok("0"));
        let fuse_residual = (maxwell_attention || (vulkan_fused && seq == 1)) && fused_pointwise;
        Self {
            native_attention,
            flash_prefill,
            fused_prefill,
            vulkan_fused,
            maxwell_attention,
            fused_pointwise,
            fuse_residual,
        }
    }
}
