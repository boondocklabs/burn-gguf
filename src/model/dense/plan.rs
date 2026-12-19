//! Graph-level choices are made before queuing Burn ops. Per-projection
//! tiling and buffer alignment are checked later by the packed backend.
use super::{DenseConfig, DenseLayout};
use crate::{
    kernel::capabilities::{client, row_plane},
    target::Target,
};
use burn::tensor::Device;

pub(super) struct DensePlan {
    pub(super) native_attention: bool,
    pub(super) flash_prefill: bool,
    pub(super) fused_prefill: bool,
    pub(super) vulkan_fused: bool,
    pub(super) causal_attention: bool,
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
        let client = client(d);
        let plane = row_plane(d);
        let native_attention = cached
            && seq == 1
            && c.head_dim == 128
            && !autodiff
            && c.kv_f16
            && client
                .as_ref()
                .is_some_and(crate::kernel::attention::partitioned::supported)
            && std::env::var("BURN_GGUF_PARTITIONED_ATTENTION")
                .or_else(|_| std::env::var("BURN_GGUF_METAL_ATTENTION"))
                .as_deref()
                != Ok("0");
        let flag = |name| {
            ["BURN_GGUF_", "BURN_GGUF_CUDA_", "BURN_GGUF_METAL_"]
                .iter()
                .find_map(|prefix| std::env::var(format!("{prefix}TURNSENSE_{name}")).ok())
        };
        let flash_prefill = !cached
            && matches!(layout, DenseLayout::TurnSense)
            && c.head_dim == 64
            && seq >= 128
            && seq.is_multiple_of(32)
            && !autodiff
            && client
                .as_ref()
                .is_some_and(|c| c.features().supports_type(cubecl::ir::FloatKind::F16))
            && flag("FLASH").as_deref() == Some("1");
        let fused_prefill = flash_prefill
            && c.hidden.is_multiple_of(4)
            && c.intermediate.is_multiple_of(4)
            && plane.is_some()
            && flag("FUSION").as_deref() != Some("0");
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
        let causal_attention = !cached
            && matches!(layout, DenseLayout::TurnSense)
            && c.head_dim == 64
            && seq <= 256
            && !flash_prefill
            && !autodiff
            && std::env::var("BURN_GGUF_TURNSENSE_CAUSAL")
                .or_else(|_| std::env::var("BURN_GGUF_CUDA_MAXWELL_ATTENTION"))
                .as_deref()
                != Ok("0")
            && plane.is_some()
            && crate::kernel::attention::supports_gqa(d, 64);
        let fused_pointwise = vulkan_fused
            || fused_prefill
            || (causal_attention
                && c.hidden.is_multiple_of(4)
                && c.intermediate.is_multiple_of(4)
                && flag("FUSION").as_deref() != Some("0"));
        let fuse_residual = (causal_attention || (vulkan_fused && seq == 1)) && fused_pointwise;
        Self {
            native_attention,
            flash_prefill,
            fused_prefill,
            vulkan_fused,
            causal_attention,
            fused_pointwise,
            fuse_residual,
        }
    }
}
