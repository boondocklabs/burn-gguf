//! Upload policy for validated, memory-mapped GGUF weights.
use super::{Format, PackedWeight, WeightDesc};
use crate::{
    EngineError,
    kernel::int8_matmul,
    quantized_format::gguf::{Q6_K_PAIR_BYTES, align_q6_k_pairs},
    target::Target,
};
use burn::backend::DispatchDevice;
use burn::tensor::{Bytes, Device};
use std::ops::Range;

impl PackedWeight {
    pub(crate) fn from_mapping(
        mapping: &bytes::Bytes,
        range: Range<usize>,
        mut desc: WeightDesc,
        device: &Device,
        prefer_int8_layout: bool,
    ) -> Result<Self, EngineError> {
        if prefer_int8_layout
            && desc.format == Format::Q6_K
            && range.len().is_multiple_of(Q6_K_PAIR_BYTES)
            && let DispatchDevice::Cube(device_view) =
                device.clone().without_autodiff().as_dispatch()
            && Target::cube(&device_view) == Target::Cuda
            && int8_matmul::supports(&device_view.client())
        {
            desc.format = Format::Q6_K_PAIR_ALIGNED;
            return Self::upload(desc, device, || {
                let mut bytes = mapping[range].to_vec();
                align_q6_k_pairs(&mut bytes);
                Bytes::from_elems(bytes)
            });
        }
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if let Some(weight) =
            crate::metal_upload::try_upload(mapping.clone(), range.clone(), desc, device)
        {
            return Ok(weight);
        }
        // A queued WGPU upload can outlive the loader. The shared slice owns
        // the read-only file mapping until the transfer finishes.
        #[cfg(any(feature = "metal", feature = "vulkan"))]
        if crate::target::Target::of(device).is_wgpu()
            && std::env::var_os("BURN_GGUF_COPY_UPLOAD").is_none_or(|s| s != "1")
        {
            return Self::upload(desc, device, || {
                Bytes::from_shared(
                    mapping.slice(range),
                    cubecl_environment::bytes::AllocationProperty::File,
                )
            });
        }
        Self::upload(desc, device, || Bytes::from_elems(mapping[range].to_vec()))
    }
}
