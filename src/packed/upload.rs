//! Upload policy for validated, memory-mapped GGUF weights.
use super::{Format, PackedWeight, WeightDesc};
use crate::{
    EngineError,
    kernel::int8_matmul,
    quantized_format::gguf::{Q6_K_PAIR_BYTES, align_q6_k_pairs},
    target::Target,
};
use burn::backend::DispatchDevice;
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use std::ops::Range;

fn align_q6(desc: &mut WeightDesc, int8_layout: bool) -> bool {
    if int8_layout && desc.format == Format::Q6_K && desc.bytes().is_multiple_of(Q6_K_PAIR_BYTES) {
        desc.format = Format::Q6_K_PAIR_ALIGNED;
        true
    } else {
        false
    }
}

impl PackedWeight {
    pub(crate) fn from_mapping(
        mapping: &bytes::Bytes,
        range: Range<usize>,
        desc: WeightDesc,
        device: &Device,
        prefer_int8_layout: bool,
    ) -> Result<Self, EngineError> {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if let Some(weight) =
            crate::metal_upload::try_upload(mapping.clone(), range.clone(), desc, device)
        {
            return Ok(weight);
        }
        Self::from_cube_mapping(mapping, range, desc, device, prefer_int8_layout)
    }

    pub(crate) fn from_cube_mapping(
        mapping: &bytes::Bytes,
        range: Range<usize>,
        mut desc: WeightDesc,
        device: &Device,
        prefer_int8_layout: bool,
    ) -> Result<Self, EngineError> {
        if prefer_int8_layout
            && desc.format == Format::Q6_K
            && let DispatchDevice::Cube(device_view) =
                device.clone().without_autodiff().as_dispatch()
            && Target::cube(&device_view) == Target::Cuda
            && align_q6(&mut desc, int8_matmul::supports(&device_view.client()))
        {
            return Self::upload(desc, device, || {
                let mut bytes = mapping[range].to_vec();
                align_q6_k_pairs(&mut bytes);
                Bytes::from_elems(bytes)
            });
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

    pub(crate) fn from_mappings(
        mapping: &bytes::Bytes,
        weights: Vec<(Range<usize>, WeightDesc, bool)>,
        device: &Device,
    ) -> anyhow::Result<Vec<Self>> {
        let cube = match device.as_dispatch() {
            DispatchDevice::Cube(cube)
                if Target::cube(&cube) == Target::Cuda && weights.len() > 1 =>
            {
                cube
            }
            _ => {
                return weights
                    .into_iter()
                    .map(|(range, desc, int8)| {
                        Ok(Self::from_cube_mapping(mapping, range, desc, device, int8)?)
                    })
                    .collect();
            }
        };
        let client = cube.client();
        let alignment = client.properties().memory.alignment as usize;
        let supports_int8 = int8_matmul::supports(&client);
        let mut size = 0usize;
        let mut segments = Vec::with_capacity(weights.len());
        for (source, mut desc, int8) in weights {
            let gap_start = size;
            let start = size
                .checked_next_multiple_of(alignment)
                .ok_or(EngineError::TensorConversion)?;
            size = start
                .checked_add(source.len())
                .ok_or(EngineError::TensorConversion)?;
            let repack = align_q6(&mut desc, int8 && supports_int8);
            segments.push((gap_start, start..size, source, desc, repack));
        }
        let payload_end = size;
        let size = size
            .checked_next_multiple_of(alignment)
            .ok_or(EngineError::TensorConversion)?;
        let mut staging = client
            .staging_buffer(size)?
            .unwrap_or_else(|| Bytes::from_bytes_vec(vec![0; size]));
        staging[payload_end..].fill(0);
        for (gap_start, range, source, _, repack) in &segments {
            staging[*gap_start..range.start].fill(0);
            let dest = &mut staging[range.clone()];
            dest.copy_from_slice(&mapping[source.clone()]);
            if *repack {
                align_q6_k_pairs(dest);
            }
        }
        let slab = device.memory_persistent_allocations(
            TensorData::from_bytes(staging, [size], DType::U8),
            |data| Tensor::<1, Int>::from_data(data, (device, DType::U8)),
        );
        Ok(segments
            .into_iter()
            .map(|(_, range, _, desc, _)| Self::from_storage(desc, slab.clone().slice([range])))
            .collect())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use burn::tensor::Shape;
    use gguf_rs::GGMLType;

    #[test]
    #[ignore = "requires CUDA"]
    fn layer_upload_preserves_packed_bytes_and_q6_layout() {
        let device: Device = burn::backend::CudaDevice::default().into();
        let q4_size = 8 * 144;
        let q6_size = 8 * Q6_K_PAIR_BYTES;
        let mapping = bytes::Bytes::from(
            (0..q4_size + q6_size + Q6_K_PAIR_BYTES)
                .map(|index| (index * 7 + index / 13) as u8)
                .collect::<Vec<_>>(),
        );
        let q4 = WeightDesc::new(q4_size, &Shape::new([8, 256]), GGMLType::Q4_K as u32).unwrap();
        let q6 = WeightDesc::new(q6_size, &Shape::new([16, 256]), GGMLType::Q6_K as u32).unwrap();
        let q6_tail = WeightDesc::new(
            Q6_K_PAIR_BYTES,
            &Shape::new([2, 256]),
            GGMLType::Q6_K as u32,
        )
        .unwrap();
        let requests = vec![
            (0..q4_size, q4, false),
            (q4_size..q4_size + q6_size, q6, true),
            (q4_size + q6_size..mapping.len(), q6_tail, false),
        ];
        let layer = PackedWeight::from_mappings(&mapping, requests.clone(), &device).unwrap();
        for (actual, (source, desc, int8)) in layer.into_iter().zip(requests) {
            let expected =
                PackedWeight::from_mapping(&mapping, source, desc, &device, int8).unwrap();
            assert_eq!(actual.desc.format, expected.desc.format);
            assert_eq!(
                actual.storage.into_data().as_bytes(),
                expected.storage.into_data().as_bytes()
            );
        }
    }
}
