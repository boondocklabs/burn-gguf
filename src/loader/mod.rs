use std::collections::HashMap;

use burn::tensor::{Bytes, Shape, TensorData};
use gguf_rs::{
    ByteOrder, FILE_MAGIC_GGUF_BE, FILE_MAGIC_GGUF_LE, GGMLType, GGUFContainer, GGUFModel, Tensor,
};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;
#[cfg(not(target_arch = "wasm32"))]
use std::{fs::File, io::BufReader};
use tracing::info;

#[cfg(not(target_arch = "wasm32"))]
use crate::packed::{PackedWeight, TensorCoreMode, WeightDesc};
use crate::{
    error::EngineError,
    loader::{q4::q4_k_to_f32_tensordata, q5::q5_k_to_f32_tensordata, q8::q8_0_to_tensordata},
};

pub(crate) mod extra;
pub(crate) mod extra_grids;
mod iq;
pub(crate) mod iq1_grid;
pub(crate) mod iq_tables;
mod q4;
mod q5;
mod q6;
mod q8;

#[cfg(test)]
pub(crate) mod tests;

pub struct GgufLoader {
    mmap: bytes::Bytes,
    model: GGUFModel,
    index: HashMap<String, usize>,
}

#[cfg(not(target_arch = "wasm32"))]
fn prefer_int8_layout(mode: TensorCoreMode, q8_activations: bool) -> bool {
    !q8_activations
        && matches!(
            mode,
            TensorCoreMode::QuantizedPrefill | TensorCoreMode::Fp8Prefill
        )
}

impl GgufLoader {
    /// Borrow a tensor's original packed payload directly from the memory map.
    /// The bytes remain valid for the loader's lifetime and are not dequantized.
    pub fn packed_tensor_bytes(&self, name: &str) -> Result<&[u8], EngineError> {
        self.tensor_bytes(self.tensor_info(name)?)
    }
    #[cfg(not(target_arch = "wasm32"))]
    /// Upload a tensor's original GGUF bytes without expanding its weights.
    pub fn tensor_gpu(
        &self,
        name: &str,
        device: &burn::tensor::Device,
    ) -> Result<crate::packed::PackedWeight, EngineError> {
        self.upload_packed(name, device, false)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn tensor_gpu_typed(
        &self,
        name: &str,
        device: &burn::tensor::Device,
        mode: TensorCoreMode,
        q8_activations: bool,
    ) -> Result<PackedWeight, EngineError> {
        Ok(self
            .upload_packed(name, device, prefer_int8_layout(mode, q8_activations))?
            .with_q8_activations(q8_activations)
            .with_typed_kernels(mode))
    }

    /// Upload a layer's packed weights together, then configure each projection.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn tensor_gpu_batch<const N: usize>(
        &self,
        requests: [(String, TensorCoreMode); N],
        device: &burn::tensor::Device,
        q8_activations: bool,
    ) -> anyhow::Result<[PackedWeight; N]> {
        let weights = requests
            .iter()
            .map(|(name, mode)| {
                let (range, desc) = self.packed_source(name)?;
                Ok((range, desc, prefer_int8_layout(*mode, q8_activations)))
            })
            .collect::<Result<_, EngineError>>()?;
        let weights: [PackedWeight; N] = PackedWeight::from_mappings(&self.mmap, weights, device)?
            .try_into()
            .expect("one packed weight per request");
        let mut modes = requests.into_iter().map(|(_, mode)| mode);
        Ok(weights.map(|weight| {
            weight
                .with_q8_activations(q8_activations)
                .with_typed_kernels(modes.next().unwrap())
        }))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn upload_packed(
        &self,
        name: &str,
        device: &burn::tensor::Device,
        prefer_int8_layout: bool,
    ) -> Result<PackedWeight, EngineError> {
        let (range, desc) = self.packed_source(name)?;
        PackedWeight::from_mapping(&self.mmap, range, desc, device, prefer_int8_layout)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn packed_source(
        &self,
        name: &str,
    ) -> Result<(std::ops::Range<usize>, WeightDesc), EngineError> {
        let source = self.tensor_info(name)?;
        let range = self.tensor_range(source)?;
        let desc = WeightDesc::new(range.len(), &burn_shape(&source.shape)?, source.kind)?;
        Ok((range, desc))
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &str) -> anyhow::Result<Self> {
        info!("Opening GGUF: {}", path);
        let file = File::open(path)?;
        // GGUF files must remain immutable while loaded. Map tensor payloads
        // directly; gguf-rs's MmapGGUF::open copies the entire file to a Vec.
        let mmap = bytes::Bytes::from_owner(unsafe { Mmap::map(&file)? });
        Self::parse(mmap, BufReader::new(file))
    }

    /// Load an owned GGUF buffer without mapping a file or copying its payload.
    pub fn from_bytes(data: Vec<u8>) -> anyhow::Result<Self> {
        let bytes = bytes::Bytes::from(data);
        Self::parse(bytes.clone(), std::io::Cursor::new(bytes))
    }

    fn parse(mmap: bytes::Bytes, mut reader: impl std::io::Read + 'static) -> anyhow::Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        let order = match i32::from_le_bytes(magic) {
            FILE_MAGIC_GGUF_LE => ByteOrder::LE,
            FILE_MAGIC_GGUF_BE => {
                anyhow::bail!("big-endian GGUF tensor payloads are not supported")
            }
            _ => anyhow::bail!("invalid file magic: not a GGUF file"),
        };
        // The decoder expects the reader positioned immediately after magic;
        // it consumes metadata and tensor descriptors, never tensor payloads.
        let model = GGUFContainer::new(order, Box::new(reader), u64::MAX).decode()?;

        info!("Indexing tensor names");
        let mut index = HashMap::new();
        for (i, tensor) in model.tensors().iter().enumerate() {
            anyhow::ensure!(
                index.insert(tensor.name.clone(), i).is_none(),
                "duplicate GGUF tensor name: {}",
                tensor.name
            );
        }
        info!("Indexed {} tensors", index.len());
        Ok(Self { mmap, model, index })
    }

    pub fn model(&self) -> &gguf_rs::GGUFModel {
        &self.model
    }

    pub fn dump(&self) {
        println!("File type: {}", self.model().file_type());
        //println!("{:#?}", self.model.metadata());
        for tensor in self.model().tensors() {
            let kind = GGMLType::try_from(tensor.kind)
                .map_err(|_| EngineError::UnknownGgmlType(tensor.kind))
                .unwrap();

            if tensor.name.contains("blk.0") {
                println!(
                    "Tensor: {} kind={} shape={:?}",
                    tensor.name, kind, tensor.shape
                );
            }
        }
    }

    pub(crate) fn tensor_bytes<'a>(
        &'a self,
        tensor: &gguf_rs::Tensor,
    ) -> Result<&'a [u8], EngineError> {
        Ok(&self.mmap[self.tensor_range(tensor)?])
    }

    fn tensor_range(&self, tensor: &Tensor) -> Result<std::ops::Range<usize>, EngineError> {
        let start = usize::try_from(self.model().data_offset())
            .ok()
            .and_then(|base| {
                usize::try_from(tensor.offset)
                    .ok()
                    .and_then(|off| base.checked_add(off))
            })
            .ok_or_else(|| EngineError::TensorTooLarge(tensor.name.clone()))?;

        let len = tensor_nbytes(tensor)?;

        let end = start
            .checked_add(len)
            .ok_or_else(|| EngineError::TensorTooLarge(tensor.name.clone()))?;
        if end > self.mmap.len() {
            return Err(EngineError::TensorOutOfBounds(tensor.name.clone()));
        }
        Ok(start..end)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&Tensor, EngineError> {
        let i = self
            .index
            .get(name)
            .ok_or(EngineError::TensorNotFound(name.into()))?;

        let source = &self.model().tensors()[*i];
        Ok(source)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorData, EngineError> {
        self.load_tensor_data(name, false)
    }

    /// Expand Q8_0 directly for backends that need dense matrices.
    pub fn dense_tensor(&self, name: &str) -> Result<TensorData, EngineError> {
        self.load_tensor_data(name, true)
    }

    fn load_tensor_data(&self, name: &str, dense: bool) -> Result<TensorData, EngineError> {
        let i = self
            .index
            .get(name)
            .ok_or(EngineError::TensorNotFound(name.into()))?;

        let source = &self.model().tensors()[*i];

        let kind = GGMLType::try_from(source.kind)
            .map_err(|_| EngineError::UnknownGgmlType(source.kind))?;

        // GGUF's first dimension is contiguous; Burn's last dimension is contiguous.
        // Reverse the dimensions without moving the values. Model-specific transposes
        // (for example Linear's [in, out]) belong at the model-loading boundary.
        let shape = burn_shape(&source.shape)?;

        let bytes = self.tensor_bytes(source)?;
        let data = if dense && matches!(kind, GGMLType::Q8_0) {
            q8::dense(bytes, shape.clone())?
        } else {
            decode_tensor(bytes, shape.clone(), kind)?
        };

        info!("Loaded {} shape {}", name, shape);

        Ok(data)
    }
}

pub(crate) fn decode_tensor(
    bytes: &[u8],
    shape: Shape,
    kind: GGMLType,
) -> Result<TensorData, EngineError> {
    Ok(match kind {
        GGMLType::F16 => {
            validate_quantized_bytes(bytes, &shape, 1, 2)?;
            let values = bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect::<Vec<_>>();
            TensorData::new(values, shape)
        }
        GGMLType::Q8_0 => q8_0_to_tensordata(bytes, shape.clone())?,
        GGMLType::Q4_K => q4_k_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::Q5_K => q5_k_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::Q6_K => q6::q6_k_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::IQ1_M => iq::iq1_m_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::IQ2_XXS => iq::iq2_xxs_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::IQ2_S => iq::iq2_s_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::IQ3_XXS => iq::iq3_xxs_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::IQ4_XS => iq::iq4_xs_to_f32_tensordata(bytes, shape.clone())?,
        GGMLType::F32 => {
            let bytes = Bytes::from_bytes_vec(bytes.to_vec());
            TensorData::from_bytes(bytes, shape.clone(), burn::tensor::DType::F32)
        }

        _ => return extra::decode(bytes, shape, kind),
    })
}

fn tensor_nbytes(t: &gguf_rs::Tensor) -> Result<usize, EngineError> {
    let shape = burn_shape(&t.shape)?;
    let elems = checked_numel(&shape)?;
    let kind = GGMLType::try_from(t.kind).map_err(|_| EngineError::UnknownGgmlType(t.kind))?;

    let (block, bytes) = kind
        .block_layout()
        .ok_or(EngineError::UnsupportedGgmlType(kind))?;
    validate_block_shape(&shape, block)?;
    (elems / block)
        .checked_mul(bytes)
        .ok_or_else(|| EngineError::TensorTooLarge(t.name.clone()))
}

fn burn_shape(gguf_shape: &[u64]) -> Result<Shape, EngineError> {
    let dims = gguf_shape
        .iter()
        .rev()
        .map(|&d| {
            usize::try_from(d).map_err(|_| {
                EngineError::InvalidTensorShape(format!("dimension {d} exceeds usize"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let shape = Shape::from(dims);
    checked_numel(&shape)?;
    Ok(shape)
}

fn checked_numel(shape: &Shape) -> Result<usize, EngineError> {
    if shape.is_empty() || shape.iter().any(|&d| d == 0) {
        return Err(EngineError::InvalidTensorShape(format!(
            "expected nonempty dimensions, got {shape}"
        )));
    }
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| EngineError::InvalidTensorShape(format!("element count overflows: {shape}")))
}

fn validate_block_shape(shape: &Shape, block: usize) -> Result<(), EngineError> {
    if shape.last().is_none_or(|dim| dim % block != 0) {
        return Err(EngineError::InvalidTensorShape(format!(
            "contiguous dimension must be divisible by {block}: {shape}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_quantized_bytes(
    bytes: &[u8],
    shape: &Shape,
    block: usize,
    block_bytes: usize,
) -> Result<usize, EngineError> {
    validate_quantized_len(bytes.len(), shape, block, block_bytes)
}

pub(crate) fn validate_quantized_len(
    actual: usize,
    shape: &Shape,
    block: usize,
    block_bytes: usize,
) -> Result<usize, EngineError> {
    let numel = checked_numel(shape)?;
    validate_block_shape(shape, block)?;
    let expected = (numel / block)
        .checked_mul(block_bytes)
        .ok_or_else(|| EngineError::InvalidTensorShape(format!("byte count overflows: {shape}")))?;
    if actual != expected {
        return Err(EngineError::InvalidTensorBytes { expected, actual });
    }
    Ok(numel)
}
