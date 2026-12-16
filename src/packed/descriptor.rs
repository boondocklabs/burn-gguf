use crate::quantized_format::gguf::{Q6_K_PAIR_ALIGNED_ID, Q6_K_PAIR_BYTES};
use crate::{EngineError, loader::validate_quantized_len};
use burn::tensor::Shape;
use gguf_rs::GGMLType;

/// An on-disk or device packing ID. Raw IDs cross the Burn extension
/// boundary because CubeCL specializes shaders on a comptime integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Format(u32);

impl Format {
    pub(super) const Q8_0: Self = Self(GGMLType::Q8_0 as u32);
    pub(super) const Q6_K: Self = Self(GGMLType::Q6_K as u32);
    /// Internal device layout. This ID is never emitted into a GGUF file.
    pub(super) const Q4_0_INTERLEAVED: Self = Self(u32::MAX);
    pub(super) const Q4_0_INTERLEAVED_16: Self = Self(u32::MAX - 1);
    pub(super) const Q6_K_PAIR_ALIGNED: Self = Self(Q6_K_PAIR_ALIGNED_ID);

    pub(super) const fn id(self) -> u32 {
        self.0
    }

    pub(super) const fn q4_interleaved_blocks(id: u32) -> usize {
        if id == Self::Q4_0_INTERLEAVED.id() {
            4
        } else if id == Self::Q4_0_INTERLEAVED_16.id() {
            16
        } else {
            0
        }
    }
}

pub(super) fn format_layout(id: u32) -> Result<(usize, usize), EngineError> {
    if id == Q6_K_PAIR_ALIGNED_ID {
        return format_layout(Format::Q6_K.id());
    }
    let grouped = Format::q4_interleaved_blocks(id);
    if grouped != 0 {
        return Ok((grouped * 32, grouped * 18));
    }
    let kind = GGMLType::try_from(id).map_err(|_| EngineError::UnknownGgmlType(id))?;
    kind.block_layout()
        .ok_or(EngineError::UnsupportedGgmlType(kind))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WeightDesc {
    pub(super) format: Format,
    pub(crate) experts: usize,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    row_bytes: usize,
}

impl WeightDesc {
    pub(crate) fn new(len: usize, shape: &Shape, id: u32) -> Result<Self, EngineError> {
        let (experts, rows, columns) = match shape.as_slice() {
            &[rows, cols] => (1, rows, cols),
            &[experts, rows, cols] => (experts, rows, cols),
            _ => {
                return Err(EngineError::InvalidTensorShape(format!(
                    "packed matrix/expert shape required, got {shape}"
                )));
            }
        };
        let (block, bytes) = format_layout(id)?;
        validate_quantized_len(len, shape, block, bytes)?;
        if id == Q6_K_PAIR_ALIGNED_ID && !len.is_multiple_of(Q6_K_PAIR_BYTES) {
            return Err(EngineError::InvalidTensorShape(
                "aligned Q6_K storage requires complete pairs of blocks".into(),
            ));
        }
        if [experts, rows, columns]
            .into_iter()
            .any(|n| n > u32::MAX as usize)
        {
            return Err(EngineError::InvalidTensorShape(format!(
                "packed tensor exceeds kernel limits: {shape}"
            )));
        }
        Ok(Self {
            format: Format(id),
            experts,
            rows,
            columns,
            row_bytes: columns / block * bytes,
        })
    }

    pub(crate) fn bytes(self) -> usize {
        self.experts * self.rows * self.row_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_expert_stride_and_invalid_payloads() {
        let shape = Shape::new([3, 7, 64]);
        let desc = WeightDesc::new(3 * 7 * 68, &shape, 8).unwrap();
        assert_eq!(desc.format, Format::Q8_0);
        assert_eq!(
            (desc.experts, desc.rows, desc.columns, desc.row_bytes),
            (3, 7, 64, 68)
        );
        assert_eq!(desc.bytes(), 1428);
        assert!(WeightDesc::new(1427, &shape, 8).is_err());
        assert!(WeightDesc::new(34, &Shape::new([2, 16]), 8).is_err());
        assert!(WeightDesc::new(34, &Shape::new([32]), 8).is_err());
        assert!(WeightDesc::new(0, &Shape::new([usize::MAX, 32]), 8).is_err());
        assert!(WeightDesc::new(34, &Shape::new([1, 32]), 44).is_err());
    }
}
