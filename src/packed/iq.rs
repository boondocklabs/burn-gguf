//! Compile-time GGUF layout for the two IQ XXS formats. Offsets are in bytes;
//! the SIMD32 path uses the same constants divided by two for its u16 loads.

pub(super) const IQ2_XXS: u32 = 16;
pub(super) const IQ3_XXS: u32 = 18;

#[derive(Clone, Copy, Hash)]
pub(super) struct XxsLayout {
    pub block_bytes: usize,
    pub sign_offset: usize,
    pub sign_stride: usize,
    /// Each octet has one 8-lane codebook index or two 4-lane indices.
    pub words_per_index: usize,
    pub scale_divisor: u32,
}

impl XxsLayout {
    pub const fn scale_factor(self) -> f32 {
        1.0 / self.scale_divisor as f32
    }
}

pub(super) const fn xxs_layout(format: u32) -> XxsLayout {
    match format {
        IQ2_XXS => XxsLayout {
            block_bytes: 66,
            sign_offset: 6,
            sign_stride: 8,
            words_per_index: 2,
            scale_divisor: 4,
        },
        IQ3_XXS => XxsLayout {
            block_bytes: 98,
            sign_offset: 66,
            sign_stride: 4,
            words_per_index: 1,
            scale_divisor: 2,
        },
        _ => panic!("not an IQ XXS format"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxs_layout_matches_gguf_and_16_bit_loads() {
        for format in [IQ2_XXS, IQ3_XXS] {
            let layout = xxs_layout(format);
            assert_eq!(
                gguf_rs::GGMLType::try_from(format).unwrap().block_layout(),
                Some((256, layout.block_bytes)),
            );
            assert_eq!((layout.sign_offset % 2, layout.sign_stride % 2), (0, 0));
            assert_eq!(
                layout.sign_offset + 7 * layout.sign_stride + 4,
                layout.block_bytes
            );
            assert_eq!(
                layout.scale_factor(),
                if format == IQ2_XXS { 0.25 } else { 0.5 }
            );
        }
    }
}
