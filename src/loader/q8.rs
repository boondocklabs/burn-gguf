use burn::tensor::{
    Shape, TensorData,
    quantization::{BlockScale, QuantScheme, QuantValue, ScaleDtype},
};
use half::f16;

use crate::error::EngineError;

const QK8_0: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 2 + QK8_0;

pub(super) fn dense(bytes: &[u8], shape: Shape) -> Result<TensorData, EngineError> {
    let count = super::validate_quantized_bytes(bytes, &shape, QK8_0, Q8_0_BLOCK_BYTES)?;
    let mut output = Vec::with_capacity(count);
    for block in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        output.extend(block[2..].iter().map(|&q| (q as i8) as f32 * scale));
    }
    Ok(TensorData::new(output, shape))
}

pub fn q8_0_to_tensordata(bytes: &[u8], shape: Shape) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, QK8_0, Q8_0_BLOCK_BYTES)?;
    let num_blocks = numel / QK8_0;

    let mut values = Vec::<i8>::with_capacity(numel);
    let mut scales = Vec::<f32>::with_capacity(num_blocks);

    for block in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let scale_bits = u16::from_le_bytes([block[0], block[1]]);
        let scale = f16::from_bits(scale_bits).to_f32();
        scales.push(scale);

        for &q in &block[2..] {
            values.push(q as i8);
        }
    }

    let scheme = QuantScheme::default()
        // GGUF stores one scale per contiguous run of 32 values.
        .with_levels([BlockScale::per_block([QK8_0 as u8], ScaleDtype::F32)])
        .with_value(QuantValue::Q8S);

    Ok(TensorData::quantized(values, shape, scheme, &scales, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, quantization::QuantizedBytes};

    #[test]
    fn preserves_contiguous_block_scales_across_rows() {
        let mut bytes = Vec::new();
        let mut expected_values = Vec::new();
        let scales = [0.5f32, 1.0, 2.0, 4.0];
        for (block, scale) in scales.iter().enumerate() {
            bytes.extend_from_slice(&f16::from_f32(*scale).to_le_bytes());
            let values: Vec<i8> = (0..32).map(|i| i as i8 - 16 + block as i8).collect();
            bytes.extend(values.iter().map(|&v| v as u8));
            expected_values.extend(values);
        }

        let shape = Shape::new([2, 64]);
        let data = q8_0_to_tensordata(&bytes, shape.clone()).unwrap();
        let DType::QFloat(scheme) = data.dtype() else {
            panic!("expected quantized data");
        };
        // Also exercises Burn's validation of the serialized scale count.
        TensorData::try_from_bytes(data.bytes().clone(), shape.clone(), data.dtype()).unwrap();
        let (values, decoded) = QuantizedBytes {
            bytes: data.bytes().clone(),
            scheme,
            shape,
        }
        .into_vec_i8();
        let dense = dense(&bytes, Shape::new([2, 64])).unwrap();
        for (i, &x) in dense.as_slice::<f32>().unwrap().iter().enumerate() {
            assert_eq!(x, expected_values[i] as f32 * scales[i / QK8_0]);
        }
        assert_eq!(values, expected_values);
        assert_eq!(decoded.block, scales);
        assert_eq!(decoded.coarser, None);
    }
}
