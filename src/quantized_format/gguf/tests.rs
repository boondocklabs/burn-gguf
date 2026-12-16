use super::{GGMLType, GgufFormat, IQ2_XS, IQ3_XXS, Q4_K, Q5_K, Q6_K};
use crate::{
    loader::{
        decode_tensor,
        tests::{new_quant_fixture, quant_fixture},
    },
    quantized_format::{PackedTensor, QuantFormat},
};
use burn::tensor::{DType, Shape, quantization::QuantizedBytes};
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube(launch_unchecked)]
fn decode_ranges<Q: QuantFormat, T: Float>(packed: PackedTensor<Q>, out: &mut Tensor<T>) {
    // The odd batch size exercises unaligned ranges and crosses block boundaries.
    let tile = ABSOLUTE_POS as usize;
    let start = tile * 11;
    if start < out.len() {
        let end = (start + 11).min(out.len());
        if tile / 4 % 2 == 0 && start + 4 <= end {
            let values = packed.dequantize_range_comptime::<T, 4>(start);
            #[unroll]
            for lane in 0usize..4 {
                out[start + lane] = values.extract(lane);
            }
            packed.dequantize_range::<T>(start + 4, &mut out[start + 4..end]);
        } else {
            packed.dequantize_range::<T>(start, &mut out[start..end]);
        }
    }
}

fn affine_fixture<Q: GgufFormat>(bits: usize) -> Vec<u8> {
    // The loader fixture exercises every group, scale/min bit, and nibble.
    let (mut bytes, _) = quant_fixture(bits);
    let (_, block_bytes) = Q::GGML_TYPE.block_layout().unwrap();
    let extra_block = bytes.len();
    bytes.extend_from_within(..block_bytes);
    bytes[extra_block..extra_block + 2].copy_from_slice(&0x3555_u16.to_le_bytes());
    bytes[extra_block + 2..extra_block + 4].copy_from_slice(&0x2d55_u16.to_le_bytes());
    bytes
}

fn q6_k_fixture() -> Vec<u8> {
    let (_, block_bytes) = Q6_K::GGML_TYPE.block_layout().unwrap();
    let factors = [0.5, -0.25, 2.0, 0.3333, -0.13, 0.0, 0.002, 8.0];
    let mut bytes = new_quant_fixture(Q6_K::GGML_TYPE as u32, block_bytes);
    bytes.truncate(factors.len() * block_bytes);
    for (block, factor) in bytes.chunks_exact_mut(block_bytes).zip(factors) {
        block[208..210].copy_from_slice(&f16::from_f32(factor).to_le_bytes());
    }
    bytes
}

fn check_decoder<Q: QuantFormat + GgufFormat>(device: cubecl::Device, bytes: &[u8]) {
    let (block_elements, block_bytes) = Q::GGML_TYPE.block_layout().unwrap();
    let count = (bytes.len() / block_bytes) * block_elements;
    let decoded = decode_tensor(bytes, Shape::new([count]), Q::GGML_TYPE).unwrap();
    let expected = if let DType::QFloat(scheme) = decoded.dtype() {
        let (values, scales) = QuantizedBytes {
            bytes: decoded.bytes().clone(),
            scheme,
            shape: decoded.shape().clone(),
        }
        .into_vec_i8();
        values
            .chunks_exact(block_elements)
            .zip(scales.block)
            .flat_map(|(block, scale)| block.iter().map(move |&value| f32::from(value) * scale))
            .collect()
    } else {
        decoded
            .convert_dtype(DType::F32)
            .try_to_vec::<f32>()
            .unwrap()
    };

    let client = device.client();
    let raw = CubeTensor::new_contiguous(
        client.clone(),
        device,
        Shape::new([bytes.len()]),
        client.create_from_slice(bytes),
        DType::U8,
    );
    check_precision::<Q, f32, 4>(&raw, &expected, DType::F32, f32::to_le_bytes);
    check_precision::<Q, f16, 2>(&raw, &expected, DType::F16, |value| {
        f16::from_f32(value).to_le_bytes()
    });
    check_precision::<Q, bf16, 2>(&raw, &expected, DType::BF16, |value| {
        bf16::from_f32(value).to_le_bytes()
    });
}

fn check_precision<Q: QuantFormat + GgufFormat, T: Float, const BYTES: usize>(
    raw: &CubeTensor,
    expected: &[f32],
    dtype: DType,
    encode: impl Fn(f32) -> [u8; BYTES],
) {
    let count = expected.len();
    let client = &raw.client;
    let out = CubeTensor::new_contiguous(
        client.clone(),
        raw.device.clone(),
        Shape::new([count]),
        client.empty(count * BYTES),
        dtype,
    );
    let tables = matches!(Q::GGML_TYPE, GGMLType::IQ2_XS | GGMLType::IQ3_XXS)
        .then(|| super::tables::tables(raw).into_tensor_arg());
    unsafe {
        decode_ranges::launch_unchecked::<Q, T>(
            client,
            CubeCount::Static(count.div_ceil(11 * 128) as u32, 1, 1),
            CubeDim::new_1d(128),
            PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), tables),
            out.clone().into_tensor_arg(),
        );
    }

    let actual = client.read_one(out.handle).unwrap();
    assert_eq!(actual.len(), count * BYTES);
    for (index, (bytes, &reference)) in actual.chunks_exact(BYTES).zip(expected).enumerate() {
        let reference_bytes = encode(reference);
        assert!(
            bytes == reference_bytes || (reference == 0.0 && bytes == encode(-reference)),
            "{:?} {dtype:?} element {index}: expected {reference_bytes:02x?}, got {bytes:02x?}",
            Q::GGML_TYPE
        );
    }
}

fn check_iq_ranges(device: cubecl::Device) {
    let (_, block_bytes) = IQ2_XS::GGML_TYPE.block_layout().unwrap();
    let bytes = new_quant_fixture(IQ2_XS::GGML_TYPE as u32, block_bytes);
    check_decoder::<IQ2_XS>(device.clone(), &bytes);
    let (_, block_bytes) = IQ3_XXS::GGML_TYPE.block_layout().unwrap();
    let bytes = new_quant_fixture(IQ3_XXS::GGML_TYPE as u32, block_bytes);
    check_decoder::<IQ3_XXS>(device, &bytes);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 support"]
fn iq_ranges_match_existing_decoders_cuda() {
    check_iq_ranges(cubecl::Device::cuda(0).unwrap());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal with BF16 support"]
fn iq_ranges_match_existing_decoders_metal() {
    check_iq_ranges(cubecl::Device::metal(Default::default()).unwrap());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 support"]
fn dense_and_q8_formats_match_existing_decoders_cuda() {
    use super::{BF16, F16, F32, Q8_0};
    let device = cubecl::Device::cuda(0).unwrap();
    let values = [-19.5f32, -1.25, -0.0, 0.0, 0.009765625, 1.5, 63.5];
    let f32_bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    let f16_bytes: Vec<_> = values
        .into_iter()
        .flat_map(|value| f16::from_f32(value).to_le_bytes())
        .collect();
    let bf16_bytes: Vec<_> = values
        .into_iter()
        .flat_map(|value| bf16::from_f32(value).to_le_bytes())
        .collect();
    check_decoder::<F32>(device.clone(), &f32_bytes);
    check_decoder::<F16>(device.clone(), &f16_bytes);
    check_decoder::<BF16>(device.clone(), &bf16_bytes);
    let mut q8_bytes = Vec::new();
    for scale in [0.125, -0.0625, 0.0] {
        q8_bytes.extend(f16::from_f32(scale).to_le_bytes());
        q8_bytes.extend((0..32).map(|i| (i * 53 - 128) as i8 as u8));
    }
    check_decoder::<Q8_0>(device, &q8_bytes);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 support"]
fn q4_k_matches_existing_decoder_cuda() {
    check_decoder::<Q4_K>(cubecl::Device::cuda(0).unwrap(), &affine_fixture::<Q4_K>(4));
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal with BF16 support"]
fn q4_k_matches_existing_decoder_metal() {
    check_decoder::<Q4_K>(
        cubecl::Device::metal(Default::default()).unwrap(),
        &affine_fixture::<Q4_K>(4),
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 support"]
fn q5_k_matches_existing_decoder_cuda() {
    check_decoder::<Q5_K>(cubecl::Device::cuda(0).unwrap(), &affine_fixture::<Q5_K>(5));
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal with BF16 support"]
fn q5_k_matches_existing_decoder_metal() {
    check_decoder::<Q5_K>(
        cubecl::Device::metal(Default::default()).unwrap(),
        &affine_fixture::<Q5_K>(5),
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 support"]
fn q6_k_matches_existing_decoder_cuda() {
    check_decoder::<Q6_K>(cubecl::Device::cuda(0).unwrap(), &q6_k_fixture());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal with BF16 support"]
fn q6_k_matches_existing_decoder_metal() {
    check_decoder::<Q6_K>(
        cubecl::Device::metal(Default::default()).unwrap(),
        &q6_k_fixture(),
    );
}
