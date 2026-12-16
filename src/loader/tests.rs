use super::*;
use gguf_rs::writer::{GGUFWriter, TensorInfo};
use half::f16;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) struct Fixture {
    pub loader: GgufLoader,
    path: PathBuf,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
pub(crate) fn fixture(tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)>) -> Fixture {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "cluster-gguf-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut writer = GGUFWriter::new(&path, 3).unwrap();
    writer.add_metadata("general.architecture", "test");
    for (name, shape, dtype, _) in &tensors {
        writer.add_tensor(TensorInfo {
            name: name.to_string(),
            shape: shape.clone(),
            dtype: *dtype,
        });
    }
    writer.write().unwrap();
    for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
        writer.write_tensor_data(i, bytes).unwrap();
    }
    writer.finalize().unwrap();
    Fixture {
        loader: GgufLoader::open(path.to_str().unwrap()).unwrap(),
        path,
    }
}
pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn f16_tensor_preserves_values_and_rejects_bad_lengths() {
    let values = [
        f16::NEG_ZERO,
        f16::from_bits(1),
        f16::from_bits(0x8001),
        f16::from_f32(1.5),
        f16::INFINITY,
        f16::NEG_INFINITY,
    ];
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let tensor = fixture(vec![("half", vec![3, 2], 1, bytes.clone())]);
    let data = tensor.loader.tensor("half").unwrap();
    assert_eq!(data.shape(), &Shape::new([2, 3]));
    let actual = data.try_to_vec::<f32>().unwrap();
    for (actual, expected) in actual.iter().zip(values) {
        assert_eq!(actual.to_bits(), expected.to_f32().to_bits());
    }
    assert!(decode_tensor(&bytes[..bytes.len() - 1], Shape::new([2, 3]), GGMLType::F16).is_err());
}

// Encode values from their logical positions, with all six scale/min bits and
// every fifth-bit plane exercised. Expected floats are computed before packing.
pub(crate) fn quant_fixture(bits: usize) -> (Vec<u8>, Vec<f32>) {
    let scales = [0u8, 1, 15, 16, 31, 32, 47, 63];
    let mins = [63u8, 32, 47, 31, 16, 15, 1, 0];
    let mut bytes = Vec::new();
    let mut expected = Vec::new();
    for block in 0..3 {
        let d = [0.5f32, -0.25, 2.0][block];
        let dm = [0.25f32, 0.5, 0.0][block];
        bytes.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        bytes.extend_from_slice(&f16::from_f32(dm).to_le_bytes());
        let mut packed_scales = [0u8; 12];
        for g in 0..4 {
            packed_scales[g] = scales[g] | ((scales[g + 4] >> 4) << 6);
            packed_scales[g + 4] = mins[g] | ((mins[g + 4] >> 4) << 6);
            packed_scales[g + 8] = (scales[g + 4] & 15) | ((mins[g + 4] & 15) << 4);
        }
        bytes.extend_from_slice(&packed_scales);
        let mut high = [0u8; 32];
        let mut low = [0u8; 128];
        for n in 0..256 {
            let group = n / 32;
            let q = ((n * 13 + group * 7 + block * 11) % (1 << bits)) as u8;
            expected.push(d * scales[group] as f32 * q as f32 - dm * mins[group] as f32);
            low[(n / 64) * 32 + n % 32] |= (q & 15) << (4 * ((n / 32) % 2));
            high[n % 32] |= (q >> 4) << group;
        }
        if bits == 5 {
            bytes.extend_from_slice(&high);
        }
        bytes.extend_from_slice(&low);
    }
    (bytes, expected)
}

#[test]
fn q4_and_q5_decode_all_groups_scales_and_blocks() {
    for bits in [4, 5] {
        let (bytes, expected) = quant_fixture(bits);
        let shape = Shape::new([3, 256]);
        let decoded = if bits == 4 {
            q4_k_to_f32_tensordata(&bytes, shape)
        } else {
            q5_k_to_f32_tensordata(&bytes, shape)
        }
        .unwrap();
        let actual = decoded.try_to_vec::<f32>().unwrap();
        assert_eq!(actual, expected, "Q{bits}_K");
        // Optional synthetic fixtures for an independent llama.cpp differential test.
        if let Some(dir) = std::env::var_os("GGUF_REFERENCE_DIR") {
            let dir = PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(format!("q{bits}.bin")), &bytes).unwrap();
            std::fs::write(dir.join(format!("q{bits}.f32")), f32_bytes(&actual)).unwrap();
        }
    }
}

#[test]
fn quantized_decoders_reject_bad_rows_lengths_and_overflow() {
    for decode in [q4_k_to_f32_tensordata, q5_k_to_f32_tensordata] {
        assert!(matches!(
            decode(&[], Shape::new([2, 128])),
            Err(EngineError::InvalidTensorShape(_))
        ));
        assert!(matches!(
            decode(&[], Shape::new([256])),
            Err(EngineError::InvalidTensorBytes { .. })
        ));
        assert!(matches!(
            decode(&[], Shape::new([usize::MAX, 256])),
            Err(EngineError::InvalidTensorShape(_))
        ));
        let extra = vec![0; 177];
        assert!(matches!(
            decode(&extra, Shape::new([256])),
            Err(EngineError::InvalidTensorBytes { .. })
        ));
    }
    assert!(q8_0_to_tensordata(&[0; 68], Shape::new([4, 16])).is_err());
}

#[test]
fn gguf_loader_preserves_rows_and_experts_in_burn_order() {
    let values: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    let f = fixture(vec![
        ("matrix", vec![3, 2], 0, f32_bytes(&values[..6])),
        ("experts", vec![3, 2, 2], 0, f32_bytes(&values)),
        ("vector", vec![3], 0, f32_bytes(&values[..3])),
    ]);
    for (name, shape, expected) in [
        ("matrix", vec![2, 3], &values[..6]),
        ("experts", vec![2, 2, 3], &values[..]),
        ("vector", vec![3], &values[..3]),
    ] {
        let data = f.loader.tensor(name).unwrap();
        assert_eq!(data.shape().as_slice(), shape);
        assert_eq!(data.try_to_vec::<f32>().unwrap(), expected);
    }
}

#[test]
fn gguf_quantized_rows_and_experts_have_reversed_dimensions() {
    for (bits, kind) in [(4, 12), (5, 13)] {
        let (bytes, expected) = quant_fixture(bits);
        let f = fixture(vec![("weight", vec![256, 1, 3], kind, bytes)]);
        let data = f.loader.tensor("weight").unwrap();
        assert_eq!(data.shape().as_slice(), [3, 1, 256]);
        assert_eq!(data.try_to_vec::<f32>().unwrap(), expected);
    }
}

const NORTH_NEW_FORMATS: [(u32, usize); 6] =
    [(14, 210), (16, 66), (22, 82), (18, 98), (23, 136), (29, 56)];

fn write_iq1_m_scale(block: &mut [u8], scale: u16) {
    for i in 0..4 {
        let offset = 48 + i * 2;
        let high = ((scale >> (4 * i)) as u8 & 15) << 4;
        block[offset + 1] = (block[offset + 1] & 15) | high;
    }
}

pub(crate) fn new_quant_fixture(kind: u32, size: usize) -> Vec<u8> {
    let mut state = 0x9e3779b9u32;
    let mut bytes = vec![0; 512 * size];
    for (number, block) in bytes.chunks_exact_mut(size).enumerate() {
        for byte in block.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *byte = state as u8;
        }
        // Finite positive, negative, zero, subnormal and maximum-half scales.
        // Rotate the scale cycle so repeated IQ2_S indices also get nonzero scales.
        let scale: u16 =
            [0, 0x8000, 0x3c00, 0xbc00, 0x0400, 0x7bff, 0x0001, 0x3555][(number + number / 32) % 8];
        let offset = if kind == 14 { 208 } else { 0 };
        if kind == 29 {
            write_iq1_m_scale(block, scale);
            // Cover every eleven-bit grid index with varied shift bits.
            for i in 0..32 {
                let index = (number * 32 + i) % 2048;
                block[i] = index as u8;
                let shift = 4 * (i % 2);
                let high = &mut block[32 + i / 2];
                *high = (*high & !(7 << shift)) | (((index >> 8) as u8) << shift);
            }
        } else {
            block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
        }
        if kind == 22 {
            // Exhaust all 1024 codebook entries, including both high index bits.
            block[66..74].fill(0);
            for i in 0..32 {
                let index = (number * 32 + i) % 1024;
                block[2 + i] = index as u8;
                block[66 + i / 4] |= ((index >> 8) as u8) << (2 * (i % 4));
            }
        }
    }
    bytes
}

fn export_reference(prefix: &str, bytes: &[u8], values: &[f32]) {
    if let Some(dir) = std::env::var_os("GGUF_REFERENCE_DIR") {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{prefix}.bin")), bytes).unwrap();
        std::fs::write(dir.join(format!("{prefix}.f32")), f32_bytes(values)).unwrap();
    }
}

#[test]
fn north_quant_formats_known_values_and_validation() {
    for (kind, size) in NORTH_NEW_FORMATS {
        let mut block = vec![0; size];
        let offset = if kind == 14 { 208 } else { 0 };
        let one = f16::from_f32(1.0);
        if kind == 29 {
            write_iq1_m_scale(&mut block, one.to_bits());
        } else {
            block[offset..offset + 2].copy_from_slice(&one.to_le_bytes());
        }
        if kind == 14 {
            block[192..208].fill(1);
        }
        let expected = match kind {
            14 => -32.0,
            23 => 4064.0,
            29 => -0.875,
            _ => 1.0,
        };
        let decoded =
            decode_tensor(&block, Shape::new([256]), GGMLType::try_from(kind).unwrap()).unwrap();
        assert_eq!(
            decoded.try_to_vec::<f32>().unwrap(),
            vec![expected; 256],
            "{kind}"
        );
        assert!(
            decode_tensor(
                &block,
                Shape::new([2, 128]),
                GGMLType::try_from(kind).unwrap()
            )
            .is_err()
        );
        assert!(
            decode_tensor(
                &block[..size - 1],
                Shape::new([256]),
                GGMLType::try_from(kind).unwrap()
            )
            .is_err()
        );
        assert!(
            decode_tensor(
                &vec![0; size + 1],
                Shape::new([256]),
                GGMLType::try_from(kind).unwrap()
            )
            .is_err()
        );
        assert!(
            decode_tensor(
                &[],
                Shape::new([usize::MAX, 256]),
                GGMLType::try_from(kind).unwrap()
            )
            .is_err()
        );
    }
}

#[test]
fn north_quant_formats_multiblock_gguf_and_reference_fixtures() {
    for (kind, size) in NORTH_NEW_FORMATS {
        let bytes = new_quant_fixture(kind, size);
        let f = fixture(vec![("weight", vec![256, 8, 64], kind, bytes.clone())]);
        assert_eq!(f.loader.packed_tensor_bytes("weight").unwrap(), bytes);
        let decoded = f.loader.tensor("weight").unwrap();
        assert_eq!(decoded.shape().as_slice(), [64, 8, 256]);
        let values = decoded.try_to_vec::<f32>().unwrap();
        assert!(values.iter().all(|v| v.is_finite()), "{kind}");
        if kind == 29 {
            // FNV-1a of the little-endian F32 output from GGML 0.29.0's
            // dequantize_row_iq1_m, using exactly this 512-block fixture.
            let digest = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .fold(0xcbf29ce484222325u64, |hash, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
            assert_eq!(digest, 0xb2378cdb09846eb7);
        }
        export_reference(
            &GGMLType::try_from(kind).unwrap().to_string().to_lowercase(),
            &bytes,
            &values,
        );
    }
}

#[test]
#[ignore = "requires NORTH_GGUF and GGUF_REFERENCE_DIR; samples stay on the test machine"]
fn export_north_reference_samples() {
    use burn::tensor::{DType, quantization::QuantizedBytes};
    use std::collections::BTreeMap;
    let model = std::env::var("NORTH_GGUF").expect("set NORTH_GGUF to the IQ2_M file");
    assert!(
        std::env::var_os("GGUF_REFERENCE_DIR").is_some(),
        "set GGUF_REFERENCE_DIR"
    );
    let loader = GgufLoader::open(&model).unwrap();
    let mut formats: BTreeMap<String, (Vec<u8>, Vec<f32>, usize)> = BTreeMap::new();
    for tensor in loader.model().tensors() {
        let kind = GGMLType::try_from(tensor.kind).unwrap();
        let (elements, size) = match kind {
            GGMLType::F32 => (1, 4),
            GGMLType::Q8_0 => (32, 34),
            GGMLType::Q5_K => (256, 176),
            GGMLType::Q6_K => (256, 210),
            GGMLType::IQ2_XXS => (256, 66),
            GGMLType::IQ2_S => (256, 82),
            GGMLType::IQ3_XXS => (256, 98),
            GGMLType::IQ4_XS => (256, 136),
            _ => panic!("unexpected North format {kind}"),
        };
        let raw = loader.tensor_bytes(tensor).unwrap();
        let blocks = raw.len() / size;
        let count = blocks.min(8);
        let samples = formats
            .entry(format!("north_{}", kind.to_string().to_lowercase()))
            .or_default();
        samples.2 += 1;
        // First, middle and final windows exercise every tensor without expanding
        // the whole 30B-parameter model or copying weights off the test machine.
        for start in [0, (blocks - count) / 2, blocks - count] {
            let packed = &raw[start * size..(start + count) * size];
            let data = decode_tensor(
                packed,
                Shape::new([count * elements]),
                GGMLType::try_from(tensor.kind).unwrap(),
            )
            .unwrap();
            let values = if let DType::QFloat(scheme) = data.dtype() {
                let (codes, scales) = QuantizedBytes {
                    bytes: data.bytes().clone(),
                    scheme,
                    shape: data.shape().clone(),
                }
                .into_vec_i8();
                codes
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v as f32 * scales.block[i / 32])
                    .collect()
            } else {
                data.try_to_vec::<f32>().unwrap()
            };
            assert!(values.iter().all(|v| v.is_finite()), "{}", tensor.name);
            samples.0.extend_from_slice(packed);
            samples.1.extend(values);
        }
    }
    assert_eq!(formats.len(), 8);
    for (format, (bytes, values, tensors)) in formats {
        export_reference(&format, &bytes, &values);
        println!(
            "{format}: {tensors} tensors, {} sampled values",
            values.len()
        );
    }
}

pub(crate) const EXTRA_TYPES: [u32; 25] = [
    2, 3, 6, 7, 9, 10, 11, 15, 17, 19, 20, 21, 24, 25, 26, 27, 28, 30, 34, 35, 39, 40, 41, 42, 43,
];

pub(crate) fn extra_fixture(format: u32, blocks: usize) -> Vec<u8> {
    let (_, size) = GGMLType::try_from(format).unwrap().block_layout().unwrap();
    let half_scale = [0x3c00u16, 0xb640, 0x0001, 0x8001, 0, 0x8000, 0x4620, 0x7bff];
    let mut raw = vec![0; blocks * size];
    let mut seed = 0x47b6c44cu32;
    for (i, block) in raw.chunks_exact_mut(size).enumerate() {
        for x in block.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *x = seed as u8;
        }
        let d = half_scale[i % half_scale.len()].to_le_bytes();
        match format {
            2 | 6 | 9 | 17 | 19 | 20 | 21 | 41 | 42 => block[..2].copy_from_slice(&d),
            3 | 7 => {
                block[..2].copy_from_slice(&d);
                block[2..4].copy_from_slice(&half_scale[(i + 3) % 8].to_le_bytes());
            }
            10 => {
                block[80..82].copy_from_slice(&d);
                block[82..84].copy_from_slice(&half_scale[(i + 3) % 8].to_le_bytes());
            }
            11 => block[108..110].copy_from_slice(&d),
            15 => block[..4].copy_from_slice(&f16::from_le_bytes(d).to_f32().to_le_bytes()),
            30 => {
                let bits = [1u16, 0x8001, 0x3f80, 0xbfc0, 0, 0x8000, 0x42e0, 0xc280][i % 8];
                block.copy_from_slice(&bits.to_le_bytes());
            }
            34 => block[52..54].copy_from_slice(&d),
            35 => block[64..66].copy_from_slice(&d),
            39 => block[0] = [0, 1, 2, 100, 123, 127, 133, 240][i % 8],
            43 => block[0] = i as u8, // Includes sign, subnormals, max finite and NaN.
            _ => {}
        }
    }
    raw
}

#[test]
fn all_new_types_have_consistent_layout_and_typed_host_decode() {
    use burn::tensor::DType;
    for format in EXTRA_TYPES {
        let kind = GGMLType::try_from(format).unwrap();
        let (block, size) = kind.block_layout().unwrap();
        let bytes = extra_fixture(format, 512);
        let f = fixture(vec![(
            "weight",
            vec![(block * 8) as u64, 64],
            format,
            bytes.clone(),
        )]);
        let info = f.loader.tensor_info("weight").unwrap();
        assert_eq!(info.size as usize, bytes.len());
        assert_eq!(f.loader.packed_tensor_bytes("weight").unwrap(), bytes);
        let data = f.loader.tensor("weight").unwrap();
        assert_eq!(data.shape().as_slice(), [64, block * 8]);
        let dtype = match format {
            24 => DType::I8,
            25 => DType::I16,
            26 => DType::I32,
            27 => DType::I64,
            28 => DType::F64,
            30 => DType::BF16,
            _ => DType::F32,
        };
        assert_eq!(data.dtype(), dtype, "format {format}");
        if dtype == DType::F32 {
            let values = data.try_to_vec::<f32>().unwrap();
            // Independent GGML 0.29.0 scalar oracles. Q8_1 uses the GGML
            // d * qs layout directly (GGML has no Q8_1 decoder entry point).
            // Normalize zero sign and NaN payloads for portable comparisons.
            let expected = match format {
                2 => 0x3f24c2fcfea5be2d,
                3 => 0x439d8ed41fbc4344,
                6 => 0x4b04763b1829071a,
                7 => 0xf42beaf453368587,
                9 => 0x7382c3b445954979,
                10 => 0x4b861f84db01f9a1,
                11 => 0x37450db2626f5b81,
                15 => 0x5ec0d55ada1d96a3,
                17 => 0xa4be45f193e09ff8,
                19 => 0x5d91d034ba604579,
                20 => 0x7909e2550107e9e8,
                21 => 0x1f83ef07cd05d807,
                34 => 0xd4e2d0ab565edb13,
                35 => 0xfe00a974ef4263db,
                39 => 0x1e486d292cb360ea,
                40 => 0xada6aed8c462bba1,
                41 => 0x5ca3154f6496af25,
                42 => 0x38b84c7c4185dd04,
                43 => 0x36a217f47ded1f25,
                _ => unreachable!(),
            };
            let digest = values
                .iter()
                .flat_map(|value| {
                    let bits = if *value == 0.0 {
                        0
                    } else if value.is_nan() {
                        0x7fc00000
                    } else {
                        value.to_bits()
                    };
                    bits.to_le_bytes()
                })
                .fold(0xcbf29ce484222325u64, |hash, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
            assert_eq!(digest, expected, "format {format}");
            export_reference(&kind.to_string().to_lowercase(), &bytes, &values);
        } else if cfg!(target_endian = "little") {
            assert_eq!(data.as_bytes(), bytes, "format {format}");
        }
        assert!(decode_tensor(&bytes[..size - 1], Shape::new([block]), kind).is_err());
    }
}

#[test]
fn removed_and_reserved_layouts_report_unsupported() {
    for format in [4, 5, 31, 32, 33, 36, 37, 38, 44] {
        let kind = GGMLType::try_from(format).unwrap();
        assert_eq!(kind.block_layout(), None);
        assert!(decode_tensor(&[], Shape::new([1]), kind).is_err());
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal and mmap uploads"]
fn mapped_metal_upload_survives_dropping_loader() {
    use burn::tensor::{Device, DeviceKind, Int, Tensor};
    assert!(std::env::var_os("BURN_GGUF_COPY_UPLOAD").is_none_or(|s| s != "1"));
    let device = Device::wgpu_msl(DeviceKind::DefaultDevice);
    let (q5, expected) = quant_fixture(5);
    let file = fixture(vec![
        ("q5", vec![256, 3], 13, q5),
        ("f32", vec![3, 2], 0, f32_bytes(&[1., 2., 3., 4., 5., 6.])),
    ]);
    let quant = file.loader.tensor_gpu("q5", &device).unwrap();
    let float = file.loader.tensor_gpu("f32", &device).unwrap();
    // The asynchronous upload owns the immutable file mapping even if
    // the loader and its fixture file are dropped before readback.
    drop(file);
    let quant = quant
        .embedding(Tensor::<2, Int>::from_data([[0, 1, 2]], &device))
        .try_to_data()
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    let float = float
        .embedding(Tensor::<2, Int>::from_data([[0, 1]], &device))
        .try_to_data()
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(quant, expected);
    assert_eq!(float, [1., 2., 3., 4., 5., 6.]);
}

#[test]
fn duplicate_tensor_names_fail_at_open() -> anyhow::Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let mut writer = GGUFWriter::new(file.path(), 3)?;
    for _ in 0..2 {
        writer.add_tensor(TensorInfo {
            name: "same".into(),
            shape: vec![1],
            dtype: 0,
        });
    }
    writer.write()?;
    for index in 0..2 {
        writer.write_tensor_data(index, &[0; 4])?;
    }
    writer.finalize()?;
    let err = GgufLoader::open(file.path().to_str().unwrap())
        .err()
        .expect("duplicate name");
    assert!(err.to_string().contains("duplicate GGUF tensor name: same"));
    Ok(())
}
