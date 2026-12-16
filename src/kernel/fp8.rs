use super::ActivationInput;
use super::{
    TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, TensorCoreConfig, WeightStaging, tensor_core::WARP_SIZE,
};
use crate::quantized_format::{PackedTensor, QuantFormat};
use cmma::{LdMatrixForm, MatrixIdent, MmaDefinition};
use cubecl::{
    client::Client,
    e4m3, e5m2,
    ir::features::{MmaConfig, TypeUsage},
    prelude::*,
};

const K_TILE: usize = 32;
const FP8_PER_WORD: usize = 4;
const WORDS_PER_ROW: usize = K_TILE / FP8_PER_WORD;
const WORDS_PER_TILE: usize = TENSOR_CORE_ROWS * WORDS_PER_ROW;

/// An FP8 tensor-core operand.
pub trait Fp8Operand: Scalar + CubeElement {
    const MAX_FINITE: f32;
}

impl Fp8Operand for e4m3 {
    const MAX_FINITE: f32 = e4m3::MAX.to_f32();
}

impl Fp8Operand for e5m2 {
    const MAX_FINITE: f32 = e5m2::MAX.to_f32();
}

/// Power-of-two scaling calibrated per input tensor and per weight tensor.
/// Scales are applied before FP8 conversion and undone on the FP32 output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fp8Scales {
    input_shift: i32,
    weight_shift: i32,
}

impl Fp8Scales {
    pub fn from_abs_maxima<T: Fp8Operand>(input_max: f32, weight_max: f32) -> Self {
        let shift = |amax: f32| {
            assert!(amax.is_finite() && amax >= 0.0);
            if amax == 0.0 {
                return 0;
            }
            // Keep the multipliers and their combined inverse in the normal FP32 range.
            ((f64::from(T::MAX_FINITE) / f64::from(amax)).log2().floor() as i32).clamp(-60, 60)
        };
        Self {
            input_shift: shift(input_max),
            weight_shift: shift(weight_max),
        }
    }

    pub fn input_multiplier(self) -> f32 {
        2.0f32.powi(self.input_shift)
    }

    pub fn weight_multiplier(self) -> f32 {
        2.0f32.powi(self.weight_shift)
    }

    pub fn output_multiplier(self) -> f32 {
        2.0f32.powi(-(self.input_shift + self.weight_shift))
    }
}

/// Whether the device and CUDA compiler support FP8 conversion and FP32 MMA.
pub fn supports_matmul_tensor_core_fp8<T: Fp8Operand>(client: &Client) -> bool {
    let hardware = &client.properties().hardware;
    let features = client.features();
    let dtype = T::cube_type();
    hardware.plane_size_min as usize == WARP_SIZE
        && hardware.plane_size_max as usize == WARP_SIZE
        && features.type_usage(dtype).contains(TypeUsage::Conversion)
        && features
            .matmul
            .ldmatrix_forms
            .contains(&LdMatrixForm::M8N8B16)
        && features.matmul.mma.contains(&MmaConfig {
            a_type: dtype,
            b_type: dtype,
            cd_type: f32::cube_type(),
            m: TENSOR_CORE_ROWS as u32,
            n: TENSOR_CORE_TOKENS as u32,
            k: K_TILE as u32,
        })
        && nvrtc_supports_fp8_mma()
}

fn nvrtc_supports_fp8_mma() -> bool {
    // Ada's FP8 MMA encoding requires PTX ISA 8.4, emitted by NVRTC 12.4 or newer.
    static SUPPORTS_FP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTS_FP8.get_or_init(|| {
        #[cfg(target_os = "linux")]
        let libraries = ["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"];
        #[cfg(target_os = "windows")]
        let libraries = ["nvrtc64_120_0.dll", "nvrtc64_130_0.dll"];
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let libraries: [&str; 0] = [];

        libraries
            .into_iter()
            .find_map(|name| {
                // SAFETY: nvrtcVersion has the documented C signature and writes two integers.
                let library = unsafe { libloading::Library::new(name) }.ok()?;
                let version = unsafe {
                    library
                        .get::<unsafe extern "C" fn(*mut i32, *mut i32) -> i32>(b"nvrtcVersion\0")
                }
                .ok()?;
                let (mut major, mut minor) = (0, 0);
                let status = unsafe { version(&mut major, &mut minor) };
                (status == 0).then_some((major, minor))
            })
            .is_some_and(|version| version >= (12, 4))
    })
}

/// Multiply activations by packed weights through E4M3 or E5M2 tensor cores.
/// The input and packed weights are converted inside the kernel. The block-shared
/// configuration must stage a multiple of 32 K columns. Use its launch dimensions.
#[cube(launch, launch_unchecked)]
pub fn matmul_tensor_core_fp8<Q: QuantFormat, T: Fp8Operand, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] config: TensorCoreConfig,
    #[comptime] scales: Fp8Scales,
) {
    let stage_columns = comptime!(config.k_columns_per_stage());
    let warps = comptime!(config.warps_per_block);
    comptime!(assert!(
        rows > 0 && config.staging == WeightStaging::BlockShared && stage_columns % K_TILE == 0
    ));
    if CUBE_DIM as usize != comptime!(warps * WARP_SIZE) {
        terminate!();
    }
    let row_tiles = comptime!(rows.div_ceil(TENSOR_CORE_ROWS));
    let first_row = (CUBE_POS % row_tiles) * TENSOR_CORE_ROWS;
    let group_token = (CUBE_POS / row_tiles) * comptime!(warps * TENSOR_CORE_TOKENS);
    let tokens = output.len() / rows;
    if group_token >= tokens {
        terminate!();
    }
    let first_token = group_token + PLANE_POS as usize * TENSOR_CORE_TOKENS;
    let lane = UNIT_POS_PLANE;
    let stage_tiles = comptime!(stage_columns / K_TILE);
    let weight_multiplier = comptime!(scales.weight_multiplier());
    let input_multiplier = comptime!(scales.input_multiplier());
    let output_multiplier = comptime!(scales.output_multiplier());

    let mma = MmaDefinition::<T, T, f32>::new(TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, K_TILE);
    let mut stage =
        Shared::<[u32]>::new_aligned_slice(comptime!(stage_tiles * WORDS_PER_TILE), 16usize);
    let mut weights = Array::<Vector<T, Const<4>>>::new(4usize);
    let mut activations = Array::<Vector<T, Const<4>>>::new(2usize);
    let mut accum = Array::<Vector<f32, Const<1>>>::new(4usize);
    #[unroll]
    for i in 0..4 {
        accum[i] = Vector::new(0.0f32);
    }

    let mut first_column = 0usize;
    while first_column < columns {
        let mut word = UNIT_POS as usize;
        while word < stage_tiles * WORDS_PER_TILE {
            let tile = word / WORDS_PER_TILE;
            let within = word % WORDS_PER_TILE;
            let row = first_row + within / WORDS_PER_ROW;
            let column = first_column + tile * K_TILE + (within % WORDS_PER_ROW) * FP8_PER_WORD;
            let mut values = Vector::<f32, Const<4>>::empty();
            #[unroll]
            for j in 0..FP8_PER_WORD {
                let mut value = 0.0f32;
                if (comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows)
                    && (comptime!(columns % stage_columns == 0) || column + j < columns)
                {
                    value =
                        packed.dequantize::<f32>(row * columns + column + j) * weight_multiplier;
                }
                values.insert(j, value);
            }
            stage[word] = pack_fp8::<T>(values);
            word += warps * WARP_SIZE;
        }
        sync_cube();

        if first_token < tokens {
            let mut step = 0usize;
            while step < stage_tiles {
                let column = first_column + step * K_TILE;
                if comptime!(columns % stage_columns == 0) || column < columns {
                    // Each 16-byte ldmatrix row holds four words of four FP8 codes.
                    let start = step * WORDS_PER_TILE
                        + (lane as usize % 16) * WORDS_PER_ROW
                        + (lane as usize / 16) * 4;
                    let words = mma.load_matrix_with_form::<u32, Const<1>>(
                        &stage[start..start + 4],
                        LdMatrixForm::M8N8B16,
                        4usize,
                        false,
                    );
                    #[unroll]
                    for i in 0..4 {
                        weights[i] = Vector::reinterpret(words[i].extract(0usize));
                    }
                    #[unroll]
                    for i in 0..2 {
                        let mut values = Vector::<f32, Const<4>>::empty();
                        #[unroll]
                        for j in 0..FP8_PER_WORD {
                            let (k, token) = mma.position_of_nth(
                                lane,
                                (i * FP8_PER_WORD + j) as u32,
                                MatrixIdent::B,
                            );
                            let token = first_token + token as usize;
                            let k = column + k as usize;
                            let mut value = 0.0f32;
                            if token < tokens && (comptime!(columns % K_TILE == 0) || k < columns) {
                                value =
                                    A::load::<f32>(input, token * columns + k) * input_multiplier;
                            }
                            values.insert(j, value);
                        }
                        activations[i] = Vector::reinterpret(pack_fp8::<T>(values));
                    }
                    mma.execute_inplace(&weights, &activations, &mut accum);
                }
                step += 1;
            }
        }
        sync_cube();
        first_column += stage_columns;
    }

    #[unroll]
    for i in 0..4 {
        let (row, token) = mma.position_of_nth(lane, i as u32, MatrixIdent::Accumulator);
        let row = first_row + row as usize;
        let token = first_token + token as usize;
        if token < tokens && (comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows) {
            output[token * rows + row] = accum[i].extract(0usize) * output_multiplier;
        }
    }
}

#[cube]
fn pack_fp8<T: Fp8Operand>(values: Vector<f32, Const<4>>) -> u32 {
    let mut low = Vector::<f32, Const<2>>::empty();
    low.insert(0usize, values.extract(0usize));
    low.insert(1usize, values.extract(1usize));
    let mut high = Vector::<f32, Const<2>>::empty();
    high.insert(0usize, values.extract(2usize));
    high.insert(1usize, values.extract(3usize));
    let low = u16::reinterpret(Vector::<T, Const<2>>::cast_from(low));
    let high = u16::reinterpret(Vector::<T, Const<2>>::cast_from(high));
    u32::cast_from(low) | (u32::cast_from(high) << 16)
}

/// Quantize each row once with a contraction-constant FP32 scale.
mod prefill;
pub(crate) use prefill::{
    Fp8ProjectionLaunch, matmul_fp8_group, matmul_fp8_prefill, pack_fp8_rows,
};

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::kernel::DenseActivations;
    use crate::{
        loader::{
            decode_tensor,
            tests::{new_quant_fixture, quant_fixture},
        },
        quantized_format::gguf::{GgufFormat, Q4_K, Q6_K},
    };
    use burn::tensor::{DType, Shape};
    use burn_cubecl::tensor::CubeTensor;
    use half::f16;

    const ROWS: usize = 19;
    const TOKENS: usize = 35;
    const COLUMNS: usize = 256;

    fn check<Q: QuantFormat + GgufFormat, T: Fp8Operand>(
        device: &cubecl::Device,
        bytes: &[u8],
        round: impl Fn(f64) -> f32,
    ) {
        let client = device.client();
        assert!(supports_matmul_tensor_core_fp8::<T>(&client));
        let input: Vec<f32> = (0..TOKENS * COLUMNS)
            .map(|i| ((i * 13 % 113) as f32 - 56.0) / 47.0)
            .collect();
        let weights = decode_tensor(bytes, Shape::new([ROWS, COLUMNS]), Q::GGML_TYPE)
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let amax = |values: &[f32]| values.iter().map(|v| v.abs()).fold(0.0, f32::max);
        let scales = Fp8Scales::from_abs_maxima::<T>(amax(&input), amax(&weights));
        let tensor = |shape, dtype, bytes: &[u8]| {
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                client.create_from_slice(bytes),
                dtype,
            )
        };
        let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input_gpu = tensor(Shape::new([TOKENS, COLUMNS]), DType::F32, &input_bytes);
        let packed = tensor(Shape::new([bytes.len()]), DType::U8, bytes);
        let output = tensor(
            Shape::new([TOKENS, ROWS]),
            DType::F32,
            &f32::NAN.to_le_bytes().repeat(TOKENS * ROWS),
        );
        // 96 columns per stage covers a partial last stage as well as row and token tails.
        let config = TensorCoreConfig::new(WeightStaging::BlockShared, 4).with_k_tiles_per_stage(6);
        let (grid, block) = config.launch_dims(ROWS, TOKENS);
        matmul_tensor_core_fp8::launch::<Q, T, DenseActivations<f32>>(
            &client,
            grid,
            block,
            input_gpu.into_tensor_arg().into(),
            PackedTensor::<Q>::from_bindings(packed.into_tensor_arg(), None),
            output.clone().into_tensor_arg(),
            ROWS,
            COLUMNS,
            config,
            scales,
        );
        let actual = client.read_one(output.handle).unwrap();
        assert_eq!(actual.len(), TOKENS * ROWS * 4);
        for (index, bytes) in actual.chunks_exact(4).enumerate() {
            let token = index / ROWS;
            let row = index % ROWS;
            let (expected, magnitude) = (0..COLUMNS).fold((0.0, 0.0), |(sum, magnitude), k| {
                let a = round(f64::from(
                    input[token * COLUMNS + k] * scales.input_multiplier(),
                ));
                let b = round(f64::from(
                    weights[row * COLUMNS + k] * scales.weight_multiplier(),
                ));
                let product = f64::from(a) * f64::from(b) * f64::from(scales.output_multiplier());
                (sum + product, magnitude + product.abs())
            });
            let actual = f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
            assert!(
                (expected - actual).abs() <= 1e-3 * magnitude + 1e-6,
                "{:?} {:?} token {token} row {row}: expected {expected}, got {actual}",
                Q::GGML_TYPE,
                T::cube_type()
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA with FP8 MMA"]
    fn fp8_matmul_matches_rounded_reference_cuda() {
        let device = cubecl::Device::cuda(0).unwrap();
        let mut q4 = quant_fixture(4).0.repeat(ROWS.div_ceil(3));
        q4.truncate(ROWS * 144);
        let mut q6 = new_quant_fixture(14, 210);
        q6.truncate(ROWS * 210);
        for (i, block) in q6.chunks_exact_mut(210).enumerate() {
            let factor = f16::from_f32((i as f32 - 5.0) / 32.0);
            block[208..210].copy_from_slice(&factor.to_le_bytes());
        }
        let to_e4m3 = |v| e4m3::from_f64(v).to_f32();
        let to_e5m2 = |v| e5m2::from_f64(v).to_f32();
        check::<Q4_K, e4m3>(&device, &q4, to_e4m3);
        check::<Q4_K, e5m2>(&device, &q4, to_e5m2);
        check::<Q6_K, e4m3>(&device, &q6, to_e4m3);
        check::<Q6_K, e5m2>(&device, &q6, to_e5m2);
    }
}
