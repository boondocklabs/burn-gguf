//! Fixtures and direct launchers for the portable Criterion target.
use burn_cubecl::tensor::CubeTensor;
use burn_gguf::{
    burn::{
        backend::DispatchDevice,
        tensor::{DType, Device, Shape},
    },
    kernel::{
        ActivationInput, DenseActivations, Fp8Operand, Fp8Scales, Q8Activations, TensorCoreConfig,
        WeightStaging, embedding as typed_embedding, matmul as trait_matmul, matmul_tensor_core,
        matmul_tensor_core_fp8, matmul_tensor_core_split_k, reduce_tensor_core_split_k,
        routed_matmul as typed_routed_matmul, routed_swiglu as typed_routed_swiglu,
        supports_matmul_tensor_core, supports_matmul_tensor_core_fp8,
        supports_shared_matmul_tensor_core,
    },
    packed::kernel_launch::{
        embedding, input_adjoint, matmul, matmul_block_pair_16, q8_swiglu, q8_three, routed_matmul,
        tables,
    },
    quantized_format::{
        PackedTensor, QuantFormat,
        gguf::{GGMLType, GgufFormat, Q4_K, Q6_K},
    },
};
use cubecl::{
    CubeCount, CubeDim,
    client::Client,
    e4m3, e5m2,
    future::block_on,
    ir::features::{Plane, TypeUsage},
    prelude::{Float, Scalar},
};
use half::{bf16, f16};
use std::time::Duration;

const PACKED_FIXTURE_SCALE: f32 = 0.004;

pub struct Kernel {
    pub name: &'static str,
    pub workload: String,
    client: Client,
    outputs: Vec<CubeTensor>,
    launch: Box<dyn Fn()>,
    fp32_reference: Option<Box<Kernel>>,
}

impl Kernel {
    fn new(
        name: &'static str,
        workload: String,
        outputs: &[CubeTensor],
        launch: impl Fn() + 'static,
    ) -> Self {
        Self {
            name,
            workload,
            client: outputs[0].client.clone(),
            outputs: outputs.to_vec(),
            launch: Box::new(launch),
            fp32_reference: None,
        }
    }

    pub fn output_elements(&self) -> u64 {
        self.outputs
            .iter()
            .map(|out| out.meta.num_elements() as u64)
            .sum()
    }

    pub fn warm_up(&self) {
        (self.launch)();
        for out in &self.outputs {
            let bytes = self
                .client
                .read_one(out.handle.clone())
                .expect("read benchmark output");
            assert!(
                bytes
                    .chunks_exact(4)
                    .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
                "{} {} produced a non-finite output",
                self.name,
                self.workload
            );
            if let Some(reference) = &self.fp32_reference {
                self.check_accuracy(&bytes, reference);
            }
        }
    }

    fn check_accuracy(&self, actual: &[u8], reference: &Kernel) {
        (reference.launch)();
        let expected = self
            .client
            .read_one(reference.outputs[0].handle.clone())
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut error_sum = 0.0f64;
        let mut reference_sum = 0.0f64;
        let mut max_error = 0.0f64;
        for (actual, expected) in actual.chunks_exact(4).zip(expected.chunks_exact(4)) {
            let actual = f64::from(f32::from_le_bytes(actual.try_into().unwrap()));
            let expected = f64::from(f32::from_le_bytes(expected.try_into().unwrap()));
            let error = actual - expected;
            error_sum += error * error;
            reference_sum += expected * expected;
            max_error = max_error.max(error.abs());
        }
        let relative_l2 = (error_sum / reference_sum).sqrt();
        eprintln!(
            "FP32 reference {}/{} relative_l2={:.3}% max_abs={max_error:.5}",
            self.name,
            self.workload,
            relative_l2 * 100.0,
        );
        assert!(
            relative_l2 < 0.2,
            "{} {} relative L2 error {relative_l2}",
            self.name,
            self.workload
        );
    }

    /// Time a batch on the CubeCL stream. Fixtures, compilation, and output
    /// readback are outside the measured window.
    pub fn measure(&self, iterations: u64) -> Duration {
        let window = self
            .client
            .profile_start()
            .expect("start benchmark profile");
        for _ in 0..iterations {
            (self.launch)();
        }
        let profile = self
            .client
            .profile_end(window)
            .expect("end benchmark profile");
        block_on(profile.resolve())
            .expect("benchmark profile ticks")
            .duration()
    }
}

struct Fixture {
    device: cubecl::Device,
    client: Client,
}

impl Fixture {
    fn tensor(&self, shape: Shape, dtype: DType, bytes: Option<&[u8]>) -> CubeTensor {
        let handle = match bytes {
            Some(bytes) => self.client.create_from_slice(bytes),
            None => self.client.empty(shape.num_elements() * dtype.size()),
        };
        CubeTensor::new_contiguous(
            self.client.clone(),
            self.device.clone(),
            shape,
            handle,
            dtype,
        )
    }

    fn floats(&self, tokens: usize, columns: usize) -> CubeTensor {
        let bytes: Vec<_> = (0..tokens * columns)
            .flat_map(|i| ((i.wrapping_mul(37) % 101) as f32 / 64.0 - 0.75).to_le_bytes())
            .collect();
        self.tensor(Shape::new([tokens, columns]), DType::F32, Some(&bytes))
    }

    fn ids(&self, rows: usize, cols: usize, limit: usize) -> CubeTensor {
        let bytes: Vec<_> = (0..rows * cols)
            .flat_map(|i| (((i * 5 + i / cols) % limit) as i32).to_le_bytes())
            .collect();
        self.tensor(Shape::new([rows, cols]), DType::I32, Some(&bytes))
    }

    fn packed(&self, elements: usize, format: u32, seed: u8) -> CubeTensor {
        let (block_elements, block_bytes) = gguf_rs::GGMLType::try_from(format)
            .unwrap()
            .block_layout()
            .unwrap();
        assert_eq!(elements % block_elements, 0);
        let mut bytes = vec![0; elements / block_elements * block_bytes];
        let scale = f16::from_f32(PACKED_FIXTURE_SCALE).to_le_bytes();
        for (i, block) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            for (j, b) in block.iter_mut().enumerate() {
                *b = (i.wrapping_mul(29) + j * 31 + i / 11) as u8 ^ seed;
            }
            let offset = if format == 14 { 208 } else { 0 };
            block[offset..offset + 2].copy_from_slice(&scale);
            if format == 12 {
                block[2..4].copy_from_slice(&scale);
            }
        }
        self.tensor(Shape::new([bytes.len()]), DType::U8, Some(&bytes))
    }
}

fn grid(groups: usize) -> CubeCount {
    let x = groups.min(65535);
    CubeCount::Static(x as u32, groups.div_ceil(x) as u32, 1)
}

pub fn cases(device: &Device) -> Vec<Kernel> {
    let DispatchDevice::Cube(device) = device.as_dispatch() else {
        panic!("portable benchmarks require a CubeCL device");
    };
    let fixture = Fixture {
        device: device.clone(),
        client: device.client(),
    };
    let properties = fixture.client.properties();
    let hw = &properties.hardware;
    let plane = hw.plane_size_max as usize;
    let (rows, cols) = (768, 2048);
    let mut cases = Vec::new();

    for (name, format) in [("q4_k", 12), ("q6_k", 14)] {
        let packed = fixture.packed(rows * cols, format, 17);
        let make_trait_case = match format {
            12 => trait_matmul_case::<Q4_K>,
            14 => trait_matmul_case::<Q6_K>,
            _ => unreachable!(),
        };
        let make_tensor_core_cases = match format {
            12 => tensor_core_cases::<Q4_K>,
            14 => tensor_core_cases::<Q6_K>,
            _ => unreachable!(),
        };
        let make_embedding_case = match format {
            12 => embedding_case::<Q4_K>,
            14 => embedding_case::<Q6_K>,
            _ => unreachable!(),
        };
        for tokens in [1usize, 32] {
            let ids = fixture.ids(tokens, 1, rows);
            let input = fixture.floats(tokens, cols);
            let tables = tables(&input);
            let emb = fixture.tensor(Shape::new([tokens, cols]), DType::F32, None);
            let raw = packed.clone();
            let lookup = tables.clone();
            cases.push(make_embedding_case(
                format!("{name}/{tokens}t"),
                ids.clone(),
                packed.clone(),
                fixture.tensor(Shape::new([tokens, cols]), DType::F32, None),
                rows,
            ));
            cases.push(Kernel::new(
                "embedding",
                format!("{name}/{tokens}t"),
                &[emb.clone()],
                move || {
                    // IDs, packed rows, and output extent are fixed by the fixture.
                    unsafe {
                        embedding(
                            &emb.client,
                            grid((tokens * cols).div_ceil(128)),
                            CubeDim::new_1d(128),
                            ids.clone().into_tensor_arg(),
                            raw.clone().into_tensor_arg(),
                            lookup.clone().into_tensor_arg(),
                            emb.clone().into_tensor_arg(),
                            format,
                            rows,
                            cols,
                        )
                    }
                },
            ));
            let dy = fixture.floats(tokens, rows);
            let dx = fixture.tensor(Shape::new([tokens, cols]), DType::F32, None);
            let raw = packed.clone();
            let lookup = tables.clone();
            cases.push(Kernel::new(
                "input_adjoint",
                format!("{name}/{tokens}t"),
                &[dx.clone()],
                move || {
                    let column_tiles = cols.div_ceil(128);
                    unsafe {
                        input_adjoint(
                            &dx.client,
                            grid(tokens.div_ceil(4) * column_tiles),
                            CubeDim::new_1d(128),
                            dy.clone().into_tensor_arg(),
                            raw.clone().into_tensor_arg(),
                            lookup.clone().into_tensor_arg(),
                            dx.clone().into_tensor_arg(),
                            format,
                            rows,
                            cols,
                            0,
                            column_tiles,
                        )
                    }
                },
            ));
            if plane > 0 && plane <= 128 && properties.features.plane.contains(Plane::Ops) {
                let existing_tiles: &[_] = if tokens == 1 {
                    &[("matmul", 1usize)]
                } else {
                    &[("matmul", 4), ("matmul_untiled", 1)]
                };
                for &(kernel, tile) in existing_tiles {
                    let out = fixture.tensor(Shape::new([tokens, rows]), DType::F32, None);
                    let (input, raw, tables) = (input.clone(), packed.clone(), tables.clone());
                    cases.push(Kernel::new(
                        kernel,
                        format!("{name}/{tokens}t"),
                        &[out.clone()],
                        move || unsafe {
                            matmul(
                                &out.client,
                                grid((tokens.div_ceil(tile) * rows).div_ceil(128 / plane)),
                                CubeDim::new_1d(128),
                                input.clone().into_tensor_arg(),
                                raw.clone().into_tensor_arg(),
                                tables.clone().into_tensor_arg(),
                                out.clone().into_tensor_arg(),
                                format,
                                rows,
                                cols,
                                0,
                                tile,
                            )
                        },
                    ));
                }

                let trait_tiles: &[usize] = if tokens == 1 { &[1] } else { &[1, 4] };
                for &tile in trait_tiles {
                    let out = fixture.tensor(Shape::new([tokens, rows]), DType::F32, None);
                    cases.push(make_trait_case(
                        format!("{name}/{tokens}t"),
                        input.clone(),
                        packed.clone(),
                        out,
                        plane,
                        tile,
                    ));
                }
                cases.extend(make_tensor_core_cases(
                    &fixture,
                    format!("{name}/{tokens}t"),
                    &input,
                    &packed,
                    rows,
                ));
            }
        }
    }
    if plane > 0 && plane <= 128 && properties.features.plane.contains(Plane::Ops) {
        q8_cases(
            &fixture,
            plane,
            hw.plane_size_min == 16 && plane == 16,
            &mut cases,
        );
    }
    if plane > 0
        && 128 % plane == 0
        && hw.plane_size_min as usize == plane
        && properties.features.plane.contains(Plane::Ops)
    {
        routed_cases(&fixture, &mut cases, plane);
        activation_cases(&fixture, &mut cases, plane);
    } else {
        eprintln!("Skipping routed kernels because this device lacks compatible fixed subgroups.");
    }
    cases
}

fn embedding_case<Q: QuantFormat>(
    workload: String,
    ids: CubeTensor,
    raw: CubeTensor,
    out: CubeTensor,
    rows: usize,
) -> Kernel {
    let columns = out.meta.shape()[1];
    let groups = out.meta.num_elements().div_ceil(128);
    Kernel::new(
        "embedding_typed",
        workload,
        &[out.clone()],
        move || unsafe {
            typed_embedding::launch_unchecked::<Q>(
                &out.client,
                grid(groups),
                CubeDim::new_1d(128),
                ids.clone().into_tensor_arg(),
                PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None),
                out.clone().into_tensor_arg(),
                rows,
                columns,
            )
        },
    )
}

fn trait_matmul_case<Q: QuantFormat>(
    workload: String,
    input: CubeTensor,
    raw: CubeTensor,
    out: CubeTensor,
    plane: usize,
    tile: usize,
) -> Kernel {
    let shape = [input.meta.shape()[0], input.meta.shape()[1]];
    let name = if tile == 1 {
        "matmul_trait"
    } else {
        "matmul_trait_tiled"
    };
    activation_matmul_case::<Q, DenseActivations<f32>>(
        name,
        workload,
        shape,
        raw,
        out,
        plane,
        tile,
        move || input.clone().into_tensor_arg().into(),
    )
}

fn activation_matmul_case<Q: QuantFormat, A: ActivationInput>(
    name: &'static str,
    workload: String,
    [tokens, columns]: [usize; 2],
    raw: CubeTensor,
    out: CubeTensor,
    plane: usize,
    tile: usize,
    bind: impl Fn() -> A::RuntimeArg + 'static,
) -> Kernel {
    let rows = out.meta.shape()[1];
    let blocks = (tokens.div_ceil(tile) * rows).div_ceil(128 / plane);
    Kernel::new(name, workload, &[out.clone()], move || unsafe {
        trait_matmul::launch_unchecked::<Q, A>(
            &out.client,
            grid(blocks),
            CubeDim::new_1d(128),
            bind(),
            PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None),
            out.clone().into_tensor_arg(),
            0,
            rows,
            columns,
            tile,
        )
    })
}

type StoredActivationCase =
    fn(String, CubeTensor, CubeTensor, CubeTensor, usize, usize) -> Option<Kernel>;

fn activation_cases(fixture: &Fixture, cases: &mut Vec<Kernel>, plane: usize) {
    const ROWS: usize = 768;
    const COLUMNS: usize = 2048;
    let raw = fixture.packed(ROWS * COLUMNS, 12, 17);
    for tokens in [1usize, 32] {
        let shape = [tokens, COLUMNS];
        let tile = if tokens == 1 { 1 } else { 4 };
        let values: Vec<_> = (0..tokens * COLUMNS)
            .map(|i| (i * 37 % 101) as f32 / 73.0 - 0.71)
            .collect();
        let input = |dtype, bytes: &[u8]| fixture.tensor(Shape::new(shape), dtype, Some(bytes));
        let fp32 = input(
            DType::F32,
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let output = || fixture.tensor(Shape::new([tokens, ROWS]), DType::F32, None);
        let reference = || {
            activation_matmul_case::<Q4_K, DenseActivations<f32>>(
                "matmul_activations",
                format!("q4_k/{tokens}t/fp32"),
                shape,
                raw.clone(),
                output(),
                plane,
                tile,
                {
                    let fp32 = fp32.clone();
                    move || fp32.clone().into_tensor_arg().into()
                },
            )
        };
        cases.push(reference());
        let dense_inputs: [(&str, DType, Vec<u8>, StoredActivationCase); 4] = [
            (
                "fp16",
                DType::F16,
                values
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                    .collect::<Vec<_>>(),
                stored_activation_case::<f16>,
            ),
            (
                "bf16",
                DType::BF16,
                values
                    .iter()
                    .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                    .collect(),
                stored_activation_case::<bf16>,
            ),
            (
                "e4m3",
                DType::U8,
                values
                    .iter()
                    .map(|&v| e4m3::from_f32(v).to_bits())
                    .collect(),
                stored_activation_case::<e4m3>,
            ),
            (
                "e5m2",
                DType::U8,
                values
                    .iter()
                    .map(|&v| e5m2::from_f32(v).to_bits())
                    .collect(),
                stored_activation_case::<e5m2>,
            ),
        ];
        for (name, dtype, bytes, build) in dense_inputs {
            if let Some(mut case) = build(
                format!("q4_k/{tokens}t/{name}"),
                input(dtype, &bytes),
                raw.clone(),
                output(),
                plane,
                tile,
            ) {
                case.fp32_reference = Some(Box::new(reference()));
                cases.push(case);
            }
        }
        let q8_uses = i8::supported_uses(&fixture.client);
        if q8_uses.contains(TypeUsage::Buffer) && q8_uses.contains(TypeUsage::Conversion) {
            let mut codes = Vec::with_capacity(values.len());
            let mut scales = Vec::with_capacity(values.len() / 32 * 4);
            for values in values.chunks_exact(32) {
                let scale = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0;
                scales.extend(scale.to_le_bytes());
                codes.extend(values.iter().map(|v| (v / scale).round() as i8 as u8));
            }
            let codes = input(DType::I8, &codes);
            let scales = fixture.tensor(Shape::new([scales.len() / 4]), DType::F32, Some(&scales));
            let mut case = activation_matmul_case::<Q4_K, Q8Activations>(
                "matmul_activations",
                format!("q4_k/{tokens}t/q8"),
                shape,
                raw.clone(),
                output(),
                plane,
                tile,
                move || {
                    Q8Activations::from_bindings(
                        codes.clone().into_tensor_arg(),
                        scales.clone().into_tensor_arg(),
                    )
                },
            );
            case.fp32_reference = Some(Box::new(reference()));
            cases.push(case);
        }
    }
}

fn stored_activation_case<F: Scalar>(
    workload: String,
    input: CubeTensor,
    raw: CubeTensor,
    out: CubeTensor,
    plane: usize,
    tile: usize,
) -> Option<Kernel> {
    let uses = F::supported_uses(&out.client);
    if !(uses.contains(TypeUsage::Buffer) && uses.contains(TypeUsage::Conversion)) {
        return None;
    }
    let shape = [input.meta.shape()[0], input.meta.shape()[1]];
    Some(activation_matmul_case::<Q4_K, DenseActivations<F>>(
        "matmul_activations",
        workload,
        shape,
        raw,
        out,
        plane,
        tile,
        move || input.clone().into_tensor_arg().into(),
    ))
}

fn tensor_core_cases<Q: QuantFormat + GgufFormat>(
    fixture: &Fixture,
    workload: String,
    input: &CubeTensor,
    raw: &CubeTensor,
    rows: usize,
) -> Vec<Kernel> {
    let tokens = input.meta.shape()[0];
    let output = || fixture.tensor(Shape::new([tokens, rows]), DType::F32, None);
    let hardware = &fixture.client.properties().hardware;
    let max_warps = hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize / 32;
    let block_warps: &[usize] = if tokens == 1 { &[1, 4] } else { &[1, 2, 4] };
    let block_configs = block_warps
        .iter()
        .copied()
        .filter(|&warps| warps <= max_warps)
        .flat_map(|warps| {
            let depths: &[usize] = if warps == 4 {
                &[1, 2, 4, 8, 16]
            } else {
                &[1, 16]
            };
            depths.iter().map(move |&tiles| {
                (
                    warps,
                    TensorCoreConfig::new(WeightStaging::BlockShared, warps)
                        .with_k_tiles_per_stage(tiles),
                )
            })
        })
        .filter(|(_, config)| config.shared_weight_bytes() <= hardware.max_shared_memory_size);
    let registers = TensorCoreConfig::new(WeightStaging::Registers, 4);
    let warp_shared = TensorCoreConfig::new(WeightStaging::WarpShared, 4);
    let mut cases = Vec::new();
    if supports_matmul_tensor_core::<f16>(&fixture.client) {
        cases.push(tensor_core_case::<Q, f16>(
            "matmul_tensor_core_f16",
            workload.clone(),
            input.clone(),
            raw.clone(),
            output(),
            registers,
        ));
    }
    if supports_shared_matmul_tensor_core::<f16>(&fixture.client) {
        cases.push(tensor_core_case::<Q, f16>(
            "matmul_tensor_core_shared_f16",
            workload.clone(),
            input.clone(),
            raw.clone(),
            output(),
            warp_shared,
        ));
        for (warps, config) in block_configs.clone() {
            cases.push(tensor_core_case::<Q, f16>(
                "matmul_tensor_core_block_f16",
                format!("{workload}/{warps}w/{}k", config.k_columns_per_stage()),
                input.clone(),
                raw.clone(),
                output(),
                config,
            ));
        }
        cases.extend(tensor_core_split_k_cases::<Q, f16>(
            "matmul_tensor_core_split_k_f16",
            &workload,
            fixture,
            input,
            raw,
            rows,
        ));
    }
    if supports_matmul_tensor_core::<bf16>(&fixture.client) {
        cases.push(tensor_core_case::<Q, bf16>(
            "matmul_tensor_core_bf16",
            workload.clone(),
            input.clone(),
            raw.clone(),
            output(),
            registers,
        ));
    }
    if supports_shared_matmul_tensor_core::<bf16>(&fixture.client) {
        cases.push(tensor_core_case::<Q, bf16>(
            "matmul_tensor_core_shared_bf16",
            workload.clone(),
            input.clone(),
            raw.clone(),
            output(),
            warp_shared,
        ));
        for (warps, config) in block_configs {
            cases.push(tensor_core_case::<Q, bf16>(
                "matmul_tensor_core_block_bf16",
                format!("{workload}/{warps}w/{}k", config.k_columns_per_stage()),
                input.clone(),
                raw.clone(),
                output(),
                config,
            ));
        }
        cases.extend(tensor_core_split_k_cases::<Q, bf16>(
            "matmul_tensor_core_split_k_bf16",
            &workload,
            fixture,
            input,
            raw,
            rows,
        ));
    }
    let fp8 = TensorCoreConfig::new(WeightStaging::BlockShared, 4).with_k_tiles_per_stage(16);
    if max_warps >= 4 && fp8.shared_weight_bytes() / 2 <= hardware.max_shared_memory_size {
        if supports_matmul_tensor_core_fp8::<e4m3>(&fixture.client) {
            cases.push(fp8_matmul_case::<Q, e4m3>(
                "matmul_tensor_core_block_e4m3",
                &workload,
                &output,
                input,
                raw,
                fp8,
            ));
        }
        if supports_matmul_tensor_core_fp8::<e5m2>(&fixture.client) {
            cases.push(fp8_matmul_case::<Q, e5m2>(
                "matmul_tensor_core_block_e5m2",
                &workload,
                &output,
                input,
                raw,
                fp8,
            ));
        }
    }
    cases
}

fn fp8_matmul_case<Q: QuantFormat + GgufFormat, T: Fp8Operand>(
    name: &'static str,
    workload: &str,
    output: impl Fn() -> CubeTensor,
    input: &CubeTensor,
    raw: &CubeTensor,
    config: TensorCoreConfig,
) -> Kernel {
    let tokens = input.meta.shape()[0];
    let cols = input.meta.shape()[1];
    let out = output();
    let rows = out.meta.shape()[1];
    let plane = input.client.properties().hardware.plane_size_max as usize;
    let reference = trait_matmul_case::<Q>(
        workload.to_owned(),
        input.clone(),
        raw.clone(),
        output(),
        plane,
        if tokens == 1 { 1 } else { 4 },
    );
    // Bounds follow the fixture's FP16 factors and its activation generator.
    let factor = f16::from_f32(PACKED_FIXTURE_SCALE).to_f32();
    let weight_max = factor
        * match Q::GGML_TYPE {
            GGMLType::Q4_K => 63.0 * 15.0,
            GGMLType::Q6_K => 128.0 * 32.0,
            _ => unreachable!(),
        };
    let scales = Fp8Scales::from_abs_maxima::<T>(100.0 / 64.0 - 0.75, weight_max);
    let (cube_count, cube_dim) = config.launch_dims(rows, tokens);
    let (input, raw) = (input.clone(), raw.clone());
    let mut kernel = Kernel::new(
        name,
        format!("{workload}/4w/{}k", config.k_columns_per_stage()),
        &[out.clone()],
        move || unsafe {
            matmul_tensor_core_fp8::launch_unchecked::<Q, T, DenseActivations<f32>>(
                &out.client,
                cube_count.clone(),
                cube_dim,
                input.clone().into_tensor_arg().into(),
                PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None),
                out.clone().into_tensor_arg(),
                rows,
                cols,
                config,
                scales,
            )
        },
    );
    kernel.fp32_reference = Some(Box::new(reference));
    kernel
}

fn tensor_core_case<Q: QuantFormat, T: Float>(
    name: &'static str,
    workload: String,
    input: CubeTensor,
    raw: CubeTensor,
    out: CubeTensor,
    config: TensorCoreConfig,
) -> Kernel {
    let tokens = input.meta.shape()[0];
    let rows = out.meta.shape()[1];
    let cols = input.meta.shape()[1];
    let (cube_count, cube_dim) = config.launch_dims(rows, tokens);
    Kernel::new(name, workload, &[out.clone()], move || unsafe {
        // The fixture has complete packed rows and a grid matching the specialization.
        matmul_tensor_core::launch_unchecked::<Q, T, DenseActivations<f32>>(
            &out.client,
            cube_count.clone(),
            cube_dim,
            input.clone().into_tensor_arg().into(),
            PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None),
            out.clone().into_tensor_arg(),
            rows,
            cols,
            config,
        )
    })
}

fn tensor_core_split_k_cases<Q: QuantFormat, T: Float>(
    name: &'static str,
    workload: &str,
    fixture: &Fixture,
    input: &CubeTensor,
    raw: &CubeTensor,
    rows: usize,
) -> Vec<Kernel> {
    let tokens = input.meta.shape()[0];
    let columns = input.meta.shape()[1];
    let hardware = &fixture.client.properties().hardware;
    let config = TensorCoreConfig::new(WeightStaging::BlockShared, 4).with_k_tiles_per_stage(16);
    if hardware.max_units_per_cube.min(hardware.max_cube_dim.0) < 128
        || config.shared_weight_bytes() > hardware.max_shared_memory_size
    {
        return Vec::new();
    }
    let target_blocks_per_sm = 3;
    let auto_parts =
        config.split_k_parts(&fixture.client, rows, tokens, columns, target_blocks_per_sm);
    let max_parts = columns.div_ceil(config.k_columns_per_stage());
    let mut parts_to_bench = vec![2, 3, 4, 8, auto_parts];
    parts_to_bench.sort_unstable();
    parts_to_bench.dedup();
    parts_to_bench
        .into_iter()
        .filter(|parts| (2..=max_parts).contains(parts))
        .map(|parts| {
            let (grid, block) = config.split_k_launch_dims(rows, tokens, columns, parts);
            let reduction_grid = CubeCount::Static((rows * tokens).div_ceil(128) as u32, 1, 1);
            let reduction_block = CubeDim::new_1d(128);
            let partials = fixture.tensor(Shape::new([parts, tokens, rows]), DType::F32, None);
            let out = fixture.tensor(Shape::new([tokens, rows]), DType::F32, None);
            let input = input.clone();
            let raw = raw.clone();
            let mode = if parts == auto_parts { "/auto" } else { "" };
            Kernel::new(
                name,
                format!("{workload}/4w/256k/{parts}p{mode}"),
                &[out.clone()],
                move || unsafe {
                    // The grid, scratch shape and reduction agree on the number of partitions.
                    matmul_tensor_core_split_k::launch_unchecked::<Q, T, DenseActivations<f32>>(
                        &out.client,
                        grid.clone(),
                        block,
                        input.clone().into_tensor_arg().into(),
                        PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None),
                        partials.clone().into_tensor_arg(),
                        rows,
                        columns,
                        config,
                        parts,
                    );
                    reduce_tensor_core_split_k::launch_unchecked(
                        &out.client,
                        reduction_grid.clone(),
                        reduction_block,
                        partials.clone().into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        parts,
                    );
                },
            )
        })
        .collect()
}

fn routed_cases(fixture: &Fixture, cases: &mut Vec<Kernel>, plane: usize) {
    let (experts, selected) = (16, 8);
    for (kernel, name, format, rows, cols, expanded, fused, token_counts) in [
        (
            "routed_matmul",
            "q4_k",
            12,
            768,
            2048,
            false,
            false,
            &[1usize, 32][..],
        ),
        (
            "routed_matmul",
            "q6_k_expanded",
            14,
            2048,
            768,
            true,
            false,
            &[1, 32][..],
        ),
        (
            "routed_swiglu",
            "q4_k",
            12,
            768,
            2048,
            false,
            true,
            &[1][..],
        ),
    ] {
        let elements = experts * rows * cols;
        let make_typed_case = match format {
            12 => routed_typed_case::<Q4_K>,
            14 => routed_typed_case::<Q6_K>,
            _ => unreachable!(),
        };
        let packed = fixture.packed(elements, format, if fused { 17 } else { 23 });
        let up = fused.then(|| fixture.packed(elements, format, 29));
        for &tokens in token_counts {
            let input = fixture.floats(tokens * if expanded { selected } else { 1 }, cols);
            let ids = fixture.ids(tokens, selected, experts);
            let lookup = tables(&input);
            let out = fixture.tensor(Shape::new([tokens, selected, rows]), DType::F32, None);
            for tile_rows in [1, 2, 4] {
                cases.push(make_typed_case(
                    format!("{name}/{tokens}t/128t-{tile_rows}r"),
                    input.clone(),
                    packed.clone(),
                    up.clone(),
                    ids.clone(),
                    fixture.tensor(Shape::new([tokens, selected, rows]), DType::F32, None),
                    experts,
                    expanded,
                    plane,
                    tile_rows,
                ));
                if plane != 32 {
                    continue;
                }
                let (input, packed, up, lookup, ids, out) = (
                    input.clone(),
                    packed.clone(),
                    up.clone(),
                    lookup.clone(),
                    ids.clone(),
                    out.clone(),
                );
                let planes_per_cube = 4;
                let tiles = tokens * selected * rows.div_ceil(tile_rows);
                cases.push(Kernel::new(
                    kernel,
                    format!("{name}/{tokens}t/128t-{tile_rows}r"),
                    &[out.clone()],
                    move || {
                        // The fixture supplies complete packed experts, valid IDs,
                        // and one output for each token, expert and row.
                        unsafe {
                            routed_matmul(
                                &out.client,
                                grid(tiles.div_ceil(planes_per_cube)),
                                CubeDim::new_1d(128),
                                input.clone().into_tensor_arg(),
                                packed.clone().into_tensor_arg(),
                                up.as_ref()
                                    .map(|weight| weight.clone().into_tensor_arg())
                                    .into(),
                                lookup.clone().into_tensor_arg(),
                                ids.clone().into_tensor_arg(),
                                out.clone().into_tensor_arg(),
                                format,
                                format,
                                rows,
                                cols,
                                experts,
                                selected,
                                expanded,
                                planes_per_cube,
                                tile_rows,
                            );
                        }
                    },
                ));
            }
        }
    }
}

fn routed_typed_case<Q: QuantFormat>(
    workload: String,
    input: CubeTensor,
    raw: CubeTensor,
    up: Option<CubeTensor>,
    ids: CubeTensor,
    out: CubeTensor,
    experts: usize,
    expanded: bool,
    plane: usize,
    tile_rows: usize,
) -> Kernel {
    let columns = input.meta.shape()[1];
    let [tokens, selected, rows]: [usize; 3] = out.meta.shape().as_slice().try_into().unwrap();
    let count = grid((tokens * selected * rows.div_ceil(tile_rows)).div_ceil(128 / plane));
    let name = if up.is_some() {
        "routed_swiglu_typed"
    } else {
        "routed_matmul_typed"
    };
    Kernel::new(name, workload, &[out.clone()], move || unsafe {
        let block = CubeDim::new_1d(128);
        let input = input.clone().into_tensor_arg();
        let packed = PackedTensor::<Q>::from_bindings(raw.clone().into_tensor_arg(), None);
        let ids = ids.clone().into_tensor_arg();
        let output = out.clone().into_tensor_arg();
        if let Some(up) = &up {
            typed_routed_swiglu::launch_unchecked::<Q, Q, DenseActivations<f32>>(
                &out.client,
                count.clone(),
                block,
                input.into(),
                packed,
                PackedTensor::<Q>::from_bindings(up.clone().into_tensor_arg(), None),
                ids,
                output,
                rows,
                columns,
                experts,
                selected,
                tile_rows,
            );
        } else {
            typed_routed_matmul::launch_unchecked::<Q, DenseActivations<f32>>(
                &out.client,
                count.clone(),
                block,
                input.into(),
                packed,
                ids,
                output,
                rows,
                columns,
                experts,
                selected,
                expanded,
                tile_rows,
            );
        }
    })
}

fn q8_cases(fixture: &Fixture, plane: usize, paired: bool, cases: &mut Vec<Kernel>) {
    let (rows, cols) = (768, 2048);
    let q = fixture.packed(rows * cols, 8, 7);
    let k = fixture.packed(rows * cols, 8, 13);
    let v = fixture.packed(rows * cols, 8, 23);
    let q5 = paired.then(|| fixture.packed(rows * cols, 6, 19));
    for tokens in [1usize, 32] {
        let input = fixture.floats(tokens, cols);
        let output = || fixture.tensor(Shape::new([tokens, rows]), DType::F32, None);
        let tile = if tokens == 1 { 1 } else { 4 };
        let groups = (tokens.div_ceil(tile) * rows).div_ceil(128 / plane);
        for use_pair in [false, true].into_iter().filter(|&p| !p || paired) {
            let workload = format!(
                "q8_0/{tokens}t/{}",
                if use_pair { "paired" } else { "unpaired" }
            );
            let swiglu = output();
            let (x, gate, up) = (input.clone(), q.clone(), k.clone());
            cases.push(Kernel::new(
                "q8_swiglu",
                workload.clone(),
                &[swiglu.clone()],
                move || unsafe {
                    q8_swiglu(
                        &swiglu.client,
                        grid(groups),
                        CubeDim::new_1d(128),
                        x.clone().into_tensor_arg(),
                        gate.clone().into_tensor_arg(),
                        up.clone().into_tensor_arg(),
                        swiglu.clone().into_tensor_arg(),
                        rows,
                        cols,
                        tile,
                        use_pair,
                    )
                },
            ));
            let (oq, ok, ov) = (output(), output(), output());
            let (x, q, k, v) = (input.clone(), q.clone(), k.clone(), v.clone());
            cases.push(Kernel::new(
                "q8_three",
                workload,
                &[oq.clone(), ok.clone(), ov.clone()],
                move || unsafe {
                    q8_three(
                        &oq.client,
                        grid(groups * 3),
                        CubeDim::new_1d(128),
                        x.clone().into_tensor_arg(),
                        q.clone().into_tensor_arg(),
                        k.clone().into_tensor_arg(),
                        v.clone().into_tensor_arg(),
                        oq.clone().into_tensor_arg(),
                        ok.clone().into_tensor_arg(),
                        ov.clone().into_tensor_arg(),
                        rows,
                        rows,
                        rows,
                        cols,
                        tile,
                        use_pair,
                    )
                },
            ));
        }
        if let Some(q5) = &q5 {
            for (q5, raw, format) in [(true, q5, "q5_0"), (false, &q, "q8_0")] {
                let out = output();
                let (x, raw) = (input.clone(), raw.clone());
                cases.push(Kernel::new(
                    "matmul_block_pair_16",
                    format!("{format}/{tokens}t"),
                    &[out.clone()],
                    move || unsafe {
                        matmul_block_pair_16(
                            &out.client,
                            grid(groups),
                            CubeDim::new_1d(128),
                            x.clone().into_tensor_arg(),
                            raw.clone().into_tensor_arg(),
                            out.clone().into_tensor_arg(),
                            q5,
                            rows,
                            cols,
                            0,
                            tile,
                        )
                    },
                ));
            }
        }
    }
}
