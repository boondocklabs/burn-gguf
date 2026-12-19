use super::ActivationInput;
use crate::quantized_format::{PackedTensor, QuantFormat};
use cmma::{LdMatrixForm, MatrixIdent, MmaDefinition};
use cubecl::{
    client::Client,
    ir::features::{MmaConfig, Plane},
    prelude::*,
};

pub const TENSOR_CORE_ROWS: usize = 16;
pub const TENSOR_CORE_TOKENS: usize = 8;
const K_TILE: usize = 16;
const WEIGHT_TILE_ELEMENTS: usize = TENSOR_CORE_ROWS * K_TILE;
pub(super) const WARP_SIZE: usize = 32;

/// How each output block supplies decoded weights to the tensor cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightStaging {
    Registers,
    WarpShared,
    BlockShared,
}

/// Compile-time configuration of the tensor-core workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorCoreConfig {
    pub(super) staging: WeightStaging,
    pub(super) warps_per_block: usize,
    k_tiles_per_stage: usize,
    fuse_swiglu: bool,
}

impl TensorCoreConfig {
    pub fn new(staging: WeightStaging, warps_per_block: usize) -> Self {
        assert!((1..=32).contains(&warps_per_block));
        Self {
            staging,
            warps_per_block,
            k_tiles_per_stage: 1,
            fuse_swiglu: false,
        }
    }

    /// Set how many 16-column MMA slices a block decodes before synchronizing.
    pub fn with_k_tiles_per_stage(mut self, tiles: usize) -> Self {
        assert!(self.staging == WeightStaging::BlockShared);
        assert!((1..=usize::MAX / (WEIGHT_TILE_ELEMENTS * 2)).contains(&tiles));
        self.k_tiles_per_stage = tiles;
        self
    }

    /// Apply the gate to the up projection in the epilogue when K is unsplit.
    pub(crate) fn with_fused_swiglu(mut self) -> Self {
        self.fuse_swiglu = true;
        self
    }

    pub const fn k_columns_per_stage(self) -> usize {
        self.k_tiles_per_stage * K_TILE
    }

    /// Bytes of shared weight storage for the FP16 and BF16 specializations.
    pub fn shared_weight_bytes(self) -> usize {
        let tiles = match self.staging {
            WeightStaging::Registers => 0,
            WeightStaging::WarpShared => self.warps_per_block,
            WeightStaging::BlockShared => self.k_tiles_per_stage,
        };
        tiles * WEIGHT_TILE_ELEMENTS * 2
    }

    /// Grid and workgroup dimensions for this specialization.
    pub fn launch_dims(self, rows: usize, tokens: usize) -> (CubeCount, CubeDim) {
        self.grid(self.output_blocks(rows, tokens))
    }

    /// Target the given blocks per SM when the direct grid cannot fill the device.
    /// Each partition gets at least one staging step. Devices without an SM count
    /// use one part.
    pub fn split_k_parts(
        self,
        client: &Client,
        rows: usize,
        tokens: usize,
        columns: usize,
        target_blocks_per_sm: usize,
    ) -> usize {
        let blocks = self.output_blocks(rows, tokens);
        let stages = columns.div_ceil(self.k_columns_per_stage());
        if self.staging != WeightStaging::BlockShared || blocks == 0 {
            return 1;
        }
        let sms = client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(0) as usize;
        if blocks >= sms {
            return 1;
        }
        sms.saturating_mul(target_blocks_per_sm)
            .div_ceil(blocks)
            .clamp(1, stages.max(1))
    }

    /// Launch dimensions for writing independent FP32 output planes.
    pub fn split_k_launch_dims(
        self,
        rows: usize,
        tokens: usize,
        columns: usize,
        parts: usize,
    ) -> (CubeCount, CubeDim) {
        assert_eq!(self.staging, WeightStaging::BlockShared);
        assert!((2..=columns.div_ceil(self.k_columns_per_stage())).contains(&parts));
        self.grid(self.output_blocks(rows, tokens) * parts)
    }

    /// One output row tile per route and K partition.
    pub fn routed_launch_dims(
        self,
        rows: usize,
        routes: usize,
        columns: usize,
        parts: usize,
    ) -> (CubeCount, CubeDim) {
        assert_eq!(self.staging, WeightStaging::BlockShared);
        assert!((1..=columns.div_ceil(self.k_columns_per_stage())).contains(&parts));
        self.grid(rows.div_ceil(TENSOR_CORE_ROWS) * routes * parts)
    }

    fn output_blocks(self, rows: usize, tokens: usize) -> usize {
        let row_tiles = rows.div_ceil(TENSOR_CORE_ROWS);
        if self.staging == WeightStaging::BlockShared {
            row_tiles * tokens.div_ceil(self.warps_per_block * TENSOR_CORE_TOKENS)
        } else {
            (row_tiles * tokens.div_ceil(TENSOR_CORE_TOKENS)).div_ceil(self.warps_per_block)
        }
    }

    fn grid(self, blocks: usize) -> (CubeCount, CubeDim) {
        let blocks = blocks.max(1);
        let x = blocks.div_ceil(blocks.div_ceil(65535));
        let grid = CubeCount::Static(x as u32, blocks.div_ceil(x) as u32, 1);
        let block = CubeDim::new_1d((self.warps_per_block * WARP_SIZE) as u32);
        (grid, block)
    }
}

/// Whether the device supports this kernel's warp shape and operand type.
pub fn supports_matmul_tensor_core<T: CubeElement>(client: &Client) -> bool {
    let hardware = &client.properties().hardware;
    hardware.plane_size_min as usize == WARP_SIZE
        && hardware.plane_size_max as usize == WARP_SIZE
        && client.features().matmul.mma.contains(&MmaConfig {
            a_type: T::cube_type(),
            b_type: T::cube_type(),
            cd_type: f32::cube_type(),
            m: TENSOR_CORE_ROWS as u32,
            n: TENSOR_CORE_TOKENS as u32,
            k: K_TILE as u32,
        })
}

/// Whether the device also supports warp synchronization and shared matrix loads.
pub fn supports_shared_matmul_tensor_core<T: CubeElement>(client: &Client) -> bool {
    let features = client.features();
    supports_matmul_tensor_core::<T>(client)
        && features.plane.contains(Plane::Sync)
        && features.matmul.ldmatrix.contains(&T::cube_type())
        && features
            .matmul
            .ldmatrix_forms
            .contains(&LdMatrixForm::M8N8B16)
}

/// Packed matmul with FP16 or BF16 operands and FP32 accumulators and output.
///
/// Like [`super::matmul`], input is contiguous `[tokens, columns]` and
/// output is contiguous FP32 `[tokens, rows]`. Each 32-lane subgroup computes
/// a 16-row by 8-token tile. With `BlockShared`, one workgroup covers one
/// 16-row tile and `8 * warps_per_block` tokens. Use
/// [`TensorCoreConfig::launch_dims`] and check [`supports_matmul_tensor_core`]
/// for the chosen type. Shared modes require [`supports_shared_matmul_tensor_core`].
#[cube(launch, launch_unchecked)]
pub fn matmul_tensor_core<Q: QuantFormat, T: Float, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] config: TensorCoreConfig,
) {
    matmul_tiles::<Q, Q, T, A>(
        input,
        packed,
        output,
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        false,
        0usize,
        0usize,
        false,
        rows,
        columns,
        config,
        1usize,
    );
}

/// Write FP32 partial sums into contiguous scratch storage [parts, tokens, rows].
/// Use block-shared staging and the grid from TensorCoreConfig::split_k_launch_dims,
/// then sum the planes with reduce_tensor_core_split_k.
#[cube(launch, launch_unchecked)]
pub fn matmul_tensor_core_split_k<Q: QuantFormat, T: Float, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    partials: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] config: TensorCoreConfig,
    #[comptime] parts: usize,
) {
    comptime!(assert!(
        config.staging == WeightStaging::BlockShared
            && parts >= 2
            && parts <= columns.div_ceil(config.k_columns_per_stage())
    ));
    matmul_tiles::<Q, Q, T, A>(
        input,
        packed,
        partials,
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        false,
        0usize,
        0usize,
        false,
        rows,
        columns,
        config,
        parts,
    );
}

/// Tensor-core expert projection over contiguous route IDs [tokens, selected].
/// With multiple partitions, output is contiguous [parts, tokens, selected, rows].
#[cube(launch, launch_unchecked)]
pub fn routed_matmul_tensor_core<Q: QuantFormat, T: Float, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    ids: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] config: TensorCoreConfig,
    #[comptime] parts: usize,
) {
    comptime!(assert!(
        config.staging == WeightStaging::BlockShared
            && selected > 0
            && parts > 0
            && parts <= columns.div_ceil(config.k_columns_per_stage())
    ));
    matmul_tiles::<Q, Q, T, A>(
        input,
        packed,
        output,
        ComptimeOption::Some(ids),
        ComptimeOption::new_None(),
        false,
        experts,
        selected,
        expanded,
        rows,
        columns,
        config,
        parts,
    );
}

/// A routed tensor-core launch with optional fused gate/up staging.
/// With grouping enabled, routes are the schedule from group_expert_routes.
/// Dual projections write gate parts followed by up parts.
#[cube(launch, launch_unchecked)]
pub fn routed_tensor_core<Q: QuantFormat, U: QuantFormat, T: Float, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    up: ComptimeOption<&PackedTensor<U>>,
    routes: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] grouped: bool,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] config: TensorCoreConfig,
    #[comptime] parts: usize,
) {
    comptime!(assert!(
        config.staging == WeightStaging::BlockShared
            && selected > 0
            && parts > 0
            && parts <= columns.div_ceil(config.k_columns_per_stage())
    ));
    matmul_tiles::<Q, U, T, A>(
        input,
        packed,
        output,
        ComptimeOption::Some(routes),
        up,
        grouped,
        experts,
        selected,
        expanded,
        rows,
        columns,
        config,
        parts,
    );
}

/// Sum the FP32 split-K planes. Launch one thread per output element.
#[cube(launch, launch_unchecked)]
pub fn reduce_tensor_core_split_k(
    partials: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] parts: usize,
) {
    let index = ABSOLUTE_POS as usize;
    let elements = output.len();
    if index < elements {
        output[index] = sum_parts(partials, index, elements, parts);
    }
}

/// Combine the split gate and up projections and apply SwiGLU in FP32.
#[cube(launch, launch_unchecked)]
pub fn reduce_tensor_core_swiglu(
    partials: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] parts: usize,
) {
    let index = ABSOLUTE_POS as usize;
    let elements = output.len();
    if index < elements {
        let gate = sum_parts(partials, index, elements, parts);
        let up = sum_parts(partials, index + parts * elements, elements, parts);
        output[index] = (gate / (1.0f32 + (-gate).exp())) * up;
    }
}

#[cube]
fn sum_parts(
    partials: &Tensor<f32>,
    index: usize,
    elements: usize,
    #[comptime] parts: usize,
) -> f32 {
    let mut sum = partials[index];
    for part in 1..parts {
        sum += partials[part * elements + index];
    }
    sum
}

#[cube]
fn matmul_tiles<Q: QuantFormat, U: QuantFormat, T: Float, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    routes: ComptimeOption<&Tensor<i32>>,
    up: ComptimeOption<&PackedTensor<U>>,
    #[comptime] grouped: bool,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] config: TensorCoreConfig,
    #[comptime] parts: usize,
) {
    comptime!(assert!(rows > 0));
    let staging = comptime!(config.staging);
    let planes = comptime!(config.warps_per_block);
    let block_shared = comptime!(staging == WeightStaging::BlockShared);
    let stage_tiles = comptime!(config.k_tiles_per_stage);
    let stage_columns = comptime!(stage_tiles * K_TILE);
    if CUBE_DIM as usize != comptime!(planes * WARP_SIZE) {
        terminate!();
    }
    let row_tiles = comptime!(rows.div_ceil(TENSOR_CORE_ROWS));
    let plane = PLANE_POS as usize;
    let part = CUBE_POS % parts;
    let block = CUBE_POS / parts;
    let tile = if comptime!(block_shared) {
        block
    } else {
        block * planes + plane
    };
    let first_row = (tile % row_tiles) * TENSOR_CORE_ROWS;
    let routed = comptime!(routes.is_some());
    let fused = comptime!(up.is_some());
    let fuse_swiglu = comptime!(fused && parts == 1 && config.fuse_swiglu);
    let staging_buffers = comptime!(if fused { 2 } else { 1 });
    let outputs = comptime!(if fused && !fuse_swiglu { 2 } else { 1 });
    let tokens = output.len() / comptime!(outputs * parts * rows);
    let token_tile = tile / row_tiles;
    let mut first_group_token = token_tile;
    let mut output_end = tokens;
    let mut order_base = 0usize;
    let mut expert = 0usize;
    if comptime!(grouped) {
        let schedule = routes.unwrap();
        if token_tile >= usize::cast_from(schedule[0]) {
            terminate!();
        }
        let base = 1 + token_tile * 3;
        expert = usize::cast_from(schedule[base]);
        first_group_token = usize::cast_from(schedule[base + 1]);
        output_end = first_group_token + usize::cast_from(schedule[base + 2]);
        order_base = schedule.len() - tokens;
    } else {
        if comptime!(!routed) {
            first_group_token = token_tile * TENSOR_CORE_TOKENS;
            if comptime!(block_shared) {
                first_group_token *= planes;
            }
        }
        if first_group_token >= tokens {
            terminate!();
        }
        if comptime!(routed) {
            expert = usize::cast_from(routes.unwrap()[first_group_token]);
            output_end = first_group_token + 1;
        }
    }

    let output_stride = tokens * rows;
    if comptime!(routed) && expert >= experts {
        // Invalid IDs have their own bin. Write NaNs for each original route.
        let mut index = UNIT_POS as usize;
        while index < (output_end - first_group_token) * TENSOR_CORE_ROWS {
            let row = first_row + index % TENSOR_CORE_ROWS;
            if comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows {
                let token = route_index(
                    routes,
                    order_base,
                    first_group_token + index / TENSOR_CORE_ROWS,
                    grouped,
                );
                let at = (part * tokens + token) * rows + row;
                output[at] = f32::reinterpret(0x7fc00000u32);
                if comptime!(fused && !fuse_swiglu) {
                    output[parts * output_stride + at] = f32::reinterpret(0x7fc00000u32);
                }
            }
            index += planes * WARP_SIZE;
        }
        terminate!();
    }
    let weight_offset = expert * comptime!(rows * columns);
    let first_token = if comptime!(block_shared) {
        first_group_token + plane * TENSOR_CORE_TOKENS
    } else {
        first_group_token
    };
    let mut input_start = first_token;
    let mut input_end = output_end;
    if comptime!(routed && !grouped) {
        input_start = if comptime!(expanded) {
            first_group_token
        } else {
            first_group_token / selected
        };
        input_end = input_start + 1;
    }
    let input_divisor = comptime!(if grouped && !expanded { selected } else { 1 });
    let active = first_token < output_end;

    let mma = MmaDefinition::<T, T, f32>::new(TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, K_TILE);
    let a_width = mma.vector_size(MatrixIdent::A);
    let c_width = mma.vector_size(MatrixIdent::Accumulator);
    let a_elements = mma.elems_per_lane(MatrixIdent::A);
    let c_elements = mma.elems_per_lane(MatrixIdent::Accumulator);
    let size!(NA) = a_width;
    let size!(NC) = c_width;
    let a_count = comptime!(a_elements / a_width);
    let c_count = comptime!(c_elements / c_width);
    let mut weights = Array::<Vector<T, NA>>::new(a_count);
    let mut accum = Array::<Vector<f32, NC>>::new(c_count);
    let mut up_accum = Array::<Vector<f32, NC>>::new(c_count);
    #[unroll]
    for i in 0..c_count {
        accum[i] = Vector::new(0.0f32);
        if comptime!(fused) {
            up_accum[i] = Vector::new(0.0f32);
        }
    }

    let b_elements = mma.elems_per_lane(MatrixIdent::B);
    let mut input_offsets = Array::<usize>::new(b_elements);
    #[unroll]
    for i in 0..b_elements {
        let (_, token) = mma.position_of_nth(UNIT_POS_PLANE, i as u32, MatrixIdent::B);
        let token = input_start + token as usize;
        input_offsets[i] = 0usize;
        if token < input_end {
            let row = route_index(routes, order_base, token, grouped) / input_divisor;
            // Zero marks masked lanes without requiring a separate predicate array.
            input_offsets[i] = row * columns + 1;
        }
    }

    let lane = UNIT_POS_PLANE;
    let mut first_column = 0usize;
    let mut end_column = usize::cast_from(columns);
    if comptime!(parts > 1) {
        let stages = comptime!(columns.div_ceil(stage_columns));
        first_column = (part * stages / parts) * stage_columns;
        end_column = ((part + 1) * stages / parts) * stage_columns;
    }
    let stage_elements = comptime!(stage_tiles * WEIGHT_TILE_ELEMENTS);
    while first_column < end_column {
        if comptime!(block_shared) {
            let mut stage = Shared::<[T]>::new_aligned_slice(
                comptime!(stage_elements * staging_buffers),
                16usize,
            );
            stage_block_weights(
                packed,
                &mut stage[0..stage_elements],
                first_row,
                weight_offset,
                first_column,
                rows,
                columns,
                stage_tiles,
                planes,
            );
            if comptime!(fused) {
                stage_block_weights(
                    up.unwrap(),
                    &mut stage[stage_elements..stage_elements * 2],
                    first_row,
                    weight_offset,
                    first_column,
                    rows,
                    columns,
                    stage_tiles,
                    planes,
                );
            }
            sync_cube();
            if active {
                let mut step = 0usize;
                while step < stage_tiles {
                    let column = first_column + step * K_TILE;
                    if comptime!(columns % stage_columns == 0) || column < columns {
                        load_weight_fragment(
                            &mma,
                            stage.as_slice(),
                            &mut weights,
                            step * WEIGHT_TILE_ELEMENTS,
                        );
                        accumulate::<T, NA, NC, A>(
                            &mma,
                            &weights,
                            &mut accum,
                            &mut up_accum,
                            ComptimeOption::Some(stage.as_slice()),
                            stage_elements + step * WEIGHT_TILE_ELEMENTS,
                            input,
                            &input_offsets,
                            column,
                            fused,
                            a_count,
                            columns,
                        );
                    }
                    step += 1;
                }
            }
            // Every warp must finish reading before the stage can be overwritten.
            if first_column + stage_columns < end_column {
                sync_cube();
            }
        } else {
            if comptime!(staging == WeightStaging::WarpShared) {
                load_warp_shared_weights(
                    &mma,
                    packed,
                    &mut weights,
                    first_row,
                    first_column,
                    rows,
                    columns,
                    planes,
                );
            } else {
                #[unroll]
                for i in 0..a_count {
                    let mut register = Vector::empty();
                    #[unroll]
                    for j in 0..a_width {
                        let (row, k) =
                            mma.position_of_nth(lane, (i * a_width + j) as u32, MatrixIdent::A);
                        register.insert(
                            j,
                            decode_weight::<Q, T>(
                                packed,
                                first_row + row as usize,
                                first_column + k as usize,
                                rows,
                                columns,
                                K_TILE,
                            ),
                        );
                    }
                    weights[i] = register;
                }
            }
            accumulate::<T, NA, NC, A>(
                &mma,
                &weights,
                &mut accum,
                &mut up_accum,
                ComptimeOption::new_None(),
                0usize,
                input,
                &input_offsets,
                first_column,
                false,
                a_count,
                columns,
            );
        }
        first_column += stage_columns;
    }

    #[unroll]
    for i in 0..c_count {
        #[unroll]
        for j in 0..c_width {
            let (row, token) =
                mma.position_of_nth(lane, (i * c_width + j) as u32, MatrixIdent::Accumulator);
            let row = first_row + row as usize;
            let token = first_token + token as usize;
            if token < output_end && (comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows) {
                let token = route_index(routes, order_base, token, grouped);
                let at = (part * tokens + token) * rows + row;
                let gate = accum[i].extract(j);
                if comptime!(fuse_swiglu) {
                    output[at] = (gate / (1.0f32 + (-gate).exp())) * up_accum[i].extract(j);
                } else {
                    output[at] = gate;
                    if comptime!(fused) {
                        output[parts * output_stride + at] = up_accum[i].extract(j);
                    }
                }
            }
        }
    }
}

#[cube]
fn decode_weight<Q: QuantFormat, T: Float>(
    packed: &PackedTensor<Q>,
    row: usize,
    column: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] staged_columns: usize,
) -> T {
    // A partial block stage may have valid complete MMA slices and one tail.
    if (comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows)
        && (comptime!(columns % staged_columns == 0) || column < columns)
    {
        packed.dequantize::<T>(row * columns + column)
    } else {
        T::cast_from(0.0f32)
    }
}

#[cube]
fn stage_block_weights<Q: QuantFormat, T: Float>(
    packed: &PackedTensor<Q>,
    stage: &mut [T],
    first_row: usize,
    weight_offset: usize,
    first_column: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] stage_tiles: usize,
    #[comptime] planes: usize,
) {
    // Each MMA slice keeps the same 16x16 layout and shared-memory row stride.
    let packet = comptime!(if columns.is_multiple_of(4) { 4 } else { 1 });
    let stride = comptime!(planes * WARP_SIZE * packet);
    // This layout gives each lane eight independent four-value packets.
    // Unroll four at a time to overlap loads while limiting register use.
    let group = comptime!(if stage_tiles == 16 && planes == 4 && packet == 4 {
        4usize
    } else {
        1usize
    });
    let mut base = UNIT_POS as usize * packet;
    while base < stage_tiles * WEIGHT_TILE_ELEMENTS {
        #[unroll]
        for offset in 0usize..group {
            let index = base + offset * stride;
            let tile = index / WEIGHT_TILE_ELEMENTS;
            let within = index % WEIGHT_TILE_ELEMENTS;
            let row = first_row + within / K_TILE;
            let column = first_column + tile * K_TILE + within % K_TILE;
            if (comptime!(rows % TENSOR_CORE_ROWS == 0) || row < rows)
                && (comptime!(columns % (stage_tiles * K_TILE) == 0) || column < columns)
            {
                let source = weight_offset + row * columns + column;
                if comptime!(packet == 4) {
                    let values = packed.dequantize_range_comptime::<T, 4>(source);
                    #[unroll]
                    for i in 0..4 {
                        stage[index + i] = values.extract(i);
                    }
                } else {
                    stage[index] = packed.dequantize::<T>(source);
                }
            } else {
                #[unroll]
                for i in 0..packet {
                    stage[index + i] = T::cast_from(0.0f32);
                }
            }
        }
        base += stride * group;
    }
}

#[cube]
fn load_warp_shared_weights<Q: QuantFormat, T: Float, N: Size>(
    mma: &MmaDefinition<T, T, f32>,
    packed: &PackedTensor<Q>,
    fragment: &mut Array<Vector<T, N>>,
    first_row: usize,
    first_column: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
) {
    let mut stage =
        Shared::<[T]>::new_aligned_slice(comptime!(planes * WEIGHT_TILE_ELEMENTS), 16usize);
    let base = PLANE_POS as usize * WEIGHT_TILE_ELEMENTS;
    let mut index = UNIT_POS_PLANE as usize;
    while index < WEIGHT_TILE_ELEMENTS {
        let row = first_row + index / K_TILE;
        let column = first_column + index % K_TILE;
        stage[base + index] = decode_weight::<Q, T>(packed, row, column, rows, columns, K_TILE);
        index += WARP_SIZE;
    }
    sync_plane();
    load_weight_fragment(mma, stage.as_slice(), fragment, base);
    sync_plane();
}

#[cube]
fn load_weight_fragment<T: Float, N: Size>(
    mma: &MmaDefinition<T, T, f32>,
    stage: &[T],
    fragment: &mut Array<Vector<T, N>>,
    base: usize,
) {
    // The four 8x8 matrices are ordered top-left, bottom-left, top-right, bottom-right.
    let lane = UNIT_POS_PLANE as usize;
    let start = base + (lane % 16) * K_TILE + (lane / 16) * 8;
    mma.load_matrix_inplace(
        &stage[start..start + 8],
        fragment,
        MatrixIdent::A,
        4usize,
        false,
    );
}

#[cube]
fn route_index(
    routes: ComptimeOption<&Tensor<i32>>,
    order_base: usize,
    token: usize,
    #[comptime] grouped: bool,
) -> usize {
    let mut index = token;
    if comptime!(grouped) {
        index = usize::cast_from(routes.unwrap()[order_base + token]);
    }
    index
}

#[cube]
fn accumulate<T: Float, NA: Size, NC: Size, A: ActivationInput>(
    mma: &MmaDefinition<T, T, f32>,
    weights: &Array<Vector<T, NA>>,
    accum: &mut Array<Vector<f32, NC>>,
    up_accum: &mut Array<Vector<f32, NC>>,
    stage: ComptimeOption<&[T]>,
    up_offset: usize,
    input: &A,
    input_offsets: &Array<usize>,
    first_column: usize,
    #[comptime] fused: bool,
    #[comptime] a_count: usize,
    #[comptime] columns: usize,
) {
    let width = mma.vector_size(MatrixIdent::B);
    let elements = mma.elems_per_lane(MatrixIdent::B);
    let size!(NB) = width;
    let count = comptime!(elements / width);
    let mut activations = Array::<Vector<T, NB>>::new(count);
    #[unroll]
    for i in 0..count {
        let mut register = Vector::empty();
        #[unroll]
        for j in 0..width {
            let element = i * width + j;
            let (k, _) = mma.position_of_nth(UNIT_POS_PLANE, element as u32, MatrixIdent::B);
            let offset = input_offsets[element];
            let column = first_column + k as usize;
            let mut value = T::cast_from(0.0f32);
            if offset != 0 && (comptime!(columns % K_TILE == 0) || column < columns) {
                value = A::load::<T>(input, offset - 1 + column);
            }
            register.insert(j, value);
        }
        activations[i] = register;
    }
    mma.execute_inplace(weights, &activations, accum);
    if comptime!(fused) {
        let mut up_weights = Array::<Vector<T, NA>>::new(a_count);
        load_weight_fragment(mma, stage.unwrap(), &mut up_weights, up_offset);
        mma.execute_inplace(&up_weights, &activations, up_accum);
    }
}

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
    use half::{bf16, f16};

    const ROWS: usize = 19;
    const TOKENS: usize = 35;
    const COLUMNS: usize = 512;

    fn check<Q: QuantFormat + GgufFormat, T: Float + CubeElement>(
        device: &cubecl::Device,
        bytes: &[u8],
        round: impl Fn(f32) -> f32,
    ) {
        let client = device.client();
        assert!(supports_shared_matmul_tensor_core::<T>(&client));
        let input: Vec<f32> = (0..TOKENS * COLUMNS)
            .map(|i| ((i * 13 % 113) as f32 - 56.0) / 47.0)
            .collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
        let weights = decode_tensor(bytes, Shape::new([ROWS, COLUMNS]), Q::GGML_TYPE)
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let tensor = |shape, dtype, bytes: &[u8]| {
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                client.create_from_slice(bytes),
                dtype,
            )
        };
        let input_gpu = tensor(Shape::new([TOKENS, COLUMNS]), DType::F32, &input_bytes);
        let packed = tensor(Shape::new([bytes.len()]), DType::U8, bytes);
        let unwritten = f32::NAN.to_le_bytes().repeat(TOKENS * ROWS);
        let block_shared = TensorCoreConfig::new(WeightStaging::BlockShared, 4);
        for (config, parts) in [
            TensorCoreConfig::new(WeightStaging::Registers, 4),
            TensorCoreConfig::new(WeightStaging::WarpShared, 4),
            TensorCoreConfig::new(WeightStaging::BlockShared, 1),
            TensorCoreConfig::new(WeightStaging::BlockShared, 2),
            block_shared,
            block_shared.with_k_tiles_per_stage(2),
            block_shared.with_k_tiles_per_stage(3),
            block_shared.with_k_tiles_per_stage(4),
            block_shared.with_k_tiles_per_stage(8),
            block_shared.with_k_tiles_per_stage(16),
        ]
        .into_iter()
        .map(|config| (config, 1))
        .chain([
            (block_shared.with_k_tiles_per_stage(3), 3),
            (block_shared.with_k_tiles_per_stage(4), 8),
            (block_shared.with_k_tiles_per_stage(8), 2),
            (block_shared.with_k_tiles_per_stage(16), 2),
        ]) {
            let output = tensor(Shape::new([TOKENS, ROWS]), DType::F32, &unwritten);
            let input_arg = input_gpu.clone().into_tensor_arg();
            let packed_arg =
                PackedTensor::<Q>::from_bindings(packed.clone().into_tensor_arg(), None);
            if parts == 1 {
                let (grid, block) = config.launch_dims(ROWS, TOKENS);
                matmul_tensor_core::launch::<Q, T, DenseActivations<f32>>(
                    &client,
                    grid,
                    block,
                    input_arg.into(),
                    packed_arg,
                    output.clone().into_tensor_arg(),
                    ROWS,
                    COLUMNS,
                    config,
                );
            } else {
                let partials = tensor(
                    Shape::new([parts, TOKENS, ROWS]),
                    DType::F32,
                    &unwritten.repeat(parts),
                );
                let (grid, block) = config.split_k_launch_dims(ROWS, TOKENS, COLUMNS, parts);
                matmul_tensor_core_split_k::launch::<Q, T, DenseActivations<f32>>(
                    &client,
                    grid,
                    block,
                    input_arg.into(),
                    packed_arg,
                    partials.clone().into_tensor_arg(),
                    ROWS,
                    COLUMNS,
                    config,
                    parts,
                );
                reduce_tensor_core_split_k::launch(
                    &client,
                    CubeCount::Static((TOKENS * ROWS).div_ceil(128) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    partials.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    parts,
                );
            }

            let results = client.read_one(output.handle).unwrap();
            assert_eq!(results.len(), TOKENS * ROWS * 4);
            for (index, bytes) in results.chunks_exact(4).enumerate() {
                let token = index / ROWS;
                let row = index % ROWS;
                let (expected, magnitude) = (0..COLUMNS).fold((0.0, 0.0), |(sum, magnitude), k| {
                    let product = f64::from(round(input[token * COLUMNS + k]))
                        * f64::from(round(weights[row * COLUMNS + k]));
                    (sum + product, magnitude + product.abs())
                });
                let actual = f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
                assert!(
                    (expected - actual).abs() <= 5e-6 * magnitude + 1e-6,
                    "{:?} {:?} {config:?} {parts} parts token {token} row {row}: expected {expected}, got {actual}",
                    Q::GGML_TYPE,
                    T::cube_type(),
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA with FP16 and BF16 MMA and shared matrix loads"]
    fn tensor_core_matmul_matches_rounded_reference_cuda() {
        let device = cubecl::Device::cuda(0).unwrap();
        let blocks = ROWS * COLUMNS / 256;
        let mut q4 = quant_fixture(4).0.repeat(blocks.div_ceil(3));
        q4.truncate(blocks * 144);
        let mut q6 = new_quant_fixture(14, 210);
        q6.truncate(blocks * 210);
        for (i, block) in q6.chunks_exact_mut(210).enumerate() {
            let factor = f16::from_f32((i as f32 - 14.0) / 128.0);
            block[208..210].copy_from_slice(&factor.to_le_bytes());
        }
        let to_f16 = |x| f16::from_f32(x).to_f32();
        let to_bf16 = |x| bf16::from_f32(x).to_f32();
        check::<Q4_K, f16>(&device, &q4, to_f16);
        check::<Q4_K, bf16>(&device, &q4, to_bf16);
        check::<Q6_K, f16>(&device, &q6, to_f16);
        check::<Q6_K, bf16>(&device, &q6, to_bf16);
    }
}
