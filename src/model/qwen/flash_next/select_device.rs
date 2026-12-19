use burn::{
    backend::{
        Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::{Tensor as CubeTensorView, *};

const THREADS: u32 = 256;
pub(super) fn supported(device: &burn::tensor::Device) -> bool {
    use crate::kernel::capabilities::{client, workgroup};
    use cubecl::ir::{ElemType, Type, UIntKind, features::AtomicUsage};
    client(device).is_some_and(|c| {
        let atomic = c
            .properties()
            .shared_atomic_type_usage(Type::atomic(ElemType::UInt(UIntKind::U32)));
        workgroup(&c, THREADS, (256 + 2) * 4)
            && atomic.contains(AtomicUsage::LoadStore)
            && atomic.contains(AtomicUsage::Add)
    })
}

pub(super) fn select(scores: BurnTensor<2>, end: usize) -> BurnTensor<1, Int> {
    BurnTensor::from_dispatch(Dispatch::flash_qsa_select(scores.into_dispatch(), end))
}

pub(super) fn select_blocks(scores: BurnTensor<2>, position: usize) -> BurnTensor<2, Int> {
    BurnTensor::from_dispatch(Dispatch::flash_qsa_select_blocks(
        scores.into_dispatch(),
        position,
    ))
}

#[backend_extension(Cube, Fusion)]
trait SelectBackend: burn::backend::Backend {
    #[fusion(meta = |scores, end| {
        let mut out = scores.clone();
        out.shape = Shape::new([2048 + *end % 4]);
        out.dtype = DType::I32;
        out
    })]
    fn flash_qsa_select(scores: FloatTensor<Self>, end: usize) -> IntTensor<Self>;

    #[fusion(meta = |scores, _position| {
        let mut out = scores.clone();
        out.shape = Shape::new([scores.shape[0], 512]);
        out.dtype = DType::I32;
        out
    })]
    fn flash_qsa_select_blocks(scores: FloatTensor<Self>, position: usize) -> IntTensor<Self>;
}

impl SelectBackend for burn_cubecl::CubeBackend {
    fn flash_qsa_select(scores: CubeTensor, end: usize) -> CubeTensor {
        let scores = into_contiguous(scores);
        assert_eq!(scores.dtype, DType::F32);
        assert_eq!(scores.meta.shape().as_slice(), [1, end / 4]);
        assert!((513..=1024).contains(&(end / 4)));
        let count = 2048 + end % 4;
        let output = CubeTensor::new_contiguous(
            scores.client.clone(),
            scores.device.clone(),
            Shape::new([count]),
            scores.client.empty(count * 4),
            DType::I32,
        );
        unsafe {
            select_causal::launch_unchecked(
                &scores.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(THREADS),
                scores.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                end / 4,
                end - 1,
                true,
            );
        }
        output
    }

    fn flash_qsa_select_blocks(scores: CubeTensor, position: usize) -> CubeTensor {
        let scores = into_contiguous(scores);
        assert_eq!(scores.dtype, DType::F32);
        let [rows, blocks]: [usize; 2] = scores.meta.shape().as_slice().try_into().unwrap();
        assert!(rows > 0 && (position + 1) / 4 >= 512 && (position + rows) / 4 <= blocks);
        let output = CubeTensor::new_contiguous(
            scores.client.clone(),
            scores.device.clone(),
            Shape::new([rows, 512]),
            scores.client.empty(rows * 512 * 4),
            DType::I32,
        );
        unsafe {
            select_causal::launch_unchecked(
                &scores.client,
                CubeCount::new_1d(rows as u32),
                CubeDim::new_1d(THREADS),
                scores.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                blocks,
                position,
                false,
            );
        }
        output
    }
}

/// Same bit order as f32::total_cmp, including signed zero and NaNs.
#[cube]
fn score_key(score: f32) -> u32 {
    let bits = u32::reinterpret(score);
    bits ^ cubecl::prelude::select(bits & 0x80000000u32 != 0, 0xffffffffu32, 0x80000000u32)
}

#[cube(launch_unchecked)]
fn select_causal(
    scores: &CubeTensorView<f32>,
    output: &mut CubeTensorView<i32>,
    columns: usize,
    position: usize,
    #[comptime] expand_tokens: bool,
) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let end = position + row + 1;
    let complete = end / 4;
    let histogram = Shared::<[Atomic<u32>]>::new_slice(256usize);
    let mut boundary = Shared::<[u32]>::new_slice(2usize);
    let mut mask = 0u32;
    if lane == 0 {
        boundary[0] = 0;
        boundary[1] = 512;
    }
    sync_cube();
    // Refine the threshold one byte at a time. Remaining counts the ties
    // at the final threshold that belong to the top 512.
    for pass in 0..4 {
        let shift = u32::cast_from(24 - 8 * pass);
        histogram[lane].store(0u32);
        sync_cube();
        let threshold = boundary[0];
        for index in range_stepped(lane, complete, 256usize) {
            let key = score_key(scores[row * columns + index]);
            if (key & mask) == threshold {
                histogram[usize::cast_from((key >> shift) & 255)].fetch_add(1u32);
            }
        }
        sync_cube();
        if lane == 0 {
            let mut remaining = boundary[1];
            for bin in 0..256 {
                let candidate = 255 - bin;
                let count = histogram[candidate].load();
                if remaining <= count {
                    boundary[0] = threshold | (u32::cast_from(candidate) << shift);
                    break;
                }
                remaining -= count;
            }
            boundary[1] = remaining;
        }
        mask |= 255u32 << shift;
        sync_cube();
    }

    if lane == 0 {
        let threshold = boundary[0];
        let mut ties = boundary[1];
        let mut written = 0usize;
        // The chronological scan also breaks equal-score ties by block ID.
        for block in 0..complete {
            let key = score_key(scores[row * columns + block]);
            let tie = key == threshold && ties != 0;
            if key > threshold || tie {
                if comptime!(expand_tokens) {
                    #[unroll]
                    for i in 0..4 {
                        output[4 * written + i] = i32::cast_from(4 * block + i);
                    }
                } else {
                    output[row * 512 + written] = i32::cast_from(block);
                }
                written += 1;
                if tie {
                    ties -= 1;
                }
            }
        }
        if comptime!(expand_tokens) {
            for i in 0..end % 4 {
                output[2048 + i] = i32::cast_from(4 * complete + i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    #[ignore = "requires CubeCL with shared u32 atomics"]
    fn causal_block_selection_matches_total_order() {
        let device = Device::default();
        assert!(supported(&device));
        for (rows, position) in [(5, 2051usize), (32, 32736)] {
            let columns = (position + rows) / 4;
            let mut data = Vec::with_capacity(rows * columns);
            let mut reference = Vec::with_capacity(rows * 512);
            for row in 0..rows {
                let end = (position + row + 1) / 4;
                let scores: Vec<_> = (0..columns)
                    .map(|i| {
                        if i >= end {
                            f32::INFINITY
                        } else {
                            match row % 4 {
                                0 => 1.0,
                                1 => ((i * 31) % 37) as f32,
                                2 => {
                                    [0.0, -0.0, f32::NAN, f32::NEG_INFINITY, 1.0, -f32::NAN][i % 6]
                                }
                                _ => ((i * 2077 + 587) % 16381) as f32,
                            }
                        }
                    })
                    .collect();
                let mut indices: Vec<_> = (0..end).collect();
                indices.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                indices.truncate(512);
                indices.sort_unstable();
                reference.extend(indices.into_iter().map(|id| id as i32));
                data.extend(scores);
            }
            let scores =
                BurnTensor::<2>::from_data(TensorData::new(data, [rows, columns]), &device);
            let result = select_blocks(scores, position)
                .to_data()
                .try_to_vec::<i32>()
                .unwrap();
            assert_eq!(reference, result, "position={position}");
        }
    }
}
