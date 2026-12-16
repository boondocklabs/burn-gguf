//! Single-token top-8 routing over 128 expert probabilities on Apple Metal.
use burn::{
    backend::{
        Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use std::sync::OnceLock;

pub(super) fn topk(
    probabilities: BurnTensor<2>,
    count: usize,
) -> (BurnTensor<2>, BurnTensor<2, Int>) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if count == 8
        && probabilities.dims() == [1, 128]
        && probabilities.dtype() == DType::F32
        && !probabilities.is_autodiff()
        && crate::target::Target::of(&probabilities.device()) == crate::target::Target::Metal
        && !crate::packed::force_portable()
        && *ENABLED.get_or_init(|| std::env::var("NORTH_METAL_TOPK").as_deref() != Ok("0"))
    {
        let (weights, ids) = Dispatch::north_metal_topk(probabilities.into_dispatch());
        return (
            BurnTensor::from_dispatch(weights),
            BurnTensor::from_dispatch(ids),
        );
    }
    probabilities.topk_with_indices(count, 1)
}

#[backend_extension(Cube, Fusion)]
trait NorthMetalRouter: burn::backend::Backend {
    #[fusion(meta = |probabilities| {
        let mut weights = probabilities.clone();
        weights.shape[1] = 8;
        let mut ids = weights.clone();
        ids.dtype = DType::I32;
        (weights, ids)
    })]
    fn north_metal_topk(probabilities: FloatTensor<Self>) -> (FloatTensor<Self>, IntTensor<Self>);
}

impl NorthMetalRouter for CubeBackend {
    fn north_metal_topk(probabilities: CubeTensor) -> (CubeTensor, CubeTensor) {
        let probabilities = into_contiguous(probabilities);
        let output = |dtype| {
            CubeTensor::new_contiguous(
                probabilities.client.clone(),
                probabilities.device.clone(),
                Shape::new([1, 8]),
                probabilities.client.empty(8 * 4),
                dtype,
            )
        };
        let weights = output(DType::F32);
        let ids = output(DType::I32);
        // The dispatch caller validates the 128-score input. One SIMD group
        // writes exactly eight weights and expert IDs.
        unsafe {
            top8::launch_unchecked(
                &probabilities.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                probabilities.clone().into_tensor_arg(),
                weights.clone().into_tensor_arg(),
                ids.clone().into_tensor_arg(),
            );
        }
        (weights, ids)
    }
}

#[cube(launch_unchecked)]
fn top8(probabilities: &Tensor<f32>, weights: &mut Tensor<f32>, ids: &mut Tensor<i32>) {
    let lane = UNIT_POS_X as usize;
    let mut scores = Array::<f32>::new(4usize);
    #[unroll]
    for i in 0usize..4 {
        let score = probabilities[lane + i * 32];
        // Sigmoid's valid scores lie in [0, 1]. Skip NaNs and leave unused
        // ranks at -inf / -1, which downstream expert dispatch rejects.
        let is_nan = u32::reinterpret(score) & 0x7fffffff > 0x7f800000;
        scores[i] = select(is_nan, f32::NEG_INFINITY, score);
    }
    for rank in 0usize..8 {
        let mut local_score = f32::NEG_INFINITY.runtime();
        let mut local_expert = u32::MAX.runtime();
        // Increasing expert indices within the lane keep the first of any ties.
        #[unroll]
        for i in 0usize..4 {
            let score = scores[i];
            if score > local_score {
                local_score = score;
                local_expert = u32::cast_from(lane + i * 32);
            }
        }
        let best = plane_max(local_score);
        let winner = plane_min(select(local_score == best, local_expert, u32::MAX));
        if lane == 0 {
            ids[rank] = i32::reinterpret(winner);
            weights[rank] = if winner < 128 {
                probabilities[usize::cast_from(winner)]
            } else {
                best
            };
        }
        #[unroll]
        for i in 0usize..4 {
            if winner == u32::cast_from(lane + i * 32) {
                scores[i] = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, DeviceKind};

    fn route(input: BurnTensor<2>) -> (Vec<f32>, Vec<i32>) {
        let (weights, ids) = Dispatch::north_metal_topk(input.into_dispatch());
        (
            BurnTensor::<2>::from_dispatch(weights)
                .into_data()
                .try_to_vec()
                .unwrap(),
            BurnTensor::<2, Int>::from_dispatch(ids)
                .into_data()
                .try_to_vec()
                .unwrap(),
        )
    }

    #[test]
    #[ignore = "requires Metal"]
    fn metal_router_matches_generic_topk() {
        let device = Device::wgpu_msl(DeviceKind::DefaultDevice);
        for input in [
            std::array::from_fn(|i| ((i * 53) % 128) as f32 / 127.0),
            std::array::from_fn(|i| ((i * 29) % 7) as f32 / 6.0),
            [0.5; 128],
            [0.0; 128],
        ] {
            let p = BurnTensor::<2>::from_floats([input], &device);
            let (expected, expected_ids) = p.clone().topk_with_indices(8, 1);
            let (actual, actual_ids) = route(p);
            let expected = expected.into_data().try_to_vec::<f32>().unwrap();
            assert_eq!(
                actual.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                actual_ids,
                expected_ids.into_data().try_to_vec::<i32>().unwrap()
            );
        }
        let malformed: [f32; 128] =
            std::array::from_fn(|i| if i < 3 { i as f32 / 2.0 } else { f32::NAN });
        let (weights, ids) = route(BurnTensor::<2>::from_floats([malformed], &device));
        assert_eq!(ids, [2, 1, 0, -1, -1, -1, -1, -1]);
        assert_eq!(weights[..3], [1.0, 0.5, 0.0]);
        assert!(weights[3..].iter().all(|&x| x == f32::NEG_INFINITY));
    }
}
