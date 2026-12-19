//! Feed greedy predictions back into a captured Nano step on the same stream.
use burn::{
    backend::{Dispatch, backend_extension, tensor::IntTensor},
    tensor::{DType, Int, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::*;

use super::LIMIT;

pub(super) fn advance(
    next: BurnTensor<2, Int>,
    token: BurnTensor<2, Int>,
    position: BurnTensor<1, Int>,
    history: BurnTensor<1, Int>,
    prompt_len: usize,
) -> BurnTensor<1, Int> {
    BurnTensor::from_dispatch(Dispatch::nano_advance(
        next.into_dispatch(),
        token.into_dispatch(),
        position.into_dispatch(),
        history.into_dispatch(),
        prompt_len,
    ))
}

#[backend_extension(Cube, Fusion)]
trait FeedbackBackend: burn::backend::Backend {
    #[fusion(dtype = history, shape = history)]
    fn nano_advance(
        next: IntTensor<Self>,
        token: IntTensor<Self>,
        position: IntTensor<Self>,
        history: IntTensor<Self>,
        prompt_len: usize,
    ) -> IntTensor<Self>;
}

impl FeedbackBackend for CubeBackend {
    fn nano_advance(
        next: CubeTensor,
        token: CubeTensor,
        position: CubeTensor,
        history: CubeTensor,
        prompt_len: usize,
    ) -> CubeTensor {
        for t in [&next, &token, &position, &history] {
            assert_eq!(t.dtype, DType::I32);
            assert!(t.is_contiguous());
        }
        assert_eq!(history.meta.num_elements(), LIMIT);
        // All four tensors are private to the clip. One thread owns the
        // feedback state and each replay follows the previous one in order.
        unsafe {
            advance_step::launch_unchecked(
                &history.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                next.into_tensor_arg(),
                token.into_tensor_arg(),
                position.into_tensor_arg(),
                history.clone().into_tensor_arg(),
                prompt_len as i32,
            );
        }
        history
    }
}

#[cube(launch_unchecked)]
fn advance_step(
    next: &Tensor<i32>,
    token: &mut Tensor<i32>,
    position: &mut Tensor<i32>,
    history: &mut Tensor<i32>,
    prompt_len: i32,
) {
    let p = position[0] + 1;
    let index = usize::cast_from(p);
    if index < LIMIT {
        if p >= prompt_len {
            history[index] = next[0];
        }
        token[0] = history[index];
        position[0] = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, IntDType};

    #[test]
    #[ignore = "requires a CubeCL device"]
    fn feedback_uses_prompt_then_predictions_and_bounds_the_last_slot() {
        let device = Device::default();
        let mut ids = [0i32; LIMIT];
        ids[1] = 42;
        let mut history = BurnTensor::<1, Int>::from_data(ids, &device).cast(IntDType::I32);
        let token = BurnTensor::<2, Int>::from_data([[1i32]], &device).cast(IntDType::I32);
        let position = BurnTensor::<1, Int>::from_data([0i32], &device).cast(IntDType::I32);
        let next = BurnTensor::<2, Int>::from_data([[73i32]], &device).cast(IntDType::I32);
        for (pos, expected) in [(1, 42), (2, 73)] {
            history = advance(next.clone(), token.clone(), position.clone(), history, 2);
            assert_eq!(
                history.clone().into_data().as_slice::<i32>().unwrap()[pos],
                expected
            );
            assert_eq!(token.clone().into_scalar::<i64>(), i64::from(expected));
            assert_eq!(position.clone().into_scalar::<i64>(), pos as i64);
        }
        let (token, position) =
            crate::kernel::attention::refresh_inputs(token, position, 7, LIMIT - 2);
        history = advance(next, token.clone(), position.clone(), history, 2);
        assert_eq!(
            history.into_data().as_slice::<i32>().unwrap()[LIMIT - 1],
            73
        );
        assert_eq!(position.into_scalar::<i64>(), (LIMIT - 1) as i64);
        assert_eq!(token.into_scalar::<i64>(), 73);
    }
}
