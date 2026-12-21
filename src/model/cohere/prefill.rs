//! Preserve Burn's RMS reduction and square root. Fuse only the final division
//! and scaling so rounding stays consistent with the unfused path.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    nn::RmsNorm,
    tensor::{DType, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

pub(super) fn input_norm(x: BurnTensor<3>, norm: &RmsNorm) -> BurnTensor<3> {
    let [_, seq, width] = x.dims();
    if seq < 32
        || x.is_autodiff()
        || x.dtype() != DType::F32
        || crate::target::Target::of(&x.device()) != crate::target::Target::Cuda
    {
        return norm.forward(x);
    }
    let gamma = norm.gamma.val();
    if gamma.dtype() != DType::F32 || gamma.dims() != [width] {
        return norm.forward(x);
    }
    let rms = (x.clone().cast(DType::F32).square().mean_dim(2) + norm.epsilon).sqrt();
    BurnTensor::from_dispatch(Dispatch::north_scale_rms(
        x.into_dispatch(),
        rms.into_dispatch(),
        gamma.into_dispatch(),
    ))
}

#[backend_extension(Cube, Fusion)]
trait PrefillBackend: burn::backend::Backend {
    #[fusion(dtype = x, shape = x)]
    fn north_scale_rms(
        x: FloatTensor<Self>,
        rms: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

impl PrefillBackend for CubeBackend {
    fn north_scale_rms(x: CubeTensor, rms: CubeTensor, gamma: CubeTensor) -> CubeTensor {
        let x = into_contiguous(x);
        let rms = into_contiguous(rms);
        let gamma = into_contiguous(gamma);
        let width = gamma.meta.num_elements();
        let len = x.meta.num_elements();
        assert_eq!(rms.meta.num_elements() * width, len);
        let out = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            x.meta.shape().clone(),
            x.client.empty(len * 4),
            DType::F32,
        );
        let block = CubeDim::new_1d(256);
        unsafe {
            scale_rms::launch_unchecked(
                &x.client,
                calculate_cube_count_elemwise(&x.client, len, block),
                block,
                x.clone().into_tensor_arg(),
                rms.into_tensor_arg(),
                gamma.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width,
            );
        }
        out
    }
}

#[cube(launch_unchecked)]
fn scale_rms(
    x: &Tensor<f32>,
    rms: &Tensor<f32>,
    gamma: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] width: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        out[i] = (x[i] / rms[i / width]) * gamma[i % width];
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::input_norm;
    use crate::kernel::attention::{sigmoid_topk, topk};
    use burn::{
        nn::RmsNormConfig,
        tensor::{Device, Tensor, TensorData, activation},
    };

    #[test]
    #[ignore = "requires CUDA"]
    fn prefill_scale_matches_burn_cuda() {
        let device = Device::cuda(0);
        for (batch, seq, width) in [(1, 128, 2048), (1, 1024, 2048), (2, 33, 129), (1, 32, 256)] {
            let mut norm = RmsNormConfig::new(width).with_epsilon(1e-6).init(&device);
            let values = (0..batch * seq * width)
                .map(|i| ((i as u32).wrapping_mul(2654435761) as i32 as f32) / 1.0e9)
                .collect::<Vec<_>>();
            let x = Tensor::<3>::from_data(TensorData::new(values, [batch, seq, width]), &device);
            // Use nonuniform weights as in a loaded model.
            norm.gamma = burn::module::Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(
                    (0..width)
                        .map(|i| (i % 29) as f32 / 17.)
                        .collect::<Vec<_>>(),
                    [width],
                ),
                &device,
            ));
            // Burn may select a different reduction after the first use
            // of a shape. Compare both paths after warmup, retaining x for
            // the residual connection just as NorthBlock does.
            let _ = norm.forward(x.clone()).into_data();
            let expected = norm.forward(x.clone()).into_data();
            let actual = input_norm(x.clone(), &norm).into_data();
            assert!(
                actual.as_bytes() == expected.as_bytes(),
                "shape {batch} x {seq} x {width}"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn prefill_sigmoid_topk_matches_burn_cuda() {
        let device = Device::cuda(0);
        for (tokens, experts, count) in [(128, 128, 8), (1024, 128, 8), (33, 65, 5)] {
            let values = (0..tokens * experts)
                .map(|i| match i % 257 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2..=5 => 90. + (i % 3) as f32,
                    _ => ((i as u32).wrapping_mul(2654435761) as i32 as f32) / 2.0e9,
                })
                .collect::<Vec<_>>();
            let x = Tensor::<2>::from_data(TensorData::new(values, [tokens, experts]), &device);
            let (w, id) = topk(activation::sigmoid(x.clone()), count);
            let expected = (w.into_data(), id.into_data());
            let (w, id) = sigmoid_topk(x, count);
            assert_eq!(id.into_data().as_bytes(), expected.1.as_bytes());
            assert_eq!(w.into_data().as_bytes(), expected.0.as_bytes());
        }
    }
}
