//! CUDA normalization for North. Keep the reduction order independent
//! of whether Burn has seen the input shape before.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    nn::RmsNorm,
    tensor::{DType, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

const NORTH_WIDTH: usize = 2048;
const PLANE: usize = 32;
const VECTOR_WIDTH: usize = 4;
const STEPS: usize = NORTH_WIDTH / (PLANE * VECTOR_WIDTH);

pub(super) fn input_norm(x: BurnTensor<3>, norm: &RmsNorm) -> BurnTensor<3> {
    let [_, seq, width] = x.dims();
    if seq == 0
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
    // Fusion can materialize the squares on a cold call and contract them
    // into the sum on replay. Even a one-ULP difference can change routing.
    if width == NORTH_WIDTH && crate::kernel::capabilities::row_plane(&x.device()) == Some(PLANE) {
        return BurnTensor::from_dispatch(Dispatch::north_rms(
            x.into_dispatch(),
            gamma.into_dispatch(),
            norm.epsilon,
        ));
    }
    if seq < 32 {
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
    fn north_rms(x: FloatTensor<Self>, gamma: FloatTensor<Self>, epsilon: f64)
    -> FloatTensor<Self>;

    #[fusion(dtype = x, shape = x)]
    fn north_scale_rms(
        x: FloatTensor<Self>,
        rms: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

impl PrefillBackend for CubeBackend {
    fn north_rms(x: CubeTensor, gamma: CubeTensor, epsilon: f64) -> CubeTensor {
        // A contiguous view may still start at a scalar offset. The kernel
        // reads four floats per lane, so realign such views before launch.
        let aligned = |tensor: CubeTensor| {
            let tensor = into_contiguous(tensor);
            if tensor
                .handle
                .offset_start
                .unwrap_or_default()
                .is_multiple_of(16)
            {
                tensor
            } else {
                tensor.copy()
            }
        };
        let x = aligned(x);
        let gamma = aligned(gamma);
        let len = x.meta.num_elements();
        let out = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            x.meta.shape().clone(),
            x.client.empty(len * size_of::<f32>()),
            DType::F32,
        );
        let block = CubeDim::new_1d(128);
        if len == NORTH_WIDTH {
            // Safety: one block covers all 2048 elements exactly. The input
            // and weights are contiguous and the output is a fresh allocation.
            unsafe {
                rms_decode::launch_unchecked(
                    &x.client,
                    CubeCount::new_1d(1),
                    block,
                    x.clone().into_tensor_arg(),
                    gamma.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    epsilon as f32,
                );
            }
            return out;
        }
        let threads = len / NORTH_WIDTH * PLANE;
        // Each plane covers a complete row. Padded planes exit before loading.
        unsafe {
            rms_2048::launch_unchecked(
                &x.client,
                calculate_cube_count_elemwise(&x.client, threads, block),
                block,
                x.clone().into_tensor_arg(),
                gamma.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                epsilon as f32,
            );
        }
        out
    }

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

// One warp per component of the prefill float4 reduction. Keep only
// 16 scalars live per lane and preserve the FMA and plane reduction order.
#[cube(launch_unchecked)]
fn rms_decode(x: &Tensor<f32>, gamma: &Tensor<f32>, out: &mut Tensor<f32>, epsilon: f32) {
    let warp = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    // Coalesce the 16 loads/stores per lane. Transpose the 128 partial
    // sums only once, before reducing in the same order as float4 prefill.
    let base = UNIT_POS_X as usize;
    let mut partial = Shared::<[f32]>::new_slice(PLANE * VECTOR_WIDTH);
    let mut parts = Shared::<[f32]>::new_slice(VECTOR_WIDTH);
    let mut acc = 0.0f32;
    let mut values = Array::<f32>::new(STEPS);
    #[unroll]
    for i in 0..STEPS {
        let v = x[base + i * PLANE * VECTOR_WIDTH];
        values[i] = v;
        acc = fma(v, v, acc);
    }
    partial[base] = acc;
    sync_cube();
    let reduced = plane_sum(partial[lane * VECTOR_WIDTH + warp]);
    if lane == 0 {
        parts[warp] = reduced;
    }
    sync_cube();
    let mut sum = 0.0f32;
    #[unroll]
    for j in 0..VECTOR_WIDTH {
        sum += parts[j];
    }
    let rms = f32::sqrt(sum / comptime!(NORTH_WIDTH as f32) + epsilon);
    #[unroll]
    for i in 0..STEPS {
        let idx = base + i * PLANE * VECTOR_WIDTH;
        out[idx] = values[i] / rms * gamma[idx];
    }
}

// Match the fused FP32 reduction. Accumulate four strided sums per lane,
// reduce each across the plane, then add the four results in column order.
#[cube(launch_unchecked)]
fn rms_2048(x: &Tensor<f32>, gamma: &Tensor<f32>, out: &mut Tensor<f32>, epsilon: f32) {
    let row = ABSOLUTE_POS as usize / PLANE;
    if row >= x.len() / NORTH_WIDTH {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let x = x
        .as_slice()
        .as_vectorized()
        .with_vector_size::<Const<VECTOR_WIDTH>>();
    let gamma = gamma
        .as_slice()
        .as_vectorized()
        .with_vector_size::<Const<VECTOR_WIDTH>>();
    let len = out.len();
    let out = (&mut out[0..len])
        .as_vectorized_mut()
        .with_vector_size_mut::<Const<VECTOR_WIDTH>>();
    let base = row * (NORTH_WIDTH / VECTOR_WIDTH) + lane;
    let mut acc = Vector::<f32, Const<VECTOR_WIDTH>>::new(0.0f32);
    let mut values = Array::<Vector<f32, Const<VECTOR_WIDTH>>>::new(STEPS);
    #[unroll]
    for i in 0..STEPS {
        let v = x[base + i * PLANE];
        values[i] = v;
        acc = fma(v, v, acc);
    }
    let reduced = plane_sum(acc);
    let mut sum = 0.0f32;
    #[unroll]
    for j in 0..VECTOR_WIDTH {
        sum += reduced.extract(j);
    }
    let rms = Vector::new(f32::sqrt(sum / comptime!(NORTH_WIDTH as f32) + epsilon));
    #[unroll]
    for i in 0..STEPS {
        out[base + i * PLANE] = values[i] / rms * gamma[lane + i * PLANE];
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
    fn prefill_rms_is_exact_from_first_use_cuda() {
        let device = Device::cuda(0);
        let width = super::NORTH_WIDTH;
        let norm = RmsNormConfig::new(width).with_epsilon(1e-6).init(&device);
        let values = (0..1024 * width)
            .map(|i| ((i as u32).wrapping_mul(2654435761) as i32 as f32) / 1.0e9)
            .collect::<Vec<_>>();
        let x = Tensor::<3>::from_data(TensorData::new(values, [1, 1024, width]), &device);
        // A 4093-token prompt ends with 1021 rows. The same row must
        // normalize identically in either chunk, including the first call.
        let first = input_norm(x.clone(), &norm).into_data();
        for seq in [1, 2, 4, 8, 31, 1021, 1024, 1021] {
            let chunk = x.clone().slice([0..1, 0..seq, 0..width]);
            let actual = input_norm(chunk, &norm).into_data();
            assert!(
                actual.as_bytes() == &first.as_bytes()[..seq * width * size_of::<f32>()],
                "normalization changed for {seq} rows"
            );
        }
    }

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
        for (tokens, experts, count) in [
            (1, 128, 8),
            (2, 128, 8),
            (8, 128, 8),
            (128, 128, 8),
            (1024, 128, 8),
            (33, 65, 5),
        ] {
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
