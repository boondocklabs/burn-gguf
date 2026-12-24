//! Fuse the four-stream gate, average and residual injection scales for a batch of tokens.
use super::WIDTH;
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

pub(in super::super) fn combine(
    x: BurnTensor<2>,
    gate: BurnTensor<2>,
    inject: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let (out, scales) = Dispatch::qwen4_mix(
        x.into_dispatch(),
        gate.into_dispatch(),
        inject.into_dispatch(),
    );
    (
        BurnTensor::from_dispatch(out),
        BurnTensor::from_dispatch(scales),
    )
}

#[backend_extension(Cube, Fusion)]
trait MixBackend: burn::backend::Backend {
    #[fusion(meta = |x, _gate, inject| {
        let mut out=x.clone();
        out.shape=Shape::new([x.shape[0],WIDTH]);
        let mut scales=inject.clone();
        scales.shape=Shape::new([x.shape[0]*4,1]);
        (out,scales)
    })]
    fn qwen4_mix(
        x: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        inject: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl MixBackend for CubeBackend {
    fn qwen4_mix(x: CubeTensor, gate: CubeTensor, inject: CubeTensor) -> (CubeTensor, CubeTensor) {
        for t in [&x, &gate, &inject] {
            assert_eq!(t.dtype, DType::F32);
        }
        let tokens = x.meta.shape()[0];
        assert_eq!(x.meta.shape().as_slice(), [tokens, 4 * WIDTH]);
        assert_eq!(gate.meta.shape(), x.meta.shape());
        assert_eq!(inject.meta.shape().as_slice(), [tokens, 4]);
        let x = into_contiguous(x);
        let alloc = |dims: [usize; 2]| {
            let shape = Shape::new(dims);
            let handle = x.client.empty(shape.num_elements() * size_of::<f32>());
            CubeTensor::new_contiguous(
                x.client.clone(),
                x.device.clone(),
                shape,
                handle,
                DType::F32,
            )
        };
        let out = alloc([tokens, WIDTH]);
        let scales = alloc([tokens * 4, 1]);
        // The first four threads per token also compute residual scales.
        unsafe {
            mix_columns::launch_unchecked(
                &x.client,
                CubeCount::new_1d((tokens * WIDTH / 128) as u32),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                into_contiguous(gate).into_tensor_arg(),
                into_contiguous(inject).into_tensor_arg(),
                out.clone().into_tensor_arg(),
                scales.clone().into_tensor_arg(),
            );
        }
        (out, scales)
    }
}

#[cube(launch_unchecked)]
fn mix_columns(
    x: &Tensor<f32>,
    gate: &Tensor<f32>,
    inject: &Tensor<f32>,
    out: &mut Tensor<f32>,
    scales: &mut Tensor<f32>,
) {
    let i = ABSOLUTE_POS as usize;
    let token = i / WIDTH;
    let mut sum = 0f32;
    #[unroll]
    for row in 0usize..4 {
        let j = (token * 4 + row) * WIDTH + i % WIDTH;
        let g = 1f32 / (1f32 + (-gate[j]).exp());
        sum += x[j] * g;
    }
    out[i] = sum * 0.25f32;
    if i % WIDTH < 4 {
        let idx = token * 4 + i % WIDTH;
        scales[idx] = 2f32 / (1f32 + (-inject[idx] * 0.25f32).exp());
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn mixer_matches_unfused_cuda() {
    use burn::tensor::{Device, TensorData, activation};
    let d = Device::cuda(0);
    for tokens in [1usize, 7] {
        let input = |seed: usize| {
            BurnTensor::<2>::from_data(
                TensorData::new(
                    (0..tokens * 4 * WIDTH)
                        .map(|i| ((i * seed % 107) as f32 - 53.) / 8.)
                        .collect::<Vec<_>>(),
                    [tokens, 4 * WIDTH],
                ),
                &d,
            )
        };
        let x = input(29);
        let gate = input(13);
        let rows = x.clone().reshape([tokens * 4, WIDTH]);
        let gamma = gate.clone().slice([0..1, 0..4 * WIDTH]).reshape([4, WIDTH]);
        let normalize = |w| super::super::rms_fused(rows.clone(), &w).into_data();
        assert_eq!(
            normalize(gamma.clone()),
            normalize(gamma.repeat_dim(0, tokens))
        );
        let raw = BurnTensor::<2>::from_data([[-100f32, -2., 3., 100.]], &d).repeat_dim(0, tokens);
        let (mixed, scales) = combine(x.clone(), gate.clone(), raw.clone());
        let reference = (x * activation::sigmoid(gate))
            .reshape([tokens, 4, WIDTH])
            .mean_dim(1)
            .reshape([tokens, WIDTH]);
        let inject = activation::sigmoid(raw * 0.25).reshape([tokens * 4, 1]) * 2.;
        for (a, b) in [(mixed, reference), (scales, inject)] {
            assert_eq!(a.dims(), b.dims());
            let err: f32 = (a - b).abs().max().into_scalar();
            assert!(err < 2e-6, "error {err}");
        }
    }
}
