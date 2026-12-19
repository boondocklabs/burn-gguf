//! Fused CubeCL kernels for the Nano encoder's automatic path.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

pub(super) fn swiglu(
    gate: BurnTensor<2>,
    up: BurnTensor<2>,
    gate_bias: BurnTensor<1>,
    up_bias: BurnTensor<1>,
) -> BurnTensor<2> {
    BurnTensor::from_dispatch(Dispatch::nano_biased_swiglu(
        gate.into_dispatch(),
        up.into_dispatch(),
        gate_bias.into_dispatch(),
        up_bias.into_dispatch(),
    ))
}

pub(super) fn softmax(scores: BurnTensor<3>) -> BurnTensor<3> {
    BurnTensor::from_dispatch(Dispatch::nano_scaled_softmax(scores.into_dispatch()))
}

pub(super) fn convolution(
    x: BurnTensor<2>,
    kernel: BurnTensor<3>,
    bias: BurnTensor<1>,
    scale: BurnTensor<2>,
    shift: BurnTensor<2>,
) -> BurnTensor<2> {
    BurnTensor::from_dispatch(Dispatch::nano_convolution(
        x.into_dispatch(),
        kernel.into_dispatch(),
        bias.into_dispatch(),
        scale.into_dispatch(),
        shift.into_dispatch(),
    ))
}

#[backend_extension(Cube, Fusion)]
trait EncoderBackend: burn::backend::Backend {
    #[fusion(dtype = x, shape = Shape::new([x[0],768]))]
    fn nano_convolution(
        x: FloatTensor<Self>,
        kernel: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        shift: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = gate, shape = gate)]
    fn nano_biased_swiglu(
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        gate_bias: FloatTensor<Self>,
        up_bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = scores, shape = scores)]
    fn nano_scaled_softmax(scores: FloatTensor<Self>) -> FloatTensor<Self>;
}

fn output(x: &CubeTensor) -> CubeTensor {
    CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        x.meta.shape().clone(),
        x.client.empty(x.meta.num_elements() * 4),
        DType::F32,
    )
}

impl EncoderBackend for CubeBackend {
    fn nano_convolution(
        x: CubeTensor,
        kernel: CubeTensor,
        bias: CubeTensor,
        scale: CubeTensor,
        shift: CubeTensor,
    ) -> CubeTensor {
        let [x, kernel, bias, scale, shift] = [x, kernel, bias, scale, shift].map(into_contiguous);
        let seq = x.meta.shape()[0];
        assert_eq!(x.meta.shape().as_slice(), [seq, 1536]);
        assert_eq!(kernel.meta.shape().as_slice(), [768, 1, 9]);
        assert!(
            [&bias, &scale, &shift]
                .iter()
                .all(|t| t.meta.num_elements() == 768)
        );
        assert!(
            [&x, &kernel, &bias, &scale, &shift]
                .iter()
                .all(|t| t.dtype == DType::F32)
        );
        let out = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            Shape::new([seq, 768]),
            x.client.empty(seq * 768 * 4),
            DType::F32,
        );
        // One 16-frame by 32-channel tile per workgroup.
        unsafe {
            gated_depthwise::launch_unchecked(
                &x.client,
                CubeCount::new_1d((seq.div_ceil(16) * 24) as u32),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                kernel.into_tensor_arg(),
                bias.into_tensor_arg(),
                scale.into_tensor_arg(),
                shift.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                seq as u32,
            );
        }
        out
    }

    fn nano_biased_swiglu(
        gate: CubeTensor,
        up: CubeTensor,
        gate_bias: CubeTensor,
        up_bias: CubeTensor,
    ) -> CubeTensor {
        let [gate, up, gate_bias, up_bias] = [gate, up, gate_bias, up_bias].map(into_contiguous);
        assert_eq!(gate.meta.shape(), up.meta.shape());
        let width = gate.meta.shape()[1];
        assert!(width.is_multiple_of(4));
        assert_eq!(gate_bias.meta.shape().as_slice(), [width]);
        assert_eq!(up_bias.meta.shape(), gate_bias.meta.shape());
        assert!(
            [&gate, &up, &gate_bias, &up_bias]
                .iter()
                .all(|x| x.dtype == DType::F32)
        );
        let out = output(&gate);
        unsafe {
            biased_swiglu::launch_unchecked(
                &gate.client,
                CubeCount::new_1d((gate.meta.num_elements() / 4).div_ceil(128) as u32),
                CubeDim::new_1d(128),
                gate.clone().into_tensor_arg(),
                up.into_tensor_arg(),
                gate_bias.into_tensor_arg(),
                up_bias.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width / 4,
            );
        }
        out
    }

    fn nano_scaled_softmax(scores: CubeTensor) -> CubeTensor {
        let scores = into_contiguous(scores);
        assert_eq!(scores.dtype, DType::F32);
        let width = scores.meta.shape()[2];
        let rows = scores.meta.num_elements() / width;
        let plane = scores.client.properties().hardware.plane_size_max as usize;
        let out = output(&scores);
        // One plane per row. Keep the sequence length dynamic so new audio
        // lengths reuse the same compiled kernel.
        unsafe {
            scaled_softmax::launch_unchecked(
                &scores.client,
                CubeCount::new_1d(rows.div_ceil(128 / plane) as u32),
                CubeDim::new_1d(128),
                scores.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width as u32,
            );
        }
        out
    }
}

/// Apply the GLU before zero padding, then the nine-tap depthwise filter,
/// inference batch normalization and SiLU. Keep both projections time-major.
#[cube(launch_unchecked)]
fn gated_depthwise(
    x: &Tensor<f32>,
    kernel: &Tensor<f32>,
    bias: &Tensor<f32>,
    scale: &Tensor<f32>,
    shift: &Tensor<f32>,
    out: &mut Tensor<f32>,
    seq: u32,
) {
    let seq = seq as usize;
    let lane = UNIT_POS_X as usize % 32;
    let group = UNIT_POS_X as usize / 32;
    let channel = CUBE_POS_X as usize % 24 * 32 + lane;
    let start = CUBE_POS_X as usize / 24 * 16;
    let mut gated = Shared::<[f32]>::new_slice(768usize);
    // Share the four neighboring frames on each side of the tile.
    #[unroll]
    for i in 0usize..6 {
        let t = group + 4 * i;
        let mut value = 0.0f32;
        if start + t >= 4 && start + t < seq + 4 {
            let j = (start + t - 4) * 1536 + channel;
            value = x[j] * (1.0f32 / (1.0f32 + (-x[j + 768]).exp()));
        }
        gated[t * 32 + lane] = value;
    }
    sync_cube();
    #[unroll]
    for i in 0usize..4 {
        let t = group + 4 * i;
        if start + t < seq {
            let mut sum = 0.0f32;
            #[unroll]
            for k in 0usize..9 {
                sum += gated[(t + k) * 32 + lane] * kernel[channel * 9 + k];
            }
            let y = (sum + bias[channel]) * scale[channel] + shift[channel];
            out[(start + t) * 768 + channel] = y * (1.0f32 / (1.0f32 + (-y).exp()));
        }
    }
}

#[cube(launch_unchecked)]
fn biased_swiglu(
    gate: &Tensor<Vector<f32, Const<4>>>,
    up: &Tensor<Vector<f32, Const<4>>>,
    gate_bias: &Tensor<Vector<f32, Const<4>>>,
    up_bias: &Tensor<Vector<f32, Const<4>>>,
    out: &mut Tensor<Vector<f32, Const<4>>>,
    #[comptime] width: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        let j = i % width;
        let x = gate[i] + gate_bias[j];
        let sigmoid =
            Vector::<f32, Const<4>>::new(1.0) / (Vector::<f32, Const<4>>::new(1.0) + (-x).exp());
        out[i] = (x * sigmoid) * (up[i] + up_bias[j]);
    }
}

#[cube(launch_unchecked)]
fn scaled_softmax(scores: &Tensor<f32>, out: &mut Tensor<f32>, width: u32) {
    let width = width as usize;
    let plane = PLANE_DIM as usize;
    let row = ABSOLUTE_POS as usize / plane;
    let start = row * width;
    if start >= scores.len() {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let divisor = comptime!(96.0f32.sqrt());
    let mut maximum = f32::NEG_INFINITY.runtime();
    for j in range_stepped(lane, width, plane) {
        maximum = f32::max(maximum, scores[start + j]);
    }
    let maximum = plane_max(maximum) / divisor;
    let mut sum = 0.0f32;
    for j in range_stepped(lane, width, plane) {
        let value = (scores[start + j] / divisor - maximum).exp();
        out[start + j] = value;
        sum += value;
    }
    let total = plane_sum(sum);
    for j in range_stepped(lane, width, plane) {
        out[start + j] /= total;
    }
}

#[cfg(test)]
mod tests {
    use crate::model::{
        dense::{rope, rope_tables},
        transcribe::rotary,
    };
    use burn::tensor::{Device, Tensor, TensorData, activation};

    fn close<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) {
        assert_eq!(actual.dims(), expected.dims());
        let a = actual.into_data().try_to_vec::<f32>().unwrap();
        let b = expected.into_data().try_to_vec::<f32>().unwrap();
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 2e-5, "element {i}: {x} versus {y}");
        }
    }

    #[test]
    #[ignore = "requires a CubeCL device with fixed-width planes"]
    fn encoder_fusions_match_eager_operations() {
        let device = Device::default();
        assert!(rotary::supported(&device));
        let matrix = |rows: usize, width: usize, seed: usize| {
            let data = (0..rows * width)
                .map(|i| ((i * seed % 127) as f32 - 63.) / 71.)
                .collect::<Vec<_>>();
            Tensor::<2>::from_data(TensorData::new(data, [rows, width]), &device)
        };
        let x = matrix(7, 768, 11);
        let weight = matrix(1, 96, 17);
        let (cos, sin) = rope_tables(0, 7, 96, 10000., &device);
        let heads = x.clone().reshape([56, 96]);
        let y =
            heads.clone() / (heads.square().mean_dim(1) + 2.44140625e-10).sqrt() * weight.clone();
        close(
            rotary::encoder_heads(x, weight.reshape([96]), cos.clone(), sin.clone()),
            rope(y.reshape([1, 7, 8, 96]), cos, sin).reshape([7, 768]),
        );

        let gate = matrix(7, 2304, 11);
        let up = matrix(7, 2304, 19);
        let g = matrix(1, 2304, 3);
        let u = matrix(1, 2304, 7);
        close(
            super::swiglu(
                gate.clone(),
                up.clone(),
                g.clone().reshape([2304]),
                u.clone().reshape([2304]),
            ),
            activation::silu(gate + g) * (up + u),
        );
        for seq in [1, 16, 19] {
            let x = matrix(seq, 1536, 11);
            let kernel = matrix(768, 9, 5).reshape([768, 1, 9]);
            let bias = matrix(1, 768, 13).reshape([768]);
            let scale = matrix(1, 768, 17);
            let shift = matrix(1, 768, 19);
            let fused = super::convolution(
                x.clone(),
                kernel.clone(),
                bias.clone(),
                scale.clone(),
                shift.clone(),
            );
            let gated = x.clone().slice([0..seq, 0..768])
                * activation::sigmoid(x.slice([0..seq, 768..1536]));
            let filtered = burn::tensor::module::conv1d(
                gated.transpose().unsqueeze(),
                kernel,
                Some(bias),
                burn::tensor::ops::ConvOptions::new([1], [4], [1], 768),
            );
            close(
                fused,
                activation::silu(filtered.reshape([768, seq]).transpose() * scale + shift),
            );
        }
        for width in [1, 17, 65, 438] {
            let scores = matrix(9, width, 17).reshape([3, 3, width]) * 120.;
            close(
                super::softmax(scores.clone()),
                activation::softmax(scores / 96f32.sqrt(), 2),
            );
        }
    }
}
