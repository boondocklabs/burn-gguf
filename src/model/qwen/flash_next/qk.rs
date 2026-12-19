//! Prepare the Q, K, and gate tensors for single-token full attention.
use crate::model::turnsense_kernels::rms_scale;
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

const Q_HEADS: usize = 24;
const K_HEADS: usize = 2;
const WIDTH: usize = 256;
const WIDTH4: usize = WIDTH / 4;

pub(super) fn prepare(
    qg: BurnTensor<3>,
    k: BurnTensor<2>,
    q_weight: BurnTensor<2>,
    k_weight: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>, BurnTensor<2>) {
    let (q, k, gate) = Dispatch::flash_qk_decode(
        qg.into_dispatch(),
        k.into_dispatch(),
        q_weight.into_dispatch(),
        k_weight.into_dispatch(),
    );
    (
        BurnTensor::from_dispatch(q),
        BurnTensor::from_dispatch(k),
        BurnTensor::from_dispatch(gate),
    )
}

#[backend_extension(Cube, Fusion)]
trait FlashAttentionInput: burn::backend::Backend {
    #[fusion(meta = |qg, k, _q_weight, _k_weight| {
        let mut q = qg.clone();
        let mut key = k.clone();
        let mut gate = qg.clone();
        q.shape = Shape::new([Q_HEADS, WIDTH]);
        key.shape = Shape::new([K_HEADS, WIDTH]);
        gate.shape = Shape::new([1, Q_HEADS * WIDTH]);
        (q, key, gate)
    })]
    fn flash_qk_decode(
        qg: FloatTensor<Self>,
        k: FloatTensor<Self>,
        q_weight: FloatTensor<Self>,
        k_weight: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl FlashAttentionInput for CubeBackend {
    fn flash_qk_decode(
        qg: CubeTensor,
        k: CubeTensor,
        q_weight: CubeTensor,
        k_weight: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        assert_eq!(qg.meta.shape().as_slice(), [1, Q_HEADS, 2 * WIDTH]);
        assert_eq!(k.meta.shape().as_slice(), [1, K_HEADS * WIDTH]);
        for weight in [&q_weight, &k_weight] {
            assert_eq!(weight.meta.shape().as_slice(), [1, WIDTH]);
        }
        for tensor in [&qg, &k, &q_weight, &k_weight] {
            assert_eq!(tensor.dtype, DType::F32);
        }
        let qg = into_contiguous(qg);
        let k = into_contiguous(k);
        let allocate = |dims| {
            let shape = Shape::new(dims);
            let handle = qg.client.empty(shape.num_elements() * size_of::<f32>());
            CubeTensor::new_contiguous(
                qg.client.clone(),
                qg.device.clone(),
                shape,
                handle,
                DType::F32,
            )
        };
        let q = allocate([Q_HEADS, WIDTH]);
        let key = allocate([K_HEADS, WIDTH]);
        let gate = allocate([1, Q_HEADS * WIDTH]);
        // Each 32-lane plane owns a head. Partial final blocks have no work after head 25.
        unsafe {
            flash_qk_epilogue::launch_unchecked(
                &qg.client,
                CubeCount::Static((Q_HEADS + K_HEADS).div_ceil(4) as u32, 1, 1),
                CubeDim::new_1d(128),
                qg.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                into_contiguous(q_weight).into_tensor_arg(),
                into_contiguous(k_weight).into_tensor_arg(),
                q.clone().into_tensor_arg(),
                key.clone().into_tensor_arg(),
                gate.clone().into_tensor_arg(),
            );
        }
        (q, key, gate)
    }
}

#[cube(launch_unchecked)]
fn flash_qk_epilogue(
    qg: &Tensor<Vector<f32, Const<4>>>,
    k: &Tensor<Vector<f32, Const<4>>>,
    q_weight: &Tensor<Vector<f32, Const<4>>>,
    k_weight: &Tensor<Vector<f32, Const<4>>>,
    q: &mut Tensor<Vector<f32, Const<4>>>,
    key: &mut Tensor<Vector<f32, Const<4>>>,
    gate: &mut Tensor<Vector<f32, Const<4>>>,
) {
    let head = CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_PLANE as usize;
    if head < Q_HEADS {
        let base = head * WIDTH4 * 2;
        let lo = qg[base + lane];
        let hi = qg[base + lane + 32];
        let scale = rms_scale(lo * lo + hi * hi, 1e-6, WIDTH4);
        let scale = Vector::<f32, Const<4>>::new(scale);
        let out = head * WIDTH4 + lane;
        q[out] = (lo * scale) * q_weight[lane];
        q[out + 32] = (hi * scale) * q_weight[lane + 32];
        gate[out] = qg[base + lane + WIDTH4];
        gate[out + 32] = qg[base + lane + WIDTH4 + 32];
    } else if head < Q_HEADS + K_HEADS {
        let base = (head - Q_HEADS) * WIDTH4 + lane;
        let lo = k[base];
        let hi = k[base + 32];
        let scale = rms_scale(lo * lo + hi * hi, 1e-6, WIDTH4);
        let scale = Vector::<f32, Const<4>>::new(scale);
        key[base] = (lo * scale) * k_weight[lane];
        key[base + 32] = (hi * scale) * k_weight[lane + 32];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    #[ignore = "requires 32-lane CubeCL planes"]
    fn fused_heads_match_separate_normalization_and_gate() {
        let device = Device::default();
        assert_eq!(crate::kernel::capabilities::row_plane(&device), Some(32));
        let input = |rows: usize, cols: usize, seed: usize| {
            let values = (0..rows * cols)
                .map(|i: usize| ((i * seed % 113) as f32 - 56.0) / 37.0)
                .collect::<Vec<_>>();
            BurnTensor::<2>::from_data(TensorData::new(values, [rows, cols]), &device)
        };
        let qg = input(Q_HEADS, 2 * WIDTH, 17);
        let k = input(K_HEADS, WIDTH, 29);
        let qw = input(1, WIDTH, 13);
        let kw = input(1, WIDTH, 5);
        let (query, key, gate) = prepare(
            qg.clone().reshape([1, Q_HEADS, 2 * WIDTH]),
            k.clone().reshape([1, K_HEADS * WIDTH]),
            qw.clone(),
            kw.clone(),
        );
        let q = qg.clone().slice([0..Q_HEADS, 0..WIDTH]);
        let expected_gate = qg
            .slice([0..Q_HEADS, WIDTH..2 * WIDTH])
            .reshape([1, Q_HEADS * WIDTH]);
        assert_eq!(
            gate.into_data().as_bytes(),
            expected_gate.into_data().as_bytes()
        );
        for (actual, expected) in [
            (query, super::super::rms(q, &qw)),
            (key, super::super::rms(k, &kw)),
        ] {
            let error: f32 = (actual - expected).abs().max().into_scalar();
            assert!(error < 1e-5, "maximum normalization error {error}");
        }
    }
}
