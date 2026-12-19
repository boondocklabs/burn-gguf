//! A CubeCL plane per Nano decoder head. Fuse Q/K RMSNorm, split-half RoPE and
//! insertion of the four new KV heads into the fixed-size decode cache.
use burn::{
    backend::{
        Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

pub(super) const LIMIT: usize = 512;
pub(super) type Pair = (BurnTensor<4>, BurnTensor<4>);

// The RMSNorm and attention reductions require one fixed-width plane.
// Each lane handles a whole number of pairs from the two 64-element halves.
pub(super) fn supported(device: &burn::tensor::Device) -> bool {
    if device.is_autodiff() || !crate::kernel::attention::supports_gqa(device, 128) {
        return false;
    }
    let burn::backend::DispatchDevice::Cube(cube) = device.as_dispatch() else {
        return false;
    };
    matches!(
        cube.client().properties().hardware.plane_size_max,
        16 | 32 | 64
    )
}

pub(super) fn append(
    q: BurnTensor<2>,
    k: BurnTensor<2>,
    v: BurnTensor<2>,
    q_scale: BurnTensor<1>,
    k_scale: BurnTensor<1>,
    cache: &Pair,
    phases: BurnTensor<2>,
    pos: BurnTensor<1, Int>,
) -> (BurnTensor<3>, Pair) {
    let (q, k, v) = Dispatch::nano_append(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        q_scale.into_dispatch(),
        k_scale.into_dispatch(),
        cache.0.clone().into_dispatch(),
        cache.1.clone().into_dispatch(),
        phases.into_dispatch(),
        pos.into_dispatch(),
    );
    (
        BurnTensor::<2>::from_dispatch(q).reshape([1, 1, 1024]),
        (BurnTensor::from_dispatch(k), BurnTensor::from_dispatch(v)),
    )
}

/// Normalize each of the eight 96-wide encoder heads and apply split-half RoPE.
pub(super) fn encoder_heads(
    x: BurnTensor<2>,
    weight: BurnTensor<1>,
    cos: BurnTensor<4>,
    sin: BurnTensor<4>,
) -> BurnTensor<2> {
    BurnTensor::from_dispatch(Dispatch::nano_encoder_heads(
        x.into_dispatch(),
        weight.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
    ))
}

#[backend_extension(Cube, Fusion)]
trait NanoBackend: burn::backend::Backend {
    #[fusion(dtype = x, shape = x)]
    fn nano_encoder_heads(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|q,_k,_v,_qw,_kw,keys,values,_phases,_pos|(q.clone(),keys.clone(),values.clone()))]
    fn nano_append(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        qw: FloatTensor<Self>,
        kw: FloatTensor<Self>,
        keys: FloatTensor<Self>,
        values: FloatTensor<Self>,
        phases: FloatTensor<Self>,
        pos: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl NanoBackend for CubeBackend {
    fn nano_encoder_heads(
        x: CubeTensor,
        weight: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
    ) -> CubeTensor {
        let [x, weight, cos, sin] = [x, weight, cos, sin].map(into_contiguous);
        let seq = x.meta.shape()[0];
        assert_eq!(x.meta.shape().as_slice(), [seq, 768]);
        assert_eq!(weight.meta.shape().as_slice(), [96]);
        assert_eq!(cos.meta.shape().as_slice(), [1, seq, 1, 48]);
        assert_eq!(sin.meta.shape(), cos.meta.shape());
        assert!(
            [&x, &weight, &cos, &sin]
                .iter()
                .all(|t| t.dtype == DType::F32)
        );
        let out = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            x.meta.shape().clone(),
            x.client.empty(x.meta.num_elements() * 4),
            DType::F32,
        );
        let plane = x.client.properties().hardware.plane_size_max as usize;
        // Auto requires fixed planes of 16, 32 or 64 lanes. Each plane
        // consumes one head, with one phase table shared by all eight.
        unsafe {
            normalize_rotate_encoder::launch_unchecked(
                &x.client,
                CubeCount::new_1d((seq * 8 / (128 / plane)) as u32),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                weight.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }

    fn nano_append(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        qw: CubeTensor,
        kw: CubeTensor,
        keys: CubeTensor,
        values: CubeTensor,
        phases: CubeTensor,
        pos: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [q, k, v, qw, kw, phases] = [q, k, v, qw, kw, phases].map(into_contiguous);
        assert_eq!(q.meta.shape().as_slice(), [1, 1024]);
        assert_eq!(k.meta.shape().as_slice(), [1, 512]);
        assert_eq!(v.meta.shape(), k.meta.shape());
        assert_eq!(qw.meta.shape().as_slice(), [128]);
        assert_eq!(kw.meta.shape(), qw.meta.shape());
        assert_eq!(keys.meta.shape().as_slice(), [1, 4, LIMIT, 128]);
        assert_eq!(values.meta.shape(), keys.meta.shape());
        assert_eq!(phases.meta.shape().as_slice(), [LIMIT, 128]);
        assert_eq!(pos.meta.shape().as_slice(), [1]);
        assert_eq!(pos.dtype, DType::I32);
        assert!(
            [&q, &k, &v, &qw, &kw, &keys, &values, &phases]
                .iter()
                .all(|t| t.dtype == DType::F32)
        );
        let out = CubeTensor::new_contiguous(
            q.client.clone(),
            q.device.clone(),
            q.meta.shape().clone(),
            q.client.empty(1024 * 4),
            DType::F32,
        );
        let hw = &out.client.properties().hardware;
        let plane = hw.plane_size_max;
        assert_eq!(hw.plane_size_min, plane);
        assert!(matches!(plane, 16 | 32 | 64));
        // One complete plane per head. Both contiguous caches belong to this clip.
        unsafe {
            normalize_rotate_append::launch_unchecked(
                &out.client,
                CubeCount::new_1d(12),
                CubeDim::new_1d(plane as u32),
                q.into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                qw.into_tensor_arg(),
                kw.into_tensor_arg(),
                phases.into_tensor_arg(),
                pos.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                keys.clone().into_tensor_arg(),
                values.clone().into_tensor_arg(),
                plane as usize,
            );
        }
        (out, keys, values)
    }
}

#[cube(launch_unchecked)]
fn normalize_rotate_encoder(
    x: &Tensor<Vector<f32, Const<4>>>,
    weight: &Tensor<Vector<f32, Const<4>>>,
    cos: &Tensor<Vector<f32, Const<4>>>,
    sin: &Tensor<Vector<f32, Const<4>>>,
    output: &mut Tensor<Vector<f32, Const<4>>>,
) {
    let lane = UNIT_POS_PLANE as usize;
    let head = ABSOLUTE_POS as usize / PLANE_DIM as usize;
    let base = head * 24;
    // Match rms_norm_rows' vector grouping and reduction order.
    let mut squares = Vector::<f32, Const<4>>::new(0.0);
    let mut i = lane;
    while i < 24 {
        let v = x[base + i];
        squares += v * v;
        i += PLANE_DIM as usize;
    }
    let scale = Vector::<f32, Const<4>>::new(crate::model::turnsense_kernels::rms_scale(
        squares,
        2.44140625e-10f32,
        24usize,
    ));
    if lane < 12 {
        let phase = (head / 8) * 12 + lane;
        let a = (x[base + lane] * scale) * weight[lane];
        let b = (x[base + lane + 12] * scale) * weight[lane + 12];
        output[base + lane] = a * cos[phase] - b * sin[phase];
        output[base + lane + 12] = a * sin[phase] + b * cos[phase];
    }
}

#[cube(launch_unchecked)]
fn normalize_rotate_append(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    qw: &Tensor<f32>,
    kw: &Tensor<f32>,
    phases: &Tensor<f32>,
    pos: &Tensor<i32>,
    out: &mut Tensor<f32>,
    keys: &mut Tensor<f32>,
    values: &mut Tensor<f32>,
    #[comptime] plane: usize,
) {
    let head = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let position = usize::cast_from(pos[0]);
    if position >= LIMIT {
        terminate!();
    }
    let query = head < 8;
    let row = if query { head } else { head - 8 };
    let base = row * 128;
    let pairs = comptime!(64usize / plane);
    let mut x = Array::<f32>::new(comptime!(2 * pairs));
    let mut squares = 0.0f32;
    #[unroll]
    for i in 0usize..comptime!(2 * pairs) {
        let at = base + lane + i * plane;
        let a = if query { q[at] } else { k[at] };
        x[i] = a;
        squares += a * a;
    }
    let scale = 1.0f32 / (plane_sum(squares) / 128.0f32 + 2.44140625e-10f32).sqrt();
    #[unroll]
    for i in 0usize..pairs {
        let d = lane + i * plane;
        let a = (x[i] * scale) * if query { qw[d] } else { kw[d] };
        let b = (x[i + pairs] * scale) * if query { qw[d + 64] } else { kw[d + 64] };
        let cos = phases[position * 128 + d];
        let sin = phases[position * 128 + d + 64];
        let lo = a * cos - b * sin;
        let hi = a * sin + b * cos;
        if query {
            out[base + d] = lo;
            out[base + d + 64] = hi;
        } else {
            let dst = (row * LIMIT + position) * 128 + d;
            keys[dst] = lo;
            keys[dst + 64] = hi;
            values[dst] = v[base + d];
            values[dst + 64] = v[base + d + 64];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LIMIT, append};
    use crate::model::dense::{rope, rope_tables};
    use burn::tensor::{Device, Int, Tensor, TensorData};

    #[test]
    #[ignore = "requires a CubeCL device with fixed-width planes"]
    fn fused_append_matches_split_half_rope_and_preserves_other_slots() -> anyhow::Result<()> {
        let device = Device::default();
        assert!(super::supported(&device));
        let data = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed % 127) as f32 - 63.) / 71.)
                .collect::<Vec<_>>()
        };
        let matrix =
            |n, seed| Tensor::<2>::from_data(TensorData::new(data(n, seed), [1, n]), &device);
        let q = matrix(1024, 13);
        let k = matrix(512, 17);
        let v = matrix(512, 23);
        let qw = matrix(128, 3).reshape([128]);
        let kw = matrix(128, 5).reshape([128]);
        let (cos, sin) = rope_tables(0, LIMIT, 128, 10000., &device);
        let phases = Tensor::cat(vec![cos.reshape([LIMIT, 64]), sin.reshape([LIMIT, 64])], 1);
        let mut cache = (
            Tensor::zeros([1, 4, LIMIT, 128], &device),
            Tensor::zeros([1, 4, LIMIT, 128], &device),
        );
        let mut expected_k = vec![0.; 4 * LIMIT * 128];
        let mut expected_v = expected_k.clone();
        let close = |actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert!((a - b).abs() < 2e-5, "element {i}: {a} versus {b}");
            }
        };
        for pos in [0, LIMIT - 1, 129] {
            let reference = |x: Tensor<2>, w: Tensor<1>| {
                let heads = x.dims()[1] / 128;
                let x = x.reshape([heads, 128]);
                let y = x.clone() / (x.square().mean_dim(1) + 2.44140625e-10).sqrt()
                    * w.unsqueeze::<2>();
                let (c, s) = rope_tables(pos, 1, 128, 10000., &device);
                rope(y.reshape([1, 1, heads, 128]), c, s)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
            };
            let expected_q = reference(q.clone(), qw.clone());
            let key = reference(k.clone(), kw.clone());
            let value = v.clone().into_data().try_to_vec::<f32>()?;
            for h in 0..4 {
                let dst = (h * LIMIT + pos) * 128;
                expected_k[dst..dst + 128].copy_from_slice(&key[h * 128..h * 128 + 128]);
                expected_v[dst..dst + 128].copy_from_slice(&value[h * 128..h * 128 + 128]);
            }
            let (query, next) = append(
                q.clone(),
                k.clone(),
                v.clone(),
                qw.clone(),
                kw.clone(),
                &cache,
                phases.clone(),
                Tensor::<1, Int>::from_data([pos as i32], &device)
                    .cast(burn::tensor::IntDType::I32),
            );
            cache = next;
            close(&query.into_data().try_to_vec::<f32>()?, &expected_q);
            close(
                &cache.0.clone().into_data().try_to_vec::<f32>()?,
                &expected_k,
            );
            assert_eq!(cache.1.clone().into_data().try_to_vec::<f32>()?, expected_v);
        }
        Ok(())
    }
}
