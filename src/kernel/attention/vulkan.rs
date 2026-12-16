//! Single-query GQA over resident F16 KV on Vulkan.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use half::f16;

pub(crate) fn decode(
    q: BurnTensor<5>,
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    total: usize,
) -> BurnTensor<5> {
    BurnTensor::from_dispatch(Dispatch::vulkan_decode_attention(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        total,
    ))
}

pub(crate) fn append_kv(
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    cache_k: BurnTensor<4>,
    cache_v: BurnTensor<4>,
    position: usize,
) -> (BurnTensor<4>, BurnTensor<4>) {
    let (k, v) = Dispatch::vulkan_append_kv(
        k.into_dispatch(),
        v.into_dispatch(),
        cache_k.into_dispatch(),
        cache_v.into_dispatch(),
        position,
    );
    (BurnTensor::from_dispatch(k), BurnTensor::from_dispatch(v))
}

#[backend_extension(Cube, Fusion)]
trait VulkanAttentionBackend: burn::backend::Backend {
    #[fusion(meta = |_k,_v,cache_k,cache_v,_position| (cache_k.clone(), cache_v.clone()))]
    fn vulkan_append_kv(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        position: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = DType::F32, shape = q)]
    fn vulkan_decode_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        total: usize,
    ) -> FloatTensor<Self>;
}

impl VulkanAttentionBackend for CubeBackend {
    fn vulkan_append_kv(
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        position: usize,
    ) -> (CubeTensor, CubeTensor) {
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let cache_k = into_contiguous(cache_k);
        let cache_v = into_contiguous(cache_v);
        let shape = cache_k.meta.shape();
        let heads = shape[1];
        let capacity = shape[2];
        assert_eq!(shape.as_slice(), [1, heads, capacity, 64]);
        assert_eq!(cache_v.meta.shape(), shape);
        assert_eq!(k.meta.shape().as_slice(), [1, heads, 1, 64]);
        assert_eq!(v.meta.shape(), k.meta.shape());
        assert_eq!((k.dtype, v.dtype), (DType::F32, DType::F32));
        assert_eq!((cache_k.dtype, cache_v.dtype), (DType::F16, DType::F16));
        assert!(position < capacity);
        let out_k = CubeTensor::new_contiguous(
            k.client.clone(),
            k.device.clone(),
            shape.clone(),
            k.client.empty(heads * capacity * 64 * 2),
            DType::F16,
        );
        let out_v = CubeTensor::new_contiguous(
            k.client.clone(),
            k.device.clone(),
            shape.clone(),
            k.client.empty(heads * capacity * 64 * 2),
            DType::F16,
        );
        unsafe {
            append_kv_kernel::launch_unchecked(
                &k.client,
                CubeCount::Static((heads * capacity * 64).div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                k.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                cache_k.into_tensor_arg(),
                cache_v.into_tensor_arg(),
                out_k.clone().into_tensor_arg(),
                out_v.clone().into_tensor_arg(),
                position,
                capacity,
            );
        }
        (out_k, out_v)
    }

    fn vulkan_decode_attention(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        total: usize,
    ) -> CubeTensor {
        q.assert_is_on_same_device(&k);
        q.assert_is_on_same_device(&v);
        assert!(matches!(q.device, CubeDevice::Wgpu(_)));
        assert_eq!(q.dtype, DType::F32);
        assert_eq!(k.dtype, DType::F16);
        assert_eq!(v.dtype, DType::F16);
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let shape = q.meta.shape();
        let [batch, kv_heads, groups, seq, width] = shape.as_slice() else {
            panic!("invalid query rank");
        };
        assert_eq!((*batch, *seq, *width), (1, 1, 64));
        let capacity = k.meta.shape()[2];
        assert_eq!(k.meta.shape().as_slice(), [1, *kv_heads, capacity, 64]);
        assert_eq!(v.meta.shape(), k.meta.shape());
        assert!(total > 0 && total <= capacity);
        let heads = kv_heads * groups;
        let out = CubeTensor::new_contiguous(
            q.client.clone(),
            q.device.clone(),
            Shape::new([1, *kv_heads, *groups, 1, 64]),
            q.client.empty(heads * 64 * 4),
            DType::F32,
        );
        unsafe {
            decode_head::launch_unchecked(
                &q.client,
                CubeCount::Static(heads as u32, 1, 1),
                CubeDim::new_1d(128),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                total,
                capacity,
                *groups,
            );
        }
        out
    }
}

#[cube(launch_unchecked)]
fn append_kv_kernel(
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    cache_k: &Tensor<f16>,
    cache_v: &Tensor<f16>,
    out_k: &mut Tensor<f16>,
    out_v: &mut Tensor<f16>,
    #[comptime] position: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i >= out_k.len() {
        terminate!();
    }
    let slot = (i / 64) % capacity;
    if slot == position {
        let source = (i / (capacity * 64)) * 64 + i % 64;
        out_k[i] = f16::cast_from(k[source]);
        out_v[i] = f16::cast_from(v[source]);
    } else {
        out_k[i] = cache_k[i];
        out_v[i] = cache_v[i];
    }
}

#[cube(launch_unchecked)]
fn decode_head(
    q: &Tensor<f32>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    out: &mut Tensor<f32>,
    #[comptime] total: usize,
    #[comptime] capacity: usize,
    #[comptime] groups: usize,
) {
    let head = CUBE_POS_X as usize;
    let kv = head / groups;
    let lane = UNIT_POS_X as usize;
    let mut weights = Shared::<[f32]>::new_slice(capacity);
    let mut key = lane;
    while key < total {
        let mut dot = 0.0f32.runtime();
        for col in 0..64 {
            dot += q[head * 64 + col] * f32::cast_from(k[(kv * capacity + key) * 64 + col]);
        }
        weights[key] = dot * 0.125f32;
        key += 128;
    }
    sync_cube();
    if lane == 0 {
        let mut maximum = f32::NEG_INFINITY.runtime();
        for key in 0..total {
            let score = weights[key];
            if score > maximum {
                maximum = score;
            }
        }
        let mut denominator = 0.0f32.runtime();
        for key in 0..total {
            let value = (weights[key] - maximum).exp();
            weights[key] = value;
            denominator += value;
        }
        weights[0] = weights[0] / denominator;
        for key in 1..total {
            weights[key] = weights[key] / denominator;
        }
    }
    sync_cube();
    if lane < 64 {
        let mut value = 0.0f32.runtime();
        for key in 0..total {
            value += weights[key] * f32::cast_from(v[(kv * capacity + key) * 64 + lane]);
        }
        out[head * 64 + lane] = value;
    }
}
