//! Causal GQA over the resident F16 KV cache. A partitioned softmax
//! exposes key parallelism without materializing FP32 KV or attention scores.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use half::f16;

/// q: [1, kv_heads, query_heads_per_kv, 1, 128]; k/v: [1, kv_heads, capacity, 128].
/// Inputs must be on Metal, with F32 queries and F16 K/V. The caller selects
/// this operator only for inference; the generic path retains autodiff support.
pub fn decode_attention(
    q: BurnTensor<5>,
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    total: usize,
) -> BurnTensor<5> {
    assert_eq!(q.dims()[3], 1);
    attention(q, k, v, total, 0, false)
}

/// The queries describe the last `seq` positions of the valid KV prefix.
pub(crate) fn causal_attention(
    q: BurnTensor<5>,
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    total: usize,
    window: usize,
) -> BurnTensor<5> {
    attention(q, k, v, total, window, true)
}

fn attention(
    q: BurnTensor<5>,
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    total: usize,
    window: usize,
    partition_live_keys: bool,
) -> BurnTensor<5> {
    assert!(!q.is_autodiff() && !k.is_autodiff() && !v.is_autodiff());
    let [batch, kv_heads, groups, seq, dim] = q.dims();
    assert_eq!((batch, dim), (1, 128));
    assert!(kv_heads > 0 && groups > 0);
    assert_eq!(k.dims(), v.dims());
    assert_eq!((k.dims()[0], k.dims()[1], k.dims()[3]), (1, kv_heads, dim));
    assert!(seq > 0 && seq <= total && total <= k.dims()[2]);
    BurnTensor::from_dispatch(Dispatch::metal_decode_attention(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        total,
        window,
        partition_live_keys,
    ))
}

pub(crate) fn kv_append_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NORTH_METAL_KV_APPEND").as_deref() != Ok("0"))
}

pub(crate) fn append_kv(
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    cache_k: BurnTensor<4>,
    cache_v: BurnTensor<4>,
    position: usize,
    capacity: usize,
) -> (BurnTensor<4>, BurnTensor<4>) {
    let (k, v) = Dispatch::north_metal_append_kv(
        k.into_dispatch(),
        v.into_dispatch(),
        cache_k.into_dispatch(),
        cache_v.into_dispatch(),
        position,
        capacity,
    );
    (BurnTensor::from_dispatch(k), BurnTensor::from_dispatch(v))
}

#[backend_extension(Cube, Fusion)]
pub trait MetalAttentionBackend: burn::backend::Backend {
    #[fusion(dtype = DType::F32, shape = Shape::new([q[0], q[1], q[2], q[3], q[4]]))]
    fn metal_decode_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        total: usize,
        window: usize,
        partition_live_keys: bool,
    ) -> FloatTensor<Self>;
    #[fusion(meta = |_k,_v,cache_k,cache_v,_position,capacity| {
        let mut k = cache_k.clone();
        let mut v = cache_v.clone();
        k.shape[2] = *capacity;
        v.shape[2] = *capacity;
        (k, v)
    })]
    fn north_metal_append_kv(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        position: usize,
        capacity: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl MetalAttentionBackend for CubeBackend {
    fn north_metal_append_kv(
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        position: usize,
        capacity: usize,
    ) -> (CubeTensor, CubeTensor) {
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let cache_k = into_contiguous(cache_k);
        let cache_v = into_contiguous(cache_v);
        k.assert_is_on_same_device(&v);
        k.assert_is_on_same_device(&cache_k);
        k.assert_is_on_same_device(&cache_v);
        let old_capacity = cache_k.meta.shape()[2];
        let heads = cache_k.meta.shape()[1];
        assert_eq!(
            cache_k.meta.shape().as_slice(),
            [1, heads, old_capacity, 128]
        );
        assert_eq!(cache_v.meta.shape(), cache_k.meta.shape());
        assert_eq!(k.meta.shape().as_slice(), [1, heads, 1, 128]);
        assert_eq!(v.meta.shape(), k.meta.shape());
        assert_eq!(
            (k.dtype, v.dtype, cache_k.dtype, cache_v.dtype),
            (DType::F16, DType::F16, DType::F16, DType::F16)
        );
        assert!(position <= old_capacity && position < capacity);
        if capacity != old_capacity || !cache_k.can_mut() || !cache_v.can_mut() {
            // Copy only the live prefix. This also detaches cloned snapshots
            // before the append. Attention never reads spare slots.
            let allocate = || {
                CubeTensor::new_contiguous(
                    k.client.clone(),
                    k.device.clone(),
                    Shape::new([1, heads, capacity, 128]),
                    k.client.empty(heads * capacity * 128 * 2),
                    DType::F16,
                )
            };
            let next_k = allocate();
            let next_v = allocate();
            unsafe {
                copy_append_pair::launch_unchecked(
                    &k.client,
                    CubeCount::Static(heads as u32, (position + 1) as u32, 1),
                    CubeDim::new_1d(128),
                    k.clone().into_tensor_arg(),
                    v.into_tensor_arg(),
                    cache_k.into_tensor_arg(),
                    cache_v.into_tensor_arg(),
                    next_k.clone().into_tensor_arg(),
                    next_v.clone().into_tensor_arg(),
                    position as u32,
                    old_capacity,
                    capacity,
                );
            }
            return (next_k, next_v);
        }
        unsafe {
            append_pair::launch_unchecked(
                &k.client,
                CubeCount::Static(heads as u32, 1, 1),
                CubeDim::new_1d(128),
                k.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                cache_k.clone().into_tensor_arg(),
                cache_v.clone().into_tensor_arg(),
                position as u32,
                capacity,
            );
        }
        (cache_k, cache_v)
    }

    fn metal_decode_attention(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        total: usize,
        window: usize,
        partition_live_keys: bool,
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
        let kv_heads = q.meta.shape()[1];
        let groups = q.meta.shape()[2];
        let seq = q.meta.shape()[3];
        let capacity = k.meta.shape()[2];
        let queries = kv_heads * groups * seq;
        let parts = (if partition_live_keys { total } else { capacity }).div_ceil(128);
        let direct = parts == 1
            && std::env::var("BURN_GGUF_METAL_ATTENTION_DIRECT").map_or(true, |s| s != "0");
        let out = CubeTensor::new_contiguous(
            q.client.clone(),
            q.device.clone(),
            Shape::new([1, kv_heads, groups, seq, 128]),
            q.client.empty(queries * 128 * 4),
            DType::F32,
        );
        // The one-part result can be normalized immediately, with no scratch
        // tensor or merge launch. The multi-part representation is unchanged.
        let partial = (!direct).then(|| {
            CubeTensor::new_contiguous(
                q.client.clone(),
                q.device.clone(),
                Shape::new([queries, parts, 130]),
                q.client.empty(queries * parts * 130 * 4),
                DType::F32,
            )
        });
        let destination = partial.as_ref().unwrap_or(&out).clone();
        let work = queries * parts;
        let grid_x = work.min(65535);
        unsafe {
            attention_part::launch_unchecked(
                &q.client,
                CubeCount::Static(grid_x as u32, work.div_ceil(grid_x) as u32, 1),
                CubeDim::new_1d(128),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                destination.into_tensor_arg(),
                total as u32,
                queries,
                seq,
                groups * seq,
                capacity,
                parts,
                direct,
                window,
            );
            if let Some(partial) = partial {
                attention_merge::launch_unchecked(
                    &q.client,
                    CubeCount::Static(queries.div_ceil(4) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    partial.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    queries,
                    parts,
                );
            }
        }
        out
    }
}

#[cube(launch_unchecked)]
fn append_pair(
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    cache_k: &mut Tensor<f16>,
    cache_v: &mut Tensor<f16>,
    position: u32,
    #[comptime] capacity: usize,
) {
    let head = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let src = head * 128 + lane;
    let dst = (head * capacity + usize::cast_from(position)) * 128 + lane;
    cache_k[dst] = k[src];
    cache_v[dst] = v[src];
}

#[cube(launch_unchecked)]
fn copy_append_pair(
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    old_k: &Tensor<f16>,
    old_v: &Tensor<f16>,
    next_k: &mut Tensor<f16>,
    next_v: &mut Tensor<f16>,
    position: u32,
    #[comptime] old_capacity: usize,
    #[comptime] capacity: usize,
) {
    let head = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let dst = (head * capacity + slot) * 128 + lane;
    if slot < usize::cast_from(position) {
        let src = (head * old_capacity + slot) * 128 + lane;
        next_k[dst] = old_k[src];
        next_v[dst] = old_v[src];
    } else {
        let src = head * 128 + lane;
        next_k[dst] = k[src];
        next_v[dst] = v[src];
    }
}

#[cube(launch_unchecked)]
fn attention_part(
    q: &Tensor<f32>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    partial: &mut Tensor<f32>,
    total: u32,
    #[comptime] queries: usize,
    #[comptime] seq: usize,
    #[comptime] queries_per_kv: usize,
    #[comptime] capacity: usize,
    #[comptime] parts: usize,
    #[comptime] direct: bool,
    #[comptime] window: usize,
) {
    let work = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let query = work / parts;
    let part = work % parts;
    if query >= queries {
        terminate!();
    }
    let unit = UNIT_POS_X as usize;
    let plane = unit / 32;
    let lane = unit % 32;
    let part_start = part * 128;
    let end = usize::cast_from(total) - seq + query % seq + 1;
    let mut start = part_start;
    if comptime!(window > 0) {
        if end > start + window {
            start = end - window;
        }
    }
    let end = if end < part_start + 128 {
        end
    } else {
        part_start + 128
    };
    let dst = if comptime!(direct) {
        query * 128
    } else {
        work * 130
    };
    if start >= end {
        partial[dst + unit] = 0.0;
        if comptime!(!direct) && unit == 0 {
            partial[dst + 128] = f32::NEG_INFINITY;
            partial[dst + 129] = 0.0;
        }
        terminate!();
    }
    let kv = query / queries_per_kv;
    let mut scores = Shared::<[f32]>::new_slice(128usize);
    let mut maxima = Shared::<[f32]>::new_slice(4usize);
    let mut denominators = Shared::<[f32]>::new_slice(4usize);
    let q0 = q[query * 128 + lane];
    let q1 = q[query * 128 + lane + 32];
    let q2 = q[query * 128 + lane + 64];
    let q3 = q[query * 128 + lane + 96];
    let mut i = plane;
    // The loop bound is uniform within each SIMD group. Padded keys need no
    // dot product or reduction; all groups still reach the cube barrier.
    while start + i < end {
        let key = start + i;
        let off = (kv * capacity + key) * 128 + lane;
        let dot = q0 * f32::cast_from(k[off])
            + q1 * f32::cast_from(k[off + 32])
            + q2 * f32::cast_from(k[off + 64])
            + q3 * f32::cast_from(k[off + 96]);
        let dot = plane_sum(dot) * 0.08838834764831845f32;
        if lane == 0 {
            scores[i] = dot;
        }
        i += 4;
    }
    sync_cube();
    // Only valid score slots were written. Mask before reading shared memory.
    let mut score = f32::NEG_INFINITY.runtime();
    if start + unit < end {
        score = scores[unit];
    }
    let plane_maximum = plane_max(score);
    if lane == 0 {
        maxima[plane] = plane_maximum;
    }
    sync_cube();
    let mut maximum = maxima[0];
    #[unroll]
    for i in 1..4 {
        if maxima[i] > maximum {
            maximum = maxima[i];
        }
    }
    let weight = if start + unit < end {
        (score - maximum).exp()
    } else {
        0.0f32
    };
    scores[unit] = weight;
    let denom = plane_sum(weight);
    if lane == 0 {
        denominators[plane] = denom;
    }
    sync_cube();
    let mut values = Array::<f32>::new(4usize);
    let mut i = 0usize;
    while start + i < end {
        #[unroll]
        for j in 0..4 {
            if start + i + j < end {
                values[j] +=
                    scores[i + j] * f32::cast_from(v[(kv * capacity + start + i + j) * 128 + unit]);
            }
        }
        i += 4;
    }
    let value = (values[0] + values[1]) + (values[2] + values[3]);
    if comptime!(direct) {
        let denominator = denominators[0] + denominators[1] + denominators[2] + denominators[3];
        partial[dst + unit] = value / denominator;
    } else {
        partial[dst + unit] = value;
        if unit == 0 {
            partial[dst + 128] = maximum;
            partial[dst + 129] =
                denominators[0] + denominators[1] + denominators[2] + denominators[3];
        }
    }
}

#[cube(launch_unchecked)]
fn attention_merge(
    partial: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] heads: usize,
    #[comptime] parts: usize,
) {
    let head = CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_X as usize % 32;
    if head >= heads {
        terminate!();
    }
    let mut maximum = f32::NEG_INFINITY.runtime();
    for part in 0..parts {
        let m = partial[(head * parts + part) * 130 + 128];
        if m > maximum {
            maximum = m;
        }
    }
    let mut denom = 0.0f32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for part in 0..parts {
        let off = (head * parts + part) * 130;
        let factor = (partial[off + 128] - maximum).exp();
        denom += partial[off + 129] * factor;
        a0 += partial[off + lane] * factor;
        a1 += partial[off + lane + 32] * factor;
        a2 += partial[off + lane + 64] * factor;
        a3 += partial[off + lane + 96] * factor;
    }
    out[head * 128 + lane] = a0 / denom;
    out[head * 128 + lane + 32] = a1 / denom;
    out[head * 128 + lane + 64] = a2 / denom;
    out[head * 128 + lane + 96] = a3 / denom;
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, DeviceKind, FloatDType, TensorData, activation};

    #[test]
    #[ignore = "requires Metal"]
    fn paired_kv_append_preserves_fp16_and_detaches_snapshots() {
        let d = Device::wgpu_msl(DeviceKind::DefaultDevice);
        let sample = |slots: usize, seed: usize| {
            let data = (0..2 * slots * 128)
                .map(|i| ((i * 13 + seed) % 137) as f32 / 31. - 2.)
                .collect::<Vec<_>>();
            BurnTensor::<4>::from_data(TensorData::new(data, [1, 2, slots, 128]), &d)
        };
        let old_k = sample(3, 1).cast(FloatDType::F16);
        let old_v = sample(3, 2).cast(FloatDType::F16);
        let k = sample(1, 3).cast(FloatDType::F16);
        let v = sample(1, 4).cast(FloatDType::F16);
        let (cache_k, cache_v) =
            append_kv(k.clone(), v.clone(), old_k.clone(), old_v.clone(), 3, 8);
        let expected_k = BurnTensor::cat(vec![old_k, k], 2);
        let expected_v = BurnTensor::cat(vec![old_v, v], 2);
        let check = |got: BurnTensor<4>, expected: BurnTensor<4>, len| {
            let got = got.slice([0..1, 0..2, 0..len, 0..128]);
            assert_eq!(got.to_data().as_bytes(), expected.to_data().as_bytes());
        };
        for (k_seed, v_seed) in [(5, 6), (7, 8)] {
            let k = sample(1, k_seed).cast(FloatDType::F16);
            let v = sample(1, v_seed).cast(FloatDType::F16);
            let (next_k, next_v) =
                append_kv(k.clone(), v.clone(), cache_k.clone(), cache_v.clone(), 4, 8);
            check(next_k, BurnTensor::cat(vec![expected_k.clone(), k], 2), 5);
            check(next_v, BurnTensor::cat(vec![expected_v.clone(), v], 2), 5);
        }
        let q = sample(1, 9).reshape([1, 2, 1, 1, 128]);
        let tight = causal_attention(q.clone(), expected_k.clone(), expected_v.clone(), 4, 0);
        let reserved = causal_attention(q, cache_k.clone(), cache_v.clone(), 4, 0);
        assert_eq!(reserved.to_data().as_bytes(), tight.to_data().as_bytes());
        check(cache_k, expected_k, 4);
        check(cache_v, expected_v, 4);
    }

    #[test]
    #[ignore = "requires Metal"]
    fn metal_decode_attention_matches_reference() {
        let d = Device::wgpu_msl(DeviceKind::DefaultDevice);
        let (kv, groups, dim) = (2, 3, 128);
        let qv = (0..kv * groups * dim)
            .map(|i| ((i * 17 % 113) as f32 - 56.) / 19.)
            .collect::<Vec<_>>();
        let q = BurnTensor::<5>::from_data(TensorData::new(qv, [1, kv, groups, 1, dim]), &d);
        for capacity in [8, 64, 128, 384] {
            let make = |seed| {
                let data = (0..kv * capacity * dim)
                    .map(|i| ((i * 13 + seed) % 137) as f32 / 31. - 2.)
                    .collect::<Vec<_>>();
                BurnTensor::<4>::from_data(TensorData::new(data, [1, kv, capacity, dim]), &d)
                    .cast(FloatDType::F16)
            };
            let k = make(3);
            let v = make(47);
            let totals = match capacity {
                8 => vec![1, 7, 8],
                64 => vec![1, 31, 63, 64],
                128 => vec![1, 31, 127, 128],
                _ => vec![1, 31, 127, 128, 129, 257, 383, 384],
            };
            for total in totals {
                let expected = q.clone().matmul(
                    k.clone()
                        .cast(FloatDType::F32)
                        .slice([0..1, 0..kv, 0..total, 0..dim])
                        .swap_dims(2, 3)
                        .reshape([1, kv, 1, dim, total]),
                ) / (dim as f64).sqrt();
                let expected = activation::softmax(expected, 4)
                    .matmul(
                        v.clone()
                            .cast(FloatDType::F32)
                            .slice([0..1, 0..kv, 0..total, 0..dim])
                            .reshape([1, kv, 1, total, dim]),
                    )
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let actual = decode_attention(q.clone(), k.clone(), v.clone(), total)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        a.is_finite() && (a - b).abs() <= 2e-5 * (1. + b.abs()),
                        "capacity={capacity} total={total} output={i}: {a} != {b}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Metal"]
    fn metal_attention_matches_causal_sliding_reference() {
        let d = Device::wgpu_msl(DeviceKind::DefaultDevice);
        let (kv, groups, seq, dim) = (2, 3, 7, 128);
        for (keys, window) in [(11, 4), (261, 4), (261, 131), (261, 0)] {
            let make = |count: usize, seed| {
                (0..count)
                    .map(|i| ((i * 13 + seed) % 137) as f32 / 31. - 2.)
                    .collect::<Vec<_>>()
            };
            let q = BurnTensor::<5>::from_data(
                TensorData::new(make(kv * groups * seq * dim, 5), [1, kv, groups, seq, dim]),
                &d,
            );
            let kv_tensor = |seed| {
                BurnTensor::<4>::from_data(
                    TensorData::new(make(kv * keys * dim, seed), [1, kv, keys, dim]),
                    &d,
                )
                .cast(FloatDType::F16)
            };
            let k = kv_tensor(3);
            let v = kv_tensor(47);
            let scores = q.clone().matmul(
                k.clone()
                    .cast(FloatDType::F32)
                    .swap_dims(2, 3)
                    .reshape([1, kv, 1, dim, keys]),
            ) / (dim as f64).sqrt();
            let mask = super::super::attention_mask(seq, keys, keys - seq, 0, window, &d)
                .reshape([1, 1, 1, seq, keys]);
            let expected = activation::softmax(scores + mask, 4)
                .matmul(
                    v.clone()
                        .cast(FloatDType::F32)
                        .reshape([1, kv, 1, keys, dim]),
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let actual = causal_attention(q, k, v, keys, window)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    (a - b).abs() <= 2e-5 * (1. + b.abs()),
                    "keys={keys} window={window}: {a} != {b}"
                );
            }
        }
    }
}
