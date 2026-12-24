//! Burn dispatch for shared CubeCL attention, rotary embeddings, and KV caches.
use crate::kernel::capabilities::{client as attention_client, fixed_plane};
use burn::{
    backend::{
        Dispatch, backend_extension,
        ops::FloatTensorOps,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, FloatDType, Int, Shape, Tensor},
};
use burn_cubecl::{
    CubeBackend,
    kernel::{self, into_contiguous},
    tensor::CubeTensor,
};
use cubecl::{
    CubeCount, CubeDim, calculate_cube_count_elemwise,
    ir::{FloatKind, UIntKind},
    prelude::TensorArg,
    tile::{launch::CopyEngine, stage::Pipelining},
};
use cubek_attention::{
    Attention, AttentionScoring, AttentionStrategy, AttentionTensors, AttentionVisibility,
    AttentionWorkspace, CubeStagedAttentionRoutineSettings, QueryOrder, QueryPlacement,
};
use cubek_std::microkernel::StageLayout;
use half::f16;
use std::num::NonZeroUsize;

use super::ops::{self, FLASH_QUERIES, LayoutLaunch, PARTITION};

pub fn rope(x: Tensor<3>, heads: usize, dim: usize, position: usize, base: f64) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::north_rope(
        x.into_dispatch(),
        heads,
        dim,
        position,
        base,
    ))
}

pub(crate) struct RotaryFactors {
    data: Tensor<2>,
    position: usize,
    base: f64,
}

impl RotaryFactors {
    pub(crate) fn get<'a>(
        cache: &'a mut Option<Self>,
        device: &burn::tensor::Device,
        seq: usize,
        dim: usize,
        position: usize,
        base: f64,
    ) -> &'a Self {
        if cache.as_ref().is_none_or(|factors| {
            factors.position != position
                || factors.base != base
                || factors.data.dims() != [seq, dim]
                || factors.data.device() != *device
        }) {
            let data = Tensor::<2>::empty([seq, dim], (device, DType::F32));
            let data = Tensor::from_dispatch(Dispatch::make_rotary_factors(
                data.into_dispatch(),
                position,
                base,
            ));
            *cache = Some(Self {
                data,
                position,
                base,
            });
        }
        cache.as_ref().unwrap()
    }

    pub(crate) fn rotate_and_cache(
        &self,
        q: Tensor<3>,
        k: Tensor<3>,
        v: Tensor<3>,
        old_k: Tensor<4>,
        old_v: Tensor<4>,
    ) -> (Tensor<3>, Tensor<4>, Tensor<4>) {
        let (q, k, v) = Dispatch::rotate_and_cache_with_factors(
            q.into_dispatch(),
            k.into_dispatch(),
            v.into_dispatch(),
            old_k.into_dispatch(),
            old_v.into_dispatch(),
            self.data.clone().into_dispatch(),
            self.position,
        );
        (
            Tensor::from_dispatch(q),
            Tensor::from_dispatch(k),
            Tensor::from_dispatch(v),
        )
    }
}
pub fn attention(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    heads: usize,
    kv: usize,
    dim: usize,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::north_gqa(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        heads,
        kv,
        dim,
        position,
        key_start,
        window,
        keys,
    ))
}

/// Flash-Next sparse attention over chronological IDs of four-token KV blocks.
/// A batch contains one sequence. The row's unfinished causal block is implicit.
pub(crate) fn qsa_indexed(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    blocks: Tensor<2, Int>,
    position: usize,
) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::flash_indexed_gqa(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        blocks.into_dispatch(),
        position,
    ))
}

/// Causal GQA over token-major FP32 projections.
pub(crate) fn turnsense_causal(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>) -> Tensor<3> {
    const DIM: usize = 64;
    let [batch, seq, width] = q.dims();
    let [_, keys, kv_width] = k.dims();
    let kv_heads = kv_width / DIM;
    let layout = |tensor: Tensor<3>| tensor.reshape([batch, keys, kv_heads, DIM]).swap_dims(1, 2);
    attention(
        q,
        layout(k),
        layout(v),
        width / DIM,
        kv_heads,
        DIM,
        keys - seq,
        0,
        0,
        keys,
    )
}

pub(crate) fn supports_gqa(device: &burn::tensor::Device, dim: usize) -> bool {
    let Some(client) = attention_client(device) else {
        return false;
    };
    let hw = &client.properties().hardware;
    dim > 0
        && dim <= PARTITION
        && dim.is_multiple_of(2)
        && fixed_plane(&client).is_some_and(|plane| PARTITION.is_multiple_of(plane))
        && hw.max_units_per_cube.min(hw.max_cube_dim.0) as usize >= PARTITION
}

pub(crate) fn flash_enabled(device: &burn::tensor::Device, dim: usize) -> bool {
    if !matches!(dim, 64 | 128 | 256) {
        return false;
    }
    let Some(client) = attention_client(device) else {
        return false;
    };
    let hw = &client.properties().hardware;
    fixed_plane(&client).is_some_and(|plane| {
        PARTITION.is_multiple_of(plane)
            && plane * FLASH_QUERIES <= hw.max_units_per_cube.min(hw.max_cube_dim.0) as usize
            && 2 * dim * ops::KV_TILE * size_of::<f32>() <= hw.max_shared_memory_size
    })
}

/// Dense causal prefill with optional sliding windows and grouped KV heads.
pub fn attention_batched(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    heads: usize,
    kv: usize,
    dim: usize,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
) -> Tensor<3> {
    attention_prefill(
        q, k, v, heads, kv, dim, position, key_start, window, keys, true,
    )
}

pub(crate) fn attention_prefill(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    heads: usize,
    kv: usize,
    dim: usize,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
    flash: bool,
) -> Tensor<3> {
    let [_, seq, _] = q.dims();
    if flash
        && seq > 1
        && flash_enabled(&q.device(), dim)
        && !q.is_autodiff()
        && q.dtype() == DType::F32
        && matches!(k.dtype(), DType::F16 | DType::F32)
        && v.dtype() == k.dtype()
    {
        return Tensor::from_dispatch(Dispatch::flash_prefill_gqa(
            q.into_dispatch(),
            k.into_dispatch(),
            v.into_dispatch(),
            heads,
            kv,
            dim,
            position,
            key_start,
            window,
            keys,
        ));
    }
    if !q.is_autodiff() && seq <= 32 && keys <= 1024 {
        return attention(q, k, v, heads, kv, dim, position, key_start, window, keys);
    }
    attention_matrix(q, k, v, heads, kv, dim, position, key_start, window, keys)
}

fn attention_matrix(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    heads: usize,
    kv: usize,
    dim: usize,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
) -> Tensor<3> {
    let [batch, seq, _] = q.dims();
    let capacity = k.dims()[2];
    assert!(keys > 0 && keys <= capacity);
    let start = key_start % capacity;
    let ordered = |x: Tensor<4>| {
        let first = keys.min(capacity - start);
        let a = x
            .clone()
            .slice([0..batch, 0..kv, start..start + first, 0..dim]);
        if first == keys {
            a
        } else {
            Tensor::cat(
                vec![a, x.slice([0..batch, 0..kv, 0..keys - first, 0..dim])],
                2,
            )
        }
    };
    let expand = |x: Tensor<4>| {
        ordered(x)
            .cast(FloatDType::F32)
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, heads / kv)
            .reshape([batch, heads, keys, dim])
    };
    let device = q.device();
    let scores = q
        .reshape([batch, seq, heads, dim])
        .swap_dims(1, 2)
        .matmul(expand(k).swap_dims(2, 3))
        * (1.0 / (dim as f64).sqrt());
    let mask = super::reference::attention_mask(seq, keys, position, key_start, window, &device);
    burn::tensor::activation::softmax(scores + mask, 3)
        .matmul(expand(v))
        .swap_dims(1, 2)
        .reshape([batch, seq, heads * dim])
}

pub fn cache_write(
    k: Tensor<3>,
    v: Tensor<3>,
    old_k: Tensor<4>,
    old_v: Tensor<4>,
    position: usize,
    base: f64,
) -> (Tensor<4>, Tensor<4>) {
    let (k, v) = Dispatch::north_cache_write(
        k.into_dispatch(),
        v.into_dispatch(),
        old_k.into_dispatch(),
        old_v.into_dispatch(),
        position,
        base,
    );
    (Tensor::from_dispatch(k), Tensor::from_dispatch(v))
}
pub fn cache_resize(
    k: Tensor<4>,
    v: Tensor<4>,
    capacity: usize,
    position: usize,
) -> (Tensor<4>, Tensor<4>) {
    let (k, v) =
        Dispatch::north_cache_resize(k.into_dispatch(), v.into_dispatch(), capacity, position);
    (Tensor::from_dispatch(k), Tensor::from_dispatch(v))
}

pub fn graph_rope(
    x: Tensor<3>,
    positions: Tensor<1, Int>,
    heads: usize,
    dim: usize,
    base: f64,
) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::north_rope_graph(
        x.into_dispatch(),
        positions.into_dispatch(),
        heads,
        dim,
        base,
    ))
}
pub fn graph_attention(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    positions: Tensor<1, Int>,
    heads: usize,
    kv: usize,
    dim: usize,
    keys: usize,
    window: usize,
) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::north_gqa_graph(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        positions.into_dispatch(),
        heads,
        kv,
        dim,
        keys,
        window,
        false,
    ))
}

/// All draft queries see the complete block, with a sliding left edge
/// determined by their own absolute position.
pub(crate) fn draft_attention(
    q: Tensor<3>,
    k: Tensor<4>,
    v: Tensor<4>,
    positions: Tensor<1, Int>,
    window: usize,
) -> Tensor<3> {
    let [_, kv, capacity, dim] = k.dims();
    let [_, length, width] = q.dims();
    assert!(window > 0 && length > 0 && length <= capacity);
    let keys = capacity.min(window + length - 1);
    Tensor::from_dispatch(Dispatch::north_gqa_graph(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        positions.into_dispatch(),
        width / dim,
        kv,
        dim,
        keys,
        window,
        true,
    ))
}

pub fn graph_cache_write(
    k: Tensor<3>,
    v: Tensor<3>,
    cache_k: Tensor<4>,
    cache_v: Tensor<4>,
    positions: Tensor<1, Int>,
    base: f64,
) -> (Tensor<4>, Tensor<4>) {
    let (k, v) = Dispatch::north_cache_write_graph(
        k.into_dispatch(),
        v.into_dispatch(),
        cache_k.into_dispatch(),
        cache_v.into_dispatch(),
        positions.into_dispatch(),
        base,
    );
    (Tensor::from_dispatch(k), Tensor::from_dispatch(v))
}

pub(crate) fn graph_rotate_and_cache(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    cache_k: Tensor<4>,
    cache_v: Tensor<4>,
    positions: Tensor<1, Int>,
    base: f64,
) -> (Tensor<3>, Tensor<4>, Tensor<4>) {
    let (q, k, v) = Dispatch::graph_rotate_and_cache(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        cache_k.into_dispatch(),
        cache_v.into_dispatch(),
        positions.into_dispatch(),
        base,
    );
    (
        Tensor::from_dispatch(q),
        Tensor::from_dispatch(k),
        Tensor::from_dispatch(v),
    )
}
pub fn refresh_inputs(
    token: Tensor<2, Int>,
    positions: Tensor<1, Int>,
    value: u32,
    position: usize,
) -> (Tensor<2, Int>, Tensor<1, Int>) {
    let (t, p) = Dispatch::north_decode_inputs(
        token.into_dispatch(),
        positions.into_dispatch(),
        value,
        position,
    );
    (Tensor::from_dispatch(t), Tensor::from_dispatch(p))
}

pub fn topk(probabilities: Tensor<2>, count: usize) -> (Tensor<2>, Tensor<2, Int>) {
    if probabilities.dims()[1] > 256 || count > 16 {
        return probabilities.topk_with_indices(count, 1);
    }
    select_topk(probabilities, count, false)
}

pub(crate) fn sigmoid_topk(logits: Tensor<2>, count: usize) -> (Tensor<2>, Tensor<2, Int>) {
    select_topk(logits, count, true)
}

fn select_topk(input: Tensor<2>, count: usize, sigmoid: bool) -> (Tensor<2>, Tensor<2, Int>) {
    let (weights, ids) = Dispatch::north_topk(input.into_dispatch(), count, sigmoid);
    (Tensor::from_dispatch(weights), Tensor::from_dispatch(ids))
}

#[backend_extension(Cube, Fusion)]
trait AttentionBackend: burn::backend::Backend {
    #[fusion(dtype = factors, shape = factors)]
    fn make_rotary_factors(
        factors: FloatTensor<Self>,
        position: usize,
        base: f64,
    ) -> FloatTensor<Self>;
    #[fusion(meta = |q,_k,_v,cache_k,cache_v,_factors,_position| (q.clone(),cache_k.clone(),cache_v.clone()))]
    fn rotate_and_cache_with_factors(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        factors: FloatTensor<Self>,
        position: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = |probabilities,count,_sigmoid| {
        let mut weights=probabilities.clone();weights.shape[1]=*count;
        let mut ids=weights.clone();ids.dtype=DType::I32;(weights,ids)
    })]
    fn north_topk(
        probabilities: FloatTensor<Self>,
        count: usize,
        sigmoid: bool,
    ) -> (FloatTensor<Self>, IntTensor<Self>);

    #[fusion(dtype = x, shape = x)]
    fn north_rope(
        x: FloatTensor<Self>,
        heads: usize,
        dim: usize,
        position: usize,
        base: f64,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = q, shape = q)]
    fn north_gqa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        heads: usize,
        kv: usize,
        dim: usize,
        position: usize,
        key_start: usize,
        window: usize,
        keys: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = q, shape = q)]
    fn flash_prefill_gqa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        heads: usize,
        kv: usize,
        dim: usize,
        position: usize,
        key_start: usize,
        window: usize,
        keys: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = q, shape = q)]
    fn flash_indexed_gqa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        blocks: IntTensor<Self>,
        position: usize,
    ) -> FloatTensor<Self>;
    #[fusion(meta = |_k,_v,cache_k,cache_v,_position,_base| (cache_k.clone(),cache_v.clone()))]
    fn north_cache_write(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        position: usize,
        base: f64,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = |k,v,capacity,_position| {
        let mut k=k.clone(); let mut v=v.clone(); k.shape[2]=*capacity; v.shape[2]=*capacity; (k,v)
    })]
    fn north_cache_resize(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        capacity: usize,
        position: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(dtype = x, shape = x)]
    fn north_rope_graph(
        x: FloatTensor<Self>,
        positions: IntTensor<Self>,
        heads: usize,
        dim: usize,
        base: f64,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = q, shape = q)]
    fn north_gqa_graph(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        positions: IntTensor<Self>,
        heads: usize,
        kv: usize,
        dim: usize,
        keys: usize,
        window: usize,
        bidirectional: bool,
    ) -> FloatTensor<Self>;
    #[fusion(meta = |_k,_v,cache_k,cache_v,_positions,_base| (cache_k.clone(),cache_v.clone()))]
    fn north_cache_write_graph(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        positions: IntTensor<Self>,
        base: f64,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = |q,_k,_v,cache_k,cache_v,_positions,_base| (q.clone(),cache_k.clone(),cache_v.clone()))]
    fn graph_rotate_and_cache(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cache_k: FloatTensor<Self>,
        cache_v: FloatTensor<Self>,
        positions: IntTensor<Self>,
        base: f64,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = |token,positions,_value,_position| (token.clone(),positions.clone()))]
    fn north_decode_inputs(
        token: IntTensor<Self>,
        positions: IntTensor<Self>,
        value: u32,
        position: usize,
    ) -> (IntTensor<Self>, IntTensor<Self>);
}
impl AttentionBackend for CubeBackend {
    fn make_rotary_factors(factors: CubeTensor, position: usize, base: f64) -> CubeTensor {
        let [seq, dim] = factors.meta.shape().dims::<2>();
        assert!(dim > 0 && dim.is_multiple_of(2) && seq > 0 && base > 0.0);
        assert_eq!(factors.dtype, DType::F32);
        let block = CubeDim::new_1d(128);
        unsafe {
            let launch = if factors.client.features().supports_type(FloatKind::F64) {
                ops::rotary_factors::launch_unchecked::<f64>
            } else {
                ops::rotary_factors::launch_unchecked::<f32>
            };
            launch(
                &factors.client,
                calculate_cube_count_elemwise(&factors.client, seq * dim / 2, block),
                block,
                factors.clone().into_tensor_arg(),
                position,
                dim,
                base.to_bits(),
            );
        }
        factors
    }

    fn rotate_and_cache_with_factors(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        factors: CubeTensor,
        position: usize,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (q, k, v) = cache_write_impl(
            k,
            v,
            cache_k,
            cache_v,
            position,
            0.0,
            None,
            Some(q),
            Some(factors),
        );
        (q.expect("rotated query"), k, v)
    }

    fn north_topk(
        probabilities: CubeTensor,
        count: usize,
        sigmoid: bool,
    ) -> (CubeTensor, CubeTensor) {
        let probabilities = into_contiguous(probabilities);
        let shape = probabilities.meta.shape();
        let tokens = shape[0];
        let experts = shape[1];
        assert_eq!(probabilities.dtype, DType::F32);
        assert!(experts > 0 && experts <= 256 && count > 0 && count <= experts && count <= 16);
        let shape = burn::tensor::Shape::new([tokens, count]);
        let output = |dtype| {
            CubeTensor::new_contiguous(
                probabilities.client.clone(),
                probabilities.device.clone(),
                shape.clone(),
                probabilities.client.empty(tokens * count * 4),
                dtype,
            )
        };
        let weights = output(DType::F32);
        let ids = output(DType::I32);
        let plane = fixed_plane(&probabilities.client).unwrap_or(1);
        unsafe {
            if (1..=8).contains(&tokens)
                && experts == 128
                && count == 8
                && plane == 32
                && crate::target::Target::cube(&probabilities.device) == crate::target::Target::Cuda
            {
                ops::top8::launch_unchecked(
                    &probabilities.client,
                    CubeCount::new_1d(tokens as u32),
                    CubeDim::new_1d(32),
                    probabilities.clone().into_tensor_arg(),
                    weights.clone().into_tensor_arg(),
                    ids.clone().into_tensor_arg(),
                    sigmoid,
                );
                return (weights, ids);
            }
            if !sigmoid
                && experts <= 128
                && tokens == 1
                && plane == 32
                && probabilities.client.features().supports_type(UIntKind::U64)
            {
                ops::single_row_topk::launch_unchecked(
                    &probabilities.client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(32),
                    probabilities.clone().into_tensor_arg(),
                    weights.clone().into_tensor_arg(),
                    ids.clone().into_tensor_arg(),
                    experts,
                    count,
                );
                return (weights, ids);
            }
            ops::compact_topk::launch_unchecked(
                &probabilities.client,
                CubeCount::new_1d(tokens as u32),
                CubeDim::new_1d(plane as u32),
                probabilities.clone().into_tensor_arg(),
                weights.clone().into_tensor_arg(),
                ids.clone().into_tensor_arg(),
                experts,
                count,
                plane,
                experts.next_power_of_two().max(128).div_ceil(plane),
                sigmoid,
            );
        }
        (weights, ids)
    }

    fn north_rope(
        x: CubeTensor,
        heads: usize,
        dim: usize,
        position: usize,
        base: f64,
    ) -> CubeTensor {
        rope_impl(x, heads, dim, position, base, None)
    }
    fn flash_prefill_gqa(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        heads: usize,
        kv: usize,
        dim: usize,
        position: usize,
        key_start: usize,
        window: usize,
        keys: usize,
    ) -> CubeTensor {
        gqa_impl(
            q, k, v, heads, kv, dim, position, key_start, window, keys, None, None, true, false,
        )
    }
    fn north_gqa(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        heads: usize,
        kv: usize,
        dim: usize,
        position: usize,
        key_start: usize,
        window: usize,
        keys: usize,
    ) -> CubeTensor {
        gqa_impl(
            q, k, v, heads, kv, dim, position, key_start, window, keys, None, None, false, false,
        )
    }
    fn flash_indexed_gqa(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        blocks: CubeTensor,
        position: usize,
    ) -> CubeTensor {
        let [batch, seq, width]: [usize; 3] = q.meta.shape().as_slice().try_into().unwrap();
        let [_, kv, capacity, dim]: [usize; 4] = k.meta.shape().as_slice().try_into().unwrap();
        assert_eq!(batch, 1);
        assert_eq!((dim, kv, width), (256, 2, 6144));
        assert!(seq > 0 && position >= 2051 && seq <= capacity && position <= capacity - seq);
        assert!(k.meta.shape().num_elements() <= u32::MAX as usize);
        assert!(seq <= u32::MAX as usize / (24 * 9 * 258));
        assert_eq!(blocks.dtype, DType::I32);
        assert_eq!(blocks.meta.shape().as_slice(), [seq, 512]);
        q.assert_is_on_same_device(&blocks);
        gqa_impl(
            q,
            k,
            v,
            24,
            kv,
            dim,
            position,
            0,
            0,
            2051,
            None,
            Some(blocks),
            false,
            false,
        )
    }
    fn north_cache_write(
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        position: usize,
        base: f64,
    ) -> (CubeTensor, CubeTensor) {
        let (_, k, v) = cache_write_impl(k, v, cache_k, cache_v, position, base, None, None, None);
        (k, v)
    }
    fn north_cache_resize(
        k: CubeTensor,
        v: CubeTensor,
        capacity: usize,
        position: usize,
    ) -> (CubeTensor, CubeTensor) {
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let [batch, kv, old_capacity, dim]: [usize; 4] =
            k.meta.shape().as_slice().try_into().unwrap();
        assert!(capacity >= old_capacity);
        let shape = burn::tensor::Shape::new([batch, kv, capacity, dim]);
        let make = || {
            CubeTensor::new_contiguous(
                k.client.clone(),
                k.device.clone(),
                shape.clone(),
                k.client.empty(shape.num_elements() * k.dtype.size()),
                k.dtype,
            )
        };
        let out_k = make();
        let out_v = make();
        let launch = if k.dtype == DType::F16 {
            ops::resize::launch_unchecked::<f16>
        } else {
            ops::resize::launch_unchecked::<f32>
        };
        unsafe {
            launch(
                &k.client,
                CubeCount::new_1d(shape.num_elements().div_ceil(256) as u32),
                CubeDim::new_1d(256),
                k.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                out_k.clone().into_tensor_arg(),
                out_v.clone().into_tensor_arg(),
                old_capacity,
                capacity,
                position,
                dim,
            );
        }
        (out_k, out_v)
    }
    fn north_rope_graph(
        x: CubeTensor,
        positions: CubeTensor,
        heads: usize,
        dim: usize,
        base: f64,
    ) -> CubeTensor {
        rope_impl(x, heads, dim, 0, base, Some(positions))
    }
    fn north_gqa_graph(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        positions: CubeTensor,
        heads: usize,
        kv: usize,
        dim: usize,
        keys: usize,
        window: usize,
        bidirectional: bool,
    ) -> CubeTensor {
        gqa_impl(
            q,
            k,
            v,
            heads,
            kv,
            dim,
            0,
            0,
            window,
            keys,
            Some(positions),
            None,
            false,
            bidirectional,
        )
    }
    fn north_cache_write_graph(
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        positions: CubeTensor,
        base: f64,
    ) -> (CubeTensor, CubeTensor) {
        let (_, k, v) =
            cache_write_impl(k, v, cache_k, cache_v, 0, base, Some(positions), None, None);
        (k, v)
    }
    fn graph_rotate_and_cache(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        cache_k: CubeTensor,
        cache_v: CubeTensor,
        positions: CubeTensor,
        base: f64,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (q, k, v) = cache_write_impl(
            k,
            v,
            cache_k,
            cache_v,
            0,
            base,
            Some(positions),
            Some(q),
            None,
        );
        (q.expect("rotated query"), k, v)
    }
    fn north_decode_inputs(
        token: CubeTensor,
        positions: CubeTensor,
        value: u32,
        position: usize,
    ) -> (CubeTensor, CubeTensor) {
        assert_eq!(token.dtype, DType::I32);
        assert_eq!(positions.dtype, DType::I32);
        unsafe {
            ops::update_positions::launch_unchecked(
                &token.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                token.clone().into_tensor_arg(),
                positions.clone().into_tensor_arg(),
                value as i32,
                position as i32,
            );
        }
        (token, positions)
    }
}
fn empty(input: &CubeTensor, shape: burn::tensor::Shape, dtype: DType) -> CubeTensor {
    let handle = input.client.empty(shape.num_elements() * dtype.size());
    CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        handle,
        dtype,
    )
}

fn positions_arg(positions: Option<CubeTensor>) -> Option<TensorArg> {
    positions.map(|tensor| {
        assert_eq!(tensor.dtype, DType::I32);
        assert_eq!(tensor.meta.num_elements(), 1);
        tensor.into_tensor_arg()
    })
}

fn rope_impl(
    x: CubeTensor,
    heads: usize,
    dim: usize,
    position: usize,
    base: f64,
    dynamic: Option<CubeTensor>,
) -> CubeTensor {
    let x = into_contiguous(x);
    assert_eq!(x.dtype, DType::F32);
    assert_eq!(x.meta.shape()[2], heads * dim);
    assert!(dim.is_multiple_of(2));
    let output = empty(&x, x.meta.shape().clone(), x.dtype);
    let seq = x.meta.shape()[1];
    if output.meta.num_elements() == 0 {
        return output;
    }
    // Neighboring heads reuse each sine and cosine during batched prefill.
    let double = x.client.features().supports_type(FloatKind::F64);
    let head_group = if seq > 1 && dynamic.is_none() {
        heads.min(8)
    } else {
        1
    };
    let items = x.meta.shape()[0] * seq * heads.div_ceil(head_group) * (dim / 2);
    let launch = if double {
        ops::rotary::launch_unchecked::<f64>
    } else {
        ops::rotary::launch_unchecked::<f32>
    };
    unsafe {
        launch(
            &x.client,
            CubeCount::new_1d(items.div_ceil(128) as u32),
            CubeDim::new_1d(128),
            x.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            positions_arg(dynamic).into(),
            seq,
            position,
            heads,
            dim,
            base.to_bits(),
            head_group,
        );
    }
    output
}

fn rotary_factors_arg(
    factors: Option<CubeTensor>,
    input: &CubeTensor,
    seq: usize,
    dim: usize,
) -> Option<TensorArg> {
    factors.map(|tensor| {
        input.assert_is_on_same_device(&tensor);
        assert_eq!(tensor.meta.shape().as_slice(), [seq, dim]);
        assert_eq!(tensor.dtype, DType::F32);
        into_contiguous(tensor).into_tensor_arg()
    })
}

// The Ada kernel uses the same 16-query, 32-key reduction as the
// swizzled CubeK strategy below. Keep other shapes on their current path.
#[cfg(feature = "cuda")]
fn long_prefill(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
) -> Option<CubeTensor> {
    let [batch, seq, width] = q.meta.shape().dims::<3>();
    let [_, kv, capacity, dim] = k.meta.shape().dims::<4>();
    let props = q.client.properties();
    if (batch, width, kv, dim) != (1, 4096, 4, 128)
        || seq != 1024
        || keys < 2048
        || !matches!(window, 0 | 4096)
        || position.checked_add(seq)? != key_start.checked_add(keys)?
        || k.dtype != DType::F16
        || k.meta.num_elements() > u32::MAX as usize
        || props.identity.fingerprint != "ptx_sm89"
        || !props.memory.alignment.is_multiple_of(16)
        || [k, v]
            .iter()
            .any(|t| !t.handle.offset_start.unwrap_or_default().is_multiple_of(16))
        || !crate::kernel::capabilities::workgroup(&q.client, 128, 32768 + 16)
        || CopyEngine::AsyncCopy.runs_on(props).is_err()
    {
        return None;
    }
    let out = empty(q, q.meta.shape().clone(), q.dtype);
    // gqa_impl has checked the contiguous shapes, types and cache capacity.
    // A full window of 'keys' is equivalent to unrestricted causal attention.
    const WARPS: usize = 4;
    unsafe {
        super::long_prefill::long_attention::launch_unchecked(
            &q.client,
            CubeCount::new_2d((seq / 16) as u32, (32 / WARPS) as u32),
            CubeDim::new_1d((WARPS * 32) as u32),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            keys,
            capacity,
            key_start % capacity,
            seq,
            if window == 0 { keys } else { window },
            1.0 / (dim as f32).sqrt(),
            WARPS,
        );
    }
    Some(out)
}

/// Use CubeK's tiled attention when the queries align with the last keys.
fn tiled_prefill(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
) -> Option<CubeTensor> {
    let [batch, seq, width] = q.meta.shape().dims::<3>();
    let [_, kv, capacity, dim] = k.meta.shape().dims::<4>();
    let heads = width / dim;
    if seq < 32
        || k.dtype != DType::F16
        || v.dtype != DType::F16
        || keys < seq
        || capacity == 0
        || position.checked_add(seq)? != key_start.checked_add(keys)?
        || !crate::kernel::supports_matmul_tensor_core::<f16>(&q.client)
    {
        return None;
    }
    let start = key_start % capacity;
    let scoring = AttentionScoring::standard(AttentionVisibility::new(
        true,
        NonZeroUsize::new(window),
        QueryPlacement::Last,
    ));
    let lengths = burn_cubecl::ops::numeric::full_client(
        q.client.clone(),
        Shape::new([batch]),
        q.device.clone(),
        u32::try_from(keys).ok()?,
    );
    let out = empty(q, Shape::new([batch, seq, heads, dim]), q.dtype);
    let q = CubeBackend::float_swap_dims(
        CubeBackend::float_reshape(q.clone(), Shape::new([batch, seq, heads, dim])),
        1,
        2,
    );
    let (k, v) = if keys <= capacity - start {
        let range = [0..batch, 0..kv, start..start + keys, 0..dim];
        (
            kernel::slice(k.clone(), &range),
            kernel::slice(v.clone(), &range),
        )
    } else {
        let shape = Shape::new([batch, kv, keys, dim]);
        let keys_out = empty(k, shape.clone(), k.dtype);
        let values_out = empty(v, shape, v.dtype);
        let block = CubeDim::new_1d(256);
        unsafe {
            ops::gather_ring::launch_unchecked::<f16>(
                &q.client,
                calculate_cube_count_elemwise(&q.client, keys_out.meta.num_elements(), block),
                block,
                k.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                keys_out.clone().into_tensor_arg(),
                values_out.clone().into_tensor_arg(),
                start,
                capacity,
                keys,
                dim,
            );
        }
        (keys_out, values_out)
    };
    let client = q.client.clone();
    let tensors = AttentionTensors::new(
        &client,
        q.plain(),
        k.plain(),
        v.plain(),
        lengths.plain(),
        scoring,
        out.clone().plain(),
    )
    .ok()?;
    let mut strategies = [None, None, Some(AttentionStrategy::Heuristic)];
    if keys >= 512
        && dim == 128
        && heads / kv >= 4
        && CopyEngine::AsyncCopy.runs_on(client.properties()).is_ok()
    {
        let mut settings = CubeStagedAttentionRoutineSettings::DEFAULT;
        settings.queries = QueryOrder::LastFirst;
        settings.microkernel.pipelining = Pipelining::DOUBLE;
        if (heads / kv).is_multiple_of(8) {
            settings.microkernel.plane.seq_kv = NonZeroUsize::new(2).unwrap();
            // The swizzled stage lets smaller workgroups spread queries across more SMs.
            let mut swizzled = settings;
            swizzled.microkernel.layout = StageLayout::SwizzledBlocks;
            strategies[0] = Some(AttentionStrategy::Configured(swizzled.into()));
            settings.microkernel.heads = NonZeroUsize::new(8).unwrap();
        } else {
            settings.microkernel.plane.seq_kv = NonZeroUsize::new(4).unwrap();
        }
        strategies[1] = Some(AttentionStrategy::Configured(settings.into()));
    }
    strategies.into_iter().flatten().find_map(|strategy| {
        let attention = Attention::new(strategy);
        let workspace = AttentionWorkspace::allocate(&client, attention.workspace_bytes(&tensors));
        attention
            .execute(&tensors.clone().with_workspace(workspace))
            .ok()
    })?;
    Some(CubeBackend::float_reshape(
        out,
        Shape::new([batch, seq, width]),
    ))
}

// Match the original 128-key reduction order. The M1 Max benefited on
// both full and sliding layers. CUDA stays opt-in for long-context profiling.
fn use_two_head_decode(target: &str, keys: usize) -> bool {
    #[cfg(all(feature = "cuda", feature = "kernel-bench"))]
    if target.starts_with("ptx_sm") && keys >= 8192 {
        return std::env::var("BURN_GGUF_CUDA_GQA").is_ok_and(|v| v == "1");
    }
    target == "msl_Apple M1 Max" && keys > 4 * PARTITION
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct MergePlan {
    aligned: bool,
    striped: bool,
    pipelined: bool,
}

fn decode_merge(target: &str, parts: usize) -> MergePlan {
    // On M1 Max the first winning prompt (1,024 + 104 reserved keys)
    // spans nine tiles. Ada benefits beyond the 32-part unrolled merge.
    let metal = target == "msl_Apple M1 Max";
    let cuda = target == "ptx_sm89";
    let plan = MergePlan {
        aligned: cuda && parts > 32,
        striped: metal && parts >= 9,
        pipelined: cuda && parts > 32,
    };
    #[cfg(all(test, feature = "kernel-bench"))]
    if let mode @ 0..=3 = super::MERGE_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        return MergePlan {
            aligned: mode & 1 != 0,
            striped: metal && mode & 2 != 0,
            pipelined: !metal && mode & 2 != 0 && parts > 32,
        };
    }
    plan
}

fn use_wide_key(target: &str, keys: usize, window: usize) -> bool {
    #[cfg(all(test, feature = "kernel-bench"))]
    {
        match super::MERGE_MODE.load(std::sync::atomic::Ordering::Relaxed) {
            0..=3 | 5 => return false,
            6 => return true,
            _ => {}
        }
        if let Ok(v) = std::env::var("BURN_GGUF_WIDE_K") {
            return v == "1";
        }
    }
    // SM89 coalesces the two adjacent K fragments as one 128-bit
    // instruction. The 4K sliding path was faster with two 64-bit loads.
    target == "ptx_sm89" && window == 0 && keys > 4096
}

fn gqa_impl(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    heads: usize,
    kv: usize,
    dim: usize,
    position: usize,
    key_start: usize,
    window: usize,
    keys: usize,
    dynamic: Option<CubeTensor>,
    blocks: Option<CubeTensor>,
    flash_prefill: bool,
    bidirectional: bool,
) -> CubeTensor {
    let q = into_contiguous(q);
    let k = into_contiguous(k);
    let v = into_contiguous(v);
    q.assert_is_on_same_device(&k);
    q.assert_is_on_same_device(&v);
    assert!(dim > 0 && dim <= 256 && kv > 0 && heads.is_multiple_of(kv));
    assert_eq!(q.dtype, DType::F32);
    assert!(matches!(k.dtype, DType::F32 | DType::F16));
    assert_eq!(v.dtype, k.dtype);
    let shape = q.meta.shape().clone();
    let batch = shape[0];
    let seq = shape[1];
    let capacity = k.meta.shape()[2];
    assert_eq!(shape[2], heads * dim);
    assert_eq!(k.meta.shape().as_slice(), [batch, kv, capacity, dim]);
    assert!(keys > 0 && keys <= capacity);
    assert_eq!(v.meta.shape().as_slice(), k.meta.shape().as_slice());
    #[cfg(feature = "cuda")]
    if flash_prefill && let Some(out) = long_prefill(&q, &k, &v, position, key_start, window, keys)
    {
        return out;
    }
    if flash_prefill && let Some(out) = tiled_prefill(&q, &k, &v, position, key_start, window, keys)
    {
        return out;
    }
    let rows = batch * seq * heads;
    let plane = fixed_plane(&q.client).expect("attention requires a fixed device plane");
    assert!(PARTITION.is_multiple_of(plane));
    let output = empty(&q, shape, q.dtype);
    let layout = LayoutLaunch::new(seq, heads, kv, capacity, keys, position, key_start, window);
    let half = k.dtype == DType::F16;

    if flash_prefill {
        let launch = if half {
            ops::flash_prefill::launch_unchecked::<f16>
        } else {
            ops::flash_prefill::launch_unchecked::<f32>
        };
        unsafe {
            launch(
                &q.client,
                CubeCount::new_1d((batch * heads * seq.div_ceil(FLASH_QUERIES)) as u32),
                CubeDim::new_1d((plane * FLASH_QUERIES) as u32),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                layout,
                dim,
                plane,
            );
        }
        return output;
    }

    let vector_aligned = |tensor: &CubeTensor, width: usize| {
        let bytes = (width * tensor.dtype.size()) as u64;
        tensor
            .client
            .properties()
            .memory
            .alignment
            .is_multiple_of(bytes)
            && tensor
                .handle
                .offset_start
                .unwrap_or_default()
                .is_multiple_of(bytes)
    };
    let vectorized = dim.is_multiple_of(4) && vector_aligned(&q, 4) && vector_aligned(&k, 4);
    // Dynamic multi-row verification must use the same partitions and
    // summation order for each query as an independent decode step.
    let decode = (seq == 1 || dynamic.is_some()) && blocks.is_none();
    let vectorized_values = decode && vector_aligned(&v, 4);
    let vector_decode = vectorized_values && vectorized && dim == plane * 4;
    // Keep decode tiles small enough to retain the vectorized value pass
    // where its geometry allows it.
    // Qwen4 has only 16 query heads. Using 256 keys per block leaves
    // half the SMs idle at 1K even though every block has 256 workers.
    let qwen4_decode = decode
        && seq == 1
        && heads == 16
        && kv == 2
        && dim == 256
        && keys <= 2048
        && keys > 4 * PARTITION
        && plane == 32
        && crate::target::Target::cube(&q.device) == crate::target::Target::Cuda;
    let part_keys = if qwen4_decode {
        64
    } else if decode && (vector_decode || keys <= 4 * PARTITION) {
        let sms = q
            .client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(0) as usize;
        let target_parts = (8 * sms).div_ceil((batch * heads).max(1)).clamp(1, 32);
        let max_keys = if vector_decode {
            dim.min(PARTITION)
        } else {
            PARTITION
        };
        keys.div_ceil(target_parts)
            .next_power_of_two()
            .clamp(16, max_keys)
    } else {
        PARTITION
    };
    let paired = !bidirectional
        && vector_decode
        && half
        && plane == 32
        && dynamic.is_some()
        && batch == 1
        && heads == 32
        && kv == 4
        && part_keys == 128
        && use_two_head_decode(&q.client.properties().identity.fingerprint, keys)
        && crate::kernel::capabilities::workgroup(&q.client, 128, ops::PAIR_SHARED_BYTES);
    let threads = dim.max(part_keys).next_power_of_two().max(plane);
    let parts = keys.div_ceil(part_keys);
    let parallel_merge = (vector_decode && parts > plane)
        .then(|| parts.next_power_of_two())
        .filter(|&weights| {
            (weights + 2 * (dim / plane)) * size_of::<f32>()
                <= q.client.properties().hardware.max_shared_memory_size
        });
    let north = vector_decode
        && half
        && plane == 32
        && batch == 1
        && heads == 32
        && kv == 4
        && dynamic.is_some()
        && parts > 1
        && (parts <= 32 || parallel_merge.is_some());
    let target = &q.client.properties().identity.fingerprint;
    let wide_key = north
        && keys > 4 * PARTITION
        && vector_aligned(&k, 8)
        && use_wide_key(target, keys, window);
    let plan = if north {
        decode_merge(target, parts)
    } else {
        MergePlan::default()
    };
    let aligned = plan.aligned;
    let scratch = if parts == 1 {
        output.clone()
    } else {
        empty(
            &q,
            burn::tensor::Shape::new([rows, parts, dim + 2]),
            q.dtype,
        )
    };
    let launch = if half {
        ops::partition::launch_unchecked::<f16>
    } else {
        ops::partition::launch_unchecked::<f32>
    };
    unsafe {
        if paired {
            ops::decode_pair::launch_unchecked::<f16>(
                &q.client,
                CubeCount::new_1d((rows / 2 * parts) as u32),
                CubeDim::new_1d(128),
                4,
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                scratch.clone().into_tensor_arg(),
                layout,
                positions_arg(dynamic).unwrap(),
                capacity.is_power_of_two(),
                wide_key,
                aligned,
            );
        } else {
            launch(
                &q.client,
                CubeCount::new_1d((rows * parts) as u32),
                CubeDim::new_1d(threads as u32),
                if vectorized { 4 } else { 1 },
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                scratch.clone().into_tensor_arg(),
                layout,
                positions_arg(dynamic).into(),
                blocks
                    .map(|blocks| into_contiguous(blocks).into_tensor_arg())
                    .into(),
                dim,
                plane,
                part_keys,
                threads,
                capacity.is_power_of_two(),
                vectorized_values,
                vector_decode && keys > 4 * PARTITION,
                if vector_decode && keys > 4 * PARTITION {
                    2
                } else {
                    1
                },
                wide_key,
                aligned,
                bidirectional,
            );
        }
        if parts > 1 {
            if plan.striped {
                ops::merge_stripe::launch_unchecked(
                    &q.client,
                    CubeCount::new_1d((rows * 4) as u32),
                    CubeDim::new_1d(32),
                    scratch.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    parts,
                    parts.next_power_of_two().max(32),
                    aligned,
                );
            } else if let Some(weight_capacity) = parallel_merge {
                ops::merge_parallel::launch_unchecked(
                    &q.client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_1d(dim as u32),
                    scratch.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    parts,
                    weight_capacity,
                    dim,
                    plane,
                    plan.pipelined,
                    aligned,
                );
            } else {
                ops::merge::launch_unchecked(
                    &q.client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_1d(dim.next_power_of_two().max(32) as u32),
                    scratch.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    parts,
                    dim,
                    if plane == 32 && parts <= plane {
                        parts
                    } else {
                        0
                    },
                    aligned,
                );
            }
        }
    }
    output
}

fn cache_write_impl(
    k: CubeTensor,
    v: CubeTensor,
    cache_k: CubeTensor,
    cache_v: CubeTensor,
    position: usize,
    base: f64,
    dynamic: Option<CubeTensor>,
    query: Option<CubeTensor>,
    factors: Option<CubeTensor>,
) -> (Option<CubeTensor>, CubeTensor, CubeTensor) {
    let k = into_contiguous(k);
    let v = into_contiguous(v);
    // A graph-owned session keeps stable bindings. Other caches are copy-on-write.
    let cache_k = if dynamic.is_some() || cache_k.can_mut() {
        cache_k
    } else {
        cache_k.copy()
    };
    let cache_v = if dynamic.is_some() || cache_v.can_mut() {
        cache_v
    } else {
        cache_v.copy()
    };
    let [batch, kv, capacity, dim]: [usize; 4] =
        cache_k.meta.shape().as_slice().try_into().unwrap();
    let seq = k.meta.shape()[1];
    let factors = rotary_factors_arg(factors, &k, seq, dim);
    assert!(dim.is_multiple_of(2) && seq <= capacity);
    assert_eq!(k.meta.shape().as_slice(), [batch, seq, kv * dim]);
    assert_eq!(v.meta.shape().as_slice(), k.meta.shape().as_slice());
    assert_eq!(
        cache_v.meta.shape().as_slice(),
        cache_k.meta.shape().as_slice()
    );
    assert_eq!(k.dtype, DType::F32);
    assert_eq!(v.dtype, k.dtype);
    assert!(matches!(cache_k.dtype, DType::F16 | DType::F32));
    assert_eq!(cache_v.dtype, cache_k.dtype);
    k.assert_is_on_same_device(&v);
    k.assert_is_on_same_device(&cache_k);
    k.assert_is_on_same_device(&cache_v);
    let query = query.map(into_contiguous);
    assert!(factors.is_none() || query.is_some());
    let rotated = query.as_ref().map(|q| {
        assert!(seq == 1 || factors.is_some() || dynamic.is_some());
        assert_eq!(q.dtype, DType::F32);
        assert_eq!(q.meta.shape()[0], batch);
        assert_eq!(q.meta.shape()[1], seq);
        assert!(q.meta.shape()[2] > 0 && q.meta.shape()[2].is_multiple_of(dim));
        k.assert_is_on_same_device(q);
        empty(q, q.meta.shape().clone(), q.dtype)
    });
    let heads = query.as_ref().map_or(0, |q| q.meta.shape()[2] / dim);
    let query_pairs = if factors.is_some() {
        batch * seq * heads.div_ceil(heads.min(8)) * (dim / 2)
    } else {
        query.as_ref().map_or(0, |q| q.meta.num_elements() / 2)
    };
    let pairs = k.meta.num_elements() / 2 + query_pairs;
    let double = k.client.features().supports_type(FloatKind::F64);
    let launch = match (double, cache_k.dtype) {
        (true, DType::F16) => ops::append::launch_unchecked::<f64, f16>,
        (true, _) => ops::append::launch_unchecked::<f64, f32>,
        (false, DType::F16) => ops::append::launch_unchecked::<f32, f16>,
        (false, _) => ops::append::launch_unchecked::<f32, f32>,
    };
    unsafe {
        launch(
            &k.client,
            CubeCount::new_1d(pairs.div_ceil(128) as u32),
            CubeDim::new_1d(128),
            k.clone().into_tensor_arg(),
            v.into_tensor_arg(),
            cache_k.clone().into_tensor_arg(),
            cache_v.clone().into_tensor_arg(),
            query.map(CubeTensor::into_tensor_arg).into(),
            rotated.clone().map(CubeTensor::into_tensor_arg).into(),
            positions_arg(dynamic).into(),
            factors.into(),
            seq,
            kv,
            capacity,
            position,
            dim,
            base.to_bits(),
            heads,
        );
    }
    (rotated, cache_k, cache_v)
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData, activation};

    #[test]
    fn wide_keys_are_limited_to_long_full_attention_on_ada() {
        assert!(!use_wide_key("ptx_sm89", 4096, 0));
        assert!(use_wide_key("ptx_sm89", 4097, 0));
        assert!(!use_wide_key("ptx_sm89", 8192, 4096));
        assert!(!use_wide_key("ptx_sm90", 8192, 0));
        assert!(!use_wide_key("msl_Apple M1 Max", 8192, 0));
    }

    #[test]
    fn merge_plan_targets_profiled_devices_and_partition_counts() {
        let baseline = MergePlan::default();
        assert_eq!(decode_merge("ptx_sm89", 32), baseline);
        assert_eq!(decode_merge("ptx_sm90", 65), baseline);
        assert_eq!(decode_merge("msl_Apple M1 Max", 8), baseline);
        assert_eq!(decode_merge("msl_Apple M2", 65), baseline);
        assert!(decode_merge("msl_Apple M1 Max", 9).striped);
        let long = decode_merge("ptx_sm89", 33);
        assert!(long.pipelined && long.aligned && !long.striped);
    }

    #[test]
    fn two_head_decode_defaults_to_long_m1_max_tiles() {
        assert!(!use_two_head_decode("msl_Apple M1 Max", 1024));
        assert!(use_two_head_decode("msl_Apple M1 Max", 4096));
        assert!(!use_two_head_decode("msl_Apple M2", 8192));
        assert!(!use_two_head_decode("ptx_sm89", 4096));
        #[cfg(not(feature = "kernel-bench"))]
        assert!(!use_two_head_decode("ptx_sm89", 32768));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn dspark_top8_matches_serial_routing_cuda() {
        let device = Device::cuda(0);
        for tokens in [2, 4, 8] {
            let values = (0..tokens * 128)
                .map(|i| match (i + i / 128) % 97 {
                    0 => f32::INFINITY,
                    1 => f32::NAN,
                    2 => f32::NEG_INFINITY,
                    3..=7 => 0.75f32,
                    _ => -((i * 29 % 103) as f32) / 107.,
                })
                .collect::<Vec<_>>();
            let (weights, ids) = topk(
                Tensor::<2>::from_data(TensorData::new(values.clone(), [tokens, 128]), &device),
                8,
            );
            let mut expected = Vec::new();
            let mut indices = Vec::new();
            for row in values.chunks_exact(128) {
                let (w, id) = topk(
                    Tensor::<2>::from_data(TensorData::new(row.to_vec(), [1, 128]), &device),
                    8,
                );
                expected.push(w);
                indices.push(id);
            }
            assert_eq!(
                weights.into_data().as_bytes(),
                Tensor::cat(expected, 0).into_data().as_bytes()
            );
            assert_eq!(
                ids.into_data().as_bytes(),
                Tensor::cat(indices, 0).into_data().as_bytes()
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn warp_topk_matches_reference_values_indices_and_ties_cuda() {
        warp_topk_matches_reference_values_indices_and_ties(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn warp_topk_matches_reference_values_indices_and_ties_metal() {
        warp_topk_matches_reference_values_indices_and_ties(Device::metal());
    }

    fn warp_topk_matches_reference_values_indices_and_ties(device: Device) {
        for experts in [4usize, 32, 33, 127, 128, 129, 256] {
            for tokens in [1usize, 3] {
                for ties in [false, true] {
                    let values: Vec<f32> = (0..experts * tokens)
                        .map(|i| {
                            if ties {
                                0.5
                            } else {
                                ((i * 17 % 43) as f32 - 21.0) * 0.02
                            }
                        })
                        .collect();
                    let transposed: Vec<f32> = (0..experts)
                        .flat_map(|e| {
                            (0..tokens).map({
                                let values = &values;
                                move |t| values[t * experts + e]
                            })
                        })
                        .collect();
                    let input = Tensor::<2>::from_data(
                        TensorData::new(transposed, [experts, tokens]),
                        &device,
                    )
                    .transpose();
                    for count in [1usize, 2, 8, 16].into_iter().filter(|&k| k <= experts) {
                        let (expected_weights, expected_ids) =
                            input.clone().topk_with_indices(count, 1);
                        let (actual_weights, actual_ids) = topk(input.clone(), count);
                        assert_eq!(
                            actual_weights.to_data().try_to_vec::<f32>().unwrap(),
                            expected_weights.to_data().try_to_vec::<f32>().unwrap(),
                            "weights E={experts} M={tokens} K={count} ties={ties}"
                        );
                        assert_eq!(
                            actual_ids.to_data().try_to_vec::<i32>().unwrap(),
                            expected_ids.to_data().try_to_vec::<i32>().unwrap(),
                            "ids E={experts} M={tokens} K={count} ties={ties}"
                        );
                    }
                }
            }
        }
        let inputs = Tensor::<2>::from_data(
            [[
                f32::NEG_INFINITY,
                -0.0,
                0.0,
                f32::INFINITY,
                -1.0,
                1.0,
                -1.0,
                f32::NAN,
            ]],
            &device,
        );
        let (weights, ids) = topk(inputs, 8);
        assert_eq!(
            ids.to_data().try_to_vec::<i32>().unwrap(),
            [3, 5, 1, 2, 4, 6, 0, -1],
        );
        assert_eq!(
            weights.to_data().try_to_vec::<f32>().unwrap(),
            [
                f32::INFINITY,
                1.0,
                0.0,
                0.0,
                -1.0,
                -1.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ],
        );
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn dynamic_positions_match_static_attention_cuda() {
        dynamic_positions_match_static_attention(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn dynamic_positions_match_static_attention_metal() {
        dynamic_positions_match_static_attention(Device::metal());
    }

    fn dynamic_positions_match_static_attention(device: Device) {
        let q = Tensor::<3>::from_data(
            TensorData::new(
                (0..512)
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.013)
                    .collect::<Vec<_>>(),
                [1, 1, 512],
            ),
            &device,
        );
        let values = |factor: usize| {
            Tensor::<4>::from_data(
                TensorData::new(
                    (0..2 * 530 * 128)
                        .map(|i| ((i * factor % 37) as f32 - 18.0) * 0.019)
                        .collect::<Vec<_>>(),
                    [1, 2, 530, 128],
                ),
                &device,
            )
            .cast(FloatDType::F16)
        };
        let k = values(7);
        let v = values(11);
        for position in [1usize, 255, 256, 305, 511] {
            for window in [0usize, 3] {
                let keys = if window == 0 {
                    position + 1
                } else {
                    (position + 1).min(window)
                };
                let expected = attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    4,
                    2,
                    128,
                    position,
                    position + 1 - keys,
                    window,
                    keys,
                )
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                let actual = graph_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    Tensor::<1, Int>::from_data([position as i32], &device),
                    4,
                    2,
                    128,
                    if window == 0 { 512 } else { window },
                    window,
                )
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 2e-6,
                        "position {position}, window {window}: {a} != {b}"
                    );
                }
            }
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn dspark_bidirectional_window_matches_reference_cuda() {
        let device = Device::cuda(0);
        const DIM: usize = 128;
        for (window, length, pos) in [(256usize, 1usize, 24usize), (256, 3, 257), (4096, 7, 4101)] {
            let capacity = window + length - 1;
            // Place absolute positions in V. Uniform attention must average
            // the visible interval, including all future rows of this draft.
            let mut values = vec![-1e6f32; capacity * DIM];
            for t in (pos + 1).saturating_sub(window)..pos + length {
                let start = t % capacity * DIM;
                values[start..start + DIM].fill(t as f32);
            }
            let result = draft_attention(
                Tensor::zeros([1, length, 2 * DIM], &device),
                Tensor::zeros([1, 1, capacity, DIM], &device),
                Tensor::from_data(TensorData::new(values, [1, 1, capacity, DIM]), &device),
                Tensor::<1, Int>::from_data([pos as i32], &device),
                window,
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            for (i, row) in result.chunks_exact(2 * DIM).enumerate() {
                let first = (pos + i + 1).saturating_sub(window);
                let expected = (first + pos + length - 1) as f32 / 2.;
                assert!(
                    row.iter().all(|v| (v - expected).abs() < 0.002),
                    "position {pos}, row {i}, {} vs {expected}",
                    row[0]
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn dspark_graph_attention_matches_serial_across_wrap_cuda() {
        let device = Device::cuda(0);
        let (heads, kv, dim, window) = (32, 4, 128, 512);
        let capacity = window + 7;
        let data = |n, stride| {
            (0..n)
                .map(|i: usize| ((i * stride % 127) as f32 - 63.) / 67.)
                .collect::<Vec<_>>()
        };
        let input = |width, stride| {
            Tensor::<3>::from_data(
                TensorData::new(data(8 * width, stride), [1, 8, width]),
                &device,
            )
        };
        let q = input(heads * dim, 7);
        let k = input(kv * dim, 11);
        let v = input(kv * dim, 17);
        let cache = |stride| {
            Tensor::<4>::from_data(
                TensorData::new(data(kv * capacity * dim, stride), [1, kv, capacity, dim]),
                &device,
            )
            .cast(FloatDType::F16)
        };
        // The writes straddle the physical ring boundary. The first
        // query must still see the oldest key in its own logical window.
        let run = |width: usize| {
            let (mut keys, mut values) = (cache(19), cache(23));
            let mut output = Vec::new();
            for i in (0..8).step_by(width) {
                let pos = Tensor::<1, Int>::from_data([(capacity - 1 + i) as i32], &device);
                let rows = |x: &Tensor<3>| x.clone().slice([0..1, i..i + width, 0..x.dims()[2]]);
                let (rotated, next_k, next_v) = graph_rotate_and_cache(
                    rows(&q),
                    rows(&k),
                    rows(&v),
                    keys,
                    values,
                    pos.clone(),
                    50000.,
                );
                (keys, values) = (next_k, next_v);
                let result = graph_attention(
                    rotated,
                    keys.clone(),
                    values.clone(),
                    pos,
                    heads,
                    kv,
                    dim,
                    window,
                    window,
                );
                output.extend(result.into_data().try_to_vec::<f32>().unwrap());
            }
            output
        };
        let expected = run(1);
        for width in [2, 4, 8] {
            assert_eq!(run(width), expected, "width {width}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn long_decode_matches_reference_for_prefix_and_wrapped_cache_cuda() {
        long_decode_matches_reference_for_prefix_and_wrapped_cache(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn long_decode_matches_reference_for_prefix_and_wrapped_cache_metal() {
        long_decode_matches_reference_for_prefix_and_wrapped_cache(Device::metal());
    }

    fn long_decode_matches_reference_for_prefix_and_wrapped_cache(device: Device) {
        let (heads, kv, dim) = (4, 2, 128);
        let data = |len: usize, step: usize| {
            (0..len)
                .map(|i| ((i * step % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>()
        };
        let q = Tensor::<3>::from_data(
            TensorData::new(data(heads * dim, 29), [1, 1, heads * dim]),
            &device,
        );
        for (capacity, bound, window, position) in [
            (2048, 1536, 0, 1380),
            (2048, 2048, 2048, 5494),
            (8192, 6000, 6000, 9351),
        ] {
            let cache = |step| {
                Tensor::<4>::from_data(
                    TensorData::new(data(kv * capacity * dim, step), [1, kv, capacity, dim]),
                    &device,
                )
                .cast(FloatDType::F16)
            };
            let k = cache(7);
            let v = cache(17);
            let count = (position + 1).min(bound);
            let expected = attention_matrix(
                q.clone(),
                k.clone().cast(FloatDType::F32),
                v.clone().cast(FloatDType::F32),
                heads,
                kv,
                dim,
                position,
                position + 1 - count,
                window,
                count,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            let actual = graph_attention(
                q.clone(),
                k,
                v,
                Tensor::<1, Int>::from_data([position as i32], &device),
                heads,
                kv,
                dim,
                bound,
                window,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(actual.iter().all(|x| x.is_finite()));
            assert!(
                error < 2e-5,
                "position {position}, window {window}: {error}"
            );
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn half_kv_attention_matches_rounded_f32_cuda() {
        half_kv_attention_matches_rounded_f32(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn half_kv_attention_matches_rounded_f32_metal() {
        half_kv_attention_matches_rounded_f32(Device::metal());
    }

    fn half_kv_attention_matches_rounded_f32(device: Device) {
        let q = Tensor::<3>::from_data(
            TensorData::new(
                (0..4 * 128)
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.013)
                    .collect::<Vec<_>>(),
                [1, 1, 512],
            ),
            &device,
        );
        let values = |factor: usize| {
            Tensor::<4>::from_data(
                TensorData::new(
                    (0..2 * 530 * 128)
                        .map(|i| ((i * factor % 37) as f32 - 18.0) * 0.019)
                        .collect::<Vec<_>>(),
                    [1, 2, 530, 128],
                ),
                &device,
            )
            .cast(FloatDType::F16)
        };
        let k = values(7);
        let v = values(11);
        for window in [0, 3] {
            let a = attention(
                q.clone(),
                k.clone(),
                v.clone(),
                4,
                2,
                128,
                1040,
                528,
                window,
                513,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            let b = attention(
                q.clone(),
                k.clone().cast(FloatDType::F32),
                v.clone().cast(FloatDType::F32),
                4,
                2,
                128,
                1040,
                528,
                window,
                513,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() < 2e-6, "half KV {a} != rounded F32 {b}");
            }
        }
        let (grown_k, grown_v) = cache_resize(k.clone(), v.clone(), 1024, 530);
        assert_eq!(grown_k.dtype(), DType::F16);
        assert_eq!(grown_v.dtype(), DType::F16);
        let old = k
            .cast(FloatDType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let new = grown_k
            .cast(FloatDType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for h in 0..2 {
            for i in 0..530 * 128 {
                assert_eq!(old[h * 530 * 128 + i], new[h * 1024 * 128 + i]);
            }
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn native_rope_matches_reference_cuda() {
        native_rope_matches_reference(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn native_rope_matches_reference_metal() {
        native_rope_matches_reference(Device::metal());
    }

    fn native_rope_matches_reference(device: Device) {
        let double = attention_client(&device)
            .unwrap()
            .features()
            .supports_type(FloatKind::F64);
        for (dim, heads) in [(2, 4), (128, 6), (128, 17)] {
            let data: Vec<f32> = (0..2 * 3 * heads * dim)
                .map(|i| (i as f32 % 17.0 - 8.0) * 0.125)
                .collect();
            let x = Tensor::<3>::from_data(TensorData::new(data, [2, 3, heads * dim]), &device);
            for position in [0, 1, 4095, 4096] {
                let actual = rope(x.clone(), heads, dim, position, 50000.0)
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let expected = super::super::reference::rotary(
                    x.clone().reshape([2, 3, heads, dim]).swap_dims(1, 2),
                    position,
                    50000.0,
                    &device,
                )
                .swap_dims(1, 2)
                .reshape([2, 3, heads * dim])
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                // Rounding a frequency to FP32 introduces a phase error proportional
                // to the position. The reference evaluates the angle in FP64.
                let tolerance = if double {
                    2e-6
                } else {
                    2e-6 + (position + 2) as f32 * f32::EPSILON
                };
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| {
                        assert!(a.is_finite() && b.is_finite());
                        (a - b).abs()
                    })
                    .fold(0.0, f32::max);
                eprintln!("position {position}, dim {dim}: max rotary error {error}");
                assert!(
                    error < tolerance,
                    "position {position}, dim {dim}: {error} >= {tolerance}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn shared_rotary_factors_match_separate_ops_with_wrapped_cache_cuda() {
        shared_rotary_factors_match_separate_ops_with_wrapped_cache(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn shared_rotary_factors_match_separate_ops_with_wrapped_cache_metal() {
        shared_rotary_factors_match_separate_ops_with_wrapped_cache(Device::metal());
    }

    fn shared_rotary_factors_match_separate_ops_with_wrapped_cache(device: Device) {
        let (batch, seq, heads, kv, dim, capacity) = (2, 64, 10, 2, 16, 96);
        let input = |width, seed| {
            let data: Vec<f32> = (0..batch * seq * width)
                .map(|i| (((i + seed) % 37) as f32 - 18.0) * 0.125)
                .collect();
            Tensor::<3>::from_data(TensorData::new(data, [batch, seq, width]), &device)
        };
        let q = input(heads * dim, 0);
        let k = input(kv * dim, 11);
        let v = input(kv * dim, 17);
        let mut rotations = super::super::RotaryCache::default();
        for (position, base) in [(71, 50_000.0), (71, 10_000.0), (257, 10_000.0)] {
            let factors = rotations
                .prefill_factors(&device, seq, dim, position, base)
                .unwrap();
            for dtype in [FloatDType::F16, FloatDType::F32] {
                let shape = [batch, kv, capacity, dim];
                let cache_k = Tensor::<4>::full(shape, 1.0, &device).cast(dtype);
                let cache_v = Tensor::<4>::full(shape, -1.0, &device).cast(dtype);
                let expected_q = rope(q.clone(), heads, dim, position, base);
                let (expected_k, expected_v) = cache_write(
                    k.clone(),
                    v.clone(),
                    cache_k.clone(),
                    cache_v.clone(),
                    position,
                    base,
                );
                let (actual_q, actual_k, actual_v) =
                    factors.rotate_and_cache(q.clone(), k.clone(), v.clone(), cache_k, cache_v);
                assert_eq!(
                    actual_q.to_data().as_bytes(),
                    expected_q.to_data().as_bytes()
                );
                assert_eq!(
                    actual_k.to_data().as_bytes(),
                    expected_k.to_data().as_bytes()
                );
                assert_eq!(
                    actual_v.to_data().as_bytes(),
                    expected_v.to_data().as_bytes()
                );
            }
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn batched_and_native_attention_read_wrapped_ring_cuda() {
        for (dim, seq, keys) in [(64, 7, 513), (128, 32, 1024), (256, 5, 1025)] {
            check_attention_range(Device::cuda(0), dim, seq, keys, keys + 15, 4);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires Ada CUDA"]
    fn long_prefill_matches_cubek_on_contiguous_and_wrapped_cache_cuda() {
        let device = cubecl::Device::cuda(0).unwrap();
        let client = device.client();
        if client.properties().identity.fingerprint != "ptx_sm89" {
            return;
        }
        let mut seed = 42u32;
        let mut tensor = |shape: Shape, dtype: DType| {
            let mut data = Vec::with_capacity(shape.num_elements() * dtype.size());
            for _ in 0..shape.num_elements() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = seed as i32 as f32 / 1073741824.0;
                if dtype == DType::F16 {
                    data.extend(f16::from_f32(value).to_le_bytes());
                } else {
                    data.extend(value.to_le_bytes());
                }
            }
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                client.create_from_slice(&data),
                dtype,
            )
        };
        let q = tensor(Shape::new([1, 1024, 4096]), DType::F32);
        let k = tensor(Shape::new([1, 4, 8192, 128]), DType::F16);
        let v = tensor(Shape::new([1, 4, 8192, 128]), DType::F16);
        assert!(long_prefill(&q, &k, &v, 0, 0, 0, 1024).is_none());
        for (keys, start, window) in [
            (2048, 0, 0),
            (8192, 0, 0),
            (4096, 0, 4096),
            (5119, 1, 4096),
            (5119, 8192 + 4097, 4096),
            (5127, 8191, 4096),
            (4099, 12345, 0),
        ] {
            let position = start + keys - 1024;
            let expected = tiled_prefill(&q, &k, &v, position, start, window, keys).unwrap();
            let actual = long_prefill(&q, &k, &v, position, start, window, keys).unwrap();
            let expected = client.read_one(expected.handle).unwrap();
            let actual = client.read_one(actual.handle).unwrap();
            let a: &[u8] = actual.as_ref();
            let b: &[u8] = expected.as_ref();
            assert!(
                a == b,
                "keys={keys}, start={start}, window={window}, first differing byte {:?}",
                a.iter().zip(b).position(|(x, y)| x != y)
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn tiled_attention_reads_contiguous_cache_range_cuda() {
        for (dim, seq, keys, start) in [(64, 36, 79, 0), (128, 33, 62, 7), (256, 37, 64, 8)] {
            check_attention_range(Device::cuda(0), dim, seq, keys, start, 4);
        }
        check_attention_range(Device::cuda(0), 128, 32, 1024, 1039, 8);
        check_attention_range(Device::cuda(0), 128, 256, 1024, 1039, 8);
        check_attention_range(Device::cuda(0), 128, 64, 2048, 0, 16);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn flash_prefill_reads_wrapped_ring_metal() {
        let device = Device::metal();
        for dim in [64, 128, 256] {
            assert!(flash_enabled(&device, dim));
            check_attention_range(device.clone(), dim, 35, 93, 73, 4);
        }
    }

    fn check_attention_range(
        device: Device,
        dim: usize,
        seq: usize,
        keys: usize,
        start: usize,
        heads: usize,
    ) {
        let (batch, kv, capacity) = (2, 2, keys + 17);
        let data = |n: usize, scale: usize| {
            (0..n)
                .map(|i| ((i * scale % 29) as f32 - 14.0) * 0.03125)
                .collect::<Vec<_>>()
        };
        let q = Tensor::<3>::from_data(
            TensorData::new(
                data(batch * seq * heads * dim, 7),
                [batch, seq, heads * dim],
            ),
            &device,
        );
        let k = data(batch * kv * capacity * dim, 11);
        let v = data(batch * kv * capacity * dim, 13);
        let packed = |x: &[f32]| {
            Tensor::<4>::from_data(
                TensorData::new(x.to_vec(), [batch, kv, capacity, dim]),
                &device,
            )
        };
        let ordered = |x: &[f32]| {
            let mut values = Vec::new();
            for bh in 0..batch * kv {
                for key in 0..keys {
                    let offset = (bh * capacity + (start + key) % capacity) * dim;
                    values.extend_from_slice(&x[offset..offset + dim]);
                }
            }
            Tensor::<4>::from_data(TensorData::new(values, [batch, kv, keys, dim]), &device)
        };
        for window in [0, 3] {
            let expected = attention(
                q.clone(),
                ordered(&k),
                ordered(&v),
                heads,
                kv,
                dim,
                keys - seq,
                0,
                window,
                keys,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            for dtype in [FloatDType::F16, FloatDType::F32] {
                let flash = Tensor::<3>::from_dispatch(Dispatch::flash_prefill_gqa(
                    q.clone().into_dispatch(),
                    packed(&k).cast(dtype).into_dispatch(),
                    packed(&v).cast(dtype).into_dispatch(),
                    heads,
                    kv,
                    dim,
                    start + keys - seq,
                    start,
                    window,
                    keys,
                ))
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                // The tiled path uses FP16 operands for the attention matrix
                // products even though the query and output are stored as FP32.
                let tolerance = if seq >= 32 && dtype == FloatDType::F16 {
                    3e-4
                } else {
                    2e-5
                };
                for (a, b) in expected.iter().zip(flash) {
                    assert!((a - b).abs() < tolerance, "flash {b} != {a}");
                }
            }
            let native = attention(
                q.clone(),
                packed(&k),
                packed(&v),
                heads,
                kv,
                dim,
                start + keys - seq,
                start,
                window,
                keys,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            let batched = attention_matrix(
                q.clone(),
                packed(&k),
                packed(&v),
                heads,
                kv,
                dim,
                start + keys - seq,
                start,
                window,
                keys,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            for ((a, b), c) in expected.iter().zip(native).zip(batched) {
                assert!((a - b).abs() < 2e-6, "native {b} != {a}");
                assert!((a - c).abs() < 2e-4, "batched {c} != {a}");
            }
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn native_gqa_matches_reference_partitions_and_masks_cuda() {
        native_gqa_matches_reference_partitions_and_masks(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn native_gqa_matches_reference_partitions_and_masks_metal() {
        native_gqa_matches_reference_partitions_and_masks(Device::metal());
    }

    fn native_gqa_matches_reference_partitions_and_masks(device: Device) {
        for dim in [2, 128] {
            for keys in [7, 513] {
                let capacity = keys + 17;
                let data = |n: usize, s: usize| {
                    (0..n)
                        .map(|i| ((i * s % 29) as f32 - 14.0) * 0.03125)
                        .collect::<Vec<_>>()
                };
                let q_host = data(2 * 3 * 4 * dim, 7);
                let k_host = data(2 * 2 * capacity * dim, 11);
                let v_host = data(2 * 2 * capacity * dim, 13);
                let q = Tensor::<3>::from_data(
                    TensorData::new(data(2 * 3 * 4 * dim, 7), [2, 3, 4 * dim]),
                    &device,
                );
                let k = Tensor::<4>::from_data(
                    TensorData::new(k_host.clone(), [2, 2, capacity, dim]),
                    &device,
                );
                let v = Tensor::<4>::from_data(
                    TensorData::new(v_host.clone(), [2, 2, capacity, dim]),
                    &device,
                );
                for window in [0, 3] {
                    let position = keys - 3;
                    let actual = attention(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        4,
                        2,
                        dim,
                        position,
                        0,
                        window,
                        keys,
                    )
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                    let expanded_k = k
                        .clone()
                        .slice([0..2, 0..2, 0..keys, 0..dim])
                        .unsqueeze_dim::<5>(2)
                        .repeat_dim(2, 2)
                        .reshape([2, 4, keys, dim]);
                    let expanded_v = v
                        .clone()
                        .slice([0..2, 0..2, 0..keys, 0..dim])
                        .unsqueeze_dim::<5>(2)
                        .repeat_dim(2, 2)
                        .reshape([2, 4, keys, dim]);
                    let scores = q
                        .clone()
                        .reshape([2, 3, 4, dim])
                        .swap_dims(1, 2)
                        .matmul(expanded_k.swap_dims(2, 3))
                        * (1.0 / (dim as f64).sqrt());
                    let mask = super::super::attention_mask(3, keys, position, 0, window, &device);
                    let expected = activation::softmax(scores + mask, 3)
                        .matmul(expanded_v)
                        .swap_dims(1, 2)
                        .reshape([2, 3, 4 * dim])
                        .to_data()
                        .try_to_vec::<f32>()
                        .unwrap();
                    let mut cpu = Vec::new();
                    for b in 0..2 {
                        for s in 0..3 {
                            for h in 0..4 {
                                let visible: Vec<usize> = (0..keys)
                                    .filter(|&t| {
                                        t <= position + s
                                            && (window == 0 || position + s - t < window)
                                    })
                                    .collect();
                                let scores: Vec<f64> = visible
                                    .iter()
                                    .map(|&t| {
                                        (0..dim)
                                            .map(|d| {
                                                q_host[((b * 3 + s) * 4 + h) * dim + d] as f64
                                                    * k_host
                                                        [((b * 2 + h / 2) * capacity + t) * dim + d]
                                                        as f64
                                            })
                                            .sum::<f64>()
                                            / (dim as f64).sqrt()
                                    })
                                    .collect();
                                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                let weights: Vec<f64> =
                                    scores.iter().map(|s| (s - max).exp()).collect();
                                let denominator: f64 = weights.iter().sum();
                                for d in 0..dim {
                                    cpu.push(
                                        visible
                                            .iter()
                                            .zip(&weights)
                                            .map(|(&t, &w)| {
                                                w * v_host
                                                    [((b * 2 + h / 2) * capacity + t) * dim + d]
                                                    as f64
                                            })
                                            .sum::<f64>()
                                            / denominator,
                                    );
                                }
                            }
                        }
                    }
                    let native_error = actual
                        .iter()
                        .zip(&cpu)
                        .map(|(&a, &b)| (a as f64 - b).abs())
                        .fold(0.0, f64::max);
                    let reference_error = expected
                        .iter()
                        .zip(&cpu)
                        .map(|(&a, &b)| (a as f64 - b).abs())
                        .fold(0.0, f64::max);
                    println!(
                        "dim={dim},keys={keys},window={window}: native error {native_error}, Burn error {reference_error}"
                    );
                    assert!(native_error < 2e-5, "native attention error {native_error}");
                }
            }
        }
    }
}
