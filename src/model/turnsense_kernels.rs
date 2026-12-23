//! CubeCL prefill kernels registered in Burn's fusion stream.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    nn::RmsNorm,
    tensor::{DType, Shape, Tensor as BurnTensor, ops::AttentionModuleOptions},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use half::f16;

pub(super) fn rms_norm(x: BurnTensor<3>, norm: &RmsNorm) -> BurnTensor<3> {
    BurnTensor::from_dispatch(Dispatch::turnsense_rms_norm(
        x.into_dispatch(),
        norm.gamma.val().into_dispatch(),
        norm.epsilon as f32,
    ))
}

pub(super) fn rms_norm_matrix(
    x: BurnTensor<2>,
    weight: BurnTensor<2>,
    epsilon: f32,
) -> BurnTensor<2> {
    BurnTensor::from_dispatch(Dispatch::turnsense_rms_norm(
        x.into_dispatch(),
        weight.into_dispatch(),
        epsilon,
    ))
}

pub(super) fn add_rms_norm(
    residual: BurnTensor<3>,
    update: BurnTensor<3>,
    norm: &RmsNorm,
) -> (BurnTensor<3>, BurnTensor<3>) {
    add_rms_norm_weighted(residual, update, norm.gamma.val(), norm.epsilon as f32)
}

pub(super) fn add_rms_norm_weighted<const D: usize>(
    residual: BurnTensor<D>,
    update: BurnTensor<D>,
    weight: BurnTensor<1>,
    epsilon: f32,
) -> (BurnTensor<D>, BurnTensor<D>) {
    let (sum, normalized) = Dispatch::turnsense_add_rms_norm(
        residual.into_dispatch(),
        update.into_dispatch(),
        weight.into_dispatch(),
        epsilon,
    );
    (
        BurnTensor::from_dispatch(sum),
        BurnTensor::from_dispatch(normalized),
    )
}

pub(super) fn swiglu<const D: usize>(gate: BurnTensor<D>, up: BurnTensor<D>) -> BurnTensor<D> {
    BurnTensor::from_dispatch(Dispatch::turnsense_swiglu(
        gate.into_dispatch(),
        up.into_dispatch(),
    ))
}

pub(super) fn rotate_qk(
    q: BurnTensor<3>,
    k: BurnTensor<3>,
    cos: BurnTensor<4>,
    sin: BurnTensor<4>,
) -> (BurnTensor<3>, BurnTensor<3>) {
    let (q, k) = Dispatch::turnsense_rotate_qk(
        q.into_dispatch(),
        k.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
    );
    (BurnTensor::from_dispatch(q), BurnTensor::from_dispatch(k))
}

pub(super) fn llama_rope_qk(
    q: BurnTensor<4>,
    k: BurnTensor<4>,
    cos: BurnTensor<4>,
    sin: BurnTensor<4>,
) -> (BurnTensor<4>, BurnTensor<4>) {
    let (q, k) = Dispatch::turnsense_llama_rope_qk(
        q.into_dispatch(),
        k.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
    );
    (BurnTensor::from_dispatch(q), BurnTensor::from_dispatch(k))
}

pub(super) fn flash_attention(
    q: BurnTensor<3>,
    k: BurnTensor<3>,
    v: BurnTensor<3>,
    cos: BurnTensor<4>,
    sin: BurnTensor<4>,
) -> BurnTensor<3> {
    let (q, k, v) = Dispatch::turnsense_pack_qkv(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
    );
    let ctx = burn::tensor::module::attention(
        BurnTensor::<4>::from_dispatch(q),
        BurnTensor::<4>::from_dispatch(k),
        BurnTensor::<4>::from_dispatch(v),
        None,
        None,
        None,
        AttentionModuleOptions {
            is_causal: true,
            ..Default::default()
        },
    );
    BurnTensor::from_dispatch(Dispatch::turnsense_unpack_attention(ctx.into_dispatch()))
}

#[backend_extension(Cube, Fusion)]
trait TurnSenseBackend: burn::backend::Backend {
    #[fusion(dtype = x, shape = x)]
    fn turnsense_rms_norm(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        epsilon: f32,
    ) -> FloatTensor<Self>;

    #[fusion(meta = |residual,_update,_weight,_epsilon| (residual.clone(), residual.clone()))]
    fn turnsense_add_rms_norm(
        residual: FloatTensor<Self>,
        update: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        epsilon: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = gate, shape = gate)]
    fn turnsense_swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self>;

    #[fusion(meta = |q,k,_cos,_sin| (q.clone(), k.clone()))]
    fn turnsense_rotate_qk(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = |q,k,_cos,_sin| (q.clone(), k.clone()))]
    fn turnsense_llama_rope_qk(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = |q,k,v,_cos,_sin| {
        let (mut q, mut k, mut v) = (q.clone(), k.clone(), v.clone());
        q.shape = Shape::new([1, q.shape[2] / 64, q.shape[1], 64]);
        k.shape = Shape::new([1, k.shape[2] / 64, k.shape[1], 64]);
        v.shape = k.shape.clone();
        q.dtype = DType::F16;
        k.dtype = DType::F16;
        v.dtype = DType::F16;
        (q, k, v)
    })]
    fn turnsense_pack_qkv(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = DType::F32, shape = Shape::new([1, ctx[2], ctx[1] * ctx[3]]))]
    fn turnsense_unpack_attention(ctx: FloatTensor<Self>) -> FloatTensor<Self>;
}

fn empty_like(x: &CubeTensor, shape: Shape, dtype: DType) -> CubeTensor {
    CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        shape.clone(),
        x.client.empty(shape.num_elements() * dtype.size()),
        dtype,
    )
}

impl TurnSenseBackend for CubeBackend {
    fn turnsense_llama_rope_qk(
        q: CubeTensor,
        k: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let cos = into_contiguous(cos);
        let sin = into_contiguous(sin);
        let q_shape = q.meta.shape().clone();
        let k_shape = k.meta.shape().clone();
        let seq = q_shape[1];
        let dim = q_shape[3];
        assert_eq!(q_shape[0], 1);
        assert_eq!(k_shape[0], 1);
        assert_eq!(k_shape[1], seq);
        assert_eq!(k_shape[3], dim);
        assert!(dim.is_multiple_of(2));
        assert_eq!(cos.meta.shape().as_slice(), [1, seq, 1, dim / 2]);
        assert_eq!(sin.meta.shape(), cos.meta.shape());
        assert!([&q, &k, &cos, &sin].iter().all(|t| t.dtype == DType::F32));
        let q_pairs = q_shape.num_elements() / 2;
        let k_pairs = k_shape.num_elements() / 2;
        let out_q = empty_like(&q, q_shape.clone(), DType::F32);
        let out_k = empty_like(&k, k_shape.clone(), DType::F32);
        unsafe {
            llama_rope_qk_rows::launch_unchecked(
                &q.client,
                CubeCount::Static((q_pairs + k_pairs).div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                out_q.clone().into_tensor_arg(),
                out_k.clone().into_tensor_arg(),
                q_pairs,
                k_pairs,
                q_shape[2],
                k_shape[2],
                dim,
            );
        }
        (out_q, out_k)
    }

    fn turnsense_rms_norm(x: CubeTensor, weight: CubeTensor, epsilon: f32) -> CubeTensor {
        let x = into_contiguous(x);
        let weight = into_contiguous(weight);
        let shape = x.meta.shape();
        let width = shape[shape.num_dims() - 1];
        let rows = shape.num_elements() / width;
        let weight_shape = weight.meta.shape().as_slice();
        // Hyper-connection weights repeat once per token over the four streams.
        let weight_rows = match weight_shape {
            [w] if *w == width => 1,
            [n, w] if *w == width && *n > 0 && rows.is_multiple_of(*n) => *n,
            _ => panic!("invalid RMS weight shape"),
        };
        assert!(width.is_multiple_of(4));
        assert_eq!((x.dtype, weight.dtype), (DType::F32, DType::F32));
        let out = empty_like(&x, shape.clone(), DType::F32);
        let plane = x.client.properties().hardware.plane_size_max as usize;
        assert!(matches!(plane, 16 | 32 | 64));
        unsafe {
            rms_norm_rows::launch_unchecked(
                &x.client,
                CubeCount::Static(rows.div_ceil(128 / plane) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                weight.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                epsilon,
                rows,
                width / 4,
                weight_rows,
                if rows == 4
                    && width == 2048
                    && plane == 32
                    && crate::target::Target::cube(&x.device) == crate::target::Target::Cuda
                {
                    width / 4 / plane
                } else {
                    decoder_chunks(&x, rows, width, plane)
                },
            );
        }
        out
    }

    fn turnsense_add_rms_norm(
        residual: CubeTensor,
        update: CubeTensor,
        weight: CubeTensor,
        epsilon: f32,
    ) -> (CubeTensor, CubeTensor) {
        let residual = into_contiguous(residual);
        let update = into_contiguous(update);
        let weight = into_contiguous(weight);
        let shape = residual.meta.shape();
        let width = shape[shape.num_dims() - 1];
        let rows = shape.num_elements() / width;
        assert_eq!(shape, update.meta.shape());
        assert!(width.is_multiple_of(4) && weight.meta.shape().as_slice() == [width]);
        assert_eq!(
            (residual.dtype, update.dtype, weight.dtype),
            (DType::F32, DType::F32, DType::F32)
        );
        let sum = empty_like(&residual, shape.clone(), DType::F32);
        let normalized = empty_like(&residual, shape.clone(), DType::F32);
        let plane = residual.client.properties().hardware.plane_size_max as usize;
        assert!(matches!(plane, 16 | 32 | 64));
        unsafe {
            add_rms_norm_rows::launch_unchecked(
                &residual.client,
                CubeCount::Static(rows.div_ceil(128 / plane) as u32, 1, 1),
                CubeDim::new_1d(128),
                residual.clone().into_tensor_arg(),
                update.into_tensor_arg(),
                weight.into_tensor_arg(),
                sum.clone().into_tensor_arg(),
                normalized.clone().into_tensor_arg(),
                epsilon,
                rows,
                width / 4,
                decoder_chunks(&residual, rows, width, plane),
            );
        }
        (sum, normalized)
    }

    fn turnsense_swiglu(gate: CubeTensor, up: CubeTensor) -> CubeTensor {
        let gate = into_contiguous(gate);
        let up = into_contiguous(up);
        let shape = gate.meta.shape();
        let count = shape.num_elements();
        assert!(count.is_multiple_of(4) && shape == up.meta.shape());
        assert_eq!((gate.dtype, up.dtype), (DType::F32, DType::F32));
        let out = empty_like(&gate, shape.clone(), DType::F32);
        unsafe {
            swiglu_elements::launch_unchecked(
                &gate.client,
                CubeCount::Static((count / 4).div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                gate.clone().into_tensor_arg(),
                up.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                count / 4,
            );
        }
        out
    }

    fn turnsense_rotate_qk(
        q: CubeTensor,
        k: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let cos = into_contiguous(cos);
        let sin = into_contiguous(sin);
        let q_shape = q.meta.shape();
        let k_shape = k.meta.shape();
        let queries = q_shape[1];
        let keys = k_shape[1];
        let heads = q_shape[2] / 64;
        let kv_heads = k_shape[2] / 64;
        debug_assert!(queries > 0 && queries <= keys);
        debug_assert_eq!(cos.meta.shape().as_slice(), [1, keys, 1, 32]);
        debug_assert_eq!(sin.meta.shape(), cos.meta.shape());
        debug_assert!([&q, &k, &cos, &sin].iter().all(|t| t.dtype == DType::F32));
        let q_pairs = q_shape.num_elements() / 8;
        let k_pairs = k_shape.num_elements() / 8;
        let out_q = empty_like(&q, q_shape.clone(), DType::F32);
        let out_k = empty_like(&k, k_shape.clone(), DType::F32);
        unsafe {
            rotate_qk_rows::launch_unchecked(
                &q.client,
                CubeCount::Static((q_pairs + k_pairs).div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                out_q.clone().into_tensor_arg(),
                out_k.clone().into_tensor_arg(),
                q_pairs,
                k_pairs,
                queries,
                keys,
                heads,
                kv_heads,
            );
        }
        (out_q, out_k)
    }

    fn turnsense_pack_qkv(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let cos = into_contiguous(cos);
        let sin = into_contiguous(sin);
        let seq = q.meta.shape()[1];
        let heads = q.meta.shape()[2] / 64;
        let kv_heads = k.meta.shape()[2] / 64;
        assert!(heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads));
        assert_eq!(q.meta.shape().as_slice(), [1, seq, heads * 64]);
        assert_eq!(k.meta.shape().as_slice(), [1, seq, kv_heads * 64]);
        assert_eq!(v.meta.shape(), k.meta.shape());
        assert_eq!(cos.meta.shape().as_slice(), [1, seq, 1, 32]);
        assert_eq!(sin.meta.shape(), cos.meta.shape());
        assert!(
            [&q, &k, &v, &cos, &sin]
                .iter()
                .all(|t| t.dtype == DType::F32)
        );
        let packed = |heads| empty_like(&q, Shape::new([1, heads, seq, 64]), DType::F16);
        let (out_q, out_k, out_v) = (packed(heads), packed(kv_heads), packed(kv_heads));
        unsafe {
            pack_qkv::launch_unchecked(
                &q.client,
                CubeCount::Static(
                    (seq * 8).div_ceil(128) as u32,
                    (heads + 2 * kv_heads) as u32,
                    1,
                ),
                CubeDim::new_1d(128),
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                out_q.clone().into_tensor_arg(),
                out_k.clone().into_tensor_arg(),
                out_v.clone().into_tensor_arg(),
                seq,
                heads,
                kv_heads,
            );
        }
        (out_q, out_k, out_v)
    }

    fn turnsense_unpack_attention(ctx: CubeTensor) -> CubeTensor {
        let ctx = into_contiguous(ctx);
        let heads = ctx.meta.shape()[1];
        let seq = ctx.meta.shape()[2];
        assert_eq!(ctx.dtype, DType::F16);
        assert_eq!(ctx.meta.shape().as_slice(), [1, heads, seq, 64]);
        let out = empty_like(&ctx, Shape::new([1, seq, heads * 64]), DType::F32);
        let count = seq * heads * 16;
        unsafe {
            unpack_attention::launch_unchecked(
                &ctx.client,
                CubeCount::Static(count.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                ctx.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                seq,
                heads,
            );
        }
        out
    }
}

fn decoder_chunks(x: &CubeTensor, rows: usize, width: usize, plane: usize) -> usize {
    if rows == 1 && width == 1024 && x.client.properties().hardware.plane_size_min as usize == plane
    {
        width / 4 / plane
    } else {
        0
    }
}

#[cube(launch_unchecked)]
fn rms_norm_rows(
    x: &Tensor<Vector<f32, Const<4>>>,
    weight: &Tensor<Vector<f32, Const<4>>>,
    out: &mut Tensor<Vector<f32, Const<4>>>,
    epsilon: f32,
    #[comptime] rows: usize,
    #[comptime] width4: usize,
    #[comptime] weight_rows: usize,
    #[comptime] chunks: usize,
) {
    let plane = PLANE_DIM as usize;
    let row = CUBE_POS_X as usize * (128 / plane) + UNIT_POS_X as usize / plane;
    if row >= rows {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let mut squares = Vector::<f32, Const<4>>::new(0.0);
    // A few decoder rows have little work to hide the second load.
    // Keep its values in registers across the plane reduction.
    if comptime!(chunks > 0) {
        let mut values = Array::<Vector<f32, Const<4>>>::new(chunks);
        #[unroll]
        for j in 0..chunks {
            let value = x[row * width4 + lane + j * plane];
            values[j] = value;
            squares += value * value;
        }
        let scale = Vector::<f32, Const<4>>::new(rms_scale(squares, epsilon, width4));
        #[unroll]
        for j in 0..chunks {
            let i = lane + j * plane;
            let offset = row * width4 + i;
            let weight_index = row % weight_rows * width4 + i;
            out[offset] = (values[j] * scale) * weight[weight_index];
        }
        return;
    }
    let mut i = lane;
    while i < width4 {
        let value = x[row * width4 + i];
        squares += value * value;
        i += plane;
    }
    let scale = rms_scale(squares, epsilon, width4);
    let mut i = lane;
    while i < width4 {
        let offset = row * width4 + i;
        let weight_index = row % weight_rows * width4 + i;
        out[offset] = (x[offset] * Vector::<f32, Const<4>>::new(scale)) * weight[weight_index];
        i += plane;
    }
}

#[cube]
pub(super) fn rms_scale(
    squares: Vector<f32, Const<4>>,
    epsilon: f32,
    #[comptime] width4: usize,
) -> f32 {
    let sum = plane_sum(
        squares.extract(0usize)
            + squares.extract(1usize)
            + squares.extract(2usize)
            + squares.extract(3usize),
    );
    1.0 / (sum * comptime!(1.0f32 / (width4 * 4) as f32) + epsilon).sqrt()
}

#[cube(launch_unchecked)]
fn add_rms_norm_rows(
    residual: &Tensor<Vector<f32, Const<4>>>,
    update: &Tensor<Vector<f32, Const<4>>>,
    weight: &Tensor<Vector<f32, Const<4>>>,
    sum: &mut Tensor<Vector<f32, Const<4>>>,
    normalized: &mut Tensor<Vector<f32, Const<4>>>,
    epsilon: f32,
    #[comptime] rows: usize,
    #[comptime] width4: usize,
    #[comptime] chunks: usize,
) {
    let plane = PLANE_DIM as usize;
    let row = CUBE_POS_X as usize * (128 / plane) + UNIT_POS_X as usize / plane;
    if row >= rows {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let row_start = row * width4;
    let mut squares = Vector::<f32, Const<4>>::new(0.0);
    // Keep the sum live across the reduction for a single decoder row.
    if comptime!(chunks > 0) {
        let mut values = Array::<Vector<f32, Const<4>>>::new(chunks);
        #[unroll]
        for j in 0..chunks {
            let i = lane + j * plane;
            let value = residual[i] + update[i];
            sum[i] = value;
            values[j] = value;
            squares += value * value;
        }
        let scale = Vector::<f32, Const<4>>::new(rms_scale(squares, epsilon, width4));
        #[unroll]
        for j in 0..chunks {
            let i = lane + j * plane;
            normalized[i] = (values[j] * scale) * weight[i];
        }
        return;
    }
    let mut i = lane;
    while i < width4 {
        let offset = row_start + i;
        let value = residual[offset] + update[offset];
        sum[offset] = value;
        squares += value * value;
        i += plane;
    }
    let scale = Vector::<f32, Const<4>>::new(rms_scale(squares, epsilon, width4));
    let mut i = lane;
    while i < width4 {
        normalized[row_start + i] = (sum[row_start + i] * scale) * weight[i];
        i += plane;
    }
}

#[cube(launch_unchecked)]
fn swiglu_elements(
    gate: &Tensor<Vector<f32, Const<4>>>,
    up: &Tensor<Vector<f32, Const<4>>>,
    out: &mut Tensor<Vector<f32, Const<4>>>,
    #[comptime] count: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < count {
        let x = gate[i];
        let denominator = Vector::<f32, Const<4>>::new(1.0) + (-x).exp();
        out[i] = (x / denominator) * up[i];
    }
}

#[cube(launch_unchecked)]
fn llama_rope_qk_rows(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    out_q: &mut Tensor<f32>,
    out_k: &mut Tensor<f32>,
    #[comptime] q_pairs: usize,
    #[comptime] k_pairs: usize,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] dim: usize,
) {
    let i = ABSOLUTE_POS as usize;
    let half = dim / 2;
    if i < q_pairs {
        let phase = (i / (heads * half)) * half + i % half;
        let offset = i * 2;
        let a = q[offset];
        let b = q[offset + 1];
        let c = cos[phase];
        let s = sin[phase];
        out_q[offset] = a * c - b * s;
        out_q[offset + 1] = a * s + b * c;
    } else if i < q_pairs + k_pairs {
        let i = i - q_pairs;
        let phase = (i / (kv_heads * half)) * half + i % half;
        let offset = i * 2;
        let a = k[offset];
        let b = k[offset + 1];
        let c = cos[phase];
        let s = sin[phase];
        out_k[offset] = a * c - b * s;
        out_k[offset + 1] = a * s + b * c;
    }
}

#[cube(launch_unchecked)]
fn rotate_qk_rows(
    q: &Tensor<Vector<f32, Const<4>>>,
    k: &Tensor<Vector<f32, Const<4>>>,
    cos: &Tensor<Vector<f32, Const<4>>>,
    sin: &Tensor<Vector<f32, Const<4>>>,
    out_q: &mut Tensor<Vector<f32, Const<4>>>,
    out_k: &mut Tensor<Vector<f32, Const<4>>>,
    #[comptime] q_pairs: usize,
    #[comptime] k_pairs: usize,
    #[comptime] queries: usize,
    #[comptime] keys: usize,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < q_pairs {
        // In the final layer the sole query is at the end of the prompt.
        let token = i / (heads * 8) % queries + comptime!(keys - queries);
        let phase = token * 8 + i % 8;
        let pair = (i / 8) * 16 + i % 8;
        let (a, b) = rotate(q[pair], q[pair + 8], cos[phase], sin[phase]);
        out_q[pair] = a;
        out_q[pair + 8] = b;
    } else if i < comptime!(q_pairs + k_pairs) {
        let i = i - q_pairs;
        let token = i / (kv_heads * 8) % keys;
        let phase = token * 8 + i % 8;
        let pair = (i / 8) * 16 + i % 8;
        let (a, b) = rotate(k[pair], k[pair + 8], cos[phase], sin[phase]);
        out_k[pair] = a;
        out_k[pair + 8] = b;
    }
}

#[cube(launch_unchecked)]
fn pack_qkv(
    q: &Tensor<Vector<f32, Const<4>>>,
    k: &Tensor<Vector<f32, Const<4>>>,
    v: &Tensor<Vector<f32, Const<4>>>,
    cos: &Tensor<Vector<f32, Const<4>>>,
    sin: &Tensor<Vector<f32, Const<4>>>,
    out_q: &mut Tensor<Vector<f16, Const<4>>>,
    out_k: &mut Tensor<Vector<f16, Const<4>>>,
    out_v: &mut Tensor<Vector<f16, Const<4>>>,
    #[comptime] seq: usize,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    // Each item carries four adjacent coordinates from each RoPE half.
    let i = CUBE_POS_X as usize * 128 + UNIT_POS_X as usize;
    let token = i / 8;
    if token >= seq {
        terminate!();
    }
    let j = i % 8;
    let head = CUBE_POS_Y as usize;
    if head < heads {
        let src = (token * heads + head) * 16 + j;
        let dst = (head * seq + token) * 16 + j;
        let (a, b) = rotate(q[src], q[src + 8], cos[i], sin[i]);
        out_q[dst] = Vector::cast_from(a);
        out_q[dst + 8] = Vector::cast_from(b);
    } else if head < heads + kv_heads {
        let head = head - heads;
        let src = (token * kv_heads + head) * 16 + j;
        let dst = (head * seq + token) * 16 + j;
        let (a, b) = rotate(k[src], k[src + 8], cos[i], sin[i]);
        out_k[dst] = Vector::cast_from(a);
        out_k[dst + 8] = Vector::cast_from(b);
    } else {
        let head = head - heads - kv_heads;
        let src = (token * kv_heads + head) * 16 + j;
        let dst = (head * seq + token) * 16 + j;
        out_v[dst] = Vector::cast_from(v[src]);
        out_v[dst + 8] = Vector::cast_from(v[src + 8]);
    }
}

#[cube]
fn rotate(
    a: Vector<f32, Const<4>>,
    b: Vector<f32, Const<4>>,
    cos: Vector<f32, Const<4>>,
    sin: Vector<f32, Const<4>>,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    (a * cos - b * sin, a * sin + b * cos)
}

#[cube(launch_unchecked)]
fn unpack_attention(
    ctx: &Tensor<Vector<f16, Const<4>>>,
    out: &mut Tensor<Vector<f32, Const<4>>>,
    #[comptime] seq: usize,
    #[comptime] heads: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < seq * heads * 16 {
        let token = i / (heads * 16);
        let head = i / 16 % heads;
        out[i] = Vector::cast_from(ctx[(head * seq + token) * 16 + i % 16]);
    }
}
