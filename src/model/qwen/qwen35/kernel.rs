//! Qwen3.5 convolution and gated delta recurrence.
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

const THREADS: u32 = 128;
const CONV_TOKENS: usize = 32;

pub fn conv(
    x: BurnTensor<3>,
    weights: BurnTensor<2>,
    history: BurnTensor<2>,
) -> (BurnTensor<3>, BurnTensor<2>) {
    let (x, h) = Dispatch::qwen35_conv(
        x.into_dispatch(),
        weights.into_dispatch(),
        history.into_dispatch(),
    );
    (BurnTensor::from_dispatch(x), BurnTensor::from_dispatch(h))
}
pub fn delta(
    qkv: BurnTensor<3>,
    alpha: BurnTensor<3>,
    beta: BurnTensor<3>,
    a: BurnTensor<1>,
    bias: BurnTensor<1>,
    state: BurnTensor<3>,
    key_heads: usize,
    epsilon: f64,
) -> (BurnTensor<3>, BurnTensor<3>) {
    delta_with_layout(qkv, alpha, beta, a, bias, state, key_heads, epsilon, false)
}

/// Read one pair of Q/K heads for each consecutive group of value heads.
pub(in crate::model) fn delta_grouped(
    qkv: BurnTensor<3>,
    alpha: BurnTensor<3>,
    beta: BurnTensor<3>,
    a: BurnTensor<1>,
    bias: BurnTensor<1>,
    state: BurnTensor<3>,
    key_heads: usize,
    epsilon: f64,
) -> (BurnTensor<3>, BurnTensor<3>) {
    delta_with_layout(qkv, alpha, beta, a, bias, state, key_heads, epsilon, true)
}

fn delta_with_layout(
    qkv: BurnTensor<3>,
    alpha: BurnTensor<3>,
    beta: BurnTensor<3>,
    a: BurnTensor<1>,
    bias: BurnTensor<1>,
    state: BurnTensor<3>,
    key_heads: usize,
    epsilon: f64,
    grouped: bool,
) -> (BurnTensor<3>, BurnTensor<3>) {
    let (x, s) = Dispatch::qwen35_delta(
        qkv.into_dispatch(),
        alpha.into_dispatch(),
        beta.into_dispatch(),
        a.into_dispatch(),
        bias.into_dispatch(),
        state.into_dispatch(),
        key_heads,
        epsilon,
        usize::from(grouped),
    );
    (BurnTensor::from_dispatch(x), BurnTensor::from_dispatch(s))
}
pub fn rope(
    x: BurnTensor<3>,
    heads: usize,
    dim: usize,
    rotary: usize,
    position: usize,
    base: f64,
) -> BurnTensor<3> {
    rope_strided(x, heads, dim, rotary, position, 1, base)
}

pub(in crate::model) fn rope_strided(
    x: BurnTensor<3>,
    heads: usize,
    dim: usize,
    rotary: usize,
    position: usize,
    stride: usize,
    base: f64,
) -> BurnTensor<3> {
    let [_, seq, _] = x.dims();
    crate::kernel::attention::partial_rotary(x, heads, dim, rotary, position, stride, base)
        .reshape([1, seq, heads * dim])
}
#[backend_extension(Cube, Fusion)]
trait QwenBackend: burn::backend::Backend {
    #[fusion(meta=|x,_weights,history| (x.clone(),history.clone()))]
    fn qwen35_conv(
        x: FloatTensor<Self>,
        weights: FloatTensor<Self>,
        history: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta=|qkv,_alpha,_beta,_a,_bias,state,_kh,_eps,_grouped| {let mut out=qkv.clone();out.shape[2]=state.shape[0]*state.shape[1];(out,state.clone())})]
    fn qwen35_delta(
        qkv: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        a: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        state: FloatTensor<Self>,
        kh: usize,
        eps: f64,
        grouped: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
fn empty(x: &CubeTensor, shape: Shape) -> CubeTensor {
    CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        shape.clone(),
        x.client.empty(shape.num_elements() * 4),
        DType::F32,
    )
}
impl QwenBackend for CubeBackend {
    fn qwen35_conv(
        x: CubeTensor,
        weights: CubeTensor,
        history: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let x = into_contiguous(x);
        let weights = into_contiguous(weights);
        let history = into_contiguous(history);
        let shape = x.meta.shape();
        let seq = shape[1];
        let channels = shape[2];
        let width = weights.meta.shape()[1];
        assert_eq!(x.dtype, DType::F32);
        assert_eq!(weights.dtype, DType::F32);
        assert_eq!(history.dtype, DType::F32);
        assert_eq!(shape[0], 1);
        assert!((2..=16).contains(&width));
        assert_eq!(weights.meta.shape().as_slice(), [channels, width]);
        assert_eq!(history.meta.shape().as_slice(), [channels, width - 1]);
        x.assert_is_on_same_device(&weights);
        x.assert_is_on_same_device(&history);
        let output = empty(&x, shape.clone());
        let next_history = empty(&x, history.meta.shape().clone());
        unsafe {
            convolution::launch_unchecked(
                &x.client,
                CubeCount::new_2d(
                    channels.div_ceil(THREADS as usize) as u32,
                    seq.div_ceil(CONV_TOKENS).max(1) as u32,
                ),
                CubeDim::new_1d(THREADS),
                x.clone().into_tensor_arg(),
                weights.into_tensor_arg(),
                history.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                next_history.clone().into_tensor_arg(),
                seq,
                channels,
                width,
            );
        }
        (output, next_history)
    }
    fn qwen35_delta(
        qkv: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        a: CubeTensor,
        bias: CubeTensor,
        state: CubeTensor,
        kh: usize,
        eps: f64,
        grouped: usize,
    ) -> (CubeTensor, CubeTensor) {
        let qkv = into_contiguous(qkv);
        let alpha = into_contiguous(alpha);
        let beta = into_contiguous(beta);
        let a = into_contiguous(a);
        let bias = into_contiguous(bias);
        let state = into_contiguous(state);
        let s = state.meta.shape();
        let vh = s[0];
        let dim = s[1];
        let seq = qkv.meta.shape()[1];
        assert!(dim > 0 && dim <= 256 && dim % 32 == 0 && kh > 0 && vh % kh == 0 && eps > 0.0);
        assert_eq!(s.as_slice(), [vh, dim, dim]);
        assert_eq!(qkv.meta.shape().as_slice(), [1, seq, (2 * kh + vh) * dim]);
        for t in [&alpha, &beta] {
            assert_eq!(t.meta.shape().as_slice(), [1, seq, vh]);
        }
        for t in [&a, &bias] {
            assert_eq!(t.meta.shape().as_slice(), [vh]);
        }
        for t in [&qkv, &alpha, &beta, &a, &bias, &state] {
            assert_eq!(t.dtype, DType::F32);
            qkv.assert_is_on_same_device(t);
        }
        let output = empty(&qkv, Shape::new([1, seq, vh * dim]));
        let next_state = empty(&qkv, state.meta.shape().clone());
        let hardware = &qkv.client.properties().hardware;
        let plane = hardware.plane_size_max as usize;
        assert!(plane > 0 && dim.is_multiple_of(plane));
        let planes = THREADS as usize / plane;
        // Each head shares its normalized Q/K and gates across all 128
        // columns. Keep the single-pass kernel for short sequences and decode.
        if grouped != 0 && seq >= 32 && dim == 128 && plane == 32 && vh == 2 * kh {
            let prepared = empty(&qkv, Shape::new([kh, seq, 2 * dim + 4]));
            unsafe {
                prepare_delta::launch_unchecked(
                    &qkv.client,
                    CubeCount::new_1d((kh * seq).div_ceil(planes) as u32),
                    CubeDim::new_1d(THREADS),
                    qkv.clone().into_tensor_arg(),
                    alpha.into_tensor_arg(),
                    beta.into_tensor_arg(),
                    a.into_tensor_arg(),
                    bias.into_tensor_arg(),
                    prepared.clone().into_tensor_arg(),
                    seq,
                    kh,
                    eps as f32,
                );
                recurrence_prepared::launch_unchecked(
                    &qkv.client,
                    CubeCount::new_1d((vh * dim / planes) as u32),
                    CubeDim::new_1d(THREADS),
                    qkv.clone().into_tensor_arg(),
                    prepared.into_tensor_arg(),
                    state.into_tensor_arg(),
                    next_state.clone().into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    seq,
                    vh,
                );
            }
            return (output, next_state);
        }
        unsafe {
            recurrence::launch_unchecked(
                &qkv.client,
                CubeCount::new_1d((vh * dim).div_ceil(planes) as u32),
                CubeDim::new_1d(THREADS),
                qkv.clone().into_tensor_arg(),
                alpha.into_tensor_arg(),
                beta.into_tensor_arg(),
                a.into_tensor_arg(),
                bias.into_tensor_arg(),
                state.into_tensor_arg(),
                next_state.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                seq,
                vh,
                kh,
                eps as f32,
                dim,
                plane,
                grouped != 0,
            );
        }
        (output, next_state)
    }
}

#[cube(launch_unchecked)]
fn convolution(
    input: &Tensor<f32>,
    weights: &Tensor<f32>,
    history: &Tensor<f32>,
    output: &mut Tensor<f32>,
    next_history: &mut Tensor<f32>,
    seq: usize,
    channels: usize,
    #[comptime] width: usize,
) {
    let channel = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if channel >= channels {
        terminate!();
    }
    let history_width = comptime!(width - 1);
    // A tile is longer than the maximum convolution width (16), so each
    // tile after the first can read its entire history from the input.
    // Only the final tile writes the cache, even on a partial tile.
    let start = CUBE_POS_Y as usize * CONV_TOKENS;
    let end = usize::min(start + CONV_TOKENS, seq);
    let mut previous = Array::<f32>::new(history_width);
    #[unroll]
    for j in 0..history_width {
        previous[j] = if start == 0 {
            history[channel * history_width + j]
        } else {
            input[(start - history_width + j) * channels + channel]
        };
    }
    for token in start..end {
        let index = token * channels + channel;
        let value = input[index];
        let mut sum = 0.0f32;
        #[unroll]
        for j in 0..history_width {
            sum += previous[j] * weights[channel * width + j];
        }
        sum += value * weights[channel * width + history_width];
        output[index] = sum / (1.0f32 + (-sum).exp());
        #[unroll]
        for j in 0..comptime!(width - 2) {
            previous[j] = previous[j + 1];
        }
        previous[history_width - 1] = value;
    }
    if end != seq {
        terminate!();
    }
    #[unroll]
    for j in 0..history_width {
        next_history[channel * history_width + j] = previous[j];
    }
}

/// One plane per (key head, token). Store consecutive tokens together
/// for the time loop and keep the decode kernel's reduction order.
/// Pack each lane's four coordinates together so the time loop can
/// load them in one vector without changing the reduction order.
/// Each 260-float row holds Q[128], K[128] and a (decay, beta) pair
/// for each of the two value heads sharing this key head.
#[cube(launch_unchecked)]
fn prepare_delta(
    qkv: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    a: &Tensor<f32>,
    bias: &Tensor<f32>,
    prepared: &mut Tensor<f32>,
    seq: usize,
    kh: usize,
    epsilon: f32,
) {
    let row = ABSOLUTE_POS as usize / 32;
    if row >= seq * kh {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let head = row / seq;
    let token = row % seq;
    let base = (token * 4 * kh + head) * 128 + lane;
    #[unroll]
    for part in 0..2usize {
        let mut v = Array::<f32>::new(4usize);
        let mut norm = 0.0f32;
        #[unroll]
        for r in 0..4usize {
            let x = qkv[base + part * kh * 128 + r * 32];
            v[r] = x;
            norm += x * x;
        }
        let inv = 1.0f32 / f32::max(plane_sum(norm), epsilon * epsilon).sqrt();
        #[unroll]
        for r in 0..4usize {
            prepared[row * 260 + part * 128 + lane * 4 + r] = v[r] * inv;
        }
    }
    if lane < 2 {
        let h = head * 2 + lane;
        let g = token * kh * 2 + h;
        let x = alpha[g] + bias[h];
        let softplus = f32::max(x, 0.0f32) + (1.0f32 + (-x.abs()).exp()).ln();
        prepared[row * 260 + 256 + lane * 2] = (a[h] * softplus).exp();
        prepared[row * 260 + 257 + lane * 2] = 1.0f32 / (1.0f32 + (-beta[g]).exp());
    }
}

#[cube(launch_unchecked)]
fn recurrence_prepared(
    qkv: &Tensor<f32>,
    prepared: &Tensor<Vector<f32, Const<4>>>,
    state: &Tensor<f32>,
    next_state: &mut Tensor<f32>,
    output: &mut Tensor<f32>,
    seq: usize,
    vh: usize,
) {
    let coordinate = ABSOLUTE_POS as usize / 32;
    let lane = UNIT_POS_PLANE as usize;
    let head = coordinate / 128;
    let mut s = Array::<f32>::new(4usize);
    #[unroll]
    for r in 0..4usize {
        s[r] = state[coordinate * 128 + r * 32 + lane];
    }
    for token in 0..seq {
        let row = (head / 2 * seq + token) * 65;
        let query = prepared[row + lane];
        let key = prepared[row + 32 + lane];
        let gates = prepared[row + 64];
        let decay = select(head % 2 == 0, gates.extract(0usize), gates.extract(2usize));
        let beta = select(head % 2 == 0, gates.extract(1usize), gates.extract(3usize));
        // Q and K together occupy the first half of each packed token.
        let value = qkv[(2 * token + 1) * vh * 128 + coordinate];
        let mut predicted = 0.0f32;
        #[unroll]
        for r in 0..4usize {
            predicted += s[r] * key.extract(r);
        }
        let delta = (value - decay * plane_sum(predicted)) * beta;
        let mut result = 0.0f32;
        #[unroll]
        for r in 0..4usize {
            s[r] = decay * s[r] + key.extract(r) * delta;
            result += s[r] * query.extract(r);
        }
        let result = plane_sum(result);
        if lane == 0 {
            output[token * vh * 128 + coordinate] = result / 128.0f32.sqrt();
        }
    }
    #[unroll]
    for r in 0..4usize {
        next_state[coordinate * 128 + r * 32 + lane] = s[r];
    }
}

/// One plane per value coordinate in the transposed recurrent state.
#[cube(launch_unchecked)]
fn recurrence(
    qkv: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    a: &Tensor<f32>,
    bias: &Tensor<f32>,
    state: &Tensor<f32>,
    next_state: &mut Tensor<f32>,
    output: &mut Tensor<f32>,
    seq: usize,
    value_heads: usize,
    key_heads: usize,
    epsilon: f32,
    #[comptime] dim: usize,
    #[comptime] plane: usize,
    #[comptime] grouped: bool,
) {
    let coordinate = ABSOLUTE_POS as usize / plane;
    if coordinate >= value_heads * dim {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let head = coordinate / dim;
    let column = coordinate % dim;
    let key_head = if comptime!(grouped) {
        head / (value_heads / key_heads)
    } else {
        head % key_heads
    };
    let channels = (2 * key_heads + value_heads) * dim;
    let lanes = comptime!(dim / plane);
    let mut s = Array::<f32>::new(lanes);
    #[unroll]
    for r in 0..lanes {
        s[r] = state[coordinate * dim + r * plane + lane];
    }
    for token in 0..seq {
        let mut query = Array::<f32>::new(lanes);
        let mut key = Array::<f32>::new(lanes);
        let mut query_norm = 0.0f32;
        let mut key_norm = 0.0f32;
        #[unroll]
        for r in 0..lanes {
            let d = r * plane + lane;
            let q = qkv[token * channels + key_head * dim + d];
            let k = qkv[token * channels + (key_heads + key_head) * dim + d];
            query[r] = q;
            key[r] = k;
            query_norm += q * q;
            key_norm += k * k;
        }
        let min_norm = epsilon * epsilon;
        let qi = 1.0f32 / f32::max(plane_sum(query_norm), min_norm).sqrt();
        let ki = 1.0f32 / f32::max(plane_sum(key_norm), min_norm).sqrt();
        let gate_index = token * value_heads + head;
        let x = alpha[gate_index] + bias[head];
        let softplus = f32::max(x, 0.0f32) + (1.0f32 + (-x.abs()).exp()).ln();
        let decay = (a[head] * softplus).exp();
        let beta = 1.0f32 / (1.0f32 + (-beta[gate_index]).exp());
        let mut predicted = 0.0f32;
        #[unroll]
        for r in 0..lanes {
            query[r] *= qi;
            key[r] *= ki;
            predicted += s[r] * key[r];
        }
        let predicted = plane_sum(predicted);
        let value = qkv[token * channels + (2 * key_heads + head) * dim + column];
        let delta = (value - decay * predicted) * beta;
        let mut result = 0.0f32;
        #[unroll]
        for r in 0..lanes {
            s[r] = decay * s[r] + key[r] * delta;
            result += s[r] * query[r];
        }
        let result = plane_sum(result);
        if lane == 0 {
            output[gate_index * dim + column] = result / f32::cast_from(dim).sqrt();
        }
    }
    #[unroll]
    for r in 0..lanes {
        next_state[coordinate * dim + r * plane + lane] = s[r];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * seed % 37) as f32 - 18.0) * 0.03125)
            .collect()
    }
    fn host<const D: usize>(x: BurnTensor<D>) -> Vec<f32> {
        x.to_data().try_to_vec::<f32>().unwrap()
    }
    #[test]
    #[ignore = "requires CubeCL"]
    fn qwen35_convolution_matches_cpu_and_chunking() {
        let device = Device::default();
        let seq = 65;
        let channels = 256;
        let width = 4;
        let x = data(seq * channels, 7);
        let w = data(channels * width, 11);
        let h = data(channels * (width - 1), 13);
        let input =
            BurnTensor::<3>::from_data(TensorData::new(x.clone(), [1, seq, channels]), &device);
        let weights =
            BurnTensor::<2>::from_data(TensorData::new(w.clone(), [channels, width]), &device);
        let history =
            BurnTensor::<2>::from_data(TensorData::new(h.clone(), [channels, width - 1]), &device);
        let (out, last) = conv(input, weights.clone(), history.clone());
        let actual = host(out);
        let last = host(last);
        assert_eq!(host(history.clone()), h, "snapshot changed");
        let mut expected = vec![0.0; seq * channels];
        let mut end = h.clone();
        for t in 0..seq {
            for c in 0..channels {
                let mut sum = 0.0f64;
                for j in 0..width - 1 {
                    sum += end[c * 3 + j] as f64 * w[c * 4 + j] as f64;
                }
                sum += x[t * channels + c] as f64 * w[c * 4 + 3] as f64;
                expected[t * channels + c] = (sum / (1.0 + (-sum).exp())) as f32;
                end[c * 3] = end[c * 3 + 1];
                end[c * 3 + 1] = end[c * 3 + 2];
                end[c * 3 + 2] = x[t * channels + c];
            }
        }
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 2e-6, "conv {a} != {b}");
        }
        assert_eq!(last, end);
        let mut state = history;
        let mut split = Vec::new();
        for t in 0..seq {
            let token = BurnTensor::<3>::from_data(
                TensorData::new(
                    x[t * channels..(t + 1) * channels].to_vec(),
                    [1, 1, channels],
                ),
                &device,
            );
            let (y, s) = conv(token, weights.clone(), state);
            state = s;
            split.extend(host(y));
        }
        assert_eq!(actual, split);
        assert_eq!(last, host(state));
    }
    #[test]
    #[ignore = "requires CubeCL"]
    fn qwen35_delta_matches_cpu_and_chunking() {
        let device = Device::default();
        for dim in [32usize, 128] {
            let seq = if dim == 128 { 33 } else { 7 };
            let (kh, vh) = if dim == 32 { (2, 4) } else { (16, 32) };
            let channels = (2 * kh + vh) * dim;
            let eps = 1e-6;
            let x = data(seq * channels, 7);
            let alpha = data(seq * vh, 11);
            let beta = data(seq * vh, 13);
            let a = (0..vh)
                .map(|i| [-0.5f32, -1.0, -1.5, -2.0][i % 4])
                .collect::<Vec<_>>();
            let bias = (0..vh)
                .map(|i| [-1.0f32, -0.5, 0.0, 0.5][i % 4])
                .collect::<Vec<_>>();
            let s = data(vh * dim * dim, 17)
                .iter()
                .map(|v| v * 0.03125)
                .collect::<Vec<_>>();
            let input =
                BurnTensor::<3>::from_data(TensorData::new(x.clone(), [1, seq, channels]), &device);
            let aa =
                BurnTensor::<3>::from_data(TensorData::new(alpha.clone(), [1, seq, vh]), &device);
            let bb =
                BurnTensor::<3>::from_data(TensorData::new(beta.clone(), [1, seq, vh]), &device);
            let av = BurnTensor::<1>::from_data(TensorData::new(a.clone(), [vh]), &device);
            let bv = BurnTensor::<1>::from_data(TensorData::new(bias.clone(), [vh]), &device);
            let state =
                BurnTensor::<3>::from_data(TensorData::new(s.clone(), [vh, dim, dim]), &device);
            let mut expanded = Vec::with_capacity(seq * 3 * vh * dim);
            for row in x.chunks_exact(channels) {
                for offset in [0, kh * dim] {
                    for head in 0..vh {
                        let start = offset + head / (vh / kh) * dim;
                        expanded.extend_from_slice(&row[start..start + dim]);
                    }
                }
                expanded.extend_from_slice(&row[2 * kh * dim..]);
            }
            let expanded =
                BurnTensor::from_data(TensorData::new(expanded, [1, seq, 3 * vh * dim]), &device);
            let (out_grouped, state_grouped) = delta_grouped(
                input.clone(),
                aa.clone(),
                bb.clone(),
                av.clone(),
                bv.clone(),
                state.clone(),
                kh,
                eps,
            );
            let (out_expanded, state_expanded) = delta(
                expanded,
                aa.clone(),
                bb.clone(),
                av.clone(),
                bv.clone(),
                state.clone(),
                vh,
                eps,
            );
            assert_eq!(host(out_grouped), host(out_expanded));
            assert_eq!(host(state_grouped), host(state_expanded));
            let (out, last) = delta(
                input,
                aa,
                bb,
                av.clone(),
                bv.clone(),
                state.clone(),
                kh,
                eps,
            );
            let actual = host(out);
            let last = host(last);
            assert_eq!(host(state.clone()), s, "snapshot changed");
            let mut expected = vec![0.0f64; seq * vh * dim];
            let mut end = s.iter().map(|&v| v as f64).collect::<Vec<_>>();
            for t in 0..seq {
                for h in 0..vh {
                    let q = &x[t * channels + (h % kh) * dim..t * channels + (h % kh + 1) * dim];
                    let k = &x[t * channels + (kh + h % kh) * dim
                        ..t * channels + (kh + h % kh + 1) * dim];
                    let qi = 1.0
                        / q.iter()
                            .map(|&v| (v as f64).powi(2))
                            .sum::<f64>()
                            .max(eps * eps)
                            .sqrt();
                    let ki = 1.0
                        / k.iter()
                            .map(|&v| (v as f64).powi(2))
                            .sum::<f64>()
                            .max(eps * eps)
                            .sqrt();
                    let z = alpha[t * vh + h] as f64 + bias[h] as f64;
                    let decay = (a[h] as f64 * (z.max(0.0) + (-z.abs()).exp().ln_1p())).exp();
                    let b = 1.0 / (1.0 + (-(beta[t * vh + h] as f64)).exp());
                    for col in 0..dim {
                        let predicted = (0..dim)
                            .map(|i| end[(h * dim + col) * dim + i] * k[i] as f64 * ki)
                            .sum::<f64>();
                        let delta = (x[t * channels + (2 * kh + h) * dim + col] as f64
                            - decay * predicted)
                            * b;
                        let mut sum = 0.0;
                        for i in 0..dim {
                            let index = (h * dim + col) * dim + i;
                            end[index] = decay * end[index] + k[i] as f64 * ki * delta;
                            sum += end[index] * q[i] as f64 * qi;
                        }
                        expected[(t * vh + h) * dim + col] = sum / (dim as f64).sqrt();
                    }
                }
            }
            for (a, b) in actual.iter().zip(&expected) {
                assert!((*a as f64 - b).abs() < 2e-6, "delta {a} != {b}");
            }
            for (a, b) in last.iter().zip(&end) {
                assert!((*a as f64 - b).abs() < 2e-6, "state {a} != {b}");
            }
            let mut state = state;
            let mut split = Vec::new();
            for t in 0..seq {
                let xx = BurnTensor::<3>::from_data(
                    TensorData::new(
                        x[t * channels..(t + 1) * channels].to_vec(),
                        [1, 1, channels],
                    ),
                    &device,
                );
                let aa = BurnTensor::<3>::from_data(
                    TensorData::new(alpha[t * vh..(t + 1) * vh].to_vec(), [1, 1, vh]),
                    &device,
                );
                let bb = BurnTensor::<3>::from_data(
                    TensorData::new(beta[t * vh..(t + 1) * vh].to_vec(), [1, 1, vh]),
                    &device,
                );
                let (y, s) = delta(xx, aa, bb, av.clone(), bv.clone(), state, kh, eps);
                state = s;
                split.extend(host(y));
            }
            assert_eq!(actual, split);
            assert_eq!(last, host(state));
        }
    }
    #[test]
    #[ignore = "requires CubeCL"]
    fn qwen35_partial_rope_matches_cpu() {
        let device = Device::default();
        let (seq, heads, dim, rotary) = (3, 2, 256, 64);
        let x = data(seq * heads * dim, 7);
        for position in [17usize, 262000] {
            let actual = host(rope(
                BurnTensor::<3>::from_data(
                    TensorData::new(x.clone(), [1, seq, heads * dim]),
                    &device,
                ),
                heads,
                dim,
                rotary,
                position,
                1e7,
            ));
            let mut expected = x.clone();
            for t in 0..seq {
                for h in 0..heads {
                    for p in 0..rotary / 2 {
                        let angle =
                            (position + t) as f64 * 1e7f64.powf(-2.0 * p as f64 / rotary as f64);
                        let (s, c) = (angle.sin() as f32, angle.cos() as f32);
                        let i = (t * heads + h) * dim + p;
                        let j = i + rotary / 2;
                        expected[i] = x[i] * c - x[j] * s;
                        expected[j] = x[i] * s + x[j] * c;
                    }
                }
            }
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2e-7, "rope {a} != {b}");
            }
        }
    }
}
