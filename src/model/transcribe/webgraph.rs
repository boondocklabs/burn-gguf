//! One clip-local CubeCL graph for packed WebGPU decoding. The state buffer
//! holds the current position followed by the prompt and generated tokens.
use super::super::{TranscribeNano, rope_tables};
use super::{Attention, Matrix};
use anyhow::{Result, ensure};
use burn::{
    backend::{
        Dispatch, DispatchDevice, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, IntDType, Shape, Tensor as T, TensorData},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::*;

const LIMIT: usize = 512;
const BATCH: usize = 4;

pub(in crate::model::transcribe) async fn decode(
    model: &TranscribeNano,
    audio: T<2>,
    prompt: &[u32],
) -> Result<Option<Vec<u32>>> {
    let Matrix::Words(embedding) = &model.embedding.weight else {
        return Ok(None);
    };
    let device = &model.device;
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        return Ok(None);
    };
    let client = cube.client();
    ensure!(
        !prompt.is_empty() && prompt.len() < LIMIT && prompt.iter().all(|&id| id < 16384),
        "invalid Nano prompt"
    );
    let mut ids = vec![0i32; LIMIT + 1];
    for (slot, &id) in ids[1..].iter_mut().zip(prompt) {
        *slot = id as i32;
    }
    let state = T::<1, Int>::from_data(TensorData::new(ids, [LIMIT + 1]), (device, DType::I32));
    let (cos, sin) = rope_tables(0, LIMIT, 128, 10000., device);
    let phases = T::cat(vec![cos.reshape([LIMIT, 64]), sin.reshape([LIMIT, 64])], 1);
    let caches: Vec<_> = model
        .layers
        .iter()
        .map(|l| {
            (
                l.cross.keys_values(audio.clone(), None),
                T::<2>::zeros([LIMIT, 1024], device),
            )
        })
        .collect();

    let (graph, output) = client
        .capture(|| {
            let mut x = embedding.current(&state);
            for (layer, (cross, history)) in model.layers.iter().zip(&caches) {
                let y = layer.self_norm.apply(x.clone());
                x = x + layer.attention.causal(y, history, &phases, &state);
                let y = layer.cross_norm.apply(x.clone());
                x = x + layer.cross.apply(y, cross, None);
                let y = layer.ffn_norm.apply(x.clone());
                x = x + layer.ffn.apply(y);
            }
            let next = embedding
                .project(model.norm.apply(x))
                .argmax(1)
                .cast(IntDType::I32);
            T::<1, Int>::from_dispatch(Dispatch::nano_feedback(
                state.clone().into_dispatch(),
                next.into_dispatch(),
                prompt.len(),
            ))
        })
        .map_err(|e| anyhow::anyhow!("WebGPU graph capture: {e:?}"))?;
    // Planning can run the step once. Reset the cursor before the first
    // replay. The prompt is immutable and each step overwrites its KV slot.
    let _ = Dispatch::nano_reset(state.clone().into_dispatch());
    let mut generated = Vec::new();
    let mut pos = 0;
    while pos < LIMIT - 1 {
        let first = (pos + 1).max(prompt.len());
        let end = (first + BATCH).min(LIMIT);
        for _ in pos + 1..end {
            // SAFETY: all inputs, mutable caches and outputs are private to
            // this clip or immutable model tensors. Replays and reads use
            // the same stream and the graph pins intermediate allocations.
            if let Err(error) = unsafe { graph.replay() } {
                let _ = client.sync().await;
                anyhow::bail!("WebGPU graph replay: {error:?}");
            }
        }
        let data = output.clone().into_data_async().await?;
        let ids = data.as_slice::<i32>()?;
        ensure!(
            ids[0] as usize == end - 1,
            "WebGPU decoder position mismatch"
        );
        for &id in &ids[first + 1..=end] {
            if id == 3 {
                return Ok(Some(generated));
            }
            generated.push(id as u32);
        }
        pos = end - 1;
    }
    Ok(Some(generated))
}

impl Attention {
    fn causal(&self, x: T<2>, history: &T<2>, phases: &T<2>, state: &T<1, Int>) -> T<2> {
        let q = self.q_norm.apply(self.q.apply(x.clone()));
        let k = self.k_norm.apply(self.k.apply(x.clone()));
        let v = self.v.apply(x);
        let ctx = T::from_dispatch(Dispatch::nano_causal(
            q.into_dispatch(),
            k.into_dispatch(),
            v.into_dispatch(),
            history.clone().into_dispatch(),
            phases.clone().into_dispatch(),
            state.clone().into_dispatch(),
        ));
        self.o.apply(ctx)
    }
}

#[backend_extension(Cube)]
trait GraphBackend: burn::backend::Backend {
    fn nano_causal(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        history: FloatTensor<Self>,
        phases: FloatTensor<Self>,
        state: IntTensor<Self>,
    ) -> FloatTensor<Self>;
    fn nano_feedback(
        state: IntTensor<Self>,
        next: IntTensor<Self>,
        prompt: usize,
    ) -> IntTensor<Self>;
    fn nano_reset(state: IntTensor<Self>) -> IntTensor<Self>;
}

impl GraphBackend for CubeBackend {
    fn nano_causal(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        history: CubeTensor,
        phases: CubeTensor,
        state: CubeTensor,
    ) -> CubeTensor {
        let empty = || {
            CubeTensor::new_contiguous(
                q.client.clone(),
                q.device.clone(),
                Shape::new([1, 1024]),
                q.client.empty(4096),
                DType::F32,
            )
        };
        let rotated = empty();
        let out = empty();
        unsafe {
            append::launch_unchecked(
                &out.client,
                CubeCount::new_1d(8),
                CubeDim::new_1d(64),
                q.into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                history.clone().into_tensor_arg(),
                phases.into_tensor_arg(),
                state.clone().into_tensor_arg(),
                rotated.clone().into_tensor_arg(),
            );
            attend::launch_unchecked(
                &out.client,
                CubeCount::new_1d(8),
                CubeDim::new_1d(128),
                rotated.into_tensor_arg(),
                history.into_tensor_arg(),
                state.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }
    fn nano_feedback(state: CubeTensor, next: CubeTensor, prompt: usize) -> CubeTensor {
        unsafe {
            advance::launch_unchecked(
                &state.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                state.clone().into_tensor_arg(),
                next.into_tensor_arg(),
                prompt as i32,
            );
        }
        state
    }
    fn nano_reset(state: CubeTensor) -> CubeTensor {
        unsafe {
            reset::launch_unchecked(
                &state.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                state.clone().into_tensor_arg(),
            );
        }
        state
    }
}

#[cube(launch_unchecked)]
fn reset(state: &mut Tensor<i32>) {
    state[0] = 0;
}

#[cube(launch_unchecked)]
fn advance(state: &mut Tensor<i32>, next: &Tensor<i32>, prompt: i32) {
    let p = state[0] + 1;
    if p >= prompt {
        state[usize::cast_from(p) + 1] = next[0];
    }
    state[0] = p;
}

// One workgroup per query head. The first four also append the KV heads.
#[cube(launch_unchecked)]
fn append(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    history: &mut Tensor<f32>,
    phases: &Tensor<f32>,
    state: &Tensor<i32>,
    out: &mut Tensor<f32>,
) {
    let p = usize::cast_from(state[0]);
    let lane = UNIT_POS_X as usize;
    let i = CUBE_POS_X as usize * 128 + lane;
    let c = phases[p * 128 + lane];
    let s = phases[p * 128 + lane + 64];
    out[i] = q[i] * c - q[i + 64] * s;
    out[i + 64] = q[i] * s + q[i + 64] * c;
    if i < 512 {
        let j = p * 1024 + i;
        history[j] = k[i] * c - k[i + 64] * s;
        history[j + 64] = k[i] * s + k[i + 64] * c;
        history[j + 512] = v[i];
        history[j + 576] = v[i + 64];
    }
}

// Reuse each KV head for two adjacent queries and ignore future slots.
#[cube(launch_unchecked)]
fn attend(q: &Tensor<f32>, history: &Tensor<f32>, state: &Tensor<i32>, out: &mut Tensor<f32>) {
    let count = usize::cast_from(state[0]) + 1;
    let head = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let base = head / 2 * 128;
    let mut scores = Shared::<[f32]>::new_slice(LIMIT);
    for t in range_stepped(lane, count, 128usize) {
        let mut dot = 0.0f32.runtime();
        for j in 0..128usize {
            dot += q[head * 128 + j] * history[t * 1024 + base + j];
        }
        scores[t] = dot / comptime!(128.0f32.sqrt());
    }
    sync_cube();
    if lane == 0 {
        let mut max = scores[0];
        for t in 1..count {
            max = f32::max(max, scores[t]);
        }
        let mut total = 0.0f32.runtime();
        for t in 0..count {
            let e = (scores[t] - max).exp();
            scores[t] = e;
            total += e;
        }
        for t in 0..count {
            scores[t] /= total;
        }
    }
    sync_cube();
    let mut sum = 0.0f32.runtime();
    for t in 0..count {
        sum += scores[t] * history[t * 1024 + base + 512 + lane];
    }
    out[head * 128 + lane] = sum;
}
