//! Fixed-shape, batch-one Nano decoder. The graph lifetime is one audio clip.
use super::{
    super::{
        TranscribeNano,
        rotary::{self, LIMIT, Pair},
    },
    *,
};
use crate::{kernel::attention, model::decoder::capture_step};
use burn::{
    backend::{Backend, Dispatch},
    tensor::{Int, IntDType},
};

mod feedback;

impl Ffn {
    fn decode(&self, x: Tensor<2>) -> Tensor<2> {
        self.down.apply(crate::model::turnsense_kernels::swiglu(
            self.gate.apply(x.clone()),
            self.up.apply(x),
        ))
    }
}

// Bound the extra work after EOS while amortizing host readbacks.
const REPLAY_BATCH: usize = 4;

struct Cache {
    audio: Pair,
    history: Pair,
}

pub(in crate::model::transcribe) fn decode(
    model: &TranscribeNano,
    embedding: &PackedWeight,
    audio: Tensor<2>,
    prompt: &[u32],
    phases: &Tensor<2>,
) -> Result<Vec<u32>> {
    let device = &model.device;
    let frames = audio.dims()[0];
    // Materialize the transposed encoder K/V once, outside the captured step.
    let pack = |x: Tensor<3>| x.reshape([8 * frames, 128]).reshape([1, 8, frames, 128]);
    let empty = || Tensor::zeros([1, 4, LIMIT, 128], device);
    let caches: Vec<_> = model
        .layers
        .iter()
        .map(|l| {
            let (k, v) = l.cross.keys_values(audio.clone(), None);
            Cache {
                audio: (pack(k), pack(v)),
                history: (empty(), empty()),
            }
        })
        .collect();
    let mut token = Tensor::<2, Int>::from_data([[0i32]], device).cast(IntDType::I32);
    let mut position = Tensor::<1, Int>::from_data([0i32], device).cast(IntDType::I32);

    let mut generated = Vec::new();
    let mut id = prompt[0];
    let graphs = model.execution != super::super::Execution::Fused;
    for pos in 0..LIMIT - 1 {
        (token, position) = attention::refresh_inputs(token, position, id, pos);
        let step = || {
            let mut x = embedding.embedding(token.clone()).reshape([1, 1024]);
            let mut y = model.layers[0].self_norm.apply_fused(x.clone());
            for (i, (layer, cache)) in model.layers.iter().zip(&caches).enumerate() {
                let a = &layer.attention;
                let (q, (k, v)) = rotary::append(
                    a.q.apply(y.clone()),
                    a.k.apply(y.clone()),
                    a.v.apply(y),
                    a.q_norm.weight.clone(),
                    a.k_norm.weight.clone(),
                    &cache.history,
                    phases.clone(),
                    position.clone(),
                );
                let ctx =
                    attention::graph_attention(q, k, v, position.clone(), 8, 4, 128, LIMIT, 0);
                (x, y) = layer
                    .cross_norm
                    .add_normalize_fused(x, a.o.apply(ctx.reshape([1, 1024])));
                let a = &layer.cross;
                let q = a.q_norm.apply_fused(a.q.apply(y));
                // A query at the final encoder position sees the entire clip.
                let ctx = attention::gqa(
                    q.reshape([1, 1, 1024]),
                    cache.audio.0.clone(),
                    cache.audio.1.clone(),
                    8,
                    8,
                    128,
                    frames - 1,
                    0,
                    0,
                    frames,
                );
                (x, y) = layer
                    .ffn_norm
                    .add_normalize_fused(x, a.o.apply(ctx.reshape([1, 1024])));
                // Carry the normalized input into the next layer or the output head.
                let next = model
                    .layers
                    .get(i + 1)
                    .map_or(&model.norm, |l| &l.self_norm);
                (x, y) = next.add_normalize_fused(x, layer.ffn.decode(y));
            }
            embedding.matmul(y, 0).argmax(1)
        };
        if graphs && pos == 0 {
            let mut ids = [0i32; LIMIT];
            for (slot, &value) in ids.iter_mut().zip(prompt) {
                *slot = value as i32;
            }
            let history = Tensor::<1, Int>::from_data(ids, device).cast(IntDType::I32);
            let recorded = capture_step(device, || {
                feedback::advance(
                    step().cast(IntDType::I32),
                    token.clone(),
                    position.clone(),
                    history.clone(),
                    prompt.len(),
                )
            });
            // Planning runs can advance the state. Restore the first captured
            // input. Subsequent causal steps overwrite any speculative KV rows.
            let _ = attention::refresh_inputs(token.clone(), position.clone(), id, pos);
            match recorded {
                Ok((graph, output)) => {
                    let mut start = pos + 1;
                    while start < LIMIT {
                        // Skip readbacks until the batch includes generated tokens.
                        let first = start.max(prompt.len());
                        let end = (first + REPLAY_BATCH).min(LIMIT);
                        for _ in start..end {
                            // The graph and its clip-local buffers stay alive on
                            // this stream until the read below drains the batch.
                            if let Err(error) =
                                unsafe { Dispatch::graph_replay(device.as_dispatch(), &graph) }
                            {
                                // Earlier replays in this batch may still be in flight.
                                let _ = device.sync();
                                return Err(error.into());
                            }
                        }
                        let data = output.clone().into_data();
                        for &value in &data.as_slice::<i32>()?[first..end] {
                            if value == 3 {
                                return Ok(generated);
                            }
                            generated.push(value as u32);
                        }
                        start = end;
                    }
                    return Ok(generated);
                }
                Err(error) if model.execution == super::super::Execution::Graph => {
                    return Err(error);
                }
                Err(error) => {
                    tracing::warn!(%error,"Nano graph capture failed, continuing with fused steps")
                }
            }
        }
        let output = step();
        if let Some(&forced) = prompt.get(pos + 1) {
            id = forced;
            continue;
        }
        let next: i64 = output.into_scalar();
        if next == 3 {
            break;
        }
        id = next as u32;
        generated.push(id);
    }
    Ok(generated)
}
