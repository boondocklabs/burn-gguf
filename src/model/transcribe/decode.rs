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
    let (cos, sin) = crate::model::dense::rope_tables(0, LIMIT, 128, 10000., device);
    let phases = Tensor::cat(vec![cos.reshape([LIMIT, 64]), sin.reshape([LIMIT, 64])], 1);
    let mut token = Tensor::<2, Int>::from_data([[0i32]], device).cast(IntDType::I32);
    let mut position = Tensor::<1, Int>::from_data([0i32], device).cast(IntDType::I32);

    let mut generated = Vec::new();
    let mut id = prompt[0];
    let graphs = model.execution != super::super::Execution::Fused;
    for pos in 0..LIMIT - 1 {
        (token, position) = attention::refresh_inputs(token, position, id, pos);
        let step = || {
            let mut x = embedding.embedding(token.clone()).reshape([1, 1024]);
            for (layer, cache) in model.layers.iter().zip(&caches) {
                let a = &layer.attention;
                let y = layer.self_norm.apply_fused(x.clone());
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
                x = x + a.o.apply(ctx.reshape([1, 1024]));
                let a = &layer.cross;
                let q = a
                    .q_norm
                    .apply_fused(a.q.apply(layer.cross_norm.apply_fused(x.clone())));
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
                x = x + a.o.apply(ctx.reshape([1, 1024]));
                x = x.clone() + layer.ffn.apply(layer.ffn_norm.apply_fused(x));
            }
            embedding.matmul(model.norm.apply_fused(x), 0).argmax(1)
        };
        // Let the first two real tokens compile and tune the identical step.
        if graphs && pos == 2 {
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
                        let end = (start + REPLAY_BATCH).min(LIMIT);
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
                        for &value in
                            &data.as_slice::<i32>()?[start.max(prompt.len()).min(end)..end]
                        {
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
        let next: i64 = step().into_scalar();
        if let Some(&forced) = prompt.get(pos + 1) {
            id = forced;
            continue;
        }
        if next == 3 {
            break;
        }
        id = next as u32;
        generated.push(id);
    }
    Ok(generated)
}
