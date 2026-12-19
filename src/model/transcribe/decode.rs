//! Fixed-shape, batch-one Nano decoder. The graph lifetime is one audio clip.
use super::{
    super::{
        TranscribeNano,
        rotary::{self, LIMIT, Pair},
    },
    *,
};
use crate::{
    kernel::attention,
    model::{decoder::capture_step, turnsense_kernels},
};
use burn::{
    backend::{Backend, Dispatch},
    tensor::{Int, IntDType},
};

struct Cache {
    audio: Pair,
    history: Pair,
}

fn norm(x: Tensor<2>, weight: &Norm) -> Tensor<2> {
    let shape = x.dims();
    let width = weight.0.dims()[0];
    turnsense_kernels::rms_norm_matrix(
        x.reshape([shape[1] / width, width]),
        weight.0.clone().unsqueeze(),
        2.44140625e-10,
    )
    .reshape(shape)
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
    let mut captured = None;
    let mut generated = Vec::new();
    let mut id = prompt[0];
    let graphs = model.execution != super::super::Execution::Fused;
    for pos in 0..LIMIT - 1 {
        (token, position) = attention::refresh_inputs(token, position, id, pos);
        let step = || {
            let mut x = embedding.embedding(token.clone()).reshape([1, 1024]);
            for (layer, cache) in model.layers.iter().zip(&caches) {
                let a = &layer.attention;
                let y = norm(x.clone(), &layer.self_norm);
                let (q, (k, v)) = rotary::append(
                    a.q.apply(y.clone()),
                    a.k.apply(y.clone()),
                    a.v.apply(y),
                    a.q_norm.0.clone(),
                    a.k_norm.0.clone(),
                    &cache.history,
                    phases.clone(),
                    position.clone(),
                );
                let ctx =
                    attention::graph_attention(q, k, v, position.clone(), 8, 4, 128, LIMIT, 0);
                x = x + a.o.apply(ctx.reshape([1, 1024]));
                let a = &layer.cross;
                let q = norm(a.q.apply(norm(x.clone(), &layer.cross_norm)), &a.q_norm);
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
                x = x.clone() + layer.ffn.apply(norm(x, &layer.ffn_norm));
            }
            embedding.matmul(norm(x, &model.norm), 0).argmax(1)
        };
        // Let the first two real tokens compile and tune the identical step.
        if graphs && pos == 2 {
            match capture_step(device, step) {
                Ok(recording) => captured = Some(recording),
                Err(error) if model.execution == super::super::Execution::Graph => {
                    return Err(error);
                }
                Err(error) => {
                    tracing::warn!(%error,"Nano graph capture failed, continuing with fused steps")
                }
            }
        }
        let output = if let Some((graph, output)) = &captured {
            // Safety: all captured buffers are private to this clip. The model,
            // phases and caches outlive the graph. Each scalar read drains the
            // stream before the next input refresh or the graph's destruction.
            unsafe {
                Dispatch::graph_replay(device.as_dispatch(), graph)?;
            }
            output.clone()
        } else {
            step()
        };
        let next: i64 = output.into_scalar();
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
