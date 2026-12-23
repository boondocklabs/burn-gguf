//! Greedy speculative decoding for North Mini Code 1.0.
//! The draft checkpoint shares the target's embedding and tokenizer.
mod decode;
#[cfg(all(feature = "north-facet", feature = "cuda"))]
pub use decode::ConstrainedSession;
#[cfg(all(feature = "north-facet", feature = "cuda"))]
pub(super) use decode::verification_target;
mod policy;
use super::{NorthCache, NorthMiniCode, kernels};
use crate::{GgufLoader, PackedWeight, model::decoder::tokens};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Int, Tensor, TensorData, activation};
use gguf_rs::GGMLType;
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

const H: usize = 2048;
const V: usize = 262144;
const DRAFT: usize = 32000;
const RANK: usize = 256;
const TAPS: [usize; 5] = [2, 13, 24, 35, 46];
const BLOCK: usize = 7;
const WINDOW: usize = 4096;
const KV: usize = 8;
const DIM: usize = 128;
const MASK: u32 = 1;

/// Stateful selection on committed target rows only. Return None to finish.
/// The projector gathers the supplied vocabulary IDs and takes their argmax
/// on the model device. A legal greedy winner needs no extra device work.
pub trait TokenFilter {
    fn select(
        &mut self,
        winner: u32,
        project: &mut dyn FnMut(&[u32]) -> Result<u32>,
    ) -> Result<Option<u32>>;
}

fn filtered(
    filter: &mut Option<&mut dyn TokenFilter>,
    winner: u32,
    scores: Option<&Tensor<3>>,
    row: usize,
) -> Result<Option<u32>> {
    let Some(f) = filter else {
        return Ok(Some(winner));
    };
    let selected = f.select(winner, &mut |legal| {
        ensure!(
            !legal.is_empty() && legal.iter().all(|&id| (id as usize) < V),
            "invalid candidate set"
        );
        let scores = scores.context("missing verifier logits")?;
        let indices = tokens(legal, &scores.device())?.reshape([legal.len()]);
        let best = scores
            .clone()
            .slice([0..1, row..row + 1, 0..V])
            .reshape([V])
            .select(0, indices)
            .argmax(0)
            .try_into_scalar::<i64>()?;
        Ok(legal[best as usize])
    })?;
    ensure!(
        selected.is_none_or(|id| (id as usize) < V),
        "invalid selected token"
    );
    Ok(selected)
}

fn validate_config(config: &serde_json::Value) -> Result<()> {
    // Only the published North checkpoint layout is supported.
    let expected = serde_json::json!({
        "model_type":"cohere_dspark", "hidden_size":H, "target_hidden_size":H,
        "vocab_size":V, "draft_vocab_size":DRAFT, "markov_rank":RANK,
        "markov_head_type":"rnn", "target_layer_ids":TAPS, "block_size":BLOCK,
        "mask_token_id":MASK, "sample_from_anchor":true, "is_causal":false,
        "num_hidden_layers":5, "layer_types":vec!["sliding_attention";5],
        "sliding_window":WINDOW, "sliding_window_inclusive":false,
        "num_attention_heads":16, "num_key_value_heads":KV, "head_dim":DIM,
        "rope_style":"interleave", "rope_theta":50000, "rotary_pct":1.0,
        "intermediate_size":6144, "hidden_act":"silu", "use_gated_activation":true,
        "norm_type":"rms_norm", "rms_norm_eps":1e-5, "use_qk_norm":false,
        "attention_bias":false, "transformer_block_type":"vanilla", "logit_scale":1.0,
        "tie_word_embeddings":false, "max_position_embeddings":65536
    });
    for (key, value) in expected.as_object().unwrap() {
        ensure!(
            if value.is_f64() {
                // Compare at the precision used by the kernels. JSON exponent
                // notation can round differently from Rust's f64 literal.
                config[key].as_f64().map(|x| x as f32) == value.as_f64().map(|x| x as f32)
            } else {
                config[key] == *value
            },
            "unsupported North DSpark {key}, expected {value}"
        );
    }
    Ok(())
}

fn map_offsets(bytes: &[u8]) -> Result<Vec<u32>> {
    let mut seen = vec![false; V];
    bytes
        .chunks_exact(8)
        .enumerate()
        .map(|(i, b)| {
            let id = i64::from_le_bytes(b.try_into().unwrap())
                .checked_add(i as i64)
                .context("overflow in DSpark d2t")?;
            ensure!(
                (0..V as i64).contains(&id) && !seen[id as usize],
                "invalid or duplicate DSpark target ID {id}"
            );
            seen[id as usize] = true;
            Ok(id as u32)
        })
        .collect()
}

#[derive(Clone)]
struct Layer {
    input: Tensor<2>,
    q: PackedWeight,
    k: PackedWeight,
    v: PackedWeight,
    o: PackedWeight,
    post: Tensor<2>,
    gate: PackedWeight,
    up: PackedWeight,
    down: PackedWeight,
}

/// Reusable companion weights for a single North target.
#[derive(Clone)]
pub struct DSpark<'a> {
    verification_width: usize,
    adaptive: bool,
    draft_length: usize,
    target: &'a NorthMiniCode,
    device: Device,
    layers: Vec<Layer>,
    fc: PackedWeight,
    hidden_norm: Tensor<2>,
    norm: Tensor<2>,
    head: PackedWeight,
    embedding: PackedWeight,
    joint: PackedWeight,
    bias: Tensor<2>,
    transition: PackedWeight,
    ids: Tensor<1, Int>,
}

enum Source<'a> {
    Safe(SafeTensors<'a>),
    Gguf(GgufLoader),
}

impl Source<'_> {
    fn bytes(&self, name: &str, shape: &[usize]) -> Result<(&[u8], u32)> {
        match self {
            Self::Safe(s) => {
                let t = s.tensor(name)?;
                let (dtype, kind) = if name == "d2t" {
                    (Dtype::I64, GGMLType::I64)
                } else {
                    (Dtype::BF16, GGMLType::BF16)
                };
                ensure!(
                    t.dtype() == dtype && t.shape() == shape,
                    "expected {dtype:?} {name} {shape:?}"
                );
                Ok((t.data(), kind as u32))
            }
            Self::Gguf(g) => {
                let t = g.tensor_info(name)?;
                ensure!(
                    t.shape
                        .iter()
                        .rev()
                        .copied()
                        .eq(shape.iter().map(|&d| d as u64)),
                    "expected {name} {shape:?}"
                );
                Ok((g.packed_tensor_bytes(name)?, t.kind))
            }
        }
    }
}

impl<'a> DSpark<'a> {
    /// Share the resident draft weights, verifying against a fresh LoRA decoder
    /// of the same North model. Start a new generation session after each update.
    pub fn for_adapter<'b>(&'b self, target: &'b NorthMiniCode) -> Result<DSpark<'b>> {
        ensure!(
            target.layers.len() == self.target.layers.len()
                && target
                    .tok_embeddings
                    .weight
                    .as_ref()
                    .is_some_and(|w| w.shape() == [1, V, H])
                && target.final_norm.gamma.val().device() == self.device,
            "incompatible North DSpark adapter target"
        );
        Ok(DSpark {
            target,
            ..self.clone()
        })
    }

    /// Choose the number of proposals per draft (1 through 7, default 7).
    /// This controls the bidirectional query block independently of verification.
    pub fn set_draft_length(&mut self, length: usize) -> Result<()> {
        ensure!(
            (1..=BLOCK).contains(&length),
            "DSpark draft length must be 1 through {BLOCK}"
        );
        self.draft_length = length;
        Ok(())
    }

    /// Fix the CUDA verification width and disable adaptive scheduling.
    /// Unsupported targets and eager sessions still verify one token at a time.
    pub fn set_verification_width(&mut self, width: usize) -> Result<()> {
        ensure!(
            matches!(width, 2 | 4 | 8),
            "DSpark verification width must be 2, 4 or 8"
        );
        self.adaptive = false;
        self.verification_width = width;
        Ok(())
    }

    /// Enable or disable adaptive CUDA verification (enabled by default).
    /// Requires a compatible CUDA graph target, seven proposals and at least
    /// 256 decode steps after prefill. Otherwise verification uses the fixed
    /// width (initially two) or a single position on unbatched targets.
    pub fn set_adaptive_verification(&mut self, enabled: bool) {
        self.adaptive = enabled;
    }

    /// Load an original HF directory or a north-mini-code-dspark GGUF.
    pub fn load(target: &'a NorthMiniCode, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let weight = target
            .tok_embeddings
            .weight
            .as_ref()
            .context("load North target weights first")?;
        ensure!(
            target.layers.len() == 49 && weight.shape() == [1, V, H],
            "incompatible North DSpark target"
        );
        let device = target.final_norm.gamma.val().device();
        let data;
        let source = if path.is_dir() {
            validate_config(&serde_json::from_slice(&std::fs::read(
                path.join("config.json"),
            )?)?)?;
            let file = std::fs::File::open(path.join("model.safetensors"))?;
            // SAFETY: checkpoint files must remain immutable during loading.
            data = unsafe { memmap2::Mmap::map(&file)? };
            Source::Safe(SafeTensors::deserialize(&data)?)
        } else {
            let g = GgufLoader::open(path.to_str().context("expected UTF-8 GGUF path")?)?;
            ensure!(
                g.model().model_family() == "cohere_dspark",
                "expected cohere_dspark GGUF"
            );
            let config = g
                .model()
                .metadata()
                .get("cohere_dspark.config")
                .and_then(|v| v.as_str())
                .context("missing cohere_dspark.config")?;
            validate_config(&serde_json::from_str(config)?)?;
            Source::Gguf(g)
        };
        let (offsets, kind) = source.bytes("d2t", &[DRAFT])?;
        ensure!(kind == GGMLType::I64 as u32, "expected I64 d2t");
        let mapped = map_offsets(offsets)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let ids = Tensor::from_data(TensorData::new(mapped, [DRAFT]), &device);
        let matrix = |name: &str, shape: [usize; 2]| -> Result<PackedWeight> {
            let (bytes, kind) = source.bytes(name, &shape)?;
            Ok(PackedWeight::from_gguf(bytes, shape.into(), kind, &device)?)
        };
        let vector = |name: &str, n: usize| -> Result<Tensor<2>> {
            let (bytes, kind) = source.bytes(name, &[n])?;
            let data =
                crate::loader::decode_tensor(bytes, [1, n].into(), GGMLType::try_from(kind)?)?;
            Ok(Tensor::from_data(data.convert::<f32>(), &device))
        };
        let mut layers = Vec::new();
        for i in 0..5 {
            let get = |name: &str, shape| matrix(&format!("layers.{i}.{name}.weight"), shape);
            layers.push(Layer {
                input: vector(&format!("layers.{i}.input_layernorm.weight"), H)?,
                q: get("self_attn.q_proj", [H, H])?,
                k: get("self_attn.k_proj", [KV * DIM, H])?,
                v: get("self_attn.v_proj", [KV * DIM, H])?,
                o: get("self_attn.o_proj", [H, H])?,
                post: vector(&format!("layers.{i}.post_attention_layernorm.weight"), H)?,
                gate: get("mlp.gate_proj", [6144, H])?,
                up: get("mlp.up_proj", [6144, H])?,
                down: get("mlp.down_proj", [H, 6144])?,
            });
        }
        Ok(Self {
            verification_width: 2,
            adaptive: true,
            draft_length: BLOCK,
            target,
            layers,
            ids,
            fc: matrix("fc.weight", [H, TAPS.len() * H])?,
            hidden_norm: vector("hidden_norm.weight", H)?,
            norm: vector("norm.weight", H)?,
            head: matrix("lm_head.weight", [DRAFT, H])?,
            embedding: matrix("markov_head.markov_w1.weight", [V, RANK])?,
            joint: matrix("markov_head.joint_proj.weight", [3 * RANK, H + 2 * RANK])?,
            bias: vector("markov_head.joint_proj.bias", 3 * RANK)?,
            transition: matrix("markov_head.markov_w2.weight", [DRAFT, RANK])?,
            device,
        })
    }
}

fn linear(x: &Tensor<2>, w: &PackedWeight) -> Tensor<2> {
    w.matmul(x.clone(), 0)
}

fn norm(x: &Tensor<2>, w: &Tensor<2>) -> Tensor<2> {
    x.clone() / (x.clone().square().mean_dim(1) + 1e-5).sqrt() * w.clone()
}

type KvPair = (Tensor<3>, Tensor<3>);

fn rotate(x: Tensor<2>, heads: usize, pos: &Tensor<1, Int>) -> Tensor<3> {
    let n = x.dims()[0];
    kernels::graph_rope(
        x.reshape([1, n, heads * DIM]),
        pos.clone(),
        heads,
        DIM,
        50000.,
    )
    .reshape([n, heads, DIM])
    .swap_dims(0, 1)
}

impl Layer {
    fn kv(&self, x: &Tensor<2>, pos: &Tensor<1, Int>) -> KvPair {
        let k = rotate(linear(x, &self.k), KV, pos);
        let v = linear(x, &self.v)
            .reshape([x.dims()[0], KV, DIM])
            .swap_dims(0, 1);
        (k, v)
    }

    fn forward(
        &self,
        x: Tensor<2>,
        context: &KvPair,
        pos: &Tensor<1, Int>,
        mask: Option<&Tensor<3>>,
    ) -> Tensor<2> {
        let length = x.dims()[0];
        let z = norm(&x, &self.input);
        let attn = if let Some(mask) = mask {
            let q = rotate(linear(&z, &self.q), 2 * KV, pos).reshape([KV, 2 * length, DIM]);
            let (k, v) = self.kv(&z, pos);
            let k = Tensor::cat(vec![context.0.clone(), k], 1);
            let v = Tensor::cat(vec![context.1.clone(), v], 1);
            // Group two contiguous query heads per KV head. Every query sees the
            // full noise block, with a different left boundary in the context.
            let scores = q.matmul(k.swap_dims(1, 2)) / (DIM as f64).sqrt() + mask.clone();
            activation::softmax(scores, 2)
                .matmul(v)
                .reshape([2 * KV, length, DIM])
                .swap_dims(0, 1)
                .reshape([length, H])
        } else {
            // Temporary draft rows occupy the unused tail of the session
            // ring. The verifier replaces them with committed target K/V.
            let capacity = context.0.dims()[1];
            let (q, k, v) = kernels::graph_rotate_and_cache(
                linear(&z, &self.q).reshape([1, length, H]),
                linear(&z, &self.k).reshape([1, length, KV * DIM]),
                linear(&z, &self.v).reshape([1, length, KV * DIM]),
                context.0.clone().reshape([1, KV, capacity, DIM]),
                context.1.clone().reshape([1, KV, capacity, DIM]),
                pos.clone(),
                50000.,
            );
            kernels::draft_attention(q, k, v, pos.clone(), WINDOW).reshape([length, H])
        };
        let x = x + linear(&attn, &self.o);
        let z = norm(&x, &self.post);
        let mlp = activation::silu(linear(&z, &self.gate)) * linear(&z, &self.up);
        x + linear(&mlp, &self.down)
    }
}

fn token_ids<const D: usize>(ids: Tensor<D, Int>) -> Result<Vec<u32>> {
    Ok(ids
        .try_to_data()?
        .convert::<i32>()
        .try_to_vec::<i32>()?
        .into_iter()
        .map(|x| x as u32)
        .collect())
}

/// Generated target IDs, excluding the stop token, and verification statistics.
#[derive(Debug, Default)]
pub struct Generation {
    pub tokens: Vec<u32>,
    /// All proposals within the generation limit, including untested suffixes.
    pub proposed: usize,
    /// Matches at each draft offset, counted only up to the first rejection.
    pub accepted_by_position: [usize; BLOCK],
    /// Proposals actually compared against the target, including mismatches.
    pub compared: usize,
    pub blocks: usize,
    pub draft_replays: usize,
    pub verifier_replays: usize,
    /// Verifier calls at widths 1, 2, 4 and 8, respectively.
    pub verification_counts: [usize; 4],
    /// Maximum configured session width, or zero if no verification was needed.
    pub verification_width: usize,
    pub accepted: usize,
}

impl DSpark<'_> {
    fn target_forward(
        &self,
        target: &NorthMiniCode,
        ids: Tensor<2, Int>,
        cache: &mut NorthCache,
    ) -> (Tensor<3>, Tensor<2>) {
        let len = ids.dims()[1];
        let mut taps = Vec::new();
        let hidden = target.prefill_with_taps(ids, &self.device, cache, |i, x| {
            if TAPS.contains(&i) {
                taps.push(x.clone());
            }
        });
        (hidden, Tensor::cat(taps, 2).reshape([len, H * TAPS.len()]))
    }

    fn propose(
        &self,
        input: Tensor<2, Int>,
        pos: &Tensor<1, Int>,
        cache: &[KvPair],
        mask: Option<Tensor<3>>,
        adaptive: bool,
    ) -> Tensor<2, Int> {
        let mut prev = input.clone().slice([0..1, 0..1]);
        let mut x = self
            .target
            .tok_embeddings
            .forward(input)
            .reshape([self.draft_length, H]);
        for (layer, context) in self.layers.iter().zip(cache) {
            x = layer.forward(x, context, pos, mask.as_ref());
        }
        let hidden = norm(&x, &self.norm);
        let logits = linear(&hidden, &self.head);
        let mut state = Tensor::zeros([1, RANK], &self.device);
        // Include the anchor so verification can consume contiguous slices
        // of this graph output without uploading proposals again.
        let mut draft = vec![prev.clone()];
        let mut rows = Vec::new();
        let mut picks = Vec::new();
        for i in 0..self.draft_length {
            let emb = self.embedding.embedding(prev).reshape([1, RANK]);
            let row = hidden.clone().slice([i..i + 1, 0..H]);
            let joint = linear(&Tensor::cat(vec![state.clone(), emb, row], 1), &self.joint)
                + self.bias.clone();
            let gate = activation::sigmoid(joint.clone().slice([0..1, 0..RANK]));
            let candidate = joint.clone().slice([0..1, RANK..2 * RANK]).tanh();
            state = gate.clone() * state + (gate.neg() + 1.) * candidate;
            let features = joint.slice([0..1, 2 * RANK..3 * RANK]).tanh();
            let scores =
                logits.clone().slice([i..i + 1, 0..DRAFT]) + linear(&features, &self.transition);
            let index = scores.clone().argmax(1).reshape([1]);
            if adaptive {
                rows.push(scores);
                picks.push(index.clone());
            }
            prev = self.ids.clone().select(0, index).reshape([1, 1]);
            draft.push(prev.clone());
        }
        if adaptive {
            draft.extend(policy::confidence(rows, picks));
        }
        Tensor::cat(draft, 1)
    }

    /// Greedily generate up to `limit` tokens from a non-empty target-tokenized prompt.
    pub fn generate(&self, prompt: &[u32], limit: usize, stop: &[u32]) -> Result<Generation> {
        self.generate_with_progress(prompt, limit, stop, |_| Ok(true))
    }

    /// Report the verified prefix before each prefill chunk and after the first
    /// token and each verification block. The prefix can be empty or unchanged.
    /// Return false to stop and receive the partial generation.
    pub fn generate_with_progress(
        &self,
        prompt: &[u32],
        limit: usize,
        stop: &[u32],
        progress: impl FnMut(&Generation) -> Result<bool>,
    ) -> Result<Generation> {
        self.generate_with_filter(prompt, limit, stop, None, progress)
    }

    /// Filter target predictions before comparing them to the draft.
    pub fn generate_with_filter(
        &self,
        prompt: &[u32],
        limit: usize,
        stop: &[u32],
        mut filter: Option<&mut dyn TokenFilter>,
        mut progress: impl FnMut(&Generation) -> Result<bool>,
    ) -> Result<Generation> {
        ensure!(
            !prompt.is_empty() && prompt.iter().all(|&id| (id as usize) < V),
            "invalid North prompt"
        );
        let capacity = self.target.context.min(65536);
        ensure!(
            prompt.len() <= capacity && limit <= capacity - prompt.len(),
            "DSpark context exceeded"
        );
        let mut result = Generation::default();
        if limit == 0 {
            return Ok(result);
        }
        let mut target = self.target.new_cache();
        let verification = decode::Verification::new(self, limit - 1);
        let mut context = decode::ContextCache::new(
            &self.device,
            prompt.len() + limit,
            verification.width,
            self.draft_length,
        );
        let mut anchor = 0;
        let chunk_size = self.target.prefill_chunk_size(prompt.len()).min(WINDOW);
        for chunk in prompt.chunks(chunk_size) {
            if !progress(&result)? {
                return Ok(result);
            }
            let pos = target.position;
            let (x, taps) =
                self.target_forward(self.target, tokens(chunk, &self.device)?, &mut target);
            context.append(self, taps, pos);
            if target.position == prompt.len() {
                let scores = self.target.last_logits(x);
                let winner = scores.clone().argmax(2).try_into_scalar::<i64>()? as u32;
                let Some(id) = filtered(&mut filter, winner, Some(&scores), 0)? else {
                    return Ok(result);
                };
                anchor = id;
            }
        }
        if stop.contains(&anchor) {
            return Ok(result);
        }
        result.tokens.push(anchor);
        if !progress(&result)? || limit == 1 {
            return Ok(result);
        }
        let mut session =
            decode::Session::new(self, target, context, prompt.len() + limit, verification)?;
        session.keep_scores = filter.is_some();
        result.verification_width = session.width();
        while result.tokens.len() < limit {
            let draft = session.propose(anchor, &mut result)?;
            result.blocks += 1;
            let more =
                session.verify(&draft, &mut anchor, &mut result, limit, stop, &mut filter)?;
            if !progress(&result)? || !more {
                break;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_offsets_are_relative_to_draft_rows() {
        let map = |offsets: &[i64]| {
            map_offsets(
                &offsets
                    .iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(map(&[2, -1, -1]).unwrap(), [2, 0, 1]);
        for offsets in [[0, -1], [-1, 0], [0, V as i64 - 1], [0, i64::MAX]] {
            assert!(map(&offsets).is_err());
        }
    }
}
