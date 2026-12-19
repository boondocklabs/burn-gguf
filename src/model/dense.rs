//! Shared dense transformer backbone, language-model head and KV cache.
mod plan;
#[cfg(feature = "vulkan")]
use crate::packed::PackedWeight;
use crate::{
    GgufLoader,
    packed::{PackedEmbedding, PackedLinear},
};
use burn::{
    module::Param,
    nn::RmsNorm,
    tensor::{Bool, Device, FloatDType, Int, Tensor, TensorData, activation},
};
#[derive(Clone, Debug)]
pub struct DenseConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub epsilon: f64,
    pub rope_base: f64,
    pub kv_f16: bool,
}

impl DenseConfig {
    /// Bound the temporary attention score matrix while sharing packed weights
    /// across a larger prompt batch. Long contexts retain smaller batches.
    pub fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        let keys = prompt_tokens
            .min(self.context)
            .max(1)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .max(128)
            .min(self.context.max(1));
        let bytes_per_row = self.heads.max(1).saturating_mul(keys).saturating_mul(4);
        ((64 * 1024 * 1024) / bytes_per_row).clamp(1, 512)
    }
}
fn norm(l: &GgufLoader, name: &str, n: usize, eps: f64, d: &Device) -> anyhow::Result<RmsNorm> {
    let data = l.tensor(name)?;
    anyhow::ensure!(data.shape().as_slice() == [n], "invalid {name} shape");
    Ok(RmsNorm {
        gamma: Param::from_tensor(Tensor::from_data(data, d)),
        epsilon: eps,
    })
}
pub(super) fn linear(
    l: &GgufLoader,
    name: &str,
    input: usize,
    out: usize,
    d: &Device,
) -> anyhow::Result<PackedLinear> {
    let w = l.tensor_gpu(name, d)?;
    anyhow::ensure!(w.shape() == [1, out, input], "invalid {name} shape");
    let mut p = PackedLinear::new(input, out);
    p.load(w);
    Ok(p)
}
struct Block {
    norm: RmsNorm,
    post: RmsNorm,
    qn: Option<RmsNorm>,
    kn: Option<RmsNorm>,
    q: PackedLinear,
    k: PackedLinear,
    v: PackedLinear,
    o: PackedLinear,
    gate: PackedLinear,
    up: PackedLinear,
    down: PackedLinear,
}
#[derive(Clone, Copy)]
pub(super) enum DenseLayout {
    QkNorm,
    Llama,
    // TurnSense keeps Q/K in the original NeoX order from ONNX.
    TurnSense,
}

pub(super) struct DenseBackbone {
    embedding: PackedEmbedding,
    blocks: Vec<Block>,
    norm: RmsNorm,
    layout: DenseLayout,
}
#[derive(Clone)]
pub struct DenseCache {
    pub position: usize,
    capacity: usize,
    layers: Vec<Option<(Tensor<4>, Tensor<4>)>>,
}
#[cfg(all(test, feature = "metal", target_os = "macos"))]
impl DenseCache {
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn layer_keys(&self, layer: usize) -> &Tensor<4> {
        &self.layers[layer].as_ref().unwrap().0
    }
}
pub(super) struct DenseLanguageHead {
    pub(super) backbone: DenseBackbone,
    head: PackedLinear,
}

impl DenseLanguageHead {
    pub(super) fn load(
        loader: &GgufLoader,
        cfg: &DenseConfig,
        d: &Device,
        layout: DenseLayout,
    ) -> anyhow::Result<Self> {
        let backbone = DenseBackbone::load(loader, cfg, d, layout)?;
        let head = if matches!(layout, DenseLayout::Llama)
            && loader.tensor_info("output.weight").is_err()
        {
            let mut head = PackedLinear::new(cfg.hidden, cfg.vocab);
            head.load(backbone.embedding.weight.as_ref().unwrap().clone());
            head
        } else {
            linear(loader, "output.weight", cfg.hidden, cfg.vocab, d)?
        };
        Ok(Self { backbone, head })
    }

    pub(super) fn logits(
        &self,
        cfg: &DenseConfig,
        ids: Tensor<2, Int>,
        cache: Option<&mut DenseCache>,
        last_only: bool,
    ) -> anyhow::Result<Tensor<3>> {
        Ok(self
            .head
            .forward(self.backbone.hidden(cfg, ids, cache, last_only)?))
    }
}
impl DenseBackbone {
    pub(super) fn load(
        l: &GgufLoader,
        c: &DenseConfig,
        d: &Device,
        layout: DenseLayout,
    ) -> anyhow::Result<Self> {
        let mut embedding = PackedEmbedding::new(c.vocab, c.hidden);
        let ew = l.tensor_gpu("token_embd.weight", d)?;
        anyhow::ensure!(
            ew.shape() == [1, c.vocab, c.hidden],
            "invalid embedding dimensions"
        );
        embedding.load(ew);
        let mut blocks = Vec::new();
        let widths = if matches!(layout, DenseLayout::Llama) {
            super::llama::ffn_widths(l, c.layers)?
        } else {
            None
        };
        for i in 0..c.layers {
            let intermediate = widths.as_ref().map_or(c.intermediate, |widths| widths[i]);
            let p = |s: &str, a, b| linear(l, &format!("blk.{i}.{s}.weight"), a, b, d);
            let n = |s: &str, width| norm(l, &format!("blk.{i}.{s}.weight"), width, c.epsilon, d);
            blocks.push(Block {
                norm: n("attn_norm", c.hidden)?,
                post: n("ffn_norm", c.hidden)?,
                qn: if matches!(layout, DenseLayout::QkNorm) {
                    Some(n("attn_q_norm", c.head_dim)?)
                } else {
                    None
                },
                kn: if matches!(layout, DenseLayout::QkNorm) {
                    Some(n("attn_k_norm", c.head_dim)?)
                } else {
                    None
                },
                q: p("attn_q", c.hidden, c.heads * c.head_dim)?,
                k: p("attn_k", c.hidden, c.kv_heads * c.head_dim)?,
                v: p("attn_v", c.hidden, c.kv_heads * c.head_dim)?,
                o: p("attn_output", c.heads * c.head_dim, c.hidden)?,
                gate: p("ffn_gate", c.hidden, intermediate)?,
                up: p("ffn_up", c.hidden, intermediate)?,
                down: p("ffn_down", intermediate, c.hidden)?,
            });
        }
        let norm = norm(l, "output_norm.weight", c.hidden, c.epsilon, d)?;
        Ok(Self {
            embedding,
            blocks,
            norm,
            layout,
        })
    }

    pub(super) fn new_cache(&self) -> DenseCache {
        DenseCache {
            position: 0,
            capacity: 0,
            layers: vec![None; self.blocks.len()],
        }
    }

    pub(super) fn last_hidden(
        &self,
        c: &DenseConfig,
        ids: Tensor<2, Int>,
        cache: Option<&mut DenseCache>,
    ) -> anyhow::Result<Tensor<3>> {
        self.hidden(c, ids, cache, true)
    }

    fn hidden(
        &self,
        c: &DenseConfig,
        ids: Tensor<2, Int>,
        mut cache: Option<&mut DenseCache>,
        last_only: bool,
    ) -> anyhow::Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        let pos = cache.as_ref().map_or(0, |cache| cache.position);
        super::decoder::validate_chunk(&ids, pos, c.context)?;
        let total = pos + seq;
        // Keep attention and KV tensor shapes stable between capacity changes.
        // Growing by one token changed the fusion/matmul shader keys on every
        // decode step, causing multi-second compilation stalls during replies.
        let capacity = cache.as_ref().map_or(seq, |cache| {
            cache
                .capacity
                .max(total.next_power_of_two().max(128).min(c.context))
        });
        let mut x = self.embedding.forward(ids);
        let d = x.device();
        // Every Q/K head uses the same rotary coefficients at this position.
        // Upload them once per forward instead of twice per decoder layer.
        let (cos, sin) = rope_tables(pos, seq, c.head_dim, c.rope_base, &d);
        let plan::DensePlan {
            native_attention,
            flash_prefill,
            fused_prefill,
            vulkan_fused,
            maxwell_attention,
            fused_pointwise,
            fuse_residual,
        } = plan::DensePlan::select(c, self.layout, &d, seq, cache.is_some(), x.is_autodiff());
        let normalize = |x, norm: &RmsNorm| {
            if fused_pointwise {
                return super::turnsense_kernels::rms_norm(x, norm);
            }
            norm.forward(x)
        };
        let mask = (!native_attention && !flash_prefill && !maxwell_attention).then(|| {
            let mask = (0..seq)
                .flat_map(|t| (0..capacity).map(move |k| k > pos + t))
                .collect::<Vec<_>>();
            Tensor::<2, Bool>::from_data(TensorData::new(mask, [seq, capacity]), &d)
                .reshape([1, 1, 1, seq, capacity])
        });
        let last = seq - 1..seq;
        let mut next_normalized = None;
        for (i, b) in self.blocks.iter().enumerate() {
            let classify_last = last_only && cache.is_none() && i + 1 == self.blocks.len();
            // For long sequences the final token reads every key and value,
            // but no later layer reads the other query positions.
            let last_query = classify_last && seq > 1;
            let query_len = if last_query { 1 } else { seq };
            let n = next_normalized
                .take()
                .unwrap_or_else(|| normalize(x.clone(), &b.norm));
            let query_input = if last_query {
                n.clone().slice([0..batch, last.clone(), 0..c.hidden])
            } else {
                n.clone()
            };
            let mut attention = |query_input: Tensor<3>, n: Tensor<3>| {
                #[cfg(feature = "vulkan")]
                let fused_qkv = vulkan_fused
                    && query_len == seq
                    && [
                        b.q.weight.as_ref().unwrap(),
                        b.k.weight.as_ref().unwrap(),
                        b.v.weight.as_ref().unwrap(),
                    ]
                    .iter()
                    .all(|weight| weight.is_q8());
                #[cfg(not(feature = "vulkan"))]
                let fused_qkv = false;
                let (q, k, v) = if fused_qkv {
                    #[cfg(feature = "vulkan")]
                    {
                        let (q, k, v) = PackedWeight::q8_three(
                            n.clone().reshape([batch * seq, c.hidden]),
                            b.q.weight.as_ref().unwrap(),
                            b.k.weight.as_ref().unwrap(),
                            b.v.weight.as_ref().unwrap(),
                        );
                        (
                            q.reshape([batch, seq, c.heads * c.head_dim]),
                            k.reshape([batch, seq, c.kv_heads * c.head_dim]),
                            v.reshape([batch, seq, c.kv_heads * c.head_dim]),
                        )
                    }
                    #[cfg(not(feature = "vulkan"))]
                    unreachable!()
                } else {
                    (
                        b.q.forward(query_input),
                        b.k.forward(n.clone()),
                        b.v.forward(n),
                    )
                };
                let q = q.reshape([batch, query_len, c.heads, c.head_dim]);
                let k = k.reshape([batch, seq, c.kv_heads, c.head_dim]);
                let q = if let Some(norm) = &b.qn {
                    norm.forward(q)
                } else {
                    q
                };
                let k = if let Some(norm) = &b.kn {
                    norm.forward(k)
                } else {
                    k
                };
                let rotate = if matches!(self.layout, DenseLayout::Llama) {
                    rope_interleaved
                } else {
                    rope
                };
                let query_table = |table: &Tensor<4>| {
                    if last_query {
                        table
                            .clone()
                            .slice([0..1, last.clone(), 0..1, 0..c.head_dim / 2])
                    } else {
                        table.clone()
                    }
                };
                if maxwell_attention && fused_pointwise {
                    let q = q.reshape([batch, query_len, c.heads * c.head_dim]);
                    let k = k.reshape([batch, seq, c.kv_heads * c.head_dim]);
                    let (q, k) =
                        super::turnsense_kernels::rotate_qk(q, k, cos.clone(), sin.clone());
                    return crate::kernel::attention::turnsense_causal(q, k, v);
                }
                let (q, k) = if vulkan_fused
                    && query_len == seq
                    && matches!(self.layout, DenseLayout::Llama)
                {
                    super::turnsense_kernels::llama_rope_qk(q, k, cos.clone(), sin.clone())
                } else {
                    (
                        rotate(q, query_table(&cos), query_table(&sin)),
                        rotate(k, cos.clone(), sin.clone()),
                    )
                };
                if maxwell_attention {
                    return crate::kernel::attention::turnsense_causal(
                        q.reshape([batch, query_len, c.heads * c.head_dim]),
                        k.reshape([batch, seq, c.kv_heads * c.head_dim]),
                        v,
                    );
                }
                let q = q.permute([0, 2, 1, 3]).reshape([
                    batch,
                    c.kv_heads,
                    c.heads / c.kv_heads,
                    query_len,
                    c.head_dim,
                ]);
                let k = k.permute([0, 2, 1, 3]);
                let v = v
                    .reshape([batch, seq, c.kv_heads, c.head_dim])
                    .permute([0, 2, 1, 3]);
                let (k, v) = if let Some(cache) = &mut cache {
                    let dtype = if c.kv_f16 {
                        FloatDType::F16
                    } else {
                        FloatDType::F32
                    };
                    let empty = || {
                        Tensor::<4>::zeros([batch, c.kv_heads, capacity, c.head_dim], &d)
                            .cast(dtype)
                    };
                    let (mut old_k, mut old_v) =
                        cache.layers[i].take().unwrap_or_else(|| (empty(), empty()));
                    if old_k.dims()[2] < capacity {
                        let previous = old_k.dims()[2];
                        old_k = empty().slice_assign(
                            [0..batch, 0..c.kv_heads, 0..previous, 0..c.head_dim],
                            old_k,
                        );
                        old_v = empty().slice_assign(
                            [0..batch, 0..c.kv_heads, 0..previous, 0..c.head_dim],
                            old_v,
                        );
                    }
                    let (k, v) = if cfg!(feature = "vulkan")
                        && vulkan_fused
                        && seq == 1
                        && c.head_dim == 64
                        && c.kv_f16
                    {
                        #[cfg(feature = "vulkan")]
                        {
                            crate::kernel::attention::vulkan::append_kv(k, v, old_k, old_v, pos)
                        }
                        #[cfg(not(feature = "vulkan"))]
                        unreachable!()
                    } else {
                        let (k, v) = (k.cast(dtype), v.cast(dtype));
                        (
                            old_k.slice_assign(
                                [0..batch, 0..c.kv_heads, pos..total, 0..c.head_dim],
                                k,
                            ),
                            old_v.slice_assign(
                                [0..batch, 0..c.kv_heads, pos..total, 0..c.head_dim],
                                v,
                            ),
                        )
                    };
                    cache.layers[i] = Some((k.clone(), v.clone()));
                    (k, v)
                } else {
                    (k, v)
                };
                let generic_attention = |q: Tensor<5>, k: Tensor<4>, v: Tensor<4>| {
                    let k = k
                        .cast(FloatDType::F32)
                        .swap_dims(2, 3)
                        .reshape([batch, c.kv_heads, 1, c.head_dim, capacity]);
                    let scores = q.matmul(k) / (c.head_dim as f64).sqrt();
                    let scores = if last_query {
                        scores
                    } else {
                        scores.mask_fill(mask.as_ref().unwrap().clone(), f32::NEG_INFINITY)
                    };
                    let p = activation::softmax(scores, 4);
                    let v = v
                        .cast(FloatDType::F32)
                        .reshape([batch, c.kv_heads, 1, capacity, c.head_dim]);
                    p.matmul(v)
                };
                let output_layout = |ctx: Tensor<5>| {
                    ctx.reshape([batch, c.heads, query_len, c.head_dim])
                        .permute([0, 2, 1, 3])
                        .reshape([batch, query_len, c.heads * c.head_dim])
                };
                #[cfg(feature = "vulkan")]
                if vulkan_fused && seq == 1 && c.head_dim == 64 && c.kv_f16 {
                    return output_layout(crate::kernel::attention::vulkan::decode(q, k, v, total));
                }
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if native_attention {
                    return output_layout(crate::kernel::attention::metal::decode_attention(
                        q, k, v, total,
                    ));
                }
                let ctx = if flash_prefill && !last_query {
                    // FP16 Q/K/V enable CubeCL's accelerated causal GQA kernel.
                    burn::tensor::module::attention(
                        q.reshape([batch, c.heads, query_len, c.head_dim])
                            .cast(FloatDType::F16),
                        k.cast(FloatDType::F16),
                        v.cast(FloatDType::F16),
                        None,
                        None,
                        None,
                        burn::tensor::ops::AttentionModuleOptions {
                            is_causal: true,
                            ..Default::default()
                        },
                    )
                    .cast(FloatDType::F32)
                    .reshape([
                        batch,
                        c.kv_heads,
                        c.heads / c.kv_heads,
                        query_len,
                        c.head_dim,
                    ])
                } else {
                    generic_attention(q, k, v)
                };
                output_layout(ctx)
            };
            let mut ctx = if fused_prefill && !last_query {
                super::turnsense_kernels::flash_attention(
                    b.q.forward(query_input),
                    b.k.forward(n.clone()),
                    b.v.forward(n),
                    cos.clone(),
                    sin.clone(),
                )
            } else {
                attention(query_input, n)
            };
            if classify_last {
                // No later layer reads the other positions after this attention.
                x = x.slice([0..batch, last.clone(), 0..c.hidden]);
                if !last_query {
                    ctx = ctx.slice([0..batch, last.clone(), 0..c.heads * c.head_dim]);
                }
            }
            let attn_update = b.o.forward(ctx);
            let n = if fuse_residual {
                let (sum, n) = super::turnsense_kernels::add_rms_norm(x, attn_update, &b.post);
                x = sum;
                n
            } else {
                x = x + attn_update;
                normalize(x.clone(), &b.post)
            };
            #[cfg(feature = "vulkan")]
            let fused_gate_up = vulkan_fused
                && seq == 1
                && b.gate.weight.as_ref().unwrap().is_q8()
                && b.up.weight.as_ref().unwrap().is_q8();
            #[cfg(not(feature = "vulkan"))]
            let fused_gate_up = false;
            let activated = if fused_gate_up {
                #[cfg(feature = "vulkan")]
                {
                    let rows = b.gate.weight.as_ref().unwrap().shape()[1];
                    PackedWeight::q8_swiglu(
                        n.reshape([batch * seq, c.hidden]),
                        b.gate.weight.as_ref().unwrap(),
                        b.up.weight.as_ref().unwrap(),
                    )
                    .reshape([batch, seq, rows])
                }
                #[cfg(not(feature = "vulkan"))]
                unreachable!()
            } else {
                let gate = b.gate.forward(n.clone());
                if fused_pointwise {
                    super::turnsense_kernels::swiglu(gate, b.up.forward(n))
                } else {
                    activation::silu(gate) * b.up.forward(n)
                }
            };
            let ffn_update = b.down.forward(activated);
            if fuse_residual {
                let next_norm = self.blocks.get(i + 1).map_or(&self.norm, |next| &next.norm);
                let (sum, n) = super::turnsense_kernels::add_rms_norm(x, ffn_update, next_norm);
                x = sum;
                next_normalized = Some(n);
            } else {
                x = x + ffn_update;
            }
        }
        if let Some(cache) = cache {
            cache.position = total;
            cache.capacity = capacity;
        }
        if let Some(normalized) = next_normalized {
            return Ok(normalized);
        }
        let hidden = if last_only {
            let x_len = x.dims()[1];
            x.slice([0..batch, x_len - 1..x_len, 0..c.hidden])
        } else {
            x
        };
        Ok(normalize(hidden, &self.norm))
    }
}
pub(super) fn rope_tables(
    position: usize,
    seq: usize,
    dim: usize,
    base: f64,
    d: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let half = dim / 2;
    let divisors = (0..half)
        .map(|j| base.powf(2. * j as f64 / dim as f64))
        .collect::<Vec<_>>();
    let angles = (position..position + seq)
        .flat_map(|t| divisors.iter().map(move |divisor| t as f64 / divisor))
        .collect::<Vec<_>>();
    let cos = Tensor::<4>::from_data(
        TensorData::new(
            angles.iter().map(|a| a.cos() as f32).collect::<Vec<_>>(),
            [1, seq, 1, half],
        ),
        d,
    );
    let sin = Tensor::<4>::from_data(
        TensorData::new(
            angles.iter().map(|a| a.sin() as f32).collect::<Vec<_>>(),
            [1, seq, 1, half],
        ),
        d,
    );
    (cos, sin)
}
pub(super) fn rope(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let [batch, seq, heads, dim] = x.dims();
    let half = dim / 2;
    let a = x.clone().slice([0..batch, 0..seq, 0..heads, 0..half]);
    let b = x.slice([0..batch, 0..seq, 0..heads, half..dim]);
    Tensor::cat(
        vec![
            a.clone() * cos.clone() - b.clone() * sin.clone(),
            a * sin + b * cos,
        ],
        3,
    )
}
fn rope_interleaved(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let [batch, seq, heads, dim] = x.dims();
    let half = dim / 2;
    let paired = x.reshape([batch, seq, heads, half, 2]);
    let a = paired
        .clone()
        .slice([0..batch, 0..seq, 0..heads, 0..half, 0..1])
        .reshape([batch, seq, heads, half]);
    let b = paired
        .slice([0..batch, 0..seq, 0..heads, 0..half, 1..2])
        .reshape([batch, seq, heads, half]);
    Tensor::cat(
        vec![
            (a.clone() * cos.clone() - b.clone() * sin.clone()).unsqueeze_dim::<5>(4),
            (a * sin + b * cos).unsqueeze_dim::<5>(4),
        ],
        4,
    )
    .reshape([batch, seq, heads, dim])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefill_batches_bound_attention_workspace() {
        let cfg = DenseConfig {
            hidden: 4096,
            vocab: 151936,
            layers: 36,
            intermediate: 12288,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            context: 40960,
            epsilon: 1e-6,
            rope_base: 1000000.,
            kv_f16: true,
        };
        assert_eq!(cfg.prefill_chunk_size(512), 512);
        for prompt in [4096usize, 16384, 40960] {
            let chunk = cfg.prefill_chunk_size(prompt);
            let capacity = prompt.next_power_of_two().min(cfg.context);
            assert!(chunk * cfg.heads * capacity * 4 <= 64 * 1024 * 1024);
            assert!(chunk < 512);
        }
    }
}
