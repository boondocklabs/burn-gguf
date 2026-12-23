use super::{super::rope::rope_tables, layers::*};
use anyhow::Result;
use burn::tensor::{Tensor, activation, module, ops::ConvOptions};

struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
    groups: usize,
    stride: usize,
    activate: bool,
}
pub(super) struct Encoder {
    convs: Vec<Conv>,
    fused_conv: bool,
    projection: Linear,
    layers: Vec<Block>,
    draft_layers: Option<Vec<Block>>,
    norm: Norm,
}
impl Encoder {
    pub fn load(w: &Weights) -> Result<Self> {
        let mut draft_layers = None;
        if let Source::Gguf(loader, _) = &w.0 {
            let meta = loader.model().metadata();
            if let Some(depth) = meta.get("cohere_asr_v2.ctc.encoder_block_count") {
                anyhow::ensure!(
                    Some(depth) == meta.get("cohere_asr_v2.ctc.block")
                        && matches!(depth.as_u64(), Some(1..=24)),
                    "draft prefix must end at the CTC tap"
                );
                draft_layers = Some(
                    (0..depth.as_u64().unwrap() as usize)
                        .map(|i| Block::load(w, "ctc.encoder", i))
                        .collect::<Result<_>>()?,
                );
            }
        }
        let mut convs = vec![];
        for (i, input, k, groups, activate) in [
            (0, 1, 3, 1, true),
            (2, 1, 3, 256, false),
            (3, 256, 1, 1, true),
            (5, 1, 3, 256, false),
            (6, 256, 1, 1, true),
        ] {
            let p = format!("encoder.pre_encode.conv.{i}");
            convs.push(Conv {
                weight: w.get(&format!("{p}.weight"), [256, input, k, k])?,
                bias: w.get(&format!("{p}.bias"), [256])?,
                groups,
                stride: if k == 3 { 2 } else { 1 },
                activate,
            });
        }
        Ok(Self {
            convs,
            #[cfg(not(target_arch = "wasm32"))]
            fused_conv: w.fused()
                && crate::kernel::capabilities::client(w.1).is_some_and(|c| {
                    crate::kernel::capabilities::workgroup(&c, 128, 768 * size_of::<f32>())
                }),
            #[cfg(target_arch = "wasm32")]
            fused_conv: false,
            projection: w.linear("encoder.pre_encode.out", 4096, 768, true)?,
            draft_layers,
            layers: (0..24)
                .map(|i| Block::load(w, "encoder", i))
                .collect::<Result<_>>()?,
            norm: w.norm("encoder.final_norm", 768)?,
        })
    }
    fn project(&self, features: Tensor<2>) -> Tensor<2> {
        let frames = features.dims()[0];
        let mut x = features.reshape([1, 1, frames, 128]);
        for c in &self.convs {
            x = module::conv2d(
                x,
                c.weight.clone(),
                Some(c.bias.clone()),
                ConvOptions::new([c.stride; 2], [c.stride - 1; 2], [1; 2], c.groups),
            );
            if c.activate {
                x = activation::silu(x);
            }
        }
        let seq = frames.div_ceil(8);
        self.projection
            .apply(x.swap_dims(1, 2).reshape([seq, 4096]))
    }

    pub(super) fn chunk(&self, state: &mut Stream, mel: Tensor<2>) -> Tensor<2> {
        let rows = mel.dims()[0].div_ceil(8);
        let input = match state.prior.take() {
            Some(prev) => Tensor::cat(vec![prev, mel], 0),
            None => mel,
        };
        let n = input.dims()[0];
        state.prior = Some(input.clone().slice([n.saturating_sub(8)..n, 0..128]));
        let projected = self.project(input);
        let n = projected.dims()[0];
        let mut hidden = projected.slice([n - rows..n, 0..768]);
        let tables = rope_tables(state.position, rows, 96, 10000., &hidden.device());
        let layers = self.draft_layers.as_ref().unwrap_or(&self.layers);
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let adapted = state
            .adapter
            .as_ref()
            .filter(|a| a.config.encoder_rate > 0.);
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let layers = adapted.map_or(layers, |a| &a.blocks);
        let mut normalized = layers[0].first.0.apply(hidden.clone());
        for (i, h) in state.layers.iter_mut().enumerate() {
            #[cfg(all(feature = "online", target_arch = "wasm32"))]
            if adapted.is_some() && state.position + rows <= super::adapter_policy::MAX_ROWS {
                state.tape[i].push(hidden.clone());
            }
            let next = layers.get(i + 1).map_or(&self.norm, |l| &l.first.0);
            (hidden, normalized) =
                layers[i].apply(hidden, normalized, &tables, false, next, Some(h));
        }
        state.position += rows;
        hidden
    }

    /// Only the projection is shared when the CTC prefix has its own weights.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn with_draft(
        &self,
        features: Tensor<2>,
        depth: usize,
        mut emit: impl FnMut(&Tensor<2>) -> Result<()>,
    ) -> Result<Tensor<2>> {
        let input = self.project(features);
        let Some(layers) = &self.draft_layers else {
            return self.suffix(
                input,
                0,
                |i, x| if i + 1 == depth { emit(x) } else { Ok(()) },
            );
        };
        let mut hidden = input.clone();
        let tables = rope_tables(0, hidden.dims()[0], 96, 10000., &hidden.device());
        let mut normalized = layers[0].first.0.apply(hidden.clone());
        for (i, layer) in layers.iter().enumerate() {
            let next = layers.get(i + 1).map_or(&self.norm, |l| &l.first.0);
            (hidden, normalized) =
                layer.apply(hidden, normalized, &tables, self.fused_conv, next, None);
        }
        emit(&hidden)?;
        self.suffix(input, 0, |_, _| Ok(()))
    }

    pub fn apply(
        &self,
        features: Tensor<2>,
        observe: impl FnMut(usize, &Tensor<2>) -> Result<()>,
    ) -> Result<Tensor<2>> {
        self.suffix(self.project(features), 0, observe)
    }
    pub(super) fn suffix(
        &self,
        mut hidden: Tensor<2>,
        start: usize,
        mut observe: impl FnMut(usize, &Tensor<2>) -> Result<()>,
    ) -> Result<Tensor<2>> {
        let tables = rope_tables(0, hidden.dims()[0], 96, 10000., &hidden.device());
        let mut normalized = self
            .layers
            .get(start)
            .map_or(&self.norm, |l| &l.first.0)
            .apply(hidden.clone());
        for (i, layer) in self.layers.iter().enumerate().skip(start) {
            let next = self.layers.get(i + 1).map_or(&self.norm, |l| &l.first.0);
            (hidden, normalized) =
                layer.apply(hidden, normalized, &tables, self.fused_conv, next, None);
            observe(i, &hidden)?;
        }
        Ok(normalized)
    }
}

pub(super) struct Stream {
    #[cfg(all(feature = "online", target_arch = "wasm32"))]
    pub(super) adapter: Option<super::Adapter>,
    #[cfg(all(feature = "online", target_arch = "wasm32"))]
    pub(super) tape: Vec<Vec<Tensor<2>>>,
    prior: Option<Tensor<2>>,
    position: usize,
    layers: Vec<History>,
}
impl Stream {
    pub(super) fn new(depth: usize, rows: usize) -> Self {
        Self {
            #[cfg(all(feature = "online", target_arch = "wasm32"))]
            adapter: None,
            #[cfg(all(feature = "online", target_arch = "wasm32"))]
            tape: vec![],
            prior: None,
            position: 0,
            layers: (0..depth)
                .map(|_| History {
                    rows,
                    kv: None,
                    conv: None,
                    #[cfg(all(feature = "online", target_arch = "wasm32"))]
                    mask: None,
                })
                .collect(),
        }
    }
}

struct History {
    rows: usize,
    kv: Option<Kv>,
    conv: Option<Tensor<2>>,
    #[cfg(all(feature = "online", target_arch = "wasm32"))]
    mask: Option<Tensor<3>>,
}

#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
pub(super) struct Block {
    first: (Norm, Ffn),
    second: (Norm, Ffn),
    att_norm: Norm,
    attention: Attention,
    conv_norm: Norm,
    input: Linear,
    output: Linear,
    kernel: Tensor<3>,
    bias: Tensor<1>,
    scale: Tensor<2>,
    shift: Tensor<2>,
}
impl Block {
    fn load(w: &Weights, prefix: &str, i: usize) -> Result<Self> {
        let p = format!("{prefix}.layers.{i}");
        let ff = |j| -> Result<_> {
            Ok((
                w.norm(&format!("{p}.norm_feed_forward{j}"), 768)?,
                w.ffn(&format!("{p}.feed_forward{j}"), 768, true)?,
            ))
        };
        let bn = |key| w.get(&format!("{p}.conv.batch_norm.{key}"), [768]);
        let scale = bn("weight")? / (bn("running_var")? + 1e-5).sqrt();
        let shift = bn("bias")? - bn("running_mean")? * scale.clone();
        Ok(Self {
            first: ff(1)?,
            second: ff(2)?,
            att_norm: w.norm(&format!("{p}.norm_self_att"), 768)?,
            attention: w.attention(&format!("{p}.self_attn"), Kind::Encoder)?,
            conv_norm: w.norm(&format!("{p}.norm_conv"), 768)?,
            input: w.linear(&format!("{p}.conv.pointwise_conv1"), 768, 1536, true)?,
            output: w.linear(&format!("{p}.conv.pointwise_conv2"), 768, 768, true)?,
            kernel: w.get(&format!("{p}.conv.depthwise_conv.weight"), [768, 1, 9])?,
            bias: w.get(&format!("{p}.conv.depthwise_conv.bias"), [768])?,
            scale: scale.unsqueeze(),
            shift: shift.unsqueeze(),
        })
    }
    fn apply(
        &self,
        x: Tensor<2>,
        normalized: Tensor<2>,
        tables: &Tables,
        _fused_conv: bool,
        next: &Norm,
        mut history: Option<&mut History>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (x, y) = self
            .att_norm
            .add_normalize(x, self.first.1.apply(normalized) * 0.5);
        let mut kv = self.attention.keys_values(y.clone(), Some(tables));
        if let Some(h) = history.as_mut()
            && h.rows != 0
        {
            if let Some((k, v)) = h.kv.take() {
                kv = (Tensor::cat(vec![k, kv.0], 1), Tensor::cat(vec![v, kv.1], 1));
            }
            let n = kv.0.dims()[1];
            let keep = |x: &Tensor<3>| x.clone().slice([0..8, n.saturating_sub(h.rows)..n, 0..96]);
            h.kv = Some((keep(&kv.0), keep(&kv.1)));
        }
        #[cfg(not(all(feature = "online", target_arch = "wasm32")))]
        let mask = None;
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let mask = history.as_ref().and_then(|h| h.mask.as_ref());
        let (x, y) = self.conv_norm.add_normalize(
            x,
            self.attention.apply_with_mask(y, &kv, Some(tables), mask),
        );
        let rows = x.dims()[0];
        let mut y = self.input.apply(y);
        if let Some(h) = history {
            if let Some(prev) = h.conv.take() {
                y = Tensor::cat(vec![prev, y], 0);
            }
            let n = y.dims()[0];
            h.conv = Some(y.clone().slice([n.saturating_sub(4)..n, 0..1536]));
        }
        let seq = y.dims()[0];
        #[cfg(not(target_arch = "wasm32"))]
        let y = if _fused_conv {
            super::encoder_kernels::convolution(
                y,
                self.kernel.clone(),
                self.bias.clone(),
                self.scale.clone(),
                self.shift.clone(),
            )
        } else {
            self.convolve(y, seq)
        };
        #[cfg(target_arch = "wasm32")]
        let y = self.convolve(y, seq);
        let y = if seq > rows {
            y.slice([seq - rows..seq, 0..768])
        } else {
            y
        };
        let (x, y) = self.second.0.add_normalize(x, self.output.apply(y));
        next.add_normalize(x, self.second.1.apply(y) * 0.5)
    }
    fn convolve(&self, y: Tensor<2>, seq: usize) -> Tensor<2> {
        let glu =
            y.clone().slice([0..seq, 0..768]) * activation::sigmoid(y.slice([0..seq, 768..1536]));
        let y = module::conv1d(
            glu.transpose().unsqueeze(),
            self.kernel.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1], [4], [1], 768),
        );
        let y = y.reshape([768, seq]).transpose() * self.scale.clone() + self.shift.clone();
        activation::silu(y)
    }
}

#[cfg(all(feature = "online", target_arch = "wasm32"))]
#[path = "adapter_encoder.rs"]
mod adapter_encoder;
