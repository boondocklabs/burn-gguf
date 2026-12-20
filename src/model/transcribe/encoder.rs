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
    norm: Norm,
}
impl Encoder {
    pub fn load(w: &Weights) -> Result<Self> {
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
            layers: (0..24).map(|i| Block::load(w, i)).collect::<Result<_>>()?,
            norm: w.norm("encoder.final_norm", 768)?,
        })
    }
    pub fn apply(
        &self,
        features: Tensor<2>,
        mut observe: impl FnMut(usize, &Tensor<2>),
    ) -> Tensor<2> {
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
        let tables = rope_tables(0, seq, 96, 10000., &x.device());
        let mut hidden = self
            .projection
            .apply(x.swap_dims(1, 2).reshape([seq, 4096]));
        let mut normalized = self.layers[0].first.0.apply(hidden.clone());
        for (i, layer) in self.layers.iter().enumerate() {
            let next = self.layers.get(i + 1).map_or(&self.norm, |l| &l.first.0);
            (hidden, normalized) = layer.apply(hidden, normalized, &tables, self.fused_conv, next);
            observe(i, &hidden);
        }
        normalized
    }
}

struct Block {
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
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let p = format!("encoder.layers.{i}");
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
    ) -> (Tensor<2>, Tensor<2>) {
        let (x, y) = self
            .att_norm
            .add_normalize(x, self.first.1.apply(normalized) * 0.5);
        let kv = self.attention.keys_values(y.clone(), Some(tables));
        let (x, y) = self
            .conv_norm
            .add_normalize(x, self.attention.apply(y, &kv, Some(tables)));
        let seq = x.dims()[0];
        let y = self.input.apply(y);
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
