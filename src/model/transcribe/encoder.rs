use super::{super::dense::rope_tables, layers::*};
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
            projection: w.linear("encoder.pre_encode.out", 4096, 768, true)?,
            layers: (0..24).map(|i| Block::load(w, i)).collect::<Result<_>>()?,
            norm: w.norm("encoder.final_norm", 768)?,
        })
    }
    pub fn apply(&self, features: Tensor<2>) -> Tensor<2> {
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
        for layer in &self.layers {
            hidden = layer.apply(hidden, &tables);
        }
        self.norm.apply(hidden)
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
    fn apply(&self, x: Tensor<2>, tables: &Tables) -> Tensor<2> {
        let x = x.clone() + self.first.1.apply(self.first.0.apply(x)) * 0.5;
        let y = self.att_norm.apply(x.clone());
        let kv = self.attention.keys_values(y.clone(), Some(tables));
        let x = x + self.attention.apply(y, &kv, Some(tables));
        let seq = x.dims()[0];
        let y = self.input.apply(self.conv_norm.apply(x.clone()));
        let glu =
            y.clone().slice([0..seq, 0..768]) * activation::sigmoid(y.slice([0..seq, 768..1536]));
        let y = module::conv1d(
            glu.transpose().unsqueeze(),
            self.kernel.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1], [4], [1], 768),
        );
        let y = y.reshape([768, seq]).transpose() * self.scale.clone() + self.shift.clone();
        let x = x + self.output.apply(activation::silu(y));
        x.clone() + self.second.1.apply(self.second.0.apply(x)) * 0.5
    }
}
