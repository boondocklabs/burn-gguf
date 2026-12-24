use burn::tensor::{Device, Tensor, TensorData};

/// GGML_ROPE_TYPE_NORM: rotate adjacent coordinate pairs, not split halves.
#[cfg(test)]
pub(super) fn rotary(x: Tensor<4>, position: usize, base: f64, device: &Device) -> Tensor<4> {
    let [_, _, seq, dim] = x.dims();
    RotaryTable::new(position, seq, dim, base, device).apply(x)
}

pub(crate) struct RotaryTable {
    cos: Tensor<4>,
    sin: Tensor<4>,
}

impl RotaryTable {
    pub(crate) fn new(position: usize, seq: usize, dim: usize, base: f64, device: &Device) -> Self {
        assert!(dim % 2 == 0);
        let pairs = dim / 2;
        let frequencies: Vec<_> = (0..pairs)
            .map(|pair| base.powf(-2.0 * pair as f64 / dim as f64))
            .collect();
        let mut cos = Vec::with_capacity(seq * pairs);
        let mut sin = Vec::with_capacity(seq * pairs);
        for p in position..position + seq {
            for &frequency in &frequencies {
                let angle = p as f64 * frequency;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let shape = [1, 1, seq, pairs];
        Self {
            cos: Tensor::<1>::from_floats(cos.as_slice(), device).reshape(shape),
            sin: Tensor::<1>::from_floats(sin.as_slice(), device).reshape(shape),
        }
    }

    // GGML_ROPE_TYPE_NORM rotates adjacent coordinate pairs.
    pub(crate) fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, heads, seq, dim] = x.dims();
        let pairs = dim / 2;
        let x = x.reshape([batch, heads, seq, pairs, 2]);
        let even = x
            .clone()
            .slice([0..batch, 0..heads, 0..seq, 0..pairs, 0..1])
            .squeeze_dim::<4>(4);
        let odd = x
            .slice([0..batch, 0..heads, 0..seq, 0..pairs, 1..2])
            .squeeze_dim::<4>(4);
        let first = even.clone() * self.cos.clone() - odd.clone() * self.sin.clone();
        let second = even * self.sin.clone() + odd * self.cos.clone();
        Tensor::cat(
            vec![first.unsqueeze_dim::<5>(4), second.unsqueeze_dim::<5>(4)],
            4,
        )
        .reshape([batch, heads, seq, dim])
    }
}

/// Rotate the specified NEOX prefix, leaving the remaining head coordinates intact.
pub(crate) fn partial_rotary(
    x: Tensor<3>,
    heads: usize,
    dim: usize,
    rotary: usize,
    position: usize,
    stride: usize,
    base: f64,
) -> Tensor<4> {
    let [batch, seq, width] = x.dims();
    assert_eq!(width, heads * dim);
    assert!(rotary > 0 && rotary <= dim && rotary.is_multiple_of(2));
    let device = x.device();
    let x = x.reshape([batch, seq, heads, dim]);
    let half = rotary / 2;
    let (cos, sin) = partial_angles(seq, rotary, position, stride, base);
    let table = |data| Tensor::<4>::from_data(TensorData::new(data, [1, seq, 1, half]), &device);
    apply_partial_rotary(x, table(cos), table(sin))
}

pub(crate) fn partial_angles(
    seq: usize,
    rotary: usize,
    position: usize,
    stride: usize,
    base: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = rotary / 2;
    let frequency: Vec<_> = (0..half)
        .map(|pair| base.powf(-2.0 * pair as f64 / rotary as f64))
        .collect();
    let mut cos = Vec::with_capacity(seq * half);
    let mut sin = Vec::with_capacity(seq * half);
    for token in 0..seq {
        for &frequency in &frequency {
            let (s, c) = (((position + token * stride) as f64) * frequency).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    (cos, sin)
}

pub(crate) fn apply_partial_rotary(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let [batch, seq, heads, dim] = x.dims();
    let half = cos.dims()[3];
    let rotary = 2 * half;
    let a = x.clone().slice([0..batch, 0..seq, 0..heads, 0..half]);
    let b = x.clone().slice([0..batch, 0..seq, 0..heads, half..rotary]);
    let first = a.clone() * cos.clone() - b.clone() * sin.clone();
    let second = a * sin + b * cos;
    let mut parts = vec![first, second];
    if rotary < dim {
        parts.push(x.slice([0..batch, 0..seq, 0..heads, rotary..dim]));
    }
    Tensor::cat(parts, 3)
}

pub(crate) fn attention_mask(
    seq: usize,
    keys: usize,
    query_start: usize,
    key_start: usize,
    window: usize,
    device: &Device,
) -> Tensor<4> {
    let values: Vec<f32> = (0..seq)
        .flat_map(|i| {
            (0..keys).map(move |j| {
                let q = query_start + i;
                let k = key_start + j;
                if k > q || (window > 0 && q - k >= window) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
        })
        .collect();
    Tensor::<1>::from_floats(values.as_slice(), device).reshape([1, 1, seq, keys])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CubeCL"]
    fn adjacent_rope_and_sliding_mask() {
        let device = Device::default();
        let x = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device).reshape([1, 1, 1, 4]);
        let got = rotary(x, 1, 10000.0, &device)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected = [
            1.0f32.cos() - 2.0 * 1.0f32.sin(),
            1.0f32.sin() + 2.0 * 1.0f32.cos(),
            3.0 * 0.01f32.cos() - 4.0 * 0.01f32.sin(),
            3.0 * 0.01f32.sin() + 4.0 * 0.01f32.cos(),
        ];
        for (a, b) in got.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5);
        }
        let mask = attention_mask(2, 4, 2, 0, 2, &device)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            mask,
            [
                f32::NEG_INFINITY,
                0.0,
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0
            ]
        );
    }
}
