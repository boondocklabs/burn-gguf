use burn::tensor::{Device, Tensor, TensorData};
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
