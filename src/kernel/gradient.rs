use crate::quantized_format::{PackedTensor, QuantFormat};
use cubecl::prelude::*;

pub(crate) const ADJOINT_THREADS: usize = 128;
pub(crate) const ADJOINT_TOKENS: usize = 4;

/// Compute the input gradient dY W for one matrix in a packed expert bank.
/// Each lane decodes a column and reuses it across a tile of token rows.
#[cube(launch_unchecked)]
pub(crate) fn input_adjoint<Q: QuantFormat>(
    grad: &Tensor<f32>,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    first_weight_row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
) {
    let column_tiles = comptime!(columns.div_ceil(ADJOINT_THREADS));
    let column = (CUBE_POS % column_tiles) * ADJOINT_THREADS + UNIT_POS as usize;
    let first_token = (CUBE_POS / column_tiles) * ADJOINT_TOKENS;
    let tokens = grad.shape(0);
    if column >= columns || first_token >= tokens {
        terminate!();
    }

    let mut sums = Array::<f32>::new(ADJOINT_TOKENS);
    #[unroll]
    for token in 0..ADJOINT_TOKENS {
        sums[token] = 0.0;
    }
    for row in 0..rows {
        let weight = packed.dequantize::<f32>((first_weight_row + row) * columns + column);
        #[unroll]
        for t in 0..ADJOINT_TOKENS {
            let token = first_token + t;
            if token < tokens {
                sums[t] += grad[token * rows + row] * weight;
            }
        }
    }
    #[unroll]
    for t in 0..ADJOINT_TOKENS {
        let token = first_token + t;
        if token < tokens {
            output[token * columns + column] = sums[t];
        }
    }
}

/// Compute the dense weight gradient dY^T X for an adapter factor.
#[cube(launch_unchecked)]
pub(crate) fn weight_gradient(
    grad: &Tensor<f32>,
    input: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
) {
    let index = ABSOLUTE_POS as usize;
    if index < output.len() {
        let row = index / columns;
        let column = index % columns;
        let mut sum = 0.0f32;
        for token in 0..grad.shape(0) {
            sum += grad[token * rows + row] * input[token * columns + column];
        }
        output[index] = sum;
    }
}
