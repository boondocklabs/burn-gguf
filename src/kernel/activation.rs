use cubecl::prelude::*;

/// Activation storage for packed projections. The kernel chooses the load
/// type independently of the input layout and the accumulator.
#[cube]
pub trait ActivationInput: LaunchArg + Send + Sync {
    fn load<T: Float>(input: &Self, index: usize) -> T;
}

/// A contiguous tensor of scalar activations.
#[derive(CubeType, CubeLaunch)]
pub struct DenseActivations<F: Scalar> {
    values: &'static Tensor<F>,
}

impl<F: Scalar> From<TensorArg> for DenseActivationsLaunch<F> {
    fn from(values: TensorArg) -> Self {
        Self::new(values)
    }
}

#[cube]
impl<F: Scalar> ActivationInput for DenseActivations<F> {
    fn load<T: Float>(input: &Self, index: usize) -> T {
        T::cast_from(input.values[index])
    }
}

const Q8_BLOCK_SIZE: usize = 32;

/// Contiguous signed activation values with one FP32 scale per 32 values.
/// Blocks follow the logical element order across the tensor.
#[derive(CubeType, CubeLaunch)]
pub struct Q8Activations {
    values: &'static Tensor<i8>,
    scales: &'static Tensor<f32>,
}

impl Q8Activations {
    /// Bind one scale for each block of 32 signed values, including a tail block.
    pub fn from_bindings(values: TensorArg, scales: TensorArg) -> Q8ActivationsLaunch {
        Q8ActivationsLaunch::new(values, scales)
    }
}

#[cube]
impl ActivationInput for Q8Activations {
    fn load<T: Float>(input: &Self, index: usize) -> T {
        let value = f32::cast_from(input.values[index]);
        T::cast_from(value * input.scales[index / Q8_BLOCK_SIZE])
    }
}
