//! Word-addressed GGUF projections for WebGPU via CubeCL.
//! Neither shader-f16, 8-bit storage nor subgroup operations are required.
use anyhow::{Result, ensure};
use burn::{
    backend::{
        Dispatch, DispatchDevice, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Device, Int, Shape, Tensor as BurnTensor, TensorData},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use gguf_rs::GGMLType;

#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
pub(super) struct Packed {
    words: BurnTensor<1, Int>,
    rows: usize,
    cols: usize,
    q4: bool,
}

impl Packed {
    pub fn load(
        loader: &crate::GgufLoader,
        key: &str,
        device: &Device,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Self>> {
        if !matches!(device.as_dispatch(), DispatchDevice::Cube(_)) {
            return Ok(None);
        }
        let info = loader.tensor_info(key)?;
        let q4 = match GGMLType::try_from(info.kind) {
            Ok(GGMLType::Q4_K) => true,
            Ok(GGMLType::Q8_0) => false,
            _ => return Ok(None),
        };
        ensure!(
            info.shape == [cols as u64, rows as u64],
            "invalid packed matrix {key}"
        );
        // packed_tensor_bytes checks block alignment and the full byte range.
        let bytes = loader.packed_tensor_bytes(key)?;
        let data: Vec<i32> = bytes
            .chunks(4)
            .map(|chunk| {
                let mut word = [0; 4];
                word[..chunk.len()].copy_from_slice(chunk);
                i32::from_le_bytes(word)
            })
            .collect();
        let len = data.len();
        let words = BurnTensor::from_data(TensorData::new(data, [len]), (device, DType::I32));
        Ok(Some(Self {
            words,
            rows,
            cols,
            q4,
        }))
    }

    #[cfg(all(feature = "online", target_arch = "wasm32"))]
    pub fn unpack(&self) -> BurnTensor<2> {
        BurnTensor::from_dispatch(Dispatch::nano_unpack(
            self.words.clone().into_dispatch(),
            self.rows,
            self.cols,
            self.q4,
        ))
    }
    pub fn project(&self, x: BurnTensor<2>) -> BurnTensor<2> {
        assert_eq!(x.dims()[1], self.cols);
        BurnTensor::from_dispatch(Dispatch::nano_packed(
            x.into_dispatch(),
            self.words.clone().into_dispatch(),
            self.rows,
            self.cols,
            self.q4,
        ))
    }

    pub fn current(&self, state: &BurnTensor<1, Int>, rows: usize) -> BurnTensor<2> {
        BurnTensor::from_dispatch(Dispatch::nano_current(
            self.words.clone().into_dispatch(),
            state.clone().into_dispatch(),
            rows,
            self.cols,
            self.q4,
        ))
    }

    pub fn embedding(&self, row: usize) -> Result<BurnTensor<2>> {
        ensure!(row < self.rows, "invalid Nano token {row}");
        Ok(BurnTensor::from_dispatch(Dispatch::nano_row(
            self.words.clone().into_dispatch(),
            row,
            self.cols,
            self.q4,
        )))
    }
}

#[backend_extension(Cube)]
trait WordBackend: burn::backend::Backend {
    fn nano_unpack(words: IntTensor<Self>, rows: usize, cols: usize, q4: bool)
    -> FloatTensor<Self>;
    fn nano_attention_product(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        transpose: bool,
    ) -> FloatTensor<Self>;
    fn nano_packed(
        x: FloatTensor<Self>,
        words: IntTensor<Self>,
        rows: usize,
        cols: usize,
        q4: bool,
    ) -> FloatTensor<Self>;
    fn nano_current(
        words: IntTensor<Self>,
        state: IntTensor<Self>,
        rows: usize,
        cols: usize,
        q4: bool,
    ) -> FloatTensor<Self>;
    fn nano_row(words: IntTensor<Self>, row: usize, cols: usize, q4: bool) -> FloatTensor<Self>;
}

fn output(words: &CubeTensor, rows: usize, cols: usize) -> CubeTensor {
    CubeTensor::new_contiguous(
        words.client.clone(),
        words.device.clone(),
        Shape::new([rows, cols]),
        words.client.empty(rows * cols * 4),
        DType::F32,
    )
}

impl WordBackend for CubeBackend {
    fn nano_unpack(words: CubeTensor, rows: usize, cols: usize, q4: bool) -> CubeTensor {
        let out = output(&words, rows, cols);
        // SAFETY: packed load validated the GGUF shape and byte range.
        unsafe {
            unpack::launch_unchecked(
                &out.client,
                CubeCount::new_1d((rows * cols).div_ceil(128) as u32),
                CubeDim::new_1d(128),
                words.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                q4,
            );
        }
        out
    }
    fn nano_attention_product(a: CubeTensor, b: CubeTensor, transpose: bool) -> CubeTensor {
        let a = into_contiguous(a);
        let b = into_contiguous(b);
        let heads = a.meta.shape()[0];
        let rows = a.meta.shape()[1];
        let inner = a.meta.shape()[2];
        let kv_heads = b.meta.shape()[0];
        assert!(kv_heads > 0 && heads.is_multiple_of(kv_heads));
        assert_eq!(inner, b.meta.shape()[if transpose { 2 } else { 1 }]);
        let groups = heads / kv_heads;
        let cols = b.meta.shape()[if transpose { 1 } else { 2 }];
        let size = heads * rows * cols;
        let out = CubeTensor::new_contiguous(
            a.client.clone(),
            a.device.clone(),
            Shape::new([heads, rows, cols]),
            a.client.empty(size * 4),
            DType::F32,
        );
        // SAFETY: both inputs are contiguous with matching contraction dimensions.
        // Each invocation writes one bounds-checked output element.
        unsafe {
            product::launch_unchecked(
                &out.client,
                CubeCount::new_1d(size.div_ceil(128) as u32),
                CubeDim::new_1d(128),
                a.into_tensor_arg(),
                b.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                rows,
                inner,
                cols,
                groups,
                transpose,
            );
        }
        out
    }

    fn nano_packed(
        x: CubeTensor,
        words: CubeTensor,
        rows: usize,
        cols: usize,
        q4: bool,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let tokens = x.meta.shape()[0];
        let out = output(&words, tokens, rows);
        let tile = if tokens == 1 { 1 } else { 8 };
        unsafe {
            project::launch_unchecked(
                &out.client,
                CubeCount::Static(rows.div_ceil(4) as u32, tokens.div_ceil(tile) as u32, 1),
                CubeDim::new_1d(128),
                x.into_tensor_arg(),
                words.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                tokens,
                rows,
                cols,
                q4,
                tile,
            );
        }
        out
    }

    fn nano_current(
        words: CubeTensor,
        state: CubeTensor,
        rows: usize,
        cols: usize,
        q4: bool,
    ) -> CubeTensor {
        let out = output(&words, rows, cols);
        unsafe {
            current::launch_unchecked(
                &out.client,
                CubeCount::Static(cols.div_ceil(128) as u32, rows as u32, 1),
                CubeDim::new_1d(128),
                words.into_tensor_arg(),
                state.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                q4,
            );
        }
        out
    }

    fn nano_row(words: CubeTensor, row: usize, cols: usize, q4: bool) -> CubeTensor {
        let out = output(&words, 1, cols);
        unsafe {
            embedding::launch_unchecked(
                &out.client,
                CubeCount::new_1d(cols.div_ceil(128) as u32),
                CubeDim::new_1d(128),
                words.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                row * cols,
                q4,
            );
        }
        out
    }
}

#[cube]
fn byte(words: &Tensor<u32>, p: usize) -> u32 {
    (words[p / 4] >> u32::cast_from((p % 4) * 8)) & 255
}

// GGUF scales are finite binary16. Rebase the normal exponent and handle
// subnormals as multiples of 2^-24 without requiring half-precision math.
#[cube]
fn scale(words: &Tensor<u32>, p: usize) -> f32 {
    let bits = (words[p / 4] >> u32::cast_from((p % 4) * 8)) & 65535;
    let mag = bits & 32767;
    let normal = f32::reinterpret((mag << 13) + 0x38000000u32);
    let value = select(
        mag < 1024,
        f32::cast_from(mag) * 0.000000059604644775390625f32,
        normal,
    );
    select(bits >= 32768, -value, value)
}

#[cube]
fn weight(words: &Tensor<u32>, index: usize, #[comptime] q4: bool) -> f32 {
    if comptime!(q4) {
        let start = index / 256 * 144;
        let group = index % 256 / 32;
        let g = group % 4;
        let a = byte(words, start + 4 + g);
        let b = byte(words, start + 8 + g);
        let c = byte(words, start + 12 + g);
        let s = select(group < 4, a & 63, (c & 15) | ((a >> 6) << 4));
        let m = select(group < 4, b & 63, (c >> 4) | ((b >> 6) << 4));
        let pair = byte(words, start + 16 + group / 2 * 32 + index % 32);
        let code = (pair >> u32::cast_from(group % 2 * 4)) & 15;
        scale(words, start) * f32::cast_from(s) * f32::cast_from(code)
            - scale(words, start + 2) * f32::cast_from(m)
    } else {
        let start = index / 32 * 34;
        let code = byte(words, start + 2 + index % 32);
        scale(words, start) * (f32::cast_from(code ^ 128) - 128.0)
    }
}

#[cube(launch_unchecked)]
fn embedding(words: &Tensor<u32>, out: &mut Tensor<f32>, start: usize, #[comptime] q4: bool) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        out[i] = weight(words, start + i, q4);
    }
}

// Four output rows per workgroup. Decode a weight once per tile and
// reuse it across audio frames. All lanes reach the shared-memory barrier.
#[cube(launch_unchecked)]
fn project(
    x: &Tensor<f32>,
    words: &Tensor<u32>,
    out: &mut Tensor<f32>,
    tokens: usize,
    rows: usize,
    cols: usize,
    #[comptime] q4: bool,
    #[comptime] tile: usize,
) {
    let unit = UNIT_POS_X as usize;
    let lane = unit % 32;
    let row = CUBE_POS_X as usize * 4 + unit / 32;
    let first = CUBE_POS_Y as usize * tile;
    let mut sums = Array::<f32>::new(tile);
    #[unroll]
    for t in 0..tile {
        sums[t] = 0.0;
    }
    if row < rows {
        for col in range_stepped(lane, cols, 32usize) {
            let w = weight(words, row * cols + col, q4);
            #[unroll]
            for t in 0..tile {
                if first + t < tokens {
                    sums[t] += w * x[(first + t) * cols + col];
                }
            }
        }
    }
    let mut partial = Shared::<[f32]>::new_slice(128 * tile);
    #[unroll]
    for t in 0..tile {
        partial[t * 128 + unit] = sums[t];
    }
    sync_cube();
    if lane < tile && first + lane < tokens && row < rows {
        let start = lane * 128 + unit / 32 * 32;
        let mut sum = 0.0f32.runtime();
        #[unroll]
        for i in 0..32usize {
            sum += partial[start + i];
        }
        out[(first + lane) * rows + row] = sum;
    }
}

#[cube(launch_unchecked)]
fn current(words: &Tensor<u32>, state: &Tensor<i32>, out: &mut Tensor<f32>, #[comptime] q4: bool) {
    let i = ABSOLUTE_POS_X as usize;
    let row = CUBE_POS_Y as usize;
    let cols = out.shape(1);
    let token = usize::cast_from(state[usize::cast_from(state[0]) + 1 + row]);
    if i < cols {
        out[row * cols + i] = weight(words, token * cols + i, q4);
    }
}

pub(super) fn attention_product(
    a: BurnTensor<3>,
    b: BurnTensor<3>,
    transpose: bool,
) -> BurnTensor<3> {
    BurnTensor::from_dispatch(Dispatch::nano_attention_product(
        a.into_dispatch(),
        b.into_dispatch(),
        transpose,
    ))
}

#[cube(launch_unchecked)]
fn product(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: usize,
    inner: usize,
    cols: usize,
    groups: usize,
    #[comptime] transpose: bool,
) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        let row = i / cols;
        let col = i % cols;
        // Adjacent query heads share a KV head in grouped-query attention.
        let base = row / rows / groups * inner * cols;
        let mut sum = 0.0f32.runtime();
        for j in 0..inner {
            let k = if comptime!(transpose) {
                col * inner + j
            } else {
                j * cols + col
            };
            sum += a[row * inner + j] * b[base + k];
        }
        out[i] = sum;
    }
}

#[cube(launch_unchecked)]
fn unpack(words: &Tensor<u32>, out: &mut Tensor<f32>, #[comptime] q4: bool) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        out[i] = weight(words, i, q4);
    }
}
