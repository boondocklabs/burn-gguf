//! Shared device bindings for IQ codebooks. Offset units are 32-bit words.

use crate::loader::{
    extra_grids::{IQ2XS as IQ2XS_GRID, IQ3S as IQ3S_GRID},
    iq_tables::{IQ2S_GRID, IQ2XXS_GRID, IQ3XXS_GRID},
    iq1_grid::IQ1_GRID,
};
use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use std::sync::Mutex;

pub(crate) const IQ2XXS: usize = 2 * IQ1_GRID.as_slice().len();
pub(super) const IQ2S: usize = IQ2XXS + 2 * IQ2XXS_GRID.as_slice().len();
pub(crate) const IQ3XXS: usize = IQ2S + 2 * IQ2S_GRID.as_slice().len();
pub(super) const IQ2XS: usize = IQ3XXS + IQ3XXS_GRID.as_slice().len();
pub(super) const IQ3S: usize = IQ2XS + 2 * IQ2XS_GRID.as_slice().len();

static TABLES: Mutex<Vec<CubeTensor>> = Mutex::new(Vec::new());

#[cfg(feature = "vulkan")]
pub(crate) fn release_device_tables(device: &cubecl::Device) {
    TABLES
        .lock()
        .expect("GGUF tables lock")
        .retain(|table| &table.device != device);
}

/// Little-endian lookup tables used by the packed GGUF IQ decoders.
pub fn packed_iq_codebooks() -> Vec<u8> {
    IQ1_GRID
        .iter()
        .chain(IQ2XXS_GRID.iter())
        .chain(IQ2S_GRID.iter())
        .flat_map(|v| v.to_le_bytes())
        .chain(IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes()))
        .chain(IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()))
        .chain(IQ3S_GRID.iter().flat_map(|v| v.to_le_bytes()))
        .collect()
}

pub fn tables(input: &CubeTensor) -> CubeTensor {
    let mut tables = TABLES.lock().expect("GGUF tables lock");
    if let Some(table) = tables
        .iter()
        .find(|table| table.client.service_id() == input.client.service_id())
    {
        return table.clone();
    }
    let bytes = packed_iq_codebooks();
    let handle = input
        .client
        .memory_persistent_allocation(&bytes, |bytes| input.client.create_from_slice(bytes));
    // Finish the one-time upload before publishing the handle to other callers.
    input
        .client
        .read_one(handle.clone())
        .expect("GGUF table upload");
    let table = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        Shape::new([bytes.len() / 4]),
        handle,
        DType::U32,
    );
    tables.push(table.clone());
    table
}

#[cube]
pub(super) fn lookup_byte(tables: &Tensor<u32>, index: usize, lane: usize) -> u32 {
    (tables[index + lane / 4] >> u32::cast_from((lane % 4) * 8)) & 255
}

#[cube]
pub(super) fn signed_grid_value(word: u32, signs: u32, scale: f32, lane: usize) -> f32 {
    let code = (word >> u32::cast_from(lane * 8)) & 255;
    let value = scale * f32::cast_from(code);
    select((signs >> u32::cast_from(lane)) & 1 == 0, value, -value)
}

#[cube]
pub(super) fn signed_grid4<T: Float>(word: u32, signs: u32, scale: f32) -> Vector<T, Const<4>> {
    let mut values = Vector::<T, Const<4>>::empty();
    #[unroll]
    for lane in 0usize..4 {
        values.insert(
            lane,
            T::cast_from(signed_grid_value(word, signs, scale, lane)),
        );
    }
    values
}

#[cube]
pub(crate) fn sign_pattern(bits: u32) -> u32 {
    let bits = bits & 127;
    // The eighth sign is the parity of the seven stored bits.
    let p = bits ^ (bits >> 4);
    let p = p ^ (p >> 2);
    let p = p ^ (p >> 1);
    bits | ((p & 1) << 7)
}
