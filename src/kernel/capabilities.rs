//! Shared launch requirements for CubeCL kernels.
use burn::{backend::DispatchDevice, tensor::Device};
use cubecl::{client::Client, ir::features::Plane};

pub(crate) fn client(device: &Device) -> Option<Client> {
    match device.clone().without_autodiff().as_dispatch() {
        DispatchDevice::Cube(cube) => Some(cube.client()),
        _ => None,
    }
}

pub(crate) fn workgroup(client: &Client, threads: u32, shared_bytes: usize) -> bool {
    let hw = &client.properties().hardware;
    hw.max_units_per_cube.min(hw.max_cube_dim.0) >= threads
        && hw.max_shared_memory_size >= shared_bytes
}

pub(crate) fn fixed_plane(client: &Client) -> Option<usize> {
    let props = client.properties();
    let hw = &props.hardware;
    (hw.plane_size_min > 0
        && hw.plane_size_min == hw.plane_size_max
        && props.features.plane.contains(Plane::Ops))
    .then_some(hw.plane_size_max as usize)
}

/// Row reductions use one or more whole planes per 128-thread workgroup.
pub(crate) fn row_plane(device: &Device) -> Option<usize> {
    let client = client(device)?;
    fixed_plane(&client).filter(|p| matches!(p, 16 | 32 | 64) && workgroup(&client, 128, 0))
}

#[cfg(test)]
pub(crate) fn test_device() -> burn_cubecl::CubeDevice {
    let default = Device::default();
    let DispatchDevice::Cube(device) = default.as_dispatch() else {
        panic!("requires CubeCL")
    };
    device.clone()
}
