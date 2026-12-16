//! Experimental Metal uploads through native read-only mmap source buffers.
//! Destination weights are still ordinary, writable CubeCL allocations.
use crate::PackedWeight;
use burn::tensor::Device;
use burn_cubecl::{CubeDevice, tensor::CubeTensor};
use cubecl::wgpu::{
    AutoCompiler, Metal, RuntimeOptions, WgpuBackend, WgpuDevice, WgpuServer, WgpuSetup,
    try_init_setup, wgpu,
};
use objc2_metal::{MTLDevice, MTLResourceOptions};
use std::{
    collections::HashMap,
    ops::Range,
    ptr::NonNull,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};
// Stack-owned queues in tests are gone once their owning process exits. Keep
// at most one registered setup per device. The TUI creates one device.
static SETUP: Mutex<Option<(Device, Arc<UploadQueue>)>> = Mutex::new(None);
static JOBS: std::sync::LazyLock<Mutex<HashMap<usize, Upload>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT: AtomicUsize = AtomicUsize::new(1);
static BYTES_BLITTED: AtomicU64 = AtomicU64::new(0);

/// Bytes copied from native mapped Metal sources during this process.
pub fn bytes_blitted() -> u64 {
    BYTES_BLITTED.load(Ordering::Relaxed)
}

const PAGE: usize = 16 * 1024;

struct UploadQueue {
    setup: WgpuSetup,
    pending: Mutex<(u64, Option<wgpu::SubmissionIndex>)>,
}

impl UploadQueue {
    fn drain(&self, index: wgpu::SubmissionIndex) -> anyhow::Result<()> {
        self.setup.device.poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(30)),
        })?;
        Ok(())
    }

    fn submitted(&self, len: u64, index: wgpu::SubmissionIndex) {
        let limit = 256 * 1024 * 1024;
        let mut pending = self.pending.lock().unwrap();
        pending.0 += len;
        pending.1 = Some(index);
        if pending.0 >= limit {
            let (_, latest) = std::mem::take(&mut *pending);
            self.drain(latest.unwrap())
                .expect("finish bounded Metal blit batch");
        }
    }
}

/// Wait for the last external queue submission before reporting model readiness.
pub fn finish(device: &Device) -> anyhow::Result<()> {
    let queue = SETUP
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|(d, q)| (d == device).then(|| q.clone()));
    if let Some(queue) = queue {
        let (_, latest) = std::mem::take(&mut *queue.pending.lock().unwrap());
        if let Some(latest) = latest {
            queue.drain(latest)?;
        }
    }
    Ok(())
}

struct Upload {
    queue: Arc<UploadQueue>,
    pages: bytes::Bytes,
    offset: u64,
    len: u64,
}

/// Select the experimental path only when requested. Ordinary library
/// callers with their own devices keep the existing mapped upload path.
pub fn loading_device() -> Device {
    if std::env::var_os("BURN_GGUF_METAL_BLIT").is_some_and(|s| s == "1") {
        let mut registered = SETUP.lock().unwrap();
        if let Some((device, _)) = registered.as_ref() {
            return device.clone();
        }
        let selector = WgpuDevice::default().on(WgpuBackend::Metal);
        if let Ok(setup) = try_init_setup::<Metal>(&selector, RuntimeOptions::default()) {
            let device = Device::new(CubeDevice::Wgpu(selector));
            *registered = Some((
                device.clone(),
                Arc::new(UploadQueue {
                    setup,
                    pending: Mutex::new((0, None)),
                }),
            ));
            return device;
        }
    }
    Device::metal()
}

pub(crate) fn try_upload(
    mapping: bytes::Bytes,
    range: Range<usize>,
    desc: crate::packed::WeightDesc,
    device: &Device,
) -> Option<PackedWeight> {
    let Some(queue) = SETUP.lock().unwrap().as_ref().and_then(|(dev, setup)| {
        (dev == &device.clone().without_autodiff()).then(|| setup.clone())
    }) else {
        return None;
    };
    let len = range.len();
    let aligned = range.start / PAGE * PAGE;
    let end = range.end.next_multiple_of(PAGE);
    // Metal needs entire mapped pages and WebGPU copies require four-byte
    // alignment. Fall back for the file tail or non-conforming GGUF variants.
    if end > mapping.len() || len == 0 || len % 4 != 0 || range.start % 4 != 0 {
        return None;
    }
    let key = NEXT.fetch_add(1, Ordering::Relaxed);
    JOBS.lock().unwrap().insert(
        key,
        Upload {
            queue,
            pages: mapping.slice(aligned..end),
            offset: (range.start - aligned) as u64,
            len: len as u64,
        },
    );
    Some(PackedWeight::from_blit_upload(desc, device, key))
}

pub(crate) fn blit(dst: &CubeTensor, job: usize) {
    let Upload {
        queue,
        pages,
        offset,
        len,
    } = JOBS.lock().unwrap().remove(&job).expect("mmap upload job");
    let setup = &queue.setup;
    let target = dst
        .client
        .get_resource::<WgpuServer<AutoCompiler>>(dst.handle.clone())
        .expect("resolve Metal upload destination");
    let target = target.resource();
    assert!(target.size >= len);
    let page_len = pages.len();
    let pointer = NonNull::new(pages.as_ptr().cast_mut().cast()).expect("nonempty mapping");
    assert_eq!(pointer.as_ptr() as usize % PAGE, 0);
    // Retain the immutable mapping until the native source buffer is freed.
    let retained = pages.clone();
    let release = block2::RcBlock::new(move |_, _| {
        std::hint::black_box(&retained);
    });
    // SAFETY: setup is the same WGPU device/queue registered with CubeCL; the
    // pointer covers complete read-only pages, and the block keeps them alive.
    // This buffer is COPY_SRC only. No shader can write the file mapping.
    let source = unsafe {
        let native = setup
            .device
            .as_hal::<wgpu::hal::api::Metal>()
            .expect("Metal device");
        let raw = native
            .raw_device()
            .newBufferWithBytesNoCopy_length_options_deallocator(
                pointer,
                page_len,
                MTLResourceOptions::StorageModeShared,
                Some(&release),
            );
        drop(native);
        let Some(raw) = raw else {
            setup.queue.write_buffer(
                &target.buffer,
                target.offset,
                &pages[offset as usize..(offset + len) as usize],
            );
            queue.submitted(len, setup.queue.submit([]));
            return;
        };
        let hal = wgpu::hal::metal::Device::buffer_from_raw(raw, page_len as u64);
        setup
            .device
            .create_buffer_from_hal::<wgpu::hal::api::Metal>(
                hal,
                &wgpu::BufferDescriptor {
                    label: Some("GGUF mmap blit source"),
                    size: page_len as u64,
                    usage: wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
    };
    let mut encoder = setup
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("GGUF native Metal upload"),
        });
    encoder.copy_buffer_to_buffer(&source, offset, &target.buffer, target.offset, len);
    queue.submitted(len, setup.queue.submit([encoder.finish()]));
    BYTES_BLITTED.fetch_add(len, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::tests::{f32_bytes, fixture};
    use burn::tensor::{Int, Tensor};

    #[test]
    #[ignore = "requires Apple Metal and BURN_GGUF_METAL_BLIT=1"]
    fn mapped_blit_preserves_weights_after_loader_drop() {
        let device = loading_device();
        let before = bytes_blitted();
        let values: Vec<f32> = (0..32768)
            .map(|i| (i as i32 % 31 - 15) as f32 / 16.)
            .collect();
        let file = fixture(vec![
            ("values", vec![16384, 2], 0, f32_bytes(&values)),
            ("trailing", vec![16384, 2], 0, f32_bytes(&vec![0.; 32768])),
        ]);
        let weight = file.loader.tensor_gpu("values", &device).unwrap();
        drop(file);
        let actual = weight
            .embedding(Tensor::<2, Int>::from_data([[0, 1]], &device))
            .try_to_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(actual, values);
        assert_eq!(bytes_blitted() - before, 32768 * 4);
    }
}
