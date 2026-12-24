use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::{self, File},
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Entry {
    file: usize,
    range: Range<usize>,
    shape: Vec<usize>,
    dtype: Dtype,
}
/// Immutable, lazy, file-backed tensor views. Expert and PLE tables are never
/// copied into an in-memory checkpoint on open.
#[derive(Clone)]
pub struct Weights {
    maps: Arc<[Mmap]>,
    pub(super) dense_mode: crate::packed::TensorCoreMode,
    pub(super) gguf: Option<crate::GgufLoader>,
    index: Arc<HashMap<String, Entry>>,
    pub config: Value,
    pub(super) bf16_projections: bool,
    packed: Option<Arc<PackedCache>>,
}
struct PackedCache {
    dir: PathBuf,
    shards: Vec<u64>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}
impl Weights {
    pub(super) fn from_gguf(loader: &crate::GgufLoader) -> Result<Self> {
        let config: Value = serde_json::from_str(
            loader
                .model()
                .metadata()
                .get("qwen4.config")
                .and_then(Value::as_str)
                .context("missing qwen4.config")?,
        )?;
        ensure!(
            config["text_config"]["model_type"] == "qwen4_moe_text",
            "expected Qwen4 MoE"
        );
        Ok(Self {
            dense_mode: crate::packed::TensorCoreMode::Prefill,
            gguf: Some(loader.clone()),
            maps: Arc::default(),
            index: Arc::default(),
            config,
            bf16_projections: false,
            packed: None,
        })
    }
    pub(super) fn contains(&self, key: &str) -> bool {
        match &self.gguf {
            Some(loader) => loader.tensor_info(key).is_ok(),
            None => self.index.contains_key(key),
        }
    }
    pub(super) fn hidden(&self) -> usize {
        // Both model loaders validate hidden_size before building layers.
        self.config["text_config"]["hidden_size"].as_u64().unwrap() as usize
    }
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with_cache(dir, None)
    }

    pub(super) fn open_with_cache(dir: &Path, packed: Option<&Path>) -> Result<Self> {
        let config: Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            config["text_config"]["model_type"] == "qwen4_exp_text",
            "expected Flash-Next"
        );
        let manifest: Value =
            serde_json::from_reader(File::open(dir.join("model.safetensors.index.json"))?)?;
        let mut shards = std::collections::BTreeSet::new();
        for path in manifest["weight_map"]
            .as_object()
            .context("missing index")?
            .values()
        {
            let name = path.as_str().context("invalid shard")?;
            ensure!(
                Path::new(name).file_name() == Some(name.as_ref()),
                "invalid shard filename"
            );
            shards.insert(name);
        }
        let mut packed = packed.and_then(|dir| match fs::create_dir_all(dir) {
            Ok(()) => Some(PackedCache {
                dir: dir.to_owned(),
                shards: Vec::new(),
                hits: AtomicUsize::new(0),
                misses: AtomicUsize::new(0),
            }),
            Err(error) => {
                eprintln!(
                    "cannot create Flash-Next packed cache {}: {error}",
                    dir.display()
                );
                None
            }
        });
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for shard in shards {
            // Checkpoint shards must remain immutable while mapped.
            let path = dir.join(shard);
            let file = File::open(&path)?;
            if let Some(cache) = &mut packed {
                let metadata = file.metadata()?;
                let mut hash = DefaultHasher::new();
                path.canonicalize()?.hash(&mut hash);
                metadata.len().hash(&mut hash);
                metadata.modified()?.hash(&mut hash);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    (
                        metadata.dev(),
                        metadata.ino(),
                        metadata.ctime(),
                        metadata.ctime_nsec(),
                    )
                        .hash(&mut hash);
                }
                cache.shards.push(hash.finish());
            }
            let map = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&map)?;
            for (name, t) in tensors.tensors() {
                let begin = t.data().as_ptr() as usize - map.as_ptr() as usize;
                ensure!(
                    index
                        .insert(
                            name,
                            Entry {
                                file: maps.len(),
                                range: begin..begin + t.data().len(),
                                shape: t.shape().to_vec(),
                                dtype: t.dtype()
                            }
                        )
                        .is_none(),
                    "duplicate tensor"
                );
            }
            maps.push(map);
        }
        Ok(Self {
            dense_mode: crate::packed::TensorCoreMode::Off,
            gguf: None,
            maps: maps.into(),
            index: Arc::new(index),
            config,
            bf16_projections: false,
            packed: packed.map(Arc::new),
        })
    }
    fn entry(&self, key: &str) -> Result<&Entry> {
        self.index
            .get(key)
            .with_context(|| format!("missing {key}"))
    }
    pub fn shape(&self, key: &str) -> Result<&[usize]> {
        Ok(&self.entry(key)?.shape)
    }
    pub fn raw(&self, key: &str, dtype: Dtype) -> Result<&[u8]> {
        let e = self.entry(key)?;
        ensure!(e.dtype == dtype, "unexpected dtype for {key}");
        Ok(&self.maps[e.file][e.range.clone()])
    }

    #[cfg(unix)]
    pub(super) fn lock_tensors<'a>(
        &self,
        keys: impl Iterator<Item = &'a str>,
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] reserve_bytes: u64,
    ) -> Result<u64> {
        let files = keys
            .map(|key| Ok(self.entry(key)?.file))
            .collect::<Result<std::collections::BTreeSet<_>>>()?;
        let bytes: u64 = files.iter().map(|&i| self.maps[i].len() as u64).sum();
        #[cfg(target_os = "linux")]
        {
            let info = fs::read_to_string("/proc/meminfo")?;
            let available = info
                .lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))
                .and_then(|line| line.split_whitespace().next())
                .context("missing available RAM")?
                .parse::<u64>()?
                * 1024;
            ensure!(
                available >= bytes.saturating_add(reserve_bytes),
                "pinning n-gram shards needs {} MiB plus {} MiB of headroom, {} MiB available",
                bytes >> 20,
                reserve_bytes >> 20,
                available >> 20
            );
        }
        for i in files {
            let map = &self.maps[i];
            map.advise(memmap2::Advice::Sequential)?;
            map.lock().context("pin n-gram weight shard")?;
            // Verify the index can take a first lookup without faulting in a
            // file-backed page. Linux can reserve the lock before populating it.
            for page in map.chunks(4096) {
                std::hint::black_box(page[0]);
            }
            map.advise(memmap2::Advice::Random)?;
        }
        Ok(bytes)
    }
    pub(super) fn q4_0(&self, key: &str, columns: usize) -> Result<Vec<u8>> {
        let raw = self.raw(key, Dtype::BF16)?;
        use crate::quantized_format::gguf::{Q4_0, quantize_bf16_rows};
        let pack = || quantize_bf16_rows::<Q4_0>(raw, columns);
        let Some(cache) = &self.packed else {
            return pack();
        };
        let e = self.entry(key)?;
        let mut hash = DefaultHasher::new();
        (cache.shards[e.file], key, &e.range, &e.shape).hash(&mut hash);
        // Bump this version when generating different packed bytes from the same source.
        let path = cache.dir.join(format!("q4_0-v1-{:016x}", hash.finish()));
        let expected = raw.len() / 64 * 18;
        if let Ok(meta) = fs::metadata(&path)
            && meta.len() == expected as u64
            && let Ok(data) = fs::read(&path)
            && data.len() == expected
        {
            cache.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(data);
        }
        cache.misses.fetch_add(1, Ordering::Relaxed);
        let data = pack()?;
        let persist = || -> Result<()> {
            let mut tmp = tempfile::NamedTempFile::new_in(&cache.dir)?;
            tmp.write_all(&data)?;
            tmp.persist(&path)?;
            Ok(())
        };
        if let Err(error) = persist() {
            eprintln!("cannot save packed tensor {key}: {error:#}");
        }
        Ok(data)
    }

    pub(super) fn log_packed_cache(&self) {
        if let Some(cache) = &self.packed {
            eprintln!(
                "flash_next_q4_cache hits={} misses={}",
                cache.hits.load(Ordering::Relaxed),
                cache.misses.load(Ordering::Relaxed)
            );
        }
    }

    pub fn ints(&self, key: &str) -> Result<Vec<u64>> {
        let data = if let Some(loader) = &self.gguf {
            ensure!(
                loader.tensor_info(key)?.kind == gguf_rs::GGMLType::I64 as u32,
                "expected I64 {key}"
            );
            loader.packed_tensor_bytes(key)?
        } else {
            self.raw(key, Dtype::I64)?
        };
        Ok(data
            .chunks_exact(8)
            .map(|v| u64::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
    pub fn values(&self, key: &str) -> Result<Vec<f32>> {
        if let Some(loader) = &self.gguf {
            ensure!(
                loader.tensor_info(key)?.kind == gguf_rs::GGMLType::F32 as u32,
                "expected F32 {key}"
            );
            return Ok(loader.tensor(key)?.try_to_vec::<f32>()?);
        }
        Ok(decode(self.raw(key, Dtype::BF16)?))
    }
}
pub fn decode(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
        .collect()
}
