use crate::{GgufLoader, PackedWeight};
use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use gguf_rs::writer::{GGUFWriter, TensorInfo};
use std::{collections::BTreeMap, path::Path};

pub(super) fn save(path: &Path, arch: &str, weights: &[(String, PackedWeight)]) -> Result<()> {
    ensure!(!weights.is_empty(), "no adapters to save");
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = GGUFWriter::new(temporary.path(), 3)?;
    writer.add_metadata("general.architecture", arch);
    writer.add_metadata(&format!("{arch}.scaling"), "alpha = rank; scale = 1");
    for (name, weight) in weights {
        let [_, output, input] = weight.shape();
        writer.add_tensor(TensorInfo {
            name: name.clone(),
            shape: vec![input as u64, output as u64],
            dtype: 0,
        });
    }
    writer.write()?;
    for (i, (_, weight)) in weights.iter().enumerate() {
        writer.write_tensor_data(i, &weight.gguf_bytes()?)?;
    }
    writer.finalize()?;
    drop(writer);
    temporary.persist(path)?;
    Ok(())
}
pub(super) fn load(
    path: &Path,
    arch: &str,
    expected: Vec<(String, PackedWeight)>,
    device: &Device,
) -> Result<BTreeMap<String, PackedWeight>> {
    let loader = GgufLoader::open(path.to_str().context("invalid adapter checkpoint path")?)?;
    ensure!(
        loader
            .model()
            .metadata()
            .get("general.architecture")
            .and_then(|v| v.as_str())
            == Some(arch),
        "wrong adapter architecture"
    );
    ensure!(
        !expected.is_empty() && loader.model().tensors().len() == expected.len(),
        "adapter tensor count mismatch"
    );
    let mut proposed = BTreeMap::new();
    for (name, original) in expected {
        let weight = loader.tensor_gpu(&name, device)?;
        ensure!(
            weight.shape() == original.shape() && weight.ggml_type() == 0,
            "adapter shape/type mismatch: {name}"
        );
        proposed.insert(name, weight.require_grad());
    }
    Ok(proposed)
}
