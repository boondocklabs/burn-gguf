use super::*;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    North,
    Identity,
    Qwen4,
}

#[derive(Clone, Copy, Deserialize, clap::ValueEnum)]
#[value(rename_all = "verbatim")]
#[allow(non_camel_case_types)]
pub enum Format {
    BF16,
    Q8_0,
    Q4_0,
    Q4_K,
    Q2_K,
}
impl Format {
    pub fn kind(self) -> GGMLType {
        match self {
            Self::BF16 => GGMLType::BF16,
            Self::Q8_0 => GGMLType::Q8_0,
            Self::Q4_0 => GGMLType::Q4_0,
            Self::Q4_K => GGMLType::Q4_K,
            Self::Q2_K => GGMLType::Q2_K,
        }
    }
    fn file_type(self) -> u32 {
        match self {
            Self::BF16 => 32,
            Self::Q8_0 => 7,
            Self::Q4_0 => 2,
            Self::Q4_K => 14,
            Self::Q2_K => 10,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub detect: String,
    #[serde(default)]
    pub required_shapes: BTreeMap<String, Vec<usize>>,
    pub layout: Layout,
    pub matrix: Format,
    pub experts: Option<Format>,
    #[serde(default)]
    skip_prefixes: Vec<String>,
    #[serde(default)]
    skip_suffixes: Vec<String>,
    #[serde(default)]
    flatten_suffixes: Vec<String>,
    #[serde(default)]
    float_suffixes: Vec<String>,
    #[serde(default)]
    i64_tensors: Vec<String>,
    #[serde(default)]
    files: BTreeMap<String, String>,
    metadata: BTreeMap<String, Value>,
}
impl Profile {
    pub const BUILTINS: &[(&str, &str)] = &[
        (
            "qwen4-35b-a3b",
            include_str!("../../../profiles/qwen4-35b-a3b.json"),
        ),
        (
            "north-mini-code",
            include_str!("../../../profiles/north-mini-code.json"),
        ),
        (
            "north-mini-code-dspark",
            include_str!("../../../profiles/north-mini-code-dspark.json"),
        ),
        (
            "transcribe-2-nano",
            include_str!("../../../profiles/transcribe-2-nano.json"),
        ),
    ];
    pub fn select(requested: Option<&str>, names: &BTreeMap<String, String>) -> Result<Self> {
        let p: Self = if let Some(name) = requested {
            if let Some((_, json)) = Self::BUILTINS.iter().find(|(id, _)| *id == name) {
                serde_json::from_str(json)?
            } else {
                serde_json::from_reader(
                    File::open(name).with_context(|| format!("unknown profile or file {name}"))?,
                )?
            }
        } else {
            let mut selected = None;
            for (id, json) in Self::BUILTINS {
                let profile: Self = serde_json::from_str(json)?;
                if names.contains_key(&profile.detect) {
                    ensure!(
                        selected.is_none(),
                        "ambiguous checkpoint, specify --profile"
                    );
                    eprintln!("Selected profile {id}");
                    selected = Some(profile);
                }
            }
            selected.context("no matching profile, use --list-profiles or specify --profile")?
        };
        ensure!(
            names.contains_key(&p.detect),
            "profile requires {}",
            p.detect
        );
        ensure!(
            p.metadata
                .get("general.architecture")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "missing general.architecture"
        );
        ensure!(
            (p.layout != Layout::Identity) == p.experts.is_some(),
            "north and qwen4 layouts require an experts format"
        );
        Ok(p)
    }
    pub fn skip(&self, name: &str) -> bool {
        self.skip_prefixes.iter().any(|s| name.starts_with(s))
            || self.skip_suffixes.iter().any(|s| name.ends_with(s))
    }
    pub fn shape(&self, name: &str, shape: &[usize]) -> Result<Vec<u64>> {
        let mut shape: Vec<_> = shape.iter().rev().map(|&x| x as u64).collect();
        if self.flatten_suffixes.iter().any(|s| name.ends_with(s)) {
            ensure!(
                shape.len() == 3 && shape[0] == 1,
                "expected pointwise convolution {name}"
            );
            shape.remove(0);
        }
        ensure!(
            (1..=4).contains(&shape.len()) && !shape.contains(&0),
            "invalid shape for {name}"
        );
        Ok(shape)
    }
    pub fn expert_count(&self) -> Result<usize> {
        let n = self
            .metadata
            .get("cohere2moe.expert_count")
            .and_then(Value::as_u64)
            .context("missing cohere2moe.expert_count")?;
        Ok(n.try_into()?)
    }
    pub fn expert(&self, name: &str) -> bool {
        self.layout == Layout::North && name.ends_with("_exps.weight")
    }
    pub fn kind(&self, name: &str, shape: &[u64]) -> GGMLType {
        if self.i64_tensors.iter().any(|key| key == name) {
            return GGMLType::I64;
        }
        // Qwen 4 stores fused expert stacks directly in each shard.
        if self.layout == Layout::Qwen4 {
            if name.contains(".mlp.experts.") {
                return self.experts.unwrap().kind();
            }
            // The CPU lookup reads each 128-element row as four Q8 blocks.
            if name.contains(".ple_embedding.ngram_embedding.") {
                return GGMLType::Q8_0;
            }
        }
        if self.expert(name) {
            return self.experts.unwrap().kind();
        }
        let kind = self.matrix.kind();
        if shape.len() == 2
            && !self.float_suffixes.iter().any(|s| name.ends_with(s))
            && shape[0].is_multiple_of(kind.block_layout().unwrap().0 as u64)
        {
            kind
        } else {
            GGMLType::F32
        }
    }
    pub fn entries(&self, dir: &Path) -> Result<Vec<Vec<u8>>> {
        let mut values = self.metadata.clone();
        for (key, file) in &self.files {
            // Profiles may embed assets from checkpoint subdirectories.
            ensure!(
                !file.is_empty()
                    && Path::new(file)
                        .components()
                        .all(|part| matches!(part, std::path::Component::Normal(_))),
                "expected a relative checkpoint asset path"
            );
            let text =
                fs::read_to_string(dir.join(file)).with_context(|| format!("read {file}"))?;
            ensure!(
                values.insert(key.clone(), text.into()).is_none(),
                "duplicate metadata {key}"
            );
        }
        for (key, value) in [
            ("general.quantized_by", Value::from("burn-gguf")),
            (
                "general.file_type",
                self.experts.unwrap_or(self.matrix).file_type().into(),
            ),
            ("general.quantization_version", 2u32.into()),
        ] {
            ensure!(
                values.insert(key.into(), value).is_none(),
                "reserved metadata {key}"
            );
        }
        values
            .iter()
            .map(|(k, v)| entry(k, v).with_context(|| format!("encode metadata {k}")))
            .collect()
    }
}

fn entry(key: &str, value: &Value) -> Result<Vec<u8>> {
    ensure!(key != "general.alignment", "alignment is fixed at 32");
    let mut out = Vec::new();
    string(&mut out, key)?;
    match value {
        Value::String(s) => {
            out.extend(8u32.to_le_bytes());
            string(&mut out, s)?;
        }
        Value::Number(n) if n.is_u64() => {
            out.extend(4u32.to_le_bytes());
            out.extend(u32::try_from(n.as_u64().unwrap())?.to_le_bytes());
        }
        Value::Number(n) if n.is_f64() => {
            out.extend(6u32.to_le_bytes());
            let f = n.as_f64().unwrap() as f32;
            ensure!(f.is_finite(), "float out of range");
            out.extend(f.to_le_bytes());
        }
        Value::Bool(b) => {
            out.extend(7u32.to_le_bytes());
            out.push(*b as u8);
        }
        Value::Array(a) => {
            out.extend(9u32.to_le_bytes());
            out.extend(7u32.to_le_bytes());
            out.extend((a.len() as u64).to_le_bytes());
            for flag in a {
                out.push(flag.as_bool().context("expected a boolean array")? as u8);
            }
        }
        _ => bail!("expected a string, u32, f32, bool or bool array"),
    }
    Ok(out)
}
