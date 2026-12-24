use anyhow::{Context, Result, bail, ensure};
use burn_gguf::quantized_format::gguf::{BF16, F32, GgufFormat, Q2_K, Q4_0, Q4_K, Q8_0};
use clap::Parser;
use gguf_rs::GGMLType;
mod profile;
use half::{bf16, f16};
use memmap2::Mmap;
use profile::{Layout, Profile};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(about = "Convert a safetensors checkpoint into a quantized GGUF")]
struct Args {
    /// Directory containing model.safetensors or model.safetensors.index.json
    #[arg(required_unless_present = "list_profiles")]
    checkpoint: Option<PathBuf>,
    /// Built-in profile name or JSON path (default: detect from tensor names)
    #[arg(long)]
    profile: Option<String>,
    /// Override the profile's matrix format. Expert stacks and FP32 exceptions are unchanged.
    #[arg(long, value_enum)]
    matrix: Option<profile::Format>,
    /// Show available built-in profiles
    #[arg(long, exclusive = true)]
    list_profiles: bool,
    /// Output GGUF path (must not exist)
    #[arg(short, long, required_unless_present = "list_profiles")]
    output: Option<PathBuf>,
}

type Packed = BTreeMap<String, BTreeMap<usize, (usize, String)>>;

fn gguf_name(name: &str) -> Result<(String, usize)> {
    match name {
        "model.embed_tokens.weight" => return Ok(("token_embd.weight".into(), 0)),
        "model.norm.weight" => return Ok(("output_norm.weight".into(), 0)),
        "lm_head.weight" => return Ok(("output.weight".into(), 0)),
        _ => {}
    }
    let tail = name
        .strip_prefix("model.layers.")
        .context("unknown North tensor prefix")?;
    let (layer, tail) = tail.split_once('.').context("missing North layer index")?;
    let _: usize = layer.parse()?;
    let (tail, expert, suffix) = if let Some(tail) = tail.strip_prefix("mlp.experts.") {
        let (expert, tail) = tail.split_once('.').context("missing North expert index")?;
        (tail, expert.parse()?, "_exps")
    } else {
        (tail.strip_prefix("mlp.").unwrap_or(tail), 0, "")
    };
    let field = match tail {
        "input_layernorm.weight" => "attn_norm",
        "self_attn.q_proj.weight" => "attn_q",
        "self_attn.k_proj.weight" => "attn_k",
        "self_attn.v_proj.weight" => "attn_v",
        "self_attn.o_proj.weight" => "attn_output",
        "gate.weight" => "ffn_gate_inp",
        "gate_proj.weight" => "ffn_gate",
        "up_proj.weight" => "ffn_up",
        "down_proj.weight" => "ffn_down",
        _ => bail!("unsupported North tensor {name}"),
    };
    Ok((format!("blk.{layer}.{field}{suffix}.weight"), expert))
}

fn validate_file(file: &str) -> Result<()> {
    ensure!(
        Path::new(file).file_name().is_some_and(|name| name == file),
        "expected a checkpoint file name"
    );
    Ok(())
}

fn index(source: &Path, requested: Option<&str>) -> Result<(Profile, Vec<Mmap>, Packed)> {
    let index = source.join("model.safetensors.index.json");
    let names: BTreeMap<String, String> = if index.try_exists()? {
        #[derive(serde::Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        serde_json::from_reader::<_, Index>(File::open(index)?)?.weight_map
    } else {
        let file = "model.safetensors";
        // The checkpoint must remain stable throughout conversion.
        let map = unsafe { Mmap::map(&File::open(source.join(file))?)? };
        SafeTensors::deserialize(&map)?
            .names()
            .into_iter()
            .map(|name| (name.to_string(), file.to_owned()))
            .collect()
    };
    let profile = Profile::select(requested, &names)?;
    let mut maps = Vec::new();
    let mut files = HashMap::new();
    let mut tensors = Packed::new();
    for (name, file) in &names {
        if profile.skip(name) {
            continue;
        }
        let file = file.as_str();
        validate_file(file)?;
        let index = if let Some(&index) = files.get(file) {
            index
        } else {
            let input = File::open(source.join(file)).with_context(|| format!("open {file}"))?;
            // Checkpoint shards are opened read-only and must remain stable during conversion.
            let map = unsafe { Mmap::map(&input)? };
            let index = maps.len();
            maps.push(map);
            files.insert(file, index);
            index
        };
        let (target, expert) = match profile.layout {
            Layout::North => gguf_name(name).with_context(|| format!("map {name}"))?,
            Layout::Identity | Layout::Qwen4 => (name.clone(), 0),
        };
        ensure!(
            tensors
                .entry(target)
                .or_default()
                .insert(expert, (index, name.clone()))
                .is_none(),
            "duplicate tensor mapping for {name}"
        );
    }
    ensure!(!tensors.is_empty(), "no tensors selected");
    Ok((profile, maps, tensors))
}

fn float_input<const N: usize>(input: &[u8], dtype: Dtype) -> Result<[f32; N]> {
    let values = match dtype {
        Dtype::BF16 => {
            std::array::from_fn(|i| bf16::from_le_bytes([input[2 * i], input[2 * i + 1]]).to_f32())
        }
        Dtype::F16 => {
            std::array::from_fn(|i| f16::from_le_bytes([input[2 * i], input[2 * i + 1]]).to_f32())
        }
        Dtype::F32 => {
            std::array::from_fn(|i| f32::from_le_bytes(input[4 * i..4 * i + 4].try_into().unwrap()))
        }
        _ => bail!("expected a floating-point tensor, got {dtype:?}"),
    };
    Ok(values)
}

fn encode<Q: GgufFormat, const N: usize, const M: usize>(
    input: &[u8],
    dtype: Dtype,
    output: &mut impl Write,
) -> Result<()> {
    debug_assert_eq!(Q::BLOCK_LAYOUT, (N, M));
    let element_bytes = match dtype {
        Dtype::F32 => 4,
        Dtype::BF16 | Dtype::F16 => 2,
        _ => bail!("expected a floating-point tensor, got {dtype:?}"),
    };
    let block = N * element_bytes;
    ensure!(input.len().is_multiple_of(block), "incomplete source block");
    // Process at most eight MiB of input at once, including large embeddings.
    for chunk in input.chunks((8 << 20) / block * block) {
        let encoded: Result<Vec<_>> = chunk
            .par_chunks_exact(block)
            .with_min_len(256)
            .map(|input| {
                let values = float_input::<N>(input, dtype)?;
                let mut block = [0; M];
                Q::quantize(&values, &mut block)?;
                Ok(block)
            })
            .collect();
        for block in encoded? {
            output.write_all(&block)?;
        }
    }
    Ok(())
}

fn align(value: u64) -> u64 {
    value.next_multiple_of(32)
}

fn string(output: &mut impl Write, value: &str) -> Result<()> {
    output.write_all(&(value.len() as u64).to_le_bytes())?;
    output.write_all(value.as_bytes())?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.list_profiles {
        for (name, _) in Profile::BUILTINS {
            println!("{name}");
        }
        return Ok(());
    }
    let checkpoint = args.checkpoint.context("missing checkpoint")?;
    let destination = args.output.context("missing output")?;
    ensure!(!destination.try_exists()?, "output already exists");
    let (mut profile, maps, sources) = index(&checkpoint, args.profile.as_deref())?;
    if let Some(matrix) = args.matrix {
        profile.matrix = matrix;
    }
    let metadata = profile.entries(&checkpoint)?;
    let shards = maps
        .iter()
        .map(|map| SafeTensors::deserialize(map))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (name, shape) in &profile.required_shapes {
        let tensor = shards
            .iter()
            .find_map(|shard| shard.tensor(name).ok())
            .with_context(|| format!("missing required tensor {name}"))?;
        ensure!(
            tensor.shape() == shape,
            "incompatible {name}, expected {shape:?}, got {:?}",
            tensor.shape()
        );
    }
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    let mut output = BufWriter::with_capacity(4 << 20, temp.reopen()?);
    output.write_all(b"GGUF\x03\0\0\0")?;
    output.write_all(&(sources.len() as u64).to_le_bytes())?;
    output.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for entry in metadata {
        output.write_all(&entry)?;
    }
    let mut offset = 0u64;
    let mut totals = BTreeMap::<u32, (u64, u64)>::new();
    let mut plan = Vec::new();
    for (target, source) in sources {
        let (file, first) = source
            .get(&0)
            .with_context(|| format!("missing expert 0 in {target}"))?;
        let shape = profile.shape(first, shards[*file].tensor(first)?.shape())?;
        let mut disk_shape = shape.clone();
        if profile.expert(&target) {
            ensure!(
                shape.len() == 2
                    && source.len() == profile.expert_count()?
                    && source.keys().copied().eq(0..source.len()),
                "incomplete {target}"
            );
            disk_shape.push(source.len() as u64);
        } else {
            ensure!(source.len() == 1, "duplicate {target}");
        }
        let kind = profile.kind(&target, &disk_shape);
        let (block, bytes) = kind.block_layout().context("missing output block layout")?;
        let dtype = kind as u32;
        ensure!(
            shape[0].is_multiple_of(block as u64),
            "{target} has unaligned rows"
        );
        let n = disk_shape.iter().product::<u64>();
        let size = n / block as u64 * bytes as u64;
        string(&mut output, &target)?;
        output.write_all(&(disk_shape.len() as u32).to_le_bytes())?;
        for d in &disk_shape {
            output.write_all(&d.to_le_bytes())?;
        }
        output.write_all(&dtype.to_le_bytes())?;
        output.write_all(&offset.to_le_bytes())?;
        offset += align(size);
        let totals = totals.entry(dtype).or_default();
        totals.0 += n;
        totals.1 += size;
        plan.push((target, shape, dtype, size, source));
    }
    use std::io::Seek;
    let header = output.stream_position()?;
    output.write_all(&[0; 32][..(align(header) - header) as usize])?;
    for (target, shape, dtype, size, source) in plan {
        let kind = GGMLType::try_from(dtype)?;
        eprintln!("{} {kind} ({size} bytes)", target);
        let before = output.stream_position()?;
        for (_, (file, name)) in source {
            let view = shards[file].tensor(&name)?;
            ensure!(
                profile.shape(&name, view.shape())? == shape,
                "{name} shape differs from {target}"
            );
            let data = view.data();
            match kind {
                GGMLType::Q2_K => encode::<Q2_K, 256, 84>(data, view.dtype(), &mut output)?,
                GGMLType::Q4_0 => encode::<Q4_0, 32, 18>(data, view.dtype(), &mut output)?,
                GGMLType::Q4_K => encode::<Q4_K, 256, 144>(data, view.dtype(), &mut output)?,
                GGMLType::BF16 if view.dtype() == Dtype::BF16 => output.write_all(data)?,
                GGMLType::BF16 => encode::<BF16, 1, 2>(data, view.dtype(), &mut output)?,
                GGMLType::Q8_0 => encode::<Q8_0, 32, 34>(data, view.dtype(), &mut output)?,
                GGMLType::I64 => {
                    ensure!(view.dtype() == Dtype::I64, "expected I64 tensor {name}");
                    output.write_all(data)?;
                }
                GGMLType::F32 if view.dtype() == Dtype::F32 => output.write_all(data)?,
                GGMLType::F32 => encode::<F32, 1, 4>(data, view.dtype(), &mut output)?,
                _ => unreachable!("target kind is decided above"),
            }
        }
        ensure!(
            output.stream_position()? - before == size,
            "incorrect size for {}",
            target
        );
        output.write_all(&[0; 32][..(align(size) - size) as usize])?;
    }
    output.flush()?;
    drop(output);
    temp.persist_noclobber(&destination)?;
    for (kind, (parameters, bytes)) in totals {
        eprintln!(
            "{} {parameters} parameters, {bytes} bytes",
            GGMLType::try_from(kind)?
        );
    }
    Ok(())
}
