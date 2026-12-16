use anyhow::{Context, Result, bail, ensure};
use burn_gguf::quantized_format::gguf::{F32, GgufFormat, Q2_K, Q8_0};
use clap::Parser;
use gguf_rs::{GGMLType, Tensor, get_gguf_container};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(about = "Quantize original North Mini Code safetensors into a mixed Q2_K GGUF")]
struct Args {
    /// Original Cohere checkpoint directory containing model.safetensors.index.json
    checkpoint: PathBuf,
    /// Matching North GGUF header, used for tokenizer metadata and tensor layout
    #[arg(long)]
    metadata: PathBuf,
    /// Output GGUF path
    #[arg(short, long)]
    output: PathBuf,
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

fn index(source: &Path) -> Result<(Vec<Mmap>, Packed)> {
    let json: serde_json::Value =
        serde_json::from_reader(File::open(source.join("model.safetensors.index.json"))?)?;
    let names = json["weight_map"]
        .as_object()
        .context("missing safetensors weight_map")?;
    let mut maps = Vec::new();
    let mut files = HashMap::new();
    let mut tensors = Packed::new();
    for (name, file) in names {
        let file = file.as_str().context("invalid shard file name")?;
        ensure!(
            Path::new(file).file_name().is_some_and(|name| name == file),
            "invalid shard path"
        );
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
        let (target, expert) = gguf_name(name).with_context(|| format!("map {name}"))?;
        ensure!(
            tensors
                .entry(target)
                .or_default()
                .insert(expert, (index, name.clone()))
                .is_none(),
            "duplicate tensor mapping for {name}"
        );
    }
    Ok((maps, tensors))
}

fn target_kind(tensor: &Tensor) -> GGMLType {
    if tensor.shape.len() == 3 && tensor.name.contains("_exps.weight") {
        GGMLType::Q2_K
    } else if tensor.shape.len() != 2
        || tensor.name.ends_with(".ffn_gate_inp.weight")
        || !tensor.shape[0].is_multiple_of(32)
    {
        GGMLType::F32
    } else {
        GGMLType::Q8_0
    }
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

fn number<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    Ok(data
        .split_off(..N)
        .context("truncated GGUF metadata")?
        .try_into()
        .unwrap())
}

fn metadata_payload(data: &mut &[u8], kind: u32) -> Result<()> {
    let (kind, count) = if kind == 9 {
        (
            u32::from_le_bytes(number(data)?),
            u64::from_le_bytes(number(data)?),
        )
    } else {
        (kind, 1)
    };
    let width = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                let length = usize::try_from(u64::from_le_bytes(number(data)?))?;
                data.split_off(..length).context("truncated GGUF string")?;
            }
            return Ok(());
        }
        _ => bail!("unsupported GGUF metadata type {kind}"),
    };
    let length = usize::try_from(count)?
        .checked_mul(width)
        .context("GGUF metadata too large")?;
    data.split_off(..length)
        .context("truncated GGUF metadata payload")?;
    Ok(())
}

fn metadata_entries(mut data: &[u8]) -> Result<Vec<&[u8]>> {
    ensure!(
        number::<8>(&mut data)? == *b"GGUF\x03\0\0\0",
        "expected a little-endian GGUF v3 template"
    );
    let _tensors = number::<8>(&mut data)?;
    let count = u64::from_le_bytes(number(&mut data)?);
    let mut entries = Vec::new();
    for _ in 0..count {
        let start = data;
        let length = usize::try_from(u64::from_le_bytes(number(&mut data)?))?;
        let key = data
            .split_off(..length)
            .context("truncated GGUF metadata key")?;
        let kind = u32::from_le_bytes(number(&mut data)?);
        metadata_payload(&mut data, kind)?;
        if !key.starts_with(b"split.")
            && !key.starts_with(b"quantize.")
            && !matches!(
                key,
                b"general.file_type"
                    | b"general.quantization_version"
                    | b"general.alignment"
                    | b"general.quantized_by"
                    | b"general.repo_url"
                    | b"tokenizer.chat_template"
            )
        {
            entries.push(&start[..start.len() - data.len()]);
        }
    }
    Ok(entries)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let template = File::open(&args.metadata)?;
    // The metadata template is opened read-only and must remain stable during conversion.
    let template = unsafe { Mmap::map(&template)? };
    let model =
        get_gguf_container(args.metadata.to_str().context("non-UTF8 metadata path")?)?.decode()?;
    ensure!(
        model.model_family() == "cohere2moe",
        "expected Cohere2 MoE metadata"
    );
    let metadata = metadata_entries(&template)?;
    let chat_template = fs::read_to_string(args.checkpoint.join("chat_template.jinja"))
        .context("read original Cohere chat template")?;
    let (maps, mut sources) = index(&args.checkpoint)?;
    let shards = maps
        .iter()
        .map(|map| SafeTensors::deserialize(map))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let parent = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    let mut output = BufWriter::with_capacity(4 << 20, temp.reopen()?);
    output.write_all(b"GGUF\x03\0\0\0")?;
    output.write_all(&(model.tensors().len() as u64).to_le_bytes())?;
    output.write_all(&(metadata.len() as u64 + 5).to_le_bytes())?;
    for entry in metadata {
        output.write_all(entry)?;
    }
    for (key, value) in [
        ("general.file_type", 10u32),
        ("general.quantization_version", 2),
    ] {
        string(&mut output, key)?;
        output.write_all(&4u32.to_le_bytes())?;
        output.write_all(&value.to_le_bytes())?;
    }
    for (key, value) in [
        ("general.quantized_by", "burn-gguf"),
        (
            "general.repo_url",
            "https://huggingface.co/CohereLabs/North-Mini-Code-1.0",
        ),
        ("tokenizer.chat_template", chat_template.as_str()),
    ] {
        string(&mut output, key)?;
        output.write_all(&8u32.to_le_bytes())?;
        string(&mut output, value)?;
    }
    let mut offset = 0u64;
    let mut totals = BTreeMap::<u32, (u64, u64)>::new();
    let mut plan = Vec::new();
    for tensor in model.tensors() {
        let kind = target_kind(tensor);
        let (block, bytes) = kind.block_layout().context("missing output block layout")?;
        let dtype = kind as u32;
        ensure!(
            tensor.shape[0].is_multiple_of(block as u64),
            "{} has unaligned rows",
            tensor.name
        );
        let n = tensor.shape.iter().product::<u64>();
        let size = n / block as u64 * bytes as u64;
        let source = sources
            .remove(&tensor.name)
            .with_context(|| format!("missing {}", tensor.name))?;
        let experts = tensor.shape.get(2).copied().unwrap_or(1) as usize;
        ensure!(
            source.len() == experts && source.keys().copied().eq(0..experts),
            "incomplete {}",
            tensor.name
        );
        string(&mut output, &tensor.name)?;
        output.write_all(&(tensor.shape.len() as u32).to_le_bytes())?;
        for d in &tensor.shape {
            output.write_all(&d.to_le_bytes())?;
        }
        output.write_all(&dtype.to_le_bytes())?;
        output.write_all(&offset.to_le_bytes())?;
        offset += align(size);
        let totals = totals.entry(dtype).or_default();
        totals.0 += n;
        totals.1 += size;
        plan.push((tensor, dtype, size, source));
    }
    ensure!(
        sources.is_empty(),
        "GGUF template is missing {} source tensors",
        sources.len()
    );
    use std::io::Seek;
    let header = output.stream_position()?;
    output.write_all(&[0; 32][..(align(header) - header) as usize])?;
    for (tensor, dtype, size, source) in plan {
        let kind = GGMLType::try_from(dtype)?;
        eprintln!("{} {kind} ({size} bytes)", tensor.name);
        let before = output.stream_position()?;
        for (_, (file, name)) in source {
            let view = shards[file].tensor(&name)?;
            let expected = &tensor.shape[..if matches!(kind, GGMLType::Q2_K) {
                2
            } else {
                tensor.shape.len()
            }];
            ensure!(
                view.shape()
                    .iter()
                    .rev()
                    .map(|&dim| dim as u64)
                    .eq(expected.iter().copied()),
                "{name} shape {:?} differs from GGUF {:?}",
                view.shape(),
                expected
            );
            let data = view.data();
            match kind {
                GGMLType::Q2_K => encode::<Q2_K, 256, 84>(data, view.dtype(), &mut output)?,
                GGMLType::Q8_0 => encode::<Q8_0, 32, 34>(data, view.dtype(), &mut output)?,
                GGMLType::F32 if view.dtype() == Dtype::F32 => output.write_all(data)?,
                GGMLType::F32 => encode::<F32, 1, 4>(data, view.dtype(), &mut output)?,
                _ => unreachable!("target kind is decided above"),
            }
        }
        ensure!(
            output.stream_position()? - before == size,
            "incorrect size for {}",
            tensor.name
        );
        output.write_all(&[0; 32][..(align(size) - size) as usize])?;
    }
    output.flush()?;
    drop(output);
    temp.persist_noclobber(&args.output)?;
    for (kind, (parameters, bytes)) in totals {
        eprintln!(
            "{} {parameters} parameters, {bytes} bytes",
            GGMLType::try_from(kind)?
        );
    }
    Ok(())
}
