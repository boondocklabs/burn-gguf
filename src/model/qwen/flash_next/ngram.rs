//! Host lookup of BF16 Flash-Next or Q8_0 Qwen4 n-gram embeddings.
use super::weights::Weights;
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::Duration,
};

const HEADS: usize = 16;
const Q8_ROW_BYTES: usize = 128 / 32 * 34;
const TABLES: usize = 128;
const ROW_BYTES: usize = 160 * 2;
pub(super) const TOKEN_BYTES: usize = HEADS * ROW_BYTES;
const MAX_BATCH: usize = 2048;
const MAGIC: [u8; 4] = *b"BNE1";

pub struct Index {
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    multipliers: Vec<u64>,
    tables: Vec<(usize, String)>,
    eos: u64,
}

impl Index {
    pub fn load(weights: &Weights) -> Result<Self> {
        let layers = weights.config["text_config"]["num_hidden_layers"]
            .as_u64()
            .context("missing layer count")?;
        let prefix = (0..layers)
            .map(|layer| format!("model.language_model.layers.{layer}.ple.ple_embedding"))
            .find(|prefix| weights.contains(&format!("{prefix}.ngram_heads_vocab_sizes")))
            .context("missing n-gram tables")?;
        let ints = |name: &str| weights.ints(&format!("{prefix}.{name}"));
        let mut tables = Vec::with_capacity(TABLES);
        let mut start = 0usize;
        for table in 0..TABLES {
            let name = format!("{prefix}.ngram_embedding.shard_{table}.weight");
            let rows = if let Some(loader) = &weights.gguf {
                let t = loader.tensor_info(&name)?;
                ensure!(
                    t.shape == [128, 1250028] && t.kind == gguf_rs::GGMLType::Q8_0 as u32,
                    "invalid Qwen4 n-gram shard {name}"
                );
                loader.packed_tensor_bytes(&name)?;
                t.shape[1] as usize
            } else {
                let shape = weights.shape(&name)?;
                ensure!(
                    shape.len() == 2 && shape[1] == ROW_BYTES / 2 && shape[0] > 0,
                    "invalid n-gram shard"
                );
                shape[0]
            };
            tables.push((start, name));
            start = start
                .checked_add(rows)
                .context("n-gram row count overflow")?;
        }
        let sizes = ints("ngram_heads_vocab_sizes")?;
        let offsets = ints("ngram_heads_offsets")?;
        let multipliers = ints("layer_multipliers")?;
        ensure!(
            sizes.len() == HEADS
                && offsets.len() == HEADS
                && multipliers.len() == 3
                && sizes
                    .iter()
                    .zip(&offsets)
                    .all(|(n, o)| *n > 0 && o.checked_add(*n).is_some_and(|v| v <= start as u64)),
            "invalid n-gram metadata"
        );
        let eos = weights.config["text_config"]["eos_token_id"]
            .as_u64()
            .context("missing EOS")?;
        Ok(Self {
            sizes,
            offsets,
            multipliers,
            tables,
            eos,
        })
    }

    #[cfg(unix)]
    pub fn lock(&self, weights: &Weights, reserve_bytes: u64) -> Result<u64> {
        weights.lock_tensors(
            self.tables.iter().map(|(_, name)| name.as_str()),
            reserve_bytes,
        )
    }

    pub fn rows(&self, weights: &Weights, history: &[u32], tokens: &[u32]) -> Result<Vec<u8>> {
        let mut output = Vec::with_capacity(
            tokens
                .len()
                .checked_mul(TOKEN_BYTES)
                .context("n-gram batch too large")?,
        );
        // A 512-token prompt reads 8192 rows from just 128 shards. Resolve
        // the shard names once per batch, borrowing the mapped bytes.
        let shards = if let Some(loader) = &weights.gguf
            && tokens.len() >= TABLES / HEADS
        {
            Some(
                self.tables
                    .iter()
                    .map(|(_, name)| loader.packed_tensor_bytes(name))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        let mut recent = history.iter().rev();
        let mut t1 = recent.next().map_or(self.eos, |t| u64::from(*t));
        let mut t2 = recent.next().map_or(self.eos, |t| u64::from(*t));
        for &token in tokens {
            let current = u64::from(token);
            let bi =
                current.wrapping_mul(self.multipliers[0]) ^ t1.wrapping_mul(self.multipliers[1]);
            let previous = if t1 == self.eos { self.eos } else { t2 };
            let tri = bi ^ previous.wrapping_mul(self.multipliers[2]);
            for head in 0..HEADS {
                let hash = if head < HEADS / 2 { bi } else { tri };
                let id = (hash % self.sizes[head] + self.offsets[head]) as usize;
                let shard = self.tables.partition_point(|(start, _)| *start <= id) - 1;
                let (base, name) = &self.tables[shard];
                if let Some(loader) = &weights.gguf {
                    // Only copy the selected row across the host/device boundary.
                    let off = (id - base) * Q8_ROW_BYTES;
                    let data = match &shards {
                        Some(shards) => shards[shard],
                        None => loader.packed_tensor_bytes(name)?,
                    };
                    append_q8_row(&data[off..off + Q8_ROW_BYTES], &mut output);
                    continue;
                }
                let off = (id - base) * ROW_BYTES;
                let data = weights.raw(name, Dtype::BF16)?;
                output.extend_from_slice(
                    data.get(off..off + ROW_BYTES)
                        .context("invalid n-gram row")?,
                );
            }
            (t1, t2) = (current, t1);
        }
        Ok(output)
    }

    pub fn serve(&self, weights: &Weights, stream: &mut TcpStream) -> Result<()> {
        stream.set_nodelay(true)?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        loop {
            stream.set_read_timeout(Some(Duration::from_secs(600)))?;
            let mut header = [0; 12];
            if stream.read(&mut header[..1])? == 0 {
                return Ok(());
            }
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            stream.read_exact(&mut header[1..])?;
            ensure!(header[..4] == MAGIC, "invalid n-gram protocol version");
            let history = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            let batch = u32::from_le_bytes(header[8..].try_into().unwrap()) as usize;
            ensure!(
                history <= 2 && (1..=MAX_BATCH).contains(&batch),
                "invalid n-gram request length"
            );
            let mut encoded = vec![0; 4 * (history + batch)];
            stream.read_exact(&mut encoded)?;
            let ids: Vec<_> = encoded
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let (history, tokens) = ids.split_at(history);
            let rows = self.rows(weights, history, tokens)?;
            stream.write_all(&rows)?;
        }
    }
}

pub(super) struct Client {
    address: SocketAddr,
    stream: Option<TcpStream>,
}

impl Client {
    pub(super) fn new(address: SocketAddr) -> Self {
        Self {
            address,
            stream: None,
        }
    }

    pub(super) fn rows(&mut self, history: &[u32], tokens: &[u32]) -> Result<Vec<u8>> {
        if tokens.len() <= MAX_BATCH {
            return self.request(history, tokens);
        }
        let mut rows = Vec::with_capacity(
            tokens
                .len()
                .checked_mul(TOKEN_BYTES)
                .context("n-gram batch too large")?,
        );
        for (index, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
            let prefix = if index == 0 {
                history
            } else {
                &tokens[..index * MAX_BATCH]
            };
            rows.extend(self.request(prefix, chunk)?);
        }
        Ok(rows)
    }

    fn request(&mut self, history: &[u32], tokens: &[u32]) -> Result<Vec<u8>> {
        let history = &history[history.len().saturating_sub(2)..];
        ensure!(
            (1..=MAX_BATCH).contains(&tokens.len()),
            "invalid n-gram batch"
        );
        let mut request = Vec::with_capacity(12 + 4 * (history.len() + tokens.len()));
        request.extend(MAGIC);
        request.extend((history.len() as u32).to_le_bytes());
        request.extend((tokens.len() as u32).to_le_bytes());
        request.extend(history.iter().chain(tokens).flat_map(|t| t.to_le_bytes()));
        let mut result = vec![0; tokens.len() * TOKEN_BYTES];
        for _ in 0..2 {
            if self.stream.is_none() {
                let timeout = Some(Duration::from_secs(5));
                let stream = TcpStream::connect_timeout(&self.address, timeout.unwrap())?;
                stream.set_nodelay(true)?;
                stream.set_read_timeout(timeout)?;
                stream.set_write_timeout(timeout)?;
                self.stream = Some(stream);
            }
            let stream = self.stream.as_mut().unwrap();
            match stream
                .write_all(&request)
                .and_then(|_| stream.read_exact(&mut result))
            {
                Ok(()) => return Ok(result),
                Err(error) => {
                    self.stream = None;
                    if error.kind() == std::io::ErrorKind::TimedOut {
                        return Err(error.into());
                    }
                }
            }
        }
        anyhow::bail!("n-gram lookup connection failed at {}", self.address)
    }
}

fn append_q8_row(data: &[u8], output: &mut Vec<u8>) {
    let start = output.len();
    output.resize(start + 128 * 2, 0);
    for (block, dst) in data
        .chunks_exact(34)
        .zip(output[start..].chunks_exact_mut(64))
    {
        let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (&code, pair) in block[2..].iter().zip(dst.chunks_exact_mut(2)) {
            pair.copy_from_slice(&half::bf16::from_f32(scale * (code as i8 as f32)).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_ngram_row_preserves_signed_codes_and_per_block_scales() {
        let mut row = Vec::new();
        for scale in [0.25, 0.5, 1., 2.] {
            row.extend(half::f16::from_f32(scale).to_le_bytes());
            row.extend([0x81, 0xff, 0, 127].repeat(8));
        }
        let mut output = Vec::new();
        super::append_q8_row(&row, &mut output);
        let values = super::super::weights::decode(&output);
        assert_eq!(values.len(), 128);
        assert_eq!(&values[..4], &[-31.75, -0.25, 0., 31.75]);
        assert_eq!(&values[124..], &[-254., -2., 0., 254.]);
    }
}
