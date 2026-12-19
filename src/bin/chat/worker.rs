use super::{Config, budget::ThinkingBudget, sampling::Sampler};
#[cfg(not(all(target_os = "linux", feature = "vulkan")))]
use burn::tensor::Device;
pub use burn_gguf::ChatMessage as Message;
use burn_gguf::{
    ChatOutput, GenerationOptions, GgufLoader, LoadOptions, ModelCapabilities, TextSession,
    load_text_model, load_text_model_with_prefill,
};
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use rand::{SeedableRng, rngs::StdRng};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender},
    },
    time::Instant,
};
use tokenizers::{AddedToken, Tokenizer};

pub enum Event {
    Status(String),
    Ready(ModelCapabilities, usize),
    Text(ChatOutput),
    Done,
    Error(String),
}
pub enum Request {
    Generate {
        history: Vec<Message>,
        options: GenerationOptions,
    },
    Reset,
}
struct CachedTurn<'a> {
    session: Box<dyn TextSession + 'a>,
    consumed: Vec<u32>,
}
fn prefix_to_reuse(consumed: &[u32], prompt: &[u32]) -> usize {
    // Leave at least one new token to produce current logits, even on a
    // duplicate request. A conversational template may rewrite the suffix.
    consumed
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count()
        .min(prompt.len().saturating_sub(1))
}
fn reply_budget(
    requested: Option<usize>,
    prompt_tokens: usize,
    context: usize,
) -> anyhow::Result<usize> {
    let remaining = context.saturating_sub(prompt_tokens);
    anyhow::ensure!(
        remaining > 0,
        "Conversation fills the {context} token context. Press Ctrl-N to start a new chat."
    );
    Ok(requested.unwrap_or(remaining).min(remaining))
}

fn decode_progress(tokens: usize, steady_rate: Option<f64>) -> String {
    match steady_rate {
        Some(rate) => format!("{tokens} tokens · {rate:.1} tok/s (steady)"),
        None => format!("{tokens} tokens"),
    }
}

pub fn run(
    cfg: Config,
    rx: Receiver<Request>,
    tx: Sender<Event>,
    cancel: Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let (model_path, tokenizer_path) = cfg.hub.resolve(&cfg.model, &cfg.tokenizer, |s| {
        let _ = tx.send(Event::Status(s));
    })?;
    let _ = tx.send(Event::Status(
        "Loading tokenizer and packed GPU weights…".into(),
    ));
    // Tokenizer deserialization is CPU work and is independent of Metal
    // initialization and weight upload. Join only after both are ready.
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    let vulkan = std::cell::OnceCell::new();
    let (loader, model, mut tokenizer) = std::thread::scope(|scope| -> anyhow::Result<_> {
        let tokenizer_task = scope.spawn(|| {
            Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))
        });
        let loader = GgufLoader::open(
            model_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("model path must be UTF-8"))?,
        )?;
        let mut runtime = CubeClRuntimeConfig::from_current_dir().override_from_env();
        runtime.compilation.cache = true;
        CubeClRuntimeConfig::set(runtime);
        #[cfg(all(target_os = "macos", not(feature = "metal")))]
        anyhow::bail!("build the Mac TUI with --features chat-tui,metal");
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        let (device, use_metal_upload) = if loader.model().model_family() == "cohere2moe" {
            (Device::metal(), false)
        } else {
            (burn_gguf::metal_upload::loading_device(), true)
        };
        #[cfg(all(target_os = "macos", not(target_arch = "aarch64"), feature = "metal"))]
        let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let device = vulkan
            .get_or_init(|| {
                burn_gguf::vulkan::VulkanRuntime::new(burn::tensor::DeviceKind::DefaultDevice)
            })
            .device()
            .clone();
        #[cfg(all(
            feature = "cuda",
            not(any(
                all(target_os = "macos", feature = "metal"),
                all(target_os = "linux", feature = "vulkan")
            ))
        ))]
        let device = Device::cuda(0);
        #[cfg(not(any(
            feature = "cuda",
            all(target_os = "macos", feature = "metal"),
            all(target_os = "linux", feature = "vulkan")
        )))]
        let device: Device = unreachable!("no chat compute backend selected");
        let options = LoadOptions {
            q8_activations: cfg.q8,
            kv_f16: cfg.f16,
        };
        let model = match cfg.prefill {
            Some(precision) => load_text_model_with_prefill(&loader, options, &device, precision),
            None => load_text_model(&loader, options, &device),
        }?;
        device.sync()?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
        if use_metal_upload {
            burn_gguf::metal_upload::finish(&device)?;
        }
        let tokenizer = tokenizer_task
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer loader panicked"))??;
        Ok((loader, model, tokenizer))
    })?;
    let info = model.info();
    model.capabilities().resolve(cfg.generation)?;
    // Register existing model control IDs without changing vocabulary mappings.
    let specials: Vec<_> = model
        .control_tokens()
        .iter()
        .filter(|s| tokenizer.token_to_id(s).is_some())
        .map(|&s| AddedToken::from(s, true))
        .collect();
    tokenizer.add_special_tokens(&specials);
    let mut stop = Vec::new();
    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
    ] {
        if let Some(id) = loader.model().metadata().get(key).and_then(|v| v.as_u64()) {
            stop.push(id as u32);
        }
    }
    for s in model.stop_tokens() {
        if let Some(id) = tokenizer.token_to_id(s) {
            stop.push(id);
        }
    }
    drop(loader);
    let _ = tx.send(Event::Ready(model.capabilities(), info.context));
    let mut rng = cfg
        .seed
        .map(StdRng::seed_from_u64)
        .unwrap_or_else(StdRng::from_os_rng);
    let mut cached: Option<CachedTurn<'_>> = None;
    for request in rx {
        let Request::Generate { history, options } = request else {
            cached = None;
            continue;
        };
        let result = (|| -> anyhow::Result<()> {
            let options = model.capabilities().resolve(options)?;
            let ids = tokenizer
                .encode(model.chat_prompt(&history, &cfg.system, options)?, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .get_ids()
                .to_vec();
            anyhow::ensure!(
                !ids.is_empty() && ids.iter().all(|&x| (x as usize) < info.vocab),
                "invalid prompt tokens"
            );
            let max_tokens = reply_budget(cfg.max_tokens, ids.len(), info.context)?;
            let mut sampler = Sampler::new(cfg.sampling, &stop)?;
            let mut thinking_budget = if options.thinking == Some(true) {
                if let Some(limit) = options.thinking_budget {
                    let protocol = model
                        .thinking_protocol()
                        .ok_or_else(|| anyhow::anyhow!("model has no thinking budget protocol"))?;
                    let lookup = |s: &str| {
                        tokenizer
                            .token_to_id(s)
                            .ok_or_else(|| anyhow::anyhow!("tokenizer lacks thinking token {s}"))
                    };
                    let closing = tokenizer
                        .encode(protocol.answer_prefix, false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                        .get_ids()
                        .to_vec();
                    anyhow::ensure!(
                        closing
                            .iter()
                            .all(|&id| (id as usize) < info.vocab && !stop.contains(&id)),
                        "invalid thinking closure token IDs"
                    );
                    Some(ThinkingBudget::new(
                        limit,
                        lookup(protocol.start)?,
                        lookup(protocol.end)?,
                        closing,
                        max_tokens,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            let CachedTurn {
                mut session,
                mut consumed,
            } = cached
                .take()
                .and_then(|mut turn| {
                    let shared = prefix_to_reuse(&turn.consumed, &ids);
                    if shared == 0 {
                        return None;
                    }
                    if shared != turn.consumed.len() {
                        if !turn.session.rewind(shared) {
                            return None;
                        }
                        turn.consumed.truncate(shared);
                    }
                    Some(turn)
                })
                .unwrap_or_else(|| CachedTurn {
                    session: model.new_session(ids.len() + max_tokens),
                    consumed: Vec::new(),
                });
            let reuse = consumed.len();
            let start = Instant::now();
            let mut chunks = ids[reuse..]
                .chunks(model.prefill_chunk_size(ids.len()))
                .peekable();
            let _ = tx.send(Event::Status(format!(
                "Prefilling {} tokens · {reuse} cached…",
                ids.len() - reuse
            )));
            let mut logits = loop {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let part = chunks.next().expect("at least one new prompt token");
                if chunks.peek().is_none() {
                    break session.prefill(part)?.try_to_data()?.try_to_vec::<f32>()?;
                }
                session.prefill_without_logits(part)?;
            };
            consumed.extend_from_slice(&ids[reuse..]);
            let ttft = start.elapsed();
            let mut generated = Vec::new();
            let sampling = cfg.sampling.description();
            let _ = tx.send(Event::Status(format!("Generating · {sampling}")));
            let mut last_progress = Instant::now();
            let mut reason = if cfg.max_tokens.is_none_or(|limit| max_tokens < limit) {
                "context limit"
            } else {
                "length limit"
            };
            for step in 0..max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    reason = "stopped";
                    break;
                }
                let remaining = max_tokens - step;
                let forced = thinking_budget
                    .as_mut()
                    .and_then(|b| b.forced_token(remaining));
                let id = if let Some(id) = forced {
                    id
                } else {
                    let blocked = thinking_budget
                        .as_ref()
                        .and_then(|b| b.blocked_start(remaining));
                    sampler.sample(&logits, blocked, &mut rng)?
                };
                if stop.contains(&id) {
                    reason = "end of turn";
                    break;
                }
                generated.push(id);
                sampler.observe(id);
                if let Some(budget) = &mut thinking_budget {
                    budget.observe(id);
                }
                // Replace the current reply so byte-fallback tokens can revise an incomplete UTF-8 suffix.
                let text = tokenizer
                    .decode(&generated, false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if tx
                    .send(Event::Text(model.parse_output(&text, options)))
                    .is_err()
                {
                    return Ok(());
                }
                if last_progress.elapsed().as_millis() >= 500 {
                    let progress = decode_progress(generated.len(), session.steady_decode_rate());
                    let _ = tx.send(Event::Status(format!("{progress} · {sampling}")));
                    last_progress = Instant::now();
                }
                if step + 1 == max_tokens {
                    break;
                }
                logits = session.decode(id)?;
                consumed.push(id);
            }
            let progress = decode_progress(generated.len(), session.steady_decode_rate());
            if session.supports_continuation() && !cancel.load(Ordering::Relaxed) {
                cached = Some(CachedTurn { session, consumed });
            }
            let budget_status = thinking_budget
                .as_ref()
                .map(|b| {
                    format!(
                        " · thinking {}/{}{}",
                        b.used,
                        options.thinking_budget.unwrap(),
                        if b.capped { " capped" } else { "" }
                    )
                })
                .unwrap_or_default();
            let _ = tx.send(Event::Status(format!(
                "{progress} · TTFT {:.2}s · {reuse} cached · {reason}{budget_status}",
                ttft.as_secs_f64()
            )));
            Ok(())
        })();
        match result {
            Ok(()) => {
                let _ = tx.send(Event::Done);
            }
            Err(e) => {
                let _ = tx.send(Event::Error(format!("{e:#}")));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_progress_displays_only_measured_steady_rate() {
        assert_eq!(decode_progress(3, None), "3 tokens");
        assert_eq!(
            decode_progress(5, Some(211.42)),
            "5 tokens · 211.4 tok/s (steady)"
        );
    }

    #[test]
    fn only_exact_matching_prefix_is_reused() {
        assert_eq!(prefix_to_reuse(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(prefix_to_reuse(&[1, 2], &[1, 2]), 1);
        assert_eq!(prefix_to_reuse(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(prefix_to_reuse(&[1, 2], &[1, 3, 2]), 1);
        assert_eq!(prefix_to_reuse(&[1, 2], &[3, 4]), 0);
        assert_eq!(prefix_to_reuse(&[], &[1]), 0);
        assert_eq!(prefix_to_reuse(&[1], &[]), 0);
    }
    #[test]
    fn generation_fits_remaining_context() {
        assert_eq!(reply_budget(None, 100, 262_144).unwrap(), 262_044);
        assert_eq!(reply_budget(None, 100, 1_048_576).unwrap(), 1_048_476);
        assert_eq!(reply_budget(Some(256), 100, 262_144).unwrap(), 256);
        assert_eq!(reply_budget(Some(262_144), 8191, 8192).unwrap(), 1);
        assert!(reply_budget(None, 8192, 8192).is_err());
        assert!(reply_budget(None, 8193, 8192).is_err());
    }
}
