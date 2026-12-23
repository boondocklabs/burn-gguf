//! Object-safe text inference interfaces shared by interactive frontends.
//!
//! Models own resident weights; sessions borrow them and own per-response KV and
//! recurrent state. Keeping sessions separate also preserves North's graph lifetime.
pub use super::{
    ModelInfo,
    decoder::{LoadOptions, TextSession},
};
use super::{
    chat_template::ChatTemplate,
    cohere::{NorthMiniCode, NorthTensorCores},
    decoder::DecoderModel,
    llama::Llama,
    qwen::{
        chat::{QWEN3, QWEN35},
        qwen3::Qwen3,
        qwen4::Qwen4,
        qwen35::Qwen35,
    },
};
use crate::GgufLoader;
use burn::{backend::DispatchDevice, tensor::Device};

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub assistant: bool,
    pub text: String,
    pub reasoning: String,
}
/// Per-reply choices independent of architecture and weight storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct GenerationOptions {
    pub thinking: Option<bool>,
    pub thinking_budget: Option<usize>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelCapabilities {
    pub thinking: bool,
    pub default_thinking: bool,
    pub thinking_budget: bool,
}
impl ModelCapabilities {
    pub fn resolve(self, options: GenerationOptions) -> anyhow::Result<GenerationOptions> {
        anyhow::ensure!(
            self.thinking || options.thinking.is_none(),
            "this model does not support the thinking option"
        );
        anyhow::ensure!(
            self.thinking_budget || options.thinking_budget.is_none(),
            "this model does not support a thinking budget"
        );
        Ok(GenerationOptions {
            thinking_budget: options.thinking_budget,
            thinking: self.thinking.then(|| {
                options
                    .thinking
                    .unwrap_or(options.thinking_budget.is_some() || self.default_thinking)
            }),
        })
    }
}
#[derive(Clone, Debug, Default)]
pub struct ChatOutput {
    pub text: String,
    pub reasoning: String,
}

#[derive(Clone, Copy, Debug)]
pub struct ThinkingProtocol {
    pub start: &'static str,
    pub end: &'static str,
    pub answer_prefix: &'static str,
}

pub trait TextModel {
    /// Borrow resident North weights for a DSpark companion.
    fn north_target(&self) -> Option<&NorthMiniCode> {
        None
    }

    fn info(&self) -> ModelInfo;
    fn prefill_chunk_size(&self, _prompt_tokens: usize) -> usize {
        32
    }
    fn thinking_protocol(&self) -> Option<ThinkingProtocol> {
        None
    }
    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities::default()
    }
    fn chat_prompt(
        &self,
        history: &[ChatMessage],
        system: &str,
        options: GenerationOptions,
    ) -> anyhow::Result<String>;
    fn parse_output(&self, text: &str, _options: GenerationOptions) -> ChatOutput {
        let mut text = text.to_owned();
        for token in self.control_tokens() {
            text = text.replace(token, "");
        }
        ChatOutput {
            text,
            reasoning: String::new(),
        }
    }
    fn control_tokens(&self) -> &'static [&'static str] {
        &[]
    }
    fn stop_tokens(&self) -> &'static [&'static str];
    /// Create independent conversation state. The hint does not preallocate the
    /// entire context; North limits graph capture lookahead internally.
    fn new_session(&self, end_position: usize) -> Box<dyn TextSession + '_>;
}

/// Precision policy for eligible prompt projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillPrecision {
    #[default]
    Default,
    /// Use cached E4M3 operands for North and Qwen4 dense prefill when available.
    Fp8,
}

pub fn load_text_model(
    loader: &GgufLoader,
    options: LoadOptions,
    device: &Device,
) -> anyhow::Result<Box<dyn TextModel>> {
    load_text_model_with_policy(loader, options, device, None)
}

pub fn load_text_model_with_prefill(
    loader: &GgufLoader,
    options: LoadOptions,
    device: &Device,
    prefill: PrefillPrecision,
) -> anyhow::Result<Box<dyn TextModel>> {
    load_text_model_with_policy(loader, options, device, Some(prefill))
}

fn load_text_model_with_policy(
    loader: &GgufLoader,
    options: LoadOptions,
    device: &Device,
    prefill: Option<PrefillPrecision>,
) -> anyhow::Result<Box<dyn TextModel>> {
    let arch = loader
        .model()
        .metadata()
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    anyhow::ensure!(
        arch != "turnsense",
        "TurnSense is a sequence classifier. Load it with model::turnsense::TurnSense"
    );
    anyhow::ensure!(
        prefill != Some(PrefillPrecision::Fp8)
            || matches!(arch, NorthMiniCode::ARCHITECTURE | Qwen4::ARCHITECTURE),
        "FP8 prefill is available for North Mini Code and Qwen4"
    );
    let template = ChatTemplate::from_gguf(loader)?;
    match arch {
        Qwen3::ARCHITECTURE => load_chat::<Qwen3>(loader, options, device, template, &QWEN3),
        Llama::ARCHITECTURE => load_plain::<Llama>(loader, options, device, template),
        Qwen35::ARCHITECTURE => load_chat::<Qwen35>(loader, options, device, template, &QWEN35),
        Qwen4::ARCHITECTURE => Ok(Box::new(ChatDecoder {
            model: Qwen4::load_with_prefill(
                loader,
                options,
                device,
                prefill != Some(PrefillPrecision::Default),
            )?,
            template,
            style: &QWEN35,
            device: device.clone(),
        })),
        NorthMiniCode::ARCHITECTURE => {
            let fp8 = match prefill {
                Some(PrefillPrecision::Default) => false,
                Some(PrefillPrecision::Fp8) => true,
                None => {
                    !options.q8_activations
                        && matches!(device.as_dispatch(), DispatchDevice::Cube(cube)
                            if crate::kernel::supports_matmul_tensor_core_fp8::<cubecl::e4m3>(&cube.client()))
                }
            };
            let tensor_cores = if fp8 {
                NorthTensorCores::Fp8Prefill
            } else {
                NorthTensorCores::QuantizedPrefill
            };
            Ok(Box::new(ChatDecoder {
                model: NorthMiniCode::load_with_tensor_cores(
                    loader,
                    options,
                    device,
                    tensor_cores,
                )?,
                template,
                style: &NORTH,
                device: device.clone(),
            }))
        }
        _ => anyhow::bail!("unsupported architecture: {arch}"),
    }
}

fn load_plain<M: DecoderModel + 'static>(
    loader: &GgufLoader,
    options: LoadOptions,
    device: &Device,
    template: ChatTemplate,
) -> anyhow::Result<Box<dyn TextModel>> {
    Ok(Box::new(PlainDecoder {
        model: M::load_decoder(loader, options, device)?,
        template,
        device: device.clone(),
    }))
}

struct PlainDecoder<M> {
    model: M,
    template: ChatTemplate,
    device: Device,
}

impl<M: DecoderModel> TextModel for PlainDecoder<M> {
    fn info(&self) -> ModelInfo {
        self.model.model_info()
    }
    fn prefill_chunk_size(&self, tokens: usize) -> usize {
        self.model.prefill_chunk_size(tokens)
    }
    fn chat_prompt(
        &self,
        history: &[ChatMessage],
        system: &str,
        options: GenerationOptions,
    ) -> anyhow::Result<String> {
        self.template
            .render(history, system, self.capabilities().resolve(options)?)
    }
    fn stop_tokens(&self) -> &'static [&'static str] {
        &["<|im_end|>", "<|endoftext|>"]
    }
    fn new_session(&self, end_position: usize) -> Box<dyn TextSession + '_> {
        self.model
            .decoder_session(self.device.clone(), end_position)
    }
}

fn load_chat<M: DecoderModel + 'static>(
    loader: &GgufLoader,
    options: LoadOptions,
    device: &Device,
    template: ChatTemplate,
    style: &'static ChatStyle,
) -> anyhow::Result<Box<dyn TextModel>> {
    Ok(Box::new(ChatDecoder {
        model: M::load_decoder(loader, options, device)?,
        template,
        style,
        device: device.clone(),
    }))
}

struct ChatDecoder<M> {
    model: M,
    template: ChatTemplate,
    style: &'static ChatStyle,
    device: Device,
}

impl<M: DecoderModel + 'static> TextModel for ChatDecoder<M> {
    fn north_target(&self) -> Option<&NorthMiniCode> {
        (&self.model as &dyn std::any::Any).downcast_ref()
    }

    fn info(&self) -> ModelInfo {
        self.model.model_info()
    }

    fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        self.model.prefill_chunk_size(prompt_tokens)
    }

    fn thinking_protocol(&self) -> Option<ThinkingProtocol> {
        Some(self.style.thinking)
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            thinking: true,
            thinking_budget: true,
            default_thinking: self.style.default_thinking,
        }
    }

    fn chat_prompt(
        &self,
        history: &[ChatMessage],
        system: &str,
        options: GenerationOptions,
    ) -> anyhow::Result<String> {
        self.template
            .render(history, system, self.capabilities().resolve(options)?)
    }

    fn parse_output(&self, text: &str, options: GenerationOptions) -> ChatOutput {
        (self.style.parse)(
            text,
            options.thinking.unwrap_or(self.style.default_thinking),
        )
    }

    fn control_tokens(&self) -> &'static [&'static str] {
        self.style.controls
    }

    fn stop_tokens(&self) -> &'static [&'static str] {
        self.style.stops
    }

    fn new_session(&self, end_position: usize) -> Box<dyn TextSession + '_> {
        self.model
            .decoder_session(self.device.clone(), end_position)
    }
}

pub(super) struct ChatStyle {
    pub(super) thinking: ThinkingProtocol,
    pub(super) default_thinking: bool,
    pub(super) parse: fn(&str, bool) -> ChatOutput,
    pub(super) controls: &'static [&'static str],
    pub(super) stops: &'static [&'static str],
}

const NORTH: ChatStyle = ChatStyle {
    thinking: ThinkingProtocol {
        start: "<|START_THINKING|>",
        end: "<|END_THINKING|>",
        answer_prefix: "<|END_THINKING|><|START_TEXT|>",
    },
    default_thinking: true,
    parse: north_output,
    controls: NORTH_CONTROLS,
    stops: &["<|END_OF_TURN_TOKEN|>"],
};

pub const NORTH_CONTROLS: &[&str] = &[
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_OF_TURN_TOKEN|>",
    "<|END_OF_TURN_TOKEN|>",
    "<|CHATBOT_TOKEN|>",
    "<|USER_TOKEN|>",
    "<|SYSTEM_TOKEN|>",
];
/// North can alternate reasoning and answer spans. The initial reasoning marker
/// lives in the prompt; subsequent markers are present in decoded output.
pub fn north_output(mut rest: &str, mut thinking: bool) -> ChatOutput {
    let mut output = ChatOutput::default();
    while !rest.is_empty() {
        if let Some(token) = NORTH_CONTROLS
            .iter()
            .find(|token| rest.starts_with(**token))
        {
            match *token {
                "<|START_THINKING|>" => thinking = true,
                "<|END_THINKING|>" | "<|START_TEXT|>" => thinking = false,
                _ => {}
            }
            rest = &rest[token.len()..];
        } else if NORTH_CONTROLS.iter().any(|token| token.starts_with(rest)) {
            // Do not display a partially decoded protocol marker.
            break;
        } else {
            let first = rest.chars().next().unwrap().len_utf8();
            let end = rest[first..].find('<').map_or(rest.len(), |i| first + i);
            let target = if thinking {
                &mut output.reasoning
            } else {
                &mut output.text
            };
            target.push_str(&rest[..end]);
            rest = &rest[end..];
        }
    }
    output
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thinking_capabilities_and_streaming() {
        assert!(
            ModelCapabilities::default()
                .resolve(GenerationOptions {
                    thinking: Some(true),
                    ..Default::default()
                })
                .is_err()
        );
        let budget_capabilities = ModelCapabilities {
            thinking: true,
            thinking_budget: true,
            default_thinking: false,
        };
        let budget_options = GenerationOptions {
            thinking_budget: Some(32),
            ..Default::default()
        };
        assert_eq!(
            budget_capabilities
                .resolve(budget_options)
                .unwrap()
                .thinking,
            Some(true)
        );
        assert_eq!(
            budget_capabilities
                .resolve(GenerationOptions {
                    thinking: Some(false),
                    ..budget_options
                })
                .unwrap()
                .thinking,
            Some(false)
        );
        assert!(
            ModelCapabilities::default()
                .resolve(budget_options)
                .is_err()
        );
        let unsupported = ModelCapabilities::default();
        let resolved = unsupported.resolve(GenerationOptions::default()).unwrap();
        assert!(unsupported.resolve(resolved).is_ok());
        let capabilities = ModelCapabilities {
            thinking: true,
            thinking_budget: true,
            default_thinking: true,
        };
        assert_eq!(
            capabilities
                .resolve(GenerationOptions::default())
                .unwrap()
                .thinking,
            Some(true)
        );
        assert_eq!(
            capabilities
                .resolve(GenerationOptions {
                    thinking: Some(false),
                    ..Default::default()
                })
                .unwrap()
                .thinking,
            Some(false)
        );
    }
    #[test]
    fn north_thinking_templates_and_interleaved_output() {
        let output = north_output(
            "計算<|END_THINKING|><|START_TEXT|>391<|END_TEXT|><|START_THINKING|>check<|END_THINKING|><|START_TEXT|>!<|END_TEXT|>",
            true,
        );
        assert_eq!(output.reasoning, "計算check");
        assert_eq!(output.text, "391!");
        for end in 1.."<|END_THINKING|>".len() {
            let partial = format!("plan{}", &"<|END_THINKING|>"[..end]);
            assert_eq!(north_output(&partial, true).reasoning, "plan");
        }
        let direct = north_output("<|START_TEXT|>a < b<|END_TEXT|>", false);
        assert_eq!(direct.text, "a < b");
        assert!(direct.reasoning.is_empty());
        let interrupted = north_output("still thinking", true);
        assert!(interrupted.text.is_empty());
        assert_eq!(interrupted.reasoning, "still thinking");
    }
}
