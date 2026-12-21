//! Greedy North chat with a companion DSpark checkpoint.
use anyhow::{Context, Result, ensure};
use burn_gguf::{
    ChatMessage, DecoderModel, GenerationOptions, GgufLoader, LoadOptions,
    burn::tensor::Device,
    model::{
        chat_template::ChatTemplate,
        cohere::{NorthMiniCode, dspark::DSpark},
        inference::{NORTH_CONTROLS, north_output},
    },
};
use tokenizers::{AddedToken, Tokenizer};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let [weights, draft, tokenizer_path, text]: [String; 4] = args
        .by_ref()
        .take(4)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            anyhow::anyhow!(
                "usage: north_dspark NORTH.gguf DSPARK_DIR_OR_GGUF tokenizer.json PROMPT [2|4|8] [DRAFT_LENGTH]"
            )
        })?;
    let width = args.next().map(|s| s.parse::<usize>()).transpose()?;
    let length = args.next().map(|s| s.parse::<usize>()).transpose()?;
    ensure!(
        args.next().is_none(),
        "unexpected argument after draft length"
    );
    let loader = GgufLoader::open(&weights)?;
    ensure!(
        loader.model().model_family() == NorthMiniCode::ARCHITECTURE,
        "expected North Mini Code target"
    );
    let mut tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
    let special: Vec<_> = NORTH_CONTROLS
        .iter()
        .filter(|s| tokenizer.token_to_id(s).is_some())
        .map(|&s| AddedToken::from(s, true))
        .collect();
    tokenizer.add_special_tokens(&special);
    let stop = tokenizer
        .token_to_id("<|END_OF_TURN_TOKEN|>")
        .context("missing North end of turn token")?;
    let rendered = ChatTemplate::from_gguf(&loader)?.render(
        &[ChatMessage {
            assistant: false,
            text,
            reasoning: String::new(),
        }],
        "",
        GenerationOptions {
            thinking: Some(false),
            ..Default::default()
        },
    )?;
    let input = tokenizer
        .encode(rendered, false)
        .map_err(anyhow::Error::msg)?;
    #[cfg(feature = "metal")]
    let device = Device::metal();
    #[cfg(all(not(feature = "metal"), feature = "vulkan"))]
    let device = Device::vulkan(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(not(any(feature = "metal", feature = "vulkan")))]
    let device = Device::cuda(0);
    let target = NorthMiniCode::load_decoder(&loader, LoadOptions::default(), &device)?;
    let mut draft = DSpark::load(&target, draft)?;
    if let Some(width) = width {
        draft.set_verification_width(width)?;
    }
    if let Some(length) = length {
        draft.set_draft_length(length)?;
    }
    let output = draft.generate(input.get_ids(), 32, &[stop])?;
    let decoded = tokenizer
        .decode(&output.tokens, false)
        .map_err(anyhow::Error::msg)?;
    println!("{}", north_output(&decoded, false).text);
    eprintln!(
        "Accepted {} of {} proposed tokens ({} compared) in {} blocks. Graph replays (draft/target) {}/{} at width {}",
        output.accepted,
        output.proposed,
        output.compared,
        output.blocks,
        output.draft_replays,
        output.verifier_replays,
        output.verification_width
    );
    Ok(())
}
