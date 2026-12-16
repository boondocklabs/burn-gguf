//! Generate a short reply from a local North Mini Code GGUF on CUDA.
use anyhow::{Context, ensure};
use burn_gguf::{
    ChatMessage, GenerationOptions, GgufLoader, LoadOptions, burn::tensor::Device, load_text_model,
};
use tokenizers::{AddedToken, Tokenizer};

fn main() -> anyhow::Result<()> {
    let [weights, tokenizer_path, prompt]: [String; 3] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("usage: north MODEL.gguf tokenizer.json PROMPT"))?;
    let loader = GgufLoader::open(&weights)?;
    let model = load_text_model(&loader, LoadOptions::default(), &Device::cuda(0))?;
    ensure!(
        model.info().architecture == "cohere2moe",
        "expected a North Mini Code checkpoint"
    );
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;
    let special_tokens: Vec<_> = model
        .control_tokens()
        .iter()
        .filter(|token| tokenizer.token_to_id(token).is_some())
        .map(|&token| AddedToken::from(token, true))
        .collect();
    tokenizer.add_special_tokens(&special_tokens);
    let options = GenerationOptions {
        thinking: Some(false),
        ..Default::default()
    };
    let prompt = model.chat_prompt(
        &[ChatMessage {
            assistant: false,
            text: prompt,
            reasoning: String::new(),
        }],
        "",
        options,
    )?;
    let encoded = tokenizer
        .encode(prompt, false)
        .map_err(anyhow::Error::msg)?;
    let input = encoded.get_ids();
    let limit = 32.min(model.info().context.saturating_sub(input.len()));
    ensure!(limit > 0, "prompt fills the model context");
    let mut session = model.new_session(input.len() + limit);
    let mut chunks = input
        .chunks(model.prefill_chunk_size(input.len()))
        .peekable();
    let mut logits = loop {
        let chunk = chunks.next().context("empty prompt")?;
        if chunks.peek().is_none() {
            break session.prefill(chunk)?.try_to_data()?.try_to_vec::<f32>()?;
        }
        session.prefill_without_logits(chunk)?;
    };
    let stop: Vec<_> = model
        .stop_tokens()
        .iter()
        .filter_map(|token| tokenizer.token_to_id(token))
        .collect();
    let mut reply = Vec::new();
    for step in 0..limit {
        let token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty logits")?
            .0 as u32;
        if stop.contains(&token) {
            break;
        }
        reply.push(token);
        if step + 1 < limit {
            logits = session.decode(token)?;
        }
    }
    let text = tokenizer
        .decode(&reply, false)
        .map_err(anyhow::Error::msg)?;
    println!("{}", model.parse_output(&text, options).text);
    Ok(())
}
