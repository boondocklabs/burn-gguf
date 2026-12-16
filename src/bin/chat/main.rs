//! Terminal chat and single-prompt inference for GGUF models.
mod budget;
mod hub;
mod markdown;
mod worker;
use burn_gguf::{GenerationOptions, ModelCapabilities, PrefillPrecision, sampling};
use crossterm::{
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEventKind,
        KeyModifiers,
    },
    execute,
};
use markdown::TranscriptMessage;
use ratatui::{
    layout::{Constraint, Layout},
    style::{Color, Style},
    text::{Line, Text},
    widgets::{Block, Borders, Paragraph, Wrap},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
use worker::{Message, Request};

#[derive(Clone)]
pub struct Config {
    model: String,
    tokenizer: String,
    system: String,
    prompt: Option<String>,
    max_tokens: Option<usize>,
    q8: bool,
    prefill: Option<PrefillPrecision>,
    f16: bool,
    generation: GenerationOptions,
    hub: hub::Options,
    download_only: bool,
    sampling: sampling::Options,
    seed: Option<u64>,
}
impl Config {
    fn parse() -> anyhow::Result<Option<Self>> {
        let mut cfg = Self {
            model: String::new(),
            tokenizer: String::new(),
            system: String::new(),
            prompt: None,
            max_tokens: None,
            q8: false,
            prefill: None,
            f16: true,
            generation: GenerationOptions::default(),
            hub: hub::Options {
                offline: std::env::var("HF_HUB_OFFLINE")
                    .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE")),
                ..Default::default()
            },
            download_only: false,
            sampling: sampling::Options::default(),
            seed: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--hf-repo" => cfg.hub.repo = Some(value()?),
                "--hf-file" => cfg.hub.file = Some(value()?),
                "--revision" => cfg.hub.revision = value()?,
                "--tokenizer-repo" => cfg.hub.tokenizer_repo = Some(value()?),
                "--tokenizer-revision" => cfg.hub.tokenizer_revision = Some(value()?),
                "--cache-dir" => cfg.hub.cache_dir = Some(value()?.into()),
                "--offline" => cfg.hub.offline = true,
                "--download-only" => cfg.download_only = true,
                "--tokenizer" => cfg.tokenizer = value()?,
                "--system" => cfg.system = value()?,
                "--prompt" => cfg.prompt = Some(value()?),
                "--thinking" => {
                    cfg.generation.thinking = match value()?.as_str() {
                        "on" => Some(true),
                        "off" => Some(false),
                        "auto" => None,
                        _ => anyhow::bail!("thinking must be on, off, or auto"),
                    }
                }
                "--thinking-budget" => cfg.generation.thinking_budget = Some(value()?.parse()?),
                "--max-tokens" => cfg.max_tokens = Some(value()?.parse()?),
                "--temperature" => cfg.sampling.temperature = value()?.parse()?,
                "--top-p" => cfg.sampling.top_p = value()?.parse()?,
                "--top-k" => cfg.sampling.top_k = value()?.parse()?,
                "--repeat-penalty" | "--repetition-penalty" => {
                    cfg.sampling.repeat_penalty = value()?.parse()?
                }
                "--repeat-last-n" => cfg.sampling.repeat_last_n = value()?.parse()?,
                "--seed" => cfg.seed = Some(value()?.parse()?),
                "--activation-type" => {
                    cfg.q8 = match value()?.as_str() {
                        "q8" => true,
                        "f32" => false,
                        _ => anyhow::bail!("activation type must be f32 or q8"),
                    }
                }
                "--prefill-precision" => {
                    cfg.prefill = match value()?.as_str() {
                        "auto" => None,
                        "default" => Some(PrefillPrecision::Default),
                        "fp8" => Some(PrefillPrecision::Fp8),
                        _ => anyhow::bail!("prefill precision must be auto, default, or fp8"),
                    }
                }
                "--kv-cache-type" => {
                    cfg.f16 = match value()?.as_str() {
                        "f16" => true,
                        "f32" => false,
                        _ => anyhow::bail!("KV type must be f16 or f32"),
                    }
                }
                "--help" | "-h" => {
                    println!(
                        "chat [MODEL.gguf | OWNER/REPO:QUANT | --hf-repo OWNER/REPO --hf-file FILE.gguf]\n  [--tokenizer PATH | --tokenizer-repo OWNER/REPO] [--revision REV] [--tokenizer-revision REV]\n  [--cache-dir DIR] [--offline] [--download-only]\n  [--prompt TEXT] [--system TEXT] [--max-tokens N] [--thinking on|off|auto] [--thinking-budget N]\n  [--activation-type f32|q8] [--kv-cache-type f16|f32] [--prefill-precision auto|default|fp8]\nExample: chat North-Q4_K_M.gguf --tokenizer tokenizer.json\n--prompt prints one reply without opening the TUI.\nShorthand resolves the quant and tokenizer from Hub metadata; --tokenizer-repo overrides discovery.\nEnvironment: CHAT_GGUF, CHAT_TOKENIZER, HF_HUB_CACHE, HF_HOME, HF_TOKEN, HF_ENDPOINT, HF_HUB_OFFLINE\nF2 thinking · Enter send · Alt-Enter newline · Esc stop · PgUp/PgDn scroll · Ctrl-N new chat · Ctrl-U clear input · Ctrl-C quit"
                    );
                    println!(
                        "Sampling: --temperature 0.8 --top-p 0.95 --top-k 40 --repeat-penalty 1.1 --repeat-last-n 128 [--seed N]\nTemperature 0 selects greedy decoding; top-k 0 disables top-k. Repetition penalty applies to the current reply; EOS stays eligible."
                    );
                    return Ok(None);
                }
                _ if !arg.starts_with('-') && cfg.model.is_empty() => cfg.model = arg,
                _ => anyhow::bail!("unknown argument {arg}"),
            }
        }
        if cfg.model.is_empty() && cfg.hub.repo.is_none() {
            cfg.model = std::env::var("CHAT_GGUF").unwrap_or_default();
        }
        cfg.hub.shorthand(&mut cfg.model)?;
        if cfg.tokenizer.is_empty() && cfg.hub.tokenizer_repo.is_none() {
            cfg.tokenizer = std::env::var("CHAT_TOKENIZER").unwrap_or_default();
        }
        cfg.hub.validate(&cfg.model, &cfg.tokenizer)?;
        cfg.sampling.validate()?;
        anyhow::ensure!(
            cfg.max_tokens.is_none_or(|n| n > 0),
            "max tokens must be positive"
        );
        if let Some(prompt) = &cfg.prompt {
            anyhow::ensure!(!prompt.trim().is_empty(), "--prompt must contain text");
            anyhow::ensure!(
                !cfg.download_only,
                "--prompt and --download-only cannot be combined"
            );
        }
        Ok(Some(cfg))
    }
}
#[derive(Default)]
struct App {
    capabilities: ModelCapabilities,
    generation: GenerationOptions,
    history: Vec<TranscriptMessage>,
    input: String,
    cursor: usize,
    ready: bool,
    busy: bool,
    status: String,
    scroll: u16,
}
fn clean(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
        .collect::<String>()
        .replace('\t', "    ")
}
impl App {
    fn insert(&mut self, text: &str) {
        let text = clean(text);
        self.input.insert_str(self.cursor, &text);
        self.cursor += text.len();
    }
    fn backspace(&mut self) {
        if let Some((i, _)) = self.input[..self.cursor].char_indices().next_back() {
            self.input.drain(i..self.cursor);
            self.cursor = i;
        }
    }
    fn finish(&mut self) {
        self.busy = false;
        if self
            .history
            .last()
            .map(|entry| &entry.message)
            .is_some_and(|m| m.assistant && m.text.is_empty() && m.reasoning.is_empty())
        {
            self.history.pop();
        }
    }
    fn draw(&mut self, frame: &mut ratatui::Frame) {
        let height = frame.area().height;
        let input_height = (self.input.lines().count().min(6) as u16 + 2)
            .clamp(3, 8)
            .min(height.saturating_sub(3).max(1));
        let areas = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(input_height),
            Constraint::Length(2),
        ])
        .split(frame.area());
        let transcript_width = areas[0].width.saturating_sub(2);
        let mut lines = Vec::new();
        if self.history.is_empty() {
            lines.push(Line::from("Ask a question to start a conversation."));
        }
        for entry in &mut self.history {
            let m = &entry.message;
            lines.push(Line::styled(
                if m.assistant { "Assistant" } else { "You" },
                Style::default().fg(if m.assistant {
                    Color::Cyan
                } else {
                    Color::Yellow
                }),
            ));
            if !m.reasoning.is_empty() {
                lines.push(Line::styled(
                    "Thinking",
                    Style::default().fg(Color::DarkGray),
                ));
                lines.extend(
                    clean(&m.reasoning)
                        .lines()
                        .map(|s| Line::styled(s.to_owned(), Style::default().fg(Color::DarkGray))),
                );
                lines.push(Line::from(""));
            }
            lines.extend(entry.display_lines(transcript_width));
            lines.push(Line::from(""));
        }
        if !self.history.is_empty() {
            lines.pop();
        }
        let transcript = Paragraph::new(Text::from(lines))
            .wrap(Wrap { trim: false })
            .block(Block::default().borders(Borders::ALL).title(format!(
                    " Native GGUF chat · thinking {} · budget {} ",
                    if self.generation.thinking.unwrap_or(
                        self.generation.thinking_budget.is_some()
                            || self.capabilities.default_thinking
                    ) {
                        "on"
                    } else {
                        "off"
                    },
                    self.generation
                        .thinking_budget
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "unlimited".into())
                )));
        let content_height = transcript
            .line_count(transcript_width)
            .min(u16::MAX as usize) as u16;
        // line_count includes the block's top and bottom borders.
        let bottom = content_height.saturating_sub(areas[0].height);
        frame.render_widget(
            transcript.scroll((bottom.saturating_sub(self.scroll), 0)),
            areas[0],
        );
        // Render a cursor marker inside wrapped text; this also works for wide and combining characters.
        let mut input = clean(&self.input[..self.cursor]);
        input.push('▏');
        input.push_str(&clean(&self.input[self.cursor..]));
        let input = Paragraph::new(input).wrap(Wrap { trim: false }).block(
            Block::default().borders(Borders::ALL).title(if self.busy {
                " Draft (Esc stops reply) "
            } else {
                " Message "
            }),
        );
        let cursor_lines = Paragraph::new(format!("{}▏", clean(&self.input[..self.cursor])))
            .wrap(Wrap { trim: false })
            .line_count(areas[1].width.saturating_sub(2));
        frame.render_widget(
            input.scroll((
                cursor_lines.saturating_sub(areas[1].height.saturating_sub(2) as usize) as u16,
                0,
            )),
            areas[1],
        );
        frame.render_widget(Paragraph::new(vec![Line::from(clean(&self.status)),Line::from("F2 thinking · Enter send · Alt-Enter newline · Esc stop · PgUp/PgDn scroll · Ctrl-N new · Ctrl-C quit")]),areas[2]);
    }
}
struct TerminalGuard;
impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = execute!(std::io::stdout(), DisableBracketedPaste);
        ratatui::restore();
    }
}
fn main() -> anyhow::Result<()> {
    let Some(mut cfg) = Config::parse()? else {
        return Ok(());
    };
    if cfg.download_only {
        let (model, tokenizer) = cfg
            .hub
            .resolve(&cfg.model, &cfg.tokenizer, |s| eprintln!("{s}"))?;
        println!(
            "{}",
            serde_json::json!({"model": model, "tokenizer": tokenizer})
        );
        return Ok(());
    }
    // Reject missing explicit local paths before taking over the terminal.
    if cfg.hub.repo.is_none() {
        std::fs::metadata(&cfg.model)?;
    }
    if !cfg.tokenizer.is_empty() {
        std::fs::metadata(&cfg.tokenizer)?;
    }
    if let Some(prompt) = cfg.prompt.take() {
        return run_prompt(cfg, prompt);
    }
    let (requests, rx) = mpsc::channel();
    let (tx, events) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    let generation = cfg.generation;
    let sampling = cfg.sampling.description();
    // Keep runtime diagnostics away from the alternate screen. CUDA libraries may still print fatal errors.
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::sink)
        .try_init();
    let mut terminal = ratatui::init();
    let _guard = TerminalGuard;
    execute!(std::io::stdout(), EnableBracketedPaste)?;
    let ui_panic_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().name() != Some("chat-inference") {
            ui_panic_hook(info);
        }
    }));
    let _worker = std::thread::Builder::new()
        .name("chat-inference".into())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker::run(cfg, rx, tx.clone(), worker_cancel)
            }));
            let error = match outcome {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(_) => {
                    Some("Inference worker panicked. Restart chat to reload the model.".into())
                }
            };
            if let Some(e) = error {
                let _ = tx.send(worker::Event::Error(e));
            }
        })?;
    let mut app = App {
        generation,
        status: "Resolving model and tokenizer…".into(),
        ..Default::default()
    };
    let result = (|| -> anyhow::Result<()> {
        loop {
            loop {
                match events.try_recv() {
                    Ok(worker::Event::Status(s)) => app.status = s,
                    Ok(worker::Event::Ready(capabilities, context)) => {
                        app.capabilities = capabilities;
                        app.ready = true;
                        app.status = format!("Ready · {context} token context · {sampling}");
                    }
                    Ok(worker::Event::Text(s)) => {
                        if let Some(entry) = app.history.last_mut().filter(|e| e.message.assistant)
                        {
                            entry.update(s);
                        }
                    }
                    Ok(worker::Event::Done) => {
                        if cancel.load(Ordering::Relaxed) {
                            app.status = "Stopped".into();
                        }
                        app.finish();
                    }
                    Ok(worker::Event::Error(e)) => {
                        app.status = format!("Error: {e}");
                        app.finish();
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        app.ready = false;
                        app.busy = false;
                        break;
                    }
                }
            }
            terminal.draw(|f| app.draw(f))?;
            if !event::poll(Duration::from_millis(33))? {
                continue;
            }
            match event::read()? {
                Event::Paste(s) => app.insert(&s),
                Event::Key(k) if k.kind != KeyEventKind::Release => {
                    let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
                    match k.code {
                        KeyCode::Char('c') if ctrl => break,
                        KeyCode::F(2) if app.ready && !app.busy => {
                            if app.capabilities.thinking {
                                let enabled = app.generation.thinking.unwrap_or(
                                    app.generation.thinking_budget.is_some()
                                        || app.capabilities.default_thinking,
                                );
                                app.generation.thinking = Some(!enabled);
                                app.status =
                                    format!("Thinking {}", if enabled { "off" } else { "on" });
                            } else {
                                app.status = "This model does not support thinking".into();
                            }
                        }
                        KeyCode::Esc if app.busy => {
                            cancel.store(true, Ordering::Relaxed);
                            app.status = "Stopping…".into();
                        }
                        KeyCode::Char('n') if ctrl && !app.busy => {
                            requests.send(Request::Reset)?;
                            app.history.clear();
                            app.scroll = 0;
                            app.status = "New conversation".into();
                        }
                        KeyCode::Char('u') if ctrl => {
                            app.input.clear();
                            app.cursor = 0;
                        }
                        KeyCode::PageUp => app.scroll = app.scroll.saturating_add(10),
                        KeyCode::PageDown => app.scroll = app.scroll.saturating_sub(10),
                        KeyCode::Enter
                            if k.modifiers
                                .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) =>
                        {
                            app.insert("\n")
                        }
                        KeyCode::Enter
                            if app.ready && !app.busy && !app.input.trim().is_empty() =>
                        {
                            cancel.store(false, Ordering::Relaxed);
                            app.history.push(
                                Message {
                                    assistant: false,
                                    text: std::mem::take(&mut app.input),
                                    reasoning: String::new(),
                                }
                                .into(),
                            );
                            app.cursor = 0;
                            requests.send(Request::Generate {
                                history: app.history.iter().map(|e| e.message.clone()).collect(),
                                options: app.generation,
                            })?;
                            app.history.push(
                                Message {
                                    assistant: true,
                                    text: String::new(),
                                    reasoning: String::new(),
                                }
                                .into(),
                            );
                            app.busy = true;
                            app.scroll = 0;
                            app.status = "Generating…".into();
                        }
                        KeyCode::Backspace => app.backspace(),
                        KeyCode::Delete if app.cursor < app.input.len() => {
                            app.input.remove(app.cursor);
                        }
                        KeyCode::Left => {
                            app.cursor = app.input[..app.cursor]
                                .char_indices()
                                .next_back()
                                .map(|(i, _)| i)
                                .unwrap_or(0);
                        }
                        KeyCode::Right => {
                            if let Some(c) = app.input[app.cursor..].chars().next() {
                                app.cursor += c.len_utf8();
                            }
                        }
                        KeyCode::Home => app.cursor = 0,
                        KeyCode::End => app.cursor = app.input.len(),
                        KeyCode::Char(c) if !ctrl && !k.modifiers.contains(KeyModifiers::ALT) => {
                            app.insert(&c.to_string())
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(())
    })();
    cancel.store(true, Ordering::Relaxed);
    drop(requests);
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    _worker
        .join()
        .map_err(|_| anyhow::anyhow!("chat worker panicked during shutdown"))?;
    result
}

fn run_prompt(mut cfg: Config, prompt: String) -> anyhow::Result<()> {
    cfg.max_tokens.get_or_insert(128);
    let (requests, rx) = mpsc::channel();
    requests.send(Request::Generate {
        history: vec![Message {
            assistant: false,
            text: prompt,
            reasoning: String::new(),
        }],
        options: cfg.generation,
    })?;
    drop(requests);

    let (tx, events) = mpsc::channel();
    std::thread::scope(|scope| {
        let worker =
            scope.spawn(move || worker::run(cfg, rx, tx, Arc::new(AtomicBool::new(false))));
        let mut reply = String::new();
        let mut outcome = None;
        for event in events {
            match event {
                worker::Event::Status(status) => eprintln!("{status}"),
                worker::Event::Ready(..) => {}
                worker::Event::Text(output) => reply = output.text,
                worker::Event::Done => outcome = Some(Ok(())),
                worker::Event::Error(error) => outcome = Some(Err(anyhow::anyhow!(error))),
            }
        }
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("inference worker panicked"))??;
        outcome.ok_or_else(|| anyhow::anyhow!("inference ended before completing the reply"))??;
        println!("{reply}");
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_edit_and_sanitization() {
        let mut a = App::default();
        a.insert("é猫\u{1b}[31m");
        assert_eq!(a.input, "é猫[31m");
        a.cursor = "é猫".len();
        a.backspace();
        assert_eq!(a.input, "é[31m");
        assert_eq!(a.cursor, 2);
        a.insert("\nλ");
        assert_eq!(a.input, "é\nλ[31m");
    }
    #[test]
    fn render_small_and_scrolled() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut a = App {
            ready: true,
            status: "Ready".into(),
            ..Default::default()
        };
        a.history.push(
            Message {
                assistant: true,
                reasoning: String::new(),
                text: (0..100).map(|i| format!("line {i:03} 猫\n\n")).collect(),
            }
            .into(),
        );
        for (w, h) in [(80, 24), (20, 8), (1, 1)] {
            a.scroll = 0;
            let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
            t.draw(|f| a.draw(f)).unwrap();
            let visible = |t: &Terminal<TestBackend>| {
                let mut text = String::new();
                for y in 0..h {
                    for x in 0..w {
                        text.push_str(t.backend().buffer()[(x, y)].symbol());
                    }
                }
                text
            };
            if w > 1 {
                assert!(visible(&t).contains("line 099"));
            }
            a.scroll = 20;
            t.draw(|f| a.draw(f)).unwrap();
            if w > 1 {
                assert!(!visible(&t).contains("line 099"));
            }
        }
    }
}
