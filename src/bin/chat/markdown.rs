use burn_gguf::ChatOutput;
use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use tui_markdown::{Options, StyleSheet};

use super::{clean, worker::Message};

pub(super) struct TranscriptMessage {
    pub(super) message: Message,
    markdown: Option<(u16, Vec<Line<'static>>)>,
}

impl From<Message> for TranscriptMessage {
    fn from(message: Message) -> Self {
        Self {
            message,
            markdown: None,
        }
    }
}

impl TranscriptMessage {
    pub(super) fn update(&mut self, output: ChatOutput) {
        if self.message.text != output.text {
            self.message.text = output.text;
            self.markdown = None;
        }
        self.message.reasoning = output.reasoning;
    }

    pub(super) fn display_lines(&mut self, width: u16) -> Vec<Line<'static>> {
        if !self.message.assistant {
            return clean(&self.message.text)
                .lines()
                .map(|line| Line::from(line.to_owned()))
                .collect();
        }
        if self
            .markdown
            .as_ref()
            .is_some_and(|(cached, _)| *cached != width)
        {
            self.markdown = None;
        }
        self.markdown
            .get_or_insert_with(|| (width, render(&self.message.text, width)))
            .1
            .clone()
    }
}

#[derive(Clone)]
struct ChatStyles;

impl StyleSheet for ChatStyles {
    fn heading(&self, _level: u8) -> Style {
        Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
    }

    fn heading_marker(&self, _level: u8) -> &str {
        ""
    }

    fn code(&self) -> Style {
        Style::new().fg(Color::LightYellow)
    }

    fn code_block_fence(&self) -> &str {
        ""
    }
}

fn render(input: &str, width: u16) -> Vec<Line<'static>> {
    let input = clean(input);
    let options = Options::new(ChatStyles).table_width(width.max(1));
    tui_markdown::from_str_with_options(&input, &options)
        .lines
        .into_iter()
        .map(|line| {
            let spans = line.spans.into_iter().map(|span| {
                // Markdown entities can introduce controls after the input is cleaned.
                let content = if span.content.chars().any(char::is_control) {
                    clean(&span.content).replace('\n', " ")
                } else {
                    span.content.into_owned()
                };
                Span::styled(content, span.style)
            });
            let mut rendered = Line::from_iter(spans).style(line.style);
            rendered.alignment = line.alignment;
            rendered
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_partial_and_completed_reply() {
        let partial = "## Summary\n\n- **bold** and `inline`\n\n```rust\n    let x = 1;";
        let mut entry = TranscriptMessage::from(Message {
            assistant: true,
            text: partial.into(),
            reasoning: String::new(),
        });
        let lines = entry.display_lines(80);
        let visible = |lines: &[Line<'_>]| {
            lines
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n")
        };
        let text = visible(&lines);
        assert!(text.contains("Summary") && text.contains("    let x = 1;"));
        assert!(!text.contains("##") && !text.contains("```") && !text.contains("**"));
        assert!(lines.iter().flat_map(|line| &line.spans).any(|span| {
            span.content == "bold" && span.style.add_modifier.contains(Modifier::BOLD)
        }));

        let complete = format!("{partial}\n```\n\nDone");
        entry.update(ChatOutput {
            text: complete.clone(),
            reasoning: String::new(),
        });
        assert!(
            visible(&entry.display_lines(80))
                .trim_end()
                .ends_with("Done")
        );
        assert_eq!(entry.message.text, complete);
    }

    #[test]
    fn reflows_tables_and_strips_decoded_controls() {
        let mut entry = TranscriptMessage::from(Message {
            assistant: true,
            text: "| Column | Value |\n| --- | --- |\n| Long text that should wrap | abc&#27;def |"
                .into(),
            reasoning: String::new(),
        });
        let wide = entry.display_lines(80);
        let narrow = entry.display_lines(20);
        assert!(narrow.len() > wide.len());
        let text = wide.iter().map(ToString::to_string).collect::<String>();
        assert!(text.contains("abcdef"));
        assert!(!text.contains('\u{1b}'));
    }
}
