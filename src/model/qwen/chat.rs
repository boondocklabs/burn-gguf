use crate::model::inference::{ChatOutput, ChatStyle, ThinkingProtocol};

pub(in crate::model) const QWEN35: ChatStyle = ChatStyle {
    thinking: ThinkingProtocol {
        start: "<think>",
        end: "</think>",
        answer_prefix: "</think>\n\n",
    },
    default_thinking: false,
    parse: qwen_output,
    controls: &[],
    stops: &["<|im_end|>", "<|endoftext|>"],
};
pub(in crate::model) const QWEN3: ChatStyle = ChatStyle {
    controls: &[
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
    ],
    ..QWEN35
};

fn qwen_output(text: &str, thinking: bool) -> ChatOutput {
    if thinking {
        if let Some((reasoning, answer)) = text.split_once("</think>") {
            ChatOutput {
                text: answer.trim_start().to_owned(),
                reasoning: reasoning.trim_start_matches("<think>").trim().to_owned(),
            }
        } else {
            // An incomplete delimiter must not flash as reasoning while streaming.
            let mut end = text.len();
            for n in 1.."</think>".len() {
                if text.ends_with(&"</think>"[..n]) {
                    end = text.len() - n;
                }
            }
            ChatOutput {
                text: String::new(),
                reasoning: text[..end].trim_start_matches("<think>").trim().to_owned(),
            }
        }
    } else {
        ChatOutput {
            text: text.to_owned(),
            reasoning: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_output_handles_partial_delimiters() {
        assert_eq!(qwen_output("check this</thi", true).reasoning, "check this");
        let output = qwen_output("check this</think>\n\n42", true);
        assert_eq!(output.reasoning, "check this");
        assert_eq!(output.text, "42");
        assert_eq!(qwen_output("direct", false).text, "direct");
    }
}
