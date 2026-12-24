//! Apply a HuggingFace chat_template (Jinja2) to a list of messages.
//!
//! Modern instruct models — SmolLM2, Llama-3, Mistral, Qwen2 — ship a
//! `chat_template` string inside `tokenizer_config.json`. Without
//! applying it, the model gets a flat concatenation of message contents
//! and behaves erratically (no role separators, no `<|im_start|>`
//! markers). We parse the config bytes, pull out the relevant fields,
//! and render via `minijinja`.

use minijinja::{
    value::{Serde, Value},
    Environment,
};
use serde::Deserialize;
use tracing::warn;

use crate::api::Message;

/// Parsed view of the `tokenizer_config.json` fields the server uses to
/// format chat messages.
#[derive(Debug, Clone, Default)]
pub struct ChatFormat {
    /// Raw Jinja2 template body. Empty when none was bundled.
    pub template: String,
    /// `bos_token` / `eos_token` string forms — passed into the
    /// template context. The HF tokenizer files sometimes wrap these in
    /// an object (`{"content": "..."}`); we flatten to the string form.
    pub bos_token: Option<String>,
    /// End-of-sequence token exposed to the chat template.
    pub eos_token: Option<String>,
}

impl ChatFormat {
    /// Parse the embedded `tokenizer_config.json` bytes. Returns `None`
    /// when the bytes are empty (no config bundled) or parsing fails.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let raw: RawTokenizerConfig = match serde_json::from_slice(bytes) {
            Ok(r) => r,
            Err(e) => {
                warn!("tokenizer_config.json parse failed: {}. ignoring.", e);
                return None;
            }
        };
        let template = raw.chat_template.unwrap_or_default();
        Some(Self {
            template,
            bos_token: raw.bos_token.and_then(flatten_token),
            eos_token: raw.eos_token.and_then(flatten_token),
        })
    }

    /// Returns true when the bundled template is usable.
    pub fn has_template(&self) -> bool {
        !self.template.is_empty()
    }

    /// Check that a bundled template can be installed by minijinja.
    /// This catches malformed production artifacts at server startup,
    /// before a health check can claim that the model is ready.
    pub fn validate(&self) -> Result<(), minijinja::Error> {
        if !self.has_template() {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "missing chat_template",
            ));
        }
        let mut env = Environment::new();
        install_helpers(&mut env);
        env.add_template("chat", &self.template)?;
        Ok(())
    }

    /// Render without fallback. Production serving uses this entry point
    /// so an invalid message/template combination becomes an HTTP error
    /// instead of silently changing the model input.
    pub fn try_render(&self, messages: &[Message]) -> Result<String, minijinja::Error> {
        self.validate()?;
        let mut env = Environment::new();
        install_helpers(&mut env);
        env.add_template("chat", &self.template)?;
        let tmpl = env.get_template("chat")?;
        let messages_val: Vec<Value> = messages
            .iter()
            .map(|m| {
                Value::from(Serde(serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                })))
            })
            .collect();
        let ctx = minijinja::context! {
            messages => messages_val,
            bos_token => self.bos_token.clone().unwrap_or_default(),
            eos_token => self.eos_token.clone().unwrap_or_default(),
            add_generation_prompt => true,
        };
        tmpl.render(ctx)
    }

    /// Render the chat template over the given messages. Falls back to
    /// a flat join when the template is missing or the renderer errors
    /// out.
    pub fn render(&self, messages: &[Message]) -> String {
        if !self.has_template() {
            return fallback_join(messages);
        }
        match self.try_render(messages) {
            Ok(s) => s,
            Err(e) => {
                warn!("chat_template render failed: {}. using fallback.", e);
                fallback_join(messages)
            }
        }
    }
}

fn install_helpers(env: &mut Environment<'_>) {
    // The HF Llama-3 / Mistral / Qwen templates use `strftime_now`
    // and `raise_exception`. These shims provide the expected interface
    // without granting templates host capabilities.
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_function(
        "strftime_now",
        |_fmt: String| -> Result<String, minijinja::Error> {
            // Returning empty is deterministic and avoids injecting the
            // server clock into quality/performance comparisons.
            Ok(String::new())
        },
    );
}

fn fallback_join(messages: &[Message]) -> String {
    messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Deserialize)]
struct RawTokenizerConfig {
    chat_template: Option<String>,
    bos_token: Option<MaybeWrapped>,
    eos_token: Option<MaybeWrapped>,
}

/// Some tokenizer_config.json files store special tokens as plain
/// strings (`"<s>"`); others wrap them as objects with a `content` key.
/// Accept both.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MaybeWrapped {
    Bare(String),
    Wrapped { content: String },
}

fn flatten_token(t: MaybeWrapped) -> Option<String> {
    match t {
        MaybeWrapped::Bare(s) => Some(s),
        MaybeWrapped::Wrapped { content } => Some(content),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn no_template_returns_join() {
        let fmt = ChatFormat::default();
        let rendered = fmt.render(&[msg("user", "hello"), msg("assistant", "hi")]);
        assert_eq!(rendered, "hello\nhi");
        assert!(fmt.try_render(&[msg("user", "hello")]).is_err());
    }

    #[test]
    fn parses_chatml_template_and_renders() {
        // A trimmed ChatML-style template: enough to exercise message
        // iteration, role checks, and special-token interpolation.
        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
        let cfg = serde_json::json!({
            "chat_template": template,
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
        });
        let fmt = ChatFormat::parse(cfg.to_string().as_bytes()).unwrap();
        assert!(fmt.has_template());
        let rendered = fmt.render(&[msg("user", "hello"), msg("assistant", "world")]);
        assert_eq!(
            rendered,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nworld<|im_end|>\n"
        );
    }

    #[test]
    fn handles_wrapped_special_tokens() {
        let cfg = serde_json::json!({
            "chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
            "bos_token": {"content": "<s>", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true},
            "eos_token": {"content": "</s>", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true},
        });
        let fmt = ChatFormat::parse(cfg.to_string().as_bytes()).unwrap();
        let rendered = fmt.render(&[msg("user", "hi")]);
        assert_eq!(rendered, "<s>hi</s>");
    }

    #[test]
    fn shims_strftime_now() {
        // Llama-3.1 / 3.2 templates call strftime_now('%d %B %Y') in
        // the system prompt to embed today's date. We don't need a real
        // date for plumbing — the shim returns empty and rendering
        // proceeds.
        let template =
            "{{ strftime_now('%Y-%m-%d') }}|{% for m in messages %}{{ m.content }}{% endfor %}";
        let cfg = serde_json::json!({"chat_template": template});
        let fmt = ChatFormat::parse(cfg.to_string().as_bytes()).unwrap();
        let rendered = fmt.render(&[msg("user", "x")]);
        assert_eq!(rendered, "|x");
    }

    #[test]
    fn render_error_falls_back_to_join() {
        // raise_exception is the canonical way HF templates signal "bad
        // input"; we treat it as a template-side failure and fall back.
        let template = "{{ raise_exception('boom') }}";
        let cfg = serde_json::json!({"chat_template": template});
        let fmt = ChatFormat::parse(cfg.to_string().as_bytes()).unwrap();
        assert!(fmt.try_render(&[msg("user", "hi")]).is_err());
        let rendered = fmt.render(&[msg("user", "hi")]);
        assert_eq!(rendered, "hi");
    }
}
