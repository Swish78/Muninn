use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<Message>,
}

impl Request {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
        }
    }

    /// A raw prompt (e.g. from /v1/completions) becomes a single "user" message.
    pub fn from_prompt(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self::new(
            model,
            vec![Message {
                role: "user".into(),
                content: prompt.into(),
            }],
        )
    }

    /// Canonical bytes. For each message: role bytes, 0x1F, content bytes, 0x1E.
    /// The model name is deliberately NOT included.
    pub fn render(&self) -> Vec<u8> {
        let cap = self
            .messages
            .iter()
            .map(|m| m.role.len() + m.content.len() + 2)
            .sum();
        let mut out = Vec::with_capacity(cap);
        for m in &self.messages {
            out.extend_from_slice(m.role.as_bytes());
            out.push(0x1f);
            out.extend_from_slice(m.content.as_bytes());
            out.push(0x1e);
        }
        out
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
    fn render_is_deterministic() {
        let r = Request::from_prompt("m", "hello");
        assert_eq!(r.render(), r.render());
    }

    #[test]
    fn render_of_a_single_message() {
        let r = Request::from_prompt("m", "hi");
        assert_eq!(r.render(), b"user\x1fhi\x1e".to_vec());
    }

    #[test]
    fn appending_a_message_only_appends_bytes() {
        let a = Request::new("m", vec![msg("system", "be brief"), msg("user", "hi")]);
        let b = Request::new(
            "m",
            vec![
                msg("system", "be brief"),
                msg("user", "hi"),
                msg("assistant", "hello"),
            ],
        );
        assert!(b.render().starts_with(&a.render()));
    }

    #[test]
    fn message_boundaries_matter() {
        let a = Request::new("m", vec![msg("user", "ab"), msg("user", "c")]);
        let b = Request::new("m", vec![msg("user", "a"), msg("user", "bc")]);
        assert_ne!(a.render(), b.render());
    }

    #[test]
    fn model_name_is_not_part_of_the_bytes() {
        let a = Request::from_prompt("model-a", "hi");
        let b = Request::from_prompt("model-b", "hi");
        assert_eq!(a.render(), b.render());
    }
}
