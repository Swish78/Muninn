//! Infallible conversion from OpenAI-style request JSON into `muninn_core::request::Request`.

use muninn_core::request::{Message, Request};
use serde_json::Value;

/// Extract plain text from an OpenAI message `content` field.
/// Strings are returned as-is; arrays concatenate each part's `text`; everything else is empty.
pub fn content_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

/// Convert a `/v1/chat/completions` JSON body into a core [`Request`].
///
/// When `tools` is a non-empty array, its JSON is inserted as a synthetic `"tools"` message
/// right after a leading `"system"` message (or first if none) so agent loops share that prefix.
pub fn from_chat_body(body: &Value) -> Request {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let mut messages: Vec<Message> = body
        .get("messages")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|m| {
                    let role = m
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("user")
                        .to_string();
                    let content = m.get("content").map(content_text).unwrap_or_default();
                    Message { role, content }
                })
                .collect()
        })
        .unwrap_or_default();

    if let Some(tools) = body
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
    {
        let tools_msg = Message {
            role: "tools".into(),
            content: serde_json::to_string(tools).unwrap_or_default(),
        };
        let insert_at = usize::from(
            messages
                .first()
                .is_some_and(|m| m.role.eq_ignore_ascii_case("system")),
        );
        messages.insert(insert_at, tools_msg);
    }

    Request::new(model, messages)
}

/// Convert a `/v1/completions` JSON body into a core [`Request`].
pub fn from_completion_body(body: &Value) -> Request {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let prompt = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .first()
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    };
    Request::from_prompt(model, prompt)
}

/// Dispatch on request path: `/chat/completions` (tolerating trailing slash) -> chat, else completion.
pub fn from_body(path: &str, body: &Value) -> Request {
    if path.trim_end_matches('/').ends_with("/chat/completions") {
        from_chat_body(body)
    } else {
        from_completion_body(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::fingerprint::fingerprint;
    use serde_json::json;

    #[test]
    fn handles_plain_chat_parts_null_missing_role_and_missing_messages() {
        let body = json!({
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "be concise"},
                {"content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
                {"role": "assistant", "content": null}
            ]
        });
        let req = from_chat_body(&body);
        assert_eq!(req.model, "qwen");
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(req.messages[1].content, "hi there");
        assert_eq!(req.messages[2].content, "");

        let empty = from_chat_body(&json!({}));
        assert!(empty.messages.is_empty());
    }

    #[test]
    fn tools_placement_after_system_or_first_or_ignored_when_empty() {
        let with_sys = json!({
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}],
            "tools": [{"name": "search"}]
        });
        let r1 = from_chat_body(&with_sys);
        assert_eq!(r1.messages[0].role, "system");
        assert_eq!(r1.messages[1].role, "tools");
        assert_eq!(r1.messages[2].role, "user");

        let no_sys = json!({
            "messages": [{"role": "user", "content": "u"}],
            "tools": [{"name": "search"}]
        });
        let r2 = from_chat_body(&no_sys);
        assert_eq!(r2.messages[0].role, "tools");
        assert_eq!(r2.messages[1].role, "user");

        let empty_tools = json!({
            "messages": [{"role": "user", "content": "u"}],
            "tools": []
        });
        let r3 = from_chat_body(&empty_tools);
        assert_eq!(r3.messages.len(), 1);
    }

    #[test]
    fn tools_key_order_is_canonical() {
        let a = json!({
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"b": 2, "a": 1}]
        });
        let b = json!({
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"a": 1, "b": 2}]
        });
        assert_eq!(from_chat_body(&a), from_chat_body(&b));
    }

    #[test]
    fn growing_conversation_preserves_fingerprint_prefix() {
        let base = from_body(
            "/v1/chat/completions",
            &json!({
                "messages": [
                    {"role": "system", "content": "S".repeat(128)},
                    {"role": "user", "content": "first question"}
                ]
            }),
        );
        let extended = from_body(
            "/v1/chat/completions/",
            &json!({
                "messages": [
                    {"role": "system", "content": "S".repeat(128)},
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "detailed answer"}
                ]
            }),
        );
        let fb = fingerprint(&base, 32);
        let fe = fingerprint(&extended, 32);
        assert!(!fb.is_empty());
        assert_eq!(fb.as_slice(), &fe[..fb.len()]);
    }

    #[test]
    fn completion_prompt_variants() {
        assert_eq!(
            from_body("/v1/completions", &json!({"prompt": "hi"})).messages[0].content,
            "hi"
        );
        assert_eq!(
            from_body("/v1/completions", &json!({"prompt": ["first", "second"]})).messages[0]
                .content,
            "first"
        );
        assert_eq!(
            from_body("/v1/completions", &json!({"prompt": [1, 2, 3]})).messages[0].content,
            ""
        );
    }
}
