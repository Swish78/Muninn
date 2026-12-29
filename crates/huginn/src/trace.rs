use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use muninn_core::request::{Message, Request};
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TraceFormat {
    /// JSONL of OpenAI-style requests (`messages` or `prompt`).
    Jsonl,
    /// Mooncake-style JSONL with `timestamp`, `input_length`, `output_length`, `hash_ids`.
    Mooncake,
}

#[derive(Debug, Clone)]
pub struct TraceEntry {
    pub timestamp_ms: u64,
    pub duration_ms: u64,
    pub request: Request,
}

#[derive(Debug, Deserialize)]
struct JsonlRecord {
    timestamp_ms: Option<u64>,
    duration_ms: Option<u64>,
    #[serde(default = "default_model")]
    model: String,
    messages: Option<Vec<Message>>,
    prompt: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MooncakeRecord {
    timestamp: Option<u64>,
    output_length: Option<u64>,
    hash_ids: Vec<u64>,
}

fn default_model() -> String {
    "trace".into()
}

pub fn load_trace(
    path: &Path,
    format: TraceFormat,
    chunk_bytes: usize,
    default_duration_ms: u64,
) -> Result<Vec<TraceEntry>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open trace file {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut entries = Vec::new();

    for (idx, line) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line =
            line.with_context(|| format!("failed to read line {line_no} of {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let entry = match format {
            TraceFormat::Jsonl => parse_jsonl_line(trimmed, idx as u64, default_duration_ms),
            TraceFormat::Mooncake => {
                parse_mooncake_line(trimmed, idx as u64, chunk_bytes, default_duration_ms)
            }
        }
        .with_context(|| {
            format!(
                "invalid trace entry on line {line_no} of {}",
                path.display()
            )
        })?;

        entries.push(entry);
    }

    if entries.is_empty() {
        bail!("trace file {} contained no entries", path.display());
    }

    entries.sort_by_key(|e| e.timestamp_ms);
    Ok(entries)
}

fn parse_jsonl_line(line: &str, idx: u64, default_duration_ms: u64) -> Result<TraceEntry> {
    let rec: JsonlRecord = serde_json::from_str(line)?;
    let request = match (rec.messages, rec.prompt) {
        (Some(messages), None) => Request::new(rec.model, messages),
        (None, Some(prompt)) => Request::from_prompt(rec.model, prompt),
        (Some(_), Some(_)) => bail!("entry must specify either `messages` or `prompt`, not both"),
        (None, None) => bail!("entry must specify either `messages` or `prompt`"),
    };

    Ok(TraceEntry {
        timestamp_ms: rec.timestamp_ms.unwrap_or(idx * 10),
        duration_ms: rec.duration_ms.unwrap_or(default_duration_ms),
        request,
    })
}

fn parse_mooncake_line(
    line: &str,
    idx: u64,
    chunk_bytes: usize,
    default_duration_ms: u64,
) -> Result<TraceEntry> {
    let rec: MooncakeRecord = serde_json::from_str(line)?;
    let request = request_from_hash_ids(&rec.hash_ids, chunk_bytes);
    // Estimate duration from output_length (~1 ms/token) when present.
    let duration_ms = rec.output_length.unwrap_or(default_duration_ms).max(1);

    Ok(TraceEntry {
        timestamp_ms: rec.timestamp.unwrap_or(idx * 10),
        duration_ms,
        request,
    })
}

/// Encode Mooncake `hash_ids` into a synthetic `Request` so each `hash_id` occupies
/// one `chunk_bytes`-sized chunk once rendered by `Request::render()`.
/// Leading shared `hash_ids` therefore produce identical leading chunk hashes under
/// `muninn_core::fingerprint::fingerprint`.
fn request_from_hash_ids(hash_ids: &[u64], chunk_bytes: usize) -> Request {
    let block_len = chunk_bytes.max(16);
    let mut content = String::with_capacity(hash_ids.len() * block_len);
    for id in hash_ids {
        use std::fmt::Write;
        let _ = write!(&mut content, "{id:016x}");
        for _ in 16..block_len {
            content.push('_');
        }
    }
    Request::new(
        "mooncake",
        vec![Message {
            role: "u".into(),
            content,
        }],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::fingerprint::fingerprint;

    #[test]
    fn parses_jsonl_messages() {
        let line = r#"{"timestamp_ms": 25, "duration_ms": 50, "model": "qwen", "messages": [{"role": "system", "content": "hi"}]}"#;
        let e = parse_jsonl_line(line, 0, 100).unwrap();
        assert_eq!(e.timestamp_ms, 25);
        assert_eq!(e.duration_ms, 50);
        assert_eq!(e.request.model, "qwen");
        assert_eq!(e.request.messages.len(), 1);
    }

    #[test]
    fn parses_jsonl_prompt_with_defaults() {
        let line = r#"{"prompt": "hello world"}"#;
        let e = parse_jsonl_line(line, 3, 120).unwrap();
        assert_eq!(e.timestamp_ms, 30);
        assert_eq!(e.duration_ms, 120);
        assert_eq!(e.request.messages[0].role, "user");
        assert_eq!(e.request.messages[0].content, "hello world");
    }

    #[test]
    fn rejects_jsonl_with_both_messages_and_prompt() {
        let line = r#"{"messages": [], "prompt": "x"}"#;
        assert!(parse_jsonl_line(line, 0, 100).is_err());
    }

    #[test]
    fn mooncake_shared_hash_prefix_preserves_fingerprint_prefix() {
        let a = request_from_hash_ids(&[1, 2, 3, 4], 32);
        let b = request_from_hash_ids(&[1, 2, 9, 4], 32);
        let fa = fingerprint(&a, 32);
        let fb = fingerprint(&b, 32);
        assert_eq!(fa.len(), fb.len());
        assert_eq!(&fa[..2], &fb[..2]);
        assert_ne!(fa[2], fb[2]);
    }
}
