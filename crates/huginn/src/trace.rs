//! Trace record format, JSONL loader/writer, and Mooncake-style trace loader.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use clap::ValueEnum;
use muninn_core::request::{Message, Request};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default generated output length when omitted in a trace line.
pub const DEFAULT_OUTPUT_TOKENS: u32 = 64;

/// Supported input trace formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum TraceFormat {
    /// Native JSONL: `{"t_ms": 0, "model": "m", "messages": [...], "output_tokens": 64}`.
    #[default]
    Jsonl,
    /// Mooncake-style JSONL with `timestamp`, `input_length`, `output_length`, `hash_ids`.
    Mooncake,
}

/// One request arrival in a replay trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceRecord {
    #[serde(default)]
    pub t_ms: u64,
    #[serde(default)]
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default = "default_output_tokens")]
    pub output_tokens: u32,
}

impl TraceRecord {
    /// Build a [`Request`] from this record's model and messages.
    pub fn request(&self) -> Request {
        Request::new(self.model.clone(), self.messages.clone())
    }
}

fn default_output_tokens() -> u32 {
    DEFAULT_OUTPUT_TOKENS
}

#[derive(Debug, Deserialize)]
struct MooncakeRecord {
    #[serde(default)]
    timestamp: u64,
    #[serde(default = "default_output_tokens")]
    output_length: u32,
    hash_ids: Vec<u64>,
}

/// Errors produced while loading or writing traces.
#[derive(Debug, Error)]
pub enum TraceError {
    #[error("failed to access trace file `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to read line {line}: {source}")]
    ReadLine {
        line: usize,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid JSON on line {line}: {source}")]
    Json {
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("out-of-order timestamp on line {line}: {current}ms < previous {previous}ms")]
    OutOfOrder {
        line: usize,
        previous: u64,
        current: u64,
    },
    #[error("line {line} has empty `hash_ids`")]
    EmptyHashIds { line: usize },
    #[error("failed to write trace: {0}")]
    Write(#[from] std::io::Error),
}

/// Load a trace from disk in the specified format.
pub fn load(
    path: &Path,
    format: TraceFormat,
    chunk_bytes: usize,
) -> Result<Vec<TraceRecord>, TraceError> {
    let file = File::open(path).map_err(|source| TraceError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let reader = BufReader::new(file);
    match format {
        TraceFormat::Jsonl => parse_lines(reader),
        TraceFormat::Mooncake => parse_mooncake_lines(reader, chunk_bytes),
    }
}

/// Parse native JSONL trace records, skipping blank lines and rejecting out-of-order times.
pub fn parse_lines<R: BufRead>(reader: R) -> Result<Vec<TraceRecord>, TraceError> {
    let mut records = Vec::new();
    let mut prev_t: Option<u64> = None;

    for (idx, line) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line.map_err(|source| TraceError::ReadLine {
            line: line_no,
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TraceRecord =
            serde_json::from_str(trimmed).map_err(|source| TraceError::Json {
                line: line_no,
                source,
            })?;
        if let Some(prev) = prev_t.filter(|&p| rec.t_ms < p) {
            return Err(TraceError::OutOfOrder {
                line: line_no,
                previous: prev,
                current: rec.t_ms,
            });
        }
        prev_t = Some(rec.t_ms);
        records.push(rec);
    }

    Ok(records)
}

/// Parse Mooncake-style JSONL trace records into synthetic [`TraceRecord`]s.
///
/// Each `hash_id` is encoded as a fixed `chunk_bytes`-byte block inside a single `"u"` message
/// so shared leading `hash_ids` share leading chunks under `muninn_core::fingerprint`.
/// This is an approximation: router chunks are not identical to vLLM/Mooncake token blocks.
pub fn parse_mooncake_lines<R: BufRead>(
    reader: R,
    chunk_bytes: usize,
) -> Result<Vec<TraceRecord>, TraceError> {
    let mut records = Vec::new();
    let mut prev_t: Option<u64> = None;

    for (idx, line) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line.map_err(|source| TraceError::ReadLine {
            line: line_no,
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: MooncakeRecord =
            serde_json::from_str(trimmed).map_err(|source| TraceError::Json {
                line: line_no,
                source,
            })?;
        if rec.hash_ids.is_empty() {
            return Err(TraceError::EmptyHashIds { line: line_no });
        }
        if let Some(prev) = prev_t.filter(|&p| rec.timestamp < p) {
            return Err(TraceError::OutOfOrder {
                line: line_no,
                previous: prev,
                current: rec.timestamp,
            });
        }
        prev_t = Some(rec.timestamp);
        let req = request_from_hash_ids(&rec.hash_ids, chunk_bytes);
        records.push(TraceRecord {
            t_ms: rec.timestamp,
            model: req.model,
            messages: req.messages,
            output_tokens: rec.output_length,
        });
    }

    Ok(records)
}

/// Write `records` as native JSONL, one record per line.
pub fn write<W: Write>(records: &[TraceRecord], mut writer: W) -> Result<(), TraceError> {
    for rec in records {
        let json = serde_json::to_string(rec)
            .map_err(|source| TraceError::Json { line: 0, source })?;
        writeln!(writer, "{json}")?;
    }
    Ok(())
}

/// Encode Mooncake `hash_ids` into a synthetic [`Request`] where each ID occupies `chunk_bytes` bytes.
pub fn request_from_hash_ids(hash_ids: &[u64], chunk_bytes: usize) -> Request {
    let block_len = chunk_bytes.max(16);
    let mut content = String::with_capacity(hash_ids.len() * block_len);
    for id in hash_ids {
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
    fn write_then_parse_round_trips() {
        let original = vec![
            TraceRecord {
                t_ms: 0,
                model: "m".into(),
                messages: vec![Message {
                    role: "user".into(),
                    content: "hello".into(),
                }],
                output_tokens: 32,
            },
            TraceRecord {
                t_ms: 15,
                model: "m".into(),
                messages: vec![Message {
                    role: "system".into(),
                    content: "be brief".into(),
                }],
                output_tokens: 64,
            },
        ];
        let mut buf = Vec::new();
        write(&original, &mut buf).unwrap();
        let parsed = parse_lines(buf.as_slice()).unwrap();
        assert_eq!(parsed, original);
    }

    #[test]
    fn applies_defaults_and_skips_blank_lines() {
        let input = "\n{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}\n\n";
        let records = parse_lines(input.as_bytes()).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].t_ms, 0);
        assert_eq!(records[0].model, "");
        assert_eq!(records[0].output_tokens, DEFAULT_OUTPUT_TOKENS);
    }

    #[test]
    fn bad_json_reports_one_based_line_number() {
        let input = "{\"messages\": []}\n{not json}\n";
        let err = parse_lines(input.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("line 2"));
    }

    #[test]
    fn rejects_out_of_order_timestamps() {
        let input = "{\"t_ms\": 10, \"messages\": []}\n{\"t_ms\": 5, \"messages\": []}\n";
        let err = parse_lines(input.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("line 2"));
    }

    #[test]
    fn mooncake_shared_prefix_matches_and_empty_ids_rejected() {
        let input = concat!(
            "{\"timestamp\": 0, \"output_length\": 10, \"hash_ids\": [1, 2, 3, 4]}\n",
            "{\"timestamp\": 5, \"output_length\": 10, \"hash_ids\": [1, 2, 9, 4]}\n",
        );
        let recs = parse_mooncake_lines(input.as_bytes(), 32).unwrap();
        let fa = fingerprint(&recs[0].request(), 32);
        let fb = fingerprint(&recs[1].request(), 32);
        assert_eq!(fa.len(), fb.len());
        assert_eq!(&fa[..2], &fb[..2]);
        assert_ne!(fa[2], fb[2]);

        let bad = "{\"timestamp\": 0, \"hash_ids\": []}\n";
        let err = parse_mooncake_lines(bad.as_bytes(), 32).unwrap_err();
        assert!(err.to_string().contains("line 1"));
    }
}
