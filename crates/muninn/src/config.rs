//! TOML configuration loading, defaults, and strict startup validation.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use muninn_core::fingerprint::DEFAULT_CHUNK_BYTES;
use muninn_core::policy::{DEFAULT_INDEX_CAPACITY, Policy, PolicyKind, PolicyParams};
use muninn_core::scoring::ScoringConfig;
use serde::Deserialize;
use thiserror::Error;

/// Top-level router configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_listen")]
    pub listen: String,
    #[serde(default)]
    pub policy: PolicyKind,
    /// Optional per-request timeout in milliseconds (`0` disables timeout).
    #[serde(default)]
    pub request_timeout_ms: u64,
    #[serde(default)]
    pub workers: Vec<WorkerConfig>,
    #[serde(default)]
    pub scoring: ScoringSection,
    #[serde(default)]
    pub prefix: PrefixSection,
    #[serde(default)]
    pub monitor: MonitorSection,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            policy: PolicyKind::default(),
            request_timeout_ms: 0,
            workers: Vec::new(),
            scoring: ScoringSection::default(),
            prefix: PrefixSection::default(),
            monitor: MonitorSection::default(),
        }
    }
}

/// One upstream vLLM worker.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerConfig {
    pub url: String,
    #[serde(default = "default_capacity")]
    pub capacity: u32,
}

impl WorkerConfig {
    /// Worker base URL with trailing slashes removed.
    pub fn base_url(&self) -> &str {
        self.url.trim_end_matches('/')
    }
}

/// Scoring weights for prefix-aware routing.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoringSection {
    #[serde(default = "default_overlap_weight")]
    pub overlap_weight: f64,
    #[serde(default = "default_load_weight")]
    pub load_weight: f64,
    #[serde(default)]
    pub seed_fraction: f64,
}

impl Default for ScoringSection {
    fn default() -> Self {
        Self {
            overlap_weight: default_overlap_weight(),
            load_weight: default_load_weight(),
            seed_fraction: 0.0,
        }
    }
}

/// Prefix fingerprinting and per-worker belief-index settings.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixSection {
    #[serde(default = "default_chunk_bytes")]
    pub chunk_bytes: usize,
    #[serde(default = "default_index_capacity")]
    pub index_capacity: usize,
}

impl Default for PrefixSection {
    fn default() -> Self {
        Self {
            chunk_bytes: default_chunk_bytes(),
            index_capacity: default_index_capacity(),
        }
    }
}

/// Background health and queue-depth probing settings.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MonitorSection {
    #[serde(default = "default_interval_ms")]
    pub interval_ms: u64,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Consecutive failed health probes required before marking a worker unhealthy.
    #[serde(default = "default_threshold")]
    pub unhealthy_threshold: u32,
    /// Consecutive successful health probes required before marking a worker healthy again.
    #[serde(default = "default_threshold")]
    pub healthy_threshold: u32,
}

impl Default for MonitorSection {
    fn default() -> Self {
        Self {
            interval_ms: default_interval_ms(),
            timeout_ms: default_timeout_ms(),
            unhealthy_threshold: default_threshold(),
            healthy_threshold: default_threshold(),
        }
    }
}

fn default_listen() -> String {
    "0.0.0.0:9000".into()
}

fn default_capacity() -> u32 {
    8
}

fn default_overlap_weight() -> f64 {
    1.0
}

fn default_load_weight() -> f64 {
    0.5
}

fn default_chunk_bytes() -> usize {
    DEFAULT_CHUNK_BYTES
}

fn default_index_capacity() -> usize {
    DEFAULT_INDEX_CAPACITY
}

fn default_interval_ms() -> u64 {
    1000
}

fn default_timeout_ms() -> u64 {
    800
}

fn default_threshold() -> u32 {
    1
}

/// Errors produced when reading, parsing, or validating a [`Config`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid TOML config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

impl Config {
    /// Parse TOML without validating (useful before applying CLI overrides).
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(text)?)
    }

    /// Parse TOML and run full validation.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let cfg = Self::parse(text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read a TOML config file from disk without validating yet.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse(&text)
    }

    /// Reject empty/duplicate/invalid workers and zero-valued required sizes.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.workers.is_empty() {
            return Err(ConfigError::Validation(
                "at least one worker is required".into(),
            ));
        }

        let mut seen = HashSet::with_capacity(self.workers.len());
        for w in &self.workers {
            let base = w.base_url();
            if !(base.starts_with("http://") || base.starts_with("https://")) {
                return Err(ConfigError::Validation(format!(
                    "worker URL `{}` must start with http:// or https://",
                    w.url
                )));
            }
            if w.capacity == 0 {
                return Err(ConfigError::Validation(format!(
                    "worker `{base}` capacity must be positive"
                )));
            }
            if !seen.insert(base.to_string()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate worker URL `{base}`"
                )));
            }
        }

        if self.prefix.chunk_bytes == 0 {
            return Err(ConfigError::Validation(
                "prefix.chunk_bytes must be positive".into(),
            ));
        }
        if self.prefix.index_capacity == 0 {
            return Err(ConfigError::Validation(
                "prefix.index_capacity must be positive".into(),
            ));
        }
        if self.monitor.interval_ms == 0 {
            return Err(ConfigError::Validation(
                "monitor.interval_ms must be positive".into(),
            ));
        }
        if self.monitor.unhealthy_threshold == 0 {
            return Err(ConfigError::Validation(
                "monitor.unhealthy_threshold must be positive".into(),
            ));
        }
        if self.monitor.healthy_threshold == 0 {
            return Err(ConfigError::Validation(
                "monitor.healthy_threshold must be positive".into(),
            ));
        }

        Ok(())
    }

    /// Convert config sections into [`PolicyParams`] for `muninn-core`.
    pub fn policy_params(&self) -> PolicyParams {
        PolicyParams {
            scoring: ScoringConfig {
                overlap_weight: self.scoring.overlap_weight,
                load_weight: self.scoring.load_weight,
                seed_fraction: self.scoring.seed_fraction,
            },
            chunk_bytes: self.prefix.chunk_bytes,
            index_capacity: self.prefix.index_capacity,
        }
    }

    /// Instantiate the configured routing policy.
    pub fn build_policy(&self) -> Box<dyn Policy + Send> {
        self.policy.build(&self.policy_params())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_config_uses_all_defaults() {
        let cfg = Config::from_toml(
            r#"
            [[workers]]
            url = "http://gpu1:8000/"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.listen, "0.0.0.0:9000");
        assert_eq!(cfg.policy, PolicyKind::PrefixAware);
        assert_eq!(cfg.workers.len(), 1);
        assert_eq!(cfg.workers[0].base_url(), "http://gpu1:8000");
        assert_eq!(cfg.workers[0].capacity, 8);
        assert_eq!(cfg.prefix.chunk_bytes, DEFAULT_CHUNK_BYTES);
        assert_eq!(cfg.prefix.index_capacity, DEFAULT_INDEX_CAPACITY);
        assert_eq!(cfg.monitor.interval_ms, 1000);
        assert_eq!(cfg.monitor.timeout_ms, 800);
    }

    #[test]
    fn partial_sections_preserve_unset_defaults() {
        let cfg = Config::from_toml(
            r#"
            policy = "least-loaded"
            [[workers]]
            url = "http://gpu1:8000"
            [scoring]
            load_weight = 1.25
            "#,
        )
        .unwrap();
        assert_eq!(cfg.policy, PolicyKind::LeastLoaded);
        assert!((cfg.scoring.overlap_weight - 1.0).abs() < 1e-9);
        assert!((cfg.scoring.load_weight - 1.25).abs() < 1e-9);
        assert_eq!(cfg.build_policy().name(), "least-loaded");
    }

    #[test]
    fn rejects_unknown_key_and_unknown_policy() {
        let bad_key = Config::from_toml(
            r#"
            polcy = "round-robin"
            [[workers]]
            url = "http://gpu1:8000"
            "#,
        );
        assert!(matches!(bad_key, Err(ConfigError::Parse(_))));

        let bad_policy = Config::from_toml(
            r#"
            policy = "random"
            [[workers]]
            url = "http://gpu1:8000"
            "#,
        );
        assert!(matches!(bad_policy, Err(ConfigError::Parse(_))));
    }

    #[test]
    fn parse_empty_succeeds_but_validate_requires_worker() {
        let cfg = Config::parse("").unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("worker"));
    }

    #[test]
    fn rejects_duplicate_worker_ignoring_trailing_slash() {
        let err = Config::from_toml(
            r#"
            [[workers]]
            url = "http://gpu1:8000"
            [[workers]]
            url = "http://gpu1:8000/"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("duplicate"));
    }

    #[test]
    fn missing_file_returns_io_error() {
        let err = Config::load(Path::new("definitely_missing_muninn_cfg.toml")).unwrap_err();
        assert!(matches!(err, ConfigError::Io { .. }));
    }

    #[test]
    fn rejects_zero_hysteresis_threshold() {
        let err = Config::from_toml(
            r#"
            [[workers]]
            url = "http://gpu1:8000"
            [monitor]
            unhealthy_threshold = 0
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unhealthy_threshold"));
    }
}
