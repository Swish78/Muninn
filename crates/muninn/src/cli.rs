//! Command-line flags and merging over TOML configuration.

use std::path::PathBuf;

use clap::Parser;
use muninn_core::policy::PolicyKind;

use crate::config::{Config, ConfigError, WorkerConfig};

/// Single-binary, prefix-aware OpenAI-compatible router for vLLM workers.
#[derive(Debug, Parser)]
#[command(
    name = "muninn",
    about = "Prefix-aware router for OpenAI-compatible vLLM workers"
)]
pub struct Cli {
    /// Path to a TOML configuration file.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Upstream worker URL (repeatable; replaces workers from the config file).
    #[arg(long = "worker")]
    pub workers: Vec<String>,

    /// Routing policy override (`prefix-aware`, `least-loaded`, `round-robin`).
    #[arg(long)]
    pub policy: Option<PolicyKind>,

    /// Listen address override (e.g. `0.0.0.0:9000`).
    #[arg(long)]
    pub listen: Option<String>,
}

/// Merge CLI overrides onto the config file (or defaults) and validate.
pub fn resolve(cli: Cli) -> Result<Config, ConfigError> {
    let mut cfg = match cli.config {
        Some(ref path) => Config::load(path)?,
        None => Config::default(),
    };

    if !cli.workers.is_empty() {
        cfg.workers = cli
            .workers
            .into_iter()
            .map(|url| WorkerConfig { url, capacity: 8 })
            .collect();
    }
    if let Some(policy) = cli.policy {
        cfg.policy = policy;
    }
    if let Some(listen) = cli.listen {
        cfg.listen = listen;
    }

    cfg.validate()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_flags_override_defaults_and_validate() {
        let cli = Cli::parse_from([
            "muninn",
            "--worker",
            "http://gpu1:8000",
            "--worker",
            "http://gpu2:8000",
            "--policy",
            "round-robin",
            "--listen",
            "127.0.0.1:9100",
        ]);
        let cfg = resolve(cli).unwrap();
        assert_eq!(cfg.workers.len(), 2);
        assert_eq!(cfg.policy, PolicyKind::RoundRobin);
        assert_eq!(cfg.listen, "127.0.0.1:9100");
    }

    #[test]
    fn no_workers_anywhere_fails_validation() {
        let cli = Cli::parse_from(["muninn"]);
        assert!(matches!(resolve(cli), Err(ConfigError::Validation(_))));
    }

    #[test]
    fn bad_policy_is_rejected_by_clap() {
        let err = Cli::try_parse_from(["muninn", "--policy", "bogus"]);
        assert!(err.is_err());
    }
}
