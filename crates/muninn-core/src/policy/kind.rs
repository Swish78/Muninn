use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fingerprint::DEFAULT_CHUNK_BYTES;
use crate::policy::{JoinIdleQueue, LeastLoaded, Policy, PrefixAware, RoundRobin};
use crate::scoring::ScoringConfig;

/// Default maximum number of chunk nodes stored per worker's prefix index.
pub const DEFAULT_INDEX_CAPACITY: usize = 8192;

/// Selectable routing policy names shared by `muninn` and `huginn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    #[default]
    PrefixAware,
    LeastLoaded,
    RoundRobin,
    JoinIdleQueue,
}

/// Parameters required to construct any [`Policy`] from a [`PolicyKind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyParams {
    pub scoring: ScoringConfig,
    pub chunk_bytes: usize,
    pub index_capacity: usize,
}

impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            scoring: ScoringConfig::default(),
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            index_capacity: DEFAULT_INDEX_CAPACITY,
        }
    }
}

/// Error returned when parsing an unknown [`PolicyKind`] name.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "unknown policy `{input}`; valid values are: prefix-aware, least-loaded, round-robin, join-idle-queue"
)]
pub struct ParsePolicyKindError {
    pub input: String,
}

impl PolicyKind {
    pub const ALL: [Self; 4] = [
        Self::PrefixAware,
        Self::LeastLoaded,
        Self::RoundRobin,
        Self::JoinIdleQueue,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrefixAware => "prefix-aware",
            Self::LeastLoaded => "least-loaded",
            Self::RoundRobin => "round-robin",
            Self::JoinIdleQueue => "join-idle-queue",
        }
    }

    /// Construct a boxed, `Send`able [`Policy`] instance configured with `params`.
    pub fn build(self, params: &PolicyParams) -> Box<dyn Policy + Send> {
        match self {
            Self::PrefixAware => Box::new(PrefixAware::new(
                params.scoring,
                params.chunk_bytes,
                params.index_capacity,
            )),
            Self::LeastLoaded => Box::new(LeastLoaded),
            Self::RoundRobin => Box::new(RoundRobin::default()),
            Self::JoinIdleQueue => Box::new(JoinIdleQueue::default()),
        }
    }
}

impl fmt::Display for PolicyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PolicyKind {
    type Err = ParsePolicyKindError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "prefix-aware" => Ok(Self::PrefixAware),
            "least-loaded" => Ok(Self::LeastLoaded),
            "round-robin" => Ok(Self::RoundRobin),
            "join-idle-queue" => Ok(Self::JoinIdleQueue),
            other => Err(ParsePolicyKindError {
                input: other.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_prefix_aware() {
        assert_eq!(PolicyKind::default(), PolicyKind::PrefixAware);
    }

    #[test]
    fn names_round_trip_through_from_str() {
        for kind in PolicyKind::ALL {
            let parsed: PolicyKind = kind.as_str().parse().unwrap();
            assert_eq!(parsed, kind);
            assert_eq!(kind.to_string(), kind.as_str());
        }
    }

    #[test]
    fn unknown_name_gives_helpful_error() {
        let err = "bogus-policy".parse::<PolicyKind>().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bogus-policy"));
        assert!(msg.contains("prefix-aware"));
        assert!(msg.contains("least-loaded"));
        assert!(msg.contains("round-robin"));
        assert!(msg.contains("join-idle-queue"));
    }

    #[test]
    fn build_name_matches_as_str() {
        let params = PolicyParams::default();
        for kind in PolicyKind::ALL {
            let policy = kind.build(&params);
            assert_eq!(policy.name(), kind.as_str());
        }
    }

    #[test]
    fn serde_uses_kebab_case() {
        let kind: PolicyKind = serde_json::from_str("\"least-loaded\"").unwrap();
        assert_eq!(kind, PolicyKind::LeastLoaded);
        let text = serde_json::to_string(&PolicyKind::PrefixAware).unwrap();
        assert_eq!(text, "\"prefix-aware\"");
    }
}
