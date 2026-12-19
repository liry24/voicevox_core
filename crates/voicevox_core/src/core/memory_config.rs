//! Environment-variable-driven memory optimization configuration for the fork.
//!
//! All knobs are read via `VV_CORE_*` environment variables so that the C ABI
//! (`voicevox_core.h`) stays 100% compatible with upstream `0.17.1`.

use std::env;

/// CPU execution provider arena allocation strategy for ONNX Runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrtArenaMode {
    /// Disable the per-session CPU memory arena and memory pattern optimization,
    /// delegating allocations directly to the process allocator (e.g., jemalloc).
    Disabled,
    /// Register a single shared CPU arena allocator on the ORT Environment
    /// (with an 8 MiB initial chunk) and opt sessions into `session.use_env_allocators`.
    Shared,
    /// Upstream default: per-session CPU arena and memory pattern enabled.
    Default,
}

/// Resolved fork memory configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryConfig {
    pub(crate) ort_arena: OrtArenaMode,
    pub(crate) arena_shrink: bool,
    pub(crate) global_threads: u16,
    pub(crate) talk_only: bool,
    pub(crate) lazy_jtalk: bool,
    pub(crate) purge_jtalk_on_empty: bool,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            ort_arena: OrtArenaMode::Disabled,
            arena_shrink: true,
            global_threads: 2,
            talk_only: true,
            lazy_jtalk: true,
            purge_jtalk_on_empty: true,
        }
    }
}

impl MemoryConfig {
    /// Reads configuration from the current process environment.
    pub(crate) fn from_env() -> Self {
        Self::from_lookup(|key| env::var(key).ok())
    }

    fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let defaults = Self::default();
        Self {
            ort_arena: lookup("VV_CORE_ORT_ARENA")
                .as_deref()
                .and_then(parse_arena_mode)
                .unwrap_or(defaults.ort_arena),
            arena_shrink: lookup("VV_CORE_ARENA_SHRINK")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.arena_shrink),
            global_threads: lookup("VV_CORE_GLOBAL_THREADS")
                .as_deref()
                .and_then(|v| v.trim().parse::<u16>().ok())
                .unwrap_or(defaults.global_threads),
            talk_only: lookup("VV_CORE_TALK_ONLY")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.talk_only),
            lazy_jtalk: lookup("VV_CORE_LAZY_JTALK")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.lazy_jtalk),
            purge_jtalk_on_empty: lookup("VV_CORE_PURGE_JTALK_ON_EMPTY")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.purge_jtalk_on_empty),
        }
    }
}

fn parse_arena_mode(raw: &str) -> Option<OrtArenaMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "disabled" | "off" | "none" => Some(OrtArenaMode::Disabled),
        "shared" | "env" => Some(OrtArenaMode::Shared),
        "default" | "upstream" => Some(OrtArenaMode::Default),
        _ => None,
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{MemoryConfig, OrtArenaMode};

    #[test]
    fn defaults_match_low_memory_profile() {
        let cfg = MemoryConfig::from_lookup(|_| None);
        assert_eq!(cfg.ort_arena, OrtArenaMode::Disabled);
        assert!(cfg.arena_shrink);
        assert_eq!(cfg.global_threads, 2);
        assert!(cfg.talk_only);
        assert!(cfg.lazy_jtalk);
        assert!(cfg.purge_jtalk_on_empty);
    }

    #[test]
    fn parses_overrides_and_ignores_invalid_values() {
        let map = HashMap::from([
            ("VV_CORE_ORT_ARENA", "shared"),
            ("VV_CORE_ARENA_SHRINK", "false"),
            ("VV_CORE_GLOBAL_THREADS", "0"),
            ("VV_CORE_TALK_ONLY", "0"),
            ("VV_CORE_LAZY_JTALK", "no"),
            ("VV_CORE_PURGE_JTALK_ON_EMPTY", "off"),
        ]);
        let cfg = MemoryConfig::from_lookup(|k| map.get(k).map(|v| (*v).to_owned()));
        assert_eq!(cfg.ort_arena, OrtArenaMode::Shared);
        assert!(!cfg.arena_shrink);
        assert_eq!(cfg.global_threads, 0);
        assert!(!cfg.talk_only);
        assert!(!cfg.lazy_jtalk);
        assert!(!cfg.purge_jtalk_on_empty);

        let invalid = HashMap::from([
            ("VV_CORE_ORT_ARENA", "bogus"),
            ("VV_CORE_GLOBAL_THREADS", "not-a-number"),
            ("VV_CORE_TALK_ONLY", "maybe"),
        ]);
        let fallback = MemoryConfig::from_lookup(|k| invalid.get(k).map(|v| (*v).to_owned()));
        assert_eq!(fallback, MemoryConfig::default());
    }
}
