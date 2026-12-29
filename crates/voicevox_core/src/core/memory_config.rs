//! Environment-variable-driven memory optimization configuration for the fork.
//!
//! All knobs are read via `VV_CORE_*` environment variables so that the C ABI
//! (`voicevox_core.h`) stays 100% compatible with upstream `0.17.1`.

use std::{env, sync::OnceLock};

/// Default maximum vocoder chunk size in audio feature frames (~2.67s at 93.75 fps).
pub(crate) const DEFAULT_DECODE_CHUNK_FRAMES: usize = 250;

static RESOLVED_CONFIG: OnceLock<MemoryConfig> = OnceLock::new();

/// CPU execution provider arena allocation strategy for ONNX Runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrtArenaMode {
    /// Disable the per-session CPU memory arena, delegating allocations directly
    /// to the process allocator (e.g., jemalloc).
    Disabled,
    /// Register a single shared CPU arena allocator on the ORT Environment
    /// and opt sessions into `session.use_env_allocators`.
    Shared,
    /// Upstream default: per-session CPU arena and memory pattern enabled.
    Default,
}

/// ONNX Runtime graph optimization level for sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrtOptLevel {
    /// Basic semantics-preserving optimizations (`ORT_ENABLE_BASIC`).
    Level1,
    /// Extended node fusions such as Conv+Activation (`ORT_ENABLE_EXTENDED`).
    Level2,
    /// Layout optimizations (`ORT_ENABLE_LAYOUT`).
    Level3,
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
    pub(crate) decode_chunk_frames: usize,
    pub(crate) ort_disable_prepacking: bool,
    pub(crate) purge_allocator: bool,
    pub(crate) mmap_vvm: bool,
    pub(crate) ort_mem_pattern: bool,
    pub(crate) ort_flush_to_zero: bool,
    pub(crate) ort_opt_level: OrtOptLevel,
    pub(crate) jtalk_madv_random: bool,
    pub(crate) concurrent_sessions: bool,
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
            decode_chunk_frames: DEFAULT_DECODE_CHUNK_FRAMES,
            ort_disable_prepacking: false,
            purge_allocator: true,
            mmap_vvm: true,
            ort_mem_pattern: true,
            ort_flush_to_zero: true,
            ort_opt_level: OrtOptLevel::Level1,
            jtalk_madv_random: true,
            concurrent_sessions: false,
        }
    }
}

impl MemoryConfig {
    /// Returns the process-wide cached memory configuration resolved once from the environment.
    pub(crate) fn get() -> &'static Self {
        RESOLVED_CONFIG.get_or_init(Self::from_env)
    }

    /// Reads configuration from the current process environment.
    pub(crate) fn from_env() -> Self {
        Self::from_lookup(|key| env::var(key).ok())
    }

    /// Returns whether allocator dirty pages should be purged on model load/unload transitions.
    pub(crate) const fn should_purge_allocator(&self) -> bool {
        self.purge_allocator && !matches!(self.ort_arena, OrtArenaMode::Default)
    }

    /// Returns whether x86/ARM denormal flush-to-zero should be enabled on ORT CPU threads.
    pub(crate) const fn should_flush_to_zero(&self) -> bool {
        self.ort_flush_to_zero && !matches!(self.ort_arena, OrtArenaMode::Default)
    }

    /// Returns the effective ONNX Runtime graph optimization level.
    ///
    /// Defaults to `Level1` (`ORT_ENABLE_BASIC`) across all profiles because `0.vvm`
    /// benchmarks show no CPU/TTFB gain from `Level2` to offset its extra session-load work,
    /// while allowing explicit opt-in via `VV_CORE_ORT_OPT_LEVEL=2|3`.
    pub(crate) const fn effective_ort_opt_level(&self) -> OrtOptLevel {
        self.ort_opt_level
    }

    /// Returns whether Open JTalk's `sys.dic` mapping should be advised with `MADV_RANDOM`.
    pub(crate) const fn should_advise_jtalk_random(&self) -> bool {
        self.jtalk_madv_random && !matches!(self.ort_arena, OrtArenaMode::Default)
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
            decode_chunk_frames: lookup("VV_CORE_DECODE_CHUNK_FRAMES")
                .as_deref()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(defaults.decode_chunk_frames),
            ort_disable_prepacking: lookup("VV_CORE_ORT_DISABLE_PREPACKING")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.ort_disable_prepacking),
            purge_allocator: lookup("VV_CORE_PURGE_ALLOCATOR")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.purge_allocator),
            mmap_vvm: lookup("VV_CORE_MMAP_VVM")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.mmap_vvm),
            ort_mem_pattern: lookup("VV_CORE_ORT_MEM_PATTERN")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.ort_mem_pattern),
            ort_flush_to_zero: lookup("VV_CORE_ORT_FLUSH_TO_ZERO")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.ort_flush_to_zero),
            ort_opt_level: lookup("VV_CORE_ORT_OPT_LEVEL")
                .as_deref()
                .and_then(parse_opt_level)
                .unwrap_or(defaults.ort_opt_level),
            jtalk_madv_random: lookup("VV_CORE_JTALK_MADV_RANDOM")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.jtalk_madv_random),
            concurrent_sessions: lookup("VV_CORE_CONCURRENT_SESSIONS")
                .as_deref()
                .and_then(parse_bool)
                .unwrap_or(defaults.concurrent_sessions),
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

fn parse_opt_level(raw: &str) -> Option<OrtOptLevel> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "basic" | "level1" => Some(OrtOptLevel::Level1),
        "2" | "extended" | "level2" => Some(OrtOptLevel::Level2),
        "3" | "layout" | "level3" => Some(OrtOptLevel::Level3),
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

    use super::{DEFAULT_DECODE_CHUNK_FRAMES, MemoryConfig, OrtArenaMode, OrtOptLevel};

    #[test]
    fn defaults_match_low_memory_profile() {
        let cfg = MemoryConfig::from_lookup(|_| None);
        assert_eq!(cfg.ort_arena, OrtArenaMode::Disabled);
        assert!(cfg.arena_shrink);
        assert_eq!(cfg.global_threads, 2);
        assert!(cfg.talk_only);
        assert!(cfg.lazy_jtalk);
        assert!(cfg.purge_jtalk_on_empty);
        assert_eq!(cfg.decode_chunk_frames, DEFAULT_DECODE_CHUNK_FRAMES);
        assert!(!cfg.ort_disable_prepacking);
        assert!(cfg.purge_allocator);
        assert!(cfg.should_purge_allocator());
        assert!(cfg.mmap_vvm);
        assert!(cfg.ort_mem_pattern);
        assert!(cfg.ort_flush_to_zero);
        assert!(cfg.should_flush_to_zero());
        assert_eq!(cfg.ort_opt_level, OrtOptLevel::Level1);
        assert_eq!(cfg.effective_ort_opt_level(), OrtOptLevel::Level1);
        assert!(cfg.jtalk_madv_random);
        assert!(cfg.should_advise_jtalk_random());
        assert!(!cfg.concurrent_sessions);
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
            ("VV_CORE_DECODE_CHUNK_FRAMES", "128"),
            ("VV_CORE_ORT_DISABLE_PREPACKING", "1"),
            ("VV_CORE_PURGE_ALLOCATOR", "false"),
            ("VV_CORE_MMAP_VVM", "false"),
            ("VV_CORE_ORT_MEM_PATTERN", "false"),
            ("VV_CORE_ORT_FLUSH_TO_ZERO", "0"),
            ("VV_CORE_ORT_OPT_LEVEL", "2"),
            ("VV_CORE_JTALK_MADV_RANDOM", "false"),
            ("VV_CORE_CONCURRENT_SESSIONS", "true"),
        ]);
        let cfg = MemoryConfig::from_lookup(|k| map.get(k).map(|v| (*v).to_owned()));
        assert_eq!(cfg.ort_arena, OrtArenaMode::Shared);
        assert!(!cfg.arena_shrink);
        assert_eq!(cfg.global_threads, 0);
        assert!(!cfg.talk_only);
        assert!(!cfg.lazy_jtalk);
        assert!(!cfg.purge_jtalk_on_empty);
        assert_eq!(cfg.decode_chunk_frames, 128);
        assert!(cfg.ort_disable_prepacking);
        assert!(!cfg.purge_allocator);
        assert!(!cfg.should_purge_allocator());
        assert!(!cfg.mmap_vvm);
        assert!(!cfg.ort_mem_pattern);
        assert!(!cfg.ort_flush_to_zero);
        assert!(!cfg.should_flush_to_zero());
        assert_eq!(cfg.ort_opt_level, OrtOptLevel::Level2);
        assert_eq!(cfg.effective_ort_opt_level(), OrtOptLevel::Level2);
        assert!(!cfg.jtalk_madv_random);
        assert!(!cfg.should_advise_jtalk_random());
        assert!(cfg.concurrent_sessions);

        let zero_chunk = HashMap::from([
            ("VV_CORE_ORT_ARENA", "default"),
            ("VV_CORE_DECODE_CHUNK_FRAMES", "0"),
            ("VV_CORE_PURGE_ALLOCATOR", "true"),
            ("VV_CORE_ORT_FLUSH_TO_ZERO", "true"),
            ("VV_CORE_JTALK_MADV_RANDOM", "true"),
        ]);
        let upstream_like =
            MemoryConfig::from_lookup(|k| zero_chunk.get(k).map(|v| (*v).to_owned()));
        assert_eq!(upstream_like.decode_chunk_frames, 0);
        assert!(!upstream_like.should_purge_allocator());
        assert!(!upstream_like.should_flush_to_zero());
        assert_eq!(upstream_like.effective_ort_opt_level(), OrtOptLevel::Level1);
        assert!(!upstream_like.should_advise_jtalk_random());

        let upstream_explicit_opt = HashMap::from([
            ("VV_CORE_ORT_ARENA", "default"),
            ("VV_CORE_ORT_OPT_LEVEL", "extended"),
        ]);
        let upstream_l2 =
            MemoryConfig::from_lookup(|k| upstream_explicit_opt.get(k).map(|v| (*v).to_owned()));
        assert_eq!(upstream_l2.effective_ort_opt_level(), OrtOptLevel::Level2);

        let level3_map = HashMap::from([("VV_CORE_ORT_OPT_LEVEL", "3")]);
        let level3 = MemoryConfig::from_lookup(|k| level3_map.get(k).map(|v| (*v).to_owned()));
        assert_eq!(level3.effective_ort_opt_level(), OrtOptLevel::Level3);

        let invalid = HashMap::from([
            ("VV_CORE_ORT_ARENA", "bogus"),
            ("VV_CORE_GLOBAL_THREADS", "not-a-number"),
            ("VV_CORE_TALK_ONLY", "maybe"),
            ("VV_CORE_DECODE_CHUNK_FRAMES", "-5"),
            ("VV_CORE_ORT_DISABLE_PREPACKING", "dunno"),
            ("VV_CORE_PURGE_ALLOCATOR", "dunno"),
            ("VV_CORE_MMAP_VVM", "dunno"),
            ("VV_CORE_ORT_MEM_PATTERN", "dunno"),
            ("VV_CORE_ORT_FLUSH_TO_ZERO", "dunno"),
            ("VV_CORE_ORT_OPT_LEVEL", "99"),
            ("VV_CORE_JTALK_MADV_RANDOM", "dunno"),
            ("VV_CORE_CONCURRENT_SESSIONS", "dunno"),
        ]);
        let fallback = MemoryConfig::from_lookup(|k| invalid.get(k).map(|v| (*v).to_owned()));
        assert_eq!(fallback, MemoryConfig::default());
    }
}
