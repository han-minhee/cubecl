//! Batch and submission limits for the Metal stream, and their environment
//! overrides.
//!
//! The defaults are tiered by the last character of the Metal architecture
//! name (`p` phone, `g` base/pro, `s`/`d` max/ultra). Environment variables
//! override individual limits on top of the tier defaults for tuning and A/B
//! runs without changing the defaults; invalid or out-of-range values are
//! ignored (a positive override of `0` is ignored, while `0` disables the idle
//! kick).
//!
//! This module is platform-independent so parsing, precedence and clamping
//! are unit-tested on every host.

/// Maximum committed command buffers allowed in flight on the desktop/laptop
/// tiers before back-pressure waits on the oldest one. Kept well below
/// Metal's 64-buffer per-queue pool while keeping enough batches queued ahead
/// that the GPU never drains idle between submissions.
const MAX_IN_FLIGHT_DESKTOP: usize = 8;

/// Dispatches accumulated before flushing the first batch on an otherwise
/// idle stream, so the GPU starts executing promptly while the CPU encodes
/// subsequent larger batches in parallel.
pub const DEFAULT_IDLE_KICK_OPS: usize = 12;

/// Environment variable overriding the maximum dispatches per batch.
pub const MAX_OPS_PER_BATCH_ENV: &str = "DUBU_METAL_MAX_OPS_PER_BATCH";
/// Environment variable overriding the maximum batch size in MiB.
pub const MAX_MB_PER_BATCH_ENV: &str = "DUBU_METAL_MAX_MB_PER_BATCH";
/// Environment variable overriding the maximum submitted dispatches across
/// in-flight command buffers.
pub const MAX_SUBMITTED_OPS_ENV: &str = "DUBU_METAL_MAX_SUBMITTED_OPS";
/// Environment variable overriding the maximum committed command buffers in
/// flight.
pub const MAX_IN_FLIGHT_ENV: &str = "DUBU_METAL_MAX_IN_FLIGHT";
/// Environment variable overriding the idle-GPU kick interval (`0` disables).
pub const IDLE_KICK_OPS_ENV: &str = "DUBU_METAL_IDLE_KICK_OPS";

/// Upper bounds accepted from the environment, matching Metal's queue and
/// the stream's batch accounting limits.
const MAX_OPS_PER_BATCH_CAP: usize = 4096;
const MAX_MB_PER_BATCH_CAP: usize = 1024 * 1024;
const MAX_SUBMITTED_OPS_CAP: usize = 65536;
const MAX_IN_FLIGHT_CAP: usize = 64;
const IDLE_KICK_OPS_CAP: usize = 4096;

/// Limits that bound how many dispatches a Metal stream batches, submits
/// ahead and keeps in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLimits {
    /// Dispatches per batch before committing a command buffer.
    pub max_ops_per_batch: usize,
    /// Batch bytes (MiB) before committing a command buffer.
    pub max_mb_per_batch: usize,
    /// Dispatches submitted across in-flight command buffers before waiting
    /// on the oldest.
    pub max_submitted_ops: usize,
    /// Committed command buffers allowed in flight at once.
    pub max_in_flight: usize,
    /// Dispatch count at which an idle GPU kicks the open batch early;
    /// `0` disables the idle kick.
    pub idle_kick_ops: usize,
}

impl BatchLimits {
    /// Tier defaults for a Metal architecture name.
    ///
    /// Base/pro (`g`) uses tighter command-buffer limits to stay well under
    /// macOS IOGPU watchdog timeouts when resident weights approach
    /// working-set capacity.
    pub fn for_architecture(arch: &str) -> Self {
        let (max_ops_per_batch, max_mb_per_batch, max_submitted_ops, max_in_flight) =
            match arch.chars().last() {
                Some('s' | 'd') => (128, 2048, 4096, MAX_IN_FLIGHT_DESKTOP), // max, ultra
                Some('p') => (64, 512, 1024, 4),                             // phone
                Some('g') => (64, 384, 512, 3),                              // base, pro
                _ => (64, 512, 1024, 4),                                     // unrecognized
            };
        Self {
            max_ops_per_batch,
            max_mb_per_batch,
            max_submitted_ops,
            max_in_flight,
            idle_kick_ops: DEFAULT_IDLE_KICK_OPS,
        }
    }

    /// Tier defaults with the process environment's overrides applied.
    pub fn from_env(arch: &str) -> Self {
        Self::resolve(arch, |name| std::env::var(name).ok())
    }

    /// Tier defaults with overrides read through `lookup`.
    pub fn resolve(arch: &str, lookup: impl Fn(&str) -> Option<String>) -> Self {
        let mut limits = Self::for_architecture(arch);
        if let Some(value) = parse_positive(lookup(MAX_OPS_PER_BATCH_ENV)) {
            limits.max_ops_per_batch = value.min(MAX_OPS_PER_BATCH_CAP);
        }
        if let Some(value) = parse_positive(lookup(MAX_MB_PER_BATCH_ENV)) {
            limits.max_mb_per_batch = value.min(MAX_MB_PER_BATCH_CAP);
        }
        if let Some(value) = parse_positive(lookup(MAX_SUBMITTED_OPS_ENV)) {
            limits.max_submitted_ops = value.min(MAX_SUBMITTED_OPS_CAP);
        }
        if let Some(value) = parse_positive(lookup(MAX_IN_FLIGHT_ENV)) {
            limits.max_in_flight = value.min(MAX_IN_FLIGHT_CAP);
        }
        if let Some(value) = parse_non_negative(lookup(IDLE_KICK_OPS_ENV)) {
            limits.idle_kick_ops = value.min(IDLE_KICK_OPS_CAP);
        }
        limits
    }
}

/// Parse a strict positive integer, ignoring surrounding whitespace.
fn parse_positive(value: Option<String>) -> Option<usize> {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&value| value > 0)
}

/// Parse a non-negative integer, ignoring surrounding whitespace.
fn parse_non_negative(value: Option<String>) -> Option<usize> {
    value.and_then(|value| value.trim().parse::<usize>().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup<'a>(values: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&str, &str> = values.iter().copied().collect();
        move |name| map.get(name).map(|value| (*value).to_string())
    }

    #[test]
    fn defaults_match_tiers() {
        let base = BatchLimits::for_architecture("applegpu_g15g");
        assert_eq!(
            base,
            BatchLimits {
                max_ops_per_batch: 64,
                max_mb_per_batch: 384,
                max_submitted_ops: 512,
                max_in_flight: 3,
                idle_kick_ops: 12,
            }
        );
        let max = BatchLimits::for_architecture("applegpu_g15s");
        assert_eq!(
            (
                max.max_ops_per_batch,
                max.max_mb_per_batch,
                max.max_submitted_ops,
                max.max_in_flight,
                max.idle_kick_ops
            ),
            (128, 2048, 4096, 8, 12)
        );
        let ultra = BatchLimits::for_architecture("applegpu_g15d");
        assert_eq!(ultra, max);
        let phone = BatchLimits::for_architecture("applegpu_g15p");
        assert_eq!(
            (
                phone.max_ops_per_batch,
                phone.max_mb_per_batch,
                phone.max_submitted_ops,
                phone.max_in_flight,
                phone.idle_kick_ops
            ),
            (64, 512, 1024, 4, 12)
        );
        let unknown = BatchLimits::for_architecture("applegpu_g15x");
        assert_eq!(unknown, phone);
    }

    #[test]
    fn env_overrides_apply_on_top_of_tier_defaults() {
        let defaults = BatchLimits::for_architecture("applegpu_g15g");
        let overridden = BatchLimits::resolve(
            "applegpu_g15g",
            lookup(&[
                (MAX_OPS_PER_BATCH_ENV, "128"),
                (MAX_MB_PER_BATCH_ENV, "1024"),
                (MAX_SUBMITTED_OPS_ENV, "1024"),
                (MAX_IN_FLIGHT_ENV, "4"),
                (IDLE_KICK_OPS_ENV, "24"),
            ]),
        );
        assert_eq!(
            overridden,
            BatchLimits {
                max_ops_per_batch: 128,
                max_mb_per_batch: 1024,
                max_submitted_ops: 1024,
                max_in_flight: 4,
                idle_kick_ops: 24,
            }
        );

        // Only the provided variable overrides its field; the rest stay at
        // the tier defaults.
        let partial =
            BatchLimits::resolve("applegpu_g15g", lookup(&[(MAX_OPS_PER_BATCH_ENV, " 96 ")]));
        assert_eq!(partial.max_ops_per_batch, 96);
        assert_eq!(partial.max_mb_per_batch, defaults.max_mb_per_batch);
        assert_eq!(partial.max_submitted_ops, defaults.max_submitted_ops);
        assert_eq!(partial.max_in_flight, defaults.max_in_flight);
        assert_eq!(partial.idle_kick_ops, defaults.idle_kick_ops);

        // Env overrides also apply to the max/ultra tier.
        let max_override =
            BatchLimits::resolve("applegpu_g15s", lookup(&[(MAX_IN_FLIGHT_ENV, "12")]));
        assert_eq!(max_override.max_in_flight, 12);
        assert_eq!(max_override.max_ops_per_batch, 128);
    }

    #[test]
    fn invalid_values_are_ignored_and_caps_clamp() {
        let defaults = BatchLimits::for_architecture("applegpu_g15g");
        for invalid in ["", " ", "abc", "-1", "1.5", "0x10"] {
            let limits = BatchLimits::resolve(
                "applegpu_g15g",
                lookup(&[
                    (MAX_OPS_PER_BATCH_ENV, invalid),
                    (MAX_MB_PER_BATCH_ENV, invalid),
                    (MAX_SUBMITTED_OPS_ENV, invalid),
                    (MAX_IN_FLIGHT_ENV, invalid),
                    (IDLE_KICK_OPS_ENV, invalid),
                ]),
            );
            assert_eq!(limits, defaults, "invalid value {invalid:?}");
        }

        // Zero is not a valid positive limit, so the tier default stays, but
        // it is a valid idle-kick value that disables the idle kick.
        let zero_positive = BatchLimits::resolve(
            "applegpu_g15g",
            lookup(&[
                (MAX_OPS_PER_BATCH_ENV, "0"),
                (MAX_MB_PER_BATCH_ENV, "0"),
                (MAX_SUBMITTED_OPS_ENV, "0"),
                (MAX_IN_FLIGHT_ENV, "0"),
            ]),
        );
        assert_eq!(zero_positive, defaults);
        let disabled = BatchLimits::resolve("applegpu_g15g", lookup(&[(IDLE_KICK_OPS_ENV, " 0 ")]));
        assert_eq!(disabled.idle_kick_ops, 0);
        assert_eq!(disabled.max_ops_per_batch, defaults.max_ops_per_batch);

        let clamped = BatchLimits::resolve(
            "applegpu_g15g",
            lookup(&[
                (MAX_OPS_PER_BATCH_ENV, "99999999"),
                (MAX_MB_PER_BATCH_ENV, "99999999"),
                (MAX_SUBMITTED_OPS_ENV, "99999999"),
                (MAX_IN_FLIGHT_ENV, "99999999"),
                (IDLE_KICK_OPS_ENV, "99999999"),
            ]),
        );
        assert_eq!(
            clamped,
            BatchLimits {
                max_ops_per_batch: MAX_OPS_PER_BATCH_CAP,
                max_mb_per_batch: MAX_MB_PER_BATCH_CAP,
                max_submitted_ops: MAX_SUBMITTED_OPS_CAP,
                max_in_flight: MAX_IN_FLIGHT_CAP,
                idle_kick_ops: IDLE_KICK_OPS_CAP,
            }
        );

        // Small values are accepted verbatim.
        let one = BatchLimits::resolve(
            "applegpu_g15g",
            lookup(&[
                (MAX_OPS_PER_BATCH_ENV, "1"),
                (MAX_MB_PER_BATCH_ENV, "1"),
                (MAX_SUBMITTED_OPS_ENV, "1"),
                (MAX_IN_FLIGHT_ENV, "1"),
                (IDLE_KICK_OPS_ENV, "1"),
            ]),
        );
        assert_eq!(
            (
                one.max_ops_per_batch,
                one.max_mb_per_batch,
                one.max_submitted_ops,
                one.max_in_flight,
                one.idle_kick_ops
            ),
            (1, 1, 1, 1, 1)
        );
    }
}
