//! Adaptive concurrent-dispatch policy for Metal compute encoders.

use super::DispatchMode;

/// Dispatches in one adaptive window before re-evaluating the mode.
pub const ADAPTIVE_WINDOW: u32 = 32;

/// Mean threadgroups per dispatch above which a window counts as a
/// large-grid window for the adaptive policy.
///
/// Wave-3 window logs at `06889bb5` showed Qwen3-4B windows at or below 849
/// threadgroups and muse windows at or below 444, while gemma4 prefill windows
/// reached 5,649–48,819 and its output-head window ~8,360. The threshold sits
/// between those regimes, so large-grid models stay serial.
pub const ADAPTIVE_LARGE_GRID_THREADGROUPS: u64 = 2048;

/// Low-threadgroup windows to keep serial after a large-grid window before
/// concurrent mode may be enabled again. Matches [`ADAPTIVE_WINDOW`] windows
/// (32), preventing gemma's recurring large-grid windows from re-enabling
/// concurrent mode between them.
pub const ADAPTIVE_LARGE_GRID_COOLDOWN_WINDOWS: u32 = 32;

/// What one closed adaptive window observed and decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveDecision {
    /// Preferred encoder mode for the next window.
    pub mode: DispatchMode,
    /// Whether the preferred mode changed at this boundary.
    pub changed: bool,
    /// Dispatches observed in the window.
    pub dispatches: u32,
    /// Dispatches that would not have needed a barrier (the first dispatch
    /// of each barrier epoch counts as independent).
    pub independent: u32,
    /// Mean threadgroups per dispatch in the window.
    pub avg_threadgroups: u64,
    /// Mean sum of bound buffer sizes per dispatch in the window.
    pub avg_bytes: u64,
    /// Whether the window exceeded [`ADAPTIVE_LARGE_GRID_THREADGROUPS`].
    pub large_grid: bool,
}

/// Adaptive concurrent-dispatch policy.
///
/// Starts serial and measures, per window, how many dispatches would have
/// needed a barrier in concurrent mode. Windows with at least a quarter of
/// independent dispatches prefer concurrent encoders; windows with fewer than
/// an eighth switch back to serial; the band in between keeps the current
/// mode as hysteresis. Explicit barriers only pay off when enough independent
/// dispatches can overlap, while a chain that needs a barrier on almost every
/// dispatch is cheaper on a serial encoder.
///
/// Windows whose mean dispatch grid exceeds
/// [`ADAPTIVE_LARGE_GRID_THREADGROUPS`] force serial mode and hold it for
/// [`ADAPTIVE_LARGE_GRID_COOLDOWN_WINDOWS`] low-grid windows. Large-grid
/// dispatches are the regime where memory pressure and tail-stall exposure are
/// highest, and they are also where per-window hazard density is a poor guide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveConcurrency {
    preferred: DispatchMode,
    dispatches: u32,
    independent: u32,
    threadgroups: u64,
    bytes: u64,
    cooldown: u32,
}

impl Default for AdaptiveConcurrency {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveConcurrency {
    /// A serial-first policy with an empty window.
    pub fn new() -> Self {
        Self {
            preferred: DispatchMode::Serial,
            dispatches: 0,
            independent: 0,
            threadgroups: 0,
            bytes: 0,
            cooldown: 0,
        }
    }

    /// The preferred encoder mode at this point.
    pub fn preferred(&self) -> DispatchMode {
        self.preferred
    }

    /// Record one dispatch: `conflict` is whether it would need a barrier
    /// after the prior epoch, `threadgroups` is its grid size, and `bytes` is
    /// the sum of its bound buffer sizes. Returns the closed window's decision
    /// once [`ADAPTIVE_WINDOW`] dispatches have accumulated.
    pub fn record(
        &mut self,
        conflict: bool,
        threadgroups: u64,
        bytes: u64,
    ) -> Option<AdaptiveDecision> {
        self.dispatches += 1;
        if !conflict {
            self.independent += 1;
        }
        self.threadgroups = self.threadgroups.saturating_add(threadgroups);
        self.bytes = self.bytes.saturating_add(bytes);
        if self.dispatches < ADAPTIVE_WINDOW {
            return None;
        }
        let dispatches = self.dispatches;
        let independent = self.independent;
        let avg_threadgroups = self.threadgroups / u64::from(dispatches);
        let avg_bytes = self.bytes / u64::from(dispatches);
        let previous = self.preferred;
        let large_grid = avg_threadgroups > ADAPTIVE_LARGE_GRID_THREADGROUPS;
        if large_grid {
            self.preferred = DispatchMode::Serial;
            self.cooldown = ADAPTIVE_LARGE_GRID_COOLDOWN_WINDOWS;
        } else if self.cooldown > 0 {
            self.cooldown -= 1;
            self.preferred = DispatchMode::Serial;
        } else if independent * 4 >= dispatches {
            self.preferred = DispatchMode::Concurrent;
        } else if independent * 8 < dispatches {
            self.preferred = DispatchMode::Serial;
        }
        self.dispatches = 0;
        self.independent = 0;
        self.threadgroups = 0;
        self.bytes = 0;
        Some(AdaptiveDecision {
            mode: self.preferred,
            changed: self.preferred != previous,
            dispatches,
            independent,
            avg_threadgroups,
            avg_bytes,
            large_grid,
        })
    }
}
