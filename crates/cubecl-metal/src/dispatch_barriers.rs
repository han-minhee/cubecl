//! Range-tracked buffer barriers for concurrent Metal compute dispatch.
//!
//! A Metal compute encoder created with `MTLDispatchTypeConcurrent` may run
//! its dispatches in parallel, so a dispatch that reads a byte range a
//! previously encoded dispatch wrote, or writes a byte range a previous one
//! read or wrote, needs an `MTLBarrierScopeBuffers` memory barrier between
//! them. [`BarrierTracker`] keeps the merged read and write ranges of every
//! dispatch encoded since the last barrier and answers whether the next one
//! needs a barrier.
//!
//! The module is platform-independent so its interval, merge and fallback
//! logic can be unit-tested on every host; the Metal stream builds a
//! [`DispatchAccess`] per dispatch, asks [`EncoderBarriers::before_dispatch`],
//! and encodes `memoryBarrierWithScope` on
//! [`BarrierDecision::BufferBarrier`].

mod adaptive;
mod graph;
mod interval;

pub use adaptive::{
    ADAPTIVE_LARGE_GRID_COOLDOWN_WINDOWS, ADAPTIVE_LARGE_GRID_THREADGROUPS, ADAPTIVE_WINDOW,
    AdaptiveConcurrency, AdaptiveDecision,
};
pub use graph::{GraphBufferUse, aggregate_graph_buffer_usage, plan_barriers, primer_binding_plan};
pub use interval::{BufferId, ByteRange, IntervalSet};

/// Environment variable that opts a process into concurrent Metal compute
/// dispatch. Truthy values (`1`, `true`, `yes`, `on`) force concurrent
/// encoders; `adaptive` lets [`AdaptiveConcurrency`] choose per encoder
/// window. Unset or any other value keeps the serial default.
pub const CONCURRENT_ENV: &str = "CUBECL_METAL_CONCURRENT";

/// Environment variable that forces serial Metal compute dispatch, overriding
/// [`CONCURRENT_ENV`] (including `adaptive`) when both are set. Used for A/B
/// runs and bisection.
pub const SERIAL_ENV: &str = "CUBECL_METAL_SERIAL";

/// Environment variable that restores a full barrier on every indirect
/// command of a captured graph instead of range-tracked barriers. Truthy
/// values (`1`, `true`, `yes`, `on`) select the conservative behavior; used
/// to bisect graph replay parity and performance.
pub const GRAPH_FULL_BARRIERS_ENV: &str = "CUBECL_METAL_GRAPH_FULL_BARRIERS";

/// Environment variable that opts a graph replay into declaring read-only
/// resources with `MTLResourceUsage::Read` and only buffers the graph writes
/// with `Read | Write`, instead of declaring every resident buffer `Read |
/// Write`. Truthy values (`1`, `true`, `yes`, `on`) enable the split.
pub const GRAPH_SPLIT_USAGE_ENV: &str = "CUBECL_METAL_GRAPH_SPLIT_USAGE";

/// How a Metal compute command encoder dispatches the kernels encoded into it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DispatchMode {
    /// `MTLDispatchTypeSerial`: every dispatch completes before the next one
    /// starts. The default.
    #[default]
    Serial,
    /// `MTLDispatchTypeConcurrent`: dispatches may overlap unless separated
    /// by a memory barrier.
    Concurrent,
}

impl DispatchMode {
    /// Whether dispatches in this mode may overlap.
    pub fn is_concurrent(self) -> bool {
        self == Self::Concurrent
    }
}

/// How the stream picks concurrent dispatch for its compute encoders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConcurrentSetting {
    /// Serial encoders only (the default).
    #[default]
    Off,
    /// Concurrent encoders with range-tracked barriers on every dispatch.
    Force,
    /// Concurrent encoders only while recent dispatch windows are not
    /// barrier-heavy, as decided by [`AdaptiveConcurrency`].
    Adaptive,
}

impl ConcurrentSetting {
    /// Resolve the setting from the values of [`CONCURRENT_ENV`] and
    /// [`SERIAL_ENV`].
    ///
    /// Serial is the default; a truthy serial value always wins (including
    /// over `adaptive`) so a bisection run can force serial without unsetting
    /// the concurrent opt-in.
    pub fn resolve(concurrent: Option<&str>, serial: Option<&str>) -> Self {
        if parse_flag(serial) {
            return Self::Off;
        }
        match concurrent.map(str::trim) {
            Some(value) if value.eq_ignore_ascii_case("adaptive") => Self::Adaptive,
            value if parse_flag(value) => Self::Force,
            _ => Self::Off,
        }
    }

    /// Resolve the setting from this process's environment.
    pub fn from_env() -> Self {
        let concurrent = std::env::var(CONCURRENT_ENV).ok();
        let serial = std::env::var(SERIAL_ENV).ok();
        Self::resolve(concurrent.as_deref(), serial.as_deref())
    }
}

/// Whether a graph replay keeps a full barrier on every indirect command.
/// `env` is the raw [`GRAPH_FULL_BARRIERS_ENV`] value, if set.
pub fn graph_full_barriers(env: Option<&str>) -> bool {
    parse_flag(env)
}

/// [`graph_full_barriers`] resolved from this process's environment.
pub fn graph_full_barriers_from_env() -> bool {
    graph_full_barriers(std::env::var(GRAPH_FULL_BARRIERS_ENV).ok().as_deref())
}

/// Whether a graph replay splits resource declarations by usage.
/// `env` is the raw [`GRAPH_SPLIT_USAGE_ENV`] value, if set.
pub fn graph_split_usage(env: Option<&str>) -> bool {
    parse_flag(env)
}

/// [`graph_split_usage`] resolved from this process's environment.
pub fn graph_split_usage_from_env() -> bool {
    graph_split_usage(std::env::var(GRAPH_SPLIT_USAGE_ENV).ok().as_deref())
}

/// Whether an environment value is an affirmative flag.
fn parse_flag(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// How a kernel uses one of its bound buffer slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferUse {
    /// Never touched by the kernel.
    Dead,
    /// Read only.
    Read,
    /// Written only.
    Write,
    /// Both read and written.
    ReadWrite,
}

impl BufferUse {
    /// From independent readable and writable flags: the compiler's
    /// `BufferIOAttr::is_readable`/`is_writable` pair, or `(true, true)` when
    /// the kernel's IO information is unknown.
    pub fn from_flags(readable: bool, writable: bool) -> Self {
        match (readable, writable) {
            (true, true) => Self::ReadWrite,
            (true, false) => Self::Read,
            (false, true) => Self::Write,
            (false, false) => Self::Dead,
        }
    }

    /// Whether the dispatch reads the slice.
    pub fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// Whether the dispatch writes the slice.
    pub fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// The byte ranges one dispatch may read and write.
#[derive(Clone, Debug, Default)]
pub struct DispatchAccess {
    reads: IntervalSet,
    writes: IntervalSet,
    unknown: bool,
}

impl DispatchAccess {
    /// A dispatch that touches no buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that the dispatch reads `range`.
    pub fn read(&mut self, range: ByteRange) {
        self.reads.insert(range);
    }

    /// Record that the dispatch writes `range`.
    pub fn write(&mut self, range: ByteRange) {
        self.writes.insert(range);
    }

    /// Record one bound buffer slice: `len` bytes at `offset` in `buffer`,
    /// used as `usage` describes.
    ///
    /// A dead slice is ignored. A slice whose byte range cannot be
    /// represented marks the whole dispatch unknown, so no hazard can be
    /// ruled out for it.
    pub fn add_slice(&mut self, buffer: BufferId, offset: usize, len: usize, usage: BufferUse) {
        if usage == BufferUse::Dead {
            return;
        }
        match ByteRange::from_slice(buffer, offset, len) {
            Some(range) => {
                if usage.reads() {
                    self.read(range);
                }
                if usage.writes() {
                    self.write(range);
                }
            }
            None => self.mark_unknown(),
        }
    }

    /// Record that some buffer's byte range could not be determined, so no
    /// hazard can be ruled out.
    pub fn mark_unknown(&mut self) {
        self.unknown = true;
    }

    /// Whether the dispatch may touch any buffer byte.
    pub fn has_access(&self) -> bool {
        self.unknown || !self.reads.is_empty() || !self.writes.is_empty()
    }
}

/// What a compute encoder must encode before a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierDecision {
    /// No barrier: the dispatch is independent of everything encoded since
    /// the last barrier.
    None,
    /// Encode `memoryBarrierWithScope(MTLBarrierScope::Buffers)` before the
    /// dispatch.
    BufferBarrier,
}

/// Range-tracked buffer hazards for one compute command encoder.
///
/// Tracks the merged read and write ranges of every dispatch encoded since
/// the last barrier. A dispatch conflicts when it reads a byte range a prior
/// dispatch wrote, writes a byte range a prior dispatch read, or writes a
/// byte range a prior dispatch wrote. Read-after-read overlaps never
/// conflict.
#[derive(Clone, Debug, Default)]
pub struct BarrierTracker {
    reads: IntervalSet,
    writes: IntervalSet,
    /// A dispatch since the last barrier had unknown access.
    prior_unknown: bool,
}

impl BarrierTracker {
    /// A tracker for a fresh encoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget every tracked access, as a barrier does.
    pub fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.prior_unknown = false;
    }

    /// Decide whether a barrier is needed before a dispatch with `access`,
    /// then record the dispatch for those that follow.
    ///
    /// A dispatch with unknown access cannot be bounded: if anything was
    /// recorded before it, a barrier goes before it, and its own effects stay
    /// unknown for the next dispatch that touches a buffer (which therefore
    /// gets a second barrier). Known accesses after an unknown dispatch
    /// record normally once that barrier clears the unknown state.
    pub fn before_dispatch(&mut self, access: &DispatchAccess) -> BarrierDecision {
        let has_prior = self.prior_unknown || !self.reads.is_empty() || !self.writes.is_empty();
        let conflict = if !has_prior {
            false
        } else if access.unknown {
            true
        } else if self.prior_unknown {
            access.has_access()
        } else {
            access.reads.intersects_set(&self.writes)
                || access.writes.intersects_set(&self.reads)
                || access.writes.intersects_set(&self.writes)
        };

        if conflict {
            self.clear();
        }
        if access.unknown {
            self.prior_unknown = true;
        } else {
            self.reads.extend_from(&access.reads);
            self.writes.extend_from(&access.writes);
        }

        if conflict {
            BarrierDecision::BufferBarrier
        } else {
            BarrierDecision::None
        }
    }
}

/// Barrier state for one encoder: inert in serial mode, range-tracked in
/// concurrent mode.
#[derive(Clone, Debug)]
pub struct EncoderBarriers {
    mode: DispatchMode,
    tracker: BarrierTracker,
}

impl EncoderBarriers {
    /// Barrier state for an encoder created with `mode`.
    pub fn new(mode: DispatchMode) -> Self {
        Self {
            mode,
            tracker: BarrierTracker::new(),
        }
    }

    /// The dispatch mode this state was created for.
    pub fn mode(&self) -> DispatchMode {
        self.mode
    }

    /// Decide whether a barrier is needed before a dispatch with `access`.
    ///
    /// A serial encoder orders its dispatches itself, so it never needs one.
    pub fn before_dispatch(&mut self, access: &DispatchAccess) -> BarrierDecision {
        if self.mode.is_concurrent() {
            self.tracker.before_dispatch(access)
        } else {
            BarrierDecision::None
        }
    }

    /// Record `access` and report the barrier a concurrent encoder would
    /// need, regardless of this encoder's mode. Adaptive concurrency calls
    /// this on serial encoders too to measure hazard density.
    pub fn track(&mut self, access: &DispatchAccess) -> BarrierDecision {
        self.tracker.before_dispatch(access)
    }
}

#[cfg(test)]
mod tests;
