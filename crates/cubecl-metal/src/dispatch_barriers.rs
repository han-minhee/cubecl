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

use std::collections::BTreeMap;

/// Environment variable that opts a process into concurrent Metal compute
/// dispatch. Truthy values are `1`, `true`, `yes`, and `on`.
pub const CONCURRENT_ENV: &str = "CUBECL_METAL_CONCURRENT";

/// Environment variable that forces serial Metal compute dispatch, overriding
/// [`CONCURRENT_ENV`] when both are set. Used for A/B runs and bisection.
pub const SERIAL_ENV: &str = "CUBECL_METAL_SERIAL";

/// Environment variable that restores a full barrier on every indirect
/// command of a captured graph instead of range-tracked barriers. Truthy
/// values (`1`, `true`, `yes`, `on`) select the conservative behavior; used
/// to bisect graph replay parity and performance.
pub const GRAPH_FULL_BARRIERS_ENV: &str = "CUBECL_METAL_GRAPH_FULL_BARRIERS";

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
    /// Resolve the mode from the values of [`CONCURRENT_ENV`] and
    /// [`SERIAL_ENV`].
    ///
    /// Serial is the default; a truthy serial value always wins over a truthy
    /// concurrent value so a bisection run can force serial without unsetting
    /// the concurrent opt-in.
    pub fn resolve(concurrent: Option<&str>, serial: Option<&str>) -> Self {
        if parse_flag(serial) {
            Self::Serial
        } else if parse_flag(concurrent) {
            Self::Concurrent
        } else {
            Self::Serial
        }
    }

    /// Resolve the mode from this process's environment.
    pub fn from_env() -> Self {
        let concurrent = std::env::var(CONCURRENT_ENV).ok();
        let serial = std::env::var(SERIAL_ENV).ok();
        Self::resolve(concurrent.as_deref(), serial.as_deref())
    }

    /// Whether dispatches in this mode may overlap.
    pub fn is_concurrent(self) -> bool {
        self == Self::Concurrent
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

/// Whether an environment value is an affirmative flag.
fn parse_flag(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Identity of the Metal buffer a byte range belongs to: the address of the
/// underlying `MTLBuffer` object. Slices of one buffer share it.
pub type BufferId = usize;

/// A half-open byte interval `[start, end)` inside one buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ByteRange {
    /// The buffer the interval belongs to.
    pub buffer: BufferId,
    /// First byte of the interval.
    pub start: u64,
    /// One past the last byte of the interval.
    pub end: u64,
}

impl ByteRange {
    /// The interval covering `len` bytes at `start`, or `None` when the end
    /// overflows `u64` (callers treat that as an unknown range).
    pub fn new(buffer: BufferId, start: u64, len: u64) -> Option<Self> {
        Some(Self {
            buffer,
            start,
            end: start.checked_add(len)?,
        })
    }

    /// The interval covering a bound buffer slice of `len` bytes at `offset`,
    /// or `None` when its end cannot be represented.
    pub fn from_slice(buffer: BufferId, offset: usize, len: usize) -> Option<Self> {
        Self::new(
            buffer,
            u64::try_from(offset).ok()?,
            u64::try_from(len).ok()?,
        )
    }

    /// Whether the interval covers no bytes.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Whether `self` and `other` are in the same buffer and share at least
    /// one byte.
    ///
    /// Intervals that only touch (`[0, 10)` and `[10, 20)`) do not overlap.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.buffer == other.buffer
            && !self.is_empty()
            && !other.is_empty()
            && self.start < other.end
            && other.start < self.end
    }
}

/// Merged byte intervals grouped by buffer.
///
/// Each buffer's intervals are kept sorted and merged whenever they overlap
/// or touch, so a run of dispatches over the same weights or output range
/// collapses to one interval per buffer and lookups stay logarithmic.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IntervalSet {
    by_buffer: BTreeMap<BufferId, Vec<(u64, u64)>>,
}

impl IntervalSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the set contains no interval.
    pub fn is_empty(&self) -> bool {
        self.by_buffer.is_empty()
    }

    /// Number of merged intervals stored across all buffers.
    pub fn interval_count(&self) -> usize {
        self.by_buffer.values().map(Vec::len).sum()
    }

    /// Drop every interval.
    pub fn clear(&mut self) {
        self.by_buffer.clear();
    }

    /// Insert `range`, merging it with every interval it overlaps or touches.
    /// Empty ranges are ignored.
    pub fn insert(&mut self, range: ByteRange) {
        if range.is_empty() {
            return;
        }
        let intervals = self.by_buffer.entry(range.buffer).or_default();
        // First interval that does not end before `range` starts; anything
        // earlier is disjoint, anything from here that starts at or before
        // `range.end` overlaps or touches and merges into the new interval.
        let first = intervals.partition_point(|&(_, end)| end < range.start);
        let mut start = range.start;
        let mut end = range.end;
        let mut last = first;
        while last < intervals.len() && intervals[last].0 <= end {
            start = start.min(intervals[last].0);
            end = end.max(intervals[last].1);
            last += 1;
        }
        intervals.splice(first..last, core::iter::once((start, end)));
    }

    /// Whether any stored interval shares a byte with `range`.
    pub fn intersects(&self, range: &ByteRange) -> bool {
        if range.is_empty() {
            return false;
        }
        let Some(intervals) = self.by_buffer.get(&range.buffer) else {
            return false;
        };
        // First interval that ends after `range` starts.
        let index = intervals.partition_point(|&(_, end)| end <= range.start);
        index < intervals.len() && intervals[index].0 < range.end
    }

    /// Whether any interval in `self` shares a byte with any interval in
    /// `other`.
    pub fn intersects_set(&self, other: &Self) -> bool {
        other.iter().any(|range| self.intersects(&range))
    }

    /// Insert every interval of `other` into `self`.
    pub fn extend_from(&mut self, other: &Self) {
        for range in other.iter() {
            self.insert(range);
        }
    }

    /// Iterate over the stored intervals.
    pub fn iter(&self) -> impl Iterator<Item = ByteRange> + '_ {
        self.by_buffer.iter().flat_map(|(&buffer, intervals)| {
            intervals
                .iter()
                .map(move |&(start, end)| ByteRange { buffer, start, end })
        })
    }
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
}

/// Plan the barrier flags for a sequence of dispatches encoded into one
/// concurrent indirect command buffer.
///
/// `true` at index `i` means command `i` must wait for the commands before it
/// (`MTLIndirectComputeCommand::setBarrier`); `false` lets it overlap the
/// previous epoch. The first dispatch never needs a barrier inside the
/// buffer, and unknown accesses use the same full-barrier bracketing as
/// [`BarrierTracker`]. The caller executes the buffer from a serial compute
/// encoder, which adds a barrier before the range.
pub fn plan_barriers<'a>(accesses: impl IntoIterator<Item = &'a DispatchAccess>) -> Vec<bool> {
    let mut tracker = BarrierTracker::new();
    accesses
        .into_iter()
        .map(|access| tracker.before_dispatch(access) == BarrierDecision::BufferBarrier)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(buffer: BufferId, start: u64, end: u64) -> ByteRange {
        ByteRange { buffer, start, end }
    }

    fn access(reads: &[ByteRange], writes: &[ByteRange]) -> DispatchAccess {
        let mut access = DispatchAccess::new();
        for &range in reads {
            access.read(range);
        }
        for &range in writes {
            access.write(range);
        }
        access
    }

    #[test]
    fn byte_range_overlap_is_half_open_and_per_buffer() {
        assert!(range(1, 0, 10).overlaps(&range(1, 9, 20)));
        assert!(range(1, 0, 10).overlaps(&range(1, 0, 10)));
        // Touching at an edge is not an overlap.
        assert!(!range(1, 0, 10).overlaps(&range(1, 10, 20)));
        assert!(!range(1, 10, 20).overlaps(&range(1, 0, 10)));
        // Different buffers never overlap.
        assert!(!range(1, 0, 10).overlaps(&range(2, 5, 6)));
        // Empty ranges share no byte.
        assert!(!range(1, 5, 5).overlaps(&range(1, 0, 10)));
        assert!(!range(1, 0, 10).overlaps(&range(1, 5, 5)));
        // Overflow is rejected rather than wrapping.
        assert!(ByteRange::new(1, u64::MAX, 1).is_none());
        assert!(ByteRange::new(1, u64::MAX - 1, 1).is_some());
        assert!(ByteRange::from_slice(1, usize::MAX, 1).is_none());
        assert_eq!(ByteRange::from_slice(3, 16, 32), Some(range(3, 16, 48)));
    }

    #[test]
    fn interval_set_merges_overlapping_and_touching_ranges() {
        let mut set = IntervalSet::new();
        set.insert(range(1, 10, 20));
        set.insert(range(1, 30, 40));
        assert_eq!(set.interval_count(), 2);

        // Touching intervals merge.
        set.insert(range(1, 20, 25));
        assert_eq!(set.interval_count(), 2);
        set.insert(range(1, 25, 30));
        assert_eq!(set.interval_count(), 1);
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![range(1, 10, 40)]);

        // A range spanning several stored intervals collapses them all.
        let mut set = IntervalSet::new();
        set.insert(range(1, 0, 5));
        set.insert(range(1, 10, 15));
        set.insert(range(1, 20, 25));
        set.insert(range(1, 3, 22));
        assert_eq!(set.interval_count(), 1);
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![range(1, 0, 25)]);

        // Different buffers stay separate.
        let mut set = IntervalSet::new();
        set.insert(range(1, 0, 100));
        set.insert(range(2, 0, 100));
        assert_eq!(set.interval_count(), 2);
        assert!(set.intersects(&range(1, 99, 101)));
        assert!(set.intersects(&range(2, 0, 1)));
        assert!(!set.intersects(&range(3, 0, 100)));

        // Empty ranges are ignored.
        let mut set = IntervalSet::new();
        set.insert(range(1, 5, 5));
        assert!(set.is_empty());
        assert!(!set.intersects(&range(1, 5, 6)));
    }

    #[test]
    fn interval_set_intersection_handles_edges() {
        let mut set = IntervalSet::new();
        set.insert(range(1, 10, 20));
        set.insert(range(1, 30, 40));

        assert!(set.intersects(&range(1, 0, 11)));
        assert!(set.intersects(&range(1, 19, 21)));
        assert!(set.intersects(&range(1, 39, 40)));
        assert!(set.intersects(&range(1, 0, 100)));
        // Touching a boundary is not an intersection.
        assert!(!set.intersects(&range(1, 0, 10)));
        assert!(!set.intersects(&range(1, 20, 30)));
        assert!(!set.intersects(&range(1, 40, 50)));
        // Empty probes never intersect.
        assert!(!set.intersects(&range(1, 15, 15)));
        assert!(!set.intersects(&range(1, 10, 10)));
    }

    #[test]
    fn interval_set_intersection_matches_brute_force() {
        // Deterministic LCG driving inserts and probes; compares the merged
        // structure against a naive list of every inserted range.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        let mut set = IntervalSet::new();
        let mut naive = Vec::new();
        for _ in 0..500 {
            let buffer = (next() % 3) as usize;
            let start = next() % 1000;
            let len = 1 + next() % 50;
            let inserted = ByteRange::new(buffer, start, len).unwrap();
            set.insert(inserted);
            naive.push(inserted);
            for _ in 0..4 {
                let probe =
                    ByteRange::new((next() % 3) as usize, next() % 1100, next() % 60).unwrap();
                let expected = naive.iter().any(|range| range.overlaps(&probe));
                assert_eq!(set.intersects(&probe), expected, "probe {probe:?}");
            }
        }
        // Merging keeps the interval count at most the number inserted.
        assert!(set.interval_count() <= naive.len());
    }

    #[test]
    fn interval_set_intersects_set_checks_every_pair() {
        let mut a = IntervalSet::new();
        a.insert(range(1, 0, 10));
        a.insert(range(2, 50, 60));

        let mut disjoint = IntervalSet::new();
        disjoint.insert(range(1, 10, 20));
        disjoint.insert(range(2, 0, 50));
        disjoint.insert(range(3, 0, 100));
        assert!(!a.intersects_set(&disjoint));

        let mut touching = IntervalSet::new();
        touching.insert(range(1, 10, 20));
        touching.insert(range(2, 59, 70));
        assert!(a.intersects_set(&touching));
    }

    #[test]
    fn disjoint_ranges_elide_barriers() {
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 0, 100)])),
            BarrierDecision::None
        );
        // Disjoint write to the same buffer.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 200, 300)])),
            BarrierDecision::None
        );
        // Read touching both writes at their boundaries but sharing no byte.
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 100, 200)], &[])),
            BarrierDecision::None
        );
        // Same offsets in a different buffer never conflict.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(2, 0, 100)])),
            BarrierDecision::None
        );
    }

    #[test]
    fn read_only_weights_never_barrier_and_merge() {
        let mut tracker = BarrierTracker::new();
        for _ in 0..40 {
            let weights = access(&[range(7, 0, 4096), range(8, 512, 1536)], &[]);
            assert_eq!(tracker.before_dispatch(&weights), BarrierDecision::None);
        }
        assert_eq!(tracker.reads.interval_count(), 2);
        assert!(tracker.writes.is_empty());
        assert_eq!(
            tracker.reads.iter().collect::<Vec<_>>(),
            vec![range(7, 0, 4096), range(8, 512, 1536)]
        );
    }

    #[test]
    fn overlapping_writes_and_reads_insert_one_barrier() {
        // RAW: write then read of an overlapping range.
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 0, 100)])),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 50, 60)], &[])),
            BarrierDecision::BufferBarrier
        );
        // The barrier separated the write; only the reader remains tracked.
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 50, 60)], &[])),
            BarrierDecision::None
        );
        // WAR: a write overlapping that reader needs the next barrier.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 55, 56)])),
            BarrierDecision::BufferBarrier
        );
        // After that barrier the previous write is forgotten; a disjoint write
        // on the same buffer is free.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 200, 300)])),
            BarrierDecision::None
        );

        // WAW: two writes sharing a byte.
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(2, 0, 10)])),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(2, 9, 20)])),
            BarrierDecision::BufferBarrier
        );

        // One conflicting buffer among several conflicts the dispatch, and a
        // single barrier covers every range it touches.
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 0, 10), range(2, 0, 10)])),
            BarrierDecision::None
        );
        let next = access(&[range(1, 100, 110), range(2, 5, 6)], &[range(3, 0, 10)]);
        assert_eq!(
            tracker.before_dispatch(&next),
            BarrierDecision::BufferBarrier
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(3, 0, 10)])),
            BarrierDecision::BufferBarrier
        );
    }

    #[test]
    fn unknown_ranges_bracket_neighboring_dispatches() {
        let mut unknown = DispatchAccess::new();
        unknown.mark_unknown();

        // Nothing prior: no barrier before the first unknown dispatch.
        let mut tracker = BarrierTracker::new();
        assert_eq!(tracker.before_dispatch(&unknown), BarrierDecision::None);
        // A dispatch touching nothing passes without a barrier and leaves the
        // unknown state pending.
        assert_eq!(
            tracker.before_dispatch(&DispatchAccess::new()),
            BarrierDecision::None
        );
        // The next dispatch that touches a buffer needs a barrier after the
        // unknown one.
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 0, 10)], &[])),
            BarrierDecision::BufferBarrier
        );
        // That barrier cleared the unknown state; the known access is now
        // tracked normally.
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 0, 10)], &[])),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 5, 6)])),
            BarrierDecision::BufferBarrier
        );

        // An unknown dispatch after known ones needs a barrier before it and
        // another before the next dispatch that touches a buffer.
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(2, 0, 10)])),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&unknown),
            BarrierDecision::BufferBarrier
        );
        assert_eq!(
            tracker.before_dispatch(&DispatchAccess::new()),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(9, 0, 1)])),
            BarrierDecision::BufferBarrier
        );
        // After those barriers, disjoint known accesses are free again.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(9, 100, 200)])),
            BarrierDecision::None
        );
    }

    #[test]
    fn unknown_range_overrides_known_ranges_in_the_same_dispatch() {
        let mut tracker = BarrierTracker::new();
        // A prior known write that does not overlap the known part of the
        // mixed dispatch below.
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(1, 0, 10)])),
            BarrierDecision::None
        );
        // One resolved read plus one range that failed to resolve: the
        // unresolved part forces a barrier before the dispatch.
        let mut mixed = access(&[range(1, 100, 110)], &[]);
        mixed.mark_unknown();
        assert_eq!(
            tracker.before_dispatch(&mixed),
            BarrierDecision::BufferBarrier
        );
        // The unknown dispatch's effects stay unbounded until a barrier
        // separates it from the next dispatch that touches a buffer.
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 100, 110)], &[])),
            BarrierDecision::BufferBarrier
        );
    }

    #[test]
    fn serial_mode_bypasses_barrier_tracking() {
        let write = access(&[], &[range(1, 0, 100)]);
        let read = access(&[range(1, 0, 100)], &[]);
        let mut unknown = DispatchAccess::new();
        unknown.mark_unknown();

        let mut serial = EncoderBarriers::new(DispatchMode::Serial);
        assert_eq!(serial.mode(), DispatchMode::Serial);
        assert_eq!(serial.before_dispatch(&write), BarrierDecision::None);
        assert_eq!(serial.before_dispatch(&read), BarrierDecision::None);
        assert_eq!(serial.before_dispatch(&write), BarrierDecision::None);
        assert_eq!(serial.before_dispatch(&unknown), BarrierDecision::None);

        let mut concurrent = EncoderBarriers::new(DispatchMode::Concurrent);
        assert_eq!(concurrent.mode(), DispatchMode::Concurrent);
        assert_eq!(concurrent.before_dispatch(&write), BarrierDecision::None);
        assert_eq!(
            concurrent.before_dispatch(&read),
            BarrierDecision::BufferBarrier
        );
        assert_eq!(
            concurrent.before_dispatch(&write),
            BarrierDecision::BufferBarrier
        );
    }

    #[test]
    fn dispatch_access_reports_when_it_touches_anything() {
        let mut access = DispatchAccess::new();
        assert!(!access.has_access());
        access.read(range(1, 5, 5));
        assert!(!access.has_access());
        access.write(range(1, 0, 1));
        assert!(access.has_access());
        let mut unknown = DispatchAccess::new();
        unknown.mark_unknown();
        assert!(unknown.has_access());
    }

    #[test]
    fn buffer_use_flags_cover_all_readable_writable_pairs() {
        assert_eq!(BufferUse::from_flags(true, true), BufferUse::ReadWrite);
        assert_eq!(BufferUse::from_flags(true, false), BufferUse::Read);
        assert_eq!(BufferUse::from_flags(false, true), BufferUse::Write);
        assert_eq!(BufferUse::from_flags(false, false), BufferUse::Dead);

        assert!(BufferUse::Read.reads() && !BufferUse::Read.writes());
        assert!(!BufferUse::Write.reads() && BufferUse::Write.writes());
        assert!(BufferUse::ReadWrite.reads() && BufferUse::ReadWrite.writes());
        assert!(!BufferUse::Dead.reads() && !BufferUse::Dead.writes());
    }

    #[test]
    fn add_slice_records_access_and_overflow_marks_unknown() {
        let mut known = DispatchAccess::new();
        known.add_slice(1, 0, 64, BufferUse::Dead);
        assert!(!known.has_access());

        known.add_slice(1, 128, 32, BufferUse::Read);
        assert!(known.reads.intersects(&range(1, 129, 160)));
        assert!(known.writes.is_empty());

        known.add_slice(2, 0, 16, BufferUse::Write);
        assert!(known.writes.intersects(&range(2, 0, 16)));
        assert!(!known.reads.intersects(&range(2, 0, 16)));

        known.add_slice(3, 8, 8, BufferUse::ReadWrite);
        assert!(known.reads.intersects(&range(3, 8, 16)));
        assert!(known.writes.intersects(&range(3, 8, 16)));

        // An empty slice touches no byte.
        let mut empty = DispatchAccess::new();
        empty.add_slice(1, 16, 0, BufferUse::ReadWrite);
        assert!(!empty.has_access());

        // A slice whose end overflows the address space marks the dispatch
        // unknown even when its other slices are known.
        let mut overflow = DispatchAccess::new();
        overflow.add_slice(1, 16, 8, BufferUse::Read);
        overflow.add_slice(2, usize::MAX, 1, BufferUse::Write);
        assert!(overflow.unknown);
        assert!(overflow.has_access());

        // And that unknown state forces the full-barrier fallback through the
        // tracker.
        let mut tracker = BarrierTracker::new();
        assert_eq!(
            tracker.before_dispatch(&access(&[], &[range(9, 0, 4)])),
            BarrierDecision::None
        );
        assert_eq!(
            tracker.before_dispatch(&overflow),
            BarrierDecision::BufferBarrier
        );
        assert_eq!(
            tracker.before_dispatch(&access(&[range(1, 0, 1)], &[])),
            BarrierDecision::BufferBarrier
        );
    }

    #[test]
    fn mode_resolution_defaults_to_serial_and_serial_overrides() {
        assert_eq!(DispatchMode::resolve(None, None), DispatchMode::Serial);
        for truthy in ["1", "true", "TRUE", " yes ", "on"] {
            assert_eq!(
                DispatchMode::resolve(Some(truthy), None),
                DispatchMode::Concurrent
            );
            assert_eq!(
                DispatchMode::resolve(Some("1"), Some(truthy)),
                DispatchMode::Serial
            );
        }
        for falsy in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("off"),
            Some("no"),
            Some("2"),
        ] {
            assert_eq!(DispatchMode::resolve(falsy, None), DispatchMode::Serial);
        }
        assert_eq!(
            DispatchMode::resolve(Some("1"), Some("0")),
            DispatchMode::Concurrent
        );
        assert!(!DispatchMode::Serial.is_concurrent());
        assert!(DispatchMode::Concurrent.is_concurrent());
    }
    #[test]
    fn graph_full_barriers_reads_truthy_values() {
        for truthy in ["1", "true", "TRUE", " yes ", "on"] {
            assert!(graph_full_barriers(Some(truthy)));
        }
        for falsy in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("off"),
            Some("no"),
            Some("full"),
        ] {
            assert!(!graph_full_barriers(falsy));
        }
    }

    #[test]
    fn plan_barriers_coalesces_independent_dispatches_and_tracks_hazards() {
        let independent: Vec<DispatchAccess> = (0..4)
            .map(|i| access(&[], &[range(10 + i, 0, 8)]))
            .collect();
        assert_eq!(
            plan_barriers(independent.iter()),
            vec![false, false, false, false]
        );

        // Write -> read the same range, then a disjoint write -> write: only
        // the conflicting commands wait.
        let accesses = vec![
            access(&[], &[range(1, 0, 64)]),
            access(&[range(1, 32, 64)], &[]),
            access(&[], &[range(2, 0, 64)]),
            access(&[], &[range(2, 32, 64)]),
        ];
        assert_eq!(
            plan_barriers(accesses.iter()),
            vec![false, true, false, true]
        );

        // Read -> read is independent; unknown access brackets the next
        // dispatch that touches a buffer.
        let mut unknown = DispatchAccess::new();
        unknown.mark_unknown();
        let accesses = vec![
            access(&[range(1, 0, 64)], &[]),
            access(&[range(1, 0, 64)], &[]),
            unknown,
            access(&[], &[range(9, 0, 4)]),
        ];
        assert_eq!(
            plan_barriers(accesses.iter()),
            vec![false, false, true, true]
        );
    }
}
