//! Half-open byte intervals and merged per-buffer interval sets.

use std::collections::BTreeMap;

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
