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
            let probe = ByteRange::new((next() % 3) as usize, next() % 1100, next() % 60).unwrap();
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
fn concurrent_setting_resolution_defaults_to_serial_and_serial_overrides() {
    assert_eq!(
        ConcurrentSetting::resolve(None, None),
        ConcurrentSetting::Off
    );
    for truthy in ["1", "true", "TRUE", " yes ", "on"] {
        assert_eq!(
            ConcurrentSetting::resolve(Some(truthy), None),
            ConcurrentSetting::Force
        );
        assert_eq!(
            ConcurrentSetting::resolve(Some("1"), Some(truthy)),
            ConcurrentSetting::Off
        );
        assert_eq!(
            ConcurrentSetting::resolve(Some("adaptive"), Some(truthy)),
            ConcurrentSetting::Off
        );
    }
    for adaptive in ["adaptive", "ADAPTIVE", " Adaptive "] {
        assert_eq!(
            ConcurrentSetting::resolve(Some(adaptive), None),
            ConcurrentSetting::Adaptive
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
        Some("adapt"),
    ] {
        assert_eq!(
            ConcurrentSetting::resolve(falsy, None),
            ConcurrentSetting::Off
        );
    }
    assert_eq!(
        ConcurrentSetting::resolve(Some("1"), Some("0")),
        ConcurrentSetting::Force
    );
    assert_eq!(
        ConcurrentSetting::resolve(Some("adaptive"), Some("0")),
        ConcurrentSetting::Adaptive
    );
    assert!(!DispatchMode::Serial.is_concurrent());
    assert!(DispatchMode::Concurrent.is_concurrent());
}

#[test]
fn graph_full_barriers_reads_truthy_values() {
    for truthy in ["1", "true", "TRUE", " yes ", "on"] {
        assert!(graph_full_barriers(Some(truthy)));
        assert!(graph_split_usage(Some(truthy)));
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
        assert!(!graph_split_usage(falsy));
    }
}

#[test]
fn graph_buffer_usage_aggregation_is_conservative() {
    let usage = aggregate_graph_buffer_usage([
        (1, BufferUse::Read),
        (1, BufferUse::Read),
        (2, BufferUse::Write),
        (3, BufferUse::ReadWrite),
        (4, BufferUse::Dead),
        (5, BufferUse::Dead),
        (5, BufferUse::Read),
        (2, BufferUse::Read),
    ]);
    assert_eq!(usage.get(&1), Some(&GraphBufferUse::ReadOnly));
    assert_eq!(usage.get(&2), Some(&GraphBufferUse::Written));
    assert_eq!(usage.get(&3), Some(&GraphBufferUse::Written));
    assert_eq!(usage.get(&4), Some(&GraphBufferUse::ReadOnly));
    assert_eq!(usage.get(&5), Some(&GraphBufferUse::ReadOnly));
    assert_eq!(usage.get(&6), None);
}

#[test]
fn primer_binding_plan_skips_unchanged_slot_bindings() {
    let primers = vec![
        vec![(1, 0), (2, 128)],
        vec![(1, 0), (2, 128)],
        vec![(1, 0), (3, 0), (4, 64)],
        vec![(1, 0), (3, 0)],
        vec![(1, 0), (3, 0), (4, 0)],
        vec![(1, 64), (3, 0), (4, 0)],
        vec![],
    ];
    let plan = primer_binding_plan(&primers);
    assert_eq!(
        plan,
        vec![
            vec![0, 1],
            vec![],
            vec![1, 2],
            vec![],
            vec![2],
            vec![0],
            vec![],
        ]
    );
    assert_eq!(primer_binding_plan(&[]), Vec::<Vec<usize>>::new());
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
    let accesses = [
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
    let accesses = [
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

fn record_window(
    policy: &mut AdaptiveConcurrency,
    independent: u32,
    threadgroups: u64,
    bytes: u64,
) -> Option<AdaptiveDecision> {
    let mut decision = None;
    for index in 0..ADAPTIVE_WINDOW {
        decision = policy.record(index >= independent, threadgroups, bytes);
    }
    decision
}

#[test]
fn adaptive_policy_starts_serial_and_enables_on_independent_windows() {
    let mut policy = AdaptiveConcurrency::new();
    assert_eq!(policy.preferred(), DispatchMode::Serial);
    for _ in 0..ADAPTIVE_WINDOW - 1 {
        assert_eq!(policy.record(false, 128, 1024), None);
    }
    assert_eq!(policy.preferred(), DispatchMode::Serial);
    let decision = policy.record(false, 128, 1024).expect("window closes");
    assert_eq!(decision.mode, DispatchMode::Concurrent);
    assert!(decision.changed);
    assert_eq!(decision.dispatches, ADAPTIVE_WINDOW);
    assert_eq!(decision.independent, ADAPTIVE_WINDOW);
    assert_eq!(decision.avg_threadgroups, 128);
    assert_eq!(decision.avg_bytes, 1024);
    assert!(!decision.large_grid);
    assert_eq!(policy.preferred(), DispatchMode::Concurrent);

    // An all-conflict window from a fresh policy never enables concurrent.
    let mut policy = AdaptiveConcurrency::new();
    let decision = record_window(&mut policy, 0, 64, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Serial);
    assert!(!decision.changed);
    assert_eq!(decision.independent, 0);

    // Exactly a quarter independent enables.
    let mut policy = AdaptiveConcurrency::new();
    let decision = record_window(&mut policy, 8, 32, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Concurrent);
    assert_eq!(decision.independent, 8);

    // 7/32 (21.9%) is in the hysteresis band: serial stays serial.
    let mut policy = AdaptiveConcurrency::new();
    let decision = record_window(&mut policy, 7, 32, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Serial);
}

#[test]
fn adaptive_policy_disables_only_when_barrier_heavy_with_hysteresis() {
    let mut policy = AdaptiveConcurrency::new();
    assert_eq!(
        record_window(&mut policy, ADAPTIVE_WINDOW, 16, 512)
            .unwrap()
            .mode,
        DispatchMode::Concurrent
    );

    // 3/32 independent (< 1/8) switches back to serial.
    let decision = record_window(&mut policy, 3, 16, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Serial);
    assert!(decision.changed);
    assert_eq!(decision.independent, 3);

    // Re-enable; 4/32 (exactly 1/8) stays concurrent in the hysteresis
    // band.
    assert_eq!(
        record_window(&mut policy, ADAPTIVE_WINDOW, 16, 512)
            .unwrap()
            .mode,
        DispatchMode::Concurrent
    );
    let decision = record_window(&mut policy, 4, 16, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Concurrent);
    assert!(!decision.changed);

    // 4/32 independent from serial stays serial (below the enable
    // threshold).
    let mut policy = AdaptiveConcurrency::new();
    let decision = record_window(&mut policy, 4, 16, 512).unwrap();
    assert_eq!(decision.mode, DispatchMode::Serial);
    assert!(!decision.changed);
}

#[test]
fn adaptive_policy_biases_large_grid_windows_to_serial_with_cooldown() {
    // At the threshold the normal rules apply and concurrent is enabled.
    let mut policy = AdaptiveConcurrency::new();
    let decision = record_window(
        &mut policy,
        ADAPTIVE_WINDOW,
        ADAPTIVE_LARGE_GRID_THREADGROUPS,
        4096,
    )
    .unwrap();
    assert_eq!(decision.mode, DispatchMode::Concurrent);
    assert!(!decision.large_grid);

    // One threadgroup above the threshold forces serial even with every
    // dispatch independent.
    let decision = record_window(
        &mut policy,
        ADAPTIVE_WINDOW,
        ADAPTIVE_LARGE_GRID_THREADGROUPS + 1,
        4096,
    )
    .unwrap();
    assert_eq!(decision.mode, DispatchMode::Serial);
    assert!(decision.changed);
    assert!(decision.large_grid);
    assert_eq!(decision.avg_bytes, 4096);

    // Cooldown holds serial for the configured number of low-grid
    // windows, even when every dispatch is independent.
    for remaining in 0..ADAPTIVE_LARGE_GRID_COOLDOWN_WINDOWS {
        let decision = record_window(&mut policy, ADAPTIVE_WINDOW, 64, 4096).unwrap();
        assert_eq!(decision.mode, DispatchMode::Serial, "window {remaining}");
        assert!(!decision.changed);
        assert!(!decision.large_grid);
    }

    // The next low-grid independent window is allowed to enable again.
    let decision = record_window(&mut policy, ADAPTIVE_WINDOW, 64, 4096).unwrap();
    assert_eq!(decision.mode, DispatchMode::Concurrent);
    assert!(decision.changed);
}

#[test]
fn track_reports_hazards_on_a_serial_encoder() {
    let mut serial = EncoderBarriers::new(DispatchMode::Serial);
    assert_eq!(
        serial.track(&access(&[], &[range(1, 0, 10)])),
        BarrierDecision::None
    );
    assert_eq!(
        serial.track(&access(&[range(1, 5, 6)], &[])),
        BarrierDecision::BufferBarrier
    );
    assert_eq!(
        serial.before_dispatch(&access(&[range(1, 5, 6)], &[])),
        BarrierDecision::None
    );

    let mut concurrent = EncoderBarriers::new(DispatchMode::Concurrent);
    assert_eq!(
        concurrent.track(&access(&[], &[range(1, 0, 10)])),
        BarrierDecision::None
    );
    assert_eq!(
        concurrent.track(&access(&[range(1, 5, 6)], &[])),
        BarrierDecision::BufferBarrier
    );
}
