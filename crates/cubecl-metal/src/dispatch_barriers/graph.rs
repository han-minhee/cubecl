//! Indirect command buffer barrier planning and graph buffer usage helpers.

use std::collections::BTreeMap;

use super::{BarrierDecision, BarrierTracker, BufferId, BufferUse, DispatchAccess};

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

/// How a captured graph as a whole accesses a resident buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphBufferUse {
    /// Every dispatch only reads the buffer (or never touches it).
    ReadOnly,
    /// At least one dispatch writes the buffer.
    Written,
}

/// Aggregate the access each buffer receives across a graph's dispatches.
///
/// Any [`BufferUse::Write`] or [`BufferUse::ReadWrite`] marks the buffer
/// [`GraphBufferUse::Written`]; dead, read-only and read uses keep it
/// [`GraphBufferUse::ReadOnly`]. Buffers absent from the result (such as the
/// graph's metadata buffer) should be treated as read-only by callers.
pub fn aggregate_graph_buffer_usage(
    accesses: impl IntoIterator<Item = (BufferId, BufferUse)>,
) -> BTreeMap<BufferId, GraphBufferUse> {
    let mut usage = BTreeMap::new();
    for (buffer, access) in accesses {
        let entry = usage.entry(buffer).or_insert(GraphBufferUse::ReadOnly);
        if access.writes() {
            *entry = GraphBufferUse::Written;
        }
    }
    usage
}

/// For a sequence of priming dispatches, return the slot indices whose
/// `(buffer, offset)` binding differs from the encoder's current binding at
/// that slot and therefore must be re-issued with `setBuffer`.
///
/// `primers` lists each priming dispatch's per-slot `(buffer id, byte offset)`
/// bindings. The encoder retains bindings across pipeline changes, so a
/// repeated binding at the same slot can be skipped; slots a primer does not
/// list keep their previous state.
pub fn primer_binding_plan(primers: &[Vec<(BufferId, usize)>]) -> Vec<Vec<usize>> {
    let mut bound: Vec<Option<(BufferId, usize)>> = Vec::new();
    primers
        .iter()
        .map(|slots| {
            let mut changes = Vec::new();
            for (slot, &binding) in slots.iter().enumerate() {
                if bound.get(slot) == Some(&Some(binding)) {
                    continue;
                }
                if slot >= bound.len() {
                    bound.resize(slot + 1, None);
                }
                bound[slot] = Some(binding);
                changes.push(slot);
            }
            changes
        })
        .collect()
}
