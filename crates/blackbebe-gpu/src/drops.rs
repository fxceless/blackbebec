//! Why a draw, a dispatch or an indirect execution was not run on the host,
//! counted in every build.
//!
//! The frame line has two numbers for what was not run: "dropped N without
//! a host pipeline" (every direct draw or dispatch not run, whatever the
//! cause) and "N indirect" (every indirect execution not run). Which cause
//! was only written down by the `diagnostics` build, so a play session's
//! log could not tell a pipeline still being made from a table that found
//! no slots. Here each place that gives a draw up notes its cause, and a
//! line of its own goes out with the frame line when there was any.
//!
//! The causes are events at the places that return early; one draw has one
//! of them. What the frame line counts beyond their sum was given up for
//! something else (a binding that failed further on).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Why something was not run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    /// Its pipeline was still being made when the frame's wait for
    /// pipelines ran out.
    Making,
    /// Its pipeline has no host pipeline: a shader of it does not
    /// translate, or the host refused the pipeline.
    Refused,
    /// A descriptor table it needs made afresh found no free dynamic slots,
    /// also after the lists in flight had given theirs back.
    TableSlots,
    /// It reads title memory by address and no view heap is set to hold
    /// the views.
    MemoryViews,
    /// A stage of the ray-tracing structure builder while the builder is
    /// off.
    BuilderOff,
    /// Indirect: the pipeline is not of the argument's kind (or the
    /// topology is one the host cannot draw indirectly).
    Kind,
    /// Indirect: the arguments or the count are not in a title buffer.
    Arguments,
    /// Indirect: no host signature for this kind and stride.
    Signature,
    /// Indirect: mesh draws are switched off.
    MeshOff,
    /// Indirect: the arguments could not be clamped into a scratch buffer.
    Clamp,
}

const CAUSES: usize = 10;

/// What each cause is called in the line.
const NAMES: [(Cause, &str); CAUSES] = [
    (Cause::Making, "pipeline still being made"),
    (Cause::Refused, "no host pipeline (shader not translated or pipeline refused)"),
    (Cause::TableSlots, "no free slots for a descriptor table"),
    (Cause::MemoryViews, "no view heap for title memory by address"),
    (Cause::BuilderOff, "structure builder off"),
    (Cause::Kind, "indirect: pipeline of another kind"),
    (Cause::Arguments, "indirect: arguments outside title buffers"),
    (Cause::Signature, "indirect: no host signature"),
    (Cause::MeshOff, "indirect: mesh draws switched off"),
    (Cause::Clamp, "indirect: arguments not clamped"),
];

/// The counts since the last line.
struct Counters {
    causes: [AtomicU64; CAUSES],
    /// Runs of dynamic slots asked for (a table made afresh, or the one
    /// slot of a root view), the slots in them, the runs refused, and the
    /// longest run asked for. A draw refused its run asks once more after
    /// the lists in flight have landed: a table given up is two refusals,
    /// one that found its slots then is one.
    tables: [AtomicU64; 4],
}

impl Counters {
    const fn new() -> Self {
        Self { causes: [const { AtomicU64::new(0) }; CAUSES], tables: [const { AtomicU64::new(0) }; 4] }
    }

    fn note(&self, cause: Cause) {
        self.causes[cause as usize].fetch_add(1, Relaxed);
    }

    fn table_asked(&self, n: u32, found: bool) {
        self.tables[0].fetch_add(1, Relaxed);
        self.tables[1].fetch_add(u64::from(n), Relaxed);
        if !found {
            self.tables[2].fetch_add(1, Relaxed);
        }
        self.tables[3].fetch_max(u64::from(n), Relaxed);
    }

    /// What was counted, and counting starts anew.
    fn take(&self) -> ([u64; CAUSES], [u64; 4]) {
        (
            std::array::from_fn(|i| self.causes[i].swap(0, Relaxed)),
            std::array::from_fn(|i| self.tables[i].swap(0, Relaxed)),
        )
    }
}

static ALL: Counters = Counters::new();

/// One draw, dispatch or indirect execution given up for `cause`.
pub(crate) fn note(cause: Cause) {
    ALL.note(cause);
}

/// One draw, dispatch or indirect execution was given up: if title pipeline
/// `pipeline` has no host pipeline now, that is noted as its cause (a
/// pipeline left out on purpose has its own count in the frame line).
pub(crate) fn note_pipeline(pipeline: crate::object::This) {
    if let Some(cause) = crate::pipeline::absent(pipeline) {
        note(cause);
    }
}

/// A run of `n` dynamic slots was asked of a view heap; `found`: it got them.
pub(crate) fn table_asked(n: u32, found: bool) {
    ALL.table_asked(n, found);
}

/// The line for what was noted over `frames` frames; `None` if nothing was
/// given up and no run of slots was refused.
fn line(counts: [u64; CAUSES], tables: [u64; 4], frames: f64) -> Option<String> {
    if counts.iter().all(|&c| c == 0) && tables[2] == 0 {
        return None;
    }
    let frames = frames.max(1.0);
    let mut causes = String::new();
    for (cause, name) in NAMES {
        let n = counts[cause as usize];
        if n != 0 {
            if !causes.is_empty() {
                causes.push_str(", ");
            }
            causes.push_str(&format!("{:.2} {name}", n as f64 / frames));
        }
    }
    if causes.is_empty() {
        causes.push_str("none noted");
    }
    Some(format!(
        "draws, dispatches and indirect executions not run, by cause, per frame: {causes}; \
         runs of dynamic descriptor slots per frame: {:.0} asked for taking {:.0} slots, \
         {:.2} refused, the longest {} slots",
        tables[0] as f64 / frames,
        tables[1] as f64 / frames,
        tables[2] as f64 / frames,
        tables[3],
    ))
}

/// Writes the line for the last `frames` frames, if there is anything to
/// say, and starts counting anew.
pub(crate) fn log(frames: f64) {
    let (counts, tables) = ALL.take();
    #[cfg(windows)]
    let waited = crate::descriptor::host::TABLE_WAITED_US.swap(0, Relaxed);
    #[cfg(not(windows))]
    let waited = 0u64;
    #[cfg(windows)]
    {
        use crate::descriptor::host::{FRESH_CENSUS, TABLE_SHARE_STATS};
        let f = frames.max(1.0);
        let c: Vec<f64> = FRESH_CENSUS.iter().map(|c| c.swap(0, Relaxed) as f64 / f).collect();
        let s: Vec<f64> = TABLE_SHARE_STATS.iter().map(|c| c.swap(0, Relaxed) as f64 / f).collect();
        if c[0] + c[2] + s[0] > 0.0 {
            tracing::info!(
                "descriptor tables made afresh per frame: {:.0} with a constant buffer ({:.0} slots), {:.0} without ({:.0} slots), \
                 {:.0} of these shared with the frame's other lists ({:.0} slots), {:.0} of more than 128 slots ({:.0} slots); \
                 shared tables taken by another list {:.0} ({:.0} slots not asked for), {:.1} found made from something else (BLACKBEBE_TABLE_SHARE)",
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], s[0], s[1], s[2]
            );
        }
    }
    if let Some(line) = line(counts, tables, frames) {
        tracing::info!(
            "{line}; {:.2} ms per frame waited for slots given back (BLACKBEBE_TABLE_WAIT)",
            waited as f64 / 1000.0 / frames.max(1.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(of: &[(Cause, u64)]) -> [u64; CAUSES] {
        let mut counts = [0; CAUSES];
        for &(cause, n) in of {
            counts[cause as usize] = n;
        }
        counts
    }

    /// Every cause has its name at its own place in the table the line is
    /// written from (a cause added without one would be counted under
    /// another's name).
    #[test]
    fn every_cause_is_named_at_its_place() {
        for (i, (cause, name)) in NAMES.iter().enumerate() {
            assert_eq!(*cause as usize, i, "{name}");
            assert!(!name.is_empty());
        }
    }

    /// A stretch in which everything ran and every table found its slots
    /// writes no line.
    #[test]
    fn nothing_given_up_writes_no_line() {
        assert_eq!(line([0; CAUSES], [900, 14_000, 0, 152], 30.0), None);
    }

    /// Counts are per frame, by cause, and only the causes met are named.
    #[test]
    fn causes_are_given_per_frame() {
        let text = line(
            counts(&[(Cause::TableSlots, 60), (Cause::Making, 15)]),
            [3_000, 96_000, 60, 152],
            30.0,
        )
        .unwrap();
        assert!(text.contains("0.50 pipeline still being made, 2.00 no free slots for a descriptor table;"), "{text}");
        assert!(text.contains("100 asked for taking 3200 slots, 2.00 refused, the longest 152 slots"), "{text}");
        assert!(!text.contains("indirect:"), "{text}");
    }

    /// A refused run of slots is told of even when the draw then found
    /// them after the lists in flight gave theirs back.
    #[test]
    fn a_refused_run_alone_writes_the_line() {
        let text = line([0; CAUSES], [10, 400, 1, 79], 1.0).unwrap();
        assert!(text.contains("by cause, per frame: none noted;"), "{text}");
        assert!(text.contains("1.00 refused, the longest 79 slots"), "{text}");
    }

    /// What is noted is taken by the next line and not by the one after.
    #[test]
    fn noting_and_taking() {
        let all = Counters::new();
        all.note(Cause::Clamp);
        all.note(Cause::Clamp);
        all.table_asked(11, false);
        all.table_asked(152, true);
        let (causes, tables) = all.take();
        assert_eq!(causes, counts(&[(Cause::Clamp, 2)]));
        assert_eq!(tables, [2, 163, 1, 152]);
        assert_eq!(all.take(), ([0; CAUSES], [0; 4]));
    }
}
