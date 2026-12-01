//! What the card's time goes to, by kind of list and by pipeline, in every
//! run (`BLACKBEBE_CARD_METER=0`: not).
//!
//! The frame line says how long the card had work of ours, not which work.
//! Every drive of 2026-11-30 shows the same thing and no line names it: at
//! near-equal draws the card takes 38 ms a frame with 7.95 GB of its memory
//! in use and 88 to 165 ms with 8.95 GB (run mem7), and one start of the
//! same build took 147 ms a frame standing where another took 50 (probe8,
//! probe9). The documents name a cause that fits (NVIDIA, Nsight Systems
//! guide: "A demoted allocation can stay in system memory, and the GPU then
//! accesses it there"; measured on this card: 134 million scattered loads
//! take 26.6 ms from the card's memory and 685 ms over the bus), but a cause
//! is measured before it is named: which passes take the time when it is
//! slow, and are they the same ones that take it when it is fast?
//!
//! Brought back from this fork's own history (a253706, a20809d: the card
//! meter of 2026-11-25, lost in the rebase on Blackbebe-NVIDIA), in a smaller
//! form. A timed stretch is a pair of timestamps the card writes when it
//! gets there, resolved into one read-back buffer by the list itself and
//! read a second later:
//! - around each list of ours that brings copies in the card's memory up
//!   to date (`Host::card_before`) and each that compares what shaders
//!   wrote;
//! - around every other host list (the title's own);
//! - inside those, from where a pipeline is bound to where the next one
//!   is: that pipeline's time, with what the layer records around its
//!   draws.
//!
//! One frame in [`every`] is timed whole (a frame binds some 3,000 to
//! 10,000 pipelines), the others not at all. A table every ten seconds, per
//! timed frame, with the card's memory as the system counts it at that
//! moment: a drive then holds tables from when the card was fast and from
//! when it was slow.
//!
//! What a pair costs: two timestamp queries and a resolve of sixteen bytes
//! in the list. They wait for nothing and change no command of the
//! title's.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// What a timed stretch is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Ours: changed bytes go up to copies in the card's memory and their
    /// pieces are hashed again.
    Sync,
    /// Ours: the compare of the pieces a submission's shaders may have
    /// written.
    Check,
    /// Every other host list: the title's own, and what we record in them.
    Lists,
    /// Inside one of those: from where a pipeline is bound to where the next
    /// one is, or the list ends.
    Pipeline,
}

/// Pairs of timestamps in the ring.
const PAIRS: u32 = 131_072;
/// A pair is read this long after it was recorded: every flight of that
/// time has landed by then.
const AFTER: Duration = Duration::from_millis(1000);
/// A table this often.
const TABLE: Duration = Duration::from_secs(10);

/// A pair being recorded: its place in the ring, or none.
#[derive(Clone, Copy)]
pub(crate) struct Span(u32);

impl Span {
    pub(crate) const NONE: Span = Span(u32::MAX);
    /// For keeping in an atomic.
    pub(crate) fn raw(self) -> u32 {
        self.0
    }
    pub(crate) fn from_raw(raw: u32) -> Span {
        Span(raw)
    }
}

struct Meter {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer's bytes, mapped for good.
    mapped: usize,
    /// Ticks a second of the queue's clock.
    frequency: u64,
    next: u32,
    /// Pairs recorded and not read yet: place, kind, when recorded.
    pending: VecDeque<(u32, Kind, Instant)>,
    /// The pipeline of a pair, by place, until the pair is read.
    names: HashMap<u32, String>,
    /// What each place held when it was last read: a place the card has not
    /// written since (its list never ran) still holds that, and is not
    /// counted again.
    seen: Vec<(u64, u64)>,
    /// Since the last table: stretches and microseconds of the three kinds
    /// of list, and by pipeline the times it was bound and the microseconds
    /// until the next one was.
    kinds: [(u64, u64); 3],
    by_pipeline: HashMap<String, (u64, u64)>,
    /// The timed frame last seen, and how many since the last table.
    frame: u64,
    frames: u64,
    /// Stretches not timed since the last table because the ring was full.
    full: u64,
    table: Instant,
}

// SAFETY: host objects (free-threaded) and a mapping only read, behind a lock.
unsafe impl Send for Meter {}

static METER: Mutex<Option<Option<Meter>>> = Mutex::new(None);

/// Whether the card's time is measured (on by default; `BLACKBEBE_CARD_METER=0`: not).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLACKBEBE_CARD_METER").is_none_or(|v| v != "0"))
}

/// One frame in so many is timed (`BLACKBEBE_CARD_METER_EVERY`, 1 to 64; 4).
fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("BLACKBEBE_CARD_METER_EVERY").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(4, |n| n.clamp(1, 64)))
}

fn make() -> Option<Meter> {
    let host = crate::host::host()?;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(PAIRS) * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    unsafe {
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 }, &mut heap)
            .ok()?;
        host.device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        let frequency = host.queue().GetTimestampFrequency().unwrap_or(0);
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        tracing::info!(
            "the card's time is measured by kind of list and by pipeline, one frame in {} (BLACKBEBE_CARD_METER=0: not; BLACKBEBE_CARD_METER_EVERY=<n>)",
            every()
        );
        Some(Meter {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
            next: 0,
            pending: VecDeque::new(),
            names: HashMap::new(),
            seen: vec![(0, 0); PAIRS as usize],
            kinds: [(0, 0); 3],
            by_pipeline: HashMap::new(),
            frame: u64::MAX,
            frames: 0,
            full: 0,
            table: Instant::now(),
        })
    }
}

/// Microseconds between two timestamps of a clock of `frequency` ticks a
/// second; 0 if the second is not after the first (a pair the card has not
/// written, or a list that never ran).
fn micros(begin: u64, end: u64, frequency: u64) -> u64 {
    if end <= begin || begin == 0 || frequency == 0 {
        return 0;
    }
    ((end - begin) as u128 * 1_000_000 / frequency as u128).min(10_000_000) as u64
}

/// The pairs recorded long enough ago are read and added up.
fn read(m: &mut Meter) {
    let now = Instant::now();
    while let Some(&(pair, kind, at)) = m.pending.front() {
        if now.duration_since(at) < AFTER {
            break;
        }
        m.pending.pop_front();
        // SAFETY: the pair's sixteen bytes of the mapped read-back buffer;
        // the card wrote them long ago or never.
        let (begin, end) = unsafe {
            let p = (m.mapped as *const u64).add(pair as usize * 2);
            (p.read_volatile(), p.add(1).read_volatile())
        };
        let name = m.names.remove(&pair);
        if std::mem::replace(&mut m.seen[pair as usize], (begin, end)) == (begin, end) {
            continue;
        }
        let us = micros(begin, end, m.frequency);
        match kind {
            Kind::Sync | Kind::Check | Kind::Lists => {
                let sum = &mut m.kinds[kind as usize];
                sum.0 += 1;
                sum.1 += us;
            }
            Kind::Pipeline => {
                if let Some(name) = name {
                    let e = m.by_pipeline.entry(name).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += us;
                }
            }
        }
    }
}

/// A stretch of `kind` begins here on `list`: the first timestamp of a
/// pair, in a frame that is timed.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, kind: Kind) -> Span {
    if !on() {
        return Span::NONE;
    }
    let frame = crate::frame::current();
    if !frame.is_multiple_of(every()) {
        return Span::NONE;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.get_or_insert_with(make) else {
        return Span::NONE;
    };
    if m.frame != frame {
        m.frame = frame;
        m.frames += 1;
        // (Once a timed frame: what the last ones left.)
        read(m);
    }
    // The ring must not come round to pairs that were not read yet.
    if m.pending.len() as u32 >= PAIRS - 64 {
        m.full += 1;
        return Span::NONE;
    }
    let pair = m.next;
    m.next = (m.next + 1) % PAIRS;
    m.pending.push_back((pair, kind, Instant::now()));
    // SAFETY: an open list and our query heap.
    unsafe { list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

/// The stretch ends here: the pair's second timestamp, and both go to the
/// read-back buffer when the card has run the list.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, span: Span) {
    if span.0 == u32::MAX {
        return;
    }
    let meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_ref() else {
        return;
    };
    // SAFETY: an open list, our heap and our read-back buffer, the pair's
    // own sixteen bytes of it.
    unsafe {
        list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
        list.ResolveQueryData(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2, 2, &m.back, u64::from(span.0) * 16);
    }
}

/// The pipeline `name` is bound on `list` here: the first timestamp of a
/// pair that [`end`] closes where the next pipeline is bound or the list
/// ends.
pub(crate) fn begin_named(list: &ID3D12GraphicsCommandList, name: &str) -> Span {
    let span = begin(list, Kind::Pipeline);
    if span.0 != u32::MAX {
        let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(m)) = meter.as_mut() {
            m.names.insert(span.0, name.to_owned());
        }
    }
    span
}

/// With the frame line: every ten seconds the tables of the timed frames
/// since the last ones. `memory`: the card's own memory as the system
/// counts it now (budget, in use) and the PC's shared with it in use, in
/// bytes.
pub(crate) fn line(memory: Option<[u64; 3]>) {
    if !on() {
        return;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_mut() else {
        return;
    };
    if m.table.elapsed() < TABLE {
        return;
    }
    read(m);
    m.table = Instant::now();
    let frames = std::mem::take(&mut m.frames);
    let kinds = std::mem::take(&mut m.kinds);
    let mut table: Vec<(String, (u64, u64))> = m.by_pipeline.drain().collect();
    let full = std::mem::take(&mut m.full);
    drop(meter);
    if frames == 0 {
        return;
    }
    let f = frames as f64;
    let ms = |us: u64| us as f64 / 1e3 / f;
    table.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
    let all: u64 = table.iter().map(|&(_, (_, us))| us).sum();
    let bindings: u64 = table.iter().map(|&(_, (n, _))| n).sum();
    let memory = memory.map_or(String::new(), |[budget, used, shared]| {
        format!("; the card's memory now: {} MB in use of a budget of {} MB, {} MB of the PC's shared with it", used >> 20, budget >> 20, shared >> 20)
    });
    tracing::info!(
        "card time per frame over {frames} timed frames (one in {}): our lists that bring copies up to date {:.1} ms in {:.1} lists, our compares {:.1} ms in {:.1} \
         lists, the other lists {:.1} ms in {:.1} lists; inside those by pipeline {:.1} ms in {:.0} bindings of {} pipelines, the largest follow{}{memory}",
        every(),
        ms(kinds[0].1),
        kinds[0].0 as f64 / f,
        ms(kinds[1].1),
        kinds[1].0 as f64 / f,
        ms(kinds[2].1),
        kinds[2].0 as f64 / f,
        ms(all),
        bindings as f64 / f,
        table.len(),
        if full > 0 { format!(" ({full} stretches not timed: the ring was full)") } else { String::new() },
    );
    for (name, (n, us)) in table.into_iter().take(40) {
        tracing::info!("  pipeline {:6.2} ms a frame in {:6.1} bindings ({:7.1} us each): {name}", ms(us), n as f64 / f, us as f64 / n.max(1) as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pairs_length_is_in_microseconds_of_the_queues_clock() {
        assert_eq!(micros(1_000, 11_000, 10_000_000), 1_000);
        assert_eq!(micros(1, 25_000_001, 25_000_000), 1_000_000);
        // Not written, or the wrong way round: nothing.
        assert_eq!(micros(5, 5, 1_000), 0);
        assert_eq!(micros(9, 5, 1_000), 0);
        assert_eq!(micros(0, 5, 1_000), 0);
        assert_eq!(micros(1, 2, 0), 0);
        // A stale second stamp from the ring's last round cannot add hours.
        assert_eq!(micros(1, u64::MAX, 1), 10_000_000);
    }
}
