//! Windows of title memory in the card's memory, tile by tile.
//!
//! A window outside buffers (`shadow.rs` `loose`) is 4 MiB of title memory
//! that draws take vertices, indices and constants from. Its copy was a
//! committed buffer of its whole size: in the card's memory while the room
//! kept for windows lasted (1,011 MB), in the PC's memory after that, where
//! every read of a shader crosses the bus. Measured in the world
//! (probe7, 2026-11-30): 718 to 734 windows of 3,020 to 3,100 MB, 499 to 515
//! of them (2,104 to 2,184 MB) in the PC's memory, and of all their bytes
//! 1,138 to 1,162 MB that an ask can reach at all: the title maps this
//! memory one 64 KiB page at a time, and most of a window's cell is not
//! mapped or lies below every ask.
//!
//! mapped to a heap at a 64KB tile granularity with UpdateTileMappings";
//! D3D12_TILED_RESOURCES_TIER_2: "Reading from NULL-mapped tiles treat that
//! sampled value as zero. Writes to NULL-mapped tiles are discarded."
//! NVIDIA, "Advanced API Performance: Memory and Resources": accesses "from
//!
//! So a window's card side is a reserved buffer of the window's size: the
//! same key, the same address arithmetic, no memory. A 64 KiB tile of it is
//! given a tile of a heap in the card's memory when a send first brings it
//! bytes that are not zero, and gives it back when a send brings the whole
//! tile as zeros (the title unmapped the page: a refresh reads memory that
//! is not there as zeros). A tile without memory reads zeros, which is what
//! the committed buffer held there. Nothing else changes: the CPU's side,
//! the refreshes, the dirty lists, the sends.
//!
//! Proven on this PC's card with no title (`crate::sparse_probe`, with the
//! validation layer on): tier 4; a reserved buffer costs none of the card's
//! memory; tiles hold what is copied into them and tiles without memory
//! read zeros; a draw takes its vertex buffer, index buffer and root
//! constant buffer from a given tile (Direct3D 11's ban on that does not
//! hold here); one mapping call for a window's 64 tiles takes 0.15 ms.
//!
//! The order on the queue: the mapping calls are made by
//! `Host::card_before`, on the queue, right before the list that copies the
//! sends is executed there; every earlier submission's lists are ahead of
//! them, every later one's behind.
//!
//! What shaders may write must have memory (a store into a tile without
//! memory is dropped): the tiles of every range declared as written
//! (`Shadow::gpu_writes`, whether or not the writes are brought back to
//! title memory) are given before the submission that declared them runs,
//! and are never taken back. The first proof run (probe8, 2026-11-30) did
//! not know of the declarations that stay on the card
//! (`BLACKBEBE_WC_NO_BACK`): stores into windows were lost, the programs that
//! find memory by address touched three times as many pages that had no
//! copy (473 a frame against 153), and the card took 114 to 200 ms a frame
//! against 30 to 50.
//!
//! The CPU's side. A window made this way has one, as every copy in the
//! card's memory has (`shadow::Card::staging`): refreshes wrote title
//! memory into it and the send took the bytes out of it again, into the
//! submission's own memory. The second proof run (probe9) showed what that
//! costs with every window on the card: CPU's sides in the working set
//! 2.82 to 3.05 GB against 1.61 GB, which the giving back (30 MB a second
//! the PC's way in one sentence: the default heap is "typically populated
//! through resources in upload heaps"; nothing there keeps the bytes a
//! third time. So a refresh of such a window only notes the range
//! (`Shadow::copy`), and the step here reads title memory for the ranges
//! of this submission into memory used again by the next ([`Sources`]);
//! the send takes them from there. The CPU's side is written only once
//! shader writes of the window are merged (`Shadow::twin_kept_from_here`
//! fills it whole then). `BLACKBEBE_WINDOWS_DIRECT=0`: refreshes write the
//! CPU's side, as in probe9.
//!
//! `BLACKBEBE_WINDOWS_SPARSE=0`: windows as before.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::shadow::Shadow;

/// The card's tile.
pub(crate) const TILE: usize = 64 << 10;

fn heap_tiles() -> u32 {
    static TILES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TILES.get_or_init(|| {
        let mb = std::env::var("BLACKBEBE_SPARSE_HEAP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(16)
            .clamp(8, 64);
        let mb = (mb.div_ceil(4) * 4).min(64);
        mb * 16
    })
}

fn sweep_unmapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLACKBEBE_SPARSE_SWEEP_UNMAPPED").is_some_and(|v| v == "1"))
}

/// Now, or since the start: windows made this way that are alive; the bytes
/// of the tiles they hold; tiles given so far; tiles taken back so far;
/// mapping calls; their microseconds; the bytes of the pool's heaps; tiles
/// that could not be had (their bytes wait for the next submission); the
/// bytes of the windows alive; the tiles of the windows alive that shaders
pub(crate) static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

pub(crate) fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLACKBEBE_SPARSE_COMPACT").is_some_and(|v| v != "0"))
}

const COMPACT_BATCH: usize = 64;
const COMPACT_VICTIM_MAX: u32 = 256;

/// Since the last line: bytes of title memory read for the sends of windows
/// whose CPU's side is not written, their ranges, and the microseconds.
static READ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether a refresh of a window made tile by tile leaves its CPU's side
/// alone and the send reads title memory (on by default;
/// `BLACKBEBE_WINDOWS_DIRECT=0`: the CPU's side is written, as before). Only
/// with the submissions' own sends, which take the bytes when the
/// submission is prepared.
pub(crate) fn direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLACKBEBE_WINDOWS_DIRECT").is_none_or(|v| v != "0") && crate::host::sends_own())
}

/// What [`step`] read of title memory for a submission's sends, until the
/// sends are taken (`host::send::take`).
pub(crate) struct Sources {
    /// Per entry of the dirty list as [`step`] left it: `None`, the bytes
    /// are the copy's CPU side's; or per range the address they are at.
    of: Vec<Option<Vec<usize>>>,
    /// The ranges as read, one after the other; and the tiles made up of
    /// zeros and pieces of them. (Kept so that the addresses stay good.)
    read: Vec<u8>,
    images: Vec<u8>,
}

/// The memory of [`Sources`] that have been taken, for the next.
static SPARE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

impl Sources {
    fn new() -> Sources {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut take = || {
            let mut bytes = spare.pop().unwrap_or_default();
            bytes.clear();
            bytes
        };
        Sources { of: Vec::new(), read: take(), images: take() }
    }

    /// The addresses of the bytes of entry `entry`'s ranges, if they are
    /// not its copy's CPU side's.
    pub(crate) fn of(&self, entry: usize) -> Option<&[usize]> {
        self.of.get(entry)?.as_deref()
    }

    /// The sends are not taken into memory of the submission's own after
    /// all (none could be had): the card will copy out of the CPU's sides,
    /// which get the bytes now.
    pub(crate) fn into_cpu_sides(&self, dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
        for (entry, (shadow, ranges)) in dirty.iter().enumerate() {
            let Some(from) = self.of(entry) else {
                continue;
            };
            let data = shadow.card_data().cast_mut();
            for (&(a, b), &at) in ranges.iter().zip(from) {
                // SAFETY: `at` holds the range's bytes ([`step`]); the CPU's
                // side holds the buffer's, and nothing else writes it now.
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, data.add(a), b - a) };
            }
        }
    }
}

impl Drop for Sources {
    fn drop(&mut self) {
        /// Kept for the next submission at most (a world frame's sends of
        /// windows are some tens of MB).
        const MOST: usize = 256 << 20;
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for bytes in [std::mem::take(&mut self.read), std::mem::take(&mut self.images)] {
            if bytes.capacity() > 0 && bytes.capacity() <= MOST && spare.len() < 8 {
                spare.push(bytes);
            }
        }
    }
}

/// Whether windows are made this way: the switch, and a card that reads
/// zeros from tiles without memory (tiled resources tier 2 or more).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("BLACKBEBE_WINDOWS_SPARSE").is_some_and(|v| v == "0") {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a struct of its own size.
        let asked = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
        let tier = options.TiledResourcesTier.0;
        let on = asked.is_ok() && tier >= 2;
        tracing::info!(tier, on, "windows of title memory take the card's memory tile by tile (BLACKBEBE_WINDOWS_SPARSE=0: whole, as before)");
        on
    })
}

/// One heap of the pool: which of its tiles are taken.
struct Heap {
    heap: ID3D12Heap,
    taken: Vec<u64>,
    count: u32,
}

// SAFETY: a heap of the device, named only in queue and device calls, which
// any thread may make; the rest is plain numbers behind `POOL`'s lock.
unsafe impl Send for Heap {}

/// The pool's heaps by place; a place is empty after its heap went back to
/// the card.
static POOL: Mutex<Vec<Option<Heap>>> = Mutex::new(Vec::new());
static RESTING_TILES: Mutex<VecDeque<(u64, u32, u32)>> = Mutex::new(VecDeque::new());
static ALIVE: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
static COMPACT_SCRATCH: Mutex<Option<ID3D12Resource>> = Mutex::new(None);
static COMPACT_TICK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn register(shadow: &Arc<Shadow>) {
    let mut alive = ALIVE.lock().unwrap_or_else(|e| e.into_inner());
    if alive.len() >= 2048 {
        alive.retain(|w| w.strong_count() > 0);
    }
    alive.push(Arc::downgrade(shadow));
}

fn reclaim_rested(pool: &mut [Option<Heap>]) {
    let mut resting = RESTING_TILES.lock().unwrap_or_else(|e| e.into_inner());
    while let Some(&(stamp, place, tile)) = resting.front() {
        if !crate::host::retired_past(stamp) {
            break;
        }
        resting.pop_front();
        if let Some(Some(h)) = pool.get_mut(place as usize) {
            let (word, bit) = ((tile / 64) as usize, tile % 64);
            if h.taken[word] >> bit & 1 != 0 {
                h.taken[word] &= !(1 << bit);
                h.count -= 1;
            }
        }
    }
    let ht = heap_tiles();
    let live_count = pool.iter().flatten().count();
    let mut remaining = live_count;
    let mut to_retire = Vec::new();
    for (idx, slot) in pool.iter_mut().enumerate() {
        if remaining <= 1 {
            break;
        }
        let empty = slot.as_ref().is_some_and(|h| h.count == 0)
            && !resting.iter().any(|r| r.1 as usize == idx);
        if empty {
            if let Some(h) = slot.take() {
                to_retire.push(h.heap);
                STATS[6].fetch_sub(u64::from(ht) * TILE as u64, Ordering::Relaxed);
                STATS[11].fetch_add(1, Ordering::Relaxed);
                remaining -= 1;
            }
        }
    }
    drop(resting);
    for h in to_retire {
        crate::host::retire(h);
    }
}

pub(crate) fn reclaim() {
    if !on() {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    reclaim_rested(&mut pool);
}

pub(crate) fn sweep_unmapped() {
    if !on() || !sweep_unmapped_on() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let ht = heap_tiles();
    let shadows: Vec<Arc<Shadow>> = {
        let mut alive = ALIVE.lock().unwrap_or_else(|e| e.into_inner());
        alive.retain(|w| w.strong_count() > 0);
        alive.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut total_tiles = 0u64;
    for shadow in shadows {
        let Some(tiles) = shadow.sparse() else {
            continue;
        };
        if tiles.given.load(Ordering::Relaxed) == 0 || !shadow.direct() {
            continue;
        }
        let base = shadow.span().0 as usize;
        let mut slots = tiles.slots.lock().unwrap_or_else(|e| e.into_inner());
        let kept = tiles.kept.lock().unwrap_or_else(|e| e.into_inner());
        let mut unmapped = tiles.unmapped.lock().unwrap_or_else(|e| e.into_inner());
        let mut drop_tiles: Vec<u32> = Vec::new();
        for (idx, &s) in slots.iter().enumerate() {
            if s == 0 || kept[idx] {
                unmapped[idx] = 0;
                continue;
            }
            let addr = base + idx * TILE;
            let there = crate::texture::committed(addr as *const u8, TILE)
                || crate::inplace::pages_shown_at(&[addr])[0].is_some();
            if there {
                unmapped[idx] = 0;
            } else {
                let strikes = unmapped[idx].saturating_add(1);
                if strikes >= 2 {
                    unmapped[idx] = 0;
                    drop_tiles.push(idx as u32);
                } else {
                    unmapped[idx] = strikes;
                }
            }
        }
        drop(unmapped);
        drop(kept);
        if drop_tiles.is_empty() {
            continue;
        }
        map(&host.queue, &shadow.buffer, &drop_tiles, None);
        let mut held: Vec<(u32, u32)> = Vec::with_capacity(drop_tiles.len());
        for &tile in &drop_tiles {
            let s = std::mem::take(&mut slots[tile as usize]);
            if s != 0 {
                let k = s - 1;
                held.push((k / ht, k % ht));
            }
            shadow.clear_tile(tile as usize);
        }
        drop(slots);
        if !held.is_empty() {
            let bytes = held.len() as u64 * TILE as u64;
            tiles.given.fetch_sub(bytes, Ordering::Relaxed);
            STATS[1].fetch_sub(bytes, Ordering::Relaxed);
            STATS[3].fetch_add(held.len() as u64, Ordering::Relaxed);
            crate::shadow::window_card_moved(bytes, false);
            total_tiles += held.len() as u64;
            give_back(&held);
        }
    }
    if total_tiles > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {} unmapped sparse window tiles returned ({} KiB)",
                total_tiles,
                (total_tiles * TILE as u64) >> 10
            )
        });
    }
    reclaim();
}

/// Up to `count` tiles, each (place of its heap, tile in it), from the
fn take_ex(device: &ID3D12Device, count: usize, avoid: Option<u32>, allow_grow: bool) -> Vec<(u32, u32)> {
    let ht = heap_tiles();
    let mut out = Vec::with_capacity(count);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    reclaim_rested(&mut pool);
    while out.len() < count {
        let place = pool
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                if avoid == Some(i as u32) {
                    return None;
                }
                let h = h.as_ref()?;
                (h.count < ht).then_some((h.count, i))
            })
            .max_by_key(|&(c, _)| c)
            .map(|(_, i)| i);
        let place = match place {
            Some(place) => place,
            None => {
                if !allow_grow {
                    break;
                }
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: u64::from(ht) * TILE as u64,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                };
                let mut made: Option<ID3D12Heap> = None;
                // SAFETY: plain creation; the out pointer is ours.
                if let Err(e) = unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) } {
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(error = %e, "no heap for the tiles of windows of title memory: their bytes wait for the next submission");
                    }
                    break;
                }
                let Some(heap) = made else {
                    break;
                };
                // What draws read of title memory: kept on the card ahead of the rest.
                crate::host::keep_first(device, &heap);
                STATS[6].fetch_add(u64::from(ht) * TILE as u64, Ordering::Relaxed);
                let fresh = Heap { heap, taken: vec![0; (ht / 64) as usize], count: 0 };
                match pool.iter().position(Option::is_none) {
                    Some(place) => {
                        pool[place] = Some(fresh);
                        place
                    }
                    None => {
                        pool.push(Some(fresh));
                        pool.len() - 1
                    }
                }
            }
        };
        let Some(h) = pool[place].as_mut() else {
            break;
        };
        while out.len() < count && h.count < ht {
            let Some(word) = h.taken.iter().position(|&w| w != u64::MAX) else {
                break;
            };
            let bit = h.taken[word].trailing_ones();
            h.taken[word] |= 1 << bit;
            h.count += 1;
            out.push((place as u32, word as u32 * 64 + bit));
        }
    }
    out
}

fn take(device: &ID3D12Device, count: usize) -> Vec<(u32, u32)> {
    take_ex(device, count, None, true)
}

fn give_back(tiles: &[(u32, u32)]) {
    if tiles.is_empty() {
        return;
    }
    let stamp = crate::host::retire_stamp();
    {
        let mut resting = RESTING_TILES.lock().unwrap_or_else(|e| e.into_inner());
        for &(place, tile) in tiles {
            resting.push_back((stamp, place, tile));
        }
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    reclaim_rested(&mut pool);
}

fn rollback_unused(tiles: &[(u32, u32)]) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    for &(place, tile) in tiles {
        if let Some(Some(h)) = pool.get_mut(place as usize) {
            let (word, bit) = ((tile / 64) as usize, tile % 64);
            if h.taken[word] >> bit & 1 != 0 {
                h.taken[word] &= !(1 << bit);
                h.count -= 1;
            }
        }
    }
}

pub(crate) fn compact<L>(
    queue: &ID3D12CommandQueue,
    host: &crate::host::Host,
    mut get_list: impl FnMut() -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, L)>,
    mut keep_list: impl FnMut((ID3D12CommandAllocator, ID3D12GraphicsCommandList, L)),
) -> Vec<Arc<Shadow>> {
    if !compact_on() || !on() {
        return Vec::new();
    }
    if COMPACT_TICK.fetch_add(1, Ordering::Relaxed) % 8 != 0 {
        return Vec::new();
    }
    let ht = heap_tiles();
    let victim_max = COMPACT_VICTIM_MAX.min(ht / 2);
    let candidates: Vec<u32> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        reclaim_rested(&mut pool);
        let mut live_heaps = 0usize;
        let mut total_free = 0u32;
        let mut cands: Vec<(u32, u32)> = Vec::new();
        for (i, slot) in pool.iter().enumerate() {
            let Some(h) = slot.as_ref() else { continue };
            live_heaps += 1;
            total_free = total_free.saturating_add(ht - h.count);
            if h.count > 0 && h.count <= victim_max {
                cands.push((h.count, i as u32));
            }
        }
        cands.sort_unstable();
        if live_heaps > 1 && total_free >= 2 * ht {
            cands
                .into_iter()
                .filter(|&(vcount, _)| (total_free - (ht - vcount)) >= vcount + 64)
                .map(|(_, vplace)| vplace)
                .collect()
        } else {
            Vec::new()
        }
    };
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut victim_place = 0u32;
    let mut moves: Vec<(Arc<Shadow>, u32, u32)> = Vec::new();
    {
        let mut alive = ALIVE.lock().unwrap_or_else(|e| e.into_inner());
        alive.retain(|w| w.strong_count() > 0);
        for cand in candidates {
            for w in alive.iter() {
                if moves.len() >= COMPACT_BATCH {
                    break;
                }
                let Some(shadow) = w.upgrade() else { continue };
                let Some(tiles) = shadow.sparse() else { continue };
                let slots = tiles.slots.lock().unwrap_or_else(|e| e.into_inner());
                for (buf_tile, &s) in slots.iter().enumerate() {
                    if s != 0 && (s - 1) / ht == cand {
                        moves.push((shadow.clone(), buf_tile as u32, (s - 1) % ht));
                        if moves.len() >= COMPACT_BATCH {
                            break;
                        }
                    }
                }
            }
            if !moves.is_empty() {
                victim_place = cand;
                break;
            }
        }
    }
    if moves.is_empty() {
        return Vec::new();
    }
    let scratch = {
        let mut guard = COMPACT_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let made = host.sparse_buffer((COMPACT_BATCH * TILE) as u64);
            if let Some(ref b) = made {
                crate::host::name(b, || "sparse tile compaction scratch (0 VRAM)".into());
            }
            *guard = made;
        }
        guard.clone()
    };
    let Some(scratch) = scratch else {
        return Vec::new();
    };
    let dst_tiles = take_ex(&host.device, moves.len(), Some(victim_place), false);
    if dst_tiles.is_empty() {
        return Vec::new();
    }
    moves.truncate(dst_tiles.len());
    let Some((allocator, list, extra)) = get_list() else {
        rollback_unused(&dst_tiles);
        return Vec::new();
    };
    let scratch_indices: Vec<u32> = (0..moves.len() as u32).collect();
    map(queue, &scratch, &scratch_indices, Some(&dst_tiles));
    let recorded = unsafe {
        (|| -> windows::core::Result<()> {
            allocator.Reset()?;
            list.Reset(&allocator, None)?;
            for (k, (shadow, buf_tile, _)) in moves.iter().enumerate() {
                list.CopyBufferRegion(&scratch, k as u64 * TILE as u64, &shadow.buffer, u64::from(*buf_tile) * TILE as u64, TILE as u64);
            }
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            Ok(())
        })()
    };
    if recorded.is_err() {
        map(queue, &scratch, &scratch_indices, None);
        rollback_unused(&dst_tiles);
        keep_list((allocator, list, extra));
        return Vec::new();
    }
    keep_list((allocator, list, extra));
    let mut old_tiles: Vec<(u32, u32)> = Vec::with_capacity(moves.len());
    let mut kept_shadows: Vec<Arc<Shadow>> = Vec::new();
    let mut i = 0usize;
    while i < moves.len() {
        let shadow = moves[i].0.clone();
        let mut buf_tiles = Vec::new();
        let mut new_locs = Vec::new();
        while i < moves.len() && Arc::ptr_eq(&moves[i].0, &shadow) {
            let (_, buf_tile, old_heap_tile) = moves[i];
            let new_loc = dst_tiles[i];
            buf_tiles.push(buf_tile);
            new_locs.push(new_loc);
            old_tiles.push((victim_place, old_heap_tile));
            i += 1;
        }
        map(queue, &shadow.buffer, &buf_tiles, Some(&new_locs));
        if let Some(tiles) = shadow.sparse() {
            let mut slots = tiles.slots.lock().unwrap_or_else(|e| e.into_inner());
            for (&buf_tile, &(p, t)) in buf_tiles.iter().zip(&new_locs) {
                slots[buf_tile as usize] = 1 + p * ht + t;
            }
        }
        kept_shadows.push(shadow);
    }
    map(queue, &scratch, &scratch_indices, None);
    give_back(&old_tiles);
    STATS[10].fetch_add(moves.len() as u64, Ordering::Relaxed);
    kept_shadows
}

fn heap_at(place: u32) -> Option<ID3D12Heap> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.get(place as usize)?.as_ref().map(|h| h.heap.clone())
}

/// The tiles of one window.
pub(crate) struct Tiles {
    /// Per tile of the buffer: 0 without memory, else 1 + place *
    slots: Mutex<Vec<u32>>,
    /// The bytes of the tiles it holds.
    given: AtomicU64,
    /// Per tile: shaders may write it, so it has memory from the next
    /// submission on and keeps it.
    kept: Mutex<Vec<bool>>,
    unmapped: Mutex<Vec<u8>>,
    /// Whether a tile of `kept` has no memory yet.
    wanting: AtomicBool,
    /// The buffer's bytes.
    bytes: usize,
}

/// The windows with a tile shaders may write that has no memory yet
/// ([`Tiles::want`]), for the next [`step`].
static WANTING: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

impl Tiles {
    pub(crate) fn new(bytes: u64) -> Tiles {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[8].fetch_add(bytes, Ordering::Relaxed);
        let count = (bytes as usize).div_ceil(TILE);
        Tiles {
            slots: Mutex::new(vec![0; count]),
            given: AtomicU64::new(0),
            kept: Mutex::new(vec![false; count]),
            unmapped: Mutex::new(vec![0; count]),
            wanting: AtomicBool::new(false),
            bytes: bytes as usize,
        }
    }

    /// Shaders may write offsets `[from, to)` of the window `shadow` (whose
    /// tiles these are): those tiles get memory before the next submission
    /// runs, and keep it. Called when the range is declared, by the thread
    /// that records.
    pub(crate) fn want(&self, shadow: &Arc<Shadow>, from: usize, to: usize) {
        let to = to.min(self.bytes);
        if from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let mut new = 0u64;
        for tile in from / TILE..to.div_ceil(TILE) {
            if !std::mem::replace(&mut kept[tile], true) {
                new += 1;
            }
        }
        if new > 0 {
            STATS[9].fetch_add(new, Ordering::Relaxed);
            if !self.wanting.swap(true, Ordering::AcqRel) {
                WANTING.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
            }
        }
    }

    /// The bytes of the card's memory its tiles hold.
    pub(crate) fn given_bytes(&self) -> u64 {
        self.given.load(Ordering::Relaxed)
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        let ht = heap_tiles();
        let slots = self.slots.get_mut().unwrap_or_else(|e| e.into_inner());
        let held: Vec<(u32, u32)> = slots.iter().filter(|&&s| s != 0).map(|&s| ((s - 1) / ht, (s - 1) % ht)).collect();
        give_back(&held);
        STATS[0].fetch_sub(1, Ordering::Relaxed);
        STATS[1].fetch_sub(held.len() as u64 * TILE as u64, Ordering::Relaxed);
        STATS[8].fetch_sub(self.bytes as u64, Ordering::Relaxed);
        let kept = self.kept.get_mut().unwrap_or_else(|e| e.into_inner());
        STATS[9].fetch_sub(kept.iter().filter(|&&k| k).count() as u64, Ordering::Relaxed);
    }
}

/// What a send does to a window's tiles.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Tiles that get memory, in order.
    pub(crate) give: Vec<u32>,
    /// Tiles whose memory goes back, in order.
    pub(crate) back: Vec<u32>,
    /// Offsets of the CPU's side to fill with zeros first: what lies beside
    /// the sent bytes in a tile that gets memory (it held zeros until now,
    /// and its new memory holds what its last owner left).
    pub(crate) zero: Vec<(usize, usize)>,
    /// The offsets that go up, in order and joined.
    pub(crate) send: Vec<(usize, usize)>,
    /// The same before joining: each a piece of one range, or the whole of
    /// a tile that gets memory.
    pub(crate) parts: Vec<(usize, usize)>,
}

/// The plan for a send of `ranges` (offsets, in order, joined) to a window
/// of `bytes` bytes. `has(tile)`: the tile has memory. `zeros(from, to)`:
/// the CPU's side holds only zeros there. `keep(tile)`: shaders may write
/// the tile, which must have memory and keep it. `whole`: a tile to keep
/// may have none yet, so every tile is looked at, not only those of the
/// ranges.
pub(crate) fn plan(
    ranges: &[(usize, usize)],
    bytes: usize,
    whole: bool,
    has: &dyn Fn(u32) -> bool,
    zeros: &dyn Fn(usize, usize) -> bool,
    keep: &dyn Fn(u32) -> bool,
) -> Plan {
    let mut plan = Plan::default();
    let tiles = bytes.div_ceil(TILE) as u32;
    let span = |tile: u32| (tile as usize * TILE, ((tile as usize + 1) * TILE).min(bytes));
    let mut send: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let mut next = 0usize;
    // (Tiles no range touches matter only when every tile is to have memory.)
    let mut tile = if whole { 0 } else { ranges.first().map_or(tiles, |r| (r.0 / TILE) as u32) };
    while tile < tiles {
        let (from, to) = span(tile);
        while next < ranges.len() && ranges[next].1 <= from {
            next += 1;
        }
        // The pieces of the ranges in this tile.
        let pieces: Vec<(usize, usize)> =
            ranges[next..].iter().take_while(|r| r.0 < to).map(|r| (r.0.max(from), r.1.min(to))).filter(|p| p.0 < p.1).collect();
        if pieces.is_empty() && !whole {
            // On to the tile of the next range.
            match ranges.get(next) {
                Some(r) => tile = (r.0 / TILE) as u32,
                None => break,
            }
            continue;
        }
        let all = pieces.len() == 1 && pieces[0] == (from, to);
        if has(tile) {
            if all && !keep(tile) && zeros(from, to) {
                plan.back.push(tile);
            } else {
                send.extend(&pieces);
            }
        } else if keep(tile) || !pieces.iter().all(|p| zeros(p.0, p.1)) {
            plan.give.push(tile);
            // Beside the pieces the tile holds zeros.
            let mut at = from;
            for p in &pieces {
                if p.0 > at {
                    plan.zero.push((at, p.0));
                }
                at = p.1;
            }
            if at < to {
                plan.zero.push((at, to));
            }
            send.push((from, to));
        }
        tile += 1;
    }
    plan.parts = send.clone();
    for r in send {
        match plan.send.last_mut() {
            Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
            _ => plan.send.push(r),
        }
    }
    plan
}

/// Whether `len` bytes at `at` are all zero.
///
/// # Safety
/// `len` readable bytes at `at`.
unsafe fn all_zero(at: *const u8, len: usize) -> bool {
    // SAFETY: the caller's.
    let bytes = unsafe { std::slice::from_raw_parts(at, len) };
    // SAFETY: any bytes are valid words; the ends are looked at as bytes.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

/// Tiles `tiles` of `buffer` are shown the heap tiles `from` (each (place,
/// tile)), one call for each heap; with no `from`, they are left without
/// memory, in one call.
fn map(queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, tiles: &[u32], from: Option<&[(u32, u32)]>) {
    let began = std::time::Instant::now();
    let one = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
    let at = |tile: u32| D3D12_TILED_RESOURCE_COORDINATE { X: tile, Y: 0, Z: 0, Subresource: 0 };
    let mut calls = 0u64;
    match from {
        None => {
            let coordinates: Vec<D3D12_TILED_RESOURCE_COORDINATE> = tiles.iter().map(|&t| at(t)).collect();
            let sizes = vec![one; tiles.len()];
            let (flags, count) = (D3D12_TILE_RANGE_FLAG_NULL, tiles.len() as u32);
            // SAFETY: a reserved buffer of the queue's device; as many
            // regions as the two arrays hold, one range for all their tiles,
            // in values that live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    tiles.len() as u32,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    None,
                    1,
                    Some(&raw const flags),
                    None,
                    Some(&raw const count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            calls += 1;
        }
        Some(from) => {
            let mut places: Vec<u32> = from.iter().map(|f| f.0).collect();
            places.sort_unstable();
            places.dedup();
            for place in places {
                let Some(heap) = heap_at(place) else {
                    continue;
                };
                let mut coordinates = Vec::new();
                let mut starts = Vec::new();
                for (&tile, &(p, heap_tile)) in tiles.iter().zip(from) {
                    if p == place {
                        coordinates.push(at(tile));
                        starts.push(heap_tile);
                    }
                }
                let n = coordinates.len();
                let sizes = vec![one; n];
                let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; n];
                let counts = vec![1u32; n];
                // SAFETY: a reserved buffer and a heap of the queue's device;
                // `n` regions of one tile and `n` ranges of one tile, in
                // arrays of that length that live through the call.
                unsafe {
                    queue.UpdateTileMappings(
                        buffer,
                        n as u32,
                        Some(coordinates.as_ptr()),
                        Some(sizes.as_ptr()),
                        &heap,
                        n as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                calls += 1;
            }
        }
    }
    STATS[4].fetch_add(calls, Ordering::Relaxed);
    STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    crate::host::tiles_mapped_on(queue);
}

/// Before the sends `dirty` are taken (`Host::card_before`, by the thread
/// that prepares the submission, with the queue's order held): of each
/// window made tile by tile, the tiles its send needs are given memory, the
/// tiles sent whole as zeros give theirs back, and its ranges become what
/// goes up after that. The tiles shaders may write ([`Tiles::want`]; and
/// all those of a window among `written`, whose writes this submission
/// compares) get memory whatever they hold. Copies whose ranges come out
/// empty are dropped from `dirty`. Returns where the bytes of the ranges
/// are, for the windows whose CPU's side does not hold them ([`Sources`]).
pub(crate) fn step<'a>(
    queue: &ID3D12CommandQueue,
    device: &ID3D12Device,
    dirty: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    written: impl Iterator<Item = &'a Arc<Shadow>>,
) -> Sources {
    let mut sources = Sources::new();
    for shadow in written {
        if let Some(tiles) = shadow.sparse() {
            tiles.want(shadow, 0, tiles.bytes);
        }
    }
    let wanting = std::mem::take(&mut *WANTING.lock().unwrap_or_else(|e| e.into_inner()));
    for shadow in wanting.iter().filter_map(std::sync::Weak::upgrade) {
        if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, &shadow)) {
            dirty.push((shadow, Vec::new()));
        }
    }
    // The windows whose CPU's side does not hold what a refresh noted
    // (`Shadow::copy` with [`direct`], or its pages were given back): title
    // memory is read for their ranges now, all of them one after the other
    // into `sources.read`, on several threads.
    let mut at: Vec<Option<Vec<usize>>> = Vec::with_capacity(dirty.len());
    let mut reads: Vec<(usize, usize, usize)> = Vec::new();
    let mut total = 0usize;
    for (shadow, ranges) in dirty.iter() {
        if shadow.sparse().is_none() || !shadow.twin_gone() {
            at.push(None);
            continue;
        }
        let start = shadow.span().0 as usize;
        let mut places = Vec::with_capacity(ranges.len());
        for &(a, b) in ranges {
            places.push(total);
            reads.push((start + a, total, b - a));
            total += b - a;
        }
        at.push(Some(places));
    }
    if total > 0 {
        let began = std::time::Instant::now();
        sources.read.reserve(total);
        let to = sources.read.as_mut_ptr() as usize;
        let fine = crate::toggled!("BLACKBEBE_SPARSE_FINE");
        let at_a_time: usize = if fine { 256 << 10 } else { 2 << 20 };
        let ranges_at_a_time: usize = if fine { 64 } else { usize::MAX };
        let mut work: Vec<(usize, usize)> = Vec::new();
        let (mut first, mut bytes) = (0, 0);
        for (i, r) in reads.iter().enumerate() {
            bytes += r.2;
            if bytes >= at_a_time || (i + 1 - first) >= ranges_at_a_time {
                work.push((first, i + 1));
                (first, bytes) = (i + 1, 0);
            }
        }
        if first < reads.len() {
            work.push((first, reads.len()));
        }
        let reads = &reads;
        let one = |n: usize| {
            for &(from, place, len) in &reads[work[n].0..work[n].1] {
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped((to + place) as *mut u8, from as *const u8, len, false);
            }
        };
        crate::land::each_under(work.len(), &one);
        // SAFETY: `total` bytes were reserved and every one of them is in a
        // range that was just written (`copy_mapped` writes all it is asked).
        unsafe { sources.read.set_len(total) };
        READ[0].fetch_add(total as u64, Ordering::Relaxed);
        READ[1].fetch_add(reads.len() as u64, Ordering::Relaxed);
        READ[2].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    // Where each range's bytes are, as offsets until every image is made:
    // in `read` (false) or in `images` (true).
    let mut of: Vec<Option<Vec<(usize, bool)>>> = Vec::with_capacity(dirty.len());
    for ((shadow, ranges), at) in dirty.iter_mut().zip(at) {
        let Some(tiles) = shadow.sparse() else {
            of.push(None);
            continue;
        };
        let data = shadow.card_data().cast_mut();
        let mut slots = tiles.slots.lock().unwrap_or_else(|e| e.into_inner());
        // (Before the look at `kept`: a range declared from here on asks again.)
        let whole = tiles.wanting.swap(false, Ordering::AcqRel);
        let kept = tiles.kept.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut plan = {
            let has = |tile: u32| slots.get(tile as usize).is_some_and(|&s| s != 0);
            // SAFETY: offsets inside the copy's CPU side, whose mapping
            // holds the buffer's bytes; nothing writes it now (refreshes are
            // this thread's, and none runs). Or, read from title memory: a
            // piece of one range, inside what was read for it.
            let zeros = |from: usize, to: usize| unsafe {
                match &at {
                    Some(places) => {
                        let j = ranges.partition_point(|r| r.1 <= from);
                        all_zero(sources.read.as_ptr().add(places[j] + from - ranges[j].0), to - from)
                    }
                    None => all_zero(data.add(from), to - from),
                }
            };
            let keep = |tile: u32| kept.get(tile as usize).copied().unwrap_or(false);
            plan(ranges, tiles.bytes, whole, &has, &zeros, &keep)
        };
        let span = |tile: u32| (tile as usize * TILE, ((tile as usize + 1) * TILE).min(tiles.bytes));
        if !plan.give.is_empty() {
            let got = take(device, plan.give.len());
            if got.len() < plan.give.len() {
                // No memory for the rest: their bytes stay the CPU side's
                // and are asked for again by the next submission.
                let refused = plan.give.split_off(got.len());
                STATS[7].fetch_add(refused.len() as u64, Ordering::Relaxed);
                // (And a tile to keep that got none is looked for again.)
                if !tiles.wanting.swap(true, Ordering::AcqRel) {
                    WANTING.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
                }
                for &tile in &refused {
                    let (from, to) = span(tile);
                    plan.zero.retain(|z| z.1 <= from || z.0 >= to);
                    plan.parts.retain(|p| p.1 <= from || p.0 >= to);
                    let mut kept = Vec::with_capacity(plan.send.len() + 1);
                    for &(a, b) in &plan.send {
                        if a < from.min(b) {
                            kept.push((a, from.min(b)));
                        }
                        if b > to.max(a) {
                            kept.push((to.max(a), b));
                        }
                    }
                    plan.send = kept;
                    // What the ranges held of it, at least: all the tile's
                    // pieces lie in it.
                    for &(a, b) in ranges.iter() {
                        if a < to && b > from {
                            shadow.resend(a.max(from), b.min(to));
                        }
                    }
                }
            }
            if at.is_none() {
                for &(from, to) in &plan.zero {
                    // SAFETY: inside the CPU side's mapping, as above; these
                    // bytes are no range of this send, and the tile they lie
                    // in held zeros for the card until now.
                    unsafe { std::ptr::write_bytes(data.add(from), 0, to - from) };
                }
            }
            if !got.is_empty() {
                let ht = heap_tiles();
                map(queue, &shadow.buffer, &plan.give, Some(&got));
                for (&tile, &(place, heap_tile)) in plan.give.iter().zip(&got) {
                    slots[tile as usize] = 1 + place * ht + heap_tile;
                }
                let bytes = got.len() as u64 * TILE as u64;
                tiles.given.fetch_add(bytes, Ordering::Relaxed);
                STATS[1].fetch_add(bytes, Ordering::Relaxed);
                STATS[2].fetch_add(got.len() as u64, Ordering::Relaxed);
                crate::shadow::window_card_moved(bytes, true);
            }
        }
        if !plan.back.is_empty() {
            let ht = heap_tiles();
            map(queue, &shadow.buffer, &plan.back, None);
            let held: Vec<(u32, u32)> = plan
                .back
                .iter()
                .map(|&tile| {
                    let s = std::mem::take(&mut slots[tile as usize]) - 1;
                    (s / ht, s % ht)
                })
                .collect();
            give_back(&held);
            let bytes = held.len() as u64 * TILE as u64;
            tiles.given.fetch_sub(bytes, Ordering::Relaxed);
            STATS[1].fetch_sub(bytes, Ordering::Relaxed);
            STATS[3].fetch_add(held.len() as u64, Ordering::Relaxed);
            crate::shadow::window_card_moved(bytes, false);
        }
        let Some(places) = at else {
            *ranges = plan.send;
            of.push(None);
            continue;
        };
        // From title memory: each part is a piece of what was read, or a
        // tile that got memory: zeros, and the pieces read of it.
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(plan.parts.len());
        let mut from: Vec<(usize, bool)> = Vec::with_capacity(plan.parts.len());
        for &(a, b) in &plan.parts {
            let j = ranges.partition_point(|r| r.1 <= a);
            let given = a % TILE == 0 && plan.give.contains(&((a / TILE) as u32));
            let source = if given {
                let image = sources.images.len();
                sources.images.resize(image + (b - a), 0);
                for (k, &(ra, rb)) in ranges.iter().enumerate().skip(j).take_while(|(_, r)| r.0 < b) {
                    let (pa, pb) = (ra.max(a), rb.min(b));
                    if pa < pb {
                        let piece = places[k] + pa - ra;
                        sources.images[image + pa - a..image + pb - a].copy_from_slice(&sources.read[piece..piece + pb - pa]);
                    }
                }
                (image, true)
            } else {
                (places[j] + a - ranges[j].0, false)
            };
            // Parts that touch, in the window and where their bytes are, go up as one.
            match (out.last_mut(), from.last()) {
                (Some(last), Some(&(at, image))) if last.1 == a && image == source.1 && at + (last.1 - last.0) == source.0 => last.1 = b,
                _ => {
                    out.push((a, b));
                    from.push(source);
                }
            }
        }
        *ranges = out;
        of.push(Some(from));
    }
    // (Every image is made: the addresses hold from here on.)
    let (read, images) = (sources.read.as_ptr() as usize, sources.images.as_ptr() as usize);
    let keep: Vec<bool> = dirty.iter().map(|(shadow, ranges)| shadow.sparse().is_none() || !ranges.is_empty()).collect();
    let (mut a, mut b) = (keep.iter(), keep.iter());
    of.retain(|_| a.next().copied().unwrap_or(true));
    dirty.retain(|_| b.next().copied().unwrap_or(true));
    sources.of = of
        .into_iter()
        .map(|entry| entry.map(|from| from.into_iter().map(|(at, image)| if image { images + at } else { read + at }).collect()))
        .collect();
    sources
}

/// With the frame-rate line: what the windows made tile by tile hold.
/// Nothing while there are none.
pub(crate) fn line() {
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    if s[0] == 0 && s[2] == 0 {
        return;
    }
    let [read, ranges, us] = [0, 1, 2].map(|i| READ[i].swap(0, Ordering::Relaxed));
    if read > 0 {
        tracing::info!(
            "windows on the card tile by tile, since the last line: {:.1} MB of title memory read for their sends in {} ranges, {:.1} ms              (BLACKBEBE_WINDOWS_DIRECT=0: refreshes write a CPU's side, the sends read that)",
            read as f64 / 1e6,
            ranges,
            us as f64 / 1e3
        );
    }
    tracing::info!(
        "windows of title memory on the card tile by tile (BLACKBEBE_WINDOWS_SPARSE): {} alive, {} MB of windows, {} MB of tiles given to them now; since the start \
         {} tiles given, {} taken back, {} mapping calls in {} ms; the pool's heaps {} MB ({} tiles compacted, {} heaps freed); {} tiles had to wait for memory; {} MB of tiles shaders may \
         write (they keep their memory)",
        s[0],
        s[8] >> 20,
        s[1] >> 20,
        s[2],
        s[3],
        s[4],
        s[5] / 1000,
        s[6] >> 20,
        s[10],
        s[11],
        s[7],
        s[9] * TILE as u64 >> 20,
    );
}

#[cfg(test)]
mod tests {
    use super::{Plan, TILE, plan};

    const T: usize = TILE;

    fn run(ranges: &[(usize, usize)], bytes: usize, whole: bool, has: &[u32], zero: &[(usize, usize)]) -> Plan {
        let has = |tile: u32| has.contains(&tile);
        // Zero where a listed range holds all of it.
        let zeros = |from: usize, to: usize| zero.iter().any(|z| z.0 <= from && to <= z.1);
        // (With `whole`, every tile is one shaders may write.)
        plan(ranges, bytes, whole, &has, &zeros, &|_| whole)
    }

    #[test]
    fn the_tiles_shaders_may_write_get_memory_and_keep_it_the_others_do_not() {
        let keep = |tile: u32| tile == 2;
        let has = |tile: u32| tile == 1;
        // Tile 2 is declared written and has no memory; zeros come for tile
        // 1 (whole) and for a part of tile 3.
        let p = plan(&[(T, 2 * T), (3 * T + 8, 3 * T + 16)], 4 * T, true, &has, &|_, _| true, &keep);
        assert_eq!(p.give, [2]);
        assert_eq!(p.back, [1]);
        assert_eq!(p.zero, [(2 * T, 3 * T)]);
        assert_eq!(p.send, [(2 * T, 3 * T)]);
        // Once it has memory, zeros sent to it whole do not take it back.
        let has = |tile: u32| tile == 2;
        let p = plan(&[(2 * T, 3 * T)], 4 * T, false, &has, &|_, _| true, &keep);
        assert!(p.back.is_empty() && p.give.is_empty());
        assert_eq!(p.send, [(2 * T, 3 * T)]);
    }

    #[test]
    fn a_tile_gets_memory_with_its_first_bytes_that_are_not_zero_and_goes_up_whole() {
        // Bytes in the middle of tile 2, nothing there yet.
        let p = run(&[(2 * T + 100, 2 * T + 200)], 4 * T, false, &[], &[]);
        assert_eq!(p.give, [2]);
        assert!(p.back.is_empty());
        assert_eq!(p.zero, [(2 * T, 2 * T + 100), (2 * T + 200, 3 * T)]);
        assert_eq!(p.send, [(2 * T, 3 * T)]);
    }

    #[test]
    fn zeros_for_a_tile_without_memory_are_not_sent() {
        let p = run(&[(T, 3 * T)], 4 * T, false, &[], &[(0, 4 * T)]);
        assert_eq!(p, Plan::default());
        // One tile of the range holds bytes, its neighbour zeros.
        let p = run(&[(T, 3 * T)], 4 * T, false, &[], &[(2 * T, 3 * T)]);
        assert_eq!(p.give, [1]);
        assert_eq!(p.send, [(T, 2 * T)]);
        assert!(p.zero.is_empty());
    }

    #[test]
    fn a_tile_with_memory_takes_what_comes_and_goes_back_when_all_of_it_is_zeros() {
        // A part of it, zeros or not: sent as it is.
        let p = run(&[(T + 8, T + 16)], 4 * T, false, &[1], &[(0, 4 * T)]);
        assert_eq!((p.give.len(), p.back.len()), (0, 0));
        assert_eq!(p.send, [(T + 8, T + 16)]);
        // All of it as zeros: its memory goes back and nothing is sent.
        let p = run(&[(T, 2 * T)], 4 * T, false, &[1], &[(T, 2 * T)]);
        assert_eq!(p.back, [1]);
        assert!(p.send.is_empty() && p.give.is_empty());
        // All of it with bytes: sent.
        let p = run(&[(T, 2 * T)], 4 * T, false, &[1], &[]);
        assert_eq!(p.send, [(T, 2 * T)]);
        assert!(p.back.is_empty());
    }

    #[test]
    fn ranges_over_several_tiles_are_cut_by_tile_and_joined_again() {
        // From the middle of tile 0 to the middle of tile 3; tile 1 has
        // memory, tile 2 is all zeros, tiles 0 and 3 are new.
        let ranges = [(T / 2, 3 * T + T / 2), (3 * T + T / 2 + 64, 3 * T + T / 2 + 128)];
        let p = run(&ranges, 4 * T, false, &[1], &[(2 * T, 3 * T)]);
        assert_eq!(p.give, [0, 3]);
        assert_eq!(p.zero, [(0, T / 2), (3 * T + T / 2, 3 * T + T / 2 + 64), (3 * T + T / 2 + 128, 4 * T)]);
        // Tiles 0 and 1 touch and go up as one; tile 2 is left out.
        assert_eq!(p.send, [(0, 2 * T), (3 * T, 4 * T)]);
    }

    #[test]
    fn a_window_shaders_write_gets_every_tile_and_gives_none_back() {
        let p = run(&[(T, 2 * T)], 3 * T + 4096, true, &[1], &[(0, 4 * T)]);
        assert_eq!(p.give, [0, 2, 3]);
        assert!(p.back.is_empty());
        // The new tiles whole (zeros), the last one cut to the buffer; tile
        // 1's range as it came.
        assert_eq!(p.zero, [(0, T), (2 * T, 3 * T), (3 * T, 3 * T + 4096)]);
        assert_eq!(p.send, [(0, 3 * T + 4096)]);
        // With no range at all.
        let p = run(&[], 2 * T, true, &[0], &[]);
        assert_eq!(p.give, [1]);
        assert_eq!(p.send, [(T, 2 * T)]);
    }

    #[test]
    fn far_ranges_do_not_walk_the_tiles_between() {
        let p = run(&[(8, 16), (60 * T + 8, 60 * T + 16)], 64 * T, false, &[], &[]);
        assert_eq!(p.give, [0, 60]);
        assert_eq!(p.send, [(0, T), (60 * T, 61 * T)]);
    }
}
