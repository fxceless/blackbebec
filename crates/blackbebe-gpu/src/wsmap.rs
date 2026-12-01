//! Who holds the process's working set: every page of it given one owner,
//! so that the PC's memory the title runs in can be told apart from what
//! this layer and the driver put beside it. A count, nothing else: it
//! changes no memory of the title's or of the layer's.
//!
//! `QueryWorkingSet` lists every page of the working set by its address;
//! that list is the working set (its length times 4 KiB is what the
//! process counter says). Each page gets the first owner that fits:
//!
//! 1. the layer's own whole view of a section of the title's page pool
//!    ([`title_pool_view`]): `pool_view`. The same physical pages the title
//!    sees through its views, at a second address: counted in the working
//!    set again, held in the PC's memory once;
//! 2. memory inside a reservation the title made ([`title_memory_reserved`]):
//!    `t_private` where it is private memory, `t_views` where it is a view
//!    of the page pool (a physical page the title shows at two addresses is
//!    counted at each);
//! 3. by what `VirtualQuery` says of its region: images by module (the
//!    title's `img_title`, the Direct3D runtime and the card's driver
//!    `img_driver`, the shader compiler `img_dxc`, this program `img_ours`,
//!    the rest `img_other`); write-combined pages (`d3d_wc`: Direct3D's
//!    upload heaps and the driver's); views of files (`mapped_file`); other
//!    views (`mapped_other`: page-file sections, as Direct3D's heaps the
//!    CPU reaches and shared memory are); private memory with a guard page
//!    (`stacks`); this walk's own list (`walker`); every other private page
//!    (`priv_other`: the heaps of this layer, the driver and the system, and
//!    what the title allocates with the host's own calls).
//!
//! The walk runs on a thread of its own, the first time
//! [`FIRST_AFTER`] after the first sweep and then every
//! `BLACKBEBE_WS_WALK_SECS` seconds (60; 0: never), and logs one line with
//! its own time in it.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
    PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualAlloc, VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetMappedFileNameW, K32GetProcessMemoryInfo, K32QueryWorkingSet, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The owners, in the order of [`NAMES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Owner {
    TitlePrivate,
    TitleViews,
    PoolView,
    Twins,
    ImgTitle,
    ImgDriver,
    ImgDxc,
    ImgOurs,
    ImgOther,
    D3dWc,
    MappedFile,
    MappedOther,
    Stacks,
    Walker,
    PrivOther,
}

pub(crate) const OWNERS: usize = 15;
pub(crate) const NAMES: [&str; OWNERS] = [
    "t_private",
    "t_views",
    "pool_view",
    "twins",
    "img_title",
    "img_driver",
    "img_dxc",
    "img_ours",
    "img_other",
    "d3d_wc",
    "mapped_file",
    "mapped_other",
    "stacks",
    "walker",
    "priv_other",
];

const PAGE: u64 = 4096;
/// How long after the first sweep the first walk is taken.
const FIRST_AFTER: std::time::Duration = std::time::Duration::from_secs(20);

/// The title's reservations, start to bytes.
static TITLE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// The layer's whole views of the page pool's sections, start to bytes.
static POOL: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// The CPU's sides of copies in the card's memory that were made not
/// resident (`crate::shadow::twins_not_resident`), start to bytes: `twins`
/// in the count, the pages of them a refresh wrote.
static TWINS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// A CPU's side was made at `at`, never resident.
pub(crate) fn twin_mapped(at: usize, len: usize) {
    if at != 0 && len != 0 {
        TWINS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
    }
}

/// The buffer mapped at `at` is gone, or is a CPU's side no longer.
pub(crate) fn twin_gone(at: usize) {
    TWINS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
}

/// Bytes alive of what the title got from `XMemAlloc`'s default routine,
/// which takes them from the host's heap: private memory the walk cannot
/// tell from the layer's own (`priv_other` holds both).
static TITLE_HEAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title's default allocation routine gave out (or took back) `bytes`.
pub fn title_heap_changed(bytes: usize, freed: bool) {
    if freed {
        TITLE_HEAP.fetch_sub(bytes as u64, Relaxed);
    } else {
        TITLE_HEAP.fetch_add(bytes as u64, Relaxed);
    }
}

/// A reservation the title made (`XMemVirtualAlloc` at an address of the
/// host's choice): what lies in it is the title's memory.
pub fn title_memory_reserved(at: usize, len: usize) {
    if at != 0 && len != 0 {
        TITLE.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
    }
}

/// The reservation at `at` was released whole.
pub fn title_memory_released(at: usize) {
    TITLE.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
}

/// The layer mapped a whole section of the title's page pool at `at`.
pub fn title_pool_view(at: usize, len: usize) {
    if at != 0 && len != 0 {
        POOL.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
    }
}

fn within(ranges: &[(usize, usize)], va: usize) -> bool {
    let i = ranges.partition_point(|r| r.0 <= va);
    i > 0 && va < ranges[i - 1].1
}

fn ranges_of(map: &Mutex<BTreeMap<usize, usize>>) -> Vec<(usize, usize)> {
    map.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(&at, &len)| (at, at.saturating_add(len))).collect()
}

/// One walk's result.
#[derive(Clone, Debug, Default)]
pub(crate) struct Walk {
    /// Bytes per owner ([`NAMES`]' order).
    pub(crate) bytes: [u64; OWNERS],
    /// Pages listed, and of them pages of memory that can be shared
    /// (sections and images).
    pub(crate) pages: u64,
    pub(crate) shared: u64,
    /// The counter's working set just before and just after the list was
    /// taken, and the private bytes committed.
    pub(crate) ws_before: u64,
    pub(crate) ws_after: u64,
    pub(crate) private: u64,
    pub(crate) ms: f64,
    /// Of `priv_other`: its allocations with the most bytes in the working
    /// set, largest first (base, those bytes), and how many allocations
    /// hold all of it.
    pub(crate) lumps: Vec<(usize, u64)>,
    pub(crate) lump_count: usize,
    /// `priv_other`'s allocations by what they reserve: exactly 64 MiB (the
    /// size of a block of the card's texture memory, and of other things),
    /// 1 GiB or more, 16 MiB up to 1 GiB, less: how many, and the bytes of
    /// them in the working set.
    pub(crate) lump_classes: [(u64, u64); 4],
    /// Bytes per owner of the pages inside the range a test asked about.
    #[cfg(test)]
    probe: [u64; OWNERS],
}

impl Walk {
    pub(crate) fn get(&self, o: Owner) -> u64 {
        self.bytes[o as usize]
    }
    pub(crate) fn total(&self) -> u64 {
        self.bytes.iter().sum()
    }
    /// The title's memory: what its reservations hold and its images.
    pub(crate) fn title(&self) -> u64 {
        self.get(Owner::TitlePrivate) + self.get(Owner::TitleViews) + self.get(Owner::ImgTitle)
    }
}

/// The counter's working set and the private bytes committed.
fn counters() -> (u64, u64) {
    // SAFETY: plain data the call fills in.
    let mut pm: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    pm.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: this process; a structure of the size given (the longer form
    // begins as the shorter one does).
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut pm).cast::<PROCESS_MEMORY_COUNTERS>(), pm.cb) };
    (pm.WorkingSetSize as u64, pm.PrivateUsage as u64)
}

/// Memory of its own for the list (not the heap's: the walk must not grow
/// what it counts beyond what [`Owner::Walker`] says), freed when dropped.
struct Buffer {
    p: *mut usize,
    bytes: usize,
}

impl Buffer {
    fn new(bytes: usize) -> Option<Buffer> {
        // SAFETY: a fresh allocation of our own.
        let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<usize>();
        (!p.is_null()).then_some(Buffer { p, bytes })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: our own allocation, released whole.
        unsafe { VirtualFree(self.p.cast(), 0, MEM_RELEASE) };
    }
}

/// The working set's list: the buffer (a count, then that many entries)
/// and the count.
fn list() -> Option<(Buffer, usize)> {
    let mut entries = (counters().0 / PAGE) as usize + (1 << 16);
    for _ in 0..4 {
        // The buffer's own pages join the working set as they are written.
        let bytes = ((entries + entries / 64 + 4096) * 8).next_multiple_of(65536);
        let buf = Buffer::new(bytes)?;
        // SAFETY: our buffer of `bytes` bytes.
        let ok = unsafe { K32QueryWorkingSet(GetCurrentProcess(), buf.p.cast(), bytes as u32) } != 0;
        // SAFETY: the first word is the number of entries, set when the
        // call succeeds and when it finds the buffer too short.
        let n = unsafe { buf.p.read() };
        if ok && n < bytes / 8 {
            return Some((buf, n));
        }
        entries = n.max(entries) + entries / 4;
    }
    None
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data the call fills in.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a question about this process's own addresses.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0).then_some(m)
}

fn module_owner(base: usize, ours: usize) -> Owner {
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    if base == ours {
        return Owner::ImgOurs;
    }
    let mut name = [0u16; 520];
    // SAFETY: an image's allocation base is its module handle; our buffer
    // and its length.
    let n = unsafe { GetModuleFileNameW(base as _, name.as_mut_ptr(), name.len() as u32) } as usize;
    let name = String::from_utf16_lossy(&name[..n.min(name.len())]).to_ascii_lowercase();
    let file = name.rsplit('\\').next().unwrap_or("");
    let starts = |list: &[&str]| list.iter().any(|p| file.starts_with(p));
    if starts(&["blackbebe-image"]) || n == 0 {
        // The title's images are mapped by the loader, not loaded by the
        // system: those among them it has no name for are the title's too.
        Owner::ImgTitle
    } else if starts(&["dxcompiler", "dxil"]) {
        Owner::ImgDxc
    } else if starts(&["d3d12", "dxgi", "d3d11", "d3d10warp", "dxcore", "nv", "amd", "atiu", "igd", "igc", "sl."])
        || name.contains("\\driverstore\\")
    {
        Owner::ImgDriver
    } else {
        Owner::ImgOther
    }
}

fn mapped_owner(base: usize) -> Owner {
    let mut name = [0u16; 260];
    // SAFETY: a name asked of our own address into our buffer.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), base as *const _, name.as_mut_ptr(), name.len() as u32) };
    if n == 0 { Owner::MappedOther } else { Owner::MappedFile }
}

/// Whether the private allocation at `base` holds a guard page (a
/// thread's stack).
fn holds_guard(base: usize) -> bool {
    let mut at = base;
    for _ in 0..64 {
        let Some(m) = query(at) else { return false };
        if m.AllocationBase as usize != base {
            return false;
        }
        if m.State == MEM_COMMIT && m.Protect & PAGE_GUARD != 0 {
            return true;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    false
}

/// Walks the working set once.
pub(crate) fn walk() -> Option<Walk> {
    walk_probing(0, 0)
}

/// As [`walk`]; a test also gets the owners of the pages in `lo..hi`.
fn walk_probing(lo: usize, hi: usize) -> Option<Walk> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let t = std::time::Instant::now();
    let title = ranges_of(&TITLE);
    let pool = ranges_of(&POOL);
    let twins = ranges_of(&TWINS);
    // SAFETY: the handle of the program's own image.
    let ours = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
    let (ws_before, _) = counters();
    let (buf, n) = list()?;
    let (ws_after, private) = counters();
    // SAFETY: `n` entries after the count, inside our buffer.
    let pages = unsafe { std::slice::from_raw_parts_mut(buf.p.add(1), n) };
    // An entry: the page's address above bit 11, bit 8 says its memory can
    // be shared. Kept: the address, and that bit as bit 0.
    for e in pages.iter_mut() {
        *e = (*e & !0xFFF) | ((*e >> 8) & 1);
    }
    pages.sort_unstable();
    let walker = (buf.p as usize, buf.p as usize + buf.bytes);

    let mut w = Walk { pages: n as u64, ws_before, ws_after, private, ..Default::default() };
    // The region of the last page asked about, and its owner.
    let mut region: (usize, usize, Owner) = (0, 0, Owner::PrivOther);
    let mut by_alloc: std::collections::HashMap<usize, Owner> = std::collections::HashMap::new();
    // `priv_other` by allocation: what holds it is a few large ones or many
    // small ones, and that tells whose it is.
    let mut lumps: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    let mut region_base = 0usize;
    for &e in pages.iter() {
        let va = e & !0xFFF;
        w.shared += (e & 1) as u64;
        let owner = if va >= region.0 && va < region.1 {
            region.2
        } else if va >= walker.0 && va < walker.1 {
            Owner::Walker
        } else {
            let m = query(va);
            let owner = match &m {
                None => Owner::PrivOther,
                Some(_) if within(&pool, va) => Owner::PoolView,
                Some(_) if within(&twins, va) => Owner::Twins,
                Some(m) if within(&title, va) => {
                    if m.Type == MEM_MAPPED {
                        Owner::TitleViews
                    } else {
                        Owner::TitlePrivate
                    }
                }
                Some(m) => {
                    let base = m.AllocationBase as usize;
                    if m.Type == MEM_IMAGE {
                        *by_alloc.entry(base).or_insert_with(|| module_owner(base, ours))
                    } else if m.Protect & PAGE_WRITECOMBINE != 0 {
                        Owner::D3dWc
                    } else if m.Type == MEM_MAPPED {
                        *by_alloc.entry(base).or_insert_with(|| mapped_owner(base))
                    } else if m.Type == MEM_PRIVATE {
                        *by_alloc.entry(base).or_insert_with(|| if holds_guard(base) { Owner::Stacks } else { Owner::PrivOther })
                    } else {
                        Owner::PrivOther
                    }
                }
            };
            region_base = m.as_ref().map_or(0, |m| m.AllocationBase as usize);
            if let Some(m) = m {
                // A region may run past the end of a named range: the pages
                // beyond it are asked about again.
                let mut end = m.BaseAddress as usize + m.RegionSize;
                for ranges in [&title, &pool, &twins] {
                    let i = ranges.partition_point(|r| r.0 <= va);
                    if i > 0 && va < ranges[i - 1].1 {
                        end = end.min(ranges[i - 1].1);
                    } else if let Some(next) = ranges.get(i) {
                        end = end.min(next.0);
                    }
                }
                region = (va, end, owner);
            }
            owner
        };
        w.bytes[owner as usize] += PAGE;
        if owner == Owner::PrivOther {
            *lumps.entry(region_base).or_default() += PAGE;
        }
        #[cfg(test)]
        if va >= lo && va < hi {
            w.probe[owner as usize] += PAGE;
        }
    }
    let _ = (lo, hi);
    w.lump_count = lumps.len();
    for (&base, &there) in &lumps {
        let class = match reserved(base) {
            r if r == 64 << 20 => 0,
            r if r >= 1 << 30 => 1,
            r if r >= 16 << 20 => 2,
            _ => 3,
        };
        w.lump_classes[class].0 += 1;
        w.lump_classes[class].1 += there;
    }
    let mut lumps: Vec<(usize, u64)> = lumps.into_iter().collect();
    lumps.sort_unstable_by_key(|l| std::cmp::Reverse(l.1));
    lumps.truncate(8);
    w.lumps = lumps;
    drop(buf);
    w.ms = t.elapsed().as_secs_f64() * 1000.0;
    Some(w)
}

/// The bytes reserved by the allocation at `base` (its regions, one after
/// the other), and whether its first region is write-watched memory of a
/// heap or a plain reservation is not asked: the size says enough.
fn reserved(base: usize) -> u64 {
    let (mut at, mut bytes) = (base, 0u64);
    for _ in 0..4096 {
        match query(at) {
            Some(m) if m.AllocationBase as usize == base && m.RegionSize != 0 => {
                bytes += m.RegionSize as u64;
                at = m.BaseAddress as usize + m.RegionSize;
            }
            _ => break,
        }
    }
    bytes
}

/// For the line: `priv_other`'s largest allocations, each as the MB of it
/// in the working set of the MB it reserves.
fn lumps_of(w: &Walk) -> String {
    let top: Vec<String> =
        w.lumps.iter().filter(|l| l.1 >= 16 << 20).map(|&(base, there)| format!("{} of {}", there >> 20, reserved(base) >> 20)).collect();
    let named: u64 = w.lumps.iter().map(|l| l.1).sum();
    let [c64, big, mid, small] = w.lump_classes;
    format!(
        "priv_other is {} allocations; the largest hold {} MB of it (MB in the working set of MB reserved: {}); by what \
         they reserve: {} of exactly 64 MiB hold {} MB, {} of 1 GiB or more hold {} MB, {} of 16 MiB up to 1 GiB hold \
         {} MB, {} smaller hold {} MB",
        w.lump_count,
        named >> 20,
        if top.is_empty() { "none of 16 MB or more".to_owned() } else { top.join(", ") },
        c64.0,
        c64.1 >> 20,
        big.0,
        big.1 >> 20,
        mid.0,
        mid.1 >> 20,
        small.0,
        small.1 >> 20
    )
}

/// One log line for a walk.
pub(crate) fn describe(w: &Walk) -> String {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut parts: Vec<(u64, &str)> = w.bytes.iter().copied().zip(NAMES).filter(|(b, _)| *b >= 1 << 20).collect();
    parts.sort_by_key(|p| std::cmp::Reverse(p.0));
    let list: Vec<String> = parts.iter().map(|(b, n)| format!("{n} {:.2}", gb(*b))).collect();
    format!(
        "{:.2} GB in the list (the counter says {:.2} to {:.2}; {:.2} of it pages of sections and images; private bytes \
         committed {:.2} GB): the title's {:.2} GB (and {:.2} GB the pool's pages again at the layer's own view), the \
         rest {:.2} GB; GB by owner: {}; walked in {:.0} ms",
        gb(w.pages * PAGE),
        gb(w.ws_before),
        gb(w.ws_after),
        gb(w.shared * PAGE),
        gb(w.private),
        gb(w.title()),
        gb(w.get(Owner::PoolView)),
        gb(w.total() - w.title() - w.get(Owner::PoolView)),
        list.join(", "),
        w.ms
    )
}

/// `BLACKBEBE_WS_WALK_SECS`: seconds between walks (60; 0: none).
fn every() -> u64 {
    static SECS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SECS.get_or_init(|| std::env::var("BLACKBEBE_WS_WALK_SECS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(60))
}

/// Starts the walk's thread, once (called at every sweep). `layer` gives
/// the layer's own counts for the line: what it knows it holds, to set
/// against what the walk finds.
pub(crate) fn start(layer: fn() -> String) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.load(Relaxed) || STARTED.swap(true, Relaxed) {
        return;
    }
    let secs = every();
    if secs == 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("blackbebe working-set walk".into()).spawn(move || {
        std::thread::sleep(FIRST_AFTER);
        loop {
            if let Some(w) = walk() {
                tracing::info!(
                    "working set by owner (BLACKBEBE_WS_WALK_SECS={secs}), frame {}: {}; {}; of priv_other, the title's own heap \
                     (XMemAlloc's default routine) holds {} MB alive; the layer's own counts: {}",
                    crate::frame::current(),
                    describe(&w),
                    lumps_of(&w),
                    TITLE_HEAP.load(Relaxed) >> 20,
                    layer()
                );
            }
            std::thread::sleep(std::time::Duration::from_secs(secs));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};

    const MIB: usize = 1 << 20;

    /// Commits `bytes` and writes every page of the first `touched`.
    fn alloc(bytes: usize, touched: usize, protect: u32) -> usize {
        // SAFETY: a fresh allocation of our own, written inside its bounds.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, protect).cast::<u8>();
            assert!(!p.is_null());
            for at in (0..touched).step_by(PAGE as usize) {
                p.add(at).write_volatile(1);
            }
            p as usize
        }
    }

    fn probe(at: usize, bytes: usize) -> Walk {
        walk_probing(at, at + bytes).expect("a walk")
    }

    fn only(w: &Walk, owner: Owner, bytes: usize) {
        for (i, name) in NAMES.iter().enumerate() {
            assert_eq!(w.probe[i], if i == owner as usize { bytes as u64 } else { 0 }, "{name}: {:?}", w.probe);
        }
    }

    #[test]
    fn every_page_has_one_owner_and_the_list_is_the_working_set() {
        let w = walk().expect("a walk");
        assert_eq!(w.total(), w.pages * PAGE);
        // Other threads of the test program move the working set meanwhile.
        let slack = 256 * MIB as u64;
        assert!(w.pages * PAGE + slack >= w.ws_before.min(w.ws_after), "{w:?}");
        assert!(w.pages * PAGE <= w.ws_before.max(w.ws_after) + slack, "{w:?}");
        assert!(w.get(Owner::ImgOurs) > 0 && w.get(Owner::Stacks) > 0 && w.get(Owner::Walker) > 0, "{w:?}");
        assert!(w.private > 0 && w.ms > 0.0);
    }

    #[test]
    fn the_titles_touched_pages_are_the_titles_and_untouched_ones_are_nobodys() {
        let at = alloc(64 * MIB, 24 * MIB, PAGE_READWRITE);
        // Not yet told of: private memory like any other.
        only(&probe(at, 64 * MIB), Owner::PrivOther, 24 * MIB);
        title_memory_reserved(at, 64 * MIB);
        only(&probe(at, 64 * MIB), Owner::TitlePrivate, 24 * MIB);
        title_memory_released(at);
        only(&probe(at, 64 * MIB), Owner::PrivOther, 24 * MIB);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn the_largest_private_allocation_is_named_with_what_it_reserves() {
        // (Large enough to be among the eight largest whatever the other
        // tests of this program hold at the moment.)
        let at = alloc(768 * MIB, 600 * MIB, PAGE_READWRITE);
        let w = walk().expect("a walk");
        let ours = w.lumps.iter().find(|l| l.0 == at).expect("among the largest");
        assert!((600 * MIB as u64..=601 * MIB as u64).contains(&ours.1), "{ours:?}");
        assert_eq!(reserved(at), 768 * MIB as u64);
        assert!(lumps_of(&w).contains("600 of 768"), "{}", lumps_of(&w));
        // SAFETY: our own allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_cpu_side_told_of_is_counted_by_its_name() {
        let at = alloc(32 * MIB, 8 * MIB, PAGE_READWRITE);
        twin_mapped(at, 32 * MIB);
        only(&probe(at, 32 * MIB), Owner::Twins, 8 * MIB);
        twin_gone(at);
        only(&probe(at, 32 * MIB), Owner::PrivOther, 8 * MIB);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_reservation_ends_where_it_was_said_to() {
        // One allocation, its first half the title's: the region the host
        // tells of runs over both halves.
        let at = alloc(32 * MIB, 32 * MIB, PAGE_READWRITE);
        title_memory_reserved(at, 16 * MIB);
        only(&probe(at, 16 * MIB), Owner::TitlePrivate, 16 * MIB);
        only(&probe(at + 16 * MIB, 16 * MIB), Owner::PrivOther, 16 * MIB);
        title_memory_released(at);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn write_combined_memory_outside_the_title_is_told_apart_and_inside_it_is_the_titles() {
        let outside = alloc(16 * MIB, 16 * MIB, PAGE_READWRITE | PAGE_WRITECOMBINE);
        let inside = alloc(16 * MIB, 8 * MIB, PAGE_READWRITE | PAGE_WRITECOMBINE);
        title_memory_reserved(inside, 16 * MIB);
        only(&probe(outside, 16 * MIB), Owner::D3dWc, 16 * MIB);
        only(&probe(inside, 16 * MIB), Owner::TitlePrivate, 8 * MIB);
        title_memory_released(inside);
        // SAFETY: our own allocations.
        unsafe {
            VirtualFree(outside as *mut _, 0, MEM_RELEASE);
            VirtualFree(inside as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn a_pool_section_seen_twice_is_counted_at_both_addresses_under_two_names() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, SEC_COMMIT};
        const BYTES: usize = 8 * MIB;
        // SAFETY: a page-file section of our own and two views of it, each
        // written or read inside its bounds, all released at the end.
        unsafe {
            let section =
                CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, BYTES as u32, std::ptr::null());
            assert!(!section.is_null());
            let whole = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BYTES);
            let shown = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BYTES);
            let (whole_at, shown_at) = (whole.Value as usize, shown.Value as usize);
            assert!(whole_at != 0 && shown_at != 0);
            for at in (0..BYTES).step_by(PAGE as usize) {
                (whole_at as *mut u8).add(at).write_volatile(1);
                assert_eq!((shown_at as *const u8).add(at).read_volatile(), 1);
            }
            // Before either is told of: a view of no file.
            only(&probe(whole_at, BYTES), Owner::MappedOther, BYTES);
            title_pool_view(whole_at, BYTES);
            title_memory_reserved(shown_at, BYTES);
            only(&probe(whole_at, BYTES), Owner::PoolView, BYTES);
            only(&probe(shown_at, BYTES), Owner::TitleViews, BYTES);
            title_memory_released(shown_at);
            POOL.lock().unwrap().remove(&whole_at);
            UnmapViewOfFile(whole);
            UnmapViewOfFile(shown);
            CloseHandle(section);
        }
    }

    /// By hand (`--ignored --nocapture`): what a walk over a large working
    /// set costs, and what a thread taking page faults meanwhile feels.
    #[test]
    #[ignore = "by hand: touches 6 GiB"]
    fn cost_of_a_walk_over_a_large_working_set() {
        use std::time::{Duration, Instant};
        let big = alloc(6144 * MIB, 6144 * MIB, PAGE_READWRITE);
        let stop = AtomicBool::new(false);
        let worst = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    let t = Instant::now();
                    // 256 fresh pages: 256 page faults.
                    let at = alloc(MIB, MIB, PAGE_READWRITE);
                    // SAFETY: our own allocation.
                    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                    worst.fetch_max(t.elapsed().as_micros() as u64, Relaxed);
                }
            });
            std::thread::sleep(Duration::from_secs(2));
            let calm = worst.swap(0, Relaxed);
            let mut walks = Vec::new();
            for _ in 0..3 {
                let w = walk().expect("a walk");
                walks.push((w.ms, w.pages * PAGE >> 20));
            }
            let during = worst.swap(0, Relaxed);
            stop.store(true, Relaxed);
            println!("walks (ms, MiB listed): {walks:?}; slowest 1 MiB of page faults on another thread: {calm} us with no walk, {during} us during the walks");
        });
        // SAFETY: our own allocation.
        unsafe { VirtualFree(big as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn the_line_names_the_largest_owners_first() {
        let mut w = Walk { pages: 3 << 18, ..Default::default() };
        w.bytes[Owner::TitlePrivate as usize] = 2 << 30;
        w.bytes[Owner::PrivOther as usize] = 1 << 30;
        let line = describe(&w);
        assert!(line.contains("3.00 GB in the list"), "{line}");
        assert!(line.contains("the title's 2.00 GB"), "{line}");
        assert!(line.contains("GB by owner: t_private 2.00, priv_other 1.00;"), "{line}");
    }
}
