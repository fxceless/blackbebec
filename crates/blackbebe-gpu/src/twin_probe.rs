//! By hand, on the card (no title): what the host makes of a CPU's side
//! that is never made resident. A copy in the card's memory keeps a CPU's
//! side in the PC's memory (`shadow::Card::staging`); with the submissions'
//! own sends (`host::send`) the card never reads it. This asks the host
//! what such a buffer costs while resident, and whether one left not
//! resident still serves the CPU.
//!
//! `cargo test --release -p blackbebe-gpu --lib twin_probe -- --ignored --nocapture`

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const MIB: u64 = 1 << 20;
const SIZE: u64 = 256 * MIB;

fn card() -> Option<(ID3D12Device, IDXGIAdapter3)> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        Some((device?, adapter))
    }
}

/// (the card's own memory in use, the PC's memory shared with it in use), MiB.
fn in_use(adapter: &IDXGIAdapter3) -> (u64, u64) {
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: out structures of the right kind.
    unsafe {
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local);
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared);
    }
    (local.CurrentUsage / MIB, shared.CurrentUsage / MIB)
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_PROPERTIES, flags: D3D12_HEAP_FLAGS, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, flags, &desc, state, None, &mut made) }.expect("a buffer");
    made.expect("a buffer")
}

/// The CPU's side as `Host::shared_buffer` makes it.
fn shared(device: &ID3D12Device, flags: D3D12_HEAP_FLAGS) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    buffer(device, heap, flags, SIZE, true, D3D12_RESOURCE_STATE_COMMON)
}

/// Of the pages of `[at, at + len)`: how many are in the working set, and
/// how many of those the host says are locked.
fn pages_there(at: usize, len: usize) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let n = len / 4096;
    // SAFETY: plain data.
    let mut all: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = vec![unsafe { std::mem::zeroed() }; n];
    for (i, e) in all.iter_mut().enumerate() {
        e.VirtualAddress = (at + i * 4096) as *mut _;
    }
    // SAFETY: our array and its size in bytes.
    unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), all.as_mut_ptr().cast(), (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) };
    // SAFETY: the flags word of each answer; bit 0 valid, bit 22 locked.
    let flags = |e: &PSAPI_WORKING_SET_EX_INFORMATION| unsafe { e.VirtualAttributes.Flags };
    (all.iter().filter(|e| flags(e) & 1 != 0).count(), all.iter().filter(|e| flags(e) & 1 != 0 && flags(e) >> 22 & 1 != 0).count())
}

fn trim() {
    use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: this process.
    unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
}

/// Fills `[data, data + SIZE)` with a pattern of `seed`, a dword a page and
/// the last dword.
fn fill(data: *mut u8, seed: u32) {
    // SAFETY: the mapping, SIZE bytes.
    unsafe {
        for at in (0..SIZE as usize).step_by(4096) {
            data.add(at).cast::<u32>().write_unaligned(seed ^ at as u32);
        }
        data.add(SIZE as usize - 4).cast::<u32>().write_unaligned(seed);
    }
}

fn holds(data: *const u8, seed: u32) -> bool {
    // SAFETY: the mapping, SIZE bytes.
    unsafe {
        (0..SIZE as usize).step_by(4096).all(|at| data.add(at).cast::<u32>().read_unaligned() == seed ^ at as u32)
            && data.add(SIZE as usize - 4).cast::<u32>().read_unaligned() == seed
    }
}

/// Copies `from` whole to a read-back buffer on the card's queue and says
/// whether what arrives is the pattern of `seed`.
fn card_reads(device: &ID3D12Device, from: &ID3D12Resource, seed: u32) -> bool {
    // SAFETY: plain objects; the list names live buffers; the read-back
    // mapping is read after the queue has run.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("queue");
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");
        let back = buffer(device, D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, SIZE, false, D3D12_RESOURCE_STATE_COPY_DEST);
        list.CopyBufferRegion(&back, 0, from, 0, SIZE);
        list.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("wait");
        windows::Win32::System::Threading::WaitForSingleObject(event, 20_000);
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).expect("map");
        let ok = holds(data.cast(), seed);
        back.Unmap(0, None);
        ok
    }
}

#[test]
#[ignore = "by hand, on the card"]
fn a_cpu_side_never_made_resident() {
    let Some((device, adapter)) = card() else {
        println!("no card");
        return;
    };
    let say = |what: &str, at: usize| {
        let (local, shared) = in_use(&adapter);
        let (there, locked) = pages_there(at, SIZE as usize);
        println!("{what}: card {local} MiB, PC memory shared with it {shared} MiB; of the buffer's pages {} MiB in the working set, {} MiB locked", there * 4096 >> 20, locked * 4096 >> 20);
        (shared, there * 4096 >> 20)
    };
    let (start, _) = say("start", 0x10000);

    // 1. As today: made resident, mapped, written.
    let a = shared(&device, D3D12_HEAP_FLAG_NONE);
    let mut pa = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours.
    unsafe { a.Map(0, None, Some(&mut pa)) }.expect("map resident");
    fill(pa.cast(), 0x1111_0000);
    let (resident, _) = say("resident, written", pa as usize);
    trim();
    let (_, resident_after_trim) = say("resident, after the working set was emptied", pa as usize);
    assert!(holds(pa.cast(), 0x1111_0000));

    // 2. Evicted: does the mapping still serve the CPU, and what is counted?
    let pageable: ID3D12Pageable = a.cast().expect("pageable");
    // SAFETY: a live resource of the device's.
    unsafe { device.Evict(&[Some(pageable.clone())]) }.expect("evict");
    let (evicted, _) = say("evicted", pa as usize);
    fill(pa.cast(), 0x2222_0000);
    assert!(holds(pa.cast(), 0x2222_0000), "the CPU reads back what it wrote while evicted");
    trim();
    let (_, evicted_after_trim) = say("evicted, written again, after the working set was emptied", pa as usize);
    assert!(holds(pa.cast(), 0x2222_0000), "and after its pages left the working set");
    // SAFETY: as above.
    unsafe { device.MakeResident(&[Some(pageable)]) }.expect("resident again");
    assert!(card_reads(&device, &a, 0x2222_0000), "the card reads what was written while evicted");
    say("resident again, read by the card", pa as usize);
    // SAFETY: mapped above.
    unsafe { a.Unmap(0, None) };
    drop(a);

    // 3. Never resident at all.
    let b = shared(&device, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT);
    let mut pb = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours.
    let mapped = unsafe { b.Map(0, None, Some(&mut pb)) };
    println!("never resident: Map says {mapped:?}, address {pb:p}");
    if mapped.is_ok() && !pb.is_null() {
        // As a shared buffer does, it begins as zeros (the copies rest on it).
        // SAFETY: the mapping, SIZE bytes.
        let zeros = unsafe { std::slice::from_raw_parts(pb.cast::<u64>().cast_const(), SIZE as usize / 8) }.iter().all(|w| *w == 0);
        assert!(zeros, "a buffer never made resident begins as zeros");
        println!("never resident: every byte of it reads 0 before the first write");
        fill(pb.cast(), 0x3333_0000);
        assert!(holds(pb.cast(), 0x3333_0000));
        let (never, _) = say("never resident, written", pb as usize);
        trim();
        let (_, never_after_trim) = say("never resident, after the working set was emptied", pb as usize);
        assert!(holds(pb.cast(), 0x3333_0000));
        let pageable: ID3D12Pageable = b.cast().expect("pageable");
        // SAFETY: a live resource of the device's.
        unsafe { device.MakeResident(&[Some(pageable)]) }.expect("resident at need");
        assert!(card_reads(&device, &b, 0x3333_0000), "the card reads it once it is made resident");
        println!(
            "SUMMARY: PC memory shared with the card: start {start}, resident {resident}, evicted {evicted}, never resident {never} MiB; \
             of {} MiB written, left in the working set after emptying it: resident {resident_after_trim}, evicted {evicted_after_trim}, never resident {never_after_trim} MiB",
            SIZE / MIB
        );
    }
}

/// By hand, with `typeperf "\Memory\Modified Page List Bytes" -si 1` beside
/// it: where a resident buffer's pages go when the working set is emptied,
/// and where an evicted one's go. Pages the host holds for the card cannot
/// join the modified list; pages it does not hold do.
#[test]
#[ignore = "by hand, on the card: 1 GiB"]
fn where_trimmed_pages_go() {
    const BIG: usize = 1 << 30;
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let touch = |p: *mut u8, v: u8| {
        // SAFETY: the mapping, BIG bytes.
        unsafe {
            for at in (0..BIG).step_by(4096) {
                p.add(at).write_volatile(v);
            }
        }
    };
    let stamp = |what: &str| {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        println!("{:02}:{:02} {what}", now / 60 % 60, now % 60);
    };
    let wait = |s| std::thread::sleep(std::time::Duration::from_secs(s));
    let a = buffer(&device, heap, D3D12_HEAP_FLAG_NONE, BIG as u64, true, D3D12_RESOURCE_STATE_COMMON);
    let mut p = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours.
    unsafe { a.Map(0, None, Some(&mut p)) }.expect("map");
    stamp("made resident, not written yet");
    wait(3);
    touch(p.cast(), 1);
    stamp("RESIDENT: written whole");
    wait(3);
    trim();
    stamp("RESIDENT: working set emptied");
    wait(5);
    let pageable: ID3D12Pageable = a.cast().expect("pageable");
    // SAFETY: a live resource of the device's.
    unsafe { device.Evict(&[Some(pageable)]) }.expect("evict");
    stamp("evicted");
    wait(3);
    touch(p.cast(), 2);
    stamp("EVICTED: written whole again");
    wait(3);
    trim();
    stamp("EVICTED: working set emptied");
    wait(5);
    // SAFETY: mapped above.
    unsafe { a.Unmap(0, None) };
    drop(a);
    stamp("the resident buffer is gone");
    wait(4);
    let b = buffer(&device, heap, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, BIG as u64, true, D3D12_RESOURCE_STATE_COMMON);
    let mut p = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours.
    unsafe { b.Map(0, None, Some(&mut p)) }.expect("map");
    stamp("NEVER RESIDENT: made and mapped, not written yet");
    wait(4);
    // A quarter of it, as a copy whose title buffer is mostly never read.
    // SAFETY: the mapping, BIG bytes.
    unsafe {
        for at in (0..BIG / 4).step_by(4096) {
            p.cast::<u8>().add(at).write_volatile(3);
        }
    }
    stamp("NEVER RESIDENT: a quarter written");
    wait(4);
    touch(p.cast(), 4);
    stamp("NEVER RESIDENT: written whole");
    wait(4);
    trim();
    stamp("NEVER RESIDENT: working set emptied");
    wait(6);
    // SAFETY: mapped above.
    unsafe { b.Unmap(0, None) };
    drop(b);
    stamp("end");
}

/// By hand, on the card: the system takes a high residency priority for the
/// kinds of object `host::keep_first` names (a buffer shaders write and a
/// render target, each with memory of its own).
#[test]
#[ignore = "by hand, on the card"]
fn the_card_takes_a_residency_priority() {
    // (The switch is read once: this test alone in its process, with it on.)
    // SAFETY: before any other thread of this test reads the environment.
    unsafe { std::env::set_var("BLACKBEBE_RESIDENCY_PRIORITY", "1") };
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    let default = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let written = buffer(&device, default, D3D12_HEAP_FLAG_NONE, 16 * MIB, true, D3D12_RESOURCE_STATE_COMMON);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1920,
        Height: 1080,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut target: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&default, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut target) }.expect("a target");
    let before = crate::host::KEPT_FIRST.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
    crate::host::keep_first(&device, &written);
    crate::host::keep_first(&device, &target.expect("a target"));
    let after = crate::host::KEPT_FIRST.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
    println!("priorities taken {}, refused {}", after[0] - before[0], after[1] - before[1]);
    assert_eq!((after[0] - before[0], after[1] - before[1]), (2, 0));
}

/// By hand, on the card: a CPU's side never made resident gives its pages
/// back when asked (`DiscardVirtualMemory`), takes writes again afterwards,
/// and the card reads what was written after it once it is made resident.
#[test]
#[ignore = "by hand, on the card"]
fn a_cpu_side_gives_its_pages_back() {
    use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    let free = || {
        // SAFETY: a structure of the size given, filled in by the call.
        let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        s.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        unsafe { GlobalMemoryStatusEx(&mut s) };
        s.ullAvailPhys / MIB
    };
    let b = shared(&device, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT);
    let mut p = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours.
    unsafe { b.Map(0, None, Some(&mut p)) }.expect("map");
    let before = free();
    fill(p.cast(), 0x4444_0000);
    let (there, _) = pages_there(p as usize, SIZE as usize);
    let written = free();
    let started = std::time::Instant::now();
    // SAFETY: the mapping, whole.
    let code = unsafe { DiscardVirtualMemory(p, SIZE as usize) };
    let took = started.elapsed();
    let (left, _) = pages_there(p as usize, SIZE as usize);
    let after = free();
    println!(
        "DiscardVirtualMemory says {code} in {took:?}; of the buffer's pages in the working set: {} MiB before, {} MiB after; the PC's available memory: {before} MiB, written {written}, given back {after}",
        there * 4096 >> 20,
        left * 4096 >> 20
    );
    assert_eq!(code, 0, "the host takes the call for this memory");
    assert_eq!(left, 0, "no page of it stays in the working set");
    // A part of it, on page lines, as a sweep would give back one copy's.
    fill(p.cast(), 0x5555_0000);
    // SAFETY: inside the mapping, on page lines.
    let code = unsafe { DiscardVirtualMemory(p.cast::<u8>().add(64 << 10).cast(), 32 << 20) };
    assert_eq!(code, 0);
    // Written again, whole: what the card reads is what was written last.
    fill(p.cast(), 0x6666_0000);
    assert!(holds(p.cast(), 0x6666_0000));
    let pageable: ID3D12Pageable = b.cast().expect("pageable");
    // SAFETY: a live resource of the device's.
    unsafe { device.MakeResident(&[Some(pageable)]) }.expect("resident");
    assert!(card_reads(&device, &b, 0x6666_0000), "the card reads what was written after the pages were given back");
    println!("written again and read by the card: right");
}

/// By hand, on the card: what a 64 MiB heap in the card's own memory adds
/// to this process's address space (a private region of its size?), and
/// how much of that is in the working set.
#[test]
#[ignore = "by hand, on the card"]
fn what_a_card_heap_adds_to_the_process() {
    use windows_sys::Win32::System::Memory::{MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    // Allocations of this process: base to (bytes reserved, private?).
    let regions = || {
        let mut all: std::collections::BTreeMap<usize, (u64, bool)> = std::collections::BTreeMap::new();
        let mut at = 0x10000usize;
        loop {
            // SAFETY: plain data filled in by the call.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a question about this process's own addresses.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            if !m.AllocationBase.is_null() {
                let e = all.entry(m.AllocationBase as usize).or_insert((0, m.Type == MEM_PRIVATE));
                e.0 += m.RegionSize as u64;
            }
            at = m.BaseAddress as usize + m.RegionSize;
        }
        all
    };
    let before = regions();
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: 64 * MIB,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&heap_desc, &mut heap) }.expect("a heap");
    let default = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let committed = buffer(&device, default, D3D12_HEAP_FLAG_NONE, 64 * MIB, true, D3D12_RESOURCE_STATE_COMMON);
    let after = regions();
    let mut new: Vec<(usize, u64, bool)> =
        after.iter().filter(|(base, _)| !before.contains_key(base)).map(|(&base, &(bytes, private))| (base, bytes, private)).collect();
    new.sort_unstable_by_key(|n| std::cmp::Reverse(n.1));
    println!("new allocations after one 64 MiB heap and one 64 MiB committed buffer on the card ({} in all):", new.len());
    for (base, bytes, private) in new.iter().take(8) {
        let (there, _) = pages_there(*base, (*bytes as usize).min(256 << 20));
        println!("  {base:#x}: {} MiB reserved, private {private}, {} MiB of it in the working set", bytes >> 20, there * 4096 >> 20);
    }
    drop((heap, committed));
}
