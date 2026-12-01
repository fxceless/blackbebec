//! By hand, on the card (no title): small textures placed at multiples of
//! 4 KiB in a block, back to back, as `pool::texture` places them with
//! `BLACKBEBE_POOL_SMALL=1`. The launcher's settings turn that off (every
//! texture on a 64 KiB multiple, up to 60 KiB lost for each small one)
//! since two device losses of 2026-11-25 in "256x256, block-compressed, 7
//! levels, placed at a 4 KiB multiple that is no 64 KiB one ... read by the
//! card the moment its slot was made", whose cause was not proven.
//!
//! Microsoft's documentation of resource descriptions: "Textures with UNKNOWN layout
//! without MSAA and without render-target nor depth-stencil flags may be
//! created with 4KB Alignment"; "If the number of tiles is equal to or less
//! than 16, then the application can create a 4KB aligned resource. So, a
//! mipped tex2d array of any array size and any number of mip levels can be
//! 4KB, as long as the width and height are small enough".
//!
//! What this asks the card: with such textures cut one right after the other
//! out of one block, does every level of every one hold exactly the bytes
//! copied into it (none runs past its piece into the next), and does the
//! device stand?
//!
//! `cargo test --release -p blackbebe-gpu --lib small_probe -- --ignored --nocapture`

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

fn card() -> Option<ID3D12Device> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        device
    }
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }
        .expect("a buffer");
    made.expect("a buffer")
}

fn texture_desc(size: u32, levels: u16, format: DXGI_FORMAT, alignment: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: alignment,
        Width: u64::from(size),
        Height: size,
        DepthOrArraySize: 1,
        MipLevels: levels,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    }
}

fn of(resource: &ID3D12Resource, level: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed interface pointer, not released by the location.
        pResource: unsafe { std::mem::transmute_copy(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
    }
}

fn at(resource: &ID3D12Resource, mut footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT, base: u64) -> D3D12_TEXTURE_COPY_LOCATION {
    footprint.Offset += base;
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed interface pointer, not released by the location.
        pResource: unsafe { std::mem::transmute_copy(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
    }
}

/// `count` textures of one kind cut back to back out of one block from
/// `first` on, each filled with bytes of its own and read back; how many
/// bytes came back other than they went in, with what the host said of
/// size and alignment.
fn back_to_back(device: &ID3D12Device, what: &str, size: u32, levels: u16, format: DXGI_FORMAT, count: usize, first: u64) -> u64 {
    const BLOCK: u64 = 64 << 20;
    let small = texture_desc(size, levels, format, u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT));
    // SAFETY: plain queries and creations; every list command names live
    // objects, and the mappings are read after the queue has run.
    unsafe {
        let info = device.GetResourceAllocationInfo(0, &[small]);
        let wide = device.GetResourceAllocationInfo(0, &[texture_desc(size, levels, format, 0)]);
        println!(
            "{what}: at 4 KiB the host asks {} bytes on a {} byte line; at the default {} bytes on a {} byte line",
            info.SizeInBytes, info.Alignment, wide.SizeInBytes, wide.Alignment
        );
        if info.SizeInBytes == u64::MAX || info.Alignment != u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
            println!("{what}: the host does not place this kind at 4 KiB");
            return 0;
        }
        let step = info.SizeInBytes.next_multiple_of(info.Alignment);
        assert!(first + step * count as u64 <= BLOCK);
        let mut heap: Option<ID3D12Heap> = None;
        device
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: BLOCK,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                },
                &mut heap,
            )
            .expect("a block");
        let heap = heap.expect("a block");
        let n = usize::from(levels);
        let mut layouts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let (mut rows, mut row_bytes, mut total) = (vec![0u32; n], vec![0u64; n], 0u64);
        device.GetCopyableFootprints(&small, 0, u32::from(levels), 0, Some(layouts.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
        let total = total.next_multiple_of(512);
        let up = buffer(device, D3D12_HEAP_TYPE_UPLOAD, total * count as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, total * count as u64, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut data = std::ptr::null_mut();
        up.Map(0, None, Some(&mut data)).expect("map");
        let bytes = std::slice::from_raw_parts_mut(data.cast::<u8>(), (total * count as u64) as usize);
        // Every byte says which texture it is of and where in it.
        for (i, b) in bytes.iter_mut().enumerate() {
            let t = i as u64 / total;
            *b = (t.wrapping_mul(131) ^ (i as u64).wrapping_mul(2_654_435_761) >> 13) as u8;
        }
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("queue");
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");
        let mut textures = Vec::with_capacity(count);
        for t in 0..count {
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreatePlacedResource(&heap, first + step * t as u64, &small, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
                .expect("a texture in the block");
            let made = made.expect("a texture in the block");
            // Read by the card the moment it is made: filled and read back
            // in the same list.
            for level in 0..n {
                list.CopyTextureRegion(&of(&made, level as u32), 0, 0, 0, &at(&up, layouts[level], total * t as u64), None);
            }
            textures.push(made);
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = textures
            .iter()
            .map(|t| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(t),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            })
            .collect();
        list.ResourceBarrier(&barriers);
        for (t, texture) in textures.iter().enumerate() {
            for level in 0..n {
                list.CopyTextureRegion(&at(&back, layouts[level], total * t as u64), 0, 0, 0, &of(texture, level as u32), None);
            }
        }
        list.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("wait");
        windows::Win32::System::Threading::WaitForSingleObject(event, 30_000);
        let removed = device.GetDeviceRemovedReason();
        assert!(removed.is_ok(), "{what}: the device was lost: {removed:?}");
        let mut read = std::ptr::null_mut();
        back.Map(0, None, Some(&mut read)).expect("map");
        let came = std::slice::from_raw_parts(read.cast::<u8>().cast_const(), (total * count as u64) as usize);
        let (mut wrong, mut compared) = (0u64, 0u64);
        for t in 0..count {
            for level in 0..n {
                let base = (total * t as u64 + layouts[level].Offset) as usize;
                for row in 0..rows[level] as usize {
                    let from = base + row * layouts[level].Footprint.RowPitch as usize;
                    let len = row_bytes[level] as usize;
                    compared += len as u64;
                    wrong += bytes[from..from + len].iter().zip(&came[from..from + len]).filter(|(a, b)| a != b).count() as u64;
                }
            }
        }
        println!(
            "{what}: {count} textures cut every {step} bytes from offset {first:#x} of one block, {compared} bytes read back, {wrong} of them wrong; device {:?}",
            device.GetDeviceRemovedReason()
        );
        wrong
    }
}

#[test]
#[ignore = "by hand, on the card"]
fn small_textures_back_to_back_at_four_kib_hold_their_own_bytes() {
    let Some(device) = card() else {
        println!("no card");
        return;
    };
    let mut wrong = 0;
    for round in 0..3 {
        // The kind of the two losses of 2026-11-25: 256x256, 7 levels, the
        // first of 32 KiB, at an offset that is a 4 KiB multiple and no
        // 64 KiB one.
        wrong += back_to_back(&device, &format!("round {round}: 256x256 BC1, 7 levels"), 256, 7, DXGI_FORMAT_BC1_UNORM, 600, 0x40_6000);
        // The next size up that still fits the rule, with its whole chain.
        wrong += back_to_back(&device, &format!("round {round}: 256x256 BC7, 9 levels"), 256, 9, DXGI_FORMAT_BC7_UNORM, 400, 0x3fe_6000 & 0xff_f000);
        // One level alone, as the copies of the levels viewed alone are.
        wrong += back_to_back(&device, &format!("round {round}: 128x128 BC7, 1 level"), 128, 1, DXGI_FORMAT_BC7_UNORM, 1500, 0x1000);
        wrong += back_to_back(&device, &format!("round {round}: 64x64 BC3, 1 level"), 64, 1, DXGI_FORMAT_BC3_UNORM, 3000, 0x2000);
        wrong += back_to_back(&device, &format!("round {round}: 16x16 RGBA8, 1 level"), 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 3000, 0x3000);
    }
    assert_eq!(wrong, 0);
}

/// By hand, on the card: is a block of the card's memory in the PC's RAM as
/// well once the card has written it full? One 64 MiB block, every texture
/// in it filled by copies on the card's queue; then how much of the block's
/// private region in this process is in the working set.
#[test]
#[ignore = "by hand, on the card"]
fn a_block_the_card_has_filled_and_the_pcs_ram() {
    use windows_sys::Win32::System::Memory::{MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(device) = card() else {
        println!("no card");
        return;
    };
    let regions = || {
        let mut all: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
        let mut at = 0x10000usize;
        loop {
            // SAFETY: plain data filled in by the call.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a question about this process's own addresses.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            if !m.AllocationBase.is_null() && m.Type == MEM_PRIVATE {
                *all.entry(m.AllocationBase as usize).or_default() += m.RegionSize as u64;
            }
            at = m.BaseAddress as usize + m.RegionSize;
        }
        all
    };
    let there = |base: usize, bytes: usize| {
        let n = bytes / 4096;
        // SAFETY: plain data.
        let mut all: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = vec![unsafe { std::mem::zeroed() }; n];
        for (i, e) in all.iter_mut().enumerate() {
            e.VirtualAddress = (base + i * 4096) as *mut _;
        }
        // SAFETY: our array and its size in bytes.
        unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), all.as_mut_ptr().cast(), (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) };
        // SAFETY: the flags word of each answer; bit 0: in the working set.
        all.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() * 4096 >> 20
    };
    let before = regions();
    // 3,900 textures of 16 KiB: 61 MiB of one block written by the card.
    let wrong = back_to_back(&device, "a block written full", 128, 1, DXGI_FORMAT_BC7_UNORM, 3900, 0);
    assert_eq!(wrong, 0);
    // (`back_to_back` has let go of its block by now: the same again, kept.)
    let after = regions();
    let gone: Vec<_> = before.iter().filter(|(b, _)| !after.contains_key(b)).collect();
    let _ = gone;
    // A block kept alive while it is looked at.
    // SAFETY: plain creations; the list names live objects.
    unsafe {
        let mut heap: Option<ID3D12Heap> = None;
        device
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 64 << 20,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                },
                &mut heap,
            )
            .expect("a block");
        let heap = heap.expect("a block");
        let with = regions();
        let new: Vec<(usize, u64)> = with.iter().filter(|(b, _)| !after.contains_key(b)).map(|(&b, &n)| (b, n)).collect();
        println!("the block's own regions in this process: {:?}", new.iter().map(|(b, n)| format!("{b:#x}+{} MiB", n >> 20)).collect::<Vec<_>>());
        let desc = texture_desc(2048, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 16 << 20, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut data = std::ptr::null_mut();
        up.Map(0, None, Some(&mut data)).expect("map");
        std::ptr::write_bytes(data.cast::<u8>(), 0x5a, 16 << 20);
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut layout), None, None, None);
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("queue");
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");
        let mut kept = Vec::new();
        for i in 0..4u64 {
            let mut made: Option<ID3D12Resource> = None;
            device.CreatePlacedResource(&heap, i * (16 << 20), &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made).expect("a texture");
            let made = made.expect("a texture");
            list.CopyTextureRegion(&of(&made, 0), 0, 0, 0, &at(&up, layout, 0), None);
            kept.push(made);
        }
        list.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("wait");
        windows::Win32::System::Threading::WaitForSingleObject(event, 30_000);
        std::thread::sleep(std::time::Duration::from_secs(2));
        for (base, bytes) in &new {
            println!("after the card wrote all 64 MiB of the block: region {base:#x}+{} MiB has {} MiB in the working set", bytes >> 20, there(*base, *bytes as usize));
        }
        drop(kept);
    }
}

/// By hand, on the card: does card memory made the way the layer makes it
/// (`host::not_resident`: created not resident, then `MakeResident`) leave
/// its bytes in the PC's RAM as well? A 64 MiB block and a 64 MiB buffer
/// shaders write, each made resident at creation and each made not resident
/// first; then how much of each one's private region is in the working set,
/// at once, and after the working set was emptied.
#[test]
#[ignore = "by hand, on the card"]
fn card_memory_made_resident_afterwards_and_the_pcs_ram() {
    use windows_sys::Win32::System::Memory::{MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::{K32EmptyWorkingSet, K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(device) = card() else {
        println!("no card");
        return;
    };
    let regions = || {
        let mut all: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
        let mut at = 0x10000usize;
        loop {
            // SAFETY: plain data filled in by the call.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a question about this process's own addresses.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            if !m.AllocationBase.is_null() && m.Type == MEM_PRIVATE {
                *all.entry(m.AllocationBase as usize).or_default() += m.RegionSize as u64;
            }
            at = m.BaseAddress as usize + m.RegionSize;
        }
        all
    };
    let there = |base: usize, bytes: usize| {
        let n = bytes / 4096;
        // SAFETY: plain data.
        let mut all: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = vec![unsafe { std::mem::zeroed() }; n];
        for (i, e) in all.iter_mut().enumerate() {
            e.VirtualAddress = (base + i * 4096) as *mut _;
        }
        // SAFETY: our array and its size in bytes.
        unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), all.as_mut_ptr().cast(), (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) };
        // SAFETY: the flags word of each answer; bit 0: in the working set.
        all.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() * 4096 >> 20
    };
    let free = || {
        // SAFETY: a structure of the size given, filled in by the call.
        let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        s.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        unsafe { GlobalMemoryStatusEx(&mut s) };
        s.ullAvailPhys >> 20
    };
    const SIZE: u64 = 64 << 20;
    for (what, flags, afterwards) in [
        ("resident at creation", D3D12_HEAP_FLAG_NONE, false),
        ("created not resident, then MakeResident (as the layer does)", D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, true),
    ] {
        let (before, ram) = (regions(), free());
        // SAFETY: plain creations and residency calls on live objects.
        unsafe {
            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: SIZE,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | flags,
                    },
                    &mut heap,
                )
                .expect("a block");
            let heap = heap.expect("a block");
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SIZE,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut written: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, flags, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut written)
                .expect("a buffer");
            let written = written.expect("a buffer");
            if afterwards {
                let a: ID3D12Pageable = heap.cast().expect("pageable");
                let b: ID3D12Pageable = written.cast().expect("pageable");
                device.MakeResident(&[Some(a), Some(b)]).expect("resident");
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            let with = regions();
            let new: Vec<(usize, u64)> = with.iter().filter(|(b, _)| !before.contains_key(b)).map(|(&b, &n)| (b, n)).collect();
            let now: Vec<String> = new.iter().map(|(b, n)| format!("{} of {} MiB", there(*b, *n as usize), n >> 20)).collect();
            let ram_now = free();
            K32EmptyWorkingSet(GetCurrentProcess());
            std::thread::sleep(std::time::Duration::from_millis(500));
            let emptied: Vec<String> = new.iter().map(|(b, n)| format!("{} of {} MiB", there(*b, *n as usize), n >> 20)).collect();
            println!("{what}: in the working set {now:?}; the PC's available memory {ram} -> {ram_now} MiB; after the working set was emptied {emptied:?}, available {} MiB", free());
            drop((heap, written));
        }
    }
}
