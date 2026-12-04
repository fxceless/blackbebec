//! By hand, on the card (no title): a buffer that has no memory of its own
//! (`CreateReservedResource`) and is given 64 KiB tiles of a heap one by
//! one (`UpdateTileMappings`), as a window of title memory outside buffers
//! could be. A window is 4 MiB of the PC's or the card's memory however
//! little of it the title has mapped or a draw reads (804 windows, 3,408 MB
//! in probe3 of 2026-11-30).
//!
//! Microsoft, "Uploading resources": reserved resources "can be mapped to a
//! "Direct GPU access to the GPU page
//! mappings via the Direct3D 12 tiled resources and page mapping extension
//! APIs": the console's own model for memory mapped 64 KiB at a time.
//!
//! What this asks the card:
//! - which tiled-resources tier it has (2 and more: a tile without memory
//!   reads zeros and drops writes);
//! - what a buffer without memory costs (the card's memory, the process's);
//! - whether tiles given one by one hold exactly what is copied into them,
//!   tiles never given read zeros, and a copy across given and not given
//!   tiles does no harm;
//! - whether a shader reads and writes it through its address like any
//!   buffer (root views are bound by address);
//! - whether two tiles given the same piece of the heap show the same
//!   bytes (one pool page shown at two title addresses);
//! - whether a tile taken back reads zeros again and its piece can go to
//!   another buffer;
//! - what a mapping call costs.
//!
//! `cargo test --release -p blackbebe-gpu --lib sparse_probe -- --ignored --nocapture`

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::*;

use crate::inplace::Rig;

const MIB: u64 = 1 << 20;
const TILE: u64 = 64 << 10;
/// A window's bytes, and its tiles.
const WINDOW: u64 = 4 * MIB;
const TILES: u32 = (WINDOW / TILE) as u32;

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

/// (the card's own memory in use, the PC's memory shared with it in use), KiB.
fn in_use(adapter: &IDXGIAdapter3) -> (u64, u64) {
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: out structures of the right kind.
    unsafe {
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local);
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared);
    }
    (local.CurrentUsage >> 10, shared.CurrentUsage >> 10)
}

/// The process's private bytes, KiB.
fn private_kb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.PagefileUsage as u64 >> 10
}

fn desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // As the card's side of a copy is made (`Host::uav_buffer`).
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn reserved(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; a buffer has no clear value.
    unsafe { device.CreateReservedResource(&desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut made)? };
    made.ok_or_else(windows::core::Error::empty)
}

fn heap(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Heap> {
    let mut made: Option<ID3D12Heap> = None;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&desc, &mut made)? };
    made.ok_or_else(windows::core::Error::empty)
}

/// Tiles `[tile, tile + count)` of `buffer` are given the heap's tiles from
/// `from` on, or with no heap are left without memory.
fn give(queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, tile: u32, count: u32, heap: Option<(&ID3D12Heap, u32)>) {
    let at = D3D12_TILED_RESOURCE_COORDINATE { X: tile, Y: 0, Z: 0, Subresource: 0 };
    let size = D3D12_TILE_REGION_SIZE { NumTiles: count, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
    let (flags, start) = match heap {
        Some((_, from)) => (D3D12_TILE_RANGE_FLAG_NONE, from),
        None => (D3D12_TILE_RANGE_FLAG_NULL, 0),
    };
    // SAFETY: a reserved buffer and a heap of the queue's device; one
    // region and one range, in values that live through the call.
    unsafe {
        queue.UpdateTileMappings(
            buffer,
            1,
            Some(&raw const at),
            Some(&raw const size),
            heap.map(|h| h.0),
            1,
            Some(&raw const flags),
            Some(&raw const start),
            Some(&raw const count),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

/// Bytes that say which tile they are of and where in it.
fn pattern(seed: u64, len: usize) -> Vec<u8> {
    (0..len as u64).map(|i| (seed.wrapping_mul(131) ^ i.wrapping_mul(2_654_435_761) >> 11) as u8 | 1).collect()
}

#[test]
#[ignore = "by hand, on the card"]
fn a_buffer_given_its_memory_tile_by_tile() {
    let Some((device, adapter)) = card() else {
        println!("no card");
        return;
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its own size.
    unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) }.expect("options");
    println!("tiled resources tier {}, resource heap tier {}", options.TiledResourcesTier.0, options.ResourceHeapTier.0);
    assert!(options.TiledResourcesTier.0 >= 2, "tiles without memory do not read zeros on this card");
    let mut rig = Rig::new(&device).expect("a rig");

    // What buffers without memory cost: 256 of 4 MiB (1 GiB of addresses).
    let (card0, shared0, private0) = (in_use(&adapter).0, in_use(&adapter).1, private_kb());
    let started = std::time::Instant::now();
    let many: Vec<ID3D12Resource> = (0..256).map(|_| reserved(&device, WINDOW).expect("a buffer without memory")).collect();
    let made_ms = started.elapsed().as_secs_f64() * 1000.0;
    let (card1, shared1, private1) = (in_use(&adapter).0, in_use(&adapter).1, private_kb());
    println!(
        "256 buffers of 4 MiB without memory: made in {made_ms:.1} ms ({:.3} ms each); the card's memory in use {card0} -> {card1} KiB, shared {shared0} -> {shared1} KiB, \
         the process's private bytes {private0} -> {private1} KiB ({} KiB each)",
        made_ms / 256.0,
        private1.saturating_sub(private0) / 256
    );
    let pool = heap(&device, 64 * MIB).expect("a heap for tiles");
    let (card2, private2) = (in_use(&adapter).0, private_kb());
    println!("a 64 MiB heap for their tiles: the card's memory in use {card1} -> {card2} KiB, private bytes {private1} -> {private2} KiB");

    let buffer = &many[0];
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    println!("a buffer without memory has the address {gpu:#x}; the next one {:#x}", unsafe { many[1].GetGPUVirtualAddress() });
    assert!(gpu != 0);

    // Tiles 3 and 10..12 are given (heap tiles 5 and 100..102); the rest never.
    give(rig.queue(), buffer, 3, 1, Some((&pool, 5)));
    give(rig.queue(), buffer, 10, 2, Some((&pool, 100)));
    let three = pattern(3, TILE as usize);
    let ten = pattern(10, 2 * TILE as usize);
    rig.store(buffer, 3 * TILE, &three).expect("a copy into a given tile");
    rig.store(buffer, 10 * TILE, &ten).expect("a copy into two given tiles");
    // A copy that begins in a tile never given and ends in a given one, as
    // a refresh of a range with unmapped pages would send it.
    let across = pattern(77, 3 * TILE as usize);
    rig.store(buffer, 8 * TILE, &across).expect("a copy across tiles given and not");
    let all = rig.fetch(buffer, 0, WINDOW as usize).expect("the whole buffer read");
    let tile = |n: u64, len: u64| &all[(n * TILE) as usize..((n + len) * TILE) as usize];
    let zeros = |bytes: &[u8]| bytes.iter().all(|&b| b == 0);
    assert!(tile(3, 1) == &three[..], "tile 3 holds what was copied into it");
    assert!(tile(10, 1) == &across[2 * TILE as usize..], "tile 10 holds the later copy's third tile");
    assert!(tile(11, 1) == &ten[TILE as usize..], "tile 11 holds the first copy");
    assert!(zeros(tile(0, 3)) && zeros(tile(4, 6)) && zeros(tile(12, u64::from(TILES) - 12)), "tiles never given read zeros");
    println!("given tiles hold their bytes; the {} tiles never given read zeros; a copy across both did no harm", TILES - 3);

    // A shader reads and writes through the buffer's address: tile 3's
    // third word becomes the sum of its first two.
    let (a, b) = (u32::from_le_bytes(three[0..4].try_into().unwrap()), u32::from_le_bytes(three[4..8].try_into().unwrap()));
    rig.shade(gpu + 3 * TILE).expect("a shader on a given tile");
    let got = rig.fetch(buffer, 3 * TILE, 12).expect("read");
    assert_eq!(u32::from_le_bytes(got[8..12].try_into().unwrap()), a.wrapping_add(b), "the shader's store is in tile 3");
    // On a tile never given: reads are zeros, the store is dropped, the device stands.
    rig.shade(gpu + 20 * TILE).expect("a shader on a tile without memory");
    assert!(zeros(&rig.fetch(buffer, 20 * TILE, 12).expect("read")));
    println!("a shader reads and writes a given tile through the buffer's address; on a tile without memory it reads zeros and its store is dropped");

    // One piece of the heap under two tiles, of this buffer and of another.
    give(rig.queue(), buffer, 30, 1, Some((&pool, 5)));
    give(rig.queue(), &many[1], 7, 1, Some((&pool, 5)));
    let again = rig.fetch(buffer, 30 * TILE, TILE as usize).expect("read");
    let other = rig.fetch(&many[1], 7 * TILE, TILE as usize).expect("read");
    let now = rig.fetch(buffer, 3 * TILE, TILE as usize).expect("read");
    assert!(again == now && other == now, "tiles given the same piece show the same bytes");
    println!("two more tiles (one in another buffer) given the same piece of the heap show tile 3's bytes");

    // Taken back: zeros again; the piece given to another buffer holds what is copied there.
    give(rig.queue(), buffer, 10, 2, None);
    assert!(zeros(&rig.fetch(buffer, 10 * TILE, 2 * TILE as usize).expect("read")), "tiles taken back read zeros");
    give(rig.queue(), &many[2], 0, 2, Some((&pool, 100)));
    let fresh = pattern(200, 2 * TILE as usize);
    rig.store(&many[2], 0, &fresh).expect("a copy");
    assert!(rig.fetch(&many[2], 0, 2 * TILE as usize).expect("read") == fresh);
    assert!(zeros(&rig.fetch(buffer, 10 * TILE, 2 * TILE as usize).expect("read")), "and stay zeros when their old piece is written through another buffer");
    println!("tiles taken back read zeros; their piece of the heap serves another buffer");

    // What a mapping call costs: 512 single tiles, one call each, then waited for.
    let started = std::time::Instant::now();
    for i in 0..512u32 {
        give(rig.queue(), &many[3 + (i / 64) as usize], i % 64, 1, Some((&pool, 200 + i)));
    }
    let called_ms = started.elapsed().as_secs_f64() * 1000.0;
    rig.run(|_| {}).expect("the queue runs after the mappings");
    let all_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!("512 calls of one tile each: {called_ms:.2} ms to call ({:.1} microseconds each), {all_ms:.2} ms until the queue had run them", called_ms * 1000.0 / 512.0);
    // And one call for a whole window.
    let started = std::time::Instant::now();
    give(rig.queue(), &many[20], 0, TILES, Some((&pool, 200)));
    rig.run(|_| {}).expect("the queue runs");
    println!("one call for 64 tiles: {:.2} ms with the wait", started.elapsed().as_secs_f64() * 1000.0);
    let (card3, private3) = (in_use(&adapter).0, private_kb());
    println!("after all of it: the card's memory in use {card3} KiB, private bytes {private3} KiB");
    // SAFETY: plain query.
    let removed = unsafe { device.GetDeviceRemovedReason() };
    assert!(removed.is_ok(), "the device was lost: {removed:?}");
}

/// The hidden run probe8 (2026-11-30): with every window a buffer given its
/// memory tile by tile, the card took 114 to 200 ms a frame where it had
/// taken 30 to 50 at the same draws. AMD (RDNA performance guide):
/// "Tiled/Sparse resources: We don't recommend them based on their
/// performance hit both on GPU and CPU." NVIDIA: "Align updates to tiles
/// resources at a 2-MB granularity". So: how fast do shaders READ 64 MiB,
/// scattered loads as vertex fetches are, out of
/// - an ordinary buffer in the card's memory,
/// - a buffer given one run of a heap's tiles in one call,
/// - a buffer given its tiles one by one, in an order all mixed up, from
///   two heaps (as windows get theirs from the pool),
/// - a buffer given its tiles in runs of 2 MiB (32 tiles), the runs mixed up,
/// - a buffer in the PC's memory that the card reads over the bus (what a
///   window without card room was)?
#[test]
#[ignore = "by hand, on the card"]
fn how_fast_shaders_read_it() {
    use windows::core::s;
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    let mut rig = Rig::new(&device).expect("a rig");
    const SIZE: u64 = 64 * MIB;
    const TILES_ALL: u32 = (SIZE / TILE) as u32;
    // Each of 64 x 16,384 threads loads 16 words from places spread over the buffer.
    const SOURCE: &str = "#define RS \"RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)\"\n\
        cbuffer C : register(b0) { uint words; };\n\
        ByteAddressBuffer from : register(t0);\n\
        RWByteAddressBuffer to : register(u0);\n\
        [RootSignature(RS)]\n\
        [numthreads(64, 1, 1)]\n\
        void main(uint3 id : SV_DispatchThreadID) {\n\
            uint at = id.x * 2654435761u;\n\
            uint sum = 0;\n\
            for (uint i = 0; i < 16; i++) { at = at * 1664525u + 1013904223u; sum += from.Load((at % words) * 4); }\n\
            if (id.x < 1024) to.Store(id.x * 4, sum);\n\
        }\n";
    let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1")).expect("cs");
    // SAFETY: plain creations and list commands on live objects.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root signature");
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .expect("pipeline");
        let committed = |kind: D3D12_HEAP_PROPERTIES, size: u64| -> ID3D12Resource {
            let mut made: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&kind, D3D12_HEAP_FLAG_NONE, &desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut made).expect("a buffer");
            made.expect("a buffer")
        };
        let on_card = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let in_pc = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let out = committed(on_card, 4096);
        let plain = committed(on_card, SIZE);
        let shared = committed(in_pc, SIZE);
        let (heap_a, heap_b) = (heap(&device, SIZE).expect("a heap"), heap(&device, SIZE).expect("a heap"));
        let one_run = reserved(&device, SIZE).expect("a buffer without memory");
        give(rig.queue(), &one_run, 0, TILES_ALL, Some((&heap_a, 0)));
        // Tile by tile, mixed up: tile i of the buffer gets heap tile (i * 389 + 7) mod 1024 of the other heap for odd i.
        let (heap_c, heap_d) = (heap(&device, SIZE).expect("a heap"), heap(&device, SIZE).expect("a heap"));
        let mixed = reserved(&device, SIZE).expect("a buffer without memory");
        for i in 0..TILES_ALL {
            let from = (i * 389 + 7) % TILES_ALL;
            give(rig.queue(), &mixed, i, 1, Some((if i % 2 == 0 { &heap_c } else { &heap_d }, from)));
        }
        // (Half of each of the two heaps is used by `mixed`; the test only reads.)
        let by_2mb = reserved(&device, SIZE).expect("a buffer without memory");
        for run in 0..TILES_ALL / 32 {
            let from = ((run * 13 + 5) % (TILES_ALL / 32)) * 32;
            give(rig.queue(), &by_2mb, run * 32, 32, Some((&heap_b, from)));
        }
        // The same bytes in each.
        let bytes = pattern(9, 4 * MIB as usize);
        for buffer in [&plain, &shared, &one_run, &mixed, &by_2mb] {
            for part in 0..SIZE / (4 * MIB) {
                rig.store(buffer, part * 4 * MIB, &bytes).expect("filled");
            }
        }
        let mut time = |rig: &mut Rig, what: &str, buffer: &ID3D12Resource| -> u32 {
            let gpu = buffer.GetGPUVirtualAddress();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let started = std::time::Instant::now();
                rig.run(|list| {
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRoot32BitConstant(0, (SIZE / 4) as u32, 0);
                    list.SetComputeRootShaderResourceView(1, gpu);
                    list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                    for _ in 0..8 {
                        list.Dispatch(16_384, 1, 1);
                    }
                })
                .expect("the dispatches ran");
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
            }
            let sum = rig.fetch(&out, 0, 4).expect("read");
            let sum = u32::from_le_bytes(sum[..4].try_into().unwrap());
            println!("{what}: {best:.2} ms for 134 million scattered loads (thread 0's sum {sum:#x})");
            sum
        };
        let a = time(&mut rig, "an ordinary buffer in the card's memory", &plain);
        let b = time(&mut rig, "a buffer given one run of a heap's tiles", &one_run);
        let c = time(&mut rig, "a buffer given its tiles one by one, mixed up, from two heaps", &mixed);
        let d = time(&mut rig, "a buffer given its tiles in runs of 2 MiB, mixed up", &by_2mb);
        let e = time(&mut rig, "a buffer in the PC's memory, read over the bus", &shared);
        assert!(a == b && a == c && a == d && a == e, "every buffer holds the same bytes");
        assert!(device.GetDeviceRemovedReason().is_ok(), "the device was lost");
    }
}

/// Every message the validation layer kept, worst first: (severity, text).
fn messages(info: &ID3D12InfoQueue) -> Vec<(i32, String)> {
    let mut out = Vec::new();
    // SAFETY: messages read into buffers of the size asked for.
    unsafe {
        for i in 0..info.GetNumStoredMessages() {
            let mut size = 0;
            if info.GetMessage(i, None, &mut size).is_err() {
                continue;
            }
            let mut buffer = vec![0u64; size.div_ceil(8)];
            let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if info.GetMessage(i, Some(message), &mut size).is_err() {
                continue;
            }
            let m = &*message;
            let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
            out.push((m.Severity.0, String::from_utf8_lossy(text).trim_end_matches(char::from(0)).to_owned()));
        }
        info.ClearStoredMessages();
    }
    out.sort();
    out
}

fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed interface pointer, not released by the barrier.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Direct3D 11 did not let a tiled buffer be a vertex, index or constant
/// buffer ("NOT supported: _CONSTANT_BUFFER, _VERTEX_BUFFER ..., _INDEX_BUFFER",
/// tiled-resource-creation-parameters), and Microsoft's "Uploading
/// resources" says of Direct3D 12's reserved resources that their
/// capabilities "are currently unchanged from Direct3D 11". Windows are
/// what draws take vertices, indices and constants from. So, with the
/// validation layer on: one indexed draw whose vertex buffer, index buffer
/// and root constant buffer all lie in a buffer without memory of its own,
/// in one tile given to it; the picture it makes; what the layer says; the
/// same draw from a tile without memory; how fast the card reads such a
/// buffer against an ordinary one; and what taking tiles back costs.
#[test]
#[ignore = "by hand, on the card"]
fn a_draw_takes_vertices_indices_and_constants_from_it() {
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::{Interface, s};
    let mut layer: Option<ID3D12Debug> = None;
    // SAFETY: plain query; the layer is enabled before the device is made.
    let validated = unsafe { D3D12GetDebugInterface(&mut layer) }.is_ok() && layer.is_some();
    if let Some(layer) = &layer {
        // SAFETY: before the device of this test is made.
        unsafe { layer.EnableDebugLayer() };
    }
    println!("validation layer: {}", if validated { "on" } else { "NOT THERE (nothing below is validated)" });
    let Some((device, _)) = card() else {
        println!("no card");
        return;
    };
    let info: Option<ID3D12InfoQueue> = device.cast().ok();
    let mut rig = Rig::new(&device).expect("a rig");
    let buffer = reserved(&device, WINDOW).expect("a buffer without memory");
    let pool = heap(&device, 64 * MIB).expect("a heap");
    give(rig.queue(), &buffer, 5, 1, Some((&pool, 9)));
    // SAFETY: a live buffer.
    let base = unsafe { buffer.GetGPUVirtualAddress() } + 5 * TILE;
    // The tile: three corners of a triangle over the whole target at 256,
    // their indices at 1024, a colour at 4096.
    let mut tile = vec![0u8; TILE as usize];
    let corners: [f32; 6] = [-1.0, -1.0, -1.0, 3.0, 3.0, -1.0];
    for (i, c) in corners.iter().enumerate() {
        tile[256 + i * 4..260 + i * 4].copy_from_slice(&c.to_le_bytes());
    }
    for (i, n) in [0u16, 1, 2].iter().enumerate() {
        tile[1024 + i * 2..1026 + i * 2].copy_from_slice(&n.to_le_bytes());
    }
    let colour: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    for (i, c) in colour.iter().enumerate() {
        tile[4096 + i * 4..4100 + i * 4].copy_from_slice(&c.to_le_bytes());
    }
    rig.store(&buffer, 5 * TILE, &tile).expect("the tile filled");

    const SOURCE: &str = "#define RS \"RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), CBV(b0)\"\n\
        cbuffer C : register(b0) { float4 colour; };\n\
        [RootSignature(RS)] float4 vs(float2 p : POSITION) : SV_Position { return float4(p, 0, 1); }\n\
        [RootSignature(RS)] float4 ps() : SV_Target { return colour; }\n";
    let vs = crate::host::compile(SOURCE, s!("vs"), s!("vs_5_1")).expect("vs");
    let ps = crate::host::compile(SOURCE, s!("ps"), s!("ps_5_1")).expect("ps");
    const SIDE: u32 = 8;
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let target_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    // SAFETY: plain creations with descriptions that live through the calls;
    // list commands name live objects; mappings are read after the queue ran.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).expect("root signature");
        let element = D3D12_INPUT_ELEMENT_DESC {
            SemanticName: s!("POSITION"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        };
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        let mut pipeline = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(&vs),
            PS: code(&ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, ..Default::default() },
            InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: &raw const element, NumElements: 1 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pipeline.RTVFormats[0] = format;
        pipeline.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pipeline).expect("pipeline");
        let mut target: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &target_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut target,
            )
            .expect("a target");
        let target = target.expect("a target");
        let views: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .expect("a view heap");
        let rtv = views.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        device.GetCopyableFootprints(&target_desc, 0, 1, 0, Some(&mut layout), None, None, Some(&mut total));
        let mut back: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..desc(total) },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )
            .expect("a readback buffer");
        let back = back.expect("a readback buffer");
        // One draw from `from` (the address of a tile), and the target read back.
        let draw = |rig: &mut Rig, from: u64, first: bool| -> Vec<[u8; 4]> {
            rig.run(|list| {
                if !first {
                    list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                }
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pso);
                list.RSSetViewports(&[D3D12_VIEWPORT { Width: SIDE as f32, Height: SIDE as f32, MaxDepth: 1.0, ..Default::default() }]);
                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.IASetVertexBuffers(0, Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: from + 256, SizeInBytes: 24, StrideInBytes: 8 }]));
                list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: from + 1024, SizeInBytes: 6, Format: DXGI_FORMAT_R16_UINT }));
                list.SetGraphicsRootConstantBufferView(0, from + 4096);
                list.DrawIndexedInstanced(3, 1, 0, 0, 0);
                list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: layout },
                };
                let of = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&target),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &of, None);
            })
            .expect("the draw ran");
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).expect("map");
            let pitch = layout.Footprint.RowPitch as usize;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>().cast_const(), total as usize);
            let pixels = (0..SIDE as usize)
                .flat_map(|y| (0..SIDE as usize).map(move |x| (y, x)))
                .map(|(y, x)| bytes[y * pitch + x * 4..y * pitch + x * 4 + 4].try_into().unwrap())
                .collect();
            back.Unmap(0, None);
            pixels
        };
        let pixels = draw(&mut rig, base, true);
        let wanted = [64u8, 128, 191, 255];
        let right = pixels.iter().filter(|p| p.iter().zip(&wanted).all(|(a, b)| a.abs_diff(*b) <= 1)).count();
        println!(
            "a draw with its vertex buffer, index buffer and root constant buffer in a given tile: {right} of {} pixels have the colour ({:?})",
            pixels.len(),
            pixels[0]
        );
        // From a tile without memory: vertices, indices and colour read zeros; the device stands.
        let empty = draw(&mut rig, base + 20 * TILE, false);
        let drawn = empty.iter().filter(|p| **p != [0, 0, 0, 0]).count();
        println!("the same draw from a tile without memory: {drawn} pixels drawn; the device: {:?}", device.GetDeviceRemovedReason());
        // How fast the card reads it: 64 MiB with every tile given against an ordinary buffer.
        let big = reserved(&device, 64 * MIB).expect("a buffer without memory");
        let tiles = heap(&device, 64 * MIB).expect("a heap");
        give(rig.queue(), &big, 0, 1024, Some((&tiles, 0)));
        let plain = {
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc(64 * MIB),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
                .expect("a buffer");
            made.expect("a buffer")
        };
        let (a, b) = (rig.copy_ms(&big, 64 * MIB).expect("copy"), rig.copy_ms(&plain, 64 * MIB).expect("copy"));
        println!("the card copies 64 MiB out of a buffer given tile by tile in {a:.2} ms, out of an ordinary one in {b:.2} ms");
        // What taking tiles back costs (NVIDIA: "Avoid explicit unmap calls ... It forces the driver to iterate over all mappings").
        let started = std::time::Instant::now();
        for i in 0..256u32 {
            give(rig.queue(), &big, i * 4, 1, None);
        }
        let called = started.elapsed().as_secs_f64() * 1000.0;
        rig.run(|_| {}).expect("the queue runs");
        println!(
            "256 single tiles taken back: {called:.2} ms to call ({:.1} microseconds each), {:.2} ms until the queue had run them",
            called * 1000.0 / 256.0,
            started.elapsed().as_secs_f64() * 1000.0
        );
        let started = std::time::Instant::now();
        give(rig.queue(), &big, 0, 1024, None);
        rig.run(|_| {}).expect("the queue runs");
        println!("1,024 tiles taken back in one call: {:.2} ms with the wait", started.elapsed().as_secs_f64() * 1000.0);
        let said = info.as_ref().map(messages).unwrap_or_default();
        let bad = said.iter().filter(|m| m.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0).count();
        println!("the validation layer said {} things, {bad} of them warnings or worse:", said.len());
        for (severity, text) in said.iter().take(12) {
            println!("  [{severity}] {text}");
        }
        assert!(device.GetDeviceRemovedReason().is_ok(), "the device was lost");
        assert_eq!(right, pixels.len(), "the draw read its vertices, indices and constants from the tile");
        assert_eq!(drawn, 0, "nothing is drawn from a tile without memory");
        assert!(!validated || said.iter().all(|m| m.0 > D3D12_MESSAGE_SEVERITY_ERROR.0), "the validation layer objects");
    }
}

fn validated_device() -> Option<(ID3D12Device, bool, Option<ID3D12InfoQueue>)> {
    use windows::core::Interface;
    let mut layer: Option<ID3D12Debug> = None;
    let validated = unsafe { D3D12GetDebugInterface(&mut layer) }.is_ok() && layer.is_some();
    if let Some(layer) = &layer {
        unsafe { layer.EnableDebugLayer() };
    }
    let (device, _) = card()?;
    let info: Option<ID3D12InfoQueue> = device.cast().ok();
    Some((device, validated, info))
}

#[test]
#[ignore]
fn sparse_tile_compaction_preserves_bytes_with_zero_debug_errors() {
    let Some((device, validated, info)) = validated_device() else {
        println!("no card");
        return;
    };
    let mut rig = Rig::new(&device).expect("a queue");
    unsafe {
        let victim = heap(&device, 4 * MIB).expect("victim heap");
        let dst = heap(&device, 4 * MIB).expect("dst heap");
        let buf = reserved(&device, 4 * MIB).expect("reserved buf");
        let scratch = reserved(&device, 4 * MIB).expect("reserved scratch");
        give(rig.queue(), &buf, 3, 1, Some((&victim, 0)));
        let pattern: Vec<u8> = (0..TILE as usize).map(|i| ((i * 73 + 19) ^ (i >> 8)) as u8).collect();
        let up = {
            let mut d = desc(TILE);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &d,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut r,
                )
                .expect("upload");
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).expect("map");
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), p.cast(), pattern.len());
            r.Unmap(0, None);
            r
        };
        let rb = {
            let mut d = desc(TILE);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &d,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut r,
                )
                .expect("readback");
            r.unwrap()
        };
        rig.run(|list| {
            list.CopyBufferRegion(&buf, 3 * TILE, &up, 0, TILE);
        })
        .expect("seed");
        give(rig.queue(), &scratch, 0, 1, Some((&dst, 5)));
        rig.run(|list| {
            list.CopyBufferRegion(&scratch, 0, &buf, 3 * TILE, TILE);
        })
        .expect("compact copy");
        give(rig.queue(), &buf, 3, 1, Some((&dst, 5)));
        give(rig.queue(), &scratch, 0, 1, None);
        drop(victim);
        rig.run(|list| {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        pResourceAfter: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
            list.CopyBufferRegion(&rb, 0, &buf, 3 * TILE, TILE);
        })
        .expect("readback");
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).expect("map rb");
        let got = std::slice::from_raw_parts(p.cast::<u8>(), pattern.len()).to_vec();
        rb.Unmap(0, None);
        let said = info.as_ref().map(messages).unwrap_or_default();
        for (sev, text) in &said {
            println!("  [{sev}] {text}");
        }
        assert_eq!(got, pattern, "compacted tile bytes must match bit-for-bit");
        assert!(device.GetDeviceRemovedReason().is_ok(), "device must not be removed");
        assert!(!validated || said.iter().all(|m| m.0 > D3D12_MESSAGE_SEVERITY_ERROR.0), "validation layer errors");
        println!("sparse tile compaction verified: 65,536/65,536 bytes exact, 0 validation errors");
    }
}

#[test]
#[ignore]
fn rt_static_blas_compacts_with_zero_debug_errors() {
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;
    let Some((device, validated, info)) = validated_device() else {
        println!("no card");
        return;
    };
    let dev5: ID3D12Device5 = device.cast().expect("ID3D12Device5");
    let mut rig = Rig::new(&device).expect("a queue");
    unsafe {
        let tris = 1024u32;
        let verts = tris * 3;
        let vb_bytes = u64::from(verts) * 12;
        let vb = {
            let mut d = desc(vb_bytes.next_multiple_of(256));
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut r: Option<ID3D12Resource> = None;
            dev5.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut r,
            )
            .expect("vb");
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).expect("map vb");
            let f = std::slice::from_raw_parts_mut(p.cast::<f32>(), (verts * 3) as usize);
            for t in 0..tris as usize {
                let x = (t % 32) as f32;
                let y = (t / 32) as f32;
                let base = t * 9;
                f[base..base + 9].copy_from_slice(&[x, y, 0.0, x + 0.5, y, 0.0, x, y + 0.5, 0.1]);
            }
            r.Unmap(0, None);
            r
        };
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: verts,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb.GetGPUVirtualAddress(), StrideInBytes: 12 },
                },
            },
        };
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
                    | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0,
            ),
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geom },
        };
        let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        dev5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut pre);
        let mk = |bytes: u64, heap_ty: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let mut d = desc(bytes.max(256).next_multiple_of(256));
            d.Flags = flags;
            let mut r: Option<ID3D12Resource> = None;
            dev5.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, state, None, &mut r)
                .expect("buf");
            r.unwrap()
        };
        let src_as = mk(pre.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        let scratch = mk(pre.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let pb_uav = mk(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let pb_rb = mk(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        rig.run(|list| {
            let list4: ID3D12GraphicsCommandList4 = list.cast().expect("list4");
            let pb = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: pb_uav.GetGPUVirtualAddress(),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            }];
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: src_as.GetGPUVirtualAddress(),
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                Some(&pb),
            );
            list.ResourceBarrier(&[
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
                },
                transition(&pb_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&pb_rb, 0, &pb_uav, 0, 16);
        })
        .expect("build blas");
        let mut p = std::ptr::null_mut();
        pb_rb.Map(0, None, Some(&mut p)).expect("map pb");
        let compacted = (p as *const u64).read_unaligned();
        pb_rb.Unmap(0, None);
        println!(
            "RT BLAS compaction on 1024 tris: prebuild={} bytes -> compacted={} bytes ({:.1}% saved)",
            pre.ResultDataMaxSizeInBytes,
            compacted,
            100.0 * (1.0 - compacted as f64 / pre.ResultDataMaxSizeInBytes as f64)
        );
        assert!(compacted > 0 && compacted <= pre.ResultDataMaxSizeInBytes);
        let dst_as = mk(compacted, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        rig.run(|list| {
            let list4: ID3D12GraphicsCommandList4 = list.cast().expect("list4");
            list4.CopyRaytracingAccelerationStructure(
                dst_as.GetGPUVirtualAddress(),
                src_as.GetGPUVirtualAddress(),
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
        })
        .expect("compact copy");
        let said = info.as_ref().map(messages).unwrap_or_default();
        for (sev, text) in &said {
            println!("  [{sev}] {text}");
        }
        assert!(device.GetDeviceRemovedReason().is_ok(), "device must not be removed");
        assert!(!validated || said.iter().all(|m| m.0 > D3D12_MESSAGE_SEVERITY_ERROR.0), "validation layer errors");
    }
}
