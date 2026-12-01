//! The card passes that turn the title's ray-tracing structures into PC ones
//! (`blackbebe_gpu::rt`): structures in the console's node format, in a
//! stand-in for title memory by address (a directory and one numbered copy),
//! go through the leaves pass, the instances pass and the PC's builder; rays
//! traced against the result with a hand-written RayQuery shader must name
//! the triangle nodes and instance nodes the CPU reading of the same bytes
//! (`blackbebe_gpu::rtnative`) gives. Skipped without a device or `dxc.exe`.
//!
//! `cargo test --release -p blackbebe-gpu --test rt_native -- --nocapture --test-threads 1`
#![cfg(windows)]

use blackbebe_gpu::rt::{Bound, Item, Native};
use blackbebe_gpu::rtnative::{self, Memory};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

struct Rig {
    dev: ID3D12Device5,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    next: std::cell::Cell<u64>,
}

fn rig() -> Option<Rig> {
    // SAFETY: a device and queue of our own.
    unsafe {
        // RT_DEBUG=1: the PC's D3D12 debug layer checks every call; Rig::run fails on any error it stores.
        // RT_DEBUG=2: also GPU-based validation (resource states checked as the card runs the lists).
        let level = std::env::var("RT_DEBUG").unwrap_or_default();
        if level == "1" || level == "2" {
            let mut d: Option<ID3D12Debug1> = None;
            D3D12GetDebugInterface(&mut d).expect("the D3D12 debug layer (Graphics Tools)");
            let d = d.unwrap();
            d.EnableDebugLayer();
            d.SetEnableGPUBasedValidation(level == "2");
            println!("D3D12 debug layer on (GPU-based validation {})", level == "2");
        }
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
            println!("skipped: no device");
            return None;
        }
        let dev: ID3D12Device5 = dev?.cast().ok()?;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
        let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        Some(Rig { dev, queue, fence, next: std::cell::Cell::new(1) })
    }
}

impl Rig {
    /// Records with `f`, runs, waits.
    fn run<T>(&self, f: impl FnOnce(&ID3D12GraphicsCommandList4) -> T) -> T {
        // SAFETY: objects of our device; waited for before returning.
        unsafe {
            let alloc: ID3D12CommandAllocator = self.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 = self.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let r = f(&list);
            list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let n = self.next.get();
            self.next.set(n + 1);
            self.queue.Signal(&self.fence, n).unwrap();
            self.fence.SetEventOnCompletion(n, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let removed = self.dev.GetDeviceRemovedReason();
            assert!(removed.is_ok(), "device removed: {removed:?}");
            self.debug_messages();
            r
        }
    }
    /// The debug layer's stored messages (RT_DEBUG=1): printed; an error or corruption fails the test.
    fn debug_messages(&self) {
        let Ok(q) = self.dev.cast::<ID3D12InfoQueue>() else { return };
        let mut errors = 0;
        // SAFETY: the info queue of our device; each message read into a buffer of the size it reports.
        unsafe {
            for k in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(k, None, &mut len).is_err() {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                if q.GetMessage(k, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let text = std::ffi::CStr::from_ptr(m.pDescription as *const _).to_string_lossy();
                    println!("debug layer (severity {}, id {}): {text}", m.Severity.0, m.ID.0);
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                        errors += 1;
                    }
                }
            }
            q.ClearStoredMessages();
        }
        assert_eq!(errors, 0, "the D3D12 debug layer reported errors");
    }
    fn buffer(&self, heap: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a new resource of our device.
        unsafe { self.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc(bytes, flags), state, None, &mut r) }.unwrap();
        r.unwrap()
    }
}

fn desc(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default() }
}

const RQ: &str = r#"
#define RS "SRV(t0), SRV(t1), UAV(u0), RootConstants(num32BitConstants=1, b0)"
RaytracingAccelerationStructure tlas : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer outp : register(u0);
cbuffer C : register(b0) { uint count; };
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    float3 o = asfloat(rays.Load3(i * 16));
    RayDesc r;
    r.Origin = o; r.Direction = float3(0, 0, -1); r.TMin = 0.001; r.TMax = 100.0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) q.CommitNonOpaqueTriangleHit();
    }
    uint s = q.CommittedStatus();
    uint4 a = uint4(s, 0, 0xFFFFFFFF, 0xFFFFFFFF);
    uint4 b = uint4(0xFFFFFFFF, 0xFFFFFFFF, 0, 0);
    if (s == COMMITTED_TRIANGLE_HIT) {
        a = uint4(s, asuint(q.CommittedRayT()), q.CommittedInstanceIndex(), q.CommittedInstanceID());
        float2 bc = q.CommittedTriangleBarycentrics();
        b = uint4(q.CommittedPrimitiveIndex(), q.CommittedGeometryIndex(), asuint(bc.x), asuint(bc.y));
    }
    outp.Store4(i * 32, a);
    outp.Store4(i * 32 + 16, b);
}
"#;

struct Tracer {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// The PC `dxc.exe` (`BLACKBEBE_PC_DXC`, else the newest Windows SDK's).
fn dxc() -> Option<std::path::PathBuf> {
    let dxc = match std::env::var_os("BLACKBEBE_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => blackbebe_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    dxc.exists().then_some(dxc)
}

fn tracer(rig: &Rig) -> Option<Tracer> {
    let Some(dxc) = dxc() else {
        println!("skipped: no PC dxc.exe");
        return None;
    };
    let dir = tempfile::tempdir().unwrap();
    let (hlsl, out) = (dir.path().join("rq.hlsl"), dir.path().join("rq.dxil"));
    std::fs::write(&hlsl, RQ).unwrap();
    let status = std::process::Command::new(dxc).args(["-nologo", "-T", "cs_6_6", "-E", "main", "-Fo"]).arg(&out).arg(&hlsl).status().unwrap();
    assert!(status.success(), "the RayQuery shader compiles");
    let dxil = std::fs::read(out).unwrap();
    // SAFETY: objects of our device.
    unsafe {
        let root: ID3D12RootSignature = rig.dev.CreateRootSignature(0, &dxil).unwrap();
        let d = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() }, ..Default::default() };
        let pso = rig.dev.CreateComputePipelineState(&d).unwrap();
        drop(std::mem::ManuallyDrop::into_inner(d.pRootSignature));
        Some(Tracer { root, pso })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    status: u32,
    t: f32,
    instance_index: u32,
    instance_id: u32,
    primitive: u32,
    geometry: u32,
    bary: [f32; 2],
}

/// Traces rays from `origins` straight down (-z) against the PC TLAS at `tlas_va`.
fn trace(rig: &Rig, tr: &Tracer, tlas_va: u64, origins: &[[f32; 3]]) -> Vec<Hit> {
    let n = origins.len();
    let up = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, (16 * n) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let out = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, (32 * n) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, (32 * n) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: our buffers.
    unsafe {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).unwrap();
        for (k, o) in origins.iter().enumerate() {
            std::ptr::copy_nonoverlapping([o[0], o[1], o[2], 0.0].as_ptr(), (p as *mut f32).add(4 * k), 4);
        }
        up.Unmap(0, None);
    }
    rig.run(|l| unsafe {
        l.SetComputeRootSignature(&tr.root);
        l.SetPipelineState(&tr.pso);
        l.SetComputeRootShaderResourceView(0, tlas_va);
        l.SetComputeRootShaderResourceView(1, up.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        l.SetComputeRoot32BitConstants(3, 1, &(n as u32) as *const u32 as *const _, 0);
        l.Dispatch((n as u32).div_ceil(64), 1, 1);
        l.ResourceBarrier(&[barrier(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        l.CopyBufferRegion(&back, 0, &out, 0, (32 * n) as u64);
    });
    let words = read(&back, 8 * n);
    (0..n)
        .map(|k| {
            let w = &words[8 * k..8 * k + 8];
            Hit { status: w[0], t: f32::from_bits(w[1]), instance_index: w[2], instance_id: w[3], primitive: w[4], geometry: w[5], bary: [f32::from_bits(w[6]), f32::from_bits(w[7])] }
        })
        .collect()
}

fn barrier(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::ManuallyDrop::new(Some(r.clone())), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: from, StateAfter: to }) },
        ..Default::default()
    }
}

fn read(back: &ID3D12Resource, dwords: usize) -> Vec<u32> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a read-back buffer the GPU is done with.
    unsafe {
        back.Map(0, None, Some(&mut p)).unwrap();
        let v = std::slice::from_raw_parts(p as *const u32, dwords).to_vec();
        back.Unmap(0, None);
        v
    }
}


/// Title addresses of the two structures, a page each.
const TOP: u64 = 0x7_0001_0000;
const BOTTOM: u64 = 0x7_0002_0000;
/// Directory entries (`blackbebe_shader::emit::MEMORY_PAGES`).
const PAGES: usize = 1 << 21;

struct Bytes(Vec<u8>);

impl Bytes {
    fn put(&mut self, va: u64, words: &[u32]) {
        let at = (va - TOP) as usize;
        for (k, w) in words.iter().enumerate() {
            self.0[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

impl Memory for Bytes {
    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        let Some(at) = va.checked_sub(TOP) else { return false };
        let Some(from) = self.0.get(at as usize..at as usize + out.len()) else { return false };
        out.copy_from_slice(from);
        true
    }
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// The two structures as the title's builder leaves them; `z`: the height of
/// the bottom level's triangles.
fn structures(z: f32) -> Bytes {
    let mut m = Bytes(vec![0u8; 2 << 16]);
    // The bottom level: two triangle nodes from node 2; node 0 a pair, node 1 one triangle.
    let mut h = [0u32; 16];
    (h[0], h[1], h[3], h[12], h[13]) = (6 | 0x8000_0000, 8, 2, 4 << 3 | 4, 128);
    (h[7], h[8], h[9]) = (f(3.0), f(1.0), f(0.0));
    m.put(BOTTOM, &h);
    let v = |x: f32, y: f32| [f(x), f(y), f(z)];
    let mut n = [0u32; 16];
    for (k, p) in [v(0., 0.), v(1., 0.), v(0., 1.), v(1., 1.)].into_iter().enumerate() {
        n[3 * k..3 * k + 3].copy_from_slice(&p);
    }
    // Each triangle: I weighs its vertex 1, J its vertex 2.
    (n[12], n[13], n[14], n[15]) = (0x81, 7, 8, 0b1001 << 8 | 0b1001);
    m.put(BOTTOM + 128, &n);
    for (k, p) in [v(2., 0.), v(3., 0.), v(2., 1.), v(9., 9.)].into_iter().enumerate() {
        n[3 * k..3 * k + 3].copy_from_slice(&p);
    }
    (n[12], n[13]) = (1, 9);
    m.put(BOTTOM + 192, &n);
    // The top level: two instance nodes from node 4, its root at node 1.
    let mut h = [0u32; 16];
    (h[0], h[1], h[3], h[12], h[13]) = (6, 16, 2, 1 << 3 | 5, 256);
    (h[7], h[8], h[9]) = (f(30.0), f(30.0), f(1.0));
    m.put(TOP, &h);
    // Instance 0: stored = world + (-10, 0, 0), no rotation.
    let mut n = [0u32; 32];
    (n[12], n[14], n[15]) = (0x1000_0005, 0x8000_0000 | 4 << 3 | 4, (BOTTOM >> 8) as u32);
    n[16] = f(-10.0);
    m.put(TOP + 256, &n);
    // Instance 1: stored = 2 * world + (0, -40, 0), with rows.
    let mut n = [0u32; 32];
    (n[12], n[14], n[15]) = (0x2000_0006, 4 << 3 | 4, (BOTTOM >> 8) as u32);
    n[17] = f(-40.0);
    (n[19], n[23], n[27]) = (f(2.0), f(2.0), f(2.0));
    m.put(TOP + 384, &n);
    m
}

#[test]
fn the_title_s_structures_become_pc_structures_on_the_card() {
    let Some(rig) = rig() else { return };
    let Some(tr) = tracer(&rig) else { return };
    let dev: ID3D12Device = rig.dev.cast().unwrap();
    let mut native = match Native::new(&dev) {
        Ok(n) => n,
        Err(e) if e.contains("ray tracing tier") || e.contains("ID3D12Device5") => {
            println!("skipped: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    // Title memory by address: a directory with the two pages in copy 1, and the copies' run in a heap.
    let directory = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, 8 * PAGES as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let copy = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, 2 << 16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    let filled = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, 2 << 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    // SAFETY: objects of our device; mappings of our upload buffers.
    let heap: ID3D12DescriptorHeap = unsafe {
        let mut p = std::ptr::null_mut();
        directory.Map(0, None, Some(&mut p)).unwrap();
        for (page, start) in [(TOP >> 16, 0u32), (BOTTOM >> 16, 1 << 16)] {
            std::ptr::copy_nonoverlapping([1u32, start].as_ptr(), (p as *mut u32).add(2 * page as usize), 2);
        }
        directory.Unmap(0, None);
        let heap: ID3D12DescriptorHeap = rig.dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 8, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap();
        let step = rig.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        let raw = |elements: u32| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: elements, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } },
        };
        // Copy 0: none (a null view); copy 1: the buffer. (The rest of the run: null.)
        for k in 0..8 {
            rig.dev.CreateUnorderedAccessView(None, None, Some(&raw(1)), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + k * step });
        }
        rig.dev.CreateUnorderedAccessView(&copy, None, Some(&raw((2 << 16) / 4)), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + step });
        heap
    };
    let fill = |m: &Bytes| {
        // SAFETY: our buffers.
        unsafe {
            let mut p = std::ptr::null_mut();
            filled.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(m.0.as_ptr(), p as *mut u8, m.0.len());
            filled.Unmap(0, None);
        }
        rig.run(|l| unsafe { l.CopyBufferRegion(&copy, 0, &filled, 0, 2 << 16) });
    };
    // SAFETY: our objects.
    let at = unsafe { Bound { directory: directory.GetGPUVirtualAddress(), copies: heap.GetGPUDescriptorHandleForHeapStart() } };
    let m = structures(0.0);
    fill(&m);
    // What the CPU reads of the same bytes.
    let (top, bottom) = (rtnative::top(&m, TOP).unwrap(), rtnative::bottom(&m, BOTTOM).unwrap());
    assert_eq!((top.instances.len(), bottom.triangles, bottom.first), (2, 3, 2));
    let out = rig.run(|l| {
        // SAFETY: an open list.
        unsafe { l.SetDescriptorHeaps(&[Some(heap.clone())]) };
        native.record(l, &at, &[Item::Bottom { va: BOTTOM, triangles: 5, update: false }, Item::Top { va: TOP, instances: 2 }])
    });
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert_eq!(out.views.len(), 1);
    let (entry, pc_top) = out.views[0];
    assert_eq!((entry, pc_top), (0, native.top_at(0)));
    // The table's entry: the root node's address with its kind, the root's pointer, the first instance node.
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    let table = native.table().clone();
    rig.run(|l| unsafe { l.CopyBufferRegion(&back, 0, &table, 0, 256) });
    let words = read(&back, 8);
    assert_eq!(&words[4..8], &[top.key as u32, (top.key >> 32) as u32, top.root, top.first], "the table's entry");
    assert_eq!(&words[4..8], &[(TOP + 64) as u32 | 5, 7, 0xd, 4]);
    // Rays straight down from z = 5: (x, y) and what each meets.
    let cases: [((f32, f32), Option<(u32, u32, [f32; 2])>); 7] = [
        ((10.25, 0.25), Some((0, 0, [0.25, 0.25]))),
        ((10.75, 0.75), Some((0, 1, [0.5, 0.25]))),
        ((12.25, 0.25), Some((0, 2, [0.25, 0.25]))),
        // The second node has one triangle: nothing in the place of its other.
        ((12.75, 0.75), None),
        // Instance 1: stored = 2 * world + (0, -40, 0), so the triangles are half the size at y = 20.
        ((0.125, 20.125), Some((1, 0, [0.25, 0.25]))),
        ((1.125, 20.125), Some((1, 2, [0.25, 0.25]))),
        ((5.0, 5.0), None),
    ];
    let origins: Vec<[f32; 3]> = cases.iter().map(|c| [c.0.0, c.0.1, 5.0]).collect();
    let check = |hits: &[Hit], z: f32, what: &str| {
        for (k, (h, (at, want))) in hits.iter().zip(&cases).enumerate() {
            match want {
                None => assert_eq!(h.status, 0, "{what}: ray {k} at {at:?}: {h:?}"),
                Some((instance, primitive, bary)) => {
                    // The id: the bottom level's first triangle node.
                    assert_eq!((h.status, h.instance_index, h.primitive, h.instance_id), (1, *instance, *primitive, bottom.first), "{what}: ray {k} at {at:?}: {h:?}");
                    let scale = if *instance == 1 { 0.5 } else { 1.0 };
                    assert!((h.t - (5.0 - z * scale)).abs() < 1e-4, "{what}: ray {k}: T {}", h.t);
                    assert!((h.bary[0] - bary[0]).abs() < 1e-4 && (h.bary[1] - bary[1]).abs() < 1e-4, "{what}: ray {k}: weights {:?}", h.bary);
                }
            }
        }
    };
    let hits = trace(&rig, &tr, pc_top, &origins);
    check(&hits, 0.0, "built");
    println!("7 rays against the PC structures made on the card of the title's: instance node, triangle node and triangle, id, distance and weights as the CPU reading says");
    // The title moves the triangles and refits: the PC's structure is refitted in place.
    let moved = structures(1.0);
    fill(&moved);
    let before = native.bottom_at(BOTTOM);
    let out = rig.run(|l| {
        // SAFETY: an open list.
        unsafe { l.SetDescriptorHeaps(&[Some(heap.clone())]) };
        native.record(l, &at, &[Item::Bottom { va: BOTTOM, triangles: 5, update: true }, Item::Top { va: TOP, instances: 2 }])
    });
    assert!(out.refused.is_empty() && out.views.is_empty(), "{:?}", out.refused);
    assert_eq!((native.bottom_at(BOTTOM), native.stats.refits, native.stats.bottoms, native.stats.tops), (before, 1, 1, 2));
    let hits = trace(&rig, &tr, native.top_at(0), &origins);
    check(&hits, 1.0, "refitted");
    println!("after the title's refit: the same hits one unit nearer; stats {:?}", native.stats);

    // A bottom level top levels keep naming is kept: the title builds its
    // top level every frame, the bottom level once.
    let mut frames = |native: &mut Native, n: u32| {
        for _ in 0..n {
            native.tick(16);
            let out = rig.run(|l| {
                // SAFETY: an open list.
                unsafe { l.SetDescriptorHeaps(&[Some(heap.clone())]) };
                native.record(l, &at, &[Item::Top { va: TOP, instances: 2 }])
            });
            assert!(out.refused.is_empty(), "{:?}", out.refused);
        }
    };
    frames(&mut native, 500);
    assert_eq!((native.stats.given_up, native.bottom_at(BOTTOM)), (0, before), "named every frame: kept");
    check(&trace(&rig, &tr, native.top_at(0), &origins), 1.0, "500 frames on");
    // The title's top level names it no more (its instances are of nothing):
    // the PC's bottom level is given up, and its memory with it.
    let mut away = structures(1.0);
    for node in [256usize, 384] {
        away.0[node + 60..node + 64].fill(0);
    }
    fill(&away);
    let (held, pools) = (native.stats.structure_bytes, native.stats.pool_bytes);
    assert!(pools > 0);
    frames(&mut native, 500);
    assert_eq!((native.stats.given_up, native.bottom_at(BOTTOM)), (1, None), "named by nothing for 500 frames: given up");
    assert!(native.stats.structure_bytes < held, "{} of {held} bytes still held", native.stats.structure_bytes);
    // Its pool has nothing in it now: after a while the pool goes back to the card.
    frames(&mut native, 300);
    assert_eq!((native.stats.pools_released, native.stats.pool_bytes), (1, 0), "the empty pool is given back");
    assert!(trace(&rig, &tr, native.top_at(0), &origins).iter().all(|h| h.status == 0), "a top level of nothing: no hits");
    // Named again, with no build of it by the title: made again of what is
    // in title memory, and met by the same rays.
    fill(&moved);
    frames(&mut native, 120);
    assert_eq!(native.stats.made_again, 1, "{:?}", native.stats);
    assert!(native.bottom_at(BOTTOM).is_some());
    assert_eq!(native.stats.pool_bytes, pools, "a pool again for the one made again");
    check(&trace(&rig, &tr, native.top_at(0), &origins), 1.0, "made again");
    println!("kept while named (500 frames), given up when named by nothing ({} -> {} bytes), made again when named: stats {:?}", held, native.stats.structure_bytes, native.stats);
}
