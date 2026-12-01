//! The PC ray-tracing builder on the card: build descriptions as the title
//! writes them are built through `blackbebe_gpu::rtpc`, then traced with a
//! hand-written PC RayQuery shader and every hit checked against the known
//! geometry. No window, no game. Skipped without a device or a PC `dxc.exe`.
//!
//! Title-like memory here is one upload buffer (the CPU writes it, the card
//! reads it); title GPU addresses are TITLE + offset into it. Console
//! acceleration-structure addresses are arbitrary 256-aligned numbers: keys.
//!
//! `cargo test --release -p blackbebe-gpu --test rt_build -- --nocapture --test-threads 1`
//! (`RT_DEBUG=1`: under the debug layer; `2`: with GPU-based validation.)
#![cfg(windows)]

use blackbebe_gpu::rtpc::{self, Builder, TitleMemory, Window};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const SIZE: usize = 128 << 20;
const TITLE: u64 = 0x3_0000_0000;

// Console acceleration-structure addresses (keys).
const BLAS_A: u64 = 0x5_0000_0100;
const BLAS_B: u64 = 0x5_0000_2200;
const TLAS: u64 = 0x5_0010_0000;
const BLAS_AC: u64 = 0x5_0020_0300;
const TLAS2: u64 = 0x5_0030_0000;
const UNKNOWN: u64 = 0x5_0FFF_FF00;
const INSTANCES: u32 = 1000;
const MASKED: u32 = 777;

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

/// The title's memory: an upload buffer the CPU writes and the card reads, and a bump allocator in it.
struct Title {
    cpu: *mut u8,
    pc: u64,
    used: std::cell::Cell<u64>,
    _buf: ID3D12Resource,
}

impl TitleMemory for Title {
    fn window(&self, va: u64) -> Option<Window> {
        (va >= TITLE && va < TITLE + SIZE as u64).then_some(Window { title: TITLE, pc: self.pc, bytes: SIZE as u64 })
    }
}

impl Title {
    fn new(rig: &Rig) -> Title {
        let buf = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, SIZE as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        // SAFETY: our upload buffer, kept mapped for the test.
        let pc = unsafe {
            buf.Map(0, None, Some(&mut p)).unwrap();
            buf.GetGPUVirtualAddress()
        };
        Title { cpu: p as *mut u8, pc, used: std::cell::Cell::new(0), _buf: buf }
    }
    /// Copies `bytes` into title memory (256-aligned); its title GPU address.
    fn put<T: Copy>(&self, data: &[T]) -> u64 {
        let n = std::mem::size_of_val(data);
        let at = self.used.get().next_multiple_of(256);
        assert!(at as usize + n <= SIZE);
        // SAFETY: inside our block.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.cpu.add(at as usize), n) };
        self.used.set(at + n as u64);
        TITLE + at
    }
    fn write<T: Copy>(&self, va: u64, data: &[T]) {
        // SAFETY: inside our block (callers pass addresses from put).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.cpu.add((va - TITLE) as usize), std::mem::size_of_val(data)) };
    }
    fn read_u64(&self, va: u64) -> u64 {
        // SAFETY: inside our block.
        unsafe { (self.cpu.add((va - TITLE) as usize) as *const u64).read_unaligned() }
    }
    fn cpu_of(&self, va: u64) -> Option<*mut u8> {
        // SAFETY: inside our block.
        (va >= TITLE && va < TITLE + SIZE as u64).then(|| unsafe { self.cpu.add((va - TITLE) as usize) })
    }
}

/// A GEOMETRY_DESC (56 bytes) of triangles as the title writes it.
#[allow(clippy::too_many_arguments)]
fn triangles(flags: u32, transform: u64, ifmt: u32, vfmt: u32, ic: u32, vc: u32, ib: u64, vb: u64, stride: u64) -> [u64; 7] {
    [(flags as u64) << 32, transform, ifmt as u64 | (vfmt as u64) << 32, ic as u64 | (vc as u64) << 32, ib, vb, stride]
}

/// A BATCHED_DESC2 (80 bytes) as the title writes it: ExtraOptions filled with junk (ignored on the PC) and a
/// bogus scratch address (the PC uses its own).
#[allow(clippy::too_many_arguments)]
fn batched(dest: u64, ty: u32, flags: u32, n: u32, descs: u64, source: u64, post: &[[u64; 2]]) -> [u64; 10] {
    [dest, ty as u64 | (flags as u64) << 32, n as u64, descs, source, 0xBAD0_0000_0001, post.len() as u64, if post.is_empty() { 0 } else { post.as_ptr() as u64 }, 0xDEAD_BEEF_DEAD_BEEF, 0x1234_5678_9ABC_DEF0]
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

/// The rays per instance, in instance-local (x, y), and what each hits in BLAS A and in BLAS B (geometry,
/// primitive, z of the surface, barycentrics); None = a miss.
type Expect = Option<(u32, u32, f32, [f32; 2])>;
fn rays() -> [((f32, f32), Expect, Expect); 5] {
    [
        ((0.75, 0.25), Some((0, 0, 0.0, [0.5, 0.25])), Some((0, 0, -1.0, [0.5, 0.25]))),
        ((0.25, 0.75), Some((0, 1, 0.0, [0.25, 0.5])), Some((0, 1, -1.0, [0.25, 0.5]))),
        ((2.75, 0.25), Some((0, 2, 0.0, [0.5, 0.25])), None),
        ((0.75, 2.25), Some((1, 0, 0.5, [0.5, 0.25])), None),
        ((1.5, 0.5), None, None),
    ]
}

fn offset(i: u32) -> (f32, f32) {
    ((i % 40) as f32 * 4.0, (i / 40) as f32 * 4.0)
}

/// Every ray of every instance checked; `b_z` is BLAS B's surface height now. The number of hits.
fn check(hits: &[Hit], b_z: f32, what: &str) -> usize {
    let mut hit_count = 0;
    let mut k = 0;
    for i in 0..INSTANCES {
        for (_, a, b) in rays() {
            let h = hits[k];
            k += 1;
            let want = if i == MASKED { None } else if i % 2 == 0 { a } else { b.map(|(g, p, _, bc)| (g, p, b_z, bc)) };
            match want {
                None => assert_eq!(h.status, 0, "{what}: instance {i} ray {}: expected a miss, got {h:?}", (k - 1) % 5),
                Some((g, p, z, bc)) => {
                    assert_eq!((h.status, h.instance_index, h.instance_id, h.geometry, h.primitive), (1, i, 0x10000 + 3 * i, g, p), "{what}: instance {i} ray {}: {h:?}", (k - 1) % 5);
                    assert!((h.t - (10.0 - z)).abs() < 1e-5, "{what}: instance {i}: T {} expected {}", h.t, 10.0 - z);
                    assert!((h.bary[0] - bc[0]).abs() < 1e-5 && (h.bary[1] - bc[1]).abs() < 1e-5, "{what}: instance {i}: barycentrics {:?} expected {bc:?}", h.bary);
                    hit_count += 1;
                }
            }
        }
    }
    hit_count
}

fn origins() -> Vec<[f32; 3]> {
    let mut v = Vec::new();
    for i in 0..INSTANCES {
        let (tx, ty) = offset(i);
        for ((x, y), _, _) in rays() {
            v.push([tx + x, ty + y, 10.0]);
        }
    }
    v
}

/// 1,000 INSTANCE_DESCs as the title writes them: console BLAS addresses (even A or `even_blas`, odd B, one
/// unknown), console TAPU flags 0x40 / 0xC0 and the bits the PC reads as OMM flags (0x10/0x20) set.
fn instances(even_blas: u64) -> Vec<[u32; 16]> {
    (0..INSTANCES)
        .map(|i| {
            let (tx, ty) = offset(i);
            let blas = if i == MASKED { UNKNOWN } else if i % 2 == 0 { even_blas } else { BLAS_B };
            let flags: u32 = (if i % 3 == 0 { 0xC0 } else { 0x40 }) | if i % 5 == 0 { 0x4 } else { 0 } | if i % 7 == 0 { 0x30 } else { 0 };
            [1f32.to_bits(), 0, 0, tx.to_bits(), 0, 1f32.to_bits(), 0, ty.to_bits(), 0, 0, 1f32.to_bits(), 0, (0x10000 + 3 * i) | 0xFF << 24, (i & 0xFFFFFF) | flags << 24, blas as u32, (blas >> 32) as u32]
        })
        .collect()
}

/// The PC instance buffer the pass wrote for the TLAS keyed `tlas`: each instance's flags, mask and BLAS address
/// checked, and the per-instance "unknown" dwords counted.
fn check_instances(rig: &Rig, b: &Builder, tlas: u64, title: &[[u32; 16]], even: u64) -> usize {
    let a = b.lookup(tlas).unwrap();
    let (ib, n) = a.instances.clone().unwrap();
    let bytes = 68 * n as u64;
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    rig.run(|l| unsafe {
        l.ResourceBarrier(&[barrier(&ib, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        l.CopyBufferRegion(&back, 0, &ib, 0, bytes);
        l.ResourceBarrier(&[barrier(&ib, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
    });
    let w = read(&back, 17 * n as usize);
    let mut unknown = 0;
    for i in 0..n as usize {
        let pc = &w[16 * i..16 * i + 16];
        let t = &title[i];
        assert_eq!(&pc[..12], &t[..12], "instance {i}: transform copied");
        let flag_byte = (t[13] >> 24) as u8;
        assert_eq!(pc[13] >> 24, rtpc::pc_instance_flags(flag_byte) as u32, "instance {i}: flags");
        assert_eq!(pc[13] & 0xFFFFFF, t[13] & 0xFFFFFF, "instance {i}: contribution");
        let blas = pc[14] as u64 | (pc[15] as u64) << 32;
        let u = w[16 * n as usize + i];
        if i as u32 == MASKED {
            assert_eq!((pc[12] >> 24, u), (0, 1), "the unknown BLAS instance has mask 0");
            assert_ne!(blas, 0, "it points at the PC's stand-in structure");
        } else {
            let want = b.pc_address(if i % 2 == 0 { even } else { BLAS_B }).unwrap();
            assert_eq!((pc[12], blas, u), (t[12], want, 0), "instance {i}: id/mask and PC BLAS address");
        }
        unknown += u as usize;
    }
    unknown
}

#[test]
fn title_builds_become_pc_structures_that_trace_exactly() {
    let Some(rig) = rig() else { return };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a feature query.
    unsafe { rig.dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &mut o5 as *mut _ as *mut _, std::mem::size_of_val(&o5) as u32) }.unwrap();
    println!("PC ray tracing tier {}", o5.RaytracingTier.0);
    let title = Title::new(&rig);
    let dev: ID3D12Device = rig.dev.cast().unwrap();
    let mut b = Builder::new(&dev).expect("the builder");
    let Some(tr) = tracer(&rig) else { return };

    // BLAS A: geometry 0 = two unit quads (R16 indices, stride 12); geometry 1 = one quad (R32 indices, stride
    // 16) through a Transform3x4 (y + 2, z + 0.5). Geometry flags: OPAQUE plus a bit the PC does not have.
    let va0: [f32; 24] = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 2., 0., 0., 3., 0., 0., 3., 1., 0., 2., 1., 0.];
    let ia0: [u16; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let va1: [f32; 16] = [0., 0., 0., 9., 1., 0., 0., 9., 1., 1., 0., 9., 0., 1., 0., 9.];
    let ia1: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let xf: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 2., 0., 0., 1., 0.5];
    let (vb0, ib0, vb1, ib1, xfa) = (title.put(&va0), title.put(&ia0), title.put(&va1), title.put(&ia1), title.put(&xf));
    let r32g32b32 = DXGI_FORMAT_R32G32B32_FLOAT.0 as u32;
    // geometry 0's 16-bit indices as the title passes them (R16_TYPELESS 53, run 149), built as R16_UINT.
    let geoms_a = [triangles(0x1 | 0x80, 0, 53, r32g32b32, 12, 8, ib0, vb0, 12), triangles(0x1, xfa, 42, r32g32b32, 6, 4, ib1, vb1, 16)];
    // BLAS B: one non-indexed quad at z = -1 (6 vertices), ALLOW_UPDATE.
    let vb_b_data = |z: f32| -> [f32; 18] { [0., 0., z, 1., 0., z, 1., 1., z, 0., 0., z, 1., 1., z, 0., 1., z] };
    let vbb = title.put(&vb_b_data(-1.0));
    let geoms_b = [triangles(0x1, 0, 0, r32g32b32, 0, 6, 0, vbb, 12)];
    let inst = instances(BLAS_A);
    let inst_va = title.put(&inst);
    let post_va = title.put(&[0u64; 4]);
    let post_a = [[post_va, 0], [post_va + 16, 3]]; // COMPACTED_SIZE, CURRENT_SIZE
    let dehydrate = rtpc::CONSOLE_DEHYDRATE;
    let batch1 = [
        batched(BLAS_A, 1, 0x2 | 0x4 | dehydrate, 2, geoms_a.as_ptr() as u64, 0, &post_a),
        batched(BLAS_B, 1, 0x1 | dehydrate, 1, geoms_b.as_ptr() as u64, 0, &[]),
        batched(TLAS, 0, 0x1 | 0x4 | dehydrate, INSTANCES, inst_va, 0, &[]),
    ];
    let t0 = std::time::Instant::now();
    let out = rig.run(|l| unsafe { b.build_batched2(l, 3, batch1.as_ptr() as *const u8, &title) });
    println!("batch 1 (2 BLAS + 1 TLAS of {INSTANCES} instances, one call): recorded and run in {:.2} ms; refused {:?}", t0.elapsed().as_secs_f64() * 1e3, out.refused);
    assert!(out.refused.is_empty());
    assert_eq!((out.blas, out.tlas, out.writes.len()), (2, 1, 2));
    for w in &out.writes {
        rtpc::apply_write(w, |va| title.cpu_of(va)).unwrap();
    }
    let (compacted, current) = (title.read_u64(post_va), title.read_u64(post_va + 16));
    let a_size = b.lookup(BLAS_A).unwrap().size;
    println!("BLAS A: PC structure {a_size} bytes; the PC wrote into title memory: compacted size {compacted}, current size {current}");
    assert!(compacted > 0 && compacted <= a_size && current > 0 && current <= a_size);
    for (k, key) in [BLAS_A, BLAS_B, TLAS].iter().enumerate() {
        let a = b.lookup(*key).unwrap();
        println!("  console {key:#x} -> PC {:#x} ({} bytes, {:?}, flags {:#x})", a.gpu_va, a.size, a.kind, a.flags);
        assert_eq!(a.flags, [0x6, 0x1, 0x5][k], "DEHYDRATE stripped");
    }
    assert_eq!(check_instances(&rig, &b, TLAS, &inst, BLAS_A), 1, "exactly the one unknown BLAS is masked");
    let o = origins();
    let hits = trace(&rig, &tr, b.pc_address(TLAS).unwrap(), &o);
    let n = check(&hits, -1.0, "first build");
    println!("traced {} rays against the PC TLAS: {n} hits, every hit T / instance index / InstanceID / geometry / primitive / barycentrics as expected; the masked instance never hit", o.len());

    // COMPACT copy (the title's mode 1) of A to a new console address, read with the size the PC wrote; a second
    // TLAS whose even instances point at the compacted copy traces the same.
    rig.run(|l| b.copy(l, BLAS_AC, BLAS_A, 1)).unwrap();
    let ac = b.lookup(BLAS_AC).unwrap();
    println!("COMPACT copy: console {BLAS_AC:#x} -> PC {:#x}, {} bytes (made from the compacted size {compacted}; source {a_size})", ac.gpu_va, ac.size);
    assert_eq!(ac.size, compacted.next_multiple_of(256), "the compacted copy is sized by the PC's compacted size");
    let inst2 = instances(BLAS_AC);
    let inst2_va = title.put(&inst2);
    let batch2 = [batched(TLAS2, 0, 0x4, INSTANCES, inst2_va, 0, &[])];
    let out = rig.run(|l| unsafe { b.build_batched2(l, 1, batch2.as_ptr() as *const u8, &title) });
    assert!(out.refused.is_empty() && out.tlas == 1);
    assert_eq!(check_instances(&rig, &b, TLAS2, &inst2, BLAS_AC), 1);
    let hits2 = trace(&rig, &tr, b.pc_address(TLAS2).unwrap(), &o);
    assert_eq!(check(&hits2, -1.0, "compacted copy"), n);
    assert!(hits.iter().zip(&hits2).all(|(x, y)| x == y), "the compacted BLAS gives bit-identical hits");
    println!("TLAS over the compacted copy: the same {n} hits, bit-identical");

    // ARRAY_OF_POINTERS: a TLAS whose descs are title GPU addresses of the first array's instances (in reverse
    // order, so instance index k is title instance 999 - k), read through the same window by the pass.
    let ptrs: Vec<u64> = (0..INSTANCES as u64).rev().map(|i| inst_va + 64 * i).collect();
    let ptrs_va = title.put(&ptrs);
    const TLAS3: u64 = 0x5_0040_0000;
    let mut batch4 = [batched(TLAS3, 0, 0x4, INSTANCES, ptrs_va, 0, &[])];
    // DescsLayout = 1 (ARRAY_OF_POINTERS) lives in dword 5 of the desc (Inputs + 12).
    batch4[0][2] |= 1u64 << 32;
    let out = rig.run(|l| unsafe { b.build_batched2(l, 1, batch4.as_ptr() as *const u8, &title) });
    assert!(out.refused.is_empty() && out.tlas == 1, "{:?}", out.refused);
    let hits4 = trace(&rig, &tr, b.pc_address(TLAS3).unwrap(), &o);
    let mut same = 0;
    for (h1, h4) in hits.iter().zip(&hits4) {
        let mut want = *h1;
        if want.status == 1 {
            want.instance_index = INSTANCES - 1 - want.instance_index;
        }
        assert_eq!(*h4, want, "array of pointers");
        same += (h4.status == 1) as usize;
    }
    println!("ARRAY_OF_POINTERS TLAS (reversed): the same {same} hits, instance index reversed, the rest bit-identical");

    // Rehydrate (48-byte BUILD_DESCs, "the full build description as was originally used"): A's description
    // under a new console address, and a CLONE copy of it; a TLAS of the clone traces as the first.
    const BLAS_R: u64 = 0x5_0050_0100;
    const BLAS_RC: u64 = 0x5_0050_0200;
    const TLAS4: u64 = 0x5_0060_0000;
    let mut rehyd = [0u64; 6];
    rehyd.copy_from_slice(&batched(BLAS_R, 1, 0x2 | 0x4 | dehydrate, 2, geoms_a.as_ptr() as u64, 0x7777_0000, &[])[..6]);
    let out = rig.run(|l| unsafe { b.rehydrate(l, 1, rehyd.as_ptr() as *const u8, &title) });
    assert!(out.refused.is_empty() && out.blas == 1, "{:?}", out.refused);
    rig.run(|l| b.copy(l, BLAS_RC, BLAS_R, 0)).unwrap();
    let inst4 = instances(BLAS_RC);
    let inst4_va = title.put(&inst4);
    let batch5 = [batched(TLAS4, 0, 0x4, INSTANCES, inst4_va, 0, &[])];
    let out = rig.run(|l| unsafe { b.build_batched2(l, 1, batch5.as_ptr() as *const u8, &title) });
    assert!(out.refused.is_empty());
    assert_eq!(check(&trace(&rig, &tr, b.pc_address(TLAS4).unwrap(), &o), -1.0, "rehydrate + clone"), n);
    println!("rehydrate of A's description + CLONE copy: the same {n} hits");

    // Refusals: a vertex buffer outside title memory and an unknown vertex format refuse their desc only.
    let bad_vb = [triangles(0x1, 0, 0, r32g32b32, 0, 6, 0, 0x9_0000_0000, 12)];
    let bad_fmt = [triangles(0x1, 0, 0, DXGI_FORMAT_R8_UNORM.0 as u32, 0, 6, 0, vbb, 12)];
    let batch6 = [batched(0x5_0070_0000, 1, 0, 1, bad_vb.as_ptr() as u64, 0, &[]), batched(0x5_0070_0100, 1, 0, 1, bad_fmt.as_ptr() as u64, 0, &[]), batched(0x5_0070_0200, 1, 0, 1, geoms_b.as_ptr() as u64, 0, &[])];
    let out = rig.run(|l| unsafe { b.build_batched2(l, 3, batch6.as_ptr() as *const u8, &title) });
    println!("refused as expected: {:?}; built {}", out.refused, out.blas);
    assert_eq!((out.refused.len(), out.blas), (2, 1));
    assert!(b.lookup(0x5_0070_0000).is_none() && b.lookup(0x5_0070_0100).is_none());

    // Updates: B (ALLOW_UPDATE) moved to z = -2 in title memory and updated in place; A asked to update but was
    // not built with ALLOW_UPDATE: built again in full; the TLAS (ALLOW_UPDATE, same count) updated in place.
    title.write(vbb, &vb_b_data(-2.0));
    let b_va_before = b.pc_address(BLAS_B).unwrap();
    let batch3 = [
        batched(BLAS_B, 1, 0x1 | 0x20 | dehydrate, 1, geoms_b.as_ptr() as u64, BLAS_B, &[]),
        batched(BLAS_A, 1, 0x2 | 0x4 | 0x20, 2, geoms_a.as_ptr() as u64, BLAS_A, &[]),
        batched(TLAS, 0, 0x1 | 0x4 | 0x20, INSTANCES, inst_va, TLAS, &[]),
    ];
    let out = rig.run(|l| unsafe { b.build_batched2(l, 3, batch3.as_ptr() as *const u8, &title) });
    println!("batch 3: {} updates in place, {} rebuilt in full (asked to update, not updatable), refused {:?}", out.updates, out.rebuilt, out.refused);
    assert!(out.refused.is_empty());
    assert_eq!((out.updates, out.rebuilt), (2, 1));
    assert_eq!(b.pc_address(BLAS_B).unwrap(), b_va_before, "updated in place");
    let hits3 = trace(&rig, &tr, b.pc_address(TLAS).unwrap(), &o);
    assert_eq!(check(&hits3, -2.0, "after the update"), n);
    println!("after the update: {n} hits, B's hits now at T = 12 as the moved vertices say");

    // Growth: the title rebuilds console address B with a much larger mesh (a 100 x 100 grid over the unit
    // square at z = -3, 20,000 triangles): the 64 KB PC structure is replaced by a bigger one at a new address,
    // the TLAS rebuilt over it finds it through the table.
    let side = 100u32;
    let grid: Vec<f32> = (0..=side).flat_map(|y| (0..=side).flat_map(move |x| [x as f32 / side as f32, y as f32 / side as f32, -3.0])).collect();
    let mut gi: Vec<u32> = Vec::new();
    for y in 0..side {
        for x in 0..side {
            let v = y * (side + 1) + x;
            gi.extend_from_slice(&[v, v + 1, v + side + 2, v, v + side + 2, v + side + 1]);
        }
    }
    let (gvb, gib) = (title.put(&grid), title.put(&gi));
    let geoms_g = [triangles(0x1, 0, 42, r32g32b32, gi.len() as u32, grid.len() as u32 / 3, gib, gvb, 12)];
    let (old_b, old_b_size) = (b.pc_address(BLAS_B).unwrap(), b.lookup(BLAS_B).unwrap().size);
    let batch7 = [batched(BLAS_B, 1, 0x1, 1, geoms_g.as_ptr() as u64, 0, &[]), batched(TLAS, 0, 0x1 | 0x4, INSTANCES, inst_va, 0, &[])];
    let out = rig.run(|l| unsafe { b.build_batched2(l, 2, batch7.as_ptr() as *const u8, &title) });
    assert!(out.refused.is_empty());
    let nb = b.lookup(BLAS_B).unwrap();
    println!("growth: console B now {} bytes at PC {:#x} (was {old_b_size} at {old_b:#x}); grown {}", nb.size, nb.gpu_va, b.stats.grown);
    assert!(nb.size > 65536 && nb.gpu_va != old_b && b.stats.grown >= 1);
    let o1: Vec<[f32; 3]> = (0..INSTANCES).map(|i| [offset(i).0 + 0.7575, offset(i).1 + 0.2525, 10.0]).collect();
    let hg = trace(&rig, &tr, b.pc_address(TLAS).unwrap(), &o1);
    for (i, h) in hg.iter().enumerate() {
        let i = i as u32;
        if i == MASKED {
            assert_eq!(h.status, 0);
        } else if i % 2 == 1 {
            assert_eq!((h.status, h.instance_index, h.primitive), (1, i, 2 * (25 * side + 75)), "grown B, instance {i}: {h:?}");
            assert!((h.t - 13.0).abs() < 1e-5);
        } else {
            assert_eq!((h.status, h.primitive), (1, 0));
        }
    }
    println!("TLAS over the grown B: every odd instance hits grid triangle {} at T = 13", 2 * (25 * side + 75));
    println!("stats {:?}; resources waiting for gpu_done: {}", b.stats, b.retired_count());
    let free_before = b.pool_free_bytes();
    // the per-frame release (rt.rs presented): sealed at frame 100, kept for 16 frames, then given
    // the queue's fence mark of that moment (a value not yet signalled: held), released once the fence reaches it.
    let held = b.retired_count();
    b.seal(100);
    let mark = rig.next.get();
    let marks = || vec![(rig.fence.clone(), mark)];
    let reached = |m: &Vec<(ID3D12Fence, u64)>| m.iter().all(|(f, v)| unsafe { f.GetCompletedValue() } >= *v);
    assert_eq!(b.release(115, 16, marks, reached), 0, "15 frames later: kept");
    assert_eq!(b.release(116, 16, marks, reached), 0, "16 frames later: marked, the GPU not there yet");
    assert_eq!(b.retired_count(), held);
    rig.run(|_| ());
    assert_eq!(b.release(117, 16, marks, reached), 1, "the fence reached the mark: released");
    assert_eq!(b.retired_count(), 0);
    assert!(b.pool_free_bytes() > free_before, "the released ranges return to the pool");
    println!("staged release: {held} retired items held 16 frames, then released when the queue's fence reached {mark}");
    b.gpu_done();
    let free_after = b.pool_free_bytes();
    println!("pool: {} of {} bytes in use after the release (it gave back {} bytes)", b.stats.pool_bytes - free_after, b.stats.pool_bytes, free_after - free_before);
    assert_eq!(b.retired_count(), 0);
}

/// A large static BLAS (a grid of unit quads, R32 indices) built the way a title rehydrate hands it over: GPU
/// time, PC structure size before and after compaction. Sizes the static world.
#[test]
fn large_blas_build_time_and_memory() {
    let Some(rig) = rig() else { return };
    let title = Title::new(&rig);
    let dev: ID3D12Device = rig.dev.cast().unwrap();
    let mut b = Builder::new(&dev).expect("the builder");
    let Some(tr) = tracer(&rig) else { return };
    // SAFETY: a timestamp query heap of ours.
    let qh: ID3D12QueryHeap = {
        let mut q: Option<ID3D12QueryHeap> = None;
        unsafe { rig.dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q) }.unwrap();
        q.unwrap()
    };
    // SAFETY: a plain query.
    let freq = unsafe { rig.queue.GetTimestampFrequency() }.unwrap() as f64;
    for (k, side) in [(0u64, 708u32), (1, 1119)] {
        title.used.set(0);
        let verts: Vec<f32> = (0..=side).flat_map(|y| (0..=side).flat_map(move |x| [x as f32, y as f32, 0.0])).collect();
        let mut idx: Vec<u32> = Vec::with_capacity(6 * (side * side) as usize);
        for y in 0..side {
            for x in 0..side {
                let v = y * (side + 1) + x;
                idx.extend_from_slice(&[v, v + 1, v + side + 2, v, v + side + 2, v + side + 1]);
            }
        }
        let tris = idx.len() as u64 / 3;
        let (vb, ib) = (title.put(&verts), title.put(&idx));
        let geoms = [triangles(0x1, 0, 42, DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, idx.len() as u32, verts.len() as u32 / 3, ib, vb, 12)];
        let post_va = title.put(&[0u64; 2]);
        let dest = 0x6_0000_0000 + k * 0x1_0000_0000;
        let tl = dest + 0x8000_0000;
        let one: [[u32; 16]; 1] = [[1f32.to_bits(), 0, 0, 0, 0, 1f32.to_bits(), 0, 0, 0, 0, 1f32.to_bits(), 0, 0xFF << 24, 0, dest as u32, (dest >> 32) as u32]];
        let inst_va = title.put(&one);
        let post = [[post_va, 0]];
        // The title's static BLAS flags: PREFER_FAST_TRACE | ALLOW_COMPACTION (unpacked ones).
        let batch = [batched(dest, 1, 0x4 | 0x2 | rtpc::CONSOLE_DEHYDRATE, 1, geoms.as_ptr() as u64, 0, &post)];
        let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let out = rig.run(|l| unsafe {
            l.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            let o = b.build_batched2(l, 1, batch.as_ptr() as *const u8, &title);
            l.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            l.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &back, 0);
            o
        });
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        for w in &out.writes {
            rtpc::apply_write(w, |va| title.cpu_of(va)).unwrap();
        }
        let ts = read(&back, 4);
        let ms = ((ts[2] as u64 | (ts[3] as u64) << 32) - (ts[0] as u64 | (ts[1] as u64) << 32)) as f64 / freq * 1e3;
        let size = b.lookup(dest).unwrap().size;
        let compacted = title.read_u64(post_va);
        println!(
            "BLAS of {tris} triangles ({} vertices): GPU build {ms:.2} ms; PC structure {:.1} MB ({:.1} bytes/triangle), compacted {:.1} MB ({:.1} bytes/triangle); scratch pool {:.1} MB",
            verts.len() / 3,
            size as f64 / 1048576.0,
            size as f64 / tris as f64,
            compacted as f64 / 1048576.0,
            compacted as f64 / tris as f64,
            b.stats.scratch_bytes as f64 / 1048576.0
        );
        // A TLAS of one instance, and one ray into a known quad: (10.75, 20.25) is quad (10, 20), its first triangle.
        let batch = [batched(tl, 0, 0x4, 1, inst_va, 0, &[])];
        let out = rig.run(|l| unsafe { b.build_batched2(l, 1, batch.as_ptr() as *const u8, &title) });
        assert!(out.refused.is_empty());
        let h = trace(&rig, &tr, b.pc_address(tl).unwrap(), &[[10.75, 20.25, 10.0]])[0];
        assert_eq!((h.status, h.primitive), (1, 2 * (20 * side + 10)), "{h:?}");
        assert!((h.t - 10.0).abs() < 1e-5);
        b.gpu_done();
    }
}

/// the staging view of a title acceleration-structure SRV (descriptors.rs make_pending_srv) is the
/// null acceleration-structure view, Location 0: the D3D12 debug layer accepts it (RT_DEBUG=1 prints its
/// messages and fails on an error), and a PC structure's view made the way draw.rs accel_struct_view makes it.
#[test]
fn null_and_pc_acceleration_structure_views_are_valid() {
    let Some(rig) = rig() else { return };
    // SAFETY: objects of our device.
    unsafe {
        let heap: ID3D12DescriptorHeap = rig.dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }).unwrap();
        let inc = rig.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let view = |loc: u64| D3D12_SHADER_RESOURCE_VIEW_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: loc } } };
        rig.dev.CreateShaderResourceView(None, Some(&view(0)), cpu);
        let buf = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, 65536, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        rig.dev.CreateShaderResourceView(None, Some(&view(buf.GetGPUVirtualAddress())), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + inc });
    }
    rig.debug_messages();
    println!("a null (Location 0) and a PC acceleration-structure view made with no debug-layer error");
}
