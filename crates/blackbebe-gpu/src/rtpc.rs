//! The title's ray-tracing build descriptions, built by the PC's own DirectX
//! Raytracing (carried over from the Blackbebe layer's `rtpc.rs`).
//!
//! The title describes its acceleration structures to its builder DLL with the
//! PC's own structures (geometry, instances, flags). Those descriptions go to
//! the PC driver's builder here, and a console acceleration-structure address
//! is only a KEY for the PC structure built for it. The console's node format
//! is not read.
//!
//! Every call records on a PC `ID3D12GraphicsCommandList4`. The instance pass
//! sets its own compute root signature, pipeline and root arguments; whoever
//! records after it sets its own again. The builder is one object behind the
//! caller's lock; it keeps replaced resources until [`Builder::gpu_done`] or
//! the staged [`Builder::release`].
//!
//! Layouts (the console header's are the PC SDK's): the batched description 80
//! bytes (build description 0..48, postbuild count 48, postbuild pointer 56,
//! extra options 64..80); a build description 48 (Dest 0, Inputs 8: Type 8,
//! Flags 12, NumDescs 16, DescsLayout 20, InstanceDescs / pGeometryDescs 24;
//! Source 32, Scratch 40); a geometry description 56 (Type 0, Flags 4;
//! triangles: Transform3x4 8, IndexFormat 16, VertexFormat 20, IndexCount 24,
//! VertexCount 28, IndexBuffer 32, VertexBuffer start 40, stride 48; AABBs:
//! count 8, start 16, stride 24); a postbuild description 16 (DestBuffer 0,
//! InfoType 8); an instance 64 (3x4 transform 0..48, InstanceID:24 | Mask:8 at
//! 48, ContributionToHitGroupIndex:24 | Flags:8 at 52, structure address 56).
//!
//! What is stripped: build flags keep 0x3F (ALLOW_UPDATE 0x1 .. PERFORM_UPDATE
//! 0x20; the console's DEHYDRATE 0x40000000 is dropped); the extra options are
//! ignored; geometry flags keep 0x3; instance flags keep 0x0F (the console's
//! 0x40 / 0x80 / 0xC0 split large instances and mean nothing to the PC).

use std::collections::BTreeMap;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// PC SDK: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT.
pub const AS_ALIGN: u64 = 256;
/// PC SDK build flags ALLOW_UPDATE .. PERFORM_UPDATE.
pub const BUILD_FLAGS_PC: u32 = 0x3F;
pub const ALLOW_UPDATE: u32 = 0x1;
pub const ALLOW_COMPACTION: u32 = 0x2;
pub const PERFORM_UPDATE: u32 = 0x20;
/// The console's build flag that says a structure is built packed.
pub const CONSOLE_DEHYDRATE: u32 = 0x4000_0000;
/// PC SDK geometry flags.
pub const GEOMETRY_FLAGS_PC: u32 = 0x3;
/// PC SDK instance flags kept (cull disable, front CCW, force opaque, force non-opaque).
pub const INSTANCE_FLAGS_KEPT: u32 = 0x0F;

/// A contiguous range of title GPU memory and where the PC card sees it: title GPU addresses
/// `title .. title + bytes` are PC GPU addresses `pc .. pc + bytes` (zero copy: a buffer placed over the
/// title's memory opened with OpenExistingHeapFromAddress, tests/zero_copy.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub title: u64,
    pub pc: u64,
    pub bytes: u64,
}

impl Window {
    /// The PC GPU address of `va .. va + bytes`, if all of it is inside this window.
    pub fn pc_of(&self, va: u64, bytes: u64) -> Option<u64> {
        let off = va.checked_sub(self.title)?;
        (off.checked_add(bytes)? <= self.bytes).then_some(self.pc + off)
    }
}

/// The caller's map of title GPU memory (the lead's memory bridge; in tests one placed buffer).
pub trait TitleMemory {
    /// The window holding title GPU address `va`, or None (not title memory the card can read).
    fn window(&self, va: u64) -> Option<Window>;
    /// The PC GPU address of `bytes` bytes at `va`, all inside one window.
    fn pc(&self, va: u64, bytes: u64) -> Option<u64> {
        self.window(va)?.pc_of(va, bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bottom,
    Top,
}

/// The PC acceleration structure built for one console Dest address.
pub struct PcAs {
    /// The buffer holding it: its own, or (a structure of at most POOLED_MAX bytes) a pool buffer shared with
    /// others; `gpu_va` is the structure's own address either way.
    pub resource: ID3D12Resource,
    pub gpu_va: u64,
    pub size: u64,
    /// (pool, offset) of a pooled structure.
    slot: Option<(usize, u64)>,
    pub kind: Kind,
    /// The PC build flags it was last built with (PERFORM_UPDATE removed).
    pub flags: u32,
    /// What an update must match (PC rule: an update keeps the geometry count, primitive counts, formats
    /// and flags of the build it updates).
    shape: Vec<u64>,
    /// Whether it can be updated in place (built with ALLOW_UPDATE, and not a compacted or cloned copy).
    updatable: bool,
    /// Where the PC wrote its compacted size (a read-back buffer and the offset), when the title asked.
    compacted: Option<(ID3D12Resource, u64)>,
    /// TLAS: the PC instance buffer the instance pass writes (64 bytes per instance, then a dword per
    /// instance: 1 = its BLAS address was not known, so its mask was set to 0).
    pub instances: Option<(ID3D12Resource, u32)>,
}

/// A value the PC wrote for a title postbuild request: `bytes` bytes at offset 0 of `from` (a read-back
/// buffer) belong at title GPU address `title_dst` once the GPU work recorded before is done. The lead pushes
/// it as `sched::Op::ReadBack { from, bytes, dst: title_dst }` right after the build on the same list (that op
/// ends the PC piece, so the copy into `from` is submitted before the completer reads it).
pub struct PostbuildWrite {
    pub from: ID3D12Resource,
    pub bytes: u64,
    pub title_dst: u64,
}

/// What one call recorded.
#[derive(Default)]
pub struct Outcome {
    pub writes: Vec<PostbuildWrite>,
    /// Descs not built, with the reason (each one is skipped whole; the others are built).
    pub refused: Vec<String>,
    pub blas: u32,
    pub tlas: u32,
    pub updates: u32,
    /// PERFORM_UPDATE asked but not possible on the PC structure: built in full instead.
    pub rebuilt: u32,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub builds: u64,
    pub updates: u64,
    pub rebuilt_for_update: u64,
    pub grown: u64,
    pub copies: u64,
    pub refused: u64,
    pub as_bytes: u64,
    /// Bytes of pool buffers (each POOL_CHUNK) and of structures with a buffer of their own.
    pub pool_bytes: u64,
    pub own_bytes: u64,
    pub scratch_bytes: u64,
}

/// Build flags as the PC gets them: the console's packed-build flag and every other non-PC bit dropped.
pub fn pc_build_flags(title: u32) -> u32 {
    title & BUILD_FLAGS_PC
}

/// An instance's Flags byte as the PC gets it.
pub fn pc_instance_flags(title: u8) -> u8 {
    title & INSTANCE_FLAGS_KEPT as u8
}

/// Structures up to this size share pool buffers (a committed buffer is at least 64 KB: measured here, a
/// compacted BLAS of 1,152 bytes would waste 98 % of one); larger ones get a buffer of their own.
pub const POOLED_MAX: u64 = 4 << 20;
/// The size of one pool buffer.
pub const POOL_CHUNK: u64 = 32 << 20;

/// The size a PC structure is (re)made with for `need` bytes: pooled ones a multiple of 256 (PC SDK
/// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT), others a multiple of 64 KB. Grows only when `need`
/// is larger than `current`.
pub fn grown_size(current: u64, need: u64) -> Option<u64> {
    let step = if need <= POOLED_MAX { AS_ALIGN } else { 65536 };
    (need > current).then(|| need.max(AS_ALIGN).next_multiple_of(step))
}

/// First-fit free ranges of one pool buffer, sorted by offset, neighbours merged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranges {
    free: Vec<(u64, u64)>,
}

impl Ranges {
    pub fn new(size: u64) -> Ranges {
        Ranges { free: vec![(0, size)] }
    }
    /// The offset of `len` bytes, or None if no free range holds them.
    pub fn alloc(&mut self, len: u64) -> Option<u64> {
        let k = self.free.iter().position(|&(_, l)| l >= len)?;
        let (off, l) = self.free[k];
        if l == len {
            self.free.remove(k);
        } else {
            self.free[k] = (off + len, l - len);
        }
        Some(off)
    }
    /// Gives `off .. off + len` back.
    pub fn free(&mut self, off: u64, len: u64) {
        let k = self.free.partition_point(|&(o, _)| o < off);
        self.free.insert(k, (off, len));
        if k + 1 < self.free.len() && self.free[k].0 + self.free[k].1 == self.free[k + 1].0 {
            self.free[k].1 += self.free[k + 1].1;
            self.free.remove(k + 1);
        }
        if k > 0 && self.free[k - 1].0 + self.free[k - 1].1 == self.free[k].0 {
            self.free[k - 1].1 += self.free[k].1;
            self.free.remove(k);
        }
    }
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|r| r.1).sum()
    }
}

/// retired storage in stages. Each stage is sealed with the frame it was retired in; once `after`
/// frames have passed it is stamped with marks `M` (taken then: the GPU positions every queue has been
/// signalled to), and released when those marks are reached. Stages are released in order.
pub struct Stages<M, P> {
    stages: std::collections::VecDeque<(u64, Option<M>, P)>,
}

impl<M, P> Default for Stages<M, P> {
    fn default() -> Self {
        Stages { stages: Default::default() }
    }
}

impl<M, P> Stages<M, P> {
    pub fn seal(&mut self, frame: u64, payload: P) {
        self.stages.push_back((frame, None, payload));
    }

    /// The payloads released at `frame` (see the type): every stage `after` frames old and not yet stamped is
    /// stamped with marks taken now (one call of `marks` for all); then stages are released from the front
    /// while their marks are reached.
    pub fn release(&mut self, frame: u64, after: u64, mut marks: impl FnMut() -> M, reached: impl Fn(&M) -> bool) -> Vec<P>
    where
        M: Clone,
    {
        let mut now: Option<M> = None;
        for st in self.stages.iter_mut() {
            if st.1.is_none() && frame >= st.0.saturating_add(after) {
                st.1 = Some(now.get_or_insert_with(&mut marks).clone());
            }
        }
        let mut out = Vec::new();
        while self.stages.front().is_some_and(|st| st.1.as_ref().is_some_and(&reached)) {
            out.push(self.stages.pop_front().unwrap().2);
        }
        out
    }

    pub fn take_all(&mut self) -> Vec<P> {
        self.stages.drain(..).map(|s| s.2).collect()
    }

    pub fn held(&self) -> impl Iterator<Item = &P> {
        self.stages.iter().map(|s| &s.2)
    }
}

struct Pool {
    buf: ID3D12Resource,
    va: u64,
    ranges: Ranges,
}

/// A sorted (console VA, PC VA) table as the instance pass reads it: 16 bytes per entry (console lo, hi, PC lo,
/// hi), sorted by console VA.
pub fn gpu_table(entries: impl Iterator<Item = (u64, u64)>) -> Vec<u32> {
    let mut v: Vec<(u64, u64)> = entries.collect();
    v.sort_unstable();
    v.iter().flat_map(|&(c, p)| [c as u32, (c >> 32) as u32, p as u32, (p >> 32) as u32]).collect()
}

/// The bytes of one vertex of a ray-tracing vertex format (Direct3D 12's list for triangle geometry:
/// the base list and the tier 1.1 list, the PC's list; a full element is counted so a range check never lets
/// the builder read past the title's memory), or None for any other format.
pub fn vertex_bytes(format: u32) -> Option<u64> {
    Some(match format {
        6 => 12,                // R32G32B32_FLOAT
        16 | 10 | 13 | 11 => 8, // R32G32_FLOAT, R16G16B16A16_FLOAT / SNORM / UNORM
        34 | 37 | 35 | 24 | 28 | 31 => 4, // R16G16_FLOAT / SNORM / UNORM, R10G10B10A2_UNORM, R8G8B8A8_UNORM / SNORM
        49 | 51 => 2,           // R8G8_UNORM / SNORM
        _ => return None,
    })
}

/// A title index format as the PC gets it, and the bytes of one index; None for a format no index can have.
/// Direct3D 12's list for triangle geometry: UNKNOWN (no index buffer), R32_UINT (42),
/// R16_UINT (57). MEASURED (run 149, rt.rs's first BLAS lines): the title passes R16_TYPELESS (53) for 16-bit
/// index buffers (vertex format R32G32_FLOAT, 1,434 indices for 426 vertices). A typeless 16-bit index has one
/// reading, the unsigned 16-bit one (R16_UINT); R32_TYPELESS (39) likewise R32_UINT. (The title's own DLL's CPU
/// paths accept only 42 / 57: its x64 code at +0x8bd1 and its validator; its GPU build path is not read here.)
pub fn pc_index_format(title: u32) -> Option<(u32, u64)> {
    Some(match title {
        0 => (0, 0),
        57 | 53 => (57, 2),
        42 | 39 => (42, 4),
        _ => return None,
    })
}

fn rd32(p: usize) -> u32 {
    // SAFETY: callers pass addresses inside structures the title handed to the call in progress.
    unsafe { (p as *const u32).read_unaligned() }
}
fn rd64(p: usize) -> u64 {
    // SAFETY: as rd32.
    unsafe { (p as *const u64).read_unaligned() }
}

const INSTANCE_PASS: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer C : register(b0) { uint count; uint layout; uint first; uint wbytes; uint wbaseLo; uint wbaseHi; uint tableCount; uint pad; };
ByteAddressBuffer src : register(t0);   // title memory: one window, from its base
ByteAddressBuffer table : register(t1); // sorted (console VA, PC VA)
RWByteAddressBuffer dst : register(u0); // PC instances, then a dword per instance (1 = unknown BLAS)
// 64-bit values as (low, high).
bool less64(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint2 wbase = uint2(wbaseLo, wbaseHi);
    uint at = first + i * 64;
    bool ok = true;
    if (layout == 1) {
        // ARRAY_OF_POINTERS: a title GPU address per instance, inside the same window.
        uint2 p = src.Load2(first + i * 8);
        uint offLo = p.x - wbase.x;
        uint offHi = p.y - wbase.y - (p.x < wbase.x ? 1u : 0u);
        ok = !less64(p, wbase) && offHi == 0 && offLo <= wbytes - 64 && (p.x & 15) == 0;
        at = ok ? offLo : 0;
    }
    uint4 t0 = src.Load4(at);
    uint4 t1 = src.Load4(at + 16);
    uint4 t2 = src.Load4(at + 32);
    uint4 last = src.Load4(at + 48);
    uint2 blas = last.zw;
    uint lo = 0, hi = tableCount;
    [loop] while (lo < hi) {
        uint mid = (lo + hi) / 2;
        uint2 k = table.Load2(mid * 16);
        if (less64(k, blas)) lo = mid + 1; else hi = mid;
    }
    uint2 pc = uint2(0, 0);
    if (lo < tableCount) {
        uint4 e = table.Load4(lo * 16);
        if (e.x == blas.x && e.y == blas.y) pc = e.zw;
    }
    bool known = ok && (pc.x != 0 || pc.y != 0);
    if (!known) {
        // Never hit: mask 0, and the PC's own small structure in place of an address it does not have.
        pc = table.Load4(tableCount * 16).zw;
    }
    uint o = i * 64;
    dst.Store4(o, t0);
    dst.Store4(o + 16, t1);
    dst.Store4(o + 32, t2);
    uint idmask = known ? last.x : (last.x & 0x00FFFFFF);
    uint flags = last.y & 0x0FFFFFFF;
    dst.Store4(o + 48, uint4(idmask, flags, pc.x, pc.y));
    dst.Store(count * 64 + i * 4, known ? 0 : 1);
}
"#;

/// The instance pass compiled (cs_5_1, the system's compiler, as the crate's
/// other shaders of its own are).
fn compile_instance_pass() -> Result<Vec<u8>, String> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call; the out pointers are ours.
    let r = unsafe { D3DCompile(INSTANCE_PASS.as_ptr().cast(), INSTANCE_PASS.len(), s!("rt_instances"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut errors)) };
    // SAFETY: a blob's own bytes.
    let bytes = |b: &ID3DBlob| unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec() };
    match (r, code) {
        (Ok(()), Some(c)) => Ok(bytes(&c)),
        (r, _) => Err(format!("{r:?}: {}", errors.map(|e| String::from_utf8_lossy(&bytes(&e)).into_owned()).unwrap_or_default())),
    }
}


/// The PC builder for the title's acceleration structures. One per device; the lead keeps it behind a lock
/// and records with it on the PC piece of the title's list at the position of the title's call.
pub struct Builder {
    device: ID3D12Device5,
    table: BTreeMap<u64, PcAs>,
    scratch: Option<(ID3D12Resource, u64)>,
    /// Resources the GPU may still use (replaced structures, scratch and tables, postbuild buffers): dropped
    /// by [`Builder::gpu_done`].
    retired: Vec<ID3D12Resource>,
    /// Pool ranges of replaced structures, freed by gpu_done: (pool, offset, bytes).
    retired_ranges: Vec<(usize, u64, u64)>,
    /// what was retired, sealed per presented frame and released once the GPU is past it
    /// ([`Builder::seal`], [`Builder::release`]).
    sealed: Stages<Vec<(ID3D12Fence, u64)>, (Vec<ID3D12Resource>, Vec<(usize, u64, u64)>)>,
    pools: Vec<Pool>,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// The instance pass's table (console VA -> PC VA, then the stand-in structure's entry), remade when a
    /// BLAS is added or moves.
    lookup: Option<(ID3D12Resource, u32)>,
    lookup_dirty: bool,
    /// A one-triangle PC BLAS that instances with an unknown BLAS point at (with mask 0).
    standin: Option<(ID3D12Resource, ID3D12Resource)>,
    pub stats: Stats,
}

// SAFETY: PC D3D12 interfaces are free-threaded; the builder is used under the caller's lock.
unsafe impl Send for Builder {}

fn buffer(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default() }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
        ..Default::default()
    }
}

fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::ManuallyDrop::new(Some(r.clone())), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: from, StateAfter: to }),
        },
        ..Default::default()
    }
}

/// Records barriers and releases the resource references the barrier structures hold.
fn barriers(list: &ID3D12GraphicsCommandList4, b: Vec<D3D12_RESOURCE_BARRIER>) {
    // SAFETY: our PC list, recording.
    unsafe { list.ResourceBarrier(&b) };
    for mut x in b {
        if x.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            // SAFETY: a transition barrier made by `transition`.
            unsafe { std::mem::ManuallyDrop::drop(&mut std::mem::ManuallyDrop::take(&mut x.Anonymous.Transition).pResource) };
        }
    }
}

/// One title desc, parsed, translated and sized (pass 1).
struct Plan {
    dest: u64,
    kind: Kind,
    flags: u32,
    update: bool,
    /// Geometry descs (56 bytes each, PC addresses) for a BLAS.
    geoms: Vec<[u64; 7]>,
    /// TLAS: instance count, layout, the window the instance pass reads and the offset of InstanceDescs in it.
    tlas: Option<(u32, u32, Window, u64)>,
    shape: Vec<u64>,
    prebuild: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    scratch_at: u64,
    /// (title DestBuffer, PC info type, bytes)
    post: Vec<(u64, i32, u64)>,
}

impl Builder {
    /// A builder on `device` (needs ray tracing tier 1.1 for inline ray queries: the title's walkers become
    /// PC RayQuery). Compiles the instance pass once.
    pub fn new(device: &ID3D12Device) -> Result<Self, String> {
        let device: ID3D12Device5 = device.cast().map_err(|e| format!("no ID3D12Device5: {e}"))?;
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a feature query into our structure.
        unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &mut o5 as *mut _ as *mut _, std::mem::size_of_val(&o5) as u32) }.map_err(|e| format!("CheckFeatureSupport(OPTIONS5): {e}"))?;
        if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            return Err(format!("the PC device's ray tracing tier is {} (1.1 is needed for ray queries)", o5.RaytracingTier.0));
        }
        let dxil = compile_instance_pass().map_err(|e| format!("the instance pass did not compile: {e}"))?;
        // SAFETY: the compiled shader holds its root signature; objects of our device.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &dxil).map_err(|e| format!("CreateRootSignature: {e}"))?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() }, ..Default::default() };
            let pso: windows::core::Result<ID3D12PipelineState> = device.CreateComputePipelineState(&desc);
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            (root, pso.map_err(|e| format!("CreateComputePipelineState: {e}"))?)
        };
        Ok(Builder { device, table: BTreeMap::new(), scratch: None, retired: Vec::new(), retired_ranges: Vec::new(), sealed: Stages::default(), pools: Vec::new(), root, pso, lookup: None, lookup_dirty: true, standin: None, stats: Stats::default() })
    }

    /// The PC structure built for console address `console_va`.
    pub fn lookup(&self, console_va: u64) -> Option<&PcAs> {
        self.table.get(&console_va)
    }

    /// The PC GPU address of the structure for `console_va` (for an acceleration-structure SRV).
    pub fn pc_address(&self, console_va: u64) -> Option<u64> {
        self.table.get(&console_va).map(|a| a.gpu_va)
    }

    /// Forgets the structure keyed by `console_va` (the title freed that memory); kept alive until gpu_done.
    pub fn forget(&mut self, console_va: u64) {
        if let Some(a) = self.table.remove(&console_va) {
            self.retire_as(a);
            self.lookup_dirty = true;
        }
    }

    /// Every GPU use of what was recorded before this call is done (the caller waited on a fence after
    /// submitting it): replaced resources are released, sealed stages too.
    pub fn gpu_done(&mut self) {
        self.retired.clear();
        let mut ranges = std::mem::take(&mut self.retired_ranges);
        for (_, r) in self.sealed.take_all() {
            ranges.extend(r);
        }
        for (p, off, len) in ranges {
            self.pools[p].ranges.free(off, len);
        }
    }

    /// what was retired since the last seal becomes one stage stamped `frame` (the presented-frame
    /// count). Call once a frame.
    pub fn seal(&mut self, frame: u64) {
        if !self.retired.is_empty() || !self.retired_ranges.is_empty() {
            self.sealed.seal(frame, (std::mem::take(&mut self.retired), std::mem::take(&mut self.retired_ranges)));
        }
    }

    /// stages sealed at least `after` frames before `frame` are given the GPU marks of that moment
    /// (`marks`: every queue's last signalled fence value, sched::marks); a stage whose marks are `reached` is
    /// released (pool ranges back to their pools, resources dropped). The `after` frames cover lists recorded
    /// before a structure was replaced and submitted later (the title submits a frame's lists within a few
    /// frames; ring.rs used 16 for allocations with no recording list). Returns the stages released.
    pub fn release(&mut self, frame: u64, after: u64, marks: impl FnMut() -> Vec<(ID3D12Fence, u64)>, reached: impl Fn(&Vec<(ID3D12Fence, u64)>) -> bool) -> usize {
        let done = self.sealed.release(frame, after, marks, reached);
        let n = done.len();
        for (_, ranges) in done {
            for (p, off, len) in ranges {
                self.pools[p].ranges.free(off, len);
            }
        }
        n
    }

    /// Resources and pool ranges waiting for gpu_done or release.
    pub fn retired_count(&self) -> usize {
        self.retired.len() + self.retired_ranges.len() + self.sealed.held().map(|(r, g)| r.len() + g.len()).sum::<usize>()
    }

    /// Free bytes in the pool buffers (not counting ranges waiting for gpu_done).
    pub fn pool_free_bytes(&self) -> u64 {
        self.pools.iter().map(|p| p.ranges.free_bytes()).sum()
    }

    /// A structure's storage, kept until gpu_done (the GPU may still read it).
    fn retire_storage(&mut self, resource: ID3D12Resource, size: u64, slot: Option<(usize, u64)>) {
        self.stats.as_bytes -= size;
        match slot {
            Some((p, off)) => self.retired_ranges.push((p, off, size)),
            None => {
                self.stats.own_bytes -= size;
                self.retired.push(resource)
            }
        }
    }

    fn retire_as(&mut self, a: PcAs) {
        if let Some((r, _)) = a.instances {
            self.retired.push(r);
        }
        self.retire_storage(a.resource, a.size, a.slot);
    }

    /// `len` bytes (a multiple of 256) in a pool buffer: (pool, offset).
    fn pool_alloc(&mut self, len: u64) -> Result<(usize, u64), String> {
        for (k, p) in self.pools.iter_mut().enumerate() {
            if let Some(off) = p.ranges.alloc(len) {
                return Ok((k, off));
            }
        }
        let buf = self.committed(D3D12_HEAP_TYPE_DEFAULT, POOL_CHUNK, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        // SAFETY: our resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        let mut ranges = Ranges::new(POOL_CHUNK);
        let off = ranges.alloc(len).ok_or("a pooled structure larger than a pool")?;
        self.pools.push(Pool { buf, va, ranges });
        self.stats.pool_bytes += POOL_CHUNK;
        Ok((self.pools.len() - 1, off))
    }

    fn committed(&self, heap: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a new resource of our device.
        unsafe { self.device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buffer(bytes, flags), state, None, &mut r) }.map_err(|e| format!("a {bytes}-byte buffer: {e}"))?;
        r.ok_or_else(|| "no resource".into())
    }

    /// The PC structure for `dest`, at least `need` bytes (a new one replaces a smaller one: the GPU may still use
    /// the old one, so it is retired, not released).
    fn ensure_as(&mut self, dest: u64, kind: Kind, need: u64) -> Result<(), String> {
        let have = self.table.get(&dest).map(|a| (a.size, a.kind));
        if let Some((size, k)) = have {
            if k == kind && size >= need {
                return Ok(());
            }
        }
        // A smaller one of the same kind grows; one of another kind is replaced at the size asked.
        let size = grown_size(0, need).unwrap_or(AS_ALIGN);
        let (resource, gpu_va, slot) = if size <= POOLED_MAX {
            let (p, off) = self.pool_alloc(size)?;
            (self.pools[p].buf.clone(), self.pools[p].va + off, Some((p, off)))
        } else {
            let r = self.committed(D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            self.stats.own_bytes += size;
            // SAFETY: our resource.
            let va = unsafe { r.GetGPUVirtualAddress() };
            (r, va, None)
        };
        let mut instances = None;
        if let Some(old) = self.table.remove(&dest) {
            self.stats.grown += 1;
            instances = old.instances.clone();
            let PcAs { resource, size, slot, .. } = old;
            self.retire_storage(resource, size, slot);
        }
        self.stats.as_bytes += size;
        self.table.insert(dest, PcAs { resource, gpu_va, size, slot, kind, flags: 0, shape: Vec::new(), updatable: false, compacted: None, instances });
        if kind == Kind::Bottom {
            self.lookup_dirty = true;
        }
        Ok(())
    }

    fn ensure_scratch(&mut self, need: u64) -> Result<u64, String> {
        if let Some((r, size)) = &self.scratch {
            if *size >= need {
                // SAFETY: our resource.
                return Ok(unsafe { r.GetGPUVirtualAddress() });
            }
        }
        let size = need.max(1 << 20).next_multiple_of(1 << 20);
        let r = self.committed(D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        // SAFETY: our resource.
        let va = unsafe { r.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.scratch.replace((r, size)) {
            self.retired.push(old);
        }
        self.stats.scratch_bytes = size;
        Ok(va)
    }

    /// The instance pass's lookup table, remade if a BLAS was added or moved; its PC address and entry count.
    fn ensure_lookup(&mut self) -> Result<(u64, u32), String> {
        if !self.lookup_dirty {
            if let Some((r, n)) = &self.lookup {
                // SAFETY: our resource.
                return Ok((unsafe { r.GetGPUVirtualAddress() }, *n));
            }
        }
        let standin = self.standin.as_ref().map(|s| unsafe { s.0.GetGPUVirtualAddress() }).unwrap_or(0);
        let mut words = gpu_table(self.table.iter().filter(|(_, a)| a.kind == Kind::Bottom).map(|(c, a)| (*c, a.gpu_va)));
        let n = (words.len() / 4) as u32;
        // The stand-in's entry after the last.
        words.extend_from_slice(&[0, 0, standin as u32, (standin >> 32) as u32]);
        let r = self.committed(D3D12_HEAP_TYPE_UPLOAD, (words.len() * 4) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut p = std::ptr::null_mut();
        // SAFETY: an upload buffer of exactly this size.
        unsafe {
            r.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
            std::ptr::copy_nonoverlapping(words.as_ptr(), p as *mut u32, words.len());
            r.Unmap(0, None);
        }
        // SAFETY: our resource.
        let va = unsafe { r.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.lookup.replace((r, n)) {
            self.retired.push(old);
        }
        self.lookup_dirty = false;
        Ok((va, n))
    }

    /// The stand-in BLAS (one small triangle), recorded on `list` the first time a TLAS needs it.
    fn ensure_standin(&mut self, list: &ID3D12GraphicsCommandList4) -> Result<(), String> {
        if self.standin.is_some() {
            return Ok(());
        }
        let vb = self.committed(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0];
        let mut p = std::ptr::null_mut();
        // SAFETY: our upload buffer of 256 bytes.
        unsafe {
            vb.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
            std::ptr::copy_nonoverlapping(verts.as_ptr(), p as *mut f32, 9);
            vb.Unmap(0, None);
        }
        let mut g = [0u64; 7];
        g[2] = (DXGI_FORMAT_R32G32B32_FLOAT.0 as u64) << 32;
        g[3] = 3u64 << 32;
        // SAFETY: our resource.
        g[5] = unsafe { vb.GetGPUVirtualAddress() };
        g[6] = 12;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS { Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(0), NumDescs: 1, DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY, Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: g.as_ptr() as *const _ } };
        let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs above.
        unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut pre) };
        let as_ = self.committed(D3D12_HEAP_TYPE_DEFAULT, pre.ResultDataMaxSizeInBytes.next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let scratch = self.committed(D3D12_HEAP_TYPE_DEFAULT, pre.ScratchDataSizeInBytes.max(256).next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        // SAFETY: our objects; the scratch is kept until gpu_done.
        unsafe {
            let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: as_.GetGPUVirtualAddress(), Inputs: inputs, SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress() };
            list.BuildRaytracingAccelerationStructure(&d, None);
        }
        self.retired.push(scratch);
        self.standin = Some((as_, vb));
        self.lookup_dirty = true;
        Ok(())
    }

    /// Pass 1 for one BUILD_DESC (48 bytes at `d`): stripped, translated and sized; Err = refused.
    fn plan(&self, d: usize, title_post: &[(u64, u32)], mem: &dyn TitleMemory) -> Result<Plan, String> {
        let dest = rd64(d);
        let (ty, title_flags, n, layout, descs) = (rd32(d + 8), rd32(d + 12), rd32(d + 16), rd32(d + 20), rd64(d + 24));
        let source = rd64(d + 32);
        if dest == 0 || dest % AS_ALIGN != 0 {
            return Err(format!("dest {dest:#x} is not a 256-aligned address"));
        }
        if layout > 1 {
            return Err(format!("descs layout {layout}"));
        }
        let mut flags = pc_build_flags(title_flags);
        let mut update = flags & PERFORM_UPDATE != 0;
        flags &= !PERFORM_UPDATE;
        let mut geoms = Vec::new();
        let mut shape = vec![ty as u64, flags as u64, n as u64];
        let mut tlas = None;
        let kind = match ty {
            0 => {
                if n > 0 {
                    let first = if layout == 0 { 64 * n as u64 } else { 8 * n as u64 };
                    if descs % 16 != 0 {
                        return Err(format!("instance descs {descs:#x} not 16-byte aligned (PC SDK D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT)"));
                    }
                    let w = mem.window(descs).ok_or_else(|| format!("instance descs {descs:#x} are not title memory the card reads"))?;
                    w.pc_of(descs, first).ok_or_else(|| format!("instance descs {descs:#x} ({first} bytes) run past their memory"))?;
                    // The pass addresses the window with 32-bit offsets: a window past 4 GB starts at the descs.
                    let w = if w.bytes > u32::MAX as u64 - 64 {
                        let start = descs & !0xFF;
                        Window { title: start, pc: w.pc + (start - w.title), bytes: (w.bytes - (start - w.title)).min(u32::MAX as u64 & !0xFF) }
                    } else {
                        w
                    };
                    if descs - w.title + first > w.bytes {
                        return Err("instance descs too far into their memory".into());
                    }
                    tlas = Some((n, layout, w, descs - w.title));
                }
                Kind::Top
            }
            1 => {
                for k in 0..n as usize {
                    let g = if layout == 0 { descs as usize + 56 * k } else { rd64(descs as usize + 8 * k) as usize };
                    if g == 0 {
                        return Err(format!("geometry {k} is a null pointer"));
                    }
                    let mut w = [0u64; 7];
                    for (j, x) in w.iter_mut().enumerate() {
                        *x = rd64(g + 8 * j);
                    }
                    let gty = w[0] as u32;
                    let gflags = (w[0] >> 32) as u32 & GEOMETRY_FLAGS_PC;
                    w[0] = gty as u64 | (gflags as u64) << 32;
                    match gty {
                        0 => {
                            let (ifmt, vfmt) = (w[2] as u32, (w[2] >> 32) as u32);
                            let (ic, vc) = (w[3] as u32 as u64, w[3] >> 32);
                            let stride = w[6];
                            if w[1] != 0 {
                                w[1] = mem.pc(w[1], 48).ok_or_else(|| format!("geometry {k}: transform {:#x} is not title memory", w[1]))?;
                            }
                            let (pc_ifmt, isize) = pc_index_format(ifmt).ok_or_else(|| format!("geometry {k}: index format {ifmt}"))?;
                            if pc_ifmt != ifmt {
                                w[2] = (w[2] & !0xFFFF_FFFF) | pc_ifmt as u64;
                            }
                            if isize != 0 {
                                w[4] = mem.pc(w[4], ic * isize).ok_or_else(|| format!("geometry {k}: index buffer {:#x} ({ic} x {isize}) is not title memory", w[4]))?;
                            } else if ic != 0 || w[4] != 0 {
                                return Err(format!("geometry {k}: no index format but {ic} indices"));
                            }
                            let element = vertex_bytes(vfmt).ok_or_else(|| format!("geometry {k}: vertex format {vfmt} is not a ray-tracing vertex format"))?;
                            if w[1] % 16 != 0 {
                                return Err(format!("geometry {k}: transform not 16-byte aligned"));
                            }
                            if vc > 0 {
                                let bytes = stride * (vc - 1) + element;
                                w[5] = mem.pc(w[5], bytes).ok_or_else(|| format!("geometry {k}: vertex buffer {:#x} ({vc} x {stride}) is not title memory", w[5]))?;
                            }
                            shape.extend_from_slice(&[w[0], w[2], w[3], (w[1] != 0) as u64]);
                        }
                        1 => {
                            let (count, stride) = (w[1], w[3]);
                            if count > 0 {
                                w[2] = mem.pc(w[2], stride * (count - 1) + 24).ok_or_else(|| format!("geometry {k}: AABBs {:#x} are not title memory", w[2]))?;
                            }
                            shape.extend_from_slice(&[w[0], count]);
                        }
                        t => return Err(format!("geometry {k}: type {t}")),
                    }
                    geoms.push(w);
                }
                Kind::Bottom
            }
            t => return Err(format!("structure type {t}")),
        };
        // An update needs a PC structure built with ALLOW_UPDATE of the same shape, updated in place.
        if update {
            let ok = source == dest && self.table.get(&dest).is_some_and(|a| a.updatable && a.kind == kind && a.shape == shape && a.flags == flags);
            if !ok {
                update = false;
            }
        }
        let inputs = self.inputs(kind, flags, n, &geoms, 0);
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose geometry descs live in `geoms`.
        unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
        let mut post = Vec::new();
        for &(dst, ty) in title_post {
            let bytes = match ty {
                0 | 3 => 8,
                2 => 16,
                t => return Err(format!("postbuild info type {t:#x}")),
            };
            post.push((dst, ty as i32, bytes));
        }
        // A title asked "update" of a structure the PC cannot update: counted by the caller (plan.update false
        // while the title flag was set).
        Ok(Plan { dest, kind, flags, update, geoms, tlas, shape, prebuild, scratch_at: 0, post })
    }

    fn inputs(&self, kind: Kind, flags: u32, n: u32, geoms: &[[u64; 7]], instances: u64) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: if kind == Kind::Top { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL } else { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL },
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
            NumDescs: n,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: if kind == Kind::Top {
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
            } else {
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms.as_ptr() as *const _ }
            },
        }
    }

    /// BuildRaytracingAccelerationStructureBatched2X(list, n, BATCHED_DESC2[n]) recorded on `list` (the PC piece
    /// of the title's list, at the position of the title's call).
    ///
    /// # Safety
    /// `descs` points at `n` 80-byte BATCHED_DESC2 entries whose CPU pointers (geometry descs, postbuild descs)
    /// are valid for the call.
    pub unsafe fn build_batched2(&mut self, list: &ID3D12GraphicsCommandList4, n: u32, descs: *const u8, mem: &dyn TitleMemory) -> Outcome {
        let items: Vec<(usize, Vec<(u64, u32)>)> = (0..n as usize)
            .map(|k| {
                let e = descs as usize + 80 * k;
                let (np, pp) = (rd32(e + 48), rd64(e + 56) as usize);
                let post = if pp == 0 { Vec::new() } else { (0..np as usize).map(|j| (rd64(pp + 16 * j), rd32(pp + 16 * j + 8))).collect() };
                (e, post)
            })
            .collect();
        self.record(list, &items, mem)
    }

    /// RehydrateRaytracingAccelerationStructureBatched2X(list, n, BUILD_DESC[n], overrides): each desc is "the full
    /// build description as was originally used": built by the PC like any build; the dehydrated
    /// console data (and the per-desc override addresses) are never read.
    ///
    /// # Safety
    /// `descs` points at `n` 48-byte BUILD_DESC entries valid for the call.
    pub unsafe fn rehydrate(&mut self, list: &ID3D12GraphicsCommandList4, n: u32, descs: *const u8, mem: &dyn TitleMemory) -> Outcome {
        let items: Vec<(usize, Vec<(u64, u32)>)> = (0..n as usize).map(|k| (descs as usize + 48 * k, Vec::new())).collect();
        self.record(list, &items, mem)
    }

    fn record(&mut self, list: &ID3D12GraphicsCommandList4, items: &[(usize, Vec<(u64, u32)>)], mem: &dyn TitleMemory) -> Outcome {
        let mut out = Outcome::default();
        // Pass 1: parse, translate, size; make the destinations.
        let mut plans = Vec::new();
        let mut scratch_total = 0u64;
        for (d, post) in items {
            let title_update = pc_build_flags(rd32(*d + 12)) & PERFORM_UPDATE != 0;
            match self.plan(*d, post, mem) {
                Ok(mut p) => {
                    // An update of a structure an earlier desc of this batch builds is judged against what that
                    // build makes, which pass 1 does not know yet: built in full instead (always valid).
                    if p.update && plans.iter().any(|q: &Plan| q.dest == p.dest) {
                        p.update = false;
                    }
                    if title_update && !p.update {
                        out.rebuilt += 1;
                    }
                    let need = if p.update { p.prebuild.UpdateScratchDataSizeInBytes } else { p.prebuild.ScratchDataSizeInBytes };
                    p.scratch_at = scratch_total;
                    scratch_total += need.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
                    if !p.update {
                        if let Err(e) = self.ensure_as(p.dest, p.kind, p.prebuild.ResultDataMaxSizeInBytes) {
                            out.refused.push(format!("dest {:#x}: {e}", p.dest));
                            continue;
                        }
                    }
                    plans.push(p);
                }
                Err(e) => out.refused.push(format!("dest {:#x}: {e}", rd64(*d))),
            }
        }
        self.stats.refused += out.refused.len() as u64;
        if plans.is_empty() {
            return out;
        }
        let scratch = match self.ensure_scratch(scratch_total) {
            Ok(s) => s,
            Err(e) => {
                out.refused.push(format!("scratch: {e}"));
                return out;
            }
        };
        let any_tlas = plans.iter().any(|p| p.tlas.is_some());
        if any_tlas {
            if let Err(e) = self.ensure_standin(list) {
                out.refused.push(format!("stand-in BLAS: {e}"));
                return out;
            }
        }
        let lookup = if any_tlas {
            match self.ensure_lookup() {
                Ok(l) => Some(l),
                Err(e) => {
                    out.refused.push(format!("lookup table: {e}"));
                    return out;
                }
            }
        } else {
            None
        };
        // Postbuild values: one PC UAV buffer for the batch, copied into one read-back buffer per title request.
        let post_count: usize = plans.iter().map(|p| p.post.len()).sum();
        let post_buf = if post_count > 0 {
            match self.committed(D3D12_HEAP_TYPE_DEFAULT, (16 * post_count as u64).next_multiple_of(256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON) {
                Ok(r) => Some(r),
                Err(e) => {
                    out.refused.push(format!("postbuild buffer: {e}"));
                    return out;
                }
            }
        } else {
            None
        };
        // Pass 2: record. A global UAV barrier first (the title's writes of the inputs before the call), and
        // again before a build that reads what an earlier one in this batch wrote.
        let mut copies: Vec<(u64, u64, u64)> = Vec::new(); // (post offset, bytes, title dst)
        let mut written: Vec<u64> = Vec::new();
        let mut wrote_blas = false;
        barriers(list, vec![uav_barrier()]);
        let mut post_at = 0u64;
        for p in &plans {
            let Some(a) = self.table.get(&p.dest) else { continue };
            let dest_va = a.gpu_va;
            let depends = written.contains(&dest_va) || (p.kind == Kind::Top && wrote_blas);
            let mut instances = 0u64;
            if let (Some((n, layout, w, first)), Some((table_va, table_n))) = (p.tlas, lookup) {
                // The instance pass into this TLAS's own PC instance buffer.
                let need = 64 * n as u64 + 4 * n as u64;
                let have = a.instances.as_ref().map(|(_, c)| *c).unwrap_or(0);
                if have < n {
                    let r = match self.committed(D3D12_HEAP_TYPE_DEFAULT, need.next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON) {
                        Ok(r) => r,
                        Err(e) => {
                            // Never left in the table unbuilt.
                            out.refused.push(format!("dest {:#x}: instance buffer: {e}", p.dest));
                            self.forget(p.dest);
                            continue;
                        }
                    };
                    let a = self.table.get_mut(&p.dest).unwrap();
                    if let Some((old, _)) = a.instances.replace((r, n)) {
                        self.retired.push(old);
                    }
                }
                let a = &self.table[&p.dest];
                let ib = a.instances.as_ref().unwrap().0.clone();
                let consts: [u32; 8] = [n, layout, first as u32, w.bytes as u32, w.title as u32, (w.title >> 32) as u32, table_n, 0];
                // SAFETY: our list, root signature and pipeline; addresses of the window, our table and buffer.
                unsafe {
                    list.SetComputeRootSignature(&self.root);
                    list.SetPipelineState(&self.pso);
                    list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr() as *const _, 0);
                    list.SetComputeRootShaderResourceView(1, w.pc);
                    list.SetComputeRootShaderResourceView(2, table_va);
                    list.SetComputeRootUnorderedAccessView(3, ib.GetGPUVirtualAddress());
                    list.Dispatch(n.div_ceil(64), 1, 1);
                    instances = ib.GetGPUVirtualAddress();
                }
                barriers(list, vec![uav_barrier(), transition(&ib, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                written.clear();
                wrote_blas = false;
            } else if depends {
                barriers(list, vec![uav_barrier()]);
                written.clear();
                wrote_blas = false;
            }
            let n = if p.kind == Kind::Top { p.tlas.map(|t| t.0).unwrap_or(0) } else { p.geoms.len() as u32 };
            let flags = p.flags | if p.update { PERFORM_UPDATE } else { 0 };
            let inputs = self.inputs(p.kind, flags, n, &p.geoms, instances);
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: dest_va, Inputs: inputs, SourceAccelerationStructureData: if p.update { dest_va } else { 0 }, ScratchAccelerationStructureData: scratch + p.scratch_at };
            let pb: Vec<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC> = p
                .post
                .iter()
                .enumerate()
                .map(|(j, &(_, ty, _))| {
                    // SAFETY: our buffer.
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: unsafe { post_buf.as_ref().unwrap().GetGPUVirtualAddress() } + post_at + 16 * j as u64, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE(ty) }
                })
                .collect();
            // SAFETY: the geometry descs live in `p.geoms` for the call; every address is the PC's.
            unsafe { list.BuildRaytracingAccelerationStructure(&desc, if pb.is_empty() { None } else { Some(&pb) }) };
            for (j, &(dst, _, bytes)) in p.post.iter().enumerate() {
                copies.push((post_at + 16 * j as u64, bytes, dst));
            }
            let compact_at = p.post.iter().position(|x| x.1 == 0).map(|j| post_at + 16 * j as u64);
            post_at += 16 * p.post.len() as u64;
            if p.kind == Kind::Top && p.tlas.is_some() {
                let ib = self.table[&p.dest].instances.as_ref().unwrap().0.clone();
                barriers(list, vec![transition(&ib, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            }
            if p.kind == Kind::Top {
                out.tlas += 1;
            } else {
                out.blas += 1;
                wrote_blas = true;
            }
            if p.update {
                out.updates += 1;
                self.stats.updates += 1;
            } else {
                self.stats.builds += 1;
            }
            written.push(dest_va);
            let a = self.table.get_mut(&p.dest).unwrap();
            a.flags = p.flags;
            a.shape = p.shape.clone();
            a.updatable = p.flags & ALLOW_UPDATE != 0;
            a.compacted = compact_at.map(|o| (post_buf.clone().unwrap(), o));
        }
        self.stats.rebuilt_for_update += out.rebuilt as u64;
        // The end of the batch: everything built is visible to what follows (traces, copies, later builds).
        barriers(list, vec![uav_barrier()]);
        if let Some(pbuf) = post_buf {
            barriers(list, vec![transition(&pbuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            // One read-back buffer per batch; each title request is a write from its own offset... sched's
            // ReadBack reads from offset 0, so each request gets its own read-back buffer.
            let mut compacted_rb: Vec<(u64, ID3D12Resource)> = Vec::new();
            for &(at, bytes, dst) in &copies {
                let rb = match self.committed(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST) {
                    Ok(r) => r,
                    Err(e) => {
                        out.refused.push(format!("read-back buffer: {e}"));
                        continue;
                    }
                };
                // SAFETY: our buffers in COPY_SOURCE / COPY_DEST.
                unsafe { list.CopyBufferRegion(&rb, 0, &pbuf, at, bytes) };
                compacted_rb.push((at, rb.clone()));
                out.writes.push(PostbuildWrite { from: rb, bytes, title_dst: dst });
            }
            // The compacted size each structure got is kept (read on the CPU by a later COMPACT copy).
            for a in self.table.values_mut() {
                if let Some((buf, at)) = &a.compacted {
                    if buf.as_raw() == pbuf.as_raw() {
                        let at = *at;
                        a.compacted = compacted_rb.iter().find(|(o, _)| *o == at).map(|(_, rb)| (rb.clone(), 0));
                    }
                }
            }
            barriers(list, vec![transition(&pbuf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            self.retired.push(pbuf);
        }
        out
    }

    /// CopyRaytracingAccelerationStructure(list, dst, src, mode) for console addresses: CLONE (0) and COMPACT (1)
    /// copy the PC structure of `src` into one keyed by `dst`. COMPACT uses the PC's compacted size when the
    /// GPU has already written it (the title reads that size before it copies; it compacts),
    /// else the source's size (a compaction into a larger buffer is valid); a source not built with
    /// ALLOW_COMPACTION is cloned. Other modes are refused.
    pub fn copy(&mut self, list: &ID3D12GraphicsCommandList4, dst: u64, src: u64, mode: u32) -> Result<(), String> {
        if mode > 1 {
            return Err(format!("copy mode {mode:#x}"));
        }
        if dst == 0 || dst % AS_ALIGN != 0 {
            return Err(format!("copy dest {dst:#x} is not a 256-aligned address"));
        }
        let s = self.table.get(&src).ok_or_else(|| format!("copy source {src:#x} has no PC structure"))?;
        let compact = mode == 1 && s.flags & ALLOW_COMPACTION != 0;
        let mut need = s.size;
        if compact {
            if let Some((rb, at)) = &s.compacted {
                let mut p = std::ptr::null_mut();
                // SAFETY: our read-back buffer; a value not yet written reads as 0 (a new committed buffer is zeroed).
                unsafe {
                    if rb.Map(0, Some(&D3D12_RANGE { Begin: *at as usize, End: *at as usize + 8 }), Some(&mut p)).is_ok() {
                        let v = ((p as *const u8).add(*at as usize) as *const u64).read_unaligned();
                        rb.Unmap(0, Some(&D3D12_RANGE::default()));
                        if v > 0 && v <= s.size {
                            need = v;
                        }
                    }
                }
            }
        }
        let (kind, flags, shape, src_va) = (s.kind, s.flags, s.shape.clone(), s.gpu_va);
        if dst == src {
            return Ok(());
        }
        // A copy into a smaller existing structure, or of another kind, makes a new one.
        if self.table.get(&dst).is_some_and(|a| a.size < need || a.kind != kind) {
            let old = self.table.remove(&dst).unwrap();
            self.retire_as(old);
        }
        self.ensure_as(dst, kind, need)?;
        let d = self.table.get_mut(&dst).unwrap();
        d.flags = flags;
        d.shape = shape;
        d.updatable = false;
        d.compacted = None;
        let dst_va = d.gpu_va;
        barriers(list, vec![uav_barrier()]);
        // SAFETY: two PC structures of ours.
        unsafe { list.CopyRaytracingAccelerationStructure(dst_va, src_va, if compact { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT } else { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE }) };
        barriers(list, vec![uav_barrier()]);
        self.stats.copies += 1;
        Ok(())
    }
}

/// Puts a postbuild value into title memory through the CPU (for a caller without the queue worker, as in the
/// tests; the game path is sched::Op::ReadBack): `cpu` maps a title GPU address to the CPU address of the same
/// bytes. Call only after the GPU work that wrote `w.from` is done.
pub fn apply_write(w: &PostbuildWrite, cpu: impl Fn(u64) -> Option<*mut u8>) -> Result<(), String> {
    let dst = cpu(w.title_dst).ok_or_else(|| format!("{:#x} is not title memory", w.title_dst))?;
    let mut p = std::ptr::null_mut();
    // SAFETY: our read-back buffer (done on the GPU), the caller's title memory.
    unsafe {
        w.from.Map(0, Some(&D3D12_RANGE { Begin: 0, End: w.bytes as usize }), Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
        std::ptr::copy_nonoverlapping(p as *const u8, dst, w.bytes as usize);
        w.from.Unmap(0, Some(&D3D12_RANGE::default()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_flags_lose_dehydrate_and_every_non_pc_bit() {
        assert_eq!(pc_build_flags(CONSOLE_DEHYDRATE | 0x4 | 0x2), 0x6);
        assert_eq!(pc_build_flags(0xFFFF_FFFF), 0x3F);
        assert_eq!(pc_build_flags(0x40 | 0x80 | 0x20), 0x20, "PC OMM bits 0x40/0x80 are not the title's");
        assert_eq!(pc_build_flags(0), 0);
    }

    /// retired storage is released only `after` frames past its retirement AND once the GPU marks
    /// taken then are reached; stages go in order; marks are taken once per call.
    #[test]
    fn retired_storage_waits_for_frames_then_for_the_gpu_marks() {
        let mut s: Stages<u64, &str> = Stages::default();
        let gpu = std::cell::Cell::new(0u64);
        let taken = std::cell::Cell::new(0u32);
        let mut signalled = 10u64;
        s.seal(100, "a");
        s.seal(101, "b");
        // Too early: nothing stamped, nothing released, no marks taken.
        assert!(s.release(110, 16, || { taken.set(taken.get() + 1); signalled }, |m| gpu.get() >= *m).is_empty());
        assert_eq!(taken.get(), 0);
        // Frame 116: "a" is due and stamped with the GPU position signalled now (10); not reached yet.
        assert!(s.release(116, 16, || { taken.set(taken.get() + 1); signalled }, |m| gpu.get() >= *m).is_empty());
        assert_eq!(taken.get(), 1);
        signalled = 20;
        gpu.set(15);
        // Frame 117: "b" stamped with 20; "a" (10) reached -> released, "b" (20) not.
        assert_eq!(s.release(117, 16, || { taken.set(taken.get() + 1); signalled }, |m| gpu.get() >= *m), vec!["a"]);
        gpu.set(20);
        assert_eq!(s.release(118, 16, || signalled, |m| gpu.get() >= *m), vec!["b"]);
        assert_eq!(s.held().count(), 0);
        // A stage never released before an older one: "c" reached, "d" older and not.
        let mut s: Stages<u64, &str> = Stages::default();
        s.seal(0, "d");
        assert!(s.release(16, 16, || 50, |m| gpu.get() >= *m).is_empty());
        s.seal(1, "c");
        assert!(s.release(17, 16, || 5, |m| gpu.get() >= *m).is_empty(), "the older stage holds the newer");
        gpu.set(50);
        assert_eq!(s.release(18, 16, || 99, |m| gpu.get() >= *m), vec!["d", "c"]);
        assert_eq!(s.take_all(), Vec::<&str>::new());
    }

    #[test]
    fn typeless_index_formats_are_read_as_unsigned() {
        assert_eq!(pc_index_format(53), Some((57, 2)), "R16_TYPELESS, as the title passes it (run 149)");
        assert_eq!(pc_index_format(57), Some((57, 2)));
        assert_eq!(pc_index_format(39), Some((42, 4)));
        assert_eq!(pc_index_format(42), Some((42, 4)));
        assert_eq!(pc_index_format(0), Some((0, 0)));
        assert_eq!(pc_index_format(56), None, "R16_UNORM is no index format");
    }

    #[test]
    fn instance_flags_keep_only_the_four_pc_flags() {
        assert_eq!(pc_instance_flags(0xC0 | 0x4), 0x4, "TAPU16 dropped");
        assert_eq!(pc_instance_flags(0x40 | 0x1), 0x1, "TAPU4 dropped");
        assert_eq!(pc_instance_flags(0x30 | 0x8), 0x8, "the PC's OMM bits are not passed");
        assert_eq!(pc_instance_flags(0xFF), 0x0F);
    }

    #[test]
    fn sizes_grow_only_up_in_256_byte_or_64k_steps() {
        assert_eq!(grown_size(0, 1), Some(256));
        assert_eq!(grown_size(0, 1152), Some(1280));
        assert_eq!(grown_size(1280, 1280), None);
        assert_eq!(grown_size(1280, 1281), Some(1536));
        assert_eq!(grown_size(0, POOLED_MAX), Some(POOLED_MAX));
        assert_eq!(grown_size(0, POOLED_MAX + 1), Some(POOLED_MAX + 65536));
        assert_eq!(grown_size(1 << 20, 4096), None);
    }

    #[test]
    fn pool_ranges_are_first_fit_and_merge_when_freed() {
        let mut r = Ranges::new(4096);
        assert_eq!((r.alloc(1024), r.alloc(1024), r.alloc(1024)), (Some(0), Some(1024), Some(2048)));
        assert_eq!(r.alloc(2048), None, "only 1024 left");
        r.free(1024, 1024);
        assert_eq!(r.alloc(512), Some(1024), "first fit");
        r.free(0, 1024);
        r.free(1024, 512);
        r.free(2048, 1024);
        assert_eq!(r, Ranges::new(4096), "everything merged back into one range");
        assert_eq!(r.free_bytes(), 4096);
    }

    #[test]
    fn the_gpu_table_is_sorted_by_console_address_in_four_dwords() {
        let t = gpu_table([(0x2_0000_0300u64, 0xAAAA_0000_1000u64), (0x1_0000_0100, 0xBBBB_0000_2000)].into_iter());
        assert_eq!(t, vec![0x100, 1, 0x2000, 0xBBBB, 0x300, 2, 0x1000, 0xAAAA]);
    }

    #[test]
    fn windows_translate_only_whole_ranges() {
        let w = Window { title: 0x1000, pc: 0x9000_0000, bytes: 0x100 };
        assert_eq!(w.pc_of(0x1000, 0x100), Some(0x9000_0000));
        assert_eq!(w.pc_of(0x10F0, 0x10), Some(0x9000_00F0));
        assert_eq!(w.pc_of(0x10F0, 0x11), None);
        assert_eq!(w.pc_of(0xFFF, 1), None);
    }
}
