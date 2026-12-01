//! The PC's ray-tracing structures for the title's, made on the card
//! (`BLACKBEBE_RT_NATIVE=1`; the translator's side is the native node test,
//! `blackbebe_shader::emit`).
//!
//! The title builds its structures with its own builder (translated
//! compute programs) into title memory by address ([`crate::memory`]). After
//! each of its builds two small passes of ours read the result there, in
//! the console's node format, and write what the PC's builder takes:
//!
//! - **leaves**: a bottom level's triangle nodes become two triangles a node
//!   (nine floats each; one the node does not have begins with a NaN), in the
//!   nodes' order, so PC primitive `2n + t` is triangle `t` of node `n`;
//! - **instances**: a top level's instance nodes become PC instance
//!   descriptions in the nodes' order: the transform back from the bottom
//!   level's stored space to the world, every mask bit, no flags, the PC
//!   address of the bottom level (looked up by its title address) and its
//!   first triangle node as the id. The pass also writes the top level's
//!   entry of the table the native node test finds a walk's structure by
//!   (the root moves with every build).
//!
//! [`crate::rtnative`] is the same reading on the CPU, and what the card
//! test checks these passes against.
//!
//! [`Native`] holds the PC structures by the title address of the structure
//! each stands for and records the passes and the builds on a list, at the
//! place the caller says the title's own build has been recorded.

use std::collections::HashMap;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::rtpc::Ranges;

/// Top-level structures the table has room for
/// (`blackbebe_shader::emit::NATIVE_SLOTS` - 1).
pub const TOPS: usize = 15;
/// The table's bytes: a count, then 16 bytes an entry
/// (`blackbebe_shader::emit::NATIVE_TABLE_ENTRIES`).
const TABLE_BYTES: u64 = 16 + 16 * TOPS as u64;

const PRELUDE: &str = r#"
cbuffer C : register(b0) { uint vaLo; uint vaHi; uint count; uint outAt; uint entry; uint lookupCount; uint stamp; uint pad1; };
static const uint MARKS = 131072;
ByteAddressBuffer directory : register(t0);            // title memory by address: two dwords a 64 KiB page
RWByteAddressBuffer copies[] : register(u0, space1);   // its numbered copies (0: none)
// Where the 64-byte node at address + off is: (copy, byte).
uint2 where(uint lo, uint hi, uint off) {
    uint a = lo + off;
    uint h = hi + (a < lo ? 1u : 0u);
    uint page = min((a >> 16) | ((h & 0xff) << 16), 0x1fffffu);
    uint2 e = directory.Load2(page * 8);
    return uint2(e.x & 0x7fffffff, e.y + (a & 0xffff));
}
uint4 words(uint2 at, uint byte) { return copies[NonUniformResourceIndex(at.x)].Load4(at.y + byte); }
bool finite(uint3 v) { return all((v & 0x7f800000) != 0x7f800000); }
"#;

/// A bottom level's triangle nodes as triangles.
const LEAVES: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), UAV(u0), SRV(t1), UAV(u1), UAV(u2)"
RWByteAddressBuffer vertices : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (n >= count) return;
    uint2 h = where(vaLo, vaHi, 0);
    uint4 h0 = words(h, 0), h3 = words(h, 48);
    // (flags, nodes, crc, elements) and (root, first, parents, compression)
    bool bottom = (h0.x & 0xffff) == 6 && (h0.x & 0x80000000) != 0 && (h0.x & 0x01090000) == 0;
    uint3 v[4];
    uint4 d = uint4(0, 0xffffffff, 0, 0);
    if (bottom && n < h0.w) {
        uint2 w = where(vaLo, vaHi, h3.y + 64 * n);
        uint4 a = words(w, 0), b = words(w, 16), c = words(w, 32);
        d = words(w, 48);
        v[0] = a.xyz; v[1] = uint3(a.w, b.x, b.y); v[2] = uint3(b.z, b.w, c.x); v[3] = uint3(c.y, c.z, c.w);
    } else {
        v[0] = v[1] = v[2] = v[3] = uint3(0, 0, 0);
    }
    uint o = outAt + 72 * n;
    for (uint t = 0; t < 2; t++) {
        // The byte of the triangle: bits 1:0 the vertex barycentric I weighs, 3:2 the one J weighs.
        uint sel = d.w >> (8 * t);
        uint i = sel & 3, j = (sel >> 2) & 3;
        uint f = (3 - i - j) & 3;
        // Triangle 0 is the node's vertices 0 1 2, triangle 1 its 1 3 2.
        uint3 map = t == 0 ? uint3(0, 1, 2) : uint3(1, 3, 2);
        uint3 p0 = v[map[f % 3]], p1 = v[map[i % 3]], p2 = v[map[j % 3]];
        bool there = d.y != 0xffffffff && (t == 0 || (d.x & 0x80) != 0) && f < 3 && i < 3 && j < 3
            && finite(p0) && finite(p1) && finite(p2);
        if (!there) { p0 = p1 = p2 = uint3(0x7fc00000, 0x7fc00000, 0x7fc00000); }
        vertices.Store3(o, p0); vertices.Store3(o + 12, p1); vertices.Store3(o + 24, p2);
        o += 36;
    }
}
"#;

/// A top level's instance nodes as PC instances, and its table entry.
const INSTANCES: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), UAV(u0), SRV(t1), UAV(u1), UAV(u2)"
RWByteAddressBuffer instances : register(u0);
ByteAddressBuffer lookup : register(t1);   // sorted, 24 bytes each: title address low, high, PC address low, high, the mark's number
RWByteAddressBuffer table : register(u1);
RWByteAddressBuffer marks : register(u2);  // a dword a bottom level: when a top level last named it; then the ones named that have no PC structure
bool less64(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (n >= count) return;
    uint2 h = where(vaLo, vaHi, 0);
    uint4 h0 = words(h, 0), h3 = words(h, 48);
    bool top = (h0.x & 0xffff) == 6 && (h0.x & 0x80000000) == 0 && (h0.x & 0x01090000) == 0;
    if (n == 0) {
        // The root node's address with its kind, the root's pointer, the first instance node.
        uint off = (h3.x >> 3) * 64;
        uint lo = vaLo + off;
        uint hi = vaHi + (lo < vaLo ? 1u : 0u);
        uint4 e = top ? uint4(lo | (h3.x & 7), hi, h3.x, h3.y / 64) : uint4(0, 0, 0, 0);
        table.Store4(16 + 16 * entry, e);
        // (After the marks: the count they are of, for the host to know a copy of them by.)
        marks.Store(4 * MARKS + 8 * 256, stamp + 1);
    }
    uint4 r0 = uint4(asuint(1.0), 0, 0, 0), r1 = uint4(0, asuint(1.0), 0, 0), r2 = uint4(0, 0, asuint(1.0), 0);
    uint4 last = uint4(0, 0, 0, 0);
    if (top && n < h0.w) {
        uint2 w0 = where(vaLo, vaHi, h3.y + 128 * n);
        uint2 w1 = where(vaLo, vaHi, h3.y + 128 * n + 64);
        uint4 meta = words(w0, 48);            // id and mask, contribution and flags, root, bottom level / 256
        uint4 a = words(w1, 0), b = words(w1, 16), c = words(w1, 32);
        float3 offset = asfloat(a.xyz);
        float3 x = float3(1, 0, 0), y = float3(0, 1, 0), z = float3(0, 0, 1);
        if ((meta.z & 0x80000000) == 0) {
            x = asfloat(uint3(a.w, b.x, b.y)); y = asfloat(uint3(b.z, b.w, c.x)); z = asfloat(uint3(c.y, c.z, c.w));
        }
        // The inverse of p -> (x.p, y.p, z.p) + offset.
        float3 c0 = cross(y, z), c1 = cross(z, x), c2 = cross(x, y);
        float det = dot(x, c0);
        uint2 blas = uint2(meta.w << 8, meta.w >> 24);
        uint lo = 0, hi = lookupCount;
        [loop] while (lo < hi) {
            uint mid = (lo + hi) / 2;
            if (less64(lookup.Load2(mid * 24), blas)) lo = mid + 1; else hi = mid;
        }
        uint2 pc = uint2(0, 0);
        bool rootless = (meta.z & 0x3fffffff) == 0x3fffffff;
        if (lo < lookupCount) {
            uint4 e = lookup.Load4(lo * 24);
            if (e.x == blas.x && e.y == blas.y) {
                pc = e.zw;
                // Named now: the host keeps what top levels name.
                uint mark = lookup.Load(lo * 24 + 16);
                if (mark < MARKS) marks.Store(4 * mark, stamp);
            }
        }
        if (pc.x == 0 && pc.y == 0 && !rootless && (blas.x != 0 || blas.y != 0)) {
            // Named, and no PC structure: said, for the host to make it again if it gave it up.
            marks.Store2(4 * MARKS + 8 * (((blas.x >> 8) ^ (blas.y * 31)) & 255), blas);
        }
        bool ok = (pc.x != 0 || pc.y != 0) && !rootless && det != 0 && (asuint(det) & 0x7f800000) != 0x7f800000;
        if (ok) {
            float3 i0 = float3(c0.x, c1.x, c2.x) / det, i1 = float3(c0.y, c1.y, c2.y) / det, i2 = float3(c0.z, c1.z, c2.z) / det;
            float3 t = -float3(dot(i0, offset), dot(i1, offset), dot(i2, offset));
            // The bottom level's first triangle node: its header's dword 13, in nodes.
            uint first = words(where(blas.x, blas.y, 0), 48).y / 64;
            uint4 q0 = asuint(float4(i0, t.x)), q1 = asuint(float4(i1, t.y)), q2 = asuint(float4(i2, t.z));
            if (finite(q0.xyz) && finite(q1.xyz) && finite(q2.xyz) && finite(uint3(q0.w, q1.w, q2.w))) {
                r0 = q0; r1 = q1; r2 = q2;
                last = uint4((first & 0xffffff) | 0xff000000, 0, pc.x, pc.y);
            }
        }
    }
    uint o = outAt + 64 * n;
    instances.Store4(o, r0); instances.Store4(o + 16, r1); instances.Store4(o + 32, r2); instances.Store4(o + 48, last);
}
"#;

/// The compiler's switch for a descriptor table without an upper bound (the
/// copies' run): D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES.
const UNBOUNDED_TABLES: u32 = windows::Win32::Graphics::Direct3D::Fxc::D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES;

fn fxc(prelude: &str, source: &str) -> Result<Vec<u8>, String> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;
    let text = format!("{prelude}{source}");
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call; the out pointers are ours.
    let r = unsafe { D3DCompile(text.as_ptr().cast(), text.len(), s!("rt"), None, None, s!("main"), s!("cs_5_1"), UNBOUNDED_TABLES, 0, &mut code, Some(&mut errors)) };
    // SAFETY: a blob's own bytes.
    let bytes = |b: &ID3DBlob| unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec() };
    match (r, code) {
        (Ok(()), Some(c)) => Ok(bytes(&c)),
        (r, _) => Err(format!("{r:?}: {}", errors.map(|e| String::from_utf8_lossy(&bytes(&e)).into_owned()).unwrap_or_default())),
    }
}

/// Where a list finds title memory by address: the directory's address and
/// the start of the copies' run in the view heap bound on the list.
#[derive(Clone, Copy)]
pub struct Bound {
    pub directory: u64,
    pub copies: D3D12_GPU_DESCRIPTOR_HANDLE,
}

/// What the title built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Item {
    /// A bottom level at this title address of at most `triangles`
    /// triangles; `update`: the title refitted it (same triangles, moved).
    Bottom { va: u64, triangles: u32, update: bool },
    /// A top level of at most `instances` instance nodes.
    Top { va: u64, instances: u32 },
    /// A bottom level copied to `va` from `from`.
    Copy { va: u64, from: u64 },
}

struct Bottom {
    resource: ID3D12Resource,
    va: u64,
    size: u64,
    slot: Option<(usize, u64)>,
    /// Triangle nodes it has room for (two PC triangles each).
    leaves: u32,
    updatable: bool,
    /// Its dword of the marks ([`MARKS`]; `u32::MAX`: none left).
    id: u32,
    /// When it was made, and when a top level was last seen to name it.
    made: u64,
    named: u64,
}

struct Top {
    resource: ID3D12Resource,
    va: u64,
    instances: u32,
    descs: ID3D12Resource,
    entry: usize,
    built: u64,
    /// When the title last built it.
    asked: u64,
}

struct Pool {
    /// (None: given back to the card; its place in the list is taken by the
    /// next pool made.)
    buf: Option<ID3D12Resource>,
    va: u64,
    ranges: Ranges,
    /// The last count at which something was in it.
    busy: u64,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub bottoms: u64,
    pub refits: u64,
    pub tops: u64,
    pub refused: u64,
    pub structure_bytes: u64,
    pub pool_bytes: u64,
    /// Bottom levels no top level named for [`GRACE`] counts, given up; and
    /// those of them made again because one was named after all.
    pub given_up: u64,
    pub made_again: u64,
    /// Pools with nothing in them for [`POOL_IDLE`] counts, given back to the card.
    pub pools_released: u64,
    /// The leaves pass's output and the builds' scratch memory, as large as
    /// the largest call needed.
    pub work_bytes: u64,
}

/// What one [`Native::record`] did.
#[derive(Default)]
pub struct Outcome {
    /// Table entries whose PC structure is now at this address: their views
    /// are to be written (`entry`, PC address).
    pub views: Vec<(usize, u64)>,
    pub refused: Vec<String>,
}

/// Bottom levels with a mark of their own (the pass's `MARKS`), and places
/// for the ones named that have no PC structure.
const MARKS: u32 = 1 << 17;
const MISSING: u32 = 256;
const MARK_BYTES: u64 = 4 * MARKS as u64 + 8 * MISSING as u64 + 256;
/// Counts a bottom level given up is kept after it left the instances
/// pass's table: every top level is built again within [`AGAIN`] counts, so
/// none names it any more when it goes.
const KEPT: u64 = 96;
/// Counts ([`Native::tick`]) a bottom level is kept without a top level
/// naming it, counts between two looks at the marks, counts until a look's
/// copy is read (the list that made it has run), and counts after which a
/// top level the title did not build is built again from what is there
/// (its instances are named again, and it names nothing given up).
const GRACE: u64 = 300;
const LOOK: u64 = 32;
const LOOK_READ: u64 = 8;
const AGAIN: u64 = 32;
const POOLED_MAX: u64 = 4 << 20;
const POOL_CHUNK: u64 = 32 << 20;
/// Counts a pool stays although nothing is in it.
const POOL_IDLE: u64 = 120;

/// The PC structures for the title's. One for the device; behind the
/// caller's lock.
pub struct Native {
    device: ID3D12Device5,
    root: ID3D12RootSignature,
    leaves: ID3D12PipelineState,
    instances: ID3D12PipelineState,
    bottoms: HashMap<u64, Bottom>,
    tops: HashMap<u64, Top>,
    /// The title address of the top level each table entry is for (0: free).
    entries: [u64; TOPS],
    pools: Vec<Pool>,
    /// The instances pass's table of bottom levels, remade when one is
    /// added or moves.
    lookup: Option<(ID3D12Resource, u32)>,
    lookup_dirty: bool,
    table: ID3D12Resource,
    /// Scratch of the leaves pass and of the builds, grown as needed.
    vertices: Option<(ID3D12Resource, u64)>,
    scratch: Option<(ID3D12Resource, u64)>,
    /// What lists already recorded may still use, with the count it was
    /// retired at ([`Native::tick`]).
    retired: Vec<(u64, ID3D12Resource)>,
    retired_ranges: Vec<(u64, usize, u64, u64)>,
    now: u64,
    /// See [`MARKS`]: the buffer the instances pass marks in, zeros to clear
    /// its second part with, the copy of it not read yet (with its count),
    /// and when the last copy was made.
    marks: ID3D12Resource,
    zeros: ID3D12Resource,
    pending: Option<(ID3D12Resource, u64)>,
    looked: u64,
    free_ids: Vec<u32>,
    next_id: u32,
    /// Bottom levels given up, with their triangle nodes; those of them a
    /// top level named since.
    gone: HashMap<u64, u32>,
    wanted: Vec<u64>,
    pub stats: Stats,
}

// SAFETY: PC D3D12 interfaces are free-threaded; used under the caller's lock.
unsafe impl Send for Native {}

fn align(x: u64) -> u64 {
    x.max(256).next_multiple_of(256)
}

impl Native {
    pub fn new(device: &ID3D12Device) -> Result<Self, String> {
        let device: ID3D12Device5 = device.cast().map_err(|e| format!("no ID3D12Device5: {e}"))?;
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a feature query into our structure.
        unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), std::mem::size_of_val(&o5) as u32) }.map_err(|e| format!("CheckFeatureSupport: {e}"))?;
        if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            return Err(format!("the device's ray tracing tier is {}: no ray queries", o5.RaytracingTier.0));
        }
        let (leaves, instances) = (fxc(PRELUDE, LEAVES)?, fxc(PRELUDE, INSTANCES)?);
        let pso = |root: &ID3D12RootSignature, code: &[u8]| -> Result<ID3D12PipelineState, String> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            // SAFETY: the description lives through the call.
            let made: windows::core::Result<ID3D12PipelineState> = unsafe { device.CreateComputePipelineState(&desc) };
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            made.map_err(|e| format!("CreateComputePipelineState: {e}"))
        };
        // SAFETY: the compiled shader holds its root signature.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &leaves) }.map_err(|e| format!("CreateRootSignature: {e}"))?;
        let (leaves, instances) = (pso(&root, &leaves)?, pso(&root, &instances)?);
        let table = committed(&device, D3D12_HEAP_TYPE_DEFAULT, TABLE_BYTES.next_multiple_of(256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let marks = committed(&device, D3D12_HEAP_TYPE_DEFAULT, MARK_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let zeros = committed(&device, D3D12_HEAP_TYPE_UPLOAD, 8 * u64::from(MISSING), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        Ok(Native {
            device,
            root,
            leaves,
            instances,
            bottoms: HashMap::new(),
            tops: HashMap::new(),
            entries: [0; TOPS],
            pools: Vec::new(),
            lookup: None,
            lookup_dirty: true,
            table,
            vertices: None,
            scratch: None,
            retired: Vec::new(),
            retired_ranges: Vec::new(),
            now: 0,
            marks,
            zeros,
            pending: None,
            looked: 0,
            free_ids: Vec::new(),
            next_id: 0,
            gone: HashMap::new(),
            wanted: Vec::new(),
            stats: Stats::default(),
        })
    }

    /// The table the native node test reads: a raw view of all of it goes
    /// into the slot `blackbebe_shader::emit::NATIVE_FIRST` of the run.
    pub fn table(&self) -> &ID3D12Resource {
        &self.table
    }

    /// The PC structure of table entry `entry` (0: none).
    pub fn top_at(&self, entry: usize) -> u64 {
        self.tops.values().find(|t| t.entry == entry).map_or(0, |t| t.va)
    }

    /// The PC address of the bottom level for the title's at `va`.
    pub fn bottom_at(&self, va: u64) -> Option<u64> {
        self.bottoms.get(&va).map(|b| b.va)
    }

    /// Once a frame (or a submission): what was retired `after` counts ago
    /// is released.
    pub fn tick(&mut self, after: u64) {
        self.now += 1;
        let due = self.now.saturating_sub(after);
        self.retired.retain(|r| r.0 > due);
        let mut kept = Vec::new();
        for (at, pool, off, len) in std::mem::take(&mut self.retired_ranges) {
            if at > due {
                kept.push((at, pool, off, len));
            } else {
                self.pools[pool].ranges.free(off, len);
            }
        }
        self.retired_ranges = kept;
        // A pool with nothing in it (and nothing of it waiting above) for a
        // while goes back to the card; lists already recorded may still name
        // addresses in it, so it is kept as long as anything retired is.
        let now = self.now;
        for k in 0..self.pools.len() {
            let p = &mut self.pools[k];
            if p.buf.is_none() {
                continue;
            }
            if p.ranges.free_bytes() < POOL_CHUNK {
                p.busy = now;
            } else if now > p.busy + POOL_IDLE
                && let Some(buf) = p.buf.take()
            {
                self.retired.push((now, buf));
                self.stats.pool_bytes -= POOL_CHUNK;
                self.stats.pools_released += 1;
            }
        }
    }

    fn retire(&mut self, r: ID3D12Resource) {
        self.retired.push((self.now, r));
    }

    fn new_id(&mut self) -> u32 {
        if let Some(id) = self.free_ids.pop() {
            return id;
        }
        if self.next_id >= MARKS {
            return u32::MAX;
        }
        self.next_id += 1;
        self.next_id - 1
    }

    /// The last copy of the marks, once the list that made it has run: each
    /// bottom level's last naming, and the ones named that were given up.
    /// Then the bottom levels nothing named for [`GRACE`] counts are given up.
    fn read_marks(&mut self) {
        let Some((_, at)) = &self.pending else { return };
        if self.now < at + LOOK_READ {
            return;
        }
        let Some((back, at)) = self.pending.take() else { return };
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of MARK_BYTES (zeros until its copy has run).
        let words: Vec<u32> = unsafe {
            if back.Map(0, None, Some(&mut p)).is_err() {
                return;
            }
            let w = std::slice::from_raw_parts(p.cast::<u32>(), (MARK_BYTES / 4) as usize).to_vec();
            back.Unmap(0, None);
            w
        };
        if words[(MARKS + 2 * MISSING) as usize] != at as u32 + 1 {
            // The list with the copy has not run yet (or never will): later,
            // and after a while another look.
            if self.now < at + 4 * LOOK {
                self.pending = Some((back, at));
            }
            return;
        }
        for b in self.bottoms.values_mut() {
            let Some(&stamp) = words.get(b.id as usize) else { continue };
            let stamp = u64::from(stamp);
            if b.id < MARKS && stamp >= b.made && stamp <= at {
                b.named = b.named.max(stamp);
            }
        }
        for k in 0..MISSING as usize {
            let va = u64::from(words[MARKS as usize + 2 * k]) | u64::from(words[MARKS as usize + 2 * k + 1]) << 32;
            if va != 0 && self.gone.contains_key(&va) && !self.wanted.contains(&va) {
                self.wanted.push(va);
            }
        }
        // Not named up to this look, for GRACE counts: out of the table now
        // (a top level built from here on that names it says so, and it is
        // made again), and gone when every top level has been built again.
        let dead: Vec<u64> = self.bottoms.iter().filter(|(_, b)| b.id != u32::MAX && b.named.max(b.made) + GRACE < at).map(|(va, _)| *va).collect();
        for va in dead {
            let Some(b) = self.bottoms.remove(&va) else { continue };
            self.free_ids.push(b.id);
            if self.gone.len() > 1 << 20 {
                self.gone.clear();
            }
            self.gone.insert(va, b.leaves);
            self.stats.structure_bytes -= b.size;
            let when = self.now + KEPT;
            match b.slot {
                Some((pool, off)) => self.retired_ranges.push((when, pool, off, b.size)),
                None => self.retired.push((when, b.resource)),
            }
            self.lookup_dirty = true;
            self.stats.given_up += 1;
        }
    }

    /// For tests: the counts of [`Native::tick`] so far.
    pub fn now(&self) -> u64 {
        self.now
    }

    fn storage(&mut self, size: u64) -> Result<(ID3D12Resource, u64, Option<(usize, u64)>), String> {
        self.stats.structure_bytes += size;
        if size > POOLED_MAX {
            let r = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, size.next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            // SAFETY: our resource.
            let va = unsafe { r.GetGPUVirtualAddress() };
            return Ok((r, va, None));
        }
        let now = self.now;
        for (k, p) in self.pools.iter_mut().enumerate() {
            let Some(buf) = &p.buf else { continue };
            if let Some(off) = p.ranges.alloc(size) {
                p.busy = now;
                return Ok((buf.clone(), p.va + off, Some((k, off))));
            }
        }
        let buf = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, POOL_CHUNK, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        // SAFETY: our resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        let mut ranges = Ranges::new(POOL_CHUNK);
        let off = ranges.alloc(size).ok_or("a pooled structure larger than a pool")?;
        let pool = Pool { buf: Some(buf.clone()), va, ranges, busy: now };
        self.stats.pool_bytes += POOL_CHUNK;
        // (The place of a pool given back, if there is one: nothing names it any more.)
        let k = match self.pools.iter().position(|p| p.buf.is_none()) {
            Some(k) => {
                self.pools[k] = pool;
                k
            }
            None => {
                self.pools.push(pool);
                self.pools.len() - 1
            }
        };
        Ok((buf, va + off, Some((k, off))))
    }

    fn drop_bottom(&mut self, b: Bottom) {
        self.stats.structure_bytes -= b.size;
        match b.slot {
            Some((pool, off)) => self.retired_ranges.push((self.now, pool, off, b.size)),
            None => self.retire(b.resource),
        }
        self.lookup_dirty = true;
    }

    fn bottom_inputs(leaves: u32, updatable: bool, update: bool, geometry: &D3D12_RAYTRACING_GEOMETRY_DESC) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        let mut flags = if updatable {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
        };
        if update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        }
        let _ = leaves;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometry },
        }
    }

    fn geometry(leaves: u32, vertices: u64) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: 6 * leaves,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertices, StrideInBytes: 12 },
                },
            },
        }
    }

    fn grown(have: &mut Option<(ID3D12Resource, u64)>, need: u64, device: &ID3D12Device5, retired: &mut Vec<(u64, ID3D12Resource)>, now: u64) -> Result<ID3D12Resource, String> {
        if let Some((r, size)) = have
            && *size >= need
        {
            return Ok(r.clone());
        }
        let size = need.max(1 << 20).next_multiple_of(1 << 20);
        let r = committed(device, D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        if let Some((old, _)) = have.replace((r.clone(), size)) {
            retired.push((now, old));
        }
        Ok(r)
    }

    /// The passes and builds for what the title built, recorded on `list`
    /// (after the title's own builds of them). The list's compute root
    /// signature, pipeline and root arguments are ours afterwards; its
    /// descriptor heaps are not touched (`at.copies` is in the bound one).
    pub fn record(&mut self, list: &ID3D12GraphicsCommandList4, at: &Bound, items: &[Item]) -> Outcome {
        let mut out = Outcome::default();
        self.read_marks();
        // The title's own top levels of this call (the others below are ours).
        let asked: Vec<u64> = items.iter().filter_map(|i| if let Item::Top { va, .. } = i { Some(*va) } else { None }).collect();
        // Before the title's: bottom levels given up that a top level named
        // since (a few a call), and top levels the title has not built for a
        // while, from what is there now.
        let mut all: Vec<Item> = Vec::new();
        let again = self.wanted.len().min(64);
        for va in self.wanted.drain(..again).collect::<Vec<_>>() {
            if !self.bottoms.contains_key(&va)
                && let Some(leaves) = self.gone.remove(&va)
            {
                all.push(Item::Bottom { va, triangles: leaves, update: false });
                self.stats.made_again += 1;
            }
        }
        all.extend_from_slice(items);
        for (va, t) in &self.tops {
            if t.built + AGAIN < self.now && !asked.contains(va) {
                all.push(Item::Top { va: *va, instances: t.instances });
            }
        }
        let items = &all[..];
        // ---- bottom levels: what each needs ----
        struct Job {
            va: u64,
            leaves: u32,
            update: bool,
            vertices_at: u64,
            scratch_at: u64,
            dest: u64,
        }
        let mut jobs: Vec<Job> = Vec::new();
        let (mut vertex_bytes, mut scratch_bytes) = (0u64, 0u64);
        for item in items {
            let (va, leaves, mut update) = match *item {
                Item::Bottom { va, triangles, update } => (va, triangles, update),
                Item::Copy { va, from } => match self.bottoms.get(&from) {
                    Some(b) => (va, b.leaves, false),
                    None => {
                        out.refused.push(format!("copy to {va:#x}: no structure for its source {from:#x}"));
                        continue;
                    }
                },
                Item::Top { .. } => continue,
            };
            if va == 0 || va % 256 != 0 || leaves == 0 || leaves > 1 << 24 {
                out.refused.push(format!("bottom level {va:#x} of {leaves} triangles"));
                continue;
            }
            if jobs.iter().any(|j| j.va == va) {
                // Twice in one batch: the later one stands (built in full).
                jobs.retain(|j| j.va != va);
                update = false;
            }
            // A refit needs the structure it refits, made for as many nodes.
            let have = self.bottoms.get(&va).map(|b| (b.leaves, b.updatable));
            update &= have == Some((leaves, true));
            let geometry = Self::geometry(leaves, 0);
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: a size query; the description lives through the call.
            unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&Self::bottom_inputs(leaves, true, false, &geometry), &mut pre) };
            // (Every bottom level is made so that it can be refitted: the
            // title refits what it built without saying so beforehand.)
            // One made for as many nodes is built again where it is (the
            // title builds what moves anew every frame; the card runs lists
            // in order, so what read the old one has read it).
            let dest = if update || have.is_some_and(|h| h.0 == leaves) {
                let now = self.now;
                let b = self.bottoms.get_mut(&va).expect("it is there");
                // (Built again: as good as named.)
                b.named = now;
                b.va
            } else {
                let id = match self.bottoms.remove(&va) {
                    Some(old) => {
                        let id = old.id;
                        self.drop_bottom(old);
                        id
                    }
                    None => self.new_id(),
                };
                self.gone.remove(&va);
                let size = align(pre.ResultDataMaxSizeInBytes);
                match self.storage(size) {
                    Ok((resource, pc, slot)) => {
                        let now = self.now;
                        self.bottoms.insert(va, Bottom { resource, va: pc, size, slot, leaves, updatable: true, id, made: now, named: now });
                        self.lookup_dirty = true;
                        pc
                    }
                    Err(e) => {
                        out.refused.push(format!("bottom level {va:#x}: {e}"));
                        continue;
                    }
                }
            };
            let scratch = align(if update { pre.UpdateScratchDataSizeInBytes } else { pre.ScratchDataSizeInBytes });
            jobs.push(Job { va, leaves, update, vertices_at: vertex_bytes, scratch_at: scratch_bytes, dest });
            vertex_bytes += 72 * u64::from(leaves);
            scratch_bytes += scratch;
        }
        // ---- top levels ----
        struct TopJob {
            va: u64,
            instances: u32,
            scratch_at: u64,
        }
        let mut top_jobs: Vec<TopJob> = Vec::new();
        for item in items {
            let Item::Top { va, instances } = *item else { continue };
            if va == 0 || va % 256 != 0 || instances == 0 || instances > 1 << 20 {
                out.refused.push(format!("top level {va:#x} of {instances} instances"));
                continue;
            }
            top_jobs.retain(|j| j.va != va);
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            let inputs = top_inputs(instances, 0);
            // SAFETY: a size query.
            unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut pre) };
            if self.tops.get(&va).is_none_or(|t| t.instances < instances) {
                // A new one, or one with room for more: its entry stays.
                let entry = match self.tops.remove(&va) {
                    Some(old) => {
                        let entry = old.entry;
                        self.retire(old.resource);
                        self.retire(old.descs);
                        entry
                    }
                    None => match self.entries.iter().position(|e| *e == 0) {
                        Some(e) => e,
                        None => {
                            // The one built longest ago gives its entry up.
                            let Some((&gone, _)) = self.tops.iter().min_by_key(|t| t.1.asked) else {
                                out.refused.push(format!("top level {va:#x}: no entry"));
                                continue;
                            };
                            let old = self.tops.remove(&gone).expect("just found");
                            self.retire(old.resource);
                            self.retire(old.descs);
                            old.entry
                        }
                    },
                };
                // Room for half as many again: a top level grows by a few a frame.
                let room = instances + instances / 2 + 16;
                let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                // SAFETY: a size query.
                unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs(room, 0), &mut pre) };
                let made = (|| {
                    let resource = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, align(pre.ResultDataMaxSizeInBytes).next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
                    let descs = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, (64 * u64::from(room)).next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
                    Ok::<_, String>((resource, descs))
                })();
                match made {
                    Ok((resource, descs)) => {
                        // SAFETY: our resource.
                        let pc = unsafe { resource.GetGPUVirtualAddress() };
                        self.entries[entry] = va;
                        self.tops.insert(va, Top { resource, va: pc, instances: room, descs, entry, built: self.now, asked: self.now });
                        out.views.push((entry, pc));
                    }
                    Err(e) => {
                        self.entries[entry] = 0;
                        out.refused.push(format!("top level {va:#x}: {e}"));
                        continue;
                    }
                }
            }
            let room = self.tops[&va].instances.max(instances);
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: a size query.
            unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs(room, 0), &mut pre) };
            top_jobs.push(TopJob { va, instances, scratch_at: scratch_bytes });
            scratch_bytes += align(pre.ScratchDataSizeInBytes);
        }
        self.stats.refused += out.refused.len() as u64;
        if jobs.is_empty() && top_jobs.is_empty() {
            return out;
        }
        let now = self.now;
        let buffers = (|| {
            let vertices = if vertex_bytes > 0 { Some(Self::grown(&mut self.vertices, vertex_bytes, &self.device, &mut self.retired, now)?) } else { None };
            let scratch = Self::grown(&mut self.scratch, scratch_bytes, &self.device, &mut self.retired, now)?;
            Ok::<_, String>((vertices, scratch))
        })();
        self.stats.work_bytes = self.vertices.as_ref().map_or(0, |v| v.1) + self.scratch.as_ref().map_or(0, |v| v.1);
        let (vertices, scratch) = match buffers {
            Ok(b) => b,
            Err(e) => {
                out.refused.push(format!("scratch: {e}"));
                return out;
            }
        };
        // SAFETY: our resources.
        let scratch_va = unsafe { scratch.GetGPUVirtualAddress() };
        let stamp = self.now as u32;
        let consts = |va: u64, count: u32, out_at: u64, entry: u32, lookup: u32| -> [u32; 8] { [va as u32, (va >> 32) as u32, count, out_at as u32, entry, lookup, stamp, 0] };
        // SAFETY: our list, recording; our root signature and pipelines; addresses of our buffers and the caller's.
        unsafe {
            // What the title's builder wrote is there for what reads it now.
            list.ResourceBarrier(&[uav_barrier()]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRootShaderResourceView(1, at.directory);
            list.SetComputeRootDescriptorTable(2, at.copies);
            if let Some(vertices) = &vertices {
                let vertices_va = vertices.GetGPUVirtualAddress();
                list.SetPipelineState(&self.leaves);
                list.SetComputeRootUnorderedAccessView(3, vertices_va);
                // (The passes' other two views are not read by this one, but a root view must be set.)
                list.SetComputeRootShaderResourceView(4, at.directory);
                list.SetComputeRootUnorderedAccessView(5, self.table.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(6, self.marks.GetGPUVirtualAddress());
                for j in &jobs {
                    let c = consts(j.va, j.leaves, j.vertices_at, 0, 0);
                    list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                    list.Dispatch(j.leaves.div_ceil(64), 1, 1);
                }
                list.ResourceBarrier(&[uav_barrier(), transition(vertices, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                for j in &jobs {
                    let geometry = Self::geometry(j.leaves, vertices_va + j.vertices_at);
                    list.BuildRaytracingAccelerationStructure(
                        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: j.dest,
                            Inputs: Self::bottom_inputs(j.leaves, true, j.update, &geometry),
                            SourceAccelerationStructureData: if j.update { j.dest } else { 0 },
                            ScratchAccelerationStructureData: scratch_va + j.scratch_at,
                        },
                        None,
                    );
                    if j.update {
                        self.stats.refits += 1;
                    } else {
                        self.stats.bottoms += 1;
                    }
                }
                list.ResourceBarrier(&[uav_barrier(), transition(vertices, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            }
        }
        if !top_jobs.is_empty() {
            let lookup = match self.lookup_table() {
                Ok(l) => l,
                Err(e) => {
                    out.refused.push(format!("lookup table: {e}"));
                    return out;
                }
            };
            // SAFETY: as above.
            unsafe {
                list.SetPipelineState(&self.instances);
                list.SetComputeRootShaderResourceView(4, lookup.0);
                list.SetComputeRootUnorderedAccessView(5, self.table.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(6, self.marks.GetGPUVirtualAddress());
                for j in &top_jobs {
                    let t = self.tops.get_mut(&j.va).expect("made above");
                    t.built = now;
                    if asked.contains(&j.va) {
                        t.asked = now;
                    }
                    let descs_va = t.descs.GetGPUVirtualAddress();
                    // (Every instance the structure has room for: the title's
                    // structure may have more instance nodes than it said, and
                    // one past the title's count is an instance of nothing.)
                    let room = t.instances.max(j.instances);
                    let c = consts(j.va, room, 0, t.entry as u32, lookup.1);
                    list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                    list.SetComputeRootUnorderedAccessView(3, descs_va);
                    list.Dispatch(room.div_ceil(64), 1, 1);
                    list.ResourceBarrier(&[uav_barrier(), transition(&t.descs, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                    list.BuildRaytracingAccelerationStructure(
                        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: t.va,
                            Inputs: top_inputs(room, descs_va),
                            SourceAccelerationStructureData: 0,
                            ScratchAccelerationStructureData: scratch_va + j.scratch_at,
                        },
                        None,
                    );
                    list.ResourceBarrier(&[uav_barrier(), transition(&t.descs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    self.stats.tops += 1;
                }
                // Every now and then: the marks copied out for a later call to
                // read, and their second part cleared.
                if self.pending.is_none()
                    && now >= self.looked + LOOK
                    && let Ok(back) = committed(&self.device, D3D12_HEAP_TYPE_READBACK, MARK_BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)
                {
                    list.ResourceBarrier(&[uav_barrier(), transition(&self.marks, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.CopyBufferRegion(&back, 0, &self.marks, 0, MARK_BYTES);
                    list.ResourceBarrier(&[transition(&self.marks, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    list.CopyBufferRegion(&self.marks, 4 * u64::from(MARKS), &self.zeros, 0, 8 * u64::from(MISSING));
                    list.ResourceBarrier(&[transition(&self.marks, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    self.pending = Some((back, now));
                    self.looked = now;
                }
            }
        }
        out
    }

    /// The instances pass's table: its address and entry count.
    fn lookup_table(&mut self) -> Result<(u64, u32), String> {
        if !self.lookup_dirty
            && let Some((r, n)) = &self.lookup
        {
            // SAFETY: our resource.
            return Ok((unsafe { r.GetGPUVirtualAddress() }, *n));
        }
        // Sorted by title address: its two dwords, the PC address's two, the bottom level's mark.
        let mut rows: Vec<(u64, u64, u32)> = self.bottoms.iter().map(|(va, b)| (*va, b.va, b.id)).collect();
        rows.sort_unstable();
        let words: Vec<u32> = rows.iter().flat_map(|&(c, p, id)| [c as u32, (c >> 32) as u32, p as u32, (p >> 32) as u32, id, 0]).collect();
        let n = rows.len() as u32;
        let r = committed(&self.device, D3D12_HEAP_TYPE_UPLOAD, (words.len() as u64 * 4).max(256), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut p = std::ptr::null_mut();
        // SAFETY: an upload buffer of at least this size.
        unsafe {
            r.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
            std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
            r.Unmap(0, None);
        }
        // SAFETY: our resource.
        let va = unsafe { r.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.lookup.replace((r, n)) {
            self.retire(old);
        }
        self.lookup_dirty = false;
        Ok((va, n))
    }
}

fn top_inputs(instances: u32, descs: u64) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        // (Built anew whenever the title builds its own, every frame.)
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
        NumDescs: instances,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs },
    }
}

fn committed(device: &ID3D12Device5, heap: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: a new resource of our device.
    unsafe { device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.map_err(|e| format!("a {bytes}-byte buffer: {e}"))?;
    r.ok_or_else(|| "no resource".into())
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
        ..Default::default()
    }
}

/// A transition that does not hold the resource (it outlives the call).
fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a copy of the pointer without a reference of its own; never dropped.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
        ..Default::default()
    }
}

// ---- in the game ----

/// `BLACKBEBE_RT_NATIVE=1`: the title's ray-tracing structures get PC ones
/// beside them, and (the translator reads the same switch) the node test is
/// answered by the PC's ray queries.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_NATIVE").is_ok_and(|v| v.trim() == "1"))
}

struct Game {
    native: Native,
    /// View heaps whose run of title memory views has our table and
    /// structure views: the heap (by its address; a title has one, for its
    /// life) and the run's first slot.
    heaps: Vec<(usize, u32)>,
    frame: u64,
    said: u32,
}

static GAME: std::sync::Mutex<Option<Result<Game, String>>> = std::sync::Mutex::new(None);

fn rd32(p: usize) -> u32 {
    // SAFETY: callers pass addresses inside structures the title handed to the call in progress.
    unsafe { (p as *const u32).read_unaligned() }
}
fn rd64(p: usize) -> u64 {
    // SAFETY: as rd32.
    unsafe { (p as *const u64).read_unaligned() }
}

/// One build description (48 bytes at `d`; the PC's layout, which the
/// console's header shares) as an [`Item`]. `extra`: a batched description's
/// extra options (size, pointer), which can say that a top level has more
/// instance nodes than descriptions; `margin`: triangle nodes a bottom level
/// may have beyond its triangles (a structure built offline may have split
/// some).
fn item(d: usize, extra: Option<(usize, usize)>, margin: bool) -> Option<Item> {
    let (va, kind, flags, count, layout, descs) = (rd64(d), rd32(d + 8), rd32(d + 12), rd32(d + 16), rd32(d + 20), rd64(d + 24) as usize);
    if kind == 0 {
        let mut instances = count;
        if let Some((size, stream)) = extra
            && stream != 0
        {
            // 16-byte parameter blocks, each beginning with its type; type 1
            // has the number of instance nodes allocated in its third dword.
            for k in 0..(size / 16).min(8) {
                let allocated = rd32(stream + 16 * k + 8);
                // (A number that can be one: not another block's float.)
                if rd32(stream + 16 * k) == 1 && allocated <= 16 * count + 4096 {
                    instances = instances.max(allocated);
                }
            }
        }
        return Some(Item::Top { va, instances });
    }
    if kind != 1 || layout > 1 || descs == 0 {
        return None;
    }
    let mut triangles = 0u64;
    for k in 0..count as usize {
        let g = if layout == 0 { descs + 56 * k } else { rd64(descs + 8 * k) as usize };
        if g == 0 || rd32(g) != 0 {
            continue;
        }
        let (index_format, indices, vertices) = (rd32(g + 16), rd32(g + 24), rd32(g + 28));
        triangles += u64::from(if index_format == 0 { vertices } else { indices } / 3);
    }
    if margin {
        triangles += triangles / 4 + 4;
    }
    (triangles > 0).then_some(Item::Bottom { va, triangles: triangles.min(1 << 24) as u32, update: flags & 0x20 != 0 })
}

/// The title's builder was called with `n` batched descriptions (80 bytes
/// each) on `list`; its own work is recorded. From the wrapper of the
/// builder's export, on the title's thread: the descriptions are read now.
pub fn batched(list: *const crate::object::Object, n: u32, descs: *const u8) {
    let items: Vec<Item> = (0..n as usize)
        .filter_map(|k| {
            let e = descs as usize + 80 * k;
            item(e, Some((rd64(e + 64) as usize, rd64(e + 72) as usize)), false)
        })
        .collect();
    at_this_place(list, items);
}

/// As [`batched`], for structures unpacked from what was built offline (48
/// bytes a description).
pub fn rehydrated(list: *const crate::object::Object, n: u32, descs: *const u8) {
    let items: Vec<Item> = (0..n as usize).filter_map(|k| item(descs as usize + 48 * k, None, true)).collect();
    at_this_place(list, items);
}

/// As [`batched`], for a structure copied (mode 0: as it is; 1: made smaller).
pub fn copied(list: *const crate::object::Object, to: u64, from: u64, mode: u32) {
    if mode <= 1 && to != from {
        at_this_place(list, vec![Item::Copy { va: to, from }]);
    }
}

fn at_this_place(list: *const crate::object::Object, items: Vec<Item>) {
    if items.is_empty() {
        return;
    }
    crate::list::external(list, Box::new(move |host| record_here(host, &items).unwrap_or(false)));
}

/// The PC's side of `items`, recorded on `host` where the title's builder
/// has just recorded its own. None or false: nothing was recorded.
fn record_here(host: &crate::host::HostList, items: &[Item]) -> Option<bool> {
    let heap = match crate::list::external_view_heap() {
        0 => return None,
        h => crate::descriptor::heap(h as crate::object::This).host()?,
    };
    let addresses: Vec<u64> = items
        .iter()
        .map(|i| match *i {
            Item::Bottom { va, .. } | Item::Top { va, .. } | Item::Copy { va, .. } => va,
        })
        .collect();
    // The structures' first pages, every numbered copy's view in the heap's
    // run, and the copies brought up to date when the list is sent.
    let ready = crate::memory::ready(host, heap, &addresses, &[], &[], crate::memory::Use::Reads, None)?;
    let list: ID3D12GraphicsCommandList4 = host.list.cast().ok()?;
    let mut guard = GAME.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let made = Native::new(&crate::host::host()?.device).map(|native| Game { native, heaps: Vec::new(), frame: 0, said: 0 });
        match &made {
            Ok(_) => tracing::info!("native ray tracing: PC structures are made of the title's (BLACKBEBE_RT_NATIVE=1)"),
            Err(e) => tracing::warn!("native ray tracing: {e}; the title's walks find no PC structure and miss"),
        }
        *guard = Some(made);
    }
    let game = guard.as_mut()?.as_mut().ok()?;
    let frame = crate::frame::current();
    if game.frame != frame {
        game.frame = frame;
        // (What a list recorded 16 frames ago used has run.)
        game.native.tick(16);
        if frame % 600 == 0 {
            let s = game.native.stats;
            tracing::info!(
                "native ray tracing: {} bottom levels built, {} refitted, {} top levels built, {} turned down, {} given up (no top level named them), {} of those made again so far; {} MB of PC structures in {} MB of pools ({} empty pools given back to the card so far), {} MB of working memory for the builds",
                s.bottoms,
                s.refits,
                s.tops,
                s.refused,
                s.given_up,
                s.made_again,
                s.structure_bytes >> 20,
                s.pool_bytes >> 20,
                s.pools_released,
                s.work_bytes >> 20
            );
        }
    }
    let first = ready.base + blackbebe_shader::emit::NATIVE_FIRST;
    let key = std::ptr::from_ref(heap) as usize;
    if !game.heaps.iter().any(|h| h.0 == key) {
        // A heap's first time: the table, and a structure's view in every
        // slot after it (one of no structure where there is none yet).
        heap.raw_uav_at(first, game.native.table(), 0, TABLE_BYTES.next_multiple_of(256));
        for entry in 0..TOPS {
            heap.structure_at(first + 1 + entry as u32, game.native.top_at(entry));
        }
        game.heaps.push((key, ready.base));
    }
    // SAFETY: an open list; the heap the title has bound (what the title set
    // is set again before its next draw or dispatch).
    unsafe { list.SetDescriptorHeaps(&[Some(heap.heap.clone())]) };
    // (The card meter's line for what follows, up to the title's next pipeline.)
    host.meter_pipeline("blackbebe: PC ray-tracing structures of the title's");
    let bound = Bound { directory: ready.directory, copies: heap.gpu_handle(ready.base) };
    let out = game.native.record(&list, &bound, items);
    for (entry, pc) in &out.views {
        for &(h, base) in &game.heaps {
            // SAFETY: a view heap of the title's, alive as long as the title's own (see `Game::heaps`).
            let heap = unsafe { &*(h as *const crate::descriptor::host::HostHeap) };
            heap.structure_at(base + blackbebe_shader::emit::NATIVE_FIRST + 1 + *entry as u32, *pc);
        }
    }
    for r in &out.refused {
        if game.said < 32 {
            game.said += 1;
            tracing::warn!("native ray tracing: not made: {r}");
        }
    }
    Some(true)
}
