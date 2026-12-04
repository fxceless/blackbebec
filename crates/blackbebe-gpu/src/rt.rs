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

use std::collections::{HashMap, HashSet, VecDeque};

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
float3 rcp_scale(uint cp) {
    uint e = 0xFEFEFE - (cp & 0xFFFFFF);
    return asfloat(uint3((e & 0xFF) << 23, ((e >> 8) & 0xFF) << 23, ((e >> 16) & 0xFF) << 23));
}
float cp_centre(float lo, float hi) { return (lo > 0.0f || hi < 0.0f) ? (lo + hi) * 0.5f : 0.0f; }
float3 cp_translation(float3 lo, float3 hi) {
    return float3(cp_centre(lo.x, hi.x), cp_centre(lo.y, hi.y), cp_centre(lo.z, hi.z));
}
float cp_cos(uint i) { return i == 0 ? 1.0f : (i == 1 ? 0.92387953f : (i == 2 ? 0.70710678f : (i == 3 ? 0.38268343f : 0.0f))); }
float3x3 cp_rotation(uint q) {
    uint rx = q & 3, ry = (q >> 2) & 3, rz = (q >> 4) & 3;
    float cx = cp_cos(rx), sx = cp_cos(4 - rx), cy = cp_cos(ry), sy = cp_cos(4 - ry), cz = cp_cos(rz), sz = cp_cos(4 - rz);
    float3x3 mx = float3x3(1.0f, 0.0f, 0.0f, 0.0f, cx, sx, 0.0f, -sx, cx);
    float3x3 my = float3x3(cy, 0.0f, -sy, 0.0f, 1.0f, 0.0f, sy, 0.0f, cy);
    float3x3 mz = float3x3(cz, sz, 0.0f, -sz, cz, 0.0f, 0.0f, 0.0f, 1.0f);
    return mul(mz, mul(my, mx));
}
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), UAV(u0), SRV(t1), UAV(u1), UAV(u2)"
RWByteAddressBuffer vertices : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (n >= count) return;
    uint2 h = where(vaLo, vaHi, 0);
    uint4 h0 = words(h, 0), h1 = words(h, 16), h2 = words(h, 32), h3 = words(h, 48);
    bool offline = (h0.x & 0x00020000) != 0;
    bool bottom = (h0.x & 0x80000000) != 0 && (h0.x & 0x01000000) == 0
        && (offline || ((h0.x & 0xffff) == 6 && (h0.x & 0x00090000) == 0));
    uint3 v[4];
    uint4 d = uint4(0, 0xffffffff, 0, 0);
    if (bottom && n < h0.w) {
        uint2 w = where(vaLo, vaHi, h3.y + 64 * n);
        uint4 a = words(w, 0), b = words(w, 16), c = words(w, 32);
        d = words(w, 48);
        v[0] = a.xyz; v[1] = uint3(a.w, b.x, b.y); v[2] = uint3(b.z, b.w, c.x); v[3] = uint3(c.y, c.z, c.w);
        uint cp = h3.w;
        if ((cp & 0xff000000) != 0) {
            float3 rcp = (cp & 0x80000000) != 0 ? rcp_scale(cp) : float3(1, 1, 1);
            float3 centre = (cp & 0x40000000) != 0
                ? cp_translation(asfloat(h1.xyz), asfloat(uint3(h1.w, h2.x, h2.y))) : float3(0, 0, 0);
            uint rot = (cp >> 24) & 0x3f;
            float3x3 inv = transpose(cp_rotation(rot));
            [unroll] for (uint k = 0; k < 4; k++) {
                float3 o = asfloat(v[k]) * rcp + centre;
                if (rot != 0) o = mul(inv, o);
                v[k] = asuint(o);
            }
        }
    } else {
        v[0] = v[1] = v[2] = v[3] = uint3(0, 0, 0);
    }
    uint3 nan3 = uint3(0x7fc00000, 0x7fc00000, 0x7fc00000);
    bool split_opaque = (pad1 & 1) != 0;
    bool is_opaque = (d.x & 1) != 0;
    uint o = outAt + 72 * n;
    uint o1 = outAt + 72 * count + 72 * n;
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
        if (!there) { p0 = p1 = p2 = nan3; }
        if (split_opaque) {
            if (is_opaque) {
                vertices.Store3(o, p0); vertices.Store3(o + 12, p1); vertices.Store3(o + 24, p2);
                vertices.Store3(o1, nan3); vertices.Store3(o1 + 12, nan3); vertices.Store3(o1 + 24, nan3);
            } else {
                vertices.Store3(o, nan3); vertices.Store3(o + 12, nan3); vertices.Store3(o + 24, nan3);
                vertices.Store3(o1, p0); vertices.Store3(o1 + 12, p1); vertices.Store3(o1 + 24, p2);
            }
            o1 += 36;
        } else {
            vertices.Store3(o, p0); vertices.Store3(o + 12, p1); vertices.Store3(o + 24, p2);
        }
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
                if ((pad1 & 1) != 0) {
                    uint mask = meta.x & 0xff000000;
                    uint iflags = meta.y & 0x0f000000;
                    uint ccw_bit = (meta.y >> 2) & 0x800000;
                    last = uint4((first & 0x7fffff) | ccw_bit | mask, iflags, pc.x, pc.y);
                } else {
                    last = uint4((first & 0xffffff) | 0xff000000, 0, pc.x, pc.y);
                }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlasOpacity {
    AllOpaque,
    AllNonOpaque,
    Mixed,
}

impl BlasOpacity {
    fn geom_count(self) -> usize {
        match self {
            BlasOpacity::Mixed => 2,
            BlasOpacity::AllOpaque | BlasOpacity::AllNonOpaque => 1,
        }
    }

    fn vertex_bytes(self, leaves: u32) -> u64 {
        match self {
            BlasOpacity::Mixed => 144 * u64::from(leaves),
            BlasOpacity::AllOpaque | BlasOpacity::AllNonOpaque => 72 * u64::from(leaves),
        }
    }
}

static OPACITY_HINTS: std::sync::Mutex<Option<HashMap<u64, BlasOpacity>>> = std::sync::Mutex::new(None);

fn note_opacity(va: u64, opacity: BlasOpacity) {
    let mut guard = OPACITY_HINTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if map.len() > 131_072 {
        map.clear();
    }
    map.insert(va, opacity);
}

pub(crate) fn note_opacity_flags(va: u64, has_opaque: bool, has_non_opaque: bool) {
    let op = match (has_opaque, has_non_opaque) {
        (true, false) => BlasOpacity::AllOpaque,
        (false, true) => BlasOpacity::AllNonOpaque,
        _ => BlasOpacity::Mixed,
    };
    note_opacity(va, op);
}

fn opacity_hint(va: u64) -> BlasOpacity {
    let guard = OPACITY_HINTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|m| m.get(&va).copied()).unwrap_or(BlasOpacity::Mixed)
}

struct Bottom {
    resource: ID3D12Resource,
    va: u64,
    size: u64,
    slot: Option<(usize, u64)>,
    /// Triangle nodes it has room for (two PC triangles each).
    leaves: u32,
    opacity: BlasOpacity,
    updatable: bool,
    compacted: bool,
    compacting: bool,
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
    buf: ID3D12Resource,
    va: u64,
    ranges: Ranges,
    idle: Option<u64>,
    temp: bool,
    class: u8,
    bytes: u64,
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
    pub compacted: u64,
    pub compacted_saved: u64,
    pub pools_freed: u64,
    pub fence_freed: u64,
    pub fence_freed_bytes: u64,
    pub fence_held: u64,
    pub fence_buffers: u64,
    pub fence_buffer_bytes: u64,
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
const KEPT_OLD: u64 = 96;
const KEPT_TRIM: u64 = 48;
/// Counts ([`Native::tick`]) a bottom level is kept without a top level
/// naming it, counts between two looks at the marks, counts until a look's
/// copy is read (the list that made it has run), and counts after which a
/// top level the title did not build is built again from what is there
/// (its instances are named again, and it names nothing given up).
const GRACE_OLD: u64 = 300;
const GRACE_TRIM: u64 = 120;
const LOOK_OLD: u64 = 32;
const LOOK_TRIM: u64 = 16;
const LOOK_READ: u64 = 8;
const AGAIN: u64 = 16;
const POOL_IDLE_OLD: u64 = 120;
const POOL_IDLE_TRIM: u64 = 24;
const COMPACT_READ: u64 = 16;
const POOLED_MAX: u64 = 4 << 20;

fn pool_chunk() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("BLACKBEBE_RT_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(16 << 20, |mb| mb.clamp(8, 64) << 20)
    })
}

fn classes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_POOL_CLASSES").is_ok_and(|v| v.trim() == "0") == false)
}

const SMALL_MAX: u64 = 256 << 10;
const SMALL_CHUNK: u64 = 4 << 20;
const CLASS_SMALL: u8 = 1;
const CLASS_DYNAMIC: u8 = 2;

fn pool_class(on: bool, size: u64, dynamic: bool) -> u8 {
    if !on {
        return 0;
    }
    (if size <= SMALL_MAX { CLASS_SMALL } else { 0 }) | if dynamic { CLASS_DYNAMIC } else { 0 }
}

fn class_chunk(class: u8, chunk: u64) -> u64 {
    if class & CLASS_SMALL != 0 { SMALL_CHUNK.min(chunk) } else { chunk }
}

fn place_in<'a>(pools: impl Iterator<Item = (usize, &'a mut Ranges, bool, u8)>, size: u64, temp: bool, class: u8) -> Option<(usize, u64)> {
    let mut order: Vec<(u64, usize, &'a mut Ranges)> = pools
        .filter(|p| p.2 == temp && p.3 == class)
        .filter_map(|(k, r, _, _)| {
            let free = r.free_bytes();
            (free >= size).then_some((free, k, r))
        })
        .collect();
    order.sort_unstable_by_key(|o| (o.0, o.1));
    order.into_iter().find_map(|(_, k, r)| r.alloc(size).map(|off| (k, off)))
}

fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_COMPACT").is_ok_and(|v| v.trim() == "1"))
}

fn trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_TRIM").is_ok_and(|v| v.trim() == "0") == false)
}

fn shrink_scratch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_SHRINK_SCRATCH").is_ok_and(|v| v.trim() == "0") == false)
}

fn top_fast_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_TOP_FAST_TRACE").is_ok_and(|v| v.trim() == "0") == false)
}

fn opaque_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_NATIVE_OPAQUE").is_ok_and(|v| v.trim() == "0") == false)
}

fn build_group_cap() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("BLACKBEBE_RT_BUILD_GROUP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(32 << 20, |mb| if mb == 0 { 0 } else { mb.clamp(4, 4096) << 20 })
    })
}

fn group_jobs(sizes: &[(u64, u64)], cap: u64) -> (Vec<(usize, u64, u64)>, u64, u64) {
    let mut at = Vec::with_capacity(sizes.len());
    let (mut group, mut v, mut s) = (0usize, 0u64, 0u64);
    let (mut max_v, mut max_s) = (0u64, 0u64);
    for &(jv, js) in sizes {
        if cap != 0 && (v > 0 || s > 0) && (v + jv > cap || s + js > cap) {
            group += 1;
            v = 0;
            s = 0;
        }
        at.push((group, v, s));
        v += jv;
        s += js;
        max_v = max_v.max(v);
        max_s = max_s.max(s);
    }
    (at, max_v, max_s)
}

fn rt_grace() -> u64 {
    if trim_on() { GRACE_TRIM } else { GRACE_OLD }
}
fn rt_look() -> u64 {
    if trim_on() { LOOK_TRIM } else { LOOK_OLD }
}
fn rt_kept() -> u64 {
    if trim_on() { KEPT_TRIM } else { KEPT_OLD }
}
fn rt_pool_idle() -> u64 {
    if trim_on() { POOL_IDLE_TRIM } else { POOL_IDLE_OLD }
}

fn fence_free_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_FENCE_FREE").is_ok_and(|v| v.trim() == "0") == false)
}

enum Held {
    Range(usize, u64, u64),
    Buffer(ID3D12Resource),
}

struct Dropped<H> {
    dropped: u64,
    due: u64,
    fence: u64,
    clear: Option<u64>,
    bytes: u64,
    held: H,
}

impl<H> Dropped<H> {
    fn step(&mut self, on: bool, now: u64, after: u64, oldest_top: Option<u64>, stamp: u64, past: impl Fn(u64) -> bool) -> Option<bool> {
        if self.due <= now.saturating_sub(after) && past(self.fence) {
            return Some(false);
        }
        if !on {
            return None;
        }
        if self.clear.is_none() && now > self.dropped && oldest_top.is_none_or(|b| b > self.dropped) {
            self.clear = Some(stamp);
        }
        self.clear.is_some_and(past).then_some(true)
    }
}

struct CompactPending {
    readback: ID3D12Resource,
    items: Vec<(u64, u64, u64)>,
    at: u64,
    fence: u64,
}

struct Compacting {
    va: u64,
    orig_pc: u64,
    new_res: ID3D12Resource,
    new_va: u64,
    new_size: u64,
    new_slot: Option<(usize, u64)>,
    at: u64,
    fence: u64,
}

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
    pools: Vec<Option<Pool>>,
    /// The instances pass's table of bottom levels, remade when one is
    /// added or moves.
    lookup: Option<(ID3D12Resource, u32)>,
    lookup_dirty: bool,
    table: ID3D12Resource,
    vertices: Option<(ID3D12Resource, u64, u64)>,
    scratch: Option<(ID3D12Resource, u64, u64)>,
    postbuild: Option<(ID3D12Resource, u64, u64)>,
    dynamic: HashSet<u64>,
    pending_compact: VecDeque<CompactPending>,
    to_compact: VecDeque<(u64, u64, u64)>,
    compacting: VecDeque<Compacting>,
    retired: Vec<(u64, u64, ID3D12Resource)>,
    retired_ranges: Vec<(u64, u64, usize, u64, u64)>,
    dropped: Vec<Dropped<Held>>,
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
    /// top level named since.
    gone: HashMap<u64, (u32, BlasOpacity)>,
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
            postbuild: None,
            dynamic: HashSet::new(),
            pending_compact: VecDeque::new(),
            to_compact: VecDeque::new(),
            compacting: VecDeque::new(),
            retired: Vec::new(),
            retired_ranges: Vec::new(),
            dropped: Vec::new(),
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
    pub fn tick(&mut self, after: u64) {
        self.now += 1;
        self.commit_compact();
        let due = self.now.saturating_sub(after);
        let fence_free = fence_free_on();
        if fence_free {
            let now = self.now;
            let mut early = (0u64, 0u64);
            self.retired.retain(|r| {
                let past = crate::host::retired_past(r.1);
                if past && r.0 > due && r.0 <= now {
                    early = (early.0 + 1, early.1 + unsafe { r.2.GetDesc() }.Width);
                    return false;
                }
                r.0 > due || !past
            });
            self.stats.fence_buffers += early.0;
            self.stats.fence_buffer_bytes += early.1;
        } else {
            self.retired.retain(|r| r.0 > due || !crate::host::retired_past(r.1));
        }
        if !self.dropped.is_empty() {
            let oldest_top = self.tops.values().map(|t| t.built).min();
            let stamp = crate::host::retire_stamp();
            let now = self.now;
            for mut d in std::mem::take(&mut self.dropped) {
                match d.step(fence_free, now, after, oldest_top, stamp, crate::host::retired_past) {
                    None => self.dropped.push(d),
                    Some(early) => {
                        if early {
                            self.stats.fence_freed += 1;
                            self.stats.fence_freed_bytes += d.bytes;
                            self.stats.fence_held += now - d.dropped;
                        }
                        match d.held {
                            Held::Range(pool, off, len) => {
                                if let Some(Some(p)) = self.pools.get_mut(pool) {
                                    p.ranges.free(off, len);
                                }
                            }
                            Held::Buffer(r) => drop(r),
                        }
                    }
                }
            }
        }
        let mut kept = Vec::new();
        for (at, fence, pool, off, len) in std::mem::take(&mut self.retired_ranges) {
            if at > due || !crate::host::retired_past(fence) {
                kept.push((at, fence, pool, off, len));
            } else if let Some(Some(p)) = self.pools.get_mut(pool) {
                p.ranges.free(off, len);
            }
        }
        self.retired_ranges = kept;
        let pool_idle = rt_pool_idle();
        let mut perm_live = self.pools.iter().filter(|p| p.as_ref().is_some_and(|p| !p.temp)).count();
        let now = self.now;
        for (idx, slot) in self.pools.iter_mut().enumerate() {
            let Some(p) = slot.as_mut() else { continue };
            let empty = p.ranges.free_bytes() == p.bytes && !self.retired_ranges.iter().any(|r| r.2 == idx) && !self.dropped.iter().any(|d| matches!(d.held, Held::Range(k, _, _) if k == idx));
            if empty {
                let since = *p.idle.get_or_insert(now);
                let wait = if p.temp { 16 } else { pool_idle };
                let may_free = p.temp || perm_live > 1;
                if may_free && now >= since + wait {
                    let (is_temp, bytes) = (p.temp, p.bytes);
                    let old = slot.take().expect("just checked").buf;
                    crate::host::retire_resource(old);
                    self.stats.pool_bytes = self.stats.pool_bytes.saturating_sub(bytes);
                    self.stats.pools_freed += 1;
                    if !is_temp {
                        perm_live -= 1;
                    }
                }
            } else {
                p.idle = None;
            }
        }
        if shrink_scratch_on() {
            const SHRINK_MIN: u64 = 8 << 20;
            const SHRINK_IDLE: u64 = 60;
            let now = self.now;
            let fence = crate::host::retire_stamp();
            for slot in [&mut self.vertices, &mut self.scratch, &mut self.postbuild] {
                if let Some((_, size, last_big)) = slot.as_ref()
                    && *size > SHRINK_MIN
                    && now >= *last_big + SHRINK_IDLE
                    && let Some((old, _, _)) = slot.take()
                {
                    self.retired.push((now, fence, old));
                }
            }
        }
    }

    fn retire(&mut self, r: ID3D12Resource) {
        self.retired.push((self.now, crate::host::retire_stamp(), r));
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
            if self.now < at + 4 * rt_look() {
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
        // (a top level built from here on that names it says so, and it is
        // made again), and gone when every top level has been built again.
        let grace = rt_grace();
        let kept = rt_kept();
        let dead: Vec<u64> = self.bottoms.iter().filter(|(_, b)| b.id != u32::MAX && b.named.max(b.made) + grace < at).map(|(va, _)| *va).collect();
        for va in dead {
            let Some(b) = self.bottoms.remove(&va) else { continue };
            self.free_ids.push(b.id);
            if self.gone.len() > 1 << 20 {
                self.gone.clear();
            }
            self.gone.insert(va, (b.leaves, b.opacity));
            self.stats.structure_bytes -= b.size;
            let when = self.now + kept;
            self.hold(b, when);
            self.stats.given_up += 1;
        }
    }

    pub fn memory_parts(&self) -> String {
        let width = |r: &ID3D12Resource| {
            unsafe { r.GetDesc() }.Width
        };
        let (mut pooled, mut own, mut own_n) = (0u64, 0u64, 0u64);
        let mut per = [(0u64, 0u64, 0u64, 0u64); 4];
        for p in self.pools.iter().flatten() {
            let c = &mut per[usize::from(p.class & 3)];
            c.0 += 1;
            c.1 += p.bytes;
            c.3 += p.ranges.free_bytes();
        }
        for b in self.bottoms.values() {
            if let Some((k, _)) = b.slot
                && let Some(Some(p)) = self.pools.get(k)
            {
                per[usize::from(p.class & 3)].2 += b.size;
            }
            match b.slot {
                Some(_) => pooled += b.size,
                None => {
                    own += b.size;
                    own_n += 1;
                }
            }
        }
        let waiting_ranges: u64 = self.retired_ranges.iter().map(|r| r.4).sum::<u64>() + self.dropped.iter().filter(|d| matches!(d.held, Held::Range(..))).map(|d| d.bytes).sum::<u64>();
        let live_pools: Vec<&Pool> = self.pools.iter().flatten().collect();
        let in_pools = live_pools.iter().map(|p| p.bytes).sum::<u64>();
        let holes = live_pools.iter().map(|p| p.ranges.free_bytes()).sum::<u64>();
        let quarter = live_pools.iter().filter(|p| p.bytes - p.ranges.free_bytes() < p.bytes / 4).count();
        const NAMES: [&str; 4] = ["large built once", "small built once", "large refitted", "small refitted"];
        let classes: Vec<String> = per
            .iter()
            .zip(NAMES)
            .filter(|(c, _)| c.0 > 0)
            .map(|(c, name)| format!("{name} {} pools {} MB ({} MB live, {} MB holes)", c.0, c.1 >> 20, c.2 >> 20, c.3 >> 20))
            .collect();
        let tops: u64 = self.tops.values().map(|t| width(&t.resource) + width(&t.descs)).sum();
        let waiting: u64 = self.retired.iter().map(|r| width(&r.2)).sum::<u64>()
            + self.dropped.iter().filter_map(|d| if let Held::Buffer(r) = &d.held { Some(width(r)) } else { None }).sum::<u64>();
        let s = &self.stats;
        let fence = format!(
            "; given back by the fence since the start (BLACKBEBE_RT_FENCE_FREE={}): {} bottom levels {} MB before the old {} counts ({:.1} counts after their drop on average), {} buffers {} MB before their 16 counts",
            u8::from(fence_free_on()),
            s.fence_freed,
            s.fence_freed_bytes >> 20,
            rt_kept() + 16,
            s.fence_held as f64 / s.fence_freed.max(1) as f64,
            s.fence_buffers,
            s.fence_buffer_bytes >> 20
        );
        let size = |s: &Option<(ID3D12Resource, u64, u64)>| s.as_ref().map_or(0, |s| s.1);
        format!(
            "{} bottom levels: {} MB in {} pools ({} MB live, {} MB waiting for the card, {} MB holes; {} pools under a quarter full), {} MB in {} buffers of their own; {} top levels {} MB; {} MB of buffers waiting to be released; vertices {} MB, scratch {} MB, postbuild {} MB (BLACKBEBE_RT_BUILD_GROUP_MB={}); pool classes (BLACKBEBE_RT_POOL_CLASSES={}): {}",
            self.bottoms.len(),
            in_pools >> 20,
            live_pools.len(),
            pooled >> 20,
            waiting_ranges >> 20,
            holes >> 20,
            quarter,
            own >> 20,
            own_n,
            self.tops.len(),
            tops >> 20,
            waiting >> 20,
            size(&self.vertices) >> 20,
            size(&self.scratch) >> 20,
            size(&self.postbuild) >> 20,
            build_group_cap() >> 20,
            u8::from(classes_on()),
            classes.join(", ")
        ) + &fence
    }

    /// For tests: the counts of [`Native::tick`] so far.
    pub fn now(&self) -> u64 {
        self.now
    }

    fn read_compact(&mut self) {
        while let Some(front) = self.pending_compact.front() {
            if self.now < front.at + COMPACT_READ || !crate::host::gpu_finished(front.fence) {
                break;
            }
            let batch = self.pending_compact.pop_front().expect("checked front");
            let mut p = std::ptr::null_mut();
            let bytes = (batch.items.len() as u64 * 16).max(256) as usize;
            let sizes: Vec<u64> = unsafe {
                if batch.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }), Some(&mut p)).is_err() {
                    continue;
                }
                let base = p as *const u8;
                let v = (0..batch.items.len())
                    .map(|k| (base.add(16 * k) as *const u64).read_unaligned())
                    .collect();
                batch.readback.Unmap(0, Some(&D3D12_RANGE::default()));
                v
            };
            for ((va, orig_pc, orig_size), compacted) in batch.items.into_iter().zip(sizes) {
                if compacted == 0 || compacted >= orig_size {
                    continue;
                }
                let new_size = align(compacted);
                if new_size >= orig_size || orig_size - new_size < 4096 {
                    continue;
                }
                if self.dynamic.contains(&va) {
                    continue;
                }
                if self.bottoms.get(&va).is_some_and(|b| b.va == orig_pc && !b.updatable && !b.compacted && !b.compacting) {
                    self.to_compact.push_back((va, orig_pc, new_size));
                }
            }
        }
    }

    fn commit_compact(&mut self) {
        const COMPACT_COMMIT: u64 = 16;
        while let Some(front) = self.compacting.front() {
            if self.now < front.at + COMPACT_COMMIT || !crate::host::gpu_finished(front.fence) {
                break;
            }
            let c = self.compacting.pop_front().expect("checked front");
            let still_matches = self
                .bottoms
                .get(&c.va)
                .is_some_and(|b| b.va == c.orig_pc && !b.updatable && !b.compacted);
            if still_matches {
                let b = self.bottoms.get_mut(&c.va).expect("checked above");
                let old_res = std::mem::replace(&mut b.resource, c.new_res);
                let old_size = std::mem::replace(&mut b.size, c.new_size);
                let old_slot = std::mem::replace(&mut b.slot, c.new_slot);
                b.va = c.new_va;
                b.compacted = true;
                b.compacting = false;
                self.stats.structure_bytes = self.stats.structure_bytes.saturating_sub(old_size);
                self.stats.compacted += 1;
                self.stats.compacted_saved += old_size.saturating_sub(c.new_size);
                let when = self.now + rt_kept();
                let fence = crate::host::retire_stamp();
                match old_slot {
                    Some((pool, off)) => self.retired_ranges.push((when, fence, pool, off, old_size)),
                    None => self.retired.push((when, fence, old_res)),
                }
                self.lookup_dirty = true;
            } else {
                self.stats.structure_bytes = self.stats.structure_bytes.saturating_sub(c.new_size);
                let when = self.now;
                let fence = crate::host::retire_stamp();
                match c.new_slot {
                    Some((pool, off)) => self.retired_ranges.push((when, fence, pool, off, c.new_size)),
                    None => self.retired.push((when, fence, c.new_res)),
                }
            }
        }
    }

    fn storage(&mut self, size: u64, temp: bool, dynamic: bool) -> Result<(ID3D12Resource, u64, Option<(usize, u64)>), String> {
        self.stats.structure_bytes += size;
        if size > POOLED_MAX {
            let r = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, size.next_multiple_of(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            // SAFETY: our resource.
            let va = unsafe { r.GetGPUVirtualAddress() };
            return Ok((r, va, None));
        }
        let class = pool_class(classes_on(), size, dynamic);
        let candidates = self.pools.iter_mut().enumerate().filter_map(|(k, p)| p.as_mut().map(|p| (k, &mut p.ranges, p.temp, p.class)));
        if let Some((k, off)) = place_in(candidates, size, temp, class) {
            let p = self.pools[k].as_mut().expect("just placed in it");
            p.idle = None;
            return Ok((p.buf.clone(), p.va + off, Some((k, off))));
        }
        let chunk = class_chunk(class, pool_chunk());
        let buf = committed(&self.device, D3D12_HEAP_TYPE_DEFAULT, chunk, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        // SAFETY: our resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        let mut ranges = Ranges::new(chunk);
        let off = ranges.alloc(size).ok_or("a pooled structure larger than a pool")?;
        let pool = Pool { buf: buf.clone(), va, ranges, idle: None, temp, class, bytes: chunk };
        let k = match self.pools.iter().position(Option::is_none) {
            Some(k) => {
                self.pools[k] = Some(pool);
                k
            }
            None => {
                self.pools.push(Some(pool));
                self.pools.len() - 1
            }
        };
        self.stats.pool_bytes += chunk;
        Ok((buf, va + off, Some((k, off))))
    }

    fn drop_bottom_at(&mut self, b: Bottom, when: u64) {
        self.stats.structure_bytes = self.stats.structure_bytes.saturating_sub(b.size);
        self.hold(b, when);
    }

    fn hold(&mut self, b: Bottom, when: u64) {
        let fence = crate::host::retire_stamp();
        if fence_free_on() {
            let held = match b.slot {
                Some((pool, off)) => Held::Range(pool, off, b.size),
                None => Held::Buffer(b.resource),
            };
            self.dropped.push(Dropped { dropped: self.now, due: when, fence, clear: None, bytes: b.size, held });
        } else {
            match b.slot {
                Some((pool, off)) => self.retired_ranges.push((when, fence, pool, off, b.size)),
                None => self.retired.push((when, fence, b.resource)),
            }
        }
        self.lookup_dirty = true;
    }

    fn drop_bottom(&mut self, b: Bottom) {
        self.drop_bottom_at(b, self.now + rt_kept());
    }

    fn bottom_inputs(leaves: u32, updatable: bool, update: bool, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        static FAST_BUILD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast_build = *FAST_BUILD.get_or_init(|| std::env::var("BLACKBEBE_RT_BOTTOM_FAST_BUILD").is_ok_and(|v| v.trim() == "1"));
        let mut flags = if updatable && fast_build {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0
        } else if updatable {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
        } else if compact_on() {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0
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
            NumDescs: geometries.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() },
        }
    }

    fn geometry(leaves: u32, vertices: u64, flags: D3D12_RAYTRACING_GEOMETRY_FLAGS) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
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

    fn geometries(leaves: u32, vertices: u64, opacity: BlasOpacity) -> [D3D12_RAYTRACING_GEOMETRY_DESC; 2] {
        match opacity {
            BlasOpacity::AllOpaque => {
                let g = Self::geometry(leaves, vertices, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
                [g, g]
            }
            BlasOpacity::AllNonOpaque => {
                let g = Self::geometry(leaves, vertices, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE);
                [g, g]
            }
            BlasOpacity::Mixed => {
                let v1 = if vertices == 0 { 0 } else { vertices + 72 * u64::from(leaves) };
                [
                    Self::geometry(leaves, vertices, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE),
                    Self::geometry(leaves, v1, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),
                ]
            }
        }
    }

    fn grown(have: &mut Option<(ID3D12Resource, u64, u64)>, need: u64, device: &ID3D12Device5, retired: &mut Vec<(u64, u64, ID3D12Resource)>, now: u64) -> Result<ID3D12Resource, String> {
        if let Some((r, size, last_big)) = have
            && *size >= need
        {
            if need * 4 >= *size {
                *last_big = now;
            }
            return Ok(r.clone());
        }
        let size = need.max(1 << 20).next_multiple_of(1 << 20);
        let r = committed(device, D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        if let Some((old, _, _)) = have.replace((r.clone(), size, now)) {
            retired.push((now, crate::host::retire_stamp(), old));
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
        self.read_compact();
        self.commit_compact();
        // The title's own top levels of this call (the others below are ours).
        let asked: Vec<u64> = items.iter().filter_map(|i| if let Item::Top { va, .. } = i { Some(*va) } else { None }).collect();
        // Before the title's: bottom levels given up that a top level named
        // since (a few a call), and top levels the title has not built for a
        // while, from what is there now.
        let mut all: Vec<Item> = Vec::new();
        let again = self.wanted.len().min(64);
        for va in self.wanted.drain(..again).collect::<Vec<_>>() {
            if !self.bottoms.contains_key(&va)
                && let Some((leaves, opacity)) = self.gone.remove(&va)
            {
                note_opacity(va, opacity);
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
            opacity: BlasOpacity,
            updatable: bool,
            update: bool,
            group: usize,
            vertices_at: u64,
            scratch_at: u64,
            dest: u64,
            size: u64,
        }
        let mut jobs: Vec<Job> = Vec::new();
        let (mut vertex_bytes, mut scratch_bytes) = (0u64, 0u64);
        let do_compact = compact_on();
        let split_opaque = opaque_on();
        for item in items {
            let (va, leaves, mut update, opacity) = match *item {
                Item::Bottom { va, triangles, update } => {
                    let op = if split_opaque { opacity_hint(va) } else { BlasOpacity::AllNonOpaque };
                    (va, triangles, update, op)
                }
                Item::Copy { va, from } => match self.bottoms.get(&from) {
                    Some(b) => (va, b.leaves, false, b.opacity),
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
            let have = self.bottoms.get(&va).map(|b| (b.leaves, b.updatable, b.compacted, b.size, b.opacity));
            if update || have.is_some() {
                self.dynamic.insert(va);
            }
            let updatable = !do_compact || self.dynamic.contains(&va);
            update &= have.is_some_and(|h| h.0 == leaves && h.1 && h.4 == opacity);
            let geoms = Self::geometries(leaves, 0, opacity);
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&Self::bottom_inputs(leaves, updatable, false, &geoms[..opacity.geom_count()]), &mut pre) };
            let need_size = align(pre.ResultDataMaxSizeInBytes);
            let reuse_in_place = update || have.is_some_and(|h| h.0 == leaves && h.1 == updatable && !h.2 && h.3 >= need_size && h.4 == opacity);
            let (dest, size) = if reuse_in_place {
                let now = self.now;
                let b = self.bottoms.get_mut(&va).expect("it is there");
                // (Built again: as good as named.)
                b.named = now;
                (b.va, b.size)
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
                let use_temp_pool = do_compact && !updatable;
                match self.storage(need_size, use_temp_pool, self.dynamic.contains(&va)) {
                    Ok((resource, pc, slot)) => {
                        let now = self.now;
                        self.bottoms.insert(va, Bottom { resource, va: pc, size: need_size, slot, leaves, opacity, updatable, compacted: false, compacting: false, id, made: now, named: now });
                        self.lookup_dirty = true;
                        (pc, need_size)
                    }
                    Err(e) => {
                        out.refused.push(format!("bottom level {va:#x}: {e}"));
                        continue;
                    }
                }
            };
            let scratch = align(if update { pre.UpdateScratchDataSizeInBytes } else { pre.ScratchDataSizeInBytes });
            jobs.push(Job { va, leaves, opacity, updatable, update, group: 0, vertices_at: vertex_bytes, scratch_at: scratch_bytes, dest, size });
            vertex_bytes += opacity.vertex_bytes(leaves);
            scratch_bytes += scratch;
        }
        if build_group_cap() != 0 {
            let mut sizes: Vec<(u64, u64)> = Vec::with_capacity(jobs.len());
            for (k, j) in jobs.iter().enumerate() {
                let v_end = jobs.get(k + 1).map_or(vertex_bytes, |n| n.vertices_at);
                let s_end = jobs.get(k + 1).map_or(scratch_bytes, |n| n.scratch_at);
                sizes.push((v_end - j.vertices_at, s_end - j.scratch_at));
            }
            let (at, max_v, max_s) = group_jobs(&sizes, build_group_cap());
            for (j, (g, v, s)) in jobs.iter_mut().zip(at) {
                j.group = g;
                j.vertices_at = v;
                j.scratch_at = s;
            }
            vertex_bytes = max_v;
            scratch_bytes = max_s;
        }
        let mut compact_copies: Vec<(u64, u64)> = Vec::new();
        if do_compact {
            let mut tries = self.to_compact.len().min(256);
            let now = self.now;
            let fence = crate::host::retire_stamp();
            while tries > 0 {
                tries -= 1;
                let Some((va, orig_pc, new_size)) = self.to_compact.pop_front() else { break };
                if self.dynamic.contains(&va) || jobs.iter().any(|j| j.va == va) {
                    continue;
                }
                let ok = self
                    .bottoms
                    .get(&va)
                    .is_some_and(|b| b.va == orig_pc && !b.updatable && !b.compacted && !b.compacting && new_size < b.size);
                if !ok {
                    continue;
                }
                let Ok((new_res, new_va, new_slot)) = self.storage(new_size, false, false) else {
                    break;
                };
                let b = self.bottoms.get_mut(&va).expect("checked above");
                let old_va = b.va;
                b.compacting = true;
                self.compacting.push_back(Compacting {
                    va,
                    orig_pc: old_va,
                    new_res,
                    new_va,
                    new_size,
                    new_slot,
                    at: now,
                    fence,
                });
                compact_copies.push((new_va, old_va));
            }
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
            top_jobs.push(TopJob { va, instances, scratch_at: 0 });
            scratch_bytes = scratch_bytes.max(align(pre.ScratchDataSizeInBytes));
        }
        self.stats.refused += out.refused.len() as u64;
        if jobs.is_empty() && top_jobs.is_empty() && compact_copies.is_empty() {
            return out;
        }
        let now = self.now;
        if !compact_copies.is_empty() {
            unsafe {
                list.ResourceBarrier(&[uav_barrier()]);
                for &(dst_va, src_va) in &compact_copies {
                    list.CopyRaytracingAccelerationStructure(dst_va, src_va, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
                }
                if jobs.is_empty() && top_jobs.is_empty() {
                    list.ResourceBarrier(&[uav_barrier()]);
                }
            }
        }
        if jobs.is_empty() && top_jobs.is_empty() {
            return out;
        }
        let compact_ask_count = if do_compact && self.pending_compact.len() < 1024 {
            jobs.iter().filter(|j| !j.updatable && !j.update).count()
        } else {
            0
        };
        let buffers = (|| {
            let vertices = if vertex_bytes > 0 { Some(Self::grown(&mut self.vertices, vertex_bytes, &self.device, &mut self.retired, now)?) } else { None };
            let scratch = Self::grown(&mut self.scratch, scratch_bytes, &self.device, &mut self.retired, now)?;
            let postbuild = if compact_ask_count > 0 {
                let bytes = (compact_ask_count as u64 * 16).max(256);
                Some(Self::grown(&mut self.postbuild, bytes, &self.device, &mut self.retired, now)?)
            } else {
                None
            };
            Ok::<_, String>((vertices, scratch, postbuild))
        })();
        let (vertices, scratch, postbuild) = match buffers {
            Ok(b) => b,
            Err(e) => {
                out.refused.push(format!("scratch: {e}"));
                return out;
            }
        };
        // SAFETY: our resources.
        let scratch_va = unsafe { scratch.GetGPUVirtualAddress() };
        let stamp = self.now as u32;
        let consts = |va: u64, count: u32, out_at: u64, entry: u32, lookup: u32, mode: u32| -> [u32; 8] {
            [va as u32, (va >> 32) as u32, count, out_at as u32, entry, lookup, stamp, mode]
        };
        // SAFETY: our list, recording; our root signature and pipelines; addresses of our buffers and the caller's.
        unsafe {
            // What the title's builder wrote is there for what reads it now.
            list.ResourceBarrier(&[uav_barrier()]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRootShaderResourceView(1, at.directory);
            list.SetComputeRootDescriptorTable(2, at.copies);
            if let Some(vertices) = &vertices {
                let vertices_va = vertices.GetGPUVirtualAddress();
                let pb_va = postbuild.as_ref().map(|r| r.GetGPUVirtualAddress());
                let mut compact_items: Vec<(u64, u64, u64)> = Vec::new();
                let groups = jobs.last().map_or(0, |j| j.group + 1);
                for g in 0..groups {
                    let group: Vec<&Job> = jobs.iter().filter(|j| j.group == g).collect();
                    list.SetPipelineState(&self.leaves);
                    list.SetComputeRootUnorderedAccessView(3, vertices_va);
                    list.SetComputeRootShaderResourceView(4, at.directory);
                    list.SetComputeRootUnorderedAccessView(5, self.table.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(6, self.marks.GetGPUVirtualAddress());
                    for j in &group {
                        let c = consts(j.va, j.leaves, j.vertices_at, 0, 0, u32::from(j.opacity == BlasOpacity::Mixed));
                        list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                        list.Dispatch(j.leaves.div_ceil(64), 1, 1);
                    }
                    list.ResourceBarrier(&[uav_barrier(), transition(vertices, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                    for j in &group {
                        let geoms = Self::geometries(j.leaves, vertices_va + j.vertices_at, j.opacity);
                        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: j.dest,
                            Inputs: Self::bottom_inputs(j.leaves, j.updatable, j.update, &geoms[..j.opacity.geom_count()]),
                            SourceAccelerationStructureData: if j.update { j.dest } else { 0 },
                            ScratchAccelerationStructureData: scratch_va + j.scratch_at,
                        };
                        if let Some(base) = pb_va
                            && !j.updatable
                            && !j.update
                        {
                            let idx = compact_items.len() as u64;
                            let pb = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                                DestBuffer: base + 16 * idx,
                                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                            }];
                            list.BuildRaytracingAccelerationStructure(&desc, Some(&pb));
                            compact_items.push((j.va, j.dest, j.size));
                        } else {
                            list.BuildRaytracingAccelerationStructure(&desc, None);
                        }
                        if j.update {
                            self.stats.refits += 1;
                        } else {
                            self.stats.bottoms += 1;
                        }
                    }
                    list.ResourceBarrier(&[uav_barrier(), transition(vertices, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                }
                if let Some(pb_buf) = &postbuild
                    && !compact_items.is_empty()
                {
                    let copy_bytes = (compact_items.len() as u64 * 16).max(256);
                    if let Ok(rb) = committed(&self.device, D3D12_HEAP_TYPE_READBACK, copy_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST) {
                        list.ResourceBarrier(&[transition(pb_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        list.CopyBufferRegion(&rb, 0, pb_buf, 0, compact_items.len() as u64 * 16);
                        list.ResourceBarrier(&[transition(pb_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        self.pending_compact.push_back(CompactPending {
                            readback: rb,
                            items: compact_items,
                            at: now,
                            fence: crate::host::retire_stamp(),
                        });
                    }
                }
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
                    let c = consts(j.va, room, 0, t.entry as u32, lookup.1, u32::from(split_opaque));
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
                    && now >= self.looked + rt_look()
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
    let flags = if top_fast_trace() {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
    } else {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
    };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: flags,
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
    let (mut has_opaque, mut has_non_opaque) = (false, false);
    for k in 0..count as usize {
        let g = if layout == 0 { descs + 56 * k } else { rd64(descs + 8 * k) as usize };
        if g == 0 || rd32(g) != 0 {
            continue;
        }
        if rd32(g + 4) & 1 != 0 {
            has_opaque = true;
        } else {
            has_non_opaque = true;
        }
        let (index_format, indices, vertices) = (rd32(g + 16), rd32(g + 24), rd32(g + 28));
        triangles += u64::from(if index_format == 0 { vertices } else { indices } / 3);
    }
    if margin {
        triangles += triangles / 4 + 4;
    }
    if triangles > 0 {
        let op = match (has_opaque, has_non_opaque) {
            (true, false) => BlasOpacity::AllOpaque,
            (false, true) => BlasOpacity::AllNonOpaque,
            _ => BlasOpacity::Mixed,
        };
        note_opacity(va, op);
        Some(Item::Bottom { va, triangles: triangles.min(1 << 24) as u32, update: flags & 0x20 != 0 })
    } else {
        None
    }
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
    record_with_ready(host, heap, &ready, items)
}

pub(crate) fn record_with_ready(
    host: &crate::host::HostList,
    heap: &crate::descriptor::host::HostHeap,
    ready: &crate::memory::Ready,
    items: &[Item],
) -> Option<bool> {
    if items.is_empty() {
        return Some(false);
    }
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
        if frame % 120 == 0 {
            let s = game.native.stats;
            tracing::info!(
                "native ray tracing: {} bottom levels built, {} refitted, {} compacted ({} MB saved), {} top levels built, {} turned down, {} given up (no top level named them), {} of those made again so far; {} MB of PC structures in {} MB of pools ({} pools freed)",
                s.bottoms,
                s.refits,
                s.compacted,
                s.compacted_saved >> 20,
                s.tops,
                s.refused,
                s.given_up,
                s.made_again,
                s.structure_bytes >> 20,
                s.pool_bytes >> 20,
                s.pools_freed
            );
            tracing::info!("native ray tracing memory: {}", game.native.memory_parts());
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

#[cfg(test)]
mod tests {
    use super::*;

    fn dropped() -> Dropped<()> {
        Dropped { dropped: 10, due: 58, fence: 100, clear: None, bytes: 1 << 20, held: () }
    }

    #[test]
    fn fence_free_waits_until_every_top_level_is_built_again() {
        let mut d = dropped();
        let past = |finished: u64| move |s: u64| s <= finished;
        for now in 11..20 {
            assert_eq!(d.step(true, now, 16, Some(9), 100 + now, past(u64::MAX)), None, "count {now}");
        }
        assert_eq!(d.clear, None);
        assert_eq!(d.step(true, 20, 16, Some(10), 120, past(u64::MAX)), None);
        assert_eq!(d.step(true, 21, 16, Some(11), 121, past(120)), None);
        assert_eq!(d.clear, Some(121));
        assert_eq!(d.step(true, 22, 16, Some(21), 122, past(120)), None);
        assert_eq!(d.step(true, 23, 16, Some(22), 123, past(121)), Some(true), "fence past the stamp: before the old count 58");
    }

    #[test]
    fn fence_free_never_before_the_fence() {
        let mut d = dropped();
        let finished = 99;
        for now in 11..58 + 16 + 50 {
            assert_eq!(d.step(true, now, 16, None, 100 + now, |s| s <= finished), None, "count {now}");
        }
        assert_eq!(d.clear, Some(111));
        let mut d = dropped();
        assert_eq!(d.step(true, 10, 16, None, 110, |_| true), None);
        assert_eq!(d.clear, None);
    }

    #[test]
    fn fence_free_off_is_the_old_rule() {
        let mut d = dropped();
        for now in 11..58 + 16 {
            assert_eq!(d.step(false, now, 16, Some(now - 1), 200, |_| true), None, "count {now}");
        }
        assert_eq!(d.clear, None);
        assert_eq!(d.step(false, 58 + 16, 16, Some(60), 200, |s| s <= 100), Some(false));
        let mut d = dropped();
        assert_eq!(d.step(true, 58 + 15, 16, Some(9), 200, |s| s <= 100), None);
        assert_eq!(d.step(true, 58 + 16, 16, Some(9), 200, |s| s <= 100), Some(false));
    }

    #[test]
    fn leaves_and_instances_hlsl_compile() {
        let leaves = fxc(PRELUDE, LEAVES).expect("LEAVES HLSL must compile");
        let instances = fxc(PRELUDE, INSTANCES).expect("INSTANCES HLSL must compile");
        assert!(!leaves.is_empty());
        assert!(!instances.is_empty());
    }
    #[test]
    fn group_jobs_off_is_one_group_with_running_offsets() {
        let sizes = [(100, 10), (200, 20), (300, 30)];
        let (at, v, s) = group_jobs(&sizes, 0);
        assert_eq!(at, vec![(0, 0, 0), (0, 100, 10), (0, 300, 30)]);
        assert_eq!((v, s), (600, 60));
    }

    #[test]
    fn group_jobs_splits_at_the_cap_and_restarts_offsets() {
        let sizes = [(40, 5), (40, 5), (40, 5), (10, 90), (5, 5)];
        let (at, v, s) = group_jobs(&sizes, 100);
        assert_eq!(at, vec![(0, 0, 0), (0, 40, 5), (1, 0, 0), (1, 40, 5), (1, 50, 95)]);
        assert_eq!((v, s), (80, 100));
        for &(g, va, sa) in &at {
            let _ = g;
            assert!(va <= 100 && sa <= 100);
        }
    }

    #[test]
    fn group_jobs_gives_an_oversized_job_its_own_group() {
        let sizes = [(10, 10), (500, 1), (10, 10)];
        let (at, v, s) = group_jobs(&sizes, 100);
        assert_eq!(at, vec![(0, 0, 0), (1, 0, 0), (2, 0, 0)]);
        assert_eq!((v, s), (500, 10));
        assert_eq!(group_jobs(&[], 100), (vec![], 0, 0));
    }

    struct Model {
        on: bool,
        pools: Vec<Option<(Ranges, u8, u64)>>,
    }

    impl Model {
        fn alloc(&mut self, size: u64, dynamic: bool) -> (usize, u64) {
            let class = pool_class(self.on, size, dynamic);
            let it = self.pools.iter_mut().enumerate().filter_map(|(k, p)| p.as_mut().map(|p| (k, &mut p.0, false, p.1)));
            if let Some(at) = place_in(it, size, false, class) {
                return at;
            }
            let chunk = class_chunk(class, 16 << 20);
            let mut r = Ranges::new(chunk);
            let off = r.alloc(size).unwrap();
            self.pools.push(Some((r, class, chunk)));
            (self.pools.len() - 1, off)
        }
        fn free(&mut self, (k, off): (usize, u64), size: u64) {
            self.pools[k].as_mut().unwrap().0.free(off, size);
        }
        fn held(&mut self) -> u64 {
            for p in &mut self.pools {
                if p.as_ref().is_some_and(|p| p.0.free_bytes() == p.2) {
                    *p = None;
                }
            }
            self.pools.iter().flatten().map(|p| p.2).sum()
        }
    }

    fn pinned(on: bool) -> (u64, u64) {
        let mut m = Model { on, pools: Vec::new() };
        let (big, small) = (2u64 << 20, 64u64 << 10);
        let mut bigs = Vec::new();
        for _ in 0..200 {
            bigs.push(m.alloc(big, false));
            let _ = m.alloc(small, false);
        }
        let peak: u64 = m.pools.iter().flatten().map(|p| p.2).sum();
        for at in bigs {
            m.free(at, big);
        }
        (peak, m.held())
    }

    #[test]
    fn pool_classes_leave_fewer_pinned_big_pools() {
        let (peak_one, held_one) = pinned(false);
        let (peak_cls, held_cls) = pinned(true);
        println!("one class: peak {} MB, held {} MB; classes: peak {} MB, held {} MB", peak_one >> 20, held_one >> 20, peak_cls >> 20, held_cls >> 20);
        assert_eq!(held_cls, 16 << 20, "classes: survivors in 4 MB pools only");
        assert!(held_one >= 4 * held_cls, "one class pins {} MB, classes {} MB", held_one >> 20, held_cls >> 20);
        assert!(peak_cls <= peak_one + (4 << 20), "peak {} vs {} MB", peak_cls >> 20, peak_one >> 20);
    }

    #[test]
    fn pool_classes_off_is_one_class_of_full_chunks() {
        for (size, dynamic) in [(256u64, false), (256 << 10, true), (4 << 20, false)] {
            assert_eq!(pool_class(false, size, dynamic), 0);
            assert_eq!(class_chunk(pool_class(false, size, dynamic), 16 << 20), 16 << 20);
        }
        assert_eq!(pool_class(true, 256 << 10, false), CLASS_SMALL);
        assert_eq!(pool_class(true, (256 << 10) + 256, false), 0);
        assert_eq!(pool_class(true, 4096, true), CLASS_SMALL | CLASS_DYNAMIC);
        assert_eq!(class_chunk(CLASS_SMALL, 16 << 20), 4 << 20);
    }

    #[test]
    fn dynamic_and_built_once_never_share_a_pool_and_places_stay_256_aligned() {
        let mut m = Model { on: true, pools: Vec::new() };
        let a = m.alloc(1 << 20, false);
        let b = m.alloc(1 << 20, true);
        assert_ne!(a.0, b.0);
        let mut one = Model { on: false, pools: Vec::new() };
        let c = one.alloc(1 << 20, false);
        let d = one.alloc(1 << 20, true);
        assert_eq!(c.0, d.0, "off: one class as before");
        for size in [256u64, 512, 4096, 65536, 300 << 10] {
            let (_, off) = m.alloc(align(size), false);
            assert_eq!(off % 256, 0);
        }
    }

    #[test]
    #[ignore]
    fn prebuild_ratios() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
            println!("skipped: no device");
            return;
        }
        let dev: ID3D12Device5 = dev.unwrap().cast().unwrap();
        for opacity in [BlasOpacity::AllOpaque, BlasOpacity::Mixed] {
            for leaves in [16u32, 256, 4096, 65536] {
                let geoms = Native::geometries(leaves, 0, opacity);
                let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                unsafe { dev.GetRaytracingAccelerationStructurePrebuildInfo(&Native::bottom_inputs(leaves, true, false, &geoms[..opacity.geom_count()]), &mut pre) };
                println!(
                    "{opacity:?} leaves {leaves}: result {} scratch {} update scratch {} vertices {}",
                    pre.ResultDataMaxSizeInBytes,
                    pre.ScratchDataSizeInBytes,
                    pre.UpdateScratchDataSizeInBytes,
                    opacity.vertex_bytes(leaves)
                );
                let mut fixed = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                unsafe { dev.GetRaytracingAccelerationStructurePrebuildInfo(&Native::bottom_inputs(leaves, false, false, &geoms[..opacity.geom_count()]), &mut fixed) };
                println!("    without ALLOW_UPDATE: result {} scratch {}", fixed.ResultDataMaxSizeInBytes, fixed.ScratchDataSizeInBytes);
            }
        }
        for room in [64u32, 1024, 16384] {
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe { dev.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs(room, 0), &mut pre) };
            println!("top {room}: result {} scratch {}", pre.ResultDataMaxSizeInBytes, pre.ScratchDataSizeInBytes);
        }
    }
}
