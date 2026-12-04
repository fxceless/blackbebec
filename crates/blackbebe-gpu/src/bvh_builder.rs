
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::rt::Item;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::rt::on() && std::env::var("BLACKBEBE_NATIVE_BVH_BUILDER").is_ok_and(|v| v.trim() == "0") == false
    })
}

const UNBOUNDED_TABLES: u32 = windows::Win32::Graphics::Direct3D::Fxc::D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES;

const RS_DEF: &str = r#"#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), DescriptorTable(UAV(u0, space=1, numDescriptors=unbounded, flags=DESCRIPTORS_VOLATILE|DATA_VOLATILE)), SRV(t1)"
"#;

const COMMON_HLSL: &str = r#"
cbuffer C : register(b0) { uint c0; uint c1; uint c2; uint c3; uint c4; uint c5; uint c6; uint c7; };
ByteAddressBuffer directory : register(t0);
RWByteAddressBuffer copies[] : register(u0, space1);
ByteAddressBuffer geoms : register(t1);

uint3 where_rw(uint lo, uint hi, uint off) {
    uint a = lo + off;
    uint h = hi + (a < lo ? 1u : 0u);
    uint page = min((a >> 16) | ((h & 0xff) << 16), 0x1fffffu);
    uint2 e = directory.Load2(page * 8);
    return uint3(e.x & 0x7fffffff, e.y + (a & 0xffff), e.x & 0x80000000);
}

uint load1(uint lo, uint hi, uint off) {
    uint3 a = where_rw(lo, hi, off);
    return a.x != 0 ? copies[NonUniformResourceIndex(a.x)].Load(a.y) : 0u;
}
uint2 load2(uint lo, uint hi, uint off) {
    uint3 a = where_rw(lo, hi, off);
    return a.x != 0 ? copies[NonUniformResourceIndex(a.x)].Load2(a.y) : uint2(0, 0);
}
uint4 load4(uint lo, uint hi, uint off) {
    uint3 a = where_rw(lo, hi, off);
    return a.x != 0 ? copies[NonUniformResourceIndex(a.x)].Load4(a.y) : uint4(0, 0, 0, 0);
}

void store1(uint lo, uint hi, uint off, uint v) {
    uint3 a = where_rw(lo, hi, off);
    if (a.x != 0 && a.z == 0) copies[NonUniformResourceIndex(a.x)].Store(a.y, v);
}
void store2(uint lo, uint hi, uint off, uint2 v) {
    uint3 a = where_rw(lo, hi, off);
    if (a.x != 0 && a.z == 0) copies[NonUniformResourceIndex(a.x)].Store2(a.y, v);
}
void store3(uint lo, uint hi, uint off, uint3 v) {
    uint3 a = where_rw(lo, hi, off);
    if (a.x != 0 && a.z == 0) copies[NonUniformResourceIndex(a.x)].Store3(a.y, v);
}
void store4(uint lo, uint hi, uint off, uint4 v) {
    uint3 a = where_rw(lo, hi, off);
    if (a.x != 0 && a.z == 0) copies[NonUniformResourceIndex(a.x)].Store4(a.y, v);
}

bool finite3(float3 v) {
    uint3 u = asuint(v);
    return all((u & 0x7f800000u) != 0x7f800000u);
}

uint load_u16(uint lo, uint hi, uint byteOff) {
    uint a = lo + byteOff;
    uint h = hi + (a < lo ? 1u : 0u);
    uint3 p = where_rw(a & ~3u, h, 0u);
    uint w = p.x != 0 ? copies[NonUniformResourceIndex(p.x)].Load(p.y) : 0u;
    return ((a & 2u) != 0u) ? (w >> 16) : (w & 0xffffu);
}

float snorm16(uint bits) {
    int s = (int)(bits << 16) >> 16;
    return max((float)s / 32767.0f, -1.0f);
}

float unorm16(uint bits) {
    return (float)(bits & 0xffffu) / 65535.0f;
}

float snorm8(uint bits) {
    int s = (int)(bits << 24) >> 24;
    return max((float)s / 127.0f, -1.0f);
}

float unorm8(uint bits) {
    return (float)(bits & 0xffu) / 255.0f;
}

uint3 fetch_tri(uint ibLo, uint ibHi, uint fmt, uint strideWord, uint prim) {
    if (fmt == 42u || fmt == 39u) {
        return uint3(load1(ibLo, ibHi, prim * 12u), load1(ibLo, ibHi, prim * 12u + 4u), load1(ibLo, ibHi, prim * 12u + 8u));
    }
    if (fmt == 57u) {
        return uint3(load_u16(ibLo, ibHi, prim * 6u), load_u16(ibLo, ibHi, prim * 6u + 2u), load_u16(ibLo, ibHi, prim * 6u + 4u));
    }
    if (fmt == 53u) {
        uint2 w = load2(ibLo, ibHi, 0u);
        uint base = ((w.x << 4) & 0x1ffff0u) | 12u;
        uint rec = load1(ibLo, ibHi, base + 4u * prim);
        uint2 g = load2(ibLo, ibHi, 12u + 16u * (rec >> 21));
        uint first = (g.y & 0xffffu) | ((g.x << 2) & 0x10000u);
        uint table = base + (w.y << 2) + 2u * first;
        uint a = load_u16(ibLo, ibHi, table + ((rec << 1) & 254u));
        uint b = load_u16(ibLo, ibHi, table + ((rec >> 6) & 254u));
        uint c = load_u16(ibLo, ibHi, table + ((rec >> 13) & 254u));
        return (strideWord & 0x8000u) != 0u ? uint3(c, b, a) : uint3(a, b, c);
    }
    return uint3(prim * 3u, prim * 3u + 1u, prim * 3u + 2u);
}

float3 fetch_vertex(uint vbLo, uint vbHi, uint stride, uint fmt, uint xLo, uint xHi, uint idx) {
    uint off = idx * stride;
    float3 p = float3(0.0f, 0.0f, 0.0f);
    if (fmt == 6u) {
        uint w0 = load1(vbLo, vbHi, off);
        uint w1 = load1(vbLo, vbHi, off + 4u);
        uint w2 = load1(vbLo, vbHi, off + 8u);
        p = asfloat(uint3(w0, w1, w2));
    } else if (fmt == 16u) {
        uint hLo = vbLo - 32u;
        uint hHi = vbHi - (vbLo < 32u ? 1u : 0u);
        uint4 o = load4(hLo, hHi, 0u);
        uint3 s = uint3(load1(hLo, hHi, 16u), load1(hLo, hHi, 20u), load1(hLo, hHi, 24u));
        uint w0 = load1(vbLo, vbHi, off);
        uint w1 = load1(vbLo, vbHi, off + 4u);
        float3 q = float3((float)(w0 >> 8), (float)((w0 & 0xffu) | ((w1 & 0xffffu) << 8)), (float)(w1 >> 16));
        float3 v = asfloat(o.xyz) + asfloat(s) * q;
        p = o.w == 0u ? float3(v.z, v.y, v.x) : (o.w == 1u ? float3(v.y, v.z, v.x) : v);
    } else if (fmt == 10u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        uint h2 = load_u16(vbLo, vbHi, off + 4u);
        p = float3(f16tof32(h0), f16tof32(h1), f16tof32(h2));
    } else if (fmt == 34u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        p = float3(f16tof32(h0), f16tof32(h1), 0.0f);
    } else if (fmt == 13u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        uint h2 = load_u16(vbLo, vbHi, off + 4u);
        p = float3(snorm16(h0), snorm16(h1), snorm16(h2));
    } else if (fmt == 11u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        uint h2 = load_u16(vbLo, vbHi, off + 4u);
        p = float3(unorm16(h0), unorm16(h1), unorm16(h2));
    } else if (fmt == 37u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        p = float3(snorm16(h0), snorm16(h1), 0.0f);
    } else if (fmt == 35u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        uint h1 = load_u16(vbLo, vbHi, off + 2u);
        p = float3(unorm16(h0), unorm16(h1), 0.0f);
    } else if (fmt == 24u) {
        uint w0 = load1(vbLo, vbHi, off);
        p = float3((float)(w0 & 0x3ffu), (float)((w0 >> 10) & 0x3ffu), (float)((w0 >> 20) & 0x3ffu)) / 1023.0f;
    } else if (fmt == 28u) {
        uint w0 = load1(vbLo, vbHi, off);
        p = float3(unorm8(w0), unorm8(w0 >> 8), unorm8(w0 >> 16));
    } else if (fmt == 31u) {
        uint w0 = load1(vbLo, vbHi, off);
        p = float3(snorm8(w0), snorm8(w0 >> 8), snorm8(w0 >> 16));
    } else if (fmt == 49u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        p = float3(unorm8(h0), unorm8(h0 >> 8), 0.0f);
    } else if (fmt == 51u) {
        uint h0 = load_u16(vbLo, vbHi, off);
        p = float3(snorm8(h0), snorm8(h0 >> 8), 0.0f);
    } else {
        uint w0 = load1(vbLo, vbHi, off);
        uint w1 = load1(vbLo, vbHi, off + 4u);
        uint w2 = load1(vbLo, vbHi, off + 8u);
        p = asfloat(uint3(w0, w1, w2));
    }
    if (xLo != 0u || xHi != 0u) {
        float4 m0 = asfloat(uint4(load1(xLo, xHi, 0u),  load1(xLo, xHi, 4u),  load1(xLo, xHi, 8u),  load1(xLo, xHi, 12u)));
        float4 m1 = asfloat(uint4(load1(xLo, xHi, 16u), load1(xLo, xHi, 20u), load1(xLo, xHi, 24u), load1(xLo, xHi, 28u)));
        float4 m2 = asfloat(uint4(load1(xLo, xHi, 32u), load1(xLo, xHi, 36u), load1(xLo, xHi, 40u), load1(xLo, xHi, 44u)));
        p = float3(dot(m0.xyz, p) + m0.w, dot(m1.xyz, p) + m1.w, dot(m2.xyz, p) + m2.w);
    }
    return p;
}

void write_header(uint lo, uint hi, uint flags, uint totalNodes, uint numElements) {
    store4(lo, hi, 0u,  uint4(flags, totalNodes, 0u, numElements));
    uint negBig = asuint(-1e30f);
    uint posBig = asuint(1e30f);
    store4(lo, hi, 16u, uint4(negBig, negBig, negBig, posBig));
    store4(lo, hi, 32u, uint4(posBig, posBig, 64u, 0u));
    store4(lo, hi, 48u, uint4(0x0Du, 128u, 0u, 0u));
}
"#;

const BUILD_BLAS_HLSL: &str = r#"
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint base = c0 * 64u;
    uint4 g0 = geoms.Load4(base);
    uint4 g1 = geoms.Load4(base + 16u);
    uint4 g2 = geoms.Load4(base + 32u);
    uint4 g3 = geoms.Load4(base + 48u);

    uint t = id.x;
    if (t == 0u && c1 != 0u) {
        write_header(g0.x, g0.y, c3, 2u + c2, c2);
    }
    if (t >= g0.w) return;

    uint3 ix = fetch_tri(g2.x, g2.y, g1.y, g1.w, t);
    uint i0 = ix.x, i1 = ix.y, i2 = ix.z;
    uint stride = g1.w & 0x7fffu;
    bool inRange = g3.z == 0u || max(i0, max(i1, i2)) < g3.z;
    float3 p0 = fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, inRange ? i0 : 0u);
    float3 p1 = fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, inRange ? i1 : 0u);
    float3 p2 = fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, inRange ? i2 : 0u);

    bool ok = inRange && finite3(p0) && finite3(p1) && finite3(p2);
    uint outOff = 128u + 64u * (g0.z + t);
    uint3 u0 = ok ? asuint(p0) : uint3(0u, 0u, 0u);
    uint3 u1 = ok ? asuint(p1) : uint3(0u, 0u, 0u);
    uint3 u2 = ok ? asuint(p2) : uint3(0u, 0u, 0u);
    store4(g0.x, g0.y, outOff,       uint4(u0.x, u0.y, u0.z, u1.x));
    store4(g0.x, g0.y, outOff + 16u, uint4(u1.y, u1.z, u2.x, u2.y));
    store4(g0.x, g0.y, outOff + 32u, uint4(u2.z, 0u,   0u,   0u));
    store4(g0.x, g0.y, outOff + 48u, uint4(g1.x, ok ? t : 0xffffffffu, 0u, 0x09u));
}
"#;

const REHYDRATE_PARAMS_HLSL: &str = r#"
struct RehydrateParams { uint4 p0, p1, p2, p3, p4, p5, p6, p7; };
RehydrateParams rehydrate_params(uint at) {
    RehydrateParams r;
    r.p0 = geoms.Load4(at);       r.p1 = geoms.Load4(at + 16u);  r.p2 = geoms.Load4(at + 32u);  r.p3 = geoms.Load4(at + 48u);
    r.p4 = geoms.Load4(at + 64u); r.p5 = geoms.Load4(at + 80u);  r.p6 = geoms.Load4(at + 96u);  r.p7 = geoms.Load4(at + 112u);
    return r;
}
"#;

const REHYDRATE_COPY_HLSL: &str = r#"
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    RehydrateParams r = rehydrate_params(c0);
    uint n = id.x;
    if (n >= r.p3.w) return;
    uint4 v = load4(r.p0.z, r.p0.w, 16u * n);
    if (n == 0u) {
        v.x &= ~0x01000000u;
        uint root = load1(r.p0.z, r.p0.w, 48u);
        uint elems = load1(r.p0.z, r.p0.w, 52u);
        uint parents = load1(r.p0.z, r.p0.w, 56u);
        store1(r.p0.x, r.p0.y, parents + 4u * ((((root >> 3) << 6) - elems) >> 6), 0xffffffffu);
    }
    store4(r.p0.x, r.p0.y, 16u * n, v);
}
"#;

const REHYDRATE_LEAVES_HLSL: &str = r#"
uint byte_at(uint lo, uint hi, uint off) {
    return (load1(lo, hi, off & ~3u) >> (8u * (off & 3u))) & 0xffu;
}
uint u24_at(uint lo, uint hi, uint off) {
    uint w0 = load1(lo, hi, off & ~3u);
    uint w1 = load1(lo, hi, (off & ~3u) + 4u);
    uint sh = 8u * (off & 3u);
    return (sh == 0u ? w0 : ((w0 >> sh) | (w1 << (32u - sh)))) & 0xffffffu;
}
uint corner_slot(uint x) { return x == 0u ? 2u : (x != 1u ? 1u : 0u); }
float3 compress(RehydrateParams r, float3 v) {
    if (r.p2.w == 0u) return v;
    float3 rot = float3(dot(asfloat(r.p4.xyz), v), dot(asfloat(r.p5.xyz), v), dot(asfloat(r.p6.xyz), v));
    return (rot - asfloat(r.p2.xyz)) * asfloat(r.p3.xyz);
}

[RootSignature(RS)]
[numthreads(1024, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    RehydrateParams r = rehydrate_params(c0);
    uint total = r.p1.w;
    uint full = total >> 11;
    uint count = gid.x < full ? 2048u : total - (full << 11);
    uint start = r.p1.z + (gid.x << 17);
    uint nanbits = 0x7fc00000u;

    float3 v[2][4];
    uint gf[2], prim0[2], prim1[2], bary[2];
    [unroll] for (uint it = 0u; it < 2u; it++) {
        uint e = (it << 10) + gi;
        v[it][0] = float3(0, 0, 0); v[it][1] = float3(0, 0, 0); v[it][2] = float3(0, 0, 0);
        v[it][3] = asfloat(uint3(nanbits, nanbits, nanbits));
        gf[it] = 0u; prim0[it] = 0u; prim1[it] = 0xffffffffu; bary[it] = 0u;
        if (e < count) {
            uint geom = u24_at(r.p0.z, r.p0.w, start + 3u * e);
            uint flags = byte_at(r.p0.z, r.p0.w, start + 3u * count + e);
            uint t0 = u24_at(r.p0.z, r.p0.w, start + 4u * count + 3u * e);
            uint t1 = u24_at(r.p0.z, r.p0.w, start + 7u * count + 3u * e);
            uint b = byte_at(r.p0.z, r.p0.w, start + 10u * count + e);
            bool quad = t1 != 0xffffffu;
            gf[it] = (geom << 8) | flags;
            prim0[it] = t0;
            prim1[it] = quad ? t1 : 0xffffffffu;
            bary[it] = (b & 0xfu) | ((b << 4) & 0xf00u);
            float3 slots[4];
            slots[0] = float3(0, 0, 0); slots[1] = float3(0, 0, 0); slots[2] = float3(0, 0, 0);
            slots[3] = asfloat(uint3(nanbits, nanbits, nanbits));
            if (geom < r.p1.y) {
                uint base = (r.p1.x + geom) * 64u;
                uint4 g1 = geoms.Load4(base + 16u);
                uint4 g2 = geoms.Load4(base + 32u);
                uint4 g3 = geoms.Load4(base + 48u);
                uint stride = g1.w & 0x7fffu;
                uint3 ia = fetch_tri(g2.x, g2.y, g1.y, g1.w, t0);
                float3 p0 = compress(r, fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, ia.x));
                float3 p1 = compress(r, fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, ia.y));
                float3 p2 = compress(r, fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, ia.z));
                uint i = b & 3u, j = (b >> 2) & 3u;
                uint k = (i ^ 3u) == j ? 2u : ((int)(i ^ 3u) - (int)j != 1 ? 1u : 0u);
                slots[corner_slot(i)] = p0;
                slots[corner_slot(j)] = p1;
                slots[k] = p2;
                if (quad) {
                    uint3 ib = fetch_tri(g2.x, g2.y, g1.y, g1.w, t1);
                    uint four = (b & 0x20u) != 0u ? ib.x : ((b & 0x80u) != 0u ? ib.y : ib.z);
                    slots[3] = compress(r, fetch_vertex(g2.z, g2.w, stride, g1.z, g3.x, g3.y, four));
                }
            } else {
                slots[0] = asfloat(uint3(nanbits, nanbits, nanbits));
                slots[1] = slots[0];
                slots[2] = slots[0];
            }
            v[it][0] = slots[0]; v[it][1] = slots[1]; v[it][2] = slots[2]; v[it][3] = slots[3];
        }
    }
    DeviceMemoryBarrierWithGroupSync();
    [unroll] for (uint w = 0u; w < 2u; w++) {
        uint e = (w << 10) + gi;
        if (e < count) {
            uint at = start + 64u * e;
            uint3 u0 = asuint(v[w][0]), u1 = asuint(v[w][1]), u2 = asuint(v[w][2]), u3 = asuint(v[w][3]);
            store4(r.p0.x, r.p0.y, at,       uint4(u0.x, u0.y, u0.z, u1.x));
            store4(r.p0.x, r.p0.y, at + 16u, uint4(u1.y, u1.z, u2.x, u2.y));
            store4(r.p0.x, r.p0.y, at + 32u, uint4(u2.z, u3.x, u3.y, u3.z));
            store4(r.p0.x, r.p0.y, at + 48u, uint4(gf[w], prim0[w], prim1[w], bary[w]));
        }
    }
}
"#;

const BUILD_TLAS_HLSL: &str = r#"
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (n == 0u) {
        write_header(c0, c1, 6u, 2u + 2u * c4, c4);
    }
    if (n >= c4) return;

    uint inLo = c2, inHi = c3, inOff = 64u * n;
    if (c5 == 1u) {
        uint2 p = load2(c2, c3, 8u * n);
        inLo = p.x;
        inHi = p.y;
        inOff = 0u;
    }
    uint4 m0u = load4(inLo, inHi, inOff);
    uint4 m1u = load4(inLo, inHi, inOff + 16u);
    uint4 m2u = load4(inLo, inHi, inOff + 32u);
    uint4 meta = load4(inLo, inHi, inOff + 48u);

    float4 m0 = asfloat(m0u), m1 = asfloat(m1u), m2 = asfloat(m2u);
    float3 r0 = m0.xyz, r1 = m1.xyz, r2 = m2.xyz;
    float3 t = float3(m0.w, m1.w, m2.w);
    float3 co0 = cross(r1, r2), co1 = cross(r2, r0), co2 = cross(r0, r1);
    float det = dot(r0, co0);
    bool validDet = (det != 0.0f) && ((asuint(det) & 0x7f800000u) != 0x7f800000u);

    uint blasLo = meta.z, blasHi = meta.w;
    bool hasBlas = (blasLo != 0u || blasHi != 0u) && validDet;

    uint rootPtr = 0x3fffffffu;
    uint4 w1a = uint4(0u, 0u, 0u, asuint(1.0f));
    uint4 w1b = uint4(0u, 0u, 0u, asuint(1.0f));
    uint4 w1c = uint4(0u, 0u, 0u, asuint(1.0f));

    if (hasBlas) {
        float3 inv0 = float3(co0.x, co1.x, co2.x) / det;
        float3 inv1 = float3(co0.y, co1.y, co2.y) / det;
        float3 inv2 = float3(co0.z, co1.z, co2.z) / det;
        float3 invT = -float3(dot(inv0, t), dot(inv1, t), dot(inv2, t));
        if (finite3(inv0) && finite3(inv1) && finite3(inv2) && finite3(invT)) {
            w1a = asuint(float4(invT.x, invT.y, invT.z, inv0.x));
            w1b = asuint(float4(inv0.y, inv0.z, inv1.x, inv1.y));
            w1c = asuint(float4(inv1.z, inv2.x, inv2.y, inv2.z));
            uint blasRoot = load1(blasLo, blasHi, 48u);
            if (blasRoot == 0xffffffffu) {
                rootPtr = 0x3fffffffu;
            } else {
                rootPtr = (blasRoot != 0u) ? (blasRoot & 0x3fffffffu) : 0x0Du;
            }
        } else {
            hasBlas = false;
        }
    }

    uint blas256 = hasBlas ? ((blasLo >> 8) | (blasHi << 24)) : 0u;
    uint outOff = 128u + 128u * n;
    store4(c0, c1, outOff,       m0u);
    store4(c0, c1, outOff + 16u, m1u);
    store4(c0, c1, outOff + 32u, m2u);
    store4(c0, c1, outOff + 48u, uint4(meta.x, meta.y, rootPtr, blas256));
    store4(c0, c1, outOff + 64u, w1a);
    store4(c0, c1, outOff + 80u, w1b);
    store4(c0, c1, outOff + 96u, w1c);
    store4(c0, c1, outOff + 112u, uint4(n, 0u, 0u, 0u));
}
"#;

const COPY_AND_SIZE_HLSL: &str = r#"
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (c6 != 0u) {
        if (n == 0u) {
            store2(c0, c1, 0u, uint2(c2, c3));
        }
        return;
    }
    uint nodes = min(load1(c2, c3, 4u), c4);
    if (n >= nodes) return;
    uint off = 64u * n;
    store4(c0, c1, off,       load4(c2, c3, off));
    store4(c0, c1, off + 16u, load4(c2, c3, off + 16u));
    store4(c0, c1, off + 32u, load4(c2, c3, off + 32u));
    store4(c0, c1, off + 48u, load4(c2, c3, off + 48u));
}
"#;

fn fxc(source: &str) -> Result<Vec<u8>, String> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;
    let text = format!("{RS_DEF}{COMMON_HLSL}{source}");
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    let r = unsafe {
        D3DCompile(
            text.as_ptr().cast(),
            text.len(),
            s!("bvh_builder"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            UNBOUNDED_TABLES,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let bytes = |b: &ID3DBlob| unsafe {
        std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec()
    };
    match (r, code) {
        (Ok(()), Some(c)) => Ok(bytes(&c)),
        (r, _) => Err(format!(
            "{r:?}: {}",
            errors.map(|e| String::from_utf8_lossy(&bytes(&e)).into_owned()).unwrap_or_default()
        )),
    }
}

struct Pipelines {
    root: ID3D12RootSignature,
    build_blas: ID3D12PipelineState,
    rehydrate_copy: ID3D12PipelineState,
    rehydrate_leaves: ID3D12PipelineState,
    build_tlas: ID3D12PipelineState,
    copy_and_size: ID3D12PipelineState,
    sizes: HashMap<u64, u64>,
    stats: BuilderStats,
    last_log_frame: u64,
}

#[derive(Default, Clone, Copy)]
struct BuilderStats {
    blas_builds: u64,
    blas_rehydrates: u64,
    tlas_builds: u64,
    copies: u64,
    postbuilds: u64,
}

unsafe impl Send for Pipelines {}

static BUILDER: Mutex<Option<Result<Pipelines, String>>> = Mutex::new(None);

impl Pipelines {
    fn new(device: &ID3D12Device) -> Result<Self, String> {
        let blas_bc = fxc(BUILD_BLAS_HLSL)?;
        let rehyd_copy_bc = fxc(&format!("{REHYDRATE_PARAMS_HLSL}{REHYDRATE_COPY_HLSL}"))?;
        let rehyd_leaves_bc = fxc(&format!("{REHYDRATE_PARAMS_HLSL}{REHYDRATE_LEAVES_HLSL}"))?;
        let tlas_bc = fxc(BUILD_TLAS_HLSL)?;
        let copy_bc = fxc(COPY_AND_SIZE_HLSL)?;
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &blas_bc) }
            .map_err(|e| format!("CreateRootSignature: {e}"))?;
        let make_pso = |code: &[u8]| -> Result<ID3D12PipelineState, String> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let made: windows::core::Result<ID3D12PipelineState> = unsafe { device.CreateComputePipelineState(&desc) };
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            made.map_err(|e| format!("CreateComputePipelineState: {e}"))
        };
        Ok(Pipelines {
            build_blas: make_pso(&blas_bc)?,
            rehydrate_copy: make_pso(&rehyd_copy_bc)?,
            rehydrate_leaves: make_pso(&rehyd_leaves_bc)?,
            build_tlas: make_pso(&tlas_bc)?,
            copy_and_size: make_pso(&copy_bc)?,
            root,
            sizes: HashMap::new(),
            stats: BuilderStats::default(),
            last_log_frame: 0,
        })
    }

    fn note_size(&mut self, va: u64, bytes: u64) {
        if self.sizes.len() > 131_072 {
            self.sizes.clear();
        }
        self.sizes.insert(va, bytes);
    }
}

fn rd32(p: usize) -> u32 {
    unsafe { (p as *const u32).read_unaligned() }
}
fn rd64(p: usize) -> u64 {
    unsafe { (p as *const u64).read_unaligned() }
}

fn align256(x: u64) -> u64 {
    x.max(256).next_multiple_of(256)
}

fn index_elem_bytes(fmt: u32) -> u64 {
    match fmt {
        57 | 53 => 2,
        42 | 39 => 4,
        _ => 0,
    }
}

fn vertex_elem_bytes(fmt: u32) -> u64 {
    match fmt {
        6 => 12,
        10 | 11 | 13 | 16 => 8,
        24 | 28 | 31 | 34 | 35 | 37 => 4,
        49 | 51 => 2,
        _ => 12,
    }
}

fn check_known_formats(ifmt: u32, vfmt: u32) {
    static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let known_i = matches!(ifmt, 0 | 39 | 42 | 53 | 57);
    let known_v = matches!(vfmt, 6 | 10 | 11 | 13 | 16 | 24 | 28 | 31 | 34 | 35 | 37 | 49 | 51);
    if (!known_i || !known_v) && WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        tracing::warn!(ifmt, vfmt, "native BVH builder: unexpected DXR index/vertex format");
    }
}

fn extra_allocated_instances(extra: Option<(usize, usize)>, count: u32) -> u32 {
    let mut instances = count;
    if let Some((size, stream)) = extra
        && stream != 0
    {
        for k in 0..(size / 16).min(8) {
            let allocated = rd32(stream + 16 * k + 8);
            if rd32(stream + 16 * k) == 1 && allocated <= 16 * count + 4096 {
                instances = instances.max(allocated);
            }
        }
    }
    instances
}

pub fn prebuild_info(inputs: *const u8, extra: *const u8, out: *mut u8) {
    if inputs.is_null() || out.is_null() {
        return;
    }
    let inp = inputs as usize;
    let kind = rd32(inp);
    let count = rd32(inp + 8);
    let layout = rd32(inp + 12);
    let descs = rd64(inp + 16) as usize;
    let extra_opt = if extra.is_null() {
        None
    } else {
        Some((rd64(extra as usize) as usize, rd64(extra as usize + 8) as usize))
    };
    let result_bytes = if kind == 0 {
        let instances = extra_allocated_instances(extra_opt, count);
        align256(128 + 128 * u64::from(instances))
    } else if kind == 1 && layout <= 1 && descs != 0 {
        let mut tris = 0u64;
        for k in 0..count as usize {
            let g = if layout == 0 { descs + 56 * k } else { rd64(descs + 8 * k) as usize };
            if g == 0 || rd32(g) != 0 {
                continue;
            }
            let (ifmt, icount, vcount) = (rd32(g + 16), rd32(g + 24), rd32(g + 28));
            tris += u64::from(if ifmt == 0 { vcount } else { icount } / 3);
        }
        align256(128 + 64 * tris)
    } else {
        256
    };
    unsafe {
        let p = out as *mut u64;
        p.write_unaligned(result_bytes);
        p.add(1).write_unaligned(256);
        p.add(2).write_unaligned(256);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuGeomDesc {
    dest_lo: u32,
    dest_hi: u32,
    tri_offset: u32,
    tri_count: u32,
    geom_idx_and_flags: u32,
    index_format: u32,
    vertex_format: u32,
    vertex_stride: u32,
    ib_lo: u32,
    ib_hi: u32,
    vb_lo: u32,
    vb_hi: u32,
    xform_lo: u32,
    xform_hi: u32,
    vertex_count: u32,
    pad: u32,
}

enum Op {
    BuildBlas {
        dest_va: u64,
        geom_base: u32,
        geom_count: u32,
        total_tris: u32,
        header_flags: u32,
        result_bytes: u64,
    },
    RehydrateBlas {
        dest_va: u64,
        param: u32,
        size16: u32,
        groups: u32,
        result_bytes: u64,
    },
    BuildTlas {
        dest_va: u64,
        inst_va: u64,
        num_descs: u32,
        layout: u32,
        result_bytes: u64,
    },
    Copy {
        dst_va: u64,
        src_va: u64,
    },
}

struct Work {
    ops: Vec<Op>,
    geoms: Vec<GpuGeomDesc>,
    postbuilds: Vec<(u64, u64)>,
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
    packed: Vec<u64>,
    rt_items: Vec<Item>,
    params: Vec<[u32; 32]>,
}

fn packed_index_span(ib: u64, tris: u32) -> u64 {
    let mut head = [0u32; 2];
    crate::host::copy_mapped(head.as_mut_ptr().cast(), ib as *const u8, 8, false);
    let base = u64::from(((head[0] << 4) & 0x1f_fff0) | 12);
    let groups = ((base - 12) / 16) as usize;
    let mut words = vec![0u32; groups * 4];
    if groups > 0 {
        crate::host::copy_mapped(words.as_mut_ptr().cast(), (ib + 12) as *const u8, groups * 16, false);
    }
    let furthest = (0..groups).map(|g| (words[4 * g + 1] & 0xffff) | ((words[4 * g] << 2) & 0x1_0000)).max().unwrap_or(0);
    let records_end = base + 4 * u64::from(tris);
    let table_end = base + 4 * u64::from(head[1]) + 2 * (u64::from(furthest) + 128);
    records_end.max(table_end).min(64 << 20)
}

fn rotation_matrix(q: u32) -> [[f32; 3]; 3] {
    const COS: [f32; 5] = [1.0, 0.923_879_53, 0.707_106_78, 0.382_683_43, 0.0];
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| {
        let mut o = [[0.0f32; 3]; 3];
        for (i, row) in o.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        o
    };
    let (rx, ry, rz) = ((q & 3) as usize, ((q >> 2) & 3) as usize, ((q >> 4) & 3) as usize);
    let (cx, sx) = (COS[rx], COS[4 - rx]);
    let (cy, sy) = (COS[ry], COS[4 - ry]);
    let (cz, sz) = (COS[rz], COS[4 - rz]);
    let x = [[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]];
    let y = [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]];
    let z = [[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]];
    mul(z, mul(y, x))
}

fn parse_geoms(
    dest_va: u64,
    count: u32,
    layout: u32,
    descs: usize,
    out_geoms: &mut Vec<GpuGeomDesc>,
    reads: &mut Vec<(u64, u64)>,
) -> (u32, u32, u32, bool, bool) {
    let geom_base = out_geoms.len() as u32;
    let mut tri_offset = 0u32;
    let (mut has_opaque, mut has_non_opaque) = (false, false);
    for k in 0..count as usize {
        let g = if layout == 0 { descs + 56 * k } else { rd64(descs + 8 * k) as usize };
        if g == 0 || rd32(g) != 0 {
            out_geoms.push(GpuGeomDesc {
                dest_lo: dest_va as u32,
                dest_hi: (dest_va >> 32) as u32,
                tri_offset,
                tri_count: 0,
                geom_idx_and_flags: (k as u32) << 8,
                index_format: 0,
                vertex_format: 6,
                vertex_stride: 12,
                ib_lo: 0,
                ib_hi: 0,
                vb_lo: 0,
                vb_hi: 0,
                xform_lo: 0,
                xform_hi: 0,
                vertex_count: 0,
                pad: 0,
            });
            continue;
        }
        let gflags = rd32(g + 4);
        if gflags & 1 != 0 {
            has_opaque = true;
        } else {
            has_non_opaque = true;
        }
        let xform = rd64(g + 8);
        let ifmt = rd32(g + 16);
        let vfmt = rd32(g + 20);
        let icount = rd32(g + 24);
        let vcount = rd32(g + 28);
        let ib = rd64(g + 32);
        let vb = rd64(g + 40);
        check_known_formats(ifmt, vfmt);
        let elem_bytes = vertex_elem_bytes(vfmt);
        let stride_word = rd64(g + 48) as u32 & 0xffff;
        let stride = stride_word & 0x7fff;
        let ib = if ifmt == 53 { ib & !3 } else { ib };
        let tris = if ifmt == 0 { vcount } else { icount } / 3;
        if ib != 0 && icount > 0 {
            match ifmt {
                53 => reads.push((ib, packed_index_span(ib, tris))),
                _ if index_elem_bytes(ifmt) > 0 => reads.push((ib, u64::from(icount) * index_elem_bytes(ifmt))),
                _ => {}
            }
        }
        if vb != 0 && vcount > 0 {
            let vb_bytes = u64::from(vcount - 1) * u64::from(stride) + elem_bytes;
            reads.push((vb, vb_bytes));
            if vfmt == 16 && vb >= 32 {
                reads.push((vb - 32, 32));
            }
        }
        if xform != 0 {
            reads.push((xform, 48));
        }
        out_geoms.push(GpuGeomDesc {
            dest_lo: dest_va as u32,
            dest_hi: (dest_va >> 32) as u32,
            tri_offset,
            tri_count: tris,
            geom_idx_and_flags: ((k as u32) << 8) | (gflags & 0x7f),
            index_format: ifmt,
            vertex_format: vfmt,
            vertex_stride: stride_word,
            ib_lo: ib as u32,
            ib_hi: (ib >> 32) as u32,
            vb_lo: vb as u32,
            vb_hi: (vb >> 32) as u32,
            xform_lo: xform as u32,
            xform_hi: (xform >> 32) as u32,
            vertex_count: vcount,
            pad: 0,
        });
        tri_offset = tri_offset.saturating_add(tris);
    }
    let geom_count = out_geoms.len() as u32 - geom_base;
    (geom_base, geom_count, tri_offset, has_opaque, has_non_opaque)
}

fn flat_blas(
    dest_va: u64,
    count: u32,
    layout: u32,
    descs: usize,
    out_geoms: &mut Vec<GpuGeomDesc>,
    reads: &mut Vec<(u64, u64)>,
) -> (u32, u32, u32, bool, bool) {
    let (geom_base, mut geom_count, total_tris, has_op, has_non) = parse_geoms(dest_va, count, layout, descs, out_geoms, reads);
    if geom_count == 0 {
        out_geoms.push(GpuGeomDesc {
            dest_lo: dest_va as u32,
            dest_hi: (dest_va >> 32) as u32,
            tri_offset: 0,
            tri_count: 0,
            geom_idx_and_flags: 0,
            index_format: 0,
            vertex_format: 6,
            vertex_stride: 12,
            ib_lo: 0,
            ib_hi: 0,
            vb_lo: 0,
            vb_hi: 0,
            xform_lo: 0,
            xform_hi: 0,
            vertex_count: 0,
            pad: 0,
        });
        geom_count = 1;
    }
    (geom_base, geom_count, total_tris, has_op, has_non)
}

pub fn batched(list: *const crate::object::Object, n: u32, descs: *const u8) {
    if n == 0 || descs.is_null() {
        return;
    }
    let mut work = Work {
        ops: Vec::with_capacity(n as usize),
        geoms: Vec::new(),
        postbuilds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        packed: Vec::new(),
        rt_items: Vec::with_capacity(n as usize),
        params: Vec::new(),
    };
    for k in 0..n as usize {
        let e = descs as usize + 80 * k;
        let dest_va = rd64(e);
        if dest_va == 0 {
            continue;
        }
        let kind = rd32(e + 8);
        let flags = rd32(e + 12);
        let count = rd32(e + 16);
        let layout = rd32(e + 20);
        let ptr = rd64(e + 24);
        let num_pb = rd32(e + 48);
        let pb_ptr = rd64(e + 56) as usize;
        let extra = Some((rd64(e + 64) as usize, rd64(e + 72) as usize));

        let result_bytes = if kind == 0 {
            let instances = extra_allocated_instances(extra, count);
            let bytes = align256(128 + 128 * u64::from(instances));
            if ptr != 0 && count > 0 {
                let read_bytes = if layout == 1 { 8 * u64::from(count) } else { 64 * u64::from(count) };
                work.reads.push((ptr, read_bytes));
            }
            work.writes.push((dest_va, bytes));
            work.ops.push(Op::BuildTlas { dest_va, inst_va: ptr, num_descs: count, layout, result_bytes: bytes });
            if instances > 0 {
                work.rt_items.push(Item::Top { va: dest_va, instances });
            }
            bytes
        } else if kind == 1 && layout <= 1 && ptr != 0 {
            let updatable = (flags & 0x1) != 0;
            let update = (flags & 0x20) != 0;
            let header_flags = 0x8000_0006u32 | if updatable { 0x0004_0000 } else { 0 };
            let (geom_base, geom_count, total_tris, has_op, has_non) =
                flat_blas(dest_va, count, layout, ptr as usize, &mut work.geoms, &mut work.reads);
            let bytes = align256(128 + 64 * u64::from(total_tris));
            work.writes.push((dest_va, bytes));
            work.ops.push(Op::BuildBlas { dest_va, geom_base, geom_count, total_tris, header_flags, result_bytes: bytes });
            if total_tris > 0 {
                crate::rt::note_opacity_flags(dest_va, has_op, has_non);
                work.rt_items.push(Item::Bottom { va: dest_va, triangles: total_tris.min(1 << 24), update });
            }
            bytes
        } else {
            continue;
        };

        if num_pb > 0 && pb_ptr != 0 {
            for p in 0..num_pb as usize {
                let pb_va = rd64(pb_ptr + 16 * p);
                let pb_type = rd32(pb_ptr + 16 * p + 8);
                if pb_va != 0 && (pb_type == 0 || pb_type == 3) {
                    work.postbuilds.push((pb_va, result_bytes));
                }
            }
        }
    }
    enqueue(list, work);
}

pub fn rehydrated(list: *const crate::object::Object, n: u32, descs: *const u8, overrides: *const u64) -> i32 {
    if n == 0 || descs.is_null() {
        return 0;
    }
    let mut work = Work {
        ops: Vec::with_capacity(n as usize),
        geoms: Vec::new(),
        postbuilds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        packed: Vec::new(),
        rt_items: Vec::with_capacity(n as usize),
        params: Vec::new(),
    };
    let mut refused = 0u32;
    for k in 0..n as usize {
        let e = descs as usize + 48 * k;
        let dest_va = rd64(e);
        if dest_va == 0 {
            continue;
        }
        let kind = rd32(e + 8);
        let count = rd32(e + 16);
        let layout = rd32(e + 20);
        let ptr = rd64(e + 24);
        let override_va = if !overrides.is_null() {
            unsafe { overrides.add(k).read_unaligned() }
        } else {
            0
        };
        let source = rd64(e + 32);
        let header_va = if override_va != 0 { override_va } else { source };
        let src_va = if source != 0 { source } else { header_va };
        if kind != 1 || layout > 1 || ptr == 0 || header_va == 0 {
            continue;
        }
        let mut hdr = [0u32; 16];
        crate::host::copy_mapped(hdr.as_mut_ptr().cast(), header_va as *const u8, 64, false);
        let flags = hdr[0];
        if flags & 0x0100_0000 == 0 {
            refused += 1;
            continue;
        }
        let (geom_base, geom_count, total_tris, has_op, has_non) =
            parse_geoms(dest_va, count, layout, ptr as usize, &mut work.geoms, &mut work.reads);
        let (leaves_at, elems, cp) = (hdr[13], hdr[3], hdr[15]);
        let size16 = if source == dest_va {
            1
        } else {
            let size = if hdr[11] != 0 {
                hdr[14]
            } else {
                let tess = (flags >> 20) & 0xf;
                tess * tess * 144 + 64
            };
            size.wrapping_add(15) >> 4
        };
        let mut block = [0u32; 32];
        block[0] = dest_va as u32;
        block[1] = (dest_va >> 32) as u32;
        block[2] = src_va as u32;
        block[3] = (src_va >> 32) as u32;
        block[4] = geom_base;
        block[5] = geom_count;
        block[6] = leaves_at;
        block[7] = elems;
        block[15] = size16;
        if cp != 0x007f_7f7f {
            let f = |i: usize| f32::from_bits(hdr[i]);
            let centre = |lo: f32, hi: f32| if lo > 0.0 || hi < 0.0 { (lo + hi) * 0.5 } else { 0.0 };
            let translation =
                if cp & 0x4000_0000 != 0 { [centre(f(4), f(7)), centre(f(5), f(8)), centre(f(6), f(9))] } else { [0.0; 3] };
            let scale = if cp & 0x8000_0000 != 0 {
                [(cp & 0xff) << 23, ((cp >> 8) & 0xff) << 23, ((cp >> 16) & 0xff) << 23].map(f32::from_bits)
            } else {
                [1.0; 3]
            };
            let rot = rotation_matrix((cp >> 24) & 0x3f);
            block[8..11].copy_from_slice(&translation.map(f32::to_bits));
            block[11] = 1;
            block[12..15].copy_from_slice(&scale.map(f32::to_bits));
            for (row, at) in rot.iter().zip([16usize, 20, 24]) {
                block[at..at + 3].copy_from_slice(&row.map(f32::to_bits));
            }
        }
        let leaves_end = u64::from(leaves_at) + 64 * u64::from(elems);
        let span = leaves_end.max(16 * u64::from(size16));
        work.reads.push((src_va, span));
        work.writes.push((dest_va, span));
        let root_index = (((hdr[12] >> 3) << 6).wrapping_sub(leaves_at)) >> 6;
        let parent_at = hdr[14].wrapping_add(root_index.wrapping_mul(4));
        work.writes.push((dest_va + u64::from(parent_at), 4));
        work.packed.push(src_va);
        let result_bytes = if hdr[1] > 1 && hdr[1] < (1 << 22) { align256(u64::from(hdr[1] + 1) * 64) } else { align256(span) };
        let param = work.params.len() as u32;
        work.params.push(block);
        work.ops.push(Op::RehydrateBlas { dest_va, param, size16, groups: elems.div_ceil(2048), result_bytes });
        if total_tris > 0 && elems > 0 {
            crate::rt::note_opacity_flags(dest_va, has_op, has_non);
            work.rt_items.push(Item::Bottom { va: dest_va, triangles: elems.min(1 << 24), update: false });
        }
    }
    if refused > 0 {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::warn!(refused, "native BVH builder: rehydrate sources whose header is not Dehydrated, left out");
        }
    }
    enqueue(list, work);
    0
}

pub fn copied(list: *const crate::object::Object, to: u64, from: u64, mode: u32) {
    if mode > 1 || to == 0 || from == 0 || to == from {
        return;
    }
    let work = Work {
        ops: vec![Op::Copy { dst_va: to, src_va: from }],
        geoms: Vec::new(),
        postbuilds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        packed: Vec::new(),
        rt_items: vec![Item::Copy { va: to, from }],
        params: Vec::new(),
    };
    enqueue(list, work);
}

fn enqueue(list: *const crate::object::Object, work: Work) {
    if work.ops.is_empty() && work.postbuilds.is_empty() && work.rt_items.is_empty() {
        return;
    }
    crate::list::external(list, Box::new(move |host| execute(host, &work).unwrap_or(false)));
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
        ..Default::default()
    }
}

fn execute(host: &crate::host::HostList, work: &Work) -> Option<bool> {
    let heap = match crate::list::external_view_heap() {
        0 => return None,
        h => crate::descriptor::heap(h as crate::object::This).host()?,
    };
    let mut guard = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let made = Pipelines::new(&crate::host::host()?.device);
        match &made {
            Ok(_) => tracing::info!(
                "native BVH builder: replacing the title's structure-builder DLL with native PC HLSL + DXR 1.1 (BLACKBEBE_NATIVE_BVH_BUILDER=1)"
            ),
            Err(e) => tracing::warn!("native BVH builder: init failed ({e})"),
        }
        *guard = Some(made);
    }
    let p = guard.as_mut()?.as_mut().ok()?;

    let mut reads = work.reads.clone();
    let mut writes = work.writes.clone();
    for op in &work.ops {
        if let &Op::Copy { dst_va, src_va } = op {
            let bytes = p.sizes.get(&src_va).copied().unwrap_or(256 << 10);
            reads.push((src_va, bytes));
            writes.push((dst_va, bytes));
        }
    }
    let pb_vas: Vec<u64> = work.postbuilds.iter().map(|&(va, _)| va).collect();
    let ready = crate::memory::ready_exact(host, heap, &reads, &writes, &work.packed, &pb_vas)?;

    let geoms_bytes = work.geoms.len() * std::mem::size_of::<GpuGeomDesc>();
    let params_at = geoms_bytes as u32;
    let geoms_va = if !work.geoms.is_empty() || !work.params.is_empty() {
        let params_bytes = work.params.len() * 128;
        let byte_len = (geoms_bytes + params_bytes).max(16) as u64;
        let (va, dst) = host.scratch(byte_len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(work.geoms.as_ptr().cast::<u8>(), dst, geoms_bytes);
            std::ptr::copy_nonoverlapping(work.params.as_ptr().cast::<u8>(), dst.add(geoms_bytes), params_bytes);
        }
        va
    } else {
        ready.directory
    };

    let list = &host.list;
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        host.meter_pipeline("blackbebe: native PC BVH builder (replacing the title's structure-builder DLL)");
        list.ResourceBarrier(&[uav_barrier()]);
        list.SetComputeRootSignature(&p.root);
        list.SetComputeRootShaderResourceView(1, ready.directory);
        list.SetComputeRootDescriptorTable(2, heap.gpu_handle(ready.base));
        list.SetComputeRootShaderResourceView(3, geoms_va);

        let mut cur_pso: u8 = 0;
        let rehydrates: Vec<(u64, u32, u32, u32, u64)> = work
            .ops
            .iter()
            .filter_map(|op| match *op {
                Op::RehydrateBlas { dest_va, param, size16, groups, result_bytes } => {
                    Some((dest_va, params_at + 128 * param, size16, groups, result_bytes))
                }
                _ => None,
            })
            .collect();
        if !rehydrates.is_empty() {
            list.SetPipelineState(&p.rehydrate_copy);
            for &(_, at, size16, _, _) in &rehydrates {
                let consts = [at, 0, 0, 0, 0, 0, 0, 0];
                list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                list.Dispatch(size16.max(1).div_ceil(64), 1, 1);
            }
            list.ResourceBarrier(&[uav_barrier()]);
            list.SetPipelineState(&p.rehydrate_leaves);
            for &(dest_va, at, _, groups, result_bytes) in &rehydrates {
                if groups > 0 {
                    let consts = [at, 0, 0, 0, 0, 0, 0, 0];
                    list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                    list.Dispatch(groups, 1, 1);
                }
                p.note_size(dest_va, result_bytes);
                p.stats.blas_rehydrates += 1;
            }
            cur_pso = 2;
        }
        for op in &work.ops {
            match *op {
                Op::BuildBlas { dest_va, geom_base, geom_count, total_tris, header_flags, result_bytes } => {
                    if cur_pso != 1 {
                        list.SetPipelineState(&p.build_blas);
                        cur_pso = 1;
                    }
                    if geom_count == 0 {
                        p.note_size(dest_va, result_bytes);
                        continue;
                    }
                    for g in 0..geom_count {
                        let gi = geom_base + g;
                        let tris = work.geoms[gi as usize].tri_count;
                        let write_hdr = u32::from(g == 0);
                        if tris == 0 && write_hdr == 0 {
                            continue;
                        }
                        let consts = [gi, write_hdr, total_tris, header_flags, 0, 0, 0, 0];
                        list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                        list.Dispatch(tris.max(1).div_ceil(64), 1, 1);
                    }
                    p.note_size(dest_va, result_bytes);
                    p.stats.blas_builds += 1;
                }
                Op::RehydrateBlas { .. } => {}
                Op::BuildTlas { dest_va, inst_va, num_descs, layout, result_bytes } => {
                    if cur_pso != 0 && cur_pso != 3 {
                        list.ResourceBarrier(&[uav_barrier()]);
                    }
                    if cur_pso != 3 {
                        list.SetPipelineState(&p.build_tlas);
                        cur_pso = 3;
                    }
                    let consts = [
                        dest_va as u32,
                        (dest_va >> 32) as u32,
                        inst_va as u32,
                        (inst_va >> 32) as u32,
                        num_descs,
                        layout,
                        0,
                        0,
                    ];
                    list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                    list.Dispatch(num_descs.max(1).div_ceil(64), 1, 1);
                    p.note_size(dest_va, result_bytes);
                    p.stats.tlas_builds += 1;
                }
                Op::Copy { dst_va, src_va } => {
                    if cur_pso != 0 && cur_pso != 4 {
                        list.ResourceBarrier(&[uav_barrier()]);
                    }
                    if cur_pso != 4 {
                        list.SetPipelineState(&p.copy_and_size);
                        cur_pso = 4;
                    }
                    let bytes = p.sizes.get(&src_va).copied().unwrap_or(256 << 10);
                    let max_nodes = (bytes / 64).max(2).min(1 << 22) as u32;
                    let consts = [
                        dst_va as u32,
                        (dst_va >> 32) as u32,
                        src_va as u32,
                        (src_va >> 32) as u32,
                        max_nodes,
                        0,
                        0,
                        0,
                    ];
                    list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                    list.Dispatch(max_nodes.div_ceil(64), 1, 1);
                    p.note_size(dst_va, bytes);
                    p.stats.copies += 1;
                }
            }
        }

        if !work.postbuilds.is_empty() {
            if cur_pso != 4 {
                list.SetPipelineState(&p.copy_and_size);
            }
            for &(pb_va, size_bytes) in &work.postbuilds {
                let consts = [
                    pb_va as u32,
                    (pb_va >> 32) as u32,
                    size_bytes as u32,
                    (size_bytes >> 32) as u32,
                    0,
                    0,
                    1,
                    0,
                ];
                list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                p.stats.postbuilds += 1;
            }
        }
    }

    let frame = crate::frame::current();
    if frame >= p.last_log_frame + 120 {
        p.last_log_frame = frame;
        let s = p.stats;
        tracing::info!(
            "native BVH builder (replacing the title's structure-builder DLL): {} BLAS built, {} rehydrated (the DLL's copy + leaf passes), {} TLAS built, {} copies, {} postbuild sizes",
            s.blas_builds,
            s.blas_rehydrates,
            s.tlas_builds,
            s.copies,
            s.postbuilds
        );
    }
    drop(guard);

    let rt_recorded = crate::rt::record_with_ready(host, heap, &ready, &work.rt_items).unwrap_or(false);
    Some(true || rt_recorded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    #[test]
    fn all_native_bvh_builder_shaders_compile() {
        assert!(!fxc(BUILD_BLAS_HLSL).expect("BUILD_BLAS_HLSL must compile").is_empty());
        assert!(!fxc(&format!("{REHYDRATE_PARAMS_HLSL}{REHYDRATE_COPY_HLSL}")).expect("REHYDRATE_COPY_HLSL must compile").is_empty());
        assert!(!fxc(&format!("{REHYDRATE_PARAMS_HLSL}{REHYDRATE_LEAVES_HLSL}")).expect("REHYDRATE_LEAVES_HLSL must compile").is_empty());
        assert!(!fxc(BUILD_TLAS_HLSL).expect("BUILD_TLAS_HLSL must compile").is_empty());
        assert!(!fxc(COPY_AND_SIZE_HLSL).expect("COPY_AND_SIZE_HLSL must compile").is_empty());
    }

    #[test]
    fn dxgi_format_constants_match_windows_headers() {
        assert_eq!(DXGI_FORMAT_UNKNOWN.0 as u32, 0);
        assert_eq!(DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, 6);
        assert_eq!(DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32, 10);
        assert_eq!(DXGI_FORMAT_R16G16B16A16_UNORM.0 as u32, 11);
        assert_eq!(DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, 13);
        assert_eq!(DXGI_FORMAT_R32G32_FLOAT.0 as u32, 16);
        assert_eq!(DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32, 24);
        assert_eq!(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 28);
        assert_eq!(DXGI_FORMAT_R8G8B8A8_SNORM.0 as u32, 31);
        assert_eq!(DXGI_FORMAT_R16G16_FLOAT.0 as u32, 34);
        assert_eq!(DXGI_FORMAT_R16G16_UNORM.0 as u32, 35);
        assert_eq!(DXGI_FORMAT_R16G16_SNORM.0 as u32, 37);
        assert_eq!(DXGI_FORMAT_R32_TYPELESS.0 as u32, 39);
        assert_eq!(DXGI_FORMAT_R32_UINT.0 as u32, 42);
        assert_eq!(DXGI_FORMAT_R8G8_UNORM.0 as u32, 49);
        assert_eq!(DXGI_FORMAT_R8G8_SNORM.0 as u32, 51);
        assert_eq!(DXGI_FORMAT_R16_TYPELESS.0 as u32, 53);
        assert_eq!(DXGI_FORMAT_R16_UINT.0 as u32, 57);
        assert_eq!(index_elem_bytes(53), 2);
        assert_eq!(index_elem_bytes(57), 2);
        assert_eq!(index_elem_bytes(39), 4);
        assert_eq!(index_elem_bytes(42), 4);
    }

    #[test]
    fn prebuild_info_computes_compact_tlas_and_blas_sizes() {
        let mut tlas_in = [0u8; 24];
        tlas_in[0..4].copy_from_slice(&0u32.to_le_bytes());
        tlas_in[8..12].copy_from_slice(&100u32.to_le_bytes());
        let mut out = [0u64; 3];
        prebuild_info(tlas_in.as_ptr(), std::ptr::null(), out.as_mut_ptr().cast());
        assert_eq!(out[0], align256(128 + 128 * 100));
        assert_eq!(out[1], 256);
        assert_eq!(out[2], 256);

        let mut geom = [0u8; 56];
        geom[0..4].copy_from_slice(&0u32.to_le_bytes());
        geom[16..20].copy_from_slice(&57u32.to_le_bytes());
        geom[24..28].copy_from_slice(&300u32.to_le_bytes());
        let mut blas_in = [0u8; 24];
        blas_in[0..4].copy_from_slice(&1u32.to_le_bytes());
        blas_in[8..12].copy_from_slice(&1u32.to_le_bytes());
        blas_in[16..24].copy_from_slice(&(geom.as_ptr() as u64).to_le_bytes());
        prebuild_info(blas_in.as_ptr(), std::ptr::null(), out.as_mut_ptr().cast());
        assert_eq!(out[0], align256(128 + 64 * 100));
        assert_eq!(out[1], 256);
        assert_eq!(out[2], 256);
    }
}
