//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// `BLACKBEBE_RT_NATIVE=1`: the node test of a structure in title memory is
/// answered by the PC's own ray tracing ([`Lower::bvh_native`]).
pub(in crate::emit) fn native() -> bool {
    #[cfg(test)]
    if TEST_NATIVE.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_NATIVE").is_ok_and(|v| v.trim() == "1"))
}

pub(in crate::emit) fn native_opaque() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_NATIVE_OPAQUE.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLACKBEBE_RT_NATIVE_OPAQUE").is_ok_and(|v| v.trim() == "0") == false)
}

#[cfg(test)]
thread_local! {
    /// The tests' switch for [`native`].
    pub(in crate::emit) static TEST_NATIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::emit) static TEST_NATIVE_OPAQUE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// The tests' slot of the table (their heaps are small).
    pub(in crate::emit) static TEST_NATIVE_BASE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// View heap slots the host keeps for the PC's ray tracing: the last
/// [`NATIVE_SLOTS`] of the run of slots that holds the views of title memory
/// by address (`shader::USER_MEMORY_BASE`; the run is 4,096 slots, and
/// copies are numbered from its start). At [`NATIVE_FIRST`] past the run's
/// start a raw buffer (an unordered access view), the table of the
/// top-level structures; after it the PC structure of table entry 0, 1, ...
pub const NATIVE_SLOTS: u32 = 16;
/// See [`NATIVE_SLOTS`].
pub const NATIVE_FIRST: u32 = 4096 - NATIVE_SLOTS;
/// The first dword of the faults buffer that `BLACKBEBE_RT_NATIVE_COUNT=1`
/// counts in: box queries, new walks, traces begun, walks gone on with,
/// commits, candidates, ends, bottom-level boxes, triangle queries,
/// those with a walk under way, those answered with the candidate, and
/// queries of other kinds.
pub const NATIVE_COUNTS: u32 = 4000;
/// Entries the table has room for (and structure views after it).
pub const NATIVE_STRUCTURES: u32 = NATIVE_SLOTS - 1;
/// Entries a shader looks at.
const NATIVE_LOOKED: u32 = 8;
/// The table: entries of 16 bytes from this byte on. An entry: the title
/// address of a top-level structure's root node with the root's kind in its
/// low bits (two dwords), the root's node pointer, and the index of the
/// structure's first instance node in 64-byte nodes. An unused entry is zeros.
pub const NATIVE_TABLE_ENTRIES: u32 = 16;

/// One node-test instruction's state when the PC traces for it.
#[derive(Clone, Copy)]
pub(super) struct Query {
    /// The ray query's handle.
    handle: V,
    flags: u32,
    /// Variables of the thread's own. The root key of the walk under way
    /// (0: none), in two dwords.
    key_low: V,
    key_high: V,
    /// That structure's root node pointer and first instance node.
    root: V,
    elements: V,
    phase: V,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkMask {
    Const(u8),
    Dynamic(crate::ir::Value),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkConfig {
    flags: u32,
    mask: WalkMask,
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node, and
    /// whether there is a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                if native() {
                    return self.bvh_native(inst, dst, guard, pointer, low, high, &ray);
                }
                // One look for the node's copy, before the branches: a
                // node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, guard);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = self.memory(low, high, guard, false);
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (handle, byte, mapped) = self.bvh_memory(low, high, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let mut words = self.bvh_node_words(at, None, 16, 12);
        let second = self.bvh_second_half(at);
        words.extend(self.bvh_node_words(second, None, 0, 12));
        let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
        // (The look for the second half goes on in another block.)
        let wide_block = self.cur;
        self.s.m.terminate(wide_block, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let words = self.bvh_node_words(at, None, 16, 12);
        let f32t = self.s.t.f32;
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = words[n / 2];
            if n % 2 == 1 {
                h = self.s.m.bin(half_block, Bin::LShr, h, k16);
            }
            // The conversion reads the low 16 bits.
            halves.push(self.s.op(
                half_block,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[h],
            ));
        }
        self.s.m.terminate(half_block, Term::Br(join));
        self.cur = join;
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let there = match (at, second) {
            (NodeAt::Memory { mapped: first, .. }, NodeAt::Memory { mapped: last, .. }) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                let both = self.s.m.bin(join, Bin::And, first, mapped);
                Some([first, first, both, both])
            }
            _ => None,
        };
        let mut coords = Vec::with_capacity(24);
        for n in 0..24 {
            let phi = self.s.m.phi(join, f32t);
            self.s
                .m
                .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
            coords.push(phi);
        }
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = join;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            let from = self.binary(35, enter, fzero);
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}

impl<'a> Lower<'a> {
    /// The ray query and the variables of the node test at byte `offset`,
    /// made in the entry block the first time.
    fn ray_query(&mut self, offset: usize, ray_flags: u32) -> Query {
        if let Some(q) = self.ray_queries.get(&offset) {
            return *q;
        }
        let entry = self.s.entry;
        let (i32t, zero) = (self.s.t.i32, self.s.m.i32(0));
        let flags = self.s.m.i32(ray_flags);
        let handle = self
            .s
            .op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        self.s.flags |= flags::RAY_QUERY;
        let var = |l: &mut Self| {
            let p = l.s.m.alloca(entry, i32t);
            l.s.m.store(entry, p, zero);
            p
        };
        let q = Query {
            handle,
            flags: ray_flags,
            key_low: var(self),
            key_high: var(self),
            root: var(self),
            elements: var(self),
            phase: var(self),
        };
        self.ray_queries.insert(offset, q);
        q
    }

    /// The view heap slot of the table ([`NATIVE_SLOTS`]).
    fn native_table(&mut self) -> V {
        #[cfg(test)]
        if TEST_NATIVE_BASE.get() != 0 {
            return self.s.m.i32(TEST_NATIVE_BASE.get());
        }
        use super::super::shader::USER_MEMORY_BASE;
        let base = self.host_word(crate::native::RootType::Other(USER_MEMORY_BASE), 0, 0);
        let first = self.s.m.i32(NATIVE_FIRST);
        // (In the entry block, where the host word is loaded.)
        self.s.m.bin(self.s.entry, Bin::Add, base, first)
    }

    /// `BLACKBEBE_RT_NATIVE_COUNT=1` (looking into a native walk): one more of
    /// `event` in the faults buffer, at dword [`NATIVE_COUNTS`] + `event`
    /// (page notes may land on these dwords too: a count that is a page
    /// number is one).
    fn native_count(&mut self, block: usize, event: u32) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("BLACKBEBE_RT_NATIVE_COUNT").is_ok_and(|v| v.trim() == "1")) {
            return;
        }
        let faults = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
        let (add, byte) = (self.s.m.i32(0), self.s.m.i32(4 * (NATIVE_COUNTS + event)));
        let (undef, one, i32t) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(1), self.s.t.i32);
        self.s.op(
            block,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32t,
            78,
            &[faults, add, byte, undef, undef, one],
        );
    }

    /// A ray query's state: `name` is the overload (`i32`, `i1`, `f32`).
    fn ray_state(&mut self, q: &Query, name: &str, opcode: u32, component: Option<u8>) -> V {
        let c = self.cur;
        let (family, ty) = match (name, component) {
            ("f32", Some(_)) => ("rayQuery_StateVector.f32", self.s.t.f32),
            ("f32", None) => ("rayQuery_StateScalar.f32", self.s.t.f32),
            ("i1", _) => ("rayQuery_StateScalar.i1", self.s.t.i1),
            _ => ("rayQuery_StateScalar.i32", self.s.t.i32),
        };
        match component {
            Some(k) => {
                let k = self.s.m.i8(k);
                self.s.op(c, family, Attr::ReadOnly, ty, opcode, &[q.handle, k])
            }
            None => self.s.op(c, family, Attr::ReadOnly, ty, opcode, &[q.handle]),
        }
    }

    /// The node test of a structure in title memory, answered by the PC's
    /// ray tracing over the PC structures the host built of the title's
    /// (`BLACKBEBE_RT_NATIVE=1`). The title's walk stays as it is: its stack,
    /// its instance transform, mask, culling, opacity, any-hit code and what
    /// it reads of a hit all run, on the title's own nodes. Only what the
    /// node test answers changes, so that the walk visits two nodes for each
    /// triangle the PC's traversal finds instead of every box on the way:
    ///
    /// - the root box of a top-level structure: the next candidate of the
    ///   PC's query (a new query if the root or the ray is another one). The
    ///   answer is two children, the candidate's instance node and the root
    ///   again, which the walk comes back to for the next candidate; none
    ///   when the PC has no more. A ray extent shorter than what the PC has
    ///   committed says the title took the last candidate: committed first;
    /// - a box asked for after an instance: one child, the candidate's
    ///   triangle node (the PC structure has two triangles for each title
    ///   triangle node, in the nodes' order, and carries the bottom level's
    ///   first triangle node as the instance's id);
    /// - a triangle: the candidate's distance and weights with a
    ///   denominator of +1 (seen from the front) or -1, when the pointer
    ///   names the candidate's triangle of the node; a miss otherwise.
    ///
    /// takes any children a box test returns and breaks when a pop finds
    /// none).
    #[allow(clippy::too_many_arguments)]
    fn bvh_native(
        &mut self,
        inst: &Inst,
        dst: u8,
        guard: Option<V>,
        pointer: V,
        low: V,
        high: V,
        ray: &Ray,
    ) -> Result<(), Why> {
        let split_opaque = native_opaque();
        let walk = if split_opaque {
            analyze_walk(self.x.p, inst.machine.offset)
        } else {
            WalkConfig { flags: RAY_FLAGS, mask: WalkMask::Const(0xff) }
        };
        let (dyn_mask_v, const_mask, mask_proven) = match walk.mask {
            WalkMask::Const(m) => (None, m, true),
            WalkMask::Dynamic(val) => {
                if value_dominates_inst(self.x.p, val, inst)
                    && let Some(super::Val::I32(v)) = self.vals.get(&val).copied()
                {
                    (Some(v), 0xff, true)
                } else {
                    (None, 0xff, false)
                }
            }
            WalkMask::Unknown => (None, 0xff, false),
        };
        let desired_flags = if !mask_proven && (walk.flags & 0x2) == 0 {
            walk.flags | 0x2
        } else {
            walk.flags
        };
        let q = self.ray_query(inst.machine.offset, desired_flags);
        let ray_flags = q.flags;
        let use_committed = (ray_flags & 0x2) == 0;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (zero, one, two, three, none) = (k(self, 0), k(self, 1), k(self, 2), k(self, 3), k(self, bvh::NONE));
        let miss = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        // The table's slot. (The host word is asked for here, where the
        // node read through the directory asks for it: a program's user
        // data keeps its layout whichever way the node test is lowered.)
        let native_table = self.native_table();
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k3, k4, k6, k7) = (k(self, 3), k(self, 4), k(self, 6), k(self, 7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let nb = |l: &mut Self| l.s.m.new_block();
        let (box_block, other_block, triangle_block, join) = (nb(self), nb(self), nb(self), nb(self));
        self.s.m.terminate(head, Term::CondBr(is_box, box_block, other_block));
        self.s
            .m
            .terminate(other_block, Term::CondBr(is_triangle, triangle_block, join));

        self.native_count(box_block, 0);
        self.native_count(other_block, 11);
        // ---- a box ----
        let (same_block, else_block, start_block, trace_block) = (nb(self), nb(self), nb(self), nb(self));
        let (continue_block, commit_block, proceed_block) = (nb(self), nb(self), nb(self));
        let (candidate_block, done_block, bottom_block, box_join) = (nb(self), nb(self), nb(self), nb(self));
        let comm_blocks = use_committed.then(|| (nb(self), nb(self), nb(self), nb(self)));
        let c = box_block;
        let key_low = self.s.m.bin(c, Bin::Or, low, kind);
        let (was_low, was_high) = (self.s.m.load(c, q.key_low), self.s.m.load(c, q.key_high));
        let (a, b) = (
            self.s.m.cmp(c, pred::EQ, was_low, key_low),
            self.s.m.cmp(c, pred::EQ, was_high, high),
        );
        let same_root = self.s.m.bin(c, Bin::And, a, b);
        self.s.m.terminate(c, Term::CondBr(same_root, same_block, else_block));
        // The walk under way has this root: the same ray too?
        self.cur = same_block;
        let mut same_ray = self.s.m.bool(true);
        for n in 0..3u8 {
            for (opcode, mine) in [(196, ray.origin[n as usize]), (197, ray.direction[n as usize])] {
                let its = self.ray_state(&q, "f32", opcode, Some(n));
                let eq = self.s.m.cmp(same_block, pred::OEQ, its, mine);
                same_ray = self.s.m.bin(same_block, Bin::And, same_ray, eq);
            }
        }
        self.s
            .m
            .terminate(same_block, Term::CondBr(same_ray, continue_block, start_block));
        let phase = self.s.m.load(else_block, q.phase);
        let bottom = self.s.m.cmp(else_block, pred::EQ, phase, one);
        if let Some((else_comm_block, _, _, bottom_comm_block)) = comm_blocks {
            self.s
                .m
                .terminate(else_block, Term::CondBr(bottom, bottom_block, else_comm_block));
            let is_comm = self.s.m.cmp(else_comm_block, pred::EQ, phase, two);
            self.s
                .m
                .terminate(else_comm_block, Term::CondBr(is_comm, bottom_comm_block, start_block));
        } else {
            self.s
                .m
                .terminate(else_block, Term::CondBr(bottom, bottom_block, start_block));
        }
        // A new walk: the ray must be one the PC may trace, and the root one
        // of the table's.
        self.cur = start_block;
        let c = start_block;
        self.native_count(c, 1);
        let (infinity, minus) = (
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(f32::NEG_INFINITY.to_bits()),
        );
        let fzero = self.s.m.f32(0);
        let mut ok = self.s.m.cmp(c, pred::OGE, ray.extent, fzero);
        for &x in ray.origin.iter().chain(&ray.direction) {
            for (p, bound) in [(pred::OLT, infinity), (pred::OGT, minus)] {
                let within = self.s.m.cmp(c, p, x, bound);
                ok = self.s.m.bin(c, Bin::And, ok, within);
            }
        }
        let table_slot = native_table;
        // (An unordered access view: the host's card passes write the table,
        // and a buffer read through such a view needs no change of state.)
        let table = self.s.heap_handle(c, table_slot, false, false, (11 | 0x1000, 0));
        let (undef, all, align) = (self.s.m.undef(i32t), self.s.m.i8(15), k(self, 4));
        let (mut found, mut slot, mut root, mut elements) = (self.s.m.bool(false), zero, zero, zero);
        for n in 0..NATIVE_LOOKED {
            let at = k(self, NATIVE_TABLE_ENTRIES + 16 * n);
            let e = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[table, at, undef, all, align],
            );
            let mut w = [zero; 4];
            for (j, w) in w.iter_mut().enumerate() {
                let f = self.s.m.extract(c, e, j as u32);
                *w = self.as_int(f);
            }
            let (a, b) = (
                self.s.m.cmp(c, pred::EQ, w[0], key_low),
                self.s.m.cmp(c, pred::EQ, w[1], high),
            );
            let hit = self.s.m.bin(c, Bin::And, a, b);
            found = self.s.m.bin(c, Bin::Or, found, hit);
            let n = k(self, n);
            slot = self.s.m.select(c, hit, n, slot);
            root = self.s.m.select(c, hit, w[2], root);
            elements = self.s.m.select(c, hit, w[3], elements);
        }
        let go = self.s.m.bin(c, Bin::And, ok, found);
        if std::env::var("BLACKBEBE_RT_NATIVE_COUNT").is_ok_and(|v| v.trim() == "1") {
            // Looking into a lookup: what one thread had (the key, the
            // table's dword 0 and its first entry's key, the ray's validity).
            let faults = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
            let first = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[table, zero, undef, all, align]);
            let count = self.s.m.extract(c, first, 0);
            let count = self.as_int(count);
            let e0 = k(self, NATIVE_TABLE_ENTRIES);
            let e = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[table, e0, undef, all, align]);
            let (e_low, e_high) = (self.s.m.extract(c, e, 0), self.s.m.extract(c, e, 1));
            let (e_low, e_high) = (self.as_int(e_low), self.as_int(e_high));
            let i32t2 = self.s.t.i32;
            let okw = self.s.m.cast(c, super::Cast::ZExt, ok, i32t2);
            let foundw = self.s.m.cast(c, super::Cast::ZExt, found, i32t2);
            for (n, v) in [key_low, high, count, e_low, e_high, okw, foundw, native_table].into_iter().enumerate() {
                let at = k(self, 4 * (NATIVE_COUNTS + 20 + n as u32));
                let mask = self.s.m.i8(1);
                self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[faults, at, undef, v, undef, undef, undef, mask, align]);
            }
        }
        self.s.m.terminate(c, Term::CondBr(go, trace_block, done_block));
        let c = trace_block;
        self.cur = c;
        self.native_count(c, 2);
        self.s.m.store(c, q.key_low, key_low);
        self.s.m.store(c, q.key_high, high);
        self.s.m.store(c, q.root, root);
        self.s.m.store(c, q.elements, elements);
        self.s.m.store(c, q.phase, zero);
        let first = self.s.m.bin(c, Bin::Add, native_table, one);
        let slot = self.s.m.bin(c, Bin::Add, first, slot);
        let structure = self.s.heap_handle(c, slot, false, true, (16, 0));
        let flags = k(self, ray_flags);
        let mask_v = match dyn_mask_v {
            Some(v) => {
                let kff = k(self, 0xff);
                self.s.m.bin(c, Bin::And, v, kff)
            }
            None => k(self, u32::from(const_mask)),
        };
        self.s.op(
            c,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[
                q.handle,
                structure,
                flags,
                mask_v,
                ray.origin[0],
                ray.origin[1],
                ray.origin[2],
                fzero,
                ray.direction[0],
                ray.direction[1],
                ray.direction[2],
                ray.extent,
            ],
        );
        self.s.m.terminate(c, Term::Br(proceed_block));
        // The walk goes on: a shorter extent says the title took the
        // candidate it was given last.
        self.cur = continue_block;
        self.native_count(continue_block, 3);
        let committed = self.ray_state(&q, "f32", 200, None);
        let took = self.s.m.cmp(continue_block, pred::OLT, ray.extent, committed);
        self.s
            .m
            .terminate(continue_block, Term::CondBr(took, commit_block, proceed_block));
        self.native_count(commit_block, 4);
        self.s.op(
            commit_block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            182,
            &[q.handle],
        );
        self.s.m.terminate(commit_block, Term::Br(proceed_block));
        let i1t = self.s.t.i1;
        let more = self.s.op(
            proceed_block,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1t,
            180,
            &[q.handle],
        );
        let finish_target = comm_blocks.map_or(done_block, |b| b.1);
        self.s
            .m
            .terminate(proceed_block, Term::CondBr(more, candidate_block, finish_target));
        // A candidate: its instance node, then the root again.
        self.cur = candidate_block;
        let c = candidate_block;
        self.native_count(c, 5);
        let index = self.ray_state(&q, "i32", 201, None);
        let (root, elements) = (self.s.m.load(c, q.root), self.s.m.load(c, q.elements));
        let node = self.s.m.bin(c, Bin::Shl, index, one);
        let node = self.s.m.bin(c, Bin::Add, node, elements);
        let node = self.s.m.bin(c, Bin::Shl, node, k3);
        let instance = self.s.m.bin(c, Bin::Or, node, k6);
        self.s.m.store(c, q.phase, one);
        self.s.m.terminate(c, Term::Br(box_join));
        // No more (or nothing to trace): no child, and no walk under way.
        self.native_count(done_block, 6);
        self.s.m.store(done_block, q.key_low, zero);
        self.s.m.store(done_block, q.phase, zero);
        self.s.m.terminate(done_block, Term::Br(box_join));
        // The bottom level's box: the candidate's triangle node.
        self.cur = bottom_block;
        let c = bottom_block;
        self.native_count(c, 7);
        let (primitive, raw_id) = (self.ray_state(&q, "i32", 204, None), self.ray_state(&q, "i32", 202, None));
        let id = if split_opaque {
            let k7f = k(self, 0x7fffff);
            self.s.m.bin(c, Bin::And, raw_id, k7f)
        } else {
            raw_id
        };
        let node = self.s.m.bin(c, Bin::LShr, primitive, one);
        let node = self.s.m.bin(c, Bin::Add, node, id);
        let node = self.s.m.bin(c, Bin::Shl, node, k3);
        let which = self.s.m.bin(c, Bin::And, primitive, one);
        let leaf = self.s.m.bin(c, Bin::Or, node, which);
        self.s.m.store(c, q.phase, zero);
        self.s.m.terminate(c, Term::Br(box_join));
        let mut comm_phi_vals = None;
        if let Some((_, check_comm_block, comm_cand_block, bottom_comm_block)) = comm_blocks {
            self.cur = check_comm_block;
            let status = self.ray_state(&q, "i32", 184, None);
            let hit_t = self.ray_state(&q, "f32", 200, None);
            let is_tri = self.s.m.cmp(check_comm_block, pred::EQ, status, one);
            let closer = self.s.m.cmp(check_comm_block, pred::OLT, hit_t, ray.extent);
            let has_hit = self.s.m.bin(check_comm_block, Bin::And, is_tri, closer);
            self.s
                .m
                .terminate(check_comm_block, Term::CondBr(has_hit, comm_cand_block, done_block));
            self.cur = comm_cand_block;
            let c = comm_cand_block;
            let index = self.ray_state(&q, "i32", 207, None);
            let elements = self.s.m.load(c, q.elements);
            let node = self.s.m.bin(c, Bin::Shl, index, one);
            let node = self.s.m.bin(c, Bin::Add, node, elements);
            let node = self.s.m.bin(c, Bin::Shl, node, k3);
            let comm_instance = self.s.m.bin(c, Bin::Or, node, k6);
            self.s.m.store(c, q.phase, two);
            self.s.m.terminate(c, Term::Br(box_join));
            self.cur = bottom_comm_block;
            let c = bottom_comm_block;
            let (primitive, raw_id) = (self.ray_state(&q, "i32", 210, None), self.ray_state(&q, "i32", 208, None));
            let k7f = k(self, 0x7fffff);
            let id = self.s.m.bin(c, Bin::And, raw_id, k7f);
            let node = self.s.m.bin(c, Bin::LShr, primitive, one);
            let node = self.s.m.bin(c, Bin::Add, node, id);
            let node = self.s.m.bin(c, Bin::Shl, node, k3);
            let which = self.s.m.bin(c, Bin::And, primitive, one);
            let comm_leaf = self.s.m.bin(c, Bin::Or, node, which);
            self.s.m.store(c, q.phase, three);
            self.s.m.terminate(c, Term::Br(box_join));
            comm_phi_vals = Some((comm_cand_block, comm_instance, bottom_comm_block, comm_leaf));
        }
        let mut boxes = [zero; 4];
        for (n, r) in boxes.iter_mut().enumerate() {
            let phi = self.s.m.phi(box_join, i32t);
            let from = [[instance, root, none, none][n], none, [leaf, none, none, none][n]];
            let mut incoming = vec![(from[0], candidate_block), (from[1], done_block), (from[2], bottom_block)];
            if let Some((comm_cand_block, comm_instance, bottom_comm_block, comm_leaf)) = comm_phi_vals {
                incoming.push(([comm_instance, none, none, none][n], comm_cand_block));
                incoming.push(([comm_leaf, none, none, none][n], bottom_comm_block));
            }
            self.s.m.set_phi(phi, incoming);
            *r = phi;
        }
        self.s.m.terminate(box_join, Term::Br(join));

        // ---- a triangle ----
        let (mine_block, hit_block, triangle_join) = (nb(self), nb(self), nb(self));
        let tri_comm_blocks = use_committed.then(|| (nb(self), nb(self), nb(self)));
        let c = triangle_block;
        self.native_count(c, 8);
        let key = self.s.m.load(c, q.key_low);
        let walking = self.s.m.cmp(c, pred::NE, key, zero);
        if let Some((tri_dispatch_block, mine_comm_block, _)) = tri_comm_blocks {
            self.s
                .m
                .terminate(c, Term::CondBr(walking, tri_dispatch_block, triangle_join));
            let phase = self.s.m.load(tri_dispatch_block, q.phase);
            let is_comm = self.s.m.cmp(tri_dispatch_block, pred::EQ, phase, three);
            self.s
                .m
                .terminate(tri_dispatch_block, Term::CondBr(is_comm, mine_comm_block, mine_block));
        } else {
            self.s
                .m
                .terminate(c, Term::CondBr(walking, mine_block, triangle_join));
        }
        self.cur = mine_block;
        self.native_count(mine_block, 9);
        let primitive = self.ray_state(&q, "i32", 204, None);
        let which = self.s.m.bin(mine_block, Bin::And, primitive, one);
        let mine = self.s.m.cmp(mine_block, pred::EQ, kind, which);
        self.s
            .m
            .terminate(mine_block, Term::CondBr(mine, hit_block, triangle_join));
        self.cur = hit_block;
        let c = hit_block;
        self.native_count(c, 10);
        let t = self.ray_state(&q, "f32", 199, None);
        let (i, j) = (
            self.ray_state(&q, "f32", 193, Some(0)),
            self.ray_state(&q, "f32", 193, Some(1)),
        );
        let mut front = self.ray_state(&q, "i1", 191, None);
        if split_opaque {
            let raw_id = self.ray_state(&q, "i32", 202, None);
            let k80 = k(self, 0x800000);
            let ccw_bits = self.s.m.bin(c, Bin::And, raw_id, k80);
            let ccw = self.s.m.cmp(c, pred::NE, ccw_bits, zero);
            front = self.s.m.bin(c, Bin::Xor, front, ccw);
        }
        let (plus, minus) = (
            self.s.m.f32(1f32.to_bits()),
            self.s.m.f32((-1f32).to_bits()),
        );
        let sign = self.s.m.select(c, front, plus, minus);
        let mut hit = [zero; 4];
        for (n, x) in [t, plus, i, j].into_iter().enumerate() {
            let x = self.s.m.bin(c, Bin::Mul, x, sign);
            hit[n] = self.as_int(x);
        }
        self.s.m.store(c, q.phase, zero);
        self.s.m.terminate(c, Term::Br(triangle_join));
        let mut tri_comm_phi = None;
        if let Some((_, mine_comm_block, hit_comm_block)) = tri_comm_blocks {
            self.cur = mine_comm_block;
            let primitive = self.ray_state(&q, "i32", 210, None);
            let which = self.s.m.bin(mine_comm_block, Bin::And, primitive, one);
            let mine = self.s.m.cmp(mine_comm_block, pred::EQ, kind, which);
            self.s
                .m
                .terminate(mine_comm_block, Term::CondBr(mine, hit_comm_block, triangle_join));
            self.cur = hit_comm_block;
            let c = hit_comm_block;
            let t = self.ray_state(&q, "f32", 200, None);
            let (i, j) = (
                self.ray_state(&q, "f32", 194, Some(0)),
                self.ray_state(&q, "f32", 194, Some(1)),
            );
            let mut front = self.ray_state(&q, "i1", 192, None);
            let raw_id = self.ray_state(&q, "i32", 208, None);
            let k80 = k(self, 0x800000);
            let ccw_bits = self.s.m.bin(c, Bin::And, raw_id, k80);
            let ccw = self.s.m.cmp(c, pred::NE, ccw_bits, zero);
            front = self.s.m.bin(c, Bin::Xor, front, ccw);
            let sign = self.s.m.select(c, front, plus, minus);
            let mut comm_hit = [zero; 4];
            for (n, x) in [t, plus, i, j].into_iter().enumerate() {
                let x = self.s.m.bin(c, Bin::Mul, x, sign);
                comm_hit[n] = self.as_int(x);
            }
            self.s.m.store(c, q.phase, zero);
            self.s.m.store(c, q.key_low, zero);
            self.s.m.terminate(c, Term::Br(triangle_join));
            tri_comm_phi = Some((mine_comm_block, hit_comm_block, comm_hit));
        }
        let mut triangle = [zero; 4];
        for n in 0..4 {
            let phi = self.s.m.phi(triangle_join, i32t);
            let mut incoming = vec![(miss[n], triangle_block), (miss[n], mine_block), (hit[n], hit_block)];
            if let Some((mine_comm_block, hit_comm_block, comm_hit)) = tri_comm_phi {
                incoming.push((miss[n], mine_comm_block));
                incoming.push((comm_hit[n], hit_comm_block));
            }
            self.s.m.set_phi(phi, incoming);
            triangle[n] = phi;
        }
        self.s.m.terminate(triangle_join, Term::Br(join));

        self.cur = join;
        let mut results = Vec::with_capacity(4);
        for n in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![(boxes[n], box_join), (triangle[n], triangle_join), (miss[n], other_block)],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (n, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + n as u8), r, guard);
        }
        Ok(())
    }
}

const RAY_FLAGS: u32 = 0x202;

fn analyze_walk(p: &crate::ir::Program, bvh_offset: usize) -> WalkConfig {
    let fallback = WalkConfig { flags: RAY_FLAGS, mask: WalkMask::Unknown };
    let mut seq: Vec<&Inst> = Vec::new();
    for block in &p.blocks {
        for inst in &block.insts {
            let off = inst.machine.offset;
            if off > bvh_offset && off <= bvh_offset.saturating_add(4096) {
                seq.push(inst);
            }
        }
    }
    seq.sort_unstable_by_key(|i| i.machine.offset);
    seq.dedup_by_key(|i| i.machine.offset);
    if let Some(next_bvh) = seq.iter().position(|i| i.name().starts_with("image_bvh")) {
        seq.truncate(next_bvh);
    }
    if seq.is_empty() {
        return fallback;
    }

    let mut mask = WalkMask::Unknown;
    if let Some(inst_idx) = seq.iter().position(|i| {
        matches!(i.name(), "v_cmpx_eq_u32" | "v_cmpx_eq_i32")
            && matches!(&i.fields, Fields::Valu(v) if v.src.contains(&Operand::Const(134)))
    }) {
        let end = (inst_idx + 12).min(seq.len());
        let mut shl24: Option<(u8, crate::ir::Value)> = None;
        for ins in &seq[inst_idx + 1..end] {
            let name = ins.name();
            if name.starts_with("s_and_saveexec_") {
                break;
            }
            match (name, &ins.fields) {
                ("v_cmp_lt_u32", Fields::Valu(v))
                    if v.src.first() == Some(&Operand::Literal(0x00ff_ffff)) =>
                {
                    mask = WalkMask::Const(0xff);
                    break;
                }
                ("s_lshl_b32", Fields::Sop { dst: Some(Operand::Scalar { code: dst_s, .. }), src, .. })
                    if src.get(1) == Some(&Operand::Const(152)) =>
                {
                    if let Some(Operand::Scalar { code: src_s, .. }) = src.first()
                        && let Some(val) = ins.read(Reg::S(*src_s))
                    {
                        shl24 = Some((*dst_s, val));
                    }
                }
                ("v_and_b32", Fields::Valu(v)) => {
                    if let Some(Operand::Literal(lit)) = v.src.iter().find(|o| matches!(o, Operand::Literal(_)))
                        && *lit != 0
                        && (*lit & 0x00ff_ffff) == 0
                    {
                        mask = WalkMask::Const((*lit >> 24) as u8);
                        break;
                    }
                    if let Some((dst_s, val)) = shl24
                        && v.src.iter().any(|o| matches!(o, Operand::Scalar { code, .. } if *code == dst_s))
                    {
                        mask = WalkMask::Dynamic(val);
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    let Some(bfi_idx) = seq.iter().position(|i| {
        i.name() == "v_bfi_b32"
            && matches!(&i.fields, Fields::Valu(v) if v.src.first() == Some(&Operand::Const(188)))
    }) else {
        return WalkConfig { flags: RAY_FLAGS, mask };
    };
    let state_reg = match &seq[bfi_idx].fields {
        Fields::Valu(v) => v.dst,
        _ => None,
    };

    let pre_start = bfi_idx.saturating_sub(12);
    let Some(ao_rel) = seq[pre_start..bfi_idx].iter().rposition(|i| {
        i.name() == "v_and_or_b32"
            && matches!(&i.fields, Fields::Valu(v) if v.src.get(1) == Some(&Operand::Const(131)))
    }) else {
        return WalkConfig { flags: RAY_FLAGS, mask };
    };
    let ao_idx = pre_start + ao_rel;

    let cull_start = ao_idx.saturating_sub(6);
    let mut cull_flag: Option<u32> = None;
    for ins in seq[cull_start..ao_idx].iter().rev() {
        if ins.name() == "v_mul_i32_i24"
            && let Fields::Valu(v) = &ins.fields
        {
            for op in &v.src {
                match *op {
                    Operand::Const(128) => {
                        cull_flag = Some(0x00);
                        break;
                    }
                    Operand::Const(129) => {
                        cull_flag = Some(0x10);
                        break;
                    }
                    Operand::Const(193) => {
                        cull_flag = Some(0x20);
                        break;
                    }
                    _ => {}
                }
            }
            if cull_flag.is_some() {
                break;
            }
        }
    }

    let raw_opacity: Option<u32> = match &seq[ao_idx].fields {
        Fields::Valu(v) => match v.src.get(2) {
            Some(Operand::Const(136)) => Some(0x02),
            Some(Operand::Const(132)) => Some(0x01),
            Some(op @ Operand::Vector { .. }) => {
                let def_start = ao_idx.saturating_sub(8);
                let direct_instance_flags = seq[def_start..ao_idx]
                    .iter()
                    .rev()
                    .find(|i| matches!(&i.fields, Fields::Valu(val) if val.dst == Some(*op)))
                    .is_some_and(|i| {
                        i.name() == "v_and_b32"
                            && matches!(&i.fields, Fields::Valu(val) if val.sdwa.is_some())
                    });
                direct_instance_flags.then_some(0x00)
            }
            _ => None,
        },
        _ => None,
    };

    let Some(opacity) = raw_opacity else {
        return WalkConfig { flags: RAY_FLAGS | cull_flag.unwrap_or(0), mask };
    };
    if opacity == 0x02 {
        return WalkConfig { flags: RAY_FLAGS | cull_flag.unwrap_or(0), mask };
    }
    let Some(cull) = cull_flag else {
        return WalkConfig { flags: RAY_FLAGS, mask };
    };

    let Some(leaf_rel) = seq[bfi_idx + 1..].iter().position(|i| match (i.name(), &i.fields) {
        ("v_cmpx_gt_u32", Fields::Valu(v)) => v.src.first() == Some(&Operand::Const(132)),
        ("v_cmpx_lt_u32", Fields::Valu(v)) => v.src.get(1) == Some(&Operand::Const(132)),
        ("v_cmpx_le_u32", Fields::Valu(v)) => v.src.get(1) == Some(&Operand::Const(131)),
        _ => false,
    }) else {
        return WalkConfig { flags: RAY_FLAGS | cull, mask };
    };
    let leaf_idx = bfi_idx + 1 + leaf_rel;
    let leaf_end = (leaf_idx + 40).min(seq.len());
    let mut tmin_zero = false;
    let mut cull_opacity_used = false;
    for ins in &seq[leaf_idx + 1..leaf_end] {
        let name = ins.name();
        if name.starts_with("s_and_saveexec_") {
            break;
        }
        match (name, &ins.fields) {
            ("v_cmp_gt_f32", Fields::Valu(v)) if v.src.first() == Some(&Operand::Const(128)) => {
                tmin_zero = true;
            }
            ("v_cmp_lt_f32", Fields::Valu(v)) if v.src.get(1) == Some(&Operand::Const(128)) => {
                tmin_zero = true;
            }
            ("v_bfe_u32", Fields::Valu(v))
                if state_reg.is_some()
                    && v.src.first().copied() == state_reg
                    && v.src.get(1) == Some(&Operand::Const(132))
                    && v.src.get(2) == Some(&Operand::Const(130)) =>
            {
                cull_opacity_used = true;
            }
            _ => {}
        }
    }

    if tmin_zero && !cull_opacity_used {
        WalkConfig { flags: 0x200 | cull | opacity, mask }
    } else {
        WalkConfig { flags: RAY_FLAGS | cull, mask }
    }
}

fn value_dominates_inst(p: &crate::ir::Program, val: crate::ir::Value, target: &Inst) -> bool {
    if p.inputs.iter().any(|&(_, v)| v == val) {
        return true;
    }
    let Some(target_key) = target.writes.first().map(|w| w.1) else {
        return false;
    };
    let mut target_loc = None;
    let mut def_loc = None;
    for (bi, b) in p.blocks.iter().enumerate() {
        if b.phis.iter().any(|phi| phi.value == val) {
            def_loc = Some((bi, None));
        }
        for (ii, ins) in b.insts.iter().enumerate() {
            if ins.writes.iter().any(|&(_, v)| v == val) {
                def_loc = Some((bi, Some(ii)));
            }
            if ins.machine.offset == target.machine.offset
                && ins.writes.first().map(|w| w.1) == Some(target_key)
            {
                target_loc = Some((bi, ii));
            }
        }
    }
    let (Some((def_b, def_i)), Some((tgt_b, tgt_i))) = (def_loc, target_loc) else {
        return false;
    };
    if def_b == tgt_b {
        return def_i.is_none_or(|i| i < tgt_i);
    }
    if def_b == 0 {
        return true;
    }
    let mut seen = vec![false; p.blocks.len()];
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        if b == tgt_b {
            return false;
        }
        for next in p.blocks[b].exit.successors() {
            if next != def_b && !seen[next] {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    true
}

#[cfg(test)]
mod opaque_tests {
    use super::*;
    use crate::ir;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };

    fn decode_program(words: &[u32]) -> ir::Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, false, 64).expect("valid RDNA2")
    }

    fn bvh_inst_words() -> [u32; 5] {
        [0xF19C_9F07, 0x0006_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]
    }

    #[test]
    fn analyze_walk_extracts_opaque_cull_and_const_mask() {
        let mut w = Vec::new();
        w.extend(bvh_inst_words());
        w.extend([
            0x7DA4_7E86,
            0x3668_4CFF, 0xDA00_0000,
            0xBE81_3C01,
            0x1266_6933,
            0x3668_4EF9, 0x0386_0618,
            0x1266_6681,
            0xD771_0033, 0x04D1_0733,
            0x3466_6682,
            0xD54A_0030, 0x04C2_66BC,
            0x7DA8_7684,
            0xD404_0001, 0x0002_6880,
            0xBE82_3C01,
            0xD548_003C, 0x0209_0930,
            0xBF81_0000,
        ]);
        let p = decode_program(&w);
        let cfg = analyze_walk(&p, 0);
        assert_eq!(cfg.flags, 0x210);
        assert_eq!(cfg.mask, WalkMask::Const(0xDA));
    }

    #[test]
    fn analyze_walk_extracts_dynamic_sgpr_mask_and_opaque() {
        let mut w = vec![
            0xBEB4_03FF, 0x0000_0058,
        ];
        let bvh_off = w.len() * 4;
        w.extend(bvh_inst_words());
        w.extend([
            0x7DA4_7E86,
            0x8F03_9834,
            0x3668_5803,
            0xBE81_3C01,
            0x1266_6933,
            0x3668_4EF9, 0x0386_0618,
            0x1266_6681,
            0xD771_0033, 0x04D1_0733,
            0x3466_6682,
            0xD54A_0030, 0x04C2_66BC,
            0x7DA8_7684,
            0xD404_0001, 0x0002_6880,
            0xBE82_3C01,
            0xBF81_0000,
        ]);
        let p = decode_program(&w);
        let cfg = analyze_walk(&p, bvh_off);
        assert_eq!(cfg.flags, 0x210);
        let WalkMask::Dynamic(val) = cfg.mask else {
            panic!("expected dynamic mask, got {:?}", cfg.mask);
        };
        let bvh_inst = p.blocks[0].insts.iter().find(|i| i.machine.offset == bvh_off).unwrap();
        assert!(value_dominates_inst(&p, val, bvh_inst));
    }

    #[test]
    fn analyze_walk_keeps_force_non_opaque_with_const_mask() {
        let mut w = Vec::new();
        w.extend(bvh_inst_words());
        w.extend([
            0x7DA4_6E86,
            0x3656_4AFF, 0x5800_0000,
            0xBE81_3C01,
            0x1254_572A,
            0x1254_5480,
            0xD771_002A, 0x0221_072A,
            0x3454_5482,
            0xD54A_0023, 0x048E_54BC,
            0xBF81_0000,
        ]);
        let p = decode_program(&w);
        let cfg = analyze_walk(&p, 0);
        assert_eq!(cfg.flags, 0x202);
        assert_eq!(cfg.mask, WalkMask::Const(0x58));
    }

    #[test]
    fn analyze_walk_falls_back_when_tmin_nonzero_or_cull_opaque_used() {
        let mut w1 = Vec::new();
        w1.extend(bvh_inst_words());
        w1.extend([
            0x7DA4_7E86,
            0x3668_4CFF, 0xDA00_0000,
            0x1266_6933,
            0x3668_4EF9, 0x0386_0618,
            0x1266_6681,
            0xD771_0033, 0x04D1_0733,
            0x3466_6682,
            0xD54A_0030, 0x04C2_66BC,
            0x7DA8_7684,
            0xBE82_3C01,
            0xBF81_0000,
        ]);
        let cfg1 = analyze_walk(&decode_program(&w1), 0);
        assert_eq!(cfg1.flags, 0x212);

        let mut w2 = Vec::new();
        w2.extend(bvh_inst_words());
        w2.extend([
            0x7DA4_7E86,
            0x3668_4CFF, 0xDA00_0000,
            0x1266_6933,
            0x3668_4EF9, 0x0386_0618,
            0x1266_6681,
            0xD771_0033, 0x04D1_0733,
            0x3466_6682,
            0xD54A_0030, 0x04C2_66BC,
            0x7DA8_7684,
            0xD548_003C, 0x0209_0930,
            0xD404_0001, 0x0002_6880,
            0xBE82_3C01,
            0xBF81_0000,
        ]);
        let cfg2 = analyze_walk(&decode_program(&w2), 0);
        assert_eq!(cfg2.flags, 0x212);
    }

    #[test]
    fn committed_opaque_bvh_native_dxil_validates() {
        let mut w = vec![
            0xBE85_0380,
            0xF408_0202, 0xFA00_0000,
            0xF408_0302, 0xFA00_0020,
            0x3428_0086,
            0xE038_1000, 0x8002_0114,
            0xE038_1010, 0x8002_0514,
            0xE038_1020, 0x8002_0914,
            0xBE96_03FF, 0x0000_00DA,
            0xBE98_0380,
            0xBE99_0B81,
            0xBE9A_03C1,
            0xBE9B_03FF, 0x8900_03FF,
            0x7E60_0280,
            0x7E66_0280,
            0x7E68_0280,
        ];
        w.extend(bvh_inst_words());
        w.extend([
            0xBE94_037E,
            0x7DA4_1A86,
            0x8F03_9816,
            0x3668_1A03,
            0xBE81_3C01,
            0x1266_6933,
            0x3668_1AF9, 0x0386_0618,
            0x1266_6681,
            0xD771_0033, 0x04D1_0733,
            0x3466_6682,
            0xD54A_0030, 0x04C2_66BC,
            0xBEFE_0314,
            0x7DA8_1A84,
            0xD404_0001, 0x0002_6880,
            0xBE82_3C01,
            0xBEFE_0314,
            0x342A_0084,
            0xE078_1000, 0x8003_0D15,
            0xBF81_0000,
        ]);
        let table = |kind, at| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let np = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 56,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        TEST_NATIVE.set(true);
        TEST_NATIVE_OPAQUE.set(Some(true));
        TEST_NATIVE_BASE.set(2);
        let p = ir::build(&np.code, np.wave64, np.vgprs).expect("ir::build");
        let st = crate::structure::structure(&p).expect("structure");
        let res = crate::resource::track(&p, &np.layout, np.stage, Some(&st)).expect("resource::track");
        let io = crate::io::raise(&p, &np).expect("io::raise");
        let lowered = super::super::lower(&super::super::Parts {
            native: &np,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        TEST_NATIVE.set(false);
        TEST_NATIVE_OPAQUE.set(None);
        TEST_NATIVE_BASE.set(0);
        let mut lowered = lowered.expect("committed-opaque bvh_native must lower");
        let v = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        );
        if let Ok(mut v) = v {
            v.validate(&mut lowered.dxil)
                .expect("dxil.dll validation of committed-opaque bvh_native failed");
        }
    }
}
