//! The title's ray-tracing structures read as geometry, for PC structures
//! built of them (`BLACKBEBE_RT_NATIVE`, `blackbebe_shader::emit`'s native node
//! test).
//!
//! The title's structures are in the console's node format, in title memory
//! by address ([`crate::memory`]): a header of 64 bytes, instance nodes of
//! 128, triangle nodes of 64, as the title's structures have them. A translated
//! walk keeps reading the title's own instance and triangle nodes; what the
//! PC replaces is the search for them. So the PC structure is made to name
//! the title's nodes by number:
//!
//! - a PC top level has one instance for each instance node of the title's,
//!   in the nodes' order (PC instance `k` is node `first + 2k`, an instance
//!   node being two 64-byte nodes), every mask bit set, no flags (the walk
//!   tests the title's mask and flags itself);
//! - a PC bottom level has two triangles for each triangle node, in the
//!   nodes' order (PC primitive `2n + t` is triangle `t` of node `n`; one a
//!   node does not have is left out with a NaN), its vertices in the order
//!   that makes the PC's barycentrics the title's;
//! - a PC instance's id is the number of its bottom level's first triangle
//!   node, and its transform takes the bottom level's stored space (which
//!   the title's instance node maps the world into) back to the world.
//!
//! Nothing here touches the card: [`top`] and [`bottom`] read bytes through
//! [`Memory`] and give plain numbers.

use blackbebe_shader::bvh;

/// Title memory by address, as far as the caller has it.
pub trait Memory {
    /// Fills `out` with the bytes at `va`; false if any of them is missing.
    fn read(&self, va: u64, out: &mut [u8]) -> bool;
}

/// A structure's first 64 bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Header {
    pub flags: u32,
    /// The whole structure in 64-byte nodes.
    pub nodes: u32,
    /// Instance nodes (top level) or triangle nodes (bottom level).
    pub elements: u32,
    pub bounds: [f32; 6],
    pub root: u32,
    /// Byte offset of the first element.
    pub first: u32,
}

/// The format's version this reads.
pub const VERSION: u32 = 6;
const BOTTOM_LEVEL: u32 = 0x8000_0000;
/// Compressed (either way) or still packed as shipped: no nodes to read yet.
const NOT_READABLE: u32 = 0x0001_0000 | 0x0008_0000 | 0x0100_0000;
/// In an instance node's root pointer dword: no rotation to apply, and the
/// bits that are not the pointer.
const IDENTITY_ROTATION: u32 = 0x8000_0000;
const ROOT_FLAGS: u32 = 0xC000_0000;
/// In a triangle node's dword 12: the node holds a second triangle.
const QUAD: u32 = 0x80;
/// In a triangle node's dword 13: the node is not in use.
const IGNORED: u32 = 0xffff_ffff;

impl Header {
    pub fn is_top(&self) -> bool {
        self.flags & BOTTOM_LEVEL == 0
    }
}

fn dwords<const N: usize>(m: &dyn Memory, va: u64) -> Option<[u32; N]> {
    let mut bytes = vec![0u8; 4 * N];
    m.read(va, &mut bytes).then(|| {
        std::array::from_fn(|k| u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap_or_default()))
    })
}

/// The header at `va` if the bytes there are one of this version whose
/// numbers hang together (a scan of memory finds structures with this).
pub fn header(m: &dyn Memory, va: u64) -> Option<Header> {
    let w: [u32; 16] = dwords(m, va)?;
    let h = Header {
        flags: w[0],
        nodes: w[1],
        elements: w[3],
        bounds: std::array::from_fn(|k| f32::from_bits(w[4 + k])),
        root: w[12],
        first: w[13],
    };
    // (The size in dword 1 is not a bound for the offsets: a structure with
    // 128-byte box nodes has its root past it. Measured on the title's.)
    let kind = h.root & 7;
    let sane = w[0] & 0xffff == VERSION
        && w[0] & !(BOTTOM_LEVEL | 0x01ff_ffff) == 0
        && h.nodes > 1
        && h.nodes < 1 << 26
        && h.elements >= 1
        && h.elements < 1 << 24
        && h.first >= 64
        && h.first % 64 == 0
        && h.first < 1 << 30
        && (h.root as i32) > 0
        && h.root >> 3 >= 1
        && h.bounds.iter().all(|x| x.is_finite())
        && (0..3).all(|k| h.bounds[k] <= h.bounds[k + 3])
        && if h.is_top() { kind >= 4 } else { kind <= 5 };
    sane.then_some(h)
}

/// A top-level structure as the PC builds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Top {
    pub va: u64,
    /// The root node's title address with the root's kind in its low bits:
    /// what the native node test looks a walk's first node up by.
    pub key: u64,
    /// The root's node pointer.
    pub root: u32,
    /// The first instance node, in 64-byte nodes from the structure's start.
    pub first: u32,
    pub instances: Vec<Instance>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    /// The bottom level's stored space to the world, 3x4 by rows.
    pub to_world: [f32; 12],
    /// The bottom level's title address; 0: the node names none (the PC
    /// instance is left without a structure, which never hits).
    pub bottom: u64,
}

/// The inverse of `x -> rows * x + offset` as a 3x4 by rows; `None` when the
/// rows do not invert.
fn inverse(rows: [[f64; 3]; 3], offset: [f64; 3]) -> Option<[f32; 12]> {
    let [a, b, c] = rows;
    let cof = [
        [b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1]],
        [b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2]],
        [b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]],
    ];
    let det = a[0] * cof[0][0] + a[1] * cof[1][0] + a[2] * cof[2][0];
    if !(det.is_finite() && det != 0.0) {
        return None;
    }
    let mut out = [0f32; 12];
    for r in 0..3 {
        let row = cof[r].map(|x| x / det);
        let t = -(row[0] * offset[0] + row[1] * offset[1] + row[2] * offset[2]);
        for k in 0..3 {
            out[4 * r + k] = row[k] as f32;
        }
        out[4 * r + 3] = t as f32;
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}

/// The top-level structure at `va`.
pub fn top(m: &dyn Memory, va: u64) -> Result<Top, String> {
    let h = header(m, va).ok_or("no header of a structure")?;
    if !h.is_top() {
        return Err("a bottom-level structure".into());
    }
    if h.flags & NOT_READABLE != 0 {
        return Err(format!("flags {:#x}: not unpacked", h.flags));
    }
    let mut bytes = vec![0u8; h.elements as usize * 128];
    if !m.read(va + u64::from(h.first), &mut bytes) {
        return Err("instance nodes not all there".into());
    }
    let mut instances = Vec::with_capacity(h.elements as usize);
    for node in bytes.chunks_exact(128) {
        let w = |k: usize| u32::from_le_bytes(node[4 * k..4 * k + 4].try_into().unwrap_or_default());
        let f = |k: usize| f64::from(f32::from_bits(w(k)));
        let (packed, bottom) = (w(14), u64::from(w(15)) << 8);
        // World to stored space: an offset in dwords 16-18, then the rows.
        let offset = [f(16), f(17), f(18)];
        let rows = if packed & IDENTITY_ROTATION != 0 {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            [[f(19), f(20), f(21)], [f(22), f(23), f(24)], [f(25), f(26), f(27)]]
        };
        let rootless = packed & !ROOT_FLAGS == !ROOT_FLAGS;
        let to_world = inverse(rows, offset);
        instances.push(match to_world {
            Some(to_world) if bottom != 0 && !rootless => Instance { to_world, bottom },
            _ => Instance {
                to_world: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                bottom: 0,
            },
        });
    }
    Ok(Top {
        va,
        key: (va + u64::from(h.root >> 3) * 64) | u64::from(h.root & 7),
        root: h.root,
        first: h.first / 64,
        instances,
    })
}

/// A bottom-level structure as the PC builds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Bottom {
    pub va: u64,
    /// The first triangle node, in 64-byte nodes from the structure's start
    /// (the PC instances' id).
    pub first: u32,
    /// Two triangles a node, nine floats a triangle; a triangle left out
    /// begins with a NaN.
    pub vertices: Vec<f32>,
    /// Triangles not left out.
    pub triangles: u32,
}

/// The bottom-level structure at `va`.
pub fn bottom(m: &dyn Memory, va: u64) -> Result<Bottom, String> {
    let h = header(m, va).ok_or("no header of a structure")?;
    if h.is_top() {
        return Err("a top-level structure".into());
    }
    if h.flags & NOT_READABLE != 0 {
        return Err(format!("flags {:#x}: not unpacked", h.flags));
    }
    if h.first / 64 >= 1 << 24 {
        return Err("triangle nodes past what an instance id holds".into());
    }
    let mut bytes = vec![0u8; h.elements as usize * 64];
    if !m.read(va + u64::from(h.first), &mut bytes) {
        return Err("triangle nodes not all there".into());
    }
    let mut vertices = Vec::with_capacity(h.elements as usize * 18);
    let mut triangles = 0;
    for node in bytes.chunks_exact(64) {
        let mut words = [0u32; 28];
        for (k, w) in words.iter_mut().take(16).enumerate() {
            *w = u32::from_le_bytes(node[4 * k..4 * k + 4].try_into().unwrap_or_default());
        }
        let used = words[13] != IGNORED;
        for t in 0..2u32 {
            let there = used && (t == 0 || words[12] & QUAD != 0);
            let p = bvh::triangle_vertices(&words, t);
            let whole = p.iter().flatten().all(|x| x.is_finite());
            if there && whole {
                vertices.extend(p.iter().flatten());
                triangles += 1;
            } else {
                vertices.extend([f32::NAN; 9]);
            }
        }
    }
    Ok(Bottom {
        va,
        first: h.first / 64,
        vertices,
        triangles,
    })
}

/// The table the native node test reads
/// (`blackbebe_shader::emit::NATIVE_TABLE_ENTRIES`): entry `n` for `tops[n]`,
/// whose PC structure's view is in the slot after the table's plus `n`.
pub fn table(tops: &[&Top]) -> Vec<u32> {
    let mut words = vec![0u32; 4 + 4 * 15];
    words[0] = tops.len() as u32;
    for (n, t) in tops.iter().take(15).enumerate() {
        words[4 + 4 * n..8 + 4 * n].copy_from_slice(&[t.key as u32, (t.key >> 32) as u32, t.root, t.first]);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Bytes(u64, Vec<u8>);

    impl Memory for Bytes {
        fn read(&self, va: u64, out: &mut [u8]) -> bool {
            let Some(at) = va.checked_sub(self.0) else { return false };
            let Some(from) = self.1.get(at as usize..at as usize + out.len()) else {
                return false;
            };
            out.copy_from_slice(from);
            true
        }
    }

    fn put(bytes: &mut [u8], at: usize, words: &[u32]) {
        for (k, w) in words.iter().enumerate() {
            bytes[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn f(x: f32) -> u32 {
        x.to_bits()
    }

    #[test]
    fn a_top_level_gives_an_instance_a_node_with_the_transform_turned_round() {
        const VA: u64 = 0x7_0000_0100;
        let mut bytes = vec![0u8; 64 * 16];
        // Header: 16 nodes, 2 instance nodes from byte 256, root at node 1 (a 32-bit box).
        let mut h = [0u32; 16];
        (h[0], h[1], h[3], h[12], h[13]) = (VERSION, 16, 2, 1 << 3 | 5, 256);
        put(&mut bytes, 0, &h);
        // Instance 0: stored = world + (1, 2, 3), no rotation; bottom level at 0x9_0000_0000.
        let mut n = [0u32; 32];
        (n[14], n[15]) = (IDENTITY_ROTATION | 0x45, 0x0900_0000);
        (n[16], n[17], n[18]) = (f(1.0), f(2.0), f(3.0));
        put(&mut bytes, 256, &n);
        // Instance 1: stored = 2 * world rotated (x -> y, y -> -x) + (0, 0, 4).
        let mut n = [0u32; 32];
        (n[14], n[15]) = (0x45, 0x0900_0001);
        n[18] = f(4.0);
        (n[19], n[20], n[21]) = (f(0.0), f(-2.0), f(0.0));
        (n[22], n[23], n[24]) = (f(2.0), f(0.0), f(0.0));
        (n[25], n[26], n[27]) = (f(0.0), f(0.0), f(2.0));
        put(&mut bytes, 384, &n);
        let m = Bytes(VA, bytes);
        let t = top(&m, VA).expect("a top level");
        assert_eq!((t.root, t.first, t.key), (0xd, 4, (VA + 64) | 5));
        assert_eq!(t.instances.len(), 2);
        assert_eq!(t.instances[0].bottom, 0x9_0000_0000);
        assert_eq!(
            t.instances[0].to_world,
            [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0, 1.0, -3.0]
        );
        assert_eq!(t.instances[1].bottom, 0x9_0000_0100);
        // world = inverse(rows) * (stored - offset): x = sy / 2, y = -sx / 2, z = (sz - 4) / 2.
        assert_eq!(
            t.instances[1].to_world,
            [0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -2.0]
        );
        assert_eq!(table(&[&t])[..8], [1, 0, 0, 0, (VA + 64) as u32 | 5, 7, 0xd, 4]);
        // Not one: a header whose first element is not on a node.
        let mut bad = m.1.clone();
        put(&mut bad, 52, &[250]);
        assert!(header(&Bytes(VA, bad), VA).is_none());
    }

    #[test]
    fn a_bottom_level_gives_two_triangles_a_node_in_the_title_s_vertex_order() {
        const VA: u64 = 0x9_0000_0000;
        let mut bytes = vec![0u8; 64 * 8];
        let mut h = [0u32; 16];
        (h[0], h[1], h[3], h[12], h[13]) = (VERSION | BOTTOM_LEVEL, 8, 3, 1 << 3 | 4, 128);
        put(&mut bytes, 0, &h);
        let v = |x: f32| [f(x), f(x + 0.5), f(x + 0.25)];
        // Node 0: a pair. Byte 60: triangle 0's I weighs its vertex 1 and J
        // its vertex 2 (0b1001); triangle 1's I its vertex 2, J its vertex 0 (0b0010).
        let mut n = [0u32; 16];
        for (k, x) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
            n[3 * k..3 * k + 3].copy_from_slice(&v(x));
        }
        (n[12], n[13], n[14], n[15]) = (QUAD | 1, 7, 8, 0b0010 << 8 | 0b1001);
        put(&mut bytes, 128, &n);
        // Node 1: one triangle. Node 2: not in use.
        (n[12], n[13]) = (1, 9);
        put(&mut bytes, 192, &n);
        n[13] = IGNORED;
        put(&mut bytes, 256, &n);
        let b = bottom(&Bytes(VA, bytes), VA).expect("a bottom level");
        assert_eq!((b.first, b.triangles, b.vertices.len()), (2, 3, 54));
        let x = |t: usize| -> [f32; 3] { std::array::from_fn(|k| b.vertices[9 * t + 3 * k]) };
        // Triangle 0 is the node's vertices 0, 1, 2 as they are.
        assert_eq!(x(0), [1.0, 2.0, 3.0]);
        // Triangle 1 is the node's vertices 1, 3, 2; I weighs its vertex 2
        // (the node's 2), J its vertex 0 (the node's 1), so the first is the node's 3.
        assert_eq!(x(1), [4.0, 3.0, 2.0]);
        assert_eq!(x(2), [1.0, 2.0, 3.0]);
        assert!(x(3)[0].is_nan() && x(4)[0].is_nan() && x(5)[0].is_nan());
    }
}
