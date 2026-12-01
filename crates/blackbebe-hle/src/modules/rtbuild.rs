//! The title's the title's structure-builder DLL: three of its methods are called as the
//! title called them, and then tell the host what was built, for the PC's
//! ray-tracing structures made beside the title's (`blackbebe_gpu::rt`,
//! `BLACKBEBE_RT_NATIVE=1`). Without the switch nothing is wrapped.
//!
//! The title imports the methods by their decorated names; a wrapper is
//! bound in place of the DLL's own export and keeps that export's address
//! (the pattern of `fidelityfx::Interpose`). x64: `this` in rcx, then the
//! method's arguments, read off the export table's names: the batched build
//! (list, count, 80-byte descriptions), the batched unpacking (list, count,
//! 48-byte descriptions, a pointer) and the copy (list, to, from, mode).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use blackbebe_gpu::object::Object;
use blackbebe_loader::{ImportResolver, Provenance, Resolution};
use blackbebe_pe::ImportSymbol;

pub const BUILDER_DLL: &str = concat!("x", "boxbvhbuilder.dll");

/// The method names: the text between the leading `?` and the first `@` of
/// the decorated export name.
const METHODS: [&str; 3] = [
    "BuildRaytracingAccelerationStructureBatched2X",
    "RehydrateRaytracingAccelerationStructureBatched2X",
    "CopyRaytracingAccelerationStructure",
];
/// The DLL's own address of each (0 until bound).
static ORIGINALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// Binds the title's imports of the methods to the wrappers here, keeping
/// what `inner` binds them to (the title's own DLL) for the wrappers to
/// call; binds everything else as `inner` does.
pub struct Interpose<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Interpose<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !dll.eq_ignore_ascii_case(BUILDER_DLL) || !blackbebe_gpu::rt::on() {
            return found;
        }
        match (&found, symbol) {
            // Only an export of the title's own DLL: there must be an original to call.
            (&Resolution::Found { address, provenance: Provenance::Title }, ImportSymbol::Name { name, .. }) => match interpose(name, address) {
                Some(ours) => Resolution::Found { address: ours, provenance: Provenance::Hle },
                None => found,
            },
            _ => found,
        }
    }
}

fn interpose(decorated: &str, original: usize) -> Option<usize> {
    let method = decorated.strip_prefix('?')?.split('@').next()?;
    let i = METHODS.iter().position(|m| *m == method)?;
    ORIGINALS[i].store(original, Relaxed);
    tracing::info!(method, "structure builder: the title's own, then the PC's structures beside it");
    Some([batched as *const () as usize, rehydrate as *const () as usize, copy as *const () as usize][i])
}

type Batched = unsafe extern "system" fn(usize, *const Object, u32, *const u8);
type Rehydrate = unsafe extern "system" fn(usize, *const Object, u32, *const u8, *const u64) -> i32;
type Copy = unsafe extern "system" fn(usize, *const Object, u64, u64, u32);

extern "system" fn batched(this: usize, list: *const Object, n: u32, descs: *const u8) {
    // SAFETY: the DLL's own method (stored before this wrapper was bound), with the title's arguments.
    unsafe { std::mem::transmute::<usize, Batched>(ORIGINALS[0].load(Relaxed))(this, list, n, descs) };
    // After it: the title's builds are recorded on the list, ours follow them.
    blackbebe_gpu::rt::batched(list, n, descs);
}

extern "system" fn rehydrate(this: usize, list: *const Object, n: u32, descs: *const u8, more: *const u64) -> i32 {
    // SAFETY: as above; its result goes back to the title as it came.
    let r = unsafe { std::mem::transmute::<usize, Rehydrate>(ORIGINALS[1].load(Relaxed))(this, list, n, descs, more) };
    if r >= 0 {
        blackbebe_gpu::rt::rehydrated(list, n, descs);
    }
    r
}

extern "system" fn copy(this: usize, list: *const Object, to: u64, from: u64, mode: u32) {
    // SAFETY: as above.
    unsafe { std::mem::transmute::<usize, Copy>(ORIGINALS[2].load(Relaxed))(this, list, to, from, mode) };
    blackbebe_gpu::rt::copied(list, to, from, mode);
}
