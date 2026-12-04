//!
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use blackbebe_gpu::object::Object;
use blackbebe_loader::{ImportResolver, Provenance, Resolution};
use blackbebe_pe::ImportSymbol;

pub const BUILDER_DLL: &str = concat!("x", "boxbvhbuilder.dll");
const BUILDER_CLASS: &str = concat!("X", "boxBvhBuilder@");

const METHODS: [&str; 3] = [
    "BuildRaytracingAccelerationStructureBatched2X",
    "RehydrateRaytracingAccelerationStructureBatched2X",
    "CopyRaytracingAccelerationStructure",
];
static ORIGINALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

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
            (&Resolution::Found { address, provenance: Provenance::Title }, ImportSymbol::Name { name, .. }) => {
                let ours = if blackbebe_gpu::bvh_builder::on() {
                    interpose_native(name)
                } else {
                    interpose_fallback(name, address)
                };
                match ours {
                    Some(ours) => Resolution::Found { address: ours, provenance: Provenance::Hle },
                    None => found,
                }
            }
            _ => found,
        }
    }
}

fn interpose_native(decorated: &str) -> Option<usize> {
    if decorated.strip_prefix("??0").is_some_and(|r| r.starts_with(BUILDER_CLASS)) {
        tracing::info!(decorated, "structure builder: native PC ctor (BLACKBEBE_NATIVE_BVH_BUILDER=1)");
        return Some(native_ctor as *const () as usize);
    }
    if decorated.strip_prefix("??1").is_some_and(|r| r.starts_with(BUILDER_CLASS)) {
        tracing::info!(decorated, "structure builder: native PC dtor (BLACKBEBE_NATIVE_BVH_BUILDER=1)");
        return Some(native_dtor as *const () as usize);
    }
    let method = decorated.strip_prefix('?')?.split('@').next()?;
    let addr = match method {
        "Set64BitMortonCodes" => native_set_morton as *const () as usize,
        "GetRaytracingAccelerationStructurePrebuildInfo" => native_prebuild_info as *const () as usize,
        "BuildRaytracingAccelerationStructureBatched2X" => native_batched as *const () as usize,
        "RehydrateRaytracingAccelerationStructureBatched2X" => native_rehydrate as *const () as usize,
        "CopyRaytracingAccelerationStructure" => native_copy as *const () as usize,
        _ => return None,
    };
    tracing::info!(method, "structure builder: replaced with native PC BVH builder (BLACKBEBE_NATIVE_BVH_BUILDER=1)");
    Some(addr)
}

fn interpose_fallback(decorated: &str, original: usize) -> Option<usize> {
    let method = decorated.strip_prefix('?')?.split('@').next()?;
    let i = METHODS.iter().position(|m| *m == method)?;
    ORIGINALS[i].store(original, Relaxed);
    tracing::info!(method, "structure builder: the title's own, then the PC's structures beside it");
    Some([batched as *const () as usize, rehydrate as *const () as usize, copy as *const () as usize][i])
}


extern "system" fn native_ctor(this: *mut u8, _device: usize, _flag: u8) -> *mut u8 {
    if !this.is_null() {
        unsafe { std::ptr::write_bytes(this, 0, 24) };
    }
    this
}

extern "system" fn native_dtor(_this: *mut u8) {}

extern "system" fn native_set_morton(_this: *mut u8, _enable: u8) {}

extern "system" fn native_prebuild_info(_this: usize, inputs: *const u8, extra: *const u8, out: *mut u8) {
    blackbebe_gpu::bvh_builder::prebuild_info(inputs, extra, out);
}

extern "system" fn native_batched(_this: usize, list: *const Object, n: u32, descs: *const u8) {
    blackbebe_gpu::bvh_builder::batched(list, n, descs);
}

extern "system" fn native_rehydrate(_this: usize, list: *const Object, n: u32, descs: *const u8, more: *const u64) -> i32 {
    blackbebe_gpu::bvh_builder::rehydrated(list, n, descs, more)
}

extern "system" fn native_copy(_this: usize, list: *const Object, to: u64, from: u64, mode: u32) {
    blackbebe_gpu::bvh_builder::copied(list, to, from, mode);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_interpose_matches_all_seven_imports() {
        let imports = [
            format!("??0{BUILDER_CLASS}@QEAA@PEAUID3D12Device11@@_N@Z"),
            format!("??1{BUILDER_CLASS}@QEAA@XZ"),
            format!("?Set64BitMortonCodes@{BUILDER_CLASS}@QEAAX_N@Z"),
            format!("?GetRaytracingAccelerationStructurePrebuildInfo@{BUILDER_CLASS}@QEAAX"),
            format!("?BuildRaytracingAccelerationStructureBatched2X@{BUILDER_CLASS}@QEAAX"),
            format!("?RehydrateRaytracingAccelerationStructureBatched2X@{BUILDER_CLASS}@QEAAJ"),
            format!("?CopyRaytracingAccelerationStructure@{BUILDER_CLASS}@QEAAX"),
        ];
        for sym in imports {
            assert!(interpose_native(&sym).is_some(), "missing native interpose for {sym}");
        }
        let mut dummy = [0xAAu8; 24];
        assert_eq!(native_ctor(dummy.as_mut_ptr(), 0, 1), dummy.as_mut_ptr());
        assert_eq!(dummy, [0u8; 24]);
    }
}
