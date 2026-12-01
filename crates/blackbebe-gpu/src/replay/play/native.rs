//! `--rt-native <list>:<command>`: PC ray-tracing structures for a replay.
//!
//! In every run the list named is cut before the command named and the
//! queue waited for there (so the title's structure builder has run for
//! this run: it gives a rebuilt structure another root every time); title
//! memory by address is read back as the card then has it; every top-level
//! structure
//! found in it and the bottom levels its instances name are read as
//! geometry ([`crate::rtnative`]) and built with the PC's own ray tracing;
//! a table of the top levels and a view of each PC structure go into the
//! view heaps' slots below the null slot, where shaders translated with
//! `BLACKBEBE_RT_NATIVE=1` look for them (`--shaders`, `--shaders-b`). The
//! wait and the building lie between two lists: a command's own time is
//! not changed by them, the frame's span is.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use blackbebe_shader::emit::{MEMORY_PAGES, MEMORY_READ_ONLY, NATIVE_FIRST, NATIVE_SLOTS};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::super::gpu;
use super::super::wire::slot;
use super::Player;
use crate::rtnative::{self, Memory};

/// Title memory by address as shaders find it: the directory's two dwords a
/// 64 KiB page (the copy's number and the page's byte in it), and each
/// numbered copy's bytes with where its view starts.
struct ByAddress {
    directory: Vec<u8>,
    copies: HashMap<u32, (Vec<u8>, u64)>,
}

impl ByAddress {
    fn entry(&self, page: usize) -> Option<(u32, u64)> {
        let e = self.directory.get(8 * page..8 * page + 8)?;
        let number = u32::from_le_bytes(e[..4].try_into().ok()?) & !MEMORY_READ_ONLY;
        let start = u32::from_le_bytes(e[4..].try_into().ok()?);
        (number != 0).then_some((number, u64::from(start)))
    }
}

impl Memory for ByAddress {
    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        let mut done = 0;
        while done < out.len() {
            let at = va + done as u64;
            let Some((number, start)) = self.entry((at >> 16) as usize) else {
                return false;
            };
            let Some((bytes, first)) = self.copies.get(&number) else {
                return false;
            };
            let within = (at & 0xffff) as usize;
            let n = (0x1_0000 - within).min(out.len() - done);
            let from = (first + start) as usize + within;
            let Some(src) = bytes.get(from..from + n) else {
                return false;
            };
            out[done..done + n].copy_from_slice(src);
            done += n;
        }
        true
    }
}

fn structure_buffer(device: &ID3D12Device, bytes: u64, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &gpu::buffer_desc(bytes.max(65536), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            state,
            None,
            &mut made,
        )?;
    }
    made.context("no buffer")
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

impl Player {
    /// Title memory by address as the card has it now, and the view heap and
    /// the slot its copies' views start at.
    fn title_memory(&mut self, say: &mut dyn FnMut(String)) -> Result<(ByAddress, u32, u32)> {
        let id = self
            .named("title memory by address: directory")
            .context("the capture has no directory of title memory by address")?;
        let directory = self.contents(id)?.context("the directory is not a resource of the replay")?;
        // The card's copies, by their names: `title memory 0x<va>+0x<bytes> by address`.
        let named: HashMap<u32, u64> = self
            .frame
            .resources
            .iter()
            .filter_map(|r| {
                let rest = r.name.strip_prefix("title memory 0x")?.strip_suffix(" by address")?;
                let (va, _) = rest.split_once("+0x")?;
                Some((r.id, u64::from_str_radix(va, 16).ok()?))
            })
            .collect();
        // Their raw unordered access views in the view heaps: (heap, slot) -> (resource, first byte).
        let mut views: BTreeMap<(u32, u32), (u32, u64)> = BTreeMap::new();
        let mut note = |heap: u32, at: u32, s: &super::super::wire::Slot| {
            if s.kind == slot::UAV && named.contains_key(&s.res) {
                let first = u64::from_le_bytes(s.desc[8..16].try_into().unwrap_or_default());
                views.insert((heap, at), (s.res, 4 * first));
            }
        };
        for h in &self.frame.descriptor_heaps {
            for (first, n, s) in &h.runs {
                for k in 0..*n {
                    note(h.id, first + k, s);
                }
            }
        }
        for s in &self.frame.submits {
            for (heap, at, v) in &s.views {
                note(*heap, *at, v);
            }
        }
        let partial = ByAddress {
            directory,
            copies: HashMap::new(),
        };
        // Where the copies' run of slots starts: a copy named by a title
        // page's own address is at `base + the number the directory has for
        // that page`. Every such copy must agree.
        let mut bases: HashMap<(u32, u32), u32> = HashMap::new();
        for (&(heap, at), &(res, _)) in &views {
            let va = named[&res];
            if va >> 16 >= u64::from(MEMORY_PAGES) {
                continue;
            }
            if let Some((number, _)) = partial.entry((va >> 16) as usize)
                && let Some(base) = at.checked_sub(number)
            {
                *bases.entry((heap, base)).or_default() += 1;
            }
        }
        let Some((&(heap, base), &votes)) = bases.iter().max_by_key(|b| *b.1) else {
            bail!("no copy of title memory by address is named by a page of the directory");
        };
        say(format!(
            "title memory by address: {} copies named, {} views of them; the copies' slots start at {base} of view heap {heap} ({votes} copies say so, {} other answers)",
            named.len(),
            views.len(),
            bases.len() - 1
        ));
        let mut copies = HashMap::new();
        let mut bytes_read = 0u64;
        let mut read: HashMap<u32, Vec<u8>> = HashMap::new();
        for (&(h, at), &(res, first)) in &views {
            if h != heap || at <= base {
                continue;
            }
            if !read.contains_key(&res) {
                let bytes = self.contents(res)?.context("a copy is not a resource of the replay")?;
                bytes_read += bytes.len() as u64;
                read.insert(res, bytes);
            }
            copies.insert(at - base, (read[&res].clone(), first));
        }
        say(format!("title memory by address: {} copies read back, {} MB", copies.len(), bytes_read >> 20));
        let m = ByAddress {
            directory: partial.directory,
            copies,
        };
        Ok((m, heap, base))
    }

    /// See the module: called with the queue idle, at the cut.
    pub(super) fn native_structures(&mut self, step: usize, say: &mut dyn FnMut(String)) -> Result<()> {
        // (The run before's: nothing of it runs any more.)
        self.native.clear();
        self.native_card = None;
        let began = Instant::now();
        let (m, memory_heap, memory_base) = self.title_memory(say)?;
        // Every structure header in it, at 256 bytes (structures' alignment).
        let mut tops = Vec::new();
        let (mut pages, mut bottoms_seen) = (0u32, 0u32);
        let mut said = 0;
        for page in 0..MEMORY_PAGES as usize {
            if m.entry(page).is_none() {
                continue;
            }
            pages += 1;
            for off in (0..0x1_0000u64).step_by(256) {
                let va = (page as u64) << 16 | off;
                let Some(h) = rtnative::header(&m, va) else {
                    // A header of this version the checks turn down: said, a few times.
                    let mut raw = [0u8; 64];
                    if said < 24 && m.read(va, &mut raw) {
                        let w: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap_or_default())).collect();
                        if w[0] & 0xffff == rtnative::VERSION && w[0] >> 16 & 0x7e00 == 0 && w[1] > 1 && w[1] < 1 << 26 && w[13] != 0 && w[13] % 64 == 0 && w[13] < 1 << 30 {
                            said += 1;
                            say(format!("  not taken as a header at {va:#x}: {w:x?}"));
                        }
                    }
                    continue;
                };
                if !h.is_top() {
                    bottoms_seen += 1;
                    continue;
                }
                match rtnative::top(&m, va) {
                    Ok(t) if t.instances.iter().any(|i| i.bottom != 0 && rtnative::header(&m, i.bottom).is_some_and(|b| !b.is_top())) => tops.push(t),
                    Ok(t) => {
                        say(format!("  a top level at {va:#x} with {} instance nodes, none naming a bottom level that is there: left out", t.instances.len()));
                        let hex = |at: u64, n: usize| -> String {
                            let mut raw = vec![0u8; 4 * n];
                            if !m.read(at, &mut raw) {
                                return "not there".into();
                            }
                            raw.chunks_exact(4).map(|c| format!("{:x}", u32::from_le_bytes(c.try_into().unwrap_or_default()))).collect::<Vec<_>>().join(" ")
                        };
                        say(format!("    its header: {}", hex(va, 16)));
                        for (n, i) in t.instances.iter().enumerate().take(2) {
                            say(format!("    instance node {n}: {}", hex(va + 64 * u64::from(t.first) + 128 * n as u64, 32)));
                            let mut node = [0u8; 64];
                            if m.read(va + 64 * u64::from(t.first) + 128 * n as u64 + 48, &mut node[..16]) {
                                let w = |k: usize| u32::from_le_bytes(node[4 * k..4 * k + 4].try_into().unwrap_or_default());
                                let base = u64::from(w(3)) << 8;
                                say(format!("    its bottom level at {base:#x} (decoder: {:#x}): {}", i.bottom, hex(base, 16)));
                                let root = w(2) & 0x3fff_ffff;
                                say(format!("    its root node {root:#x} at {:#x}: {}", base + u64::from(root >> 3) * 64, hex(base + u64::from(root >> 3) * 64, 32)));
                            }
                        }
                    }
                    Err(e) => say(format!("  a top level's header at {va:#x}: {e}")),
                }
            }
        }
        say(format!(
            "structures in {pages} pages of title memory ({:.1} s): {} top levels, {bottoms_seen} bottom-level headers",
            began.elapsed().as_secs_f64(),
            tops.len()
        ));
        tops.sort_by_key(|t| std::cmp::Reverse(t.instances.len()));
        tops.truncate(NATIVE_SLOTS as usize - 1);
        if tops.is_empty() {
            bail!("no top-level structure found in title memory by address");
        }
        // The bottom levels their instances name.
        let mut bottoms: BTreeMap<u64, Option<rtnative::Bottom>> = BTreeMap::new();
        let mut refused: HashMap<String, u32> = HashMap::new();
        for t in &tops {
            for i in t.instances.iter().filter(|i| i.bottom != 0) {
                bottoms.entry(i.bottom).or_insert_with(|| match rtnative::bottom(&m, i.bottom) {
                    Ok(b) if b.triangles > 0 => Some(b),
                    Ok(_) => {
                        *refused.entry("no triangle".into()).or_default() += 1;
                        None
                    }
                    Err(e) => {
                        *refused.entry(e).or_default() += 1;
                        None
                    }
                });
            }
        }
        // For looking into: every instance node of every top level, with its
        // bottom level's header as it is in memory.
        {
            use std::fmt::Write as _;
            let mut text = String::new();
            for (k, t) in tops.iter().enumerate() {
                let _ = writeln!(text, "top {k} at {:#x} root {:#x} first {} instances {}", t.va, t.root, t.first, t.instances.len());
                for (n, i) in t.instances.iter().enumerate() {
                    let mut node = [0u8; 128];
                    let there = m.read(t.va + 64 * u64::from(t.first) + 128 * n as u64, &mut node);
                    let w = |k: usize| u32::from_le_bytes(node[4 * k..4 * k + 4].try_into().unwrap_or_default());
                    let mut head = [0u8; 64];
                    let header_there = i.bottom != 0 && m.read(i.bottom, &mut head);
                    let h: Vec<String> = head.chunks_exact(4).map(|c| format!("{:x}", u32::from_le_bytes(c.try_into().unwrap_or_default()))).collect();
                    let state = match bottoms.get(&i.bottom) {
                        Some(Some(b)) => format!("read {} triangles first {}", b.triangles, b.first),
                        Some(None) => "not read".into(),
                        None => "none".into(),
                    };
                    let _ = writeln!(
                        text,
                        "{k} {n} node_there {there} idmask {:x} contrib {:x} rootflags {:x} blas256 {:x} index {} parent {:x} comp {:x} | bottom {:#x} header_there {header_there} [{}] | {state}",
                        w(12), w(13), w(14), w(15), w(28), w(29), w(30), i.bottom, h.join(" ")
                    );
                }
            }
            let _ = std::fs::write(self.folder.join("native-structures.txt"), text);
        }
        drop(m);
        let built: Vec<&rtnative::Bottom> = bottoms.values().flatten().collect();
        let triangles: u64 = built.iter().map(|b| u64::from(b.triangles)).sum();
        let places: u64 = built.iter().map(|b| b.vertices.len() as u64 / 9).sum();
        say(format!(
            "bottom levels: {} named, {} read ({triangles} triangles in {places} places), not read: {refused:?}",
            bottoms.len(),
            built.len()
        ));
        for t in &tops {
            let with = t.instances.iter().filter(|i| bottoms.get(&i.bottom).is_some_and(Option::is_some)).count();
            say(format!(
                "  top level at {:#x}: root key {:#x}, {} instance nodes from node {}, {with} with a bottom level read",
                t.va,
                t.key,
                t.instances.len(),
                t.first
            ));
        }

        // `BLACKBEBE_REPLAY_RT_CARD=1`: made as the game makes them, by the card
        // passes of `crate::rt` reading the title's structures where they are
        // (the addresses found above stand in for what the title's builder
        // tells the game).
        if std::env::var("BLACKBEBE_REPLAY_RT_CARD").is_ok_and(|v| v.trim() == "1") {
            use crate::rt::{Bound, Item, Native, TOPS};
            let mut items: Vec<Item> = built.iter().map(|b| Item::Bottom { va: b.va, triangles: b.vertices.len() as u32 / 18, update: false }).collect();
            items.extend(tops.iter().map(|t| Item::Top { va: t.va, instances: t.instances.len() as u32 }));
            let mut native = Native::new(&self.device).map_err(|e| anyhow::anyhow!(e))?;
            let directory = self
                .named("title memory by address: directory")
                .and_then(|id| self.objects.get(&id))
                .map(|o| o.va)
                .context("the directory is not a resource of the replay")?;
            let (versions, _) = self.descriptors.get(&memory_heap).context("the view heap of the copies")?;
            let version = &versions[self.version_of.get(step).copied().unwrap_or(0).min(versions.len() - 1)];
            // SAFETY: plain queries.
            let step_size = unsafe { self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
            let bound = Bound { directory, copies: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: version.gpu + u64::from(memory_base) * u64::from(step_size) } };
            let heap = version.heap.clone();
            let began = Instant::now();
            let mut out = None;
            self.worker.run(|list| {
                let Ok(list) = list.cast::<ID3D12GraphicsCommandList4>() else { return };
                // SAFETY: an open list; a heap of ours.
                unsafe { list.SetDescriptorHeaps(&[Some(heap)]) };
                out = Some(native.record(&list, &bound, &items));
            })?;
            let out = out.context("the list has no ray tracing")?;
            say(format!(
                "PC structures made by the card passes: {:?}; {:.1} ms recorded, run and waited for; turned down: {:?}",
                native.stats,
                began.elapsed().as_secs_f64() * 1e3,
                out.refused.iter().take(8).collect::<Vec<_>>()
            ));
            let first = memory_base + NATIVE_FIRST;
            let mut written = 0;
            for h in &self.frame.descriptor_heaps {
                if h.id != memory_heap || h.count < first + NATIVE_SLOTS {
                    continue;
                }
                let Some((versions, _)) = self.descriptors.get(&h.id) else { continue };
                // SAFETY: slots inside heaps of ours; nothing is running.
                unsafe {
                    for v in versions {
                        let start = v.heap.GetCPUDescriptorHandleForHeapStart();
                        let slot_at = |k: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + (first + k) as usize * step_size as usize };
                        self.device.CreateUnorderedAccessView(
                            native.table(),
                            None,
                            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
                                },
                            }),
                            slot_at(0),
                        );
                        for entry in 0..TOPS {
                            self.device.CreateShaderResourceView(
                                None,
                                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                                    Format: DXGI_FORMAT_UNKNOWN,
                                    ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                        RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: native.top_at(entry) },
                                    },
                                }),
                                slot_at(1 + entry as u32),
                            );
                        }
                        written += 1;
                    }
                }
            }
            say(format!("the card's table and {TOPS} structure views written at slots {first}.. of {written} view heap versions"));
            self.native_card = Some(native);
            return Ok(());
        }

        // ---- the PC's structures ----
        let device: ID3D12Device5 = self.device.cast().context("the device has no ray tracing")?;
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a feature query into our structure.
        unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), std::mem::size_of_val(&o5) as u32)? };
        if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            bail!("the device's ray tracing tier is {}: no ray queries", o5.RaytracingTier.0);
        }
        // All vertices in one upload buffer.
        let vertex_bytes: u64 = built.iter().map(|b| 4 * b.vertices.len() as u64).sum();
        let (vertices, data) = gpu::buffer(&self.device, D3D12_HEAP_TYPE_UPLOAD, vertex_bytes.max(256), D3D12_RESOURCE_FLAG_NONE)?;
        let fast_trace = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        let mut geometries = Vec::with_capacity(built.len());
        let mut at_byte = 0u64;
        for b in &built {
            // SAFETY: inside the upload buffer just made and mapped.
            unsafe {
                std::ptr::copy_nonoverlapping(b.vertices.as_ptr().cast::<u8>(), data.add(at_byte as usize), 4 * b.vertices.len());
            }
            geometries.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: b.vertices.len() as u32 / 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            // SAFETY: our buffer.
                            StartAddress: unsafe { vertices.GetGPUVirtualAddress() } + at_byte,
                            StrideInBytes: 12,
                        },
                    },
                },
            });
            at_byte += 4 * b.vertices.len() as u64;
        }
        let inputs_of = |k: usize| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: fast_trace,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geometries[k],
            },
        };
        // Sizes: every structure in one buffer, every build its own scratch.
        let align = |x: u64| x.max(256).next_multiple_of(256);
        let mut sizes = Vec::with_capacity(built.len() + tops.len());
        for k in 0..built.len() {
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: inputs whose geometry is in `geometries`.
            unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs_of(k), &mut pre) };
            sizes.push((align(pre.ResultDataMaxSizeInBytes), align(pre.ScratchDataSizeInBytes)));
        }
        let top_inputs = |n: u32, descs: u64| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: fast_trace,
            NumDescs: n,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs },
        };
        for t in &tops {
            let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: a size query; the instances' address is not read.
            unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs(t.instances.len() as u32, 0), &mut pre) };
            sizes.push((align(pre.ResultDataMaxSizeInBytes), align(pre.ScratchDataSizeInBytes)));
        }
        let (all, all_scratch): (u64, u64) = sizes.iter().fold((0, 0), |a, s| (a.0 + s.0, a.1 + s.1));
        let storage = structure_buffer(&self.device, all, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let scratch = structure_buffer(&self.device, all_scratch, D3D12_RESOURCE_STATE_COMMON)?;
        // SAFETY: our buffers.
        let (storage_va, scratch_va) = unsafe { (storage.GetGPUVirtualAddress(), scratch.GetGPUVirtualAddress()) };
        let mut places_of = Vec::with_capacity(sizes.len());
        let (mut a, mut s) = (0u64, 0u64);
        for &(size, scratch) in &sizes {
            places_of.push((storage_va + a, scratch_va + s));
            a += size;
            s += scratch;
        }
        let bottom_at: HashMap<u64, u64> = built.iter().enumerate().map(|(k, b)| (b.va, places_of[k].0)).collect();
        let first_of: HashMap<u64, u32> = built.iter().map(|b| (b.va, b.first)).collect();
        // The instances: PC instance k is the title's instance node k.
        let instance_bytes: u64 = tops.iter().map(|t| 64 * t.instances.len() as u64).sum();
        let (instances, data) = gpu::buffer(&self.device, D3D12_HEAP_TYPE_UPLOAD, instance_bytes.max(256), D3D12_RESOURCE_FLAG_NONE)?;
        let mut instance_at = Vec::with_capacity(tops.len());
        let mut at_byte = 0u64;
        for t in &tops {
            // SAFETY: our buffer.
            instance_at.push(unsafe { instances.GetGPUVirtualAddress() } + at_byte);
            for i in &t.instances {
                let pc = bottom_at.get(&i.bottom).copied().unwrap_or(0);
                let id = first_of.get(&i.bottom).copied().unwrap_or(0);
                let mut words = [0u32; 16];
                for (k, x) in i.to_world.iter().enumerate() {
                    words[k] = x.to_bits();
                }
                words[12] = id & 0xff_ffff | 0xff << 24;
                (words[14], words[15]) = (pc as u32, (pc >> 32) as u32);
                // SAFETY: inside the upload buffer just made and mapped.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data.add(at_byte as usize), 64) };
                at_byte += 64;
            }
        }
        let build_began = Instant::now();
        let n_bottoms = built.len();
        self.worker.run(|list| {
            let Ok(list) = list.cast::<ID3D12GraphicsCommandList4>() else { return };
            // SAFETY: an open list; the descriptions live through the calls.
            unsafe {
                for k in 0..n_bottoms {
                    list.BuildRaytracingAccelerationStructure(
                        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: places_of[k].0,
                            Inputs: inputs_of(k),
                            SourceAccelerationStructureData: 0,
                            ScratchAccelerationStructureData: places_of[k].1,
                        },
                        None,
                    );
                }
                list.ResourceBarrier(&[uav_barrier()]);
                for (k, t) in tops.iter().enumerate() {
                    list.BuildRaytracingAccelerationStructure(
                        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: places_of[n_bottoms + k].0,
                            Inputs: top_inputs(t.instances.len() as u32, instance_at[k]),
                            SourceAccelerationStructureData: 0,
                            ScratchAccelerationStructureData: places_of[n_bottoms + k].1,
                        },
                        None,
                    );
                }
                list.ResourceBarrier(&[uav_barrier()]);
            }
        })?;
        say(format!(
            "PC structures: {} bottom levels and {} top levels built in {:.1} ms (recorded, run and waited for); {} MB of structures, {} MB of scratch, {} MB of vertices, {} KB of instances",
            n_bottoms,
            tops.len(),
            build_began.elapsed().as_secs_f64() * 1e3,
            all >> 20,
            all_scratch >> 20,
            vertex_bytes >> 20,
            instance_bytes >> 10
        ));

        // ---- the table and the views, in every version of every view heap ----
        let words = rtnative::table(&tops.iter().collect::<Vec<_>>());
        let (filled, data) = gpu::buffer(&self.device, D3D12_HEAP_TYPE_UPLOAD, 4 * words.len() as u64, D3D12_RESOURCE_FLAG_NONE)?;
        // SAFETY: the upload buffer just made and mapped.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, 4 * words.len()) };
        // (Shaders read the table through an unordered access view, as in the
        // game, where a card pass writes it.)
        let (table, _) = gpu::buffer(&self.device, D3D12_HEAP_TYPE_DEFAULT, 4 * words.len() as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
        let bytes = 4 * words.len() as u64;
        self.worker.run(|list| {
            // SAFETY: an open list; our buffers.
            unsafe { list.CopyBufferRegion(&table, 0, &filled, 0, bytes) };
        })?;
        // The last slots of the run the copies' views are in.
        let base = memory_base + NATIVE_FIRST;
        let mut written = 0;
        for h in &self.frame.descriptor_heaps {
            if h.id != memory_heap || h.count < base + NATIVE_SLOTS {
                continue;
            }
            let Some((versions, _)) = self.descriptors.get(&h.id) else { continue };
            // SAFETY: slots inside heaps of ours; nothing is running.
            unsafe {
                let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                for v in versions {
                    let start = v.heap.GetCPUDescriptorHandleForHeapStart();
                    let slot_at = |k: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + (base + k) as usize * step,
                    };
                    self.device.CreateUnorderedAccessView(
                        &table,
                        None,
                        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    FirstElement: 0,
                                    NumElements: words.len() as u32,
                                    StructureByteStride: 0,
                                    CounterOffsetInBytes: 0,
                                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                },
                            },
                        }),
                        slot_at(0),
                    );
                    for k in 0..NATIVE_SLOTS - 1 {
                        // An entry the table does not have: the null structure (every ray misses).
                        let location = places_of.get(n_bottoms + k as usize).map_or(0, |p| p.0);
                        self.device.CreateShaderResourceView(
                            None,
                            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_UNKNOWN,
                                ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: location },
                                },
                            }),
                            slot_at(1 + k),
                        );
                    }
                    written += 1;
                }
            }
        }
        say(format!("the table and {} structure views written at slots {base}.. of {written} view heap versions", NATIVE_SLOTS - 1));
        if written == 0 {
            bail!("view heap {memory_heap} does not reach slot {base}");
        }
        self.native.extend([vertices, storage, scratch, instances, table, filled]);
        Ok(())
    }
}
