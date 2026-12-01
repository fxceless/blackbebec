//! By hand, on the card (no title): what a host list costs. The layer keeps
//! a host list for every list of the title's (1,406 alive in probe3 of
//! 2026-11-30), each with a command allocator and list of its own and a
//! prelude with another allocator and list (`Host::make_list`); the
//! diagnostics build counted the process's private bytes growing by
//! 4,258 MB while they were made, beside whatever other threads allocated
//! at the time.
//!
//! Microsoft ("Recommendations for the management and use of command
//! allocators and command lists"): command allocators "can grow but don't
//! shrink". NVIDIA ("Advanced API Performance: Command Buffers"): "Command
//! Allocator Reset will not free up associated memory. Those allocations can
//! be freed with destroy/create". AMD (RDNA performance guide): "Command
//! allocators grow in line with the largest command buffer allocated from
//! them".
//!
//! What this asks the driver: the bytes of one allocator and list when made;
//! what recording adds; what a reset gives back; what destroying gives back.
//!
//! `cargo test --release -p blackbebe-gpu --lib list_probe -- --ignored --nocapture`

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

fn card() -> Option<(ID3D12Device, IDXGIAdapter3)> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        Some((device?, adapter))
    }
}

/// (private bytes, working set, the card's own memory in use, the PC's
/// memory shared with it in use), KiB.
fn memory(adapter: &IDXGIAdapter3) -> [u64; 4] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: our own process and sized out structures.
    unsafe {
        K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb);
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local);
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared);
    }
    [counters.PagefileUsage as u64 >> 10, counters.WorkingSetSize as u64 >> 10, local.CurrentUsage >> 10, shared.CurrentUsage >> 10]
}

fn say(what: &str, before: [u64; 4], after: [u64; 4], each: u64) {
    let d = |i: usize| after[i] as i64 - before[i] as i64;
    println!(
        "{what}: private bytes {:+} KiB ({:+} KiB each), working set {:+} KiB ({:+} KiB each), the card's memory {:+} KiB, shared with the card {:+} KiB",
        d(0),
        d(0) / each as i64,
        d(1),
        d(1) / each as i64,
        d(2),
        d(3)
    );
}

#[test]
#[ignore = "by hand, on the card"]
fn what_a_host_list_costs() {
    let Some((device, adapter)) = card() else {
        println!("no card");
        return;
    };
    const N: usize = 512;
    type Pair = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);
    let pair = || -> Pair {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");
            (allocator, list)
        }
    };
    // (Something of each kind first: what the first of its kind brings with it is not a list's.)
    let first = pair();
    // SAFETY: an open list of ours.
    unsafe { first.1.Close().expect("close") };
    let start = memory(&adapter);
    // As `Host::make_list`: a list left open, and a prelude closed.
    let lists: Vec<(Pair, Pair)> = (0..N)
        .map(|_| {
            let (open, prelude) = (pair(), pair());
            // SAFETY: an open list of ours.
            unsafe { prelude.1.Close().expect("close") };
            (open, prelude)
        })
        .collect();
    let made = memory(&adapter);
    say(&format!("{N} host lists made (each two allocators and two lists)"), start, made, N as u64);
    // Recording: what a list of a heavy frame holds. Each of the first 64
    // gets 20,000 small commands (scissors and viewports: state a draw sets).
    let viewport = D3D12_VIEWPORT { Width: 64.0, Height: 64.0, MaxDepth: 1.0, ..Default::default() };
    let rect = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 64, bottom: 64 };
    for ((_, list), _) in lists.iter().take(64) {
        for _ in 0..10_000 {
            // SAFETY: an open list of ours.
            unsafe {
                list.RSSetViewports(&[viewport]);
                list.RSSetScissorRects(&[rect]);
            }
        }
    }
    let recorded = memory(&adapter);
    say("20,000 commands recorded into each of 64 of them", made, recorded, 64);
    // Closed, run and reset, as a list is after its submission.
    // SAFETY: our own queue, lists and fence; the wait covers every list.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("queue");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        for ((_, list), _) in &lists {
            list.Close().expect("close");
        }
        let run: Vec<Option<ID3D12CommandList>> = lists.iter().take(64).map(|((_, list), _)| Some(list.cast().expect("list"))).collect();
        queue.ExecuteCommandLists(&run);
        queue.Signal(&fence, 1).expect("signal");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, event).expect("wait");
        windows::Win32::System::Threading::WaitForSingleObject(event, 30_000);
        let ran = memory(&adapter);
        say("those 64 run", recorded, ran, 64);
        for ((allocator, list), _) in &lists {
            allocator.Reset().expect("reset");
            list.Reset(allocator, None).expect("reset");
        }
        let reset = memory(&adapter);
        say("every allocator and list reset", ran, reset, N as u64);
    }
    let before = memory(&adapter);
    drop(lists);
    let gone = memory(&adapter);
    say(&format!("all {N} destroyed"), before, gone, N as u64);
    say("from the start to the end", start, gone, N as u64);
}
