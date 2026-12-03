//! Upload buffers in the card's own memory on NVIDIA cards without a
//! resizable BAR: NVAPI's `NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM` (driver
//! 465+, Windows 10) puts an upload resource in the 256 MiB BAR the card always
//! has. D3D12's own `D3D12_HEAP_TYPE_GPU_UPLOAD` needs a resizable BAR, which
//! the RTX 2080 SUPER (BAR1 = 256 MiB) does not have.
//!
//! Used by `LEOX_SEND_BAR=1` (`host::send`): the copies of a submission's
//! bytes then read card memory, not the PC's across the bus. Made only while
//! the BAR keeps [`MARGIN`] free besides; otherwise the caller makes an
//! ordinary upload buffer.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Interface, GUID};

/// What the BAR keeps free besides ours (the driver's own use).
const MARGIN: u64 = 48 << 20;

/// Made, refused for room, failed (for the log line).
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[repr(C)]
struct NvResourceParams {
    version: u32,
    flags: u32,
}

type QueryInterface = unsafe extern "C" fn(u32) -> *mut c_void;
type Initialize = unsafe extern "C" fn() -> i32;
type QueryVidmem = unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64) -> i32;
type CreateCommitted = unsafe extern "C" fn(
    *mut c_void,
    *const D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_FLAGS,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const D3D12_CLEAR_VALUE,
    *const NvResourceParams,
    *const GUID,
    *mut *mut c_void,
    *mut bool,
) -> i32;

struct Api {
    query: QueryVidmem,
    create: CreateCommitted,
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: loading NVIDIA's own driver DLL and looking up its
        // documented entry points by their published interface ids.
        let api = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
            let dll = LoadLibraryA(c"nvapi64.dll".as_ptr().cast());
            if dll.is_null() {
                None
            } else {
                GetProcAddress(dll, c"nvapi_QueryInterface".as_ptr().cast()).and_then(|q| {
                    let q: QueryInterface = std::mem::transmute(q);
                    let init = q(0x0150_e828);
                    let query = q(0x2632_2bc3);
                    let create = q(0x027e_98ae);
                    if init.is_null() || query.is_null() || create.is_null() {
                        return None;
                    }
                    let init: Initialize = std::mem::transmute(init);
                    (init() == 0).then(|| Api { query: std::mem::transmute(query), create: std::mem::transmute(create) })
                })
            }
        };
        tracing::info!(found = api.is_some(), "NVAPI CPU-visible card memory (LEOX_SEND_BAR)");
        api
    })
    .as_ref()
}

/// Total and free bytes of the BAR.
pub(crate) fn room(device: &ID3D12Device) -> Option<(u64, u64)> {
    let api = api()?;
    let (mut total, mut free) = (0u64, 0u64);
    // SAFETY: a live device; two out values.
    let status = unsafe { (api.query)(device.as_raw(), &mut total, &mut free) };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!(status, total_mb = total >> 20, free_mb = free >> 20, "NVAPI CPU-visible card memory: room"));
    (status == 0).then_some((total, free))
}

/// A mapped upload buffer of `size` bytes in the BAR, or `None` (no NVAPI,
/// no room, refused): the caller makes an ordinary one.
pub(crate) fn upload_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let api = api()?;
    // (Without an answer on the room the flag is still asked for: it is a
    // hint, and the driver puts the buffer in the PC's memory if it has to.)
    let free = room(device).map_or(u64::MAX, |(_, free)| free);
    if free < size.saturating_add(MARGIN) {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let params = NvResourceParams { version: (std::mem::size_of::<NvResourceParams>() as u32) | (1 << 16), flags: 2 };
    let mut out: *mut c_void = std::ptr::null_mut();
    // SAFETY: the documented wrapper of CreateCommittedResource; every
    // pointer lives across the call; `out` receives an owned ID3D12Resource.
    let status = unsafe {
        (api.create)(
            device.as_raw(),
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            std::ptr::null(),
            &params,
            &ID3D12Resource::IID,
            &mut out,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || out.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(status, size, "NVAPI CPU-visible upload buffer refused"));
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // SAFETY: an owned reference the call handed over.
    let buffer = unsafe { ID3D12Resource::from_raw(out) };
    let mut data = std::ptr::null_mut();
    // SAFETY: an upload buffer of ours, mapped once for its lifetime.
    if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(size, Ordering::Relaxed);
    Some((buffer, data.cast()))
}
