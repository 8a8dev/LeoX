//! Read-back buffers of copies back that have landed, kept for the next copy
//! back of the same shape.
//!
//! The textures copied back are the same few every frame (the water's maps:
//! 17 copies a frame by the open sea), and each copy made a read-back buffer
//! of its own, which the host makes in about half a millisecond: 8.2 ms a
//! frame of the threads that close lists there.
//!
//! A buffer is kept only for a copy with the same footprints in the same
//! places. A fresh buffer is zero where no texel is copied (the rows'
//! padding, the gaps between subresources), and the tiler is handed whole
//! pitched rows: a kept buffer written by copies of other footprints would
//! hold their texels there. Written only by copies of its own shape, it
//! holds what a fresh one does.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Resource};

/// What a read-back buffer holds: its bytes and, for each subresource in
/// it, the offset, format, width, height, depth and row pitch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Shape(u64, Vec<[u64; 6]>);

impl Shape {
    pub(super) fn of<'a>(total: u64, footprints: impl Iterator<Item = &'a D3D12_PLACED_SUBRESOURCE_FOOTPRINT>) -> Self {
        Shape(
            total,
            footprints
                .map(|p| {
                    let f = p.Footprint;
                    [p.Offset, f.Format.0 as u64, u64::from(f.Width), u64::from(f.Height), u64::from(f.Depth), u64::from(f.RowPitch)]
                })
                .collect(),
        )
    }
}

/// The most bytes of buffers kept. A scene's copies back are a few
/// megabytes a frame; what is kept past this (shapes of a scene left
/// behind) is let go together.
const MOST: u64 = 128 << 20;

/// The buffers kept, by shape, and their bytes.
static SPARE: Mutex<Option<(HashMap<Shape, Vec<ID3D12Resource>>, u64)>> = Mutex::new(None);

/// Since the last line: copies back that took a kept buffer.
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// A kept buffer of this shape, if there is one.
pub(super) fn take(shape: &Shape) -> Option<ID3D12Resource> {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let (kept, bytes) = spare.as_mut()?;
    let buffer = kept.get_mut(shape)?.pop()?;
    *bytes -= shape.0;
    TAKEN.fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// The copy that used `buffer` is done with it (its list has run and was
/// reset, or never ran): kept for the next copy of its shape.
pub(super) fn give(shape: Shape, buffer: ID3D12Resource) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let (kept, bytes) = spare.get_or_insert_with(Default::default);
    if *bytes + shape.0 > MOST {
        kept.clear();
        *bytes = 0;
    }
    *bytes += shape.0;
    kept.entry(shape).or_default().push(buffer);
}

/// [`TAKEN`], taken, and the bytes kept now.
pub(super) fn counts() -> (u64, u64) {
    let bytes = SPARE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.1);
    (TAKEN.swap(0, Ordering::Relaxed), bytes)
}

#[cfg(test)]
mod tests {
    use super::Shape;
    use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT};

    fn placed(offset: u64, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, width: u32, pitch: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: width, Depth: 1, RowPitch: pitch },
        }
    }

    /// A shape is its bytes and every footprint's place and extent: two
    /// copies share a buffer only if the card writes the same bytes of it.
    #[test]
    fn a_shape_is_the_bytes_and_every_footprint() {
        let a = [placed(0, DXGI_FORMAT_R32_FLOAT, 256, 1024), placed(262_144, DXGI_FORMAT_R32_FLOAT, 128, 512)];
        let same = Shape::of(327_680, a.iter());
        assert_eq!(same, Shape::of(327_680, a.iter()));
        assert_ne!(same, Shape::of(327_681, a.iter()), "other bytes");
        assert_ne!(same, Shape::of(327_680, a[..1].iter()), "a subresource fewer");
        let moved = [a[0], placed(262_656, DXGI_FORMAT_R32_FLOAT, 128, 512)];
        assert_ne!(same, Shape::of(327_680, moved.iter()), "another place");
        let narrower = [a[0], placed(262_144, DXGI_FORMAT_R32_FLOAT, 100, 512)];
        assert_ne!(same, Shape::of(327_680, narrower.iter()), "fewer texels a row: more padding");
        let other = [a[0], placed(262_144, DXGI_FORMAT_R32G32_FLOAT, 128, 512)];
        assert_ne!(same, Shape::of(327_680, other.iter()), "another format");
    }
}
