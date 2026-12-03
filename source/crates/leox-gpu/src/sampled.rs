//! Stand-in for LeoX's on-screen sampling marks (`crate::sampled`, a410fd0fd and later),
//! which need the shader translator to mark the slots shaders sample. Without them slot eviction
//! treats every slot picked by index as sampled (conservative): it takes only textures shown by
//! title slots a draw makes again by itself and no draw's table showed lately.

/// Whether a shader marked title slot `index` since frame `cutoff`: unknown here.
pub(crate) fn sampled_since(_index: u32, _cutoff: u64) -> Option<bool> {
    None
}

/// Whether eviction may trust the marks (`LEOX_SAMPLED_EVICT`): never, without them.
pub(crate) fn evict_on() -> bool {
    false
}

/// A slot picked by index was evicted: nothing to note without the marks.
pub(crate) fn evicted(_heap: usize, _index: u32) {}

/// Of slot eviction's last pass: textures it may not take as a slot shaders pick by index shows
/// them, of them those no shader marked within the idle time, and their bytes (none known here).
pub(crate) static COLD: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
