//! Platform-level data formats, shared by every console title.
//!
//! Each module is pure (bytes in, bytes out, no I/O): [`texture`] (the
//! GPU's tiled texture layouts and copies to and from linear rows). Planned:
//! BlockPack textures, audio codecs (XMA2, Opus), and the zlib streams used by
//! hardware decompression.

pub mod blockpack;
pub mod texture;
pub mod xma;
