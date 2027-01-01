//! Zero-bloat, data-oriented PDF engine for Linux x86-64 and macOS (ARM64/x86-64).

#![deny(unsafe_op_in_unsafe_fn)]

pub mod arena;
pub mod display_list;
pub mod error;
pub mod font;
pub mod inflate;
pub mod jbig2;
pub mod jpeg;
#[cfg(target_os = "macos")]
pub mod macos;
pub mod mmap;
pub mod pdf;
pub mod rasterizer;
pub mod search;
pub mod simd_asm;
pub mod simd_lexer;
pub mod spsc;
pub mod sys;
pub mod viewer;
#[cfg(target_os = "linux")]
pub mod wayland;
pub mod window;
#[cfg(target_os = "linux")]
pub mod x11;

pub use error::PdfError;

/// Zero-copy slice reference pointing directly into an `mmap`-backed PDF buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Span {
    pub offset: u32,
    pub len: u32,
}

const _: () = assert!(core::mem::size_of::<Span>() == 8);

impl Span {
    /// Creates a new `Span` from an explicit offset and length.
    #[inline]
    pub const fn new(offset: u32, len: u32) -> Self {
        Self { offset, len }
    }

    /// Converts a `[start, end)` byte range into a `Span`, returning `None` if invalid or out of `u32` bounds.
    #[inline]
    pub fn from_range(start: usize, end: usize) -> Option<Self> {
        if end < start {
            return None;
        }
        let offset = u32::try_from(start).ok()?;
        let len = u32::try_from(end - start).ok()?;
        offset.checked_add(len)?;
        Some(Self { offset, len })
    }

    /// Returns the subslice of `buf` referenced by this span, or `None` if out of bounds.
    #[inline]
    pub fn as_bytes(self, buf: &[u8]) -> Option<&[u8]> {
        let start = self.offset as usize;
        let end = start.checked_add(self.len as usize)?;
        buf.get(start..end)
    }

    /// Returns `true` when the span covers zero bytes.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}
