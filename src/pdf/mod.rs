//! Core PDF object reference, packed XRef entry, trailer, and XRef table types.

pub mod content;
pub mod crypto;
pub mod function;
pub mod object;
pub mod page;
pub mod xref;

use core::fmt;

use crate::mmap::MmapFile;
use crate::{PdfError, Span};

/// Indirect PDF object identifier (`obj_num generation R`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjRef {
    pub num: u32,
    pub generation: u16,
}

/// Classification of an entry in the PDF cross-reference table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjKind {
    Free,
    InUse,
    Compressed,
}

const PAYLOAD_BITS: u32 = 46;
const PAYLOAD_MASK: u64 = (1u64 << PAYLOAD_BITS) - 1;
const TAG_SHIFT: u32 = 46;
const TAG_MASK: u64 = 0b11;
const GEN_SHIFT: u32 = 48;

const TAG_UNSET: u64 = 0b00;
const TAG_IN_USE: u64 = 0b01;
const TAG_COMPRESSED: u64 = 0b10;
const TAG_FREE: u64 = 0b11;

/// Compact 8-byte cross-reference entry packed into a single `u64`.
///
/// Bit layout:
/// - Bits `0..46`: 46-bit payload (byte offset, object stream number, or next free object number)
/// - Bits `46..48`: 2-bit tag (`00` Unset, `01` InUse, `10` Compressed, `11` Free)
/// - Bits `48..64`: 16-bit generation number (or index inside object stream when `Compressed`)
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct ObjEntry(u64);

const _: () = assert!(core::mem::size_of::<ObjEntry>() == 8);

impl ObjEntry {
    /// Sentinel value indicating no revision has populated this slot yet.
    pub const UNSET: Self = Self(0);

    /// Maximum byte offset representable in the 46-bit payload (64 TiB - 1).
    pub const MAX_OFFSET: u64 = PAYLOAD_MASK;

    /// Constructs an in-use entry pointing to `offset` with generation `generation`.
    #[inline]
    pub fn in_use(offset: u64, generation: u16) -> Result<Self, PdfError> {
        if offset > Self::MAX_OFFSET {
            return Err(PdfError::InvalidXrefOffset);
        }
        Ok(Self(
            ((generation as u64) << GEN_SHIFT) | (TAG_IN_USE << TAG_SHIFT) | offset,
        ))
    }

    /// Constructs a compressed object entry inside object stream `obj_stm_num` at `index`.
    #[inline]
    pub const fn compressed(obj_stm_num: u32, index: u16) -> Self {
        Self(((index as u64) << GEN_SHIFT) | (TAG_COMPRESSED << TAG_SHIFT) | (obj_stm_num as u64))
    }

    /// Constructs an explicitly free entry with `next_free` object number and `generation`.
    #[inline]
    pub const fn free(next_free: u64, generation: u16) -> Self {
        Self(
            ((generation as u64) << GEN_SHIFT)
                | (TAG_FREE << TAG_SHIFT)
                | (next_free & PAYLOAD_MASK),
        )
    }

    #[inline]
    const fn tag(self) -> u64 {
        (self.0 >> TAG_SHIFT) & TAG_MASK
    }

    /// Returns `true` if this slot has not yet been written by any XRef section.
    #[inline]
    pub const fn is_unset(self) -> bool {
        self.tag() == TAG_UNSET
    }

    /// Returns the coarse object kind (`Unset` slots report as `ObjKind::Free`).
    #[inline]
    pub const fn kind(self) -> ObjKind {
        match self.tag() {
            TAG_IN_USE => ObjKind::InUse,
            TAG_COMPRESSED => ObjKind::Compressed,
            _ => ObjKind::Free,
        }
    }

    /// Returns `true` if the object is an uncompressed top-level in-use object.
    #[inline]
    pub const fn is_in_use(self) -> bool {
        self.tag() == TAG_IN_USE
    }

    /// Returns `true` if the object is stored inside a Type 2 object stream.
    #[inline]
    pub const fn is_compressed(self) -> bool {
        self.tag() == TAG_COMPRESSED
    }

    /// Returns `true` if the object is free (either explicitly marked free or unset).
    #[inline]
    pub const fn is_free(self) -> bool {
        matches!(self.tag(), TAG_UNSET | TAG_FREE)
    }

    /// Returns the byte offset if this is an `InUse` entry.
    #[inline]
    pub const fn offset(self) -> Option<u64> {
        if self.tag() == TAG_IN_USE {
            Some(self.0 & PAYLOAD_MASK)
        } else {
            None
        }
    }

    /// Returns the generation number (`0` for `Compressed` entries; use `raw_gen_or_index()` for the raw upper 16 bits).
    #[inline]
    pub const fn generation(self) -> u16 {
        if self.tag() == TAG_COMPRESSED {
            0
        } else {
            (self.0 >> GEN_SHIFT) as u16
        }
    }

    /// Returns the raw upper 16 bits (generation for `InUse`/`Free`, stream index for `Compressed`).
    #[inline]
    pub const fn raw_gen_or_index(self) -> u16 {
        (self.0 >> GEN_SHIFT) as u16
    }

    /// Returns `(obj_stm_num, index_in_stream)` if this is a `Compressed` entry.
    #[inline]
    pub const fn compressed_location(self) -> Option<(u32, u16)> {
        if self.tag() == TAG_COMPRESSED {
            Some(((self.0 & PAYLOAD_MASK) as u32, (self.0 >> GEN_SHIFT) as u16))
        } else {
            None
        }
    }
}

impl fmt::Debug for ObjEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.tag() {
            TAG_UNSET => f.write_str("Unset"),
            TAG_IN_USE => f
                .debug_struct("InUse")
                .field("offset", &(self.0 & PAYLOAD_MASK))
                .field("generation", &((self.0 >> GEN_SHIFT) as u16))
                .finish(),
            TAG_COMPRESSED => f
                .debug_struct("Compressed")
                .field("obj_stm", &((self.0 & PAYLOAD_MASK) as u32))
                .field("index", &((self.0 >> GEN_SHIFT) as u16))
                .finish(),
            _ => f
                .debug_struct("Free")
                .field("next_free", &(self.0 & PAYLOAD_MASK))
                .field("generation", &((self.0 >> GEN_SHIFT) as u16))
                .finish(),
        }
    }
}

/// Metadata extracted from the primary PDF trailer dictionary or XRef stream dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TrailerInfo {
    pub size: u32,
    pub root: Option<ObjRef>,
    pub info: Option<ObjRef>,
    pub encrypt: Option<ObjRef>,
    pub id: Option<[Span; 2]>,
    pub prev: Option<u64>,
    pub xref_stm: Option<u64>,
}

/// Parsed PDF cross-reference table spanning all incremental revisions.
#[derive(Debug)]
pub struct XRefTable {
    pub version: (u8, u8),
    pub entries: Vec<ObjEntry>,
    pub trailer: TrailerInfo,
    pub sections_parsed: u32,
}

impl XRefTable {
    /// Parses PDF header, `startxref`, and the full XRef `/Prev` chain from an in-memory buffer.
    #[inline(never)]
    pub fn parse(data: &[u8]) -> Result<Self, PdfError> {
        xref::parse_xref(data)
    }

    /// Parses the cross-reference table from a memory-mapped PDF file, advising random access after parsing.
    #[inline(never)]
    pub fn parse_mmap(file: &MmapFile) -> Result<Self, PdfError> {
        let table = xref::parse_xref(file.as_bytes())?;
        let _ = file.advise_random();
        Ok(table)
    }

    /// Looks up the entry for `obj_num`, if within table bounds.
    #[inline]
    pub fn get(&self, obj_num: u32) -> Option<ObjEntry> {
        self.entries.get(obj_num as usize).copied()
    }

    /// Returns the total number of slots in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has zero slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Counts entries currently marked `InUse`.
    pub fn in_use_count(&self) -> usize {
        self.entries.iter().filter(|e| e.is_in_use()).count()
    }

    /// Counts entries currently marked `Compressed`.
    pub fn compressed_count(&self) -> usize {
        self.entries.iter().filter(|e| e.is_compressed()).count()
    }
}
