//! Zero-dependency RFC 1950 (Zlib) + RFC 1951 (Deflate) decompressor and PDF stream filters.

use crate::PdfError;

const MAX_BITS: usize = 15;
const MAX_LITLEN_SYMS: usize = 288;
const MAX_DIST_SYMS: usize = 32;
const MAX_SYMS: usize = MAX_LITLEN_SYMS;

const FAST_BITS: usize = 12;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: usize = FAST_SIZE - 1;
const ENTRY_SYM_BITS: u32 = 9;
const ENTRY_SYM_MASK: u16 = (1 << ENTRY_SYM_BITS) - 1;

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Parameters from a PDF `/DecodeParms` dictionary for stream predictor decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredictorParams {
    pub predictor: u16,
    pub columns: usize,
    pub colors: usize,
    pub bits_per_component: usize,
}

impl Default for PredictorParams {
    #[inline]
    fn default() -> Self {
        Self {
            predictor: 1,
            columns: 1,
            colors: 1,
            bits_per_component: 8,
        }
    }
}

/// Parameters from a PDF `/DecodeParms` dictionary for `/CCITTFaxDecode` streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CcittParams {
    pub k: i32,
    pub end_of_line: bool,
    pub encoded_byte_align: bool,
    pub columns: usize,
    pub rows: usize,
    pub end_of_block: bool,
    pub black_is_1: bool,
}

impl Default for CcittParams {
    #[inline]
    fn default() -> Self {
        Self {
            k: 0,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 1728,
            rows: 0,
            end_of_block: true,
            black_is_1: false,
        }
    }
}

/// Parameters from a PDF `/DecodeParms` dictionary for `/LZWDecode` streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzwParams {
    pub early_change: u8,
    pub predictor: Option<PredictorParams>,
}

impl Default for LzwParams {
    #[inline]
    fn default() -> Self {
        Self {
            early_change: 1,
            predictor: None,
        }
    }
}

/// Supported PDF stream compression and encoding filters (ISO 32000-1 §7.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamFilter {
    FlateDecode,
    LzwDecode,
    AsciiHexDecode,
    Ascii85Decode,
    RunLengthDecode,
    CcittFaxDecode,
    DctDecode,
    Jbig2Decode,
}

/// Optional decode parameters associated with a [`StreamFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterDecodeParms {
    None,
    Predictor(PredictorParams),
    Lzw(LzwParams),
    Ccitt(CcittParams),
}

/// LSB-first bit reader over a byte slice for RFC 1951 streams.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u8) -> Result<(), PdfError> {
        while self.bits < n {
            if self.pos >= self.data.len() {
                return Err(PdfError::UnexpectedEof);
            }
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        Ok(())
    }

    /// Refills `self.buf` branchlessly with 64-bit little-endian loads, preserving `self.bits <= 63`.
    #[inline]
    fn refill_fast(&mut self) {
        if self.data.len() - self.pos >= 8 {
            // SAFETY: `self.data.len() - self.pos >= 8` guarantees 8 readable bytes starting at
            // `self.data.as_ptr().add(self.pos)`. `read_unaligned` handles arbitrary alignment.
            let word = unsafe {
                let ptr = self.data.as_ptr().add(self.pos);
                u64::from_le(ptr.cast::<u64>().read_unaligned())
            };
            self.buf |= word << self.bits;
            let consumed = ((63 - self.bits) >> 3) as usize;
            self.pos += consumed;
            self.bits += (consumed as u8) * 8;
        } else {
            // Keep `self.bits <= 63` strictly so `63 - self.bits` and `<< self.bits` never overflow.
            while self.bits < 56 && self.pos < self.data.len() {
                self.buf |= (self.data[self.pos] as u64) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline]
    fn read_bits_scalar(&mut self, n: u8) -> Result<u32, PdfError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let mask = (1u64 << n) - 1;
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, PdfError> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill_fast();
            if self.bits < n {
                return Err(PdfError::UnexpectedEof);
            }
        }
        let mask = (1u64 << n) - 1;
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let discard = self.bits & 7;
        self.buf >>= discard;
        self.bits -= discard;
        let buffered_bytes = (self.bits >> 3) as usize;
        self.pos -= buffered_bytes;
        self.buf = 0;
        self.bits = 0;
    }

    #[inline]
    fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8], PdfError> {
        let end = self.pos.checked_add(len).ok_or(PdfError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(PdfError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn remaining_slice(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

/// Stack-allocated canonical Huffman decoder with a 12-bit primary lookup table.
///
/// Table entry packing in `u16`:
/// - bits `0..9`: symbol (`0..=287`, mask `0x01FF`)
/// - bits `9..13`: code length (`1..=12`, shift `9`)
/// - `0`: slow path (`13..=15` bits) or invalid code
struct HuffTree {
    fast: [u16; FAST_SIZE],
    counts: [u16; MAX_BITS + 1],
    symbols: [u16; MAX_SYMS],
    empty: bool,
}

impl HuffTree {
    #[inline(never)]
    fn from_lengths_impl(lengths: &[u8], build_fast: bool) -> Result<Self, PdfError> {
        debug_assert!(lengths.len() <= MAX_SYMS);

        let mut tree = Self {
            fast: [0; FAST_SIZE],
            counts: [0; MAX_BITS + 1],
            symbols: [0; MAX_SYMS],
            empty: false,
        };

        let mut total_nonzero = 0usize;
        for &len in lengths {
            let l = len as usize;
            if l > MAX_BITS {
                return Err(PdfError::InflateError("huffman code length exceeds 15"));
            }
            if l > 0 {
                tree.counts[l] += 1;
                total_nonzero += 1;
            }
        }

        if total_nonzero == 0 {
            tree.empty = true;
            return Ok(tree);
        }

        // Verify the tree is not over-subscribed (under-subscribed allowed for single-code trees).
        let mut left = 1i32;
        for &count in tree.counts.iter().take(MAX_BITS + 1).skip(1) {
            left <<= 1;
            left -= count as i32;
            if left < 0 {
                return Err(PdfError::InflateError("oversubscribed huffman tree"));
            }
        }

        let mut offs = [0u16; MAX_BITS + 1];
        let mut next_code = [0u16; MAX_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=MAX_BITS {
            offs[bits] = offs[bits - 1] + tree.counts[bits - 1];
            code = (code + tree.counts[bits - 1] as u32) << 1;
            next_code[bits] = code as u16;
        }

        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l == 0 {
                continue;
            }
            let pos = offs[l] as usize;
            offs[l] += 1;
            tree.symbols[pos] = sym as u16;

            let canonical = next_code[l];
            next_code[l] = next_code[l].wrapping_add(1);

            if build_fast && l <= FAST_BITS {
                let rev = (canonical.reverse_bits() >> (16 - l)) as usize;
                let entry = ((l as u16) << ENTRY_SYM_BITS) | (sym as u16);
                let step = 1usize << l;
                let mut idx = rev;
                while idx < FAST_SIZE {
                    tree.fast[idx] = entry;
                    idx += step;
                }
            }
        }

        Ok(tree)
    }

    #[inline(never)]
    fn decode_slow(&self, reader: &mut BitReader<'_>) -> Result<u16, PdfError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..=MAX_BITS {
            if reader.bits == 0 {
                reader.ensure(1)?;
            }
            code |= (reader.buf & 1) as i32;
            reader.buf >>= 1;
            reader.bits -= 1;

            let count = self.counts[bits] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(PdfError::InflateError("invalid huffman code"))
    }

    #[inline]
    fn decode_canonical(&self, reader: &mut BitReader<'_>) -> Result<u16, PdfError> {
        if self.empty {
            return Err(PdfError::InflateError("empty huffman tree"));
        }
        self.decode_slow(reader)
    }

    #[inline]
    fn decode_wide(&self, reader: &mut BitReader<'_>) -> Result<u16, PdfError> {
        if self.empty {
            return Err(PdfError::InflateError("empty huffman tree"));
        }

        reader.refill_fast();
        if reader.bits == 0 {
            return Err(PdfError::UnexpectedEof);
        }

        let entry = self.fast[(reader.buf as usize) & FAST_MASK];
        if entry != 0 {
            let len = (entry >> ENTRY_SYM_BITS) as u8;
            if reader.bits < len {
                return Err(PdfError::UnexpectedEof);
            }
            reader.buf >>= len;
            reader.bits -= len;
            return Ok(entry & ENTRY_SYM_MASK);
        }

        self.decode_slow(reader)
    }
}

#[inline(never)]
fn build_fixed_trees(build_fast: bool) -> Result<(HuffTree, HuffTree), PdfError> {
    let mut litlen_lens = [0u8; MAX_LITLEN_SYMS];
    litlen_lens[0..=143].fill(8);
    litlen_lens[144..=255].fill(9);
    litlen_lens[256..=279].fill(7);
    litlen_lens[280..=287].fill(8);

    let dist_lens = [5u8; MAX_DIST_SYMS];
    Ok((
        HuffTree::from_lengths_impl(&litlen_lens, build_fast)?,
        HuffTree::from_lengths_impl(&dist_lens, build_fast)?,
    ))
}

#[inline(never)]
fn build_dynamic_trees(
    reader: &mut BitReader<'_>,
    build_fast: bool,
) -> Result<(HuffTree, HuffTree), PdfError> {
    let read_n = |r: &mut BitReader<'_>, n: u8| -> Result<u32, PdfError> {
        if build_fast {
            r.read_bits(n)
        } else {
            r.read_bits_scalar(n)
        }
    };

    let hlit = read_n(reader, 5)? as usize + 257;
    if hlit > 286 {
        return Err(PdfError::InflateError("HLIT out of range"));
    }
    let hdist = read_n(reader, 5)? as usize + 1;
    if hdist > 32 {
        return Err(PdfError::InflateError("HDIST out of range"));
    }
    let hclen = read_n(reader, 4)? as usize + 4;

    let mut cl_lens = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lens[idx] = read_n(reader, 3)? as u8;
    }
    let cl_tree = HuffTree::from_lengths_impl(&cl_lens, build_fast)?;

    let total = hlit + hdist;
    let mut lens = [0u8; 286 + 32];
    let mut i = 0usize;
    while i < total {
        let sym = if build_fast {
            cl_tree.decode_wide(reader)?
        } else {
            cl_tree.decode_canonical(reader)?
        };
        match sym {
            0..=15 => {
                lens[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(PdfError::InflateError(
                        "repeat code 16 without previous code length",
                    ));
                }
                let rep = read_n(reader, 2)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::InflateError("code length repeat exceeds table"));
                }
                let prev = lens[i - 1];
                lens[i..i + rep].fill(prev);
                i += rep;
            }
            17 => {
                let rep = read_n(reader, 3)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::InflateError("code length repeat exceeds table"));
                }
                lens[i..i + rep].fill(0);
                i += rep;
            }
            18 => {
                let rep = read_n(reader, 7)? as usize + 11;
                if i + rep > total {
                    return Err(PdfError::InflateError("code length repeat exceeds table"));
                }
                lens[i..i + rep].fill(0);
                i += rep;
            }
            _ => return Err(PdfError::InflateError("invalid code length symbol")),
        }
    }

    if lens[256] == 0 {
        return Err(PdfError::InflateError("missing end-of-block symbol"));
    }

    let litlen_tree = HuffTree::from_lengths_impl(&lens[..hlit], build_fast)?;
    let dist_tree = HuffTree::from_lengths_impl(&lens[hlit..total], build_fast)?;
    Ok((litlen_tree, dist_tree))
}

#[inline(always)]
fn copy_lz77(
    out: &mut Vec<u8>,
    distance: usize,
    copy_len: usize,
    max_output: usize,
) -> Result<(), PdfError> {
    if distance == 0 || distance > out.len() {
        return Err(PdfError::InflateError("invalid back-reference distance"));
    }
    let new_len = out
        .len()
        .checked_add(copy_len)
        .ok_or(PdfError::OutputLimitExceeded)?;
    if new_len > max_output {
        return Err(PdfError::OutputLimitExceeded);
    }

    let start = out.len() - distance;
    if distance == 1 {
        out.resize(new_len, out[start]);
    } else if distance >= copy_len {
        out.extend_from_within(start..start + copy_len);
    } else {
        out.reserve(copy_len);
        for _ in 0..copy_len {
            let b = out[out.len() - distance];
            out.push(b);
        }
    }
    Ok(())
}

fn decode_huffman_block_scalar(
    reader: &mut BitReader<'_>,
    litlen_tree: &HuffTree,
    dist_tree: &HuffTree,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), PdfError> {
    loop {
        let sym = litlen_tree.decode_canonical(reader)?;
        if sym < 256 {
            if out.len() >= max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            if sym > 285 {
                return Err(PdfError::InflateError("invalid length symbol"));
            }
            let len_idx = (sym - 257) as usize;
            let extra_len = reader.read_bits_scalar(LEN_EXTRA[len_idx])? as usize;
            let copy_len = LEN_BASE[len_idx] as usize + extra_len;

            let dist_sym = dist_tree.decode_canonical(reader)? as usize;
            if dist_sym >= 30 {
                return Err(PdfError::InflateError("invalid distance symbol"));
            }
            let extra_dist = reader.read_bits_scalar(DIST_EXTRA[dist_sym])? as usize;
            let distance = DIST_BASE[dist_sym] as usize + extra_dist;

            copy_lz77(out, distance, copy_len, max_output)?;
        }
    }
}

#[allow(dead_code)]
fn decode_huffman_block_wide(
    reader: &mut BitReader<'_>,
    litlen_tree: &HuffTree,
    dist_tree: &HuffTree,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), PdfError> {
    loop {
        let sym = litlen_tree.decode_wide(reader)?;
        if sym < 256 {
            if out.len() >= max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            if sym > 285 {
                return Err(PdfError::InflateError("invalid length symbol"));
            }
            let len_idx = (sym - 257) as usize;
            let extra_len = reader.read_bits(LEN_EXTRA[len_idx])? as usize;
            let copy_len = LEN_BASE[len_idx] as usize + extra_len;

            let dist_sym = dist_tree.decode_wide(reader)? as usize;
            if dist_sym >= 30 {
                return Err(PdfError::InflateError("invalid distance symbol"));
            }
            let extra_dist = reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
            let distance = DIST_BASE[dist_sym] as usize + extra_dist;

            copy_lz77(out, distance, copy_len, max_output)?;
        }
    }
}

/// # Safety
///
/// The caller must ensure the current CPU supports the `bmi2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decode_huffman_block_bmi2(
    reader: &mut BitReader<'_>,
    litlen_tree: &HuffTree,
    dist_tree: &HuffTree,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), PdfError> {
    use core::arch::x86_64::_bzhi_u32;

    if litlen_tree.empty {
        return Err(PdfError::InflateError("empty huffman tree"));
    }

    loop {
        reader.refill_fast();
        if reader.bits == 0 {
            return Err(PdfError::UnexpectedEof);
        }

        let idx = _bzhi_u32(reader.buf as u32, FAST_BITS as u32) as usize;
        let entry = litlen_tree.fast[idx];
        let sym = if entry != 0 {
            let len = (entry >> ENTRY_SYM_BITS) as u8;
            if reader.bits < len {
                return Err(PdfError::UnexpectedEof);
            }
            reader.buf >>= len;
            reader.bits -= len;
            entry & ENTRY_SYM_MASK
        } else {
            litlen_tree.decode_slow(reader)?
        };

        if sym < 256 {
            if out.len() >= max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            if sym > 285 {
                return Err(PdfError::InflateError("invalid length symbol"));
            }
            let len_idx = (sym - 257) as usize;
            let extra_bits = LEN_EXTRA[len_idx];
            if reader.bits < extra_bits {
                reader.refill_fast();
                if reader.bits < extra_bits {
                    return Err(PdfError::UnexpectedEof);
                }
            }
            let extra_len = _bzhi_u32(reader.buf as u32, extra_bits as u32) as usize;
            reader.buf >>= extra_bits;
            reader.bits -= extra_bits;
            let copy_len = LEN_BASE[len_idx] as usize + extra_len;

            if dist_tree.empty {
                return Err(PdfError::InflateError("empty huffman tree"));
            }
            reader.refill_fast();
            if reader.bits == 0 {
                return Err(PdfError::UnexpectedEof);
            }
            let didx = _bzhi_u32(reader.buf as u32, FAST_BITS as u32) as usize;
            let dentry = dist_tree.fast[didx];
            let dist_sym = if dentry != 0 {
                let dlen = (dentry >> ENTRY_SYM_BITS) as u8;
                if reader.bits < dlen {
                    return Err(PdfError::UnexpectedEof);
                }
                reader.buf >>= dlen;
                reader.bits -= dlen;
                (dentry & ENTRY_SYM_MASK) as usize
            } else {
                dist_tree.decode_slow(reader)? as usize
            };

            if dist_sym >= 30 {
                return Err(PdfError::InflateError("invalid distance symbol"));
            }
            let d_extra_bits = DIST_EXTRA[dist_sym];
            if reader.bits < d_extra_bits {
                reader.refill_fast();
                if reader.bits < d_extra_bits {
                    return Err(PdfError::UnexpectedEof);
                }
            }
            let extra_dist = _bzhi_u32(reader.buf as u32, d_extra_bits as u32) as usize;
            reader.buf >>= d_extra_bits;
            reader.bits -= d_extra_bits;
            let distance = DIST_BASE[dist_sym] as usize + extra_dist;

            copy_lz77(out, distance, copy_len, max_output)?;
        }
    }
}

/// Computes the RFC 1950 Adler-32 checksum over `data` (8-byte unrolled loop).
#[inline]
fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        let (groups, rem) = chunk.as_chunks::<8>();
        for g in groups {
            s1 += g[0] as u32;
            s2 += s1;
            s1 += g[1] as u32;
            s2 += s1;
            s1 += g[2] as u32;
            s2 += s1;
            s1 += g[3] as u32;
            s2 += s1;
            s1 += g[4] as u32;
            s2 += s1;
            s1 += g[5] as u32;
            s2 += s1;
            s1 += g[6] as u32;
            s2 += s1;
            s1 += g[7] as u32;
            s2 += s1;
        }
        for &b in rem {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

#[inline]
fn parse_zlib_header(input: &[u8]) -> Result<&[u8], PdfError> {
    if input.len() < 2 {
        return Err(PdfError::UnexpectedEof);
    }

    let cmf = input[0];
    let flg = input[1];
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    if cm != 8 || cinfo > 7 {
        return Err(PdfError::InflateError("invalid zlib compression method"));
    }
    if !((cmf as u16) * 256 + (flg as u16)).is_multiple_of(31) {
        return Err(PdfError::InflateError("invalid zlib header check"));
    }
    if (flg & 0x20) != 0 {
        return Err(PdfError::InflateError("preset dictionary not supported"));
    }

    Ok(&input[2..])
}

#[inline]
fn decode_stored_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), PdfError> {
    reader.align_to_byte();
    let hdr = reader.read_aligned_bytes(4)?;
    let len = u16::from_le_bytes([hdr[0], hdr[1]]);
    let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
    if len != !nlen {
        return Err(PdfError::InflateError("stored block length mismatch"));
    }
    let len_usize = len as usize;
    let new_len = out
        .len()
        .checked_add(len_usize)
        .ok_or(PdfError::OutputLimitExceeded)?;
    if new_len > max_output {
        return Err(PdfError::OutputLimitExceeded);
    }
    let payload = reader.read_aligned_bytes(len_usize)?;
    out.extend_from_slice(payload);
    Ok(())
}

#[inline]
fn verify_zlib_trailer(reader: &mut BitReader<'_>, out: &[u8]) -> Result<(), PdfError> {
    reader.align_to_byte();
    let rem = reader.remaining_slice();
    if rem.len() < 4 {
        return Err(PdfError::InflateError("truncated zlib checksum"));
    }
    let expected_adler = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]);
    let actual_adler = adler32(out);
    if actual_adler != expected_adler {
        return Err(PdfError::InflateError("adler32 mismatch"));
    }
    Ok(())
}

/// Scalar baseline Zlib decompressor using byte-at-a-time refill and pure canonical Huffman decode.
pub fn decompress_zlib_scalar(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let payload = parse_zlib_header(input)?;
    let mut reader = BitReader::new(payload);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bits_scalar(1)?;
        let btype = reader.read_bits_scalar(2)?;

        match btype {
            0 => decode_stored_block(&mut reader, &mut out, max_output)?,
            1 => {
                let (litlen_tree, dist_tree) = build_fixed_trees(false)?;
                decode_huffman_block_scalar(
                    &mut reader,
                    &litlen_tree,
                    &dist_tree,
                    &mut out,
                    max_output,
                )?;
            }
            2 => {
                let (litlen_tree, dist_tree) = build_dynamic_trees(&mut reader, false)?;
                decode_huffman_block_scalar(
                    &mut reader,
                    &litlen_tree,
                    &dist_tree,
                    &mut out,
                    max_output,
                )?;
            }
            _ => return Err(PdfError::InflateError("reserved block type")),
        }

        if bfinal == 1 {
            break;
        }
    }

    verify_zlib_trailer(&mut reader, &out)?;
    Ok(out)
}

/// Scalar wide-table Zlib decompressor using 12-bit lookup table and 64-bit branchless refill.
fn decompress_zlib_wide_scalar_inner(
    input: &[u8],
    max_output: usize,
) -> Result<(Vec<u8>, usize), PdfError> {
    let payload = parse_zlib_header(input)?;
    let mut reader = BitReader::new(payload);
    let mut out = Vec::with_capacity(input.len().saturating_mul(4).min(max_output));

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => decode_stored_block(&mut reader, &mut out, max_output)?,
            1 => {
                let (litlen_tree, dist_tree) = build_fixed_trees(true)?;
                decode_huffman_block_wide(
                    &mut reader,
                    &litlen_tree,
                    &dist_tree,
                    &mut out,
                    max_output,
                )?;
            }
            2 => {
                let (litlen_tree, dist_tree) = build_dynamic_trees(&mut reader, true)?;
                decode_huffman_block_wide(
                    &mut reader,
                    &litlen_tree,
                    &dist_tree,
                    &mut out,
                    max_output,
                )?;
            }
            _ => return Err(PdfError::InflateError("reserved block type")),
        }

        if bfinal == 1 {
            break;
        }
    }

    verify_zlib_trailer(&mut reader, &out)?;
    let rem = reader.remaining_slice().len();
    let consumed = input.len().saturating_sub(rem.saturating_sub(4));
    Ok((out, consumed))
}

#[allow(dead_code)]
fn decompress_zlib_wide_scalar(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    decompress_zlib_wide_scalar_inner(input, max_output).map(|(out, _)| out)
}

/// Validates a Zlib stream starting at `input[0]` and returns the exact consumed byte count.
pub fn zlib_consumed_len(input: &[u8], max_output: usize) -> Result<usize, PdfError> {
    decompress_zlib_wide_scalar_inner(input, max_output).map(|(_, consumed)| consumed)
}

/// BMI2-accelerated Zlib decompressor using `_bzhi_u32` and 12-bit Huffman lookup tables.
///
/// # Safety
/// Caller must guarantee the CPU supports the `bmi2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decompress_zlib_bmi2_inner(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let payload = parse_zlib_header(input)?;
    let mut reader = BitReader::new(payload);
    let mut out = Vec::with_capacity(input.len().saturating_mul(4).min(max_output));

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => decode_stored_block(&mut reader, &mut out, max_output)?,
            1 => {
                let (litlen_tree, dist_tree) = build_fixed_trees(true)?;
                // SAFETY: `decompress_zlib_bmi2_inner` requires BMI2, satisfying `decode_huffman_block_bmi2`.
                unsafe {
                    decode_huffman_block_bmi2(
                        &mut reader,
                        &litlen_tree,
                        &dist_tree,
                        &mut out,
                        max_output,
                    )?;
                }
            }
            2 => {
                let (litlen_tree, dist_tree) = build_dynamic_trees(&mut reader, true)?;
                // SAFETY: `decompress_zlib_bmi2_inner` requires BMI2, satisfying `decode_huffman_block_bmi2`.
                unsafe {
                    decode_huffman_block_bmi2(
                        &mut reader,
                        &litlen_tree,
                        &dist_tree,
                        &mut out,
                        max_output,
                    )?;
                }
            }
            _ => return Err(PdfError::InflateError("reserved block type")),
        }

        if bfinal == 1 {
            break;
        }
    }

    verify_zlib_trailer(&mut reader, &out)?;
    Ok(out)
}

/// Decompresses an RFC 1950 Zlib stream using BMI2 when available, otherwise wide-table scalar.
pub fn decompress_zlib_bmi2(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: `target_feature = "bmi2"` is enabled statically at compile time.
        unsafe { decompress_zlib_bmi2_inner(input, max_output) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("bmi2") {
            // SAFETY: `is_x86_feature_detected!("bmi2")` confirmed BMI2 support on this CPU.
            return unsafe { decompress_zlib_bmi2_inner(input, max_output) };
        }
        decompress_zlib_wide_scalar(input, max_output)
    }
}

/// Decompresses an RFC 1950 Zlib-wrapped Deflate stream, enforcing `max_output`.
pub fn decompress_zlib(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    decompress_zlib_bmi2(input, max_output)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a_i = a as i32;
    let b_i = b as i32;
    let c_i = c as i32;
    let p = a_i + b_i - c_i;
    let pa = (p - a_i).abs();
    let pb = (p - b_i).abs();
    let pc = (p - c_i).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Reverses PDF TIFF (Predictor 2) or PNG (Predictors 10..=15) row filtering in place.
fn decode_predictor_in_place(buf: &mut Vec<u8>, params: PredictorParams) -> Result<(), PdfError> {
    match params.predictor {
        1 => Ok(()),
        2 => {
            if params.columns == 0
                || params.colors == 0
                || !matches!(params.bits_per_component, 1 | 2 | 4 | 8 | 16)
            {
                return Err(PdfError::UnsupportedPredictor);
            }
            let bpc = params.bits_per_component;
            let colors = params.colors;
            let samples_per_row = params
                .columns
                .checked_mul(colors)
                .ok_or(PdfError::UnsupportedPredictor)?;
            let bits_per_row = samples_per_row
                .checked_mul(bpc)
                .ok_or(PdfError::UnsupportedPredictor)?;
            let row_bytes = bits_per_row.div_ceil(8);
            if buf.is_empty() {
                return Ok(());
            }
            if !buf.len().is_multiple_of(row_bytes) {
                return Err(PdfError::InflateError(
                    "tiff predictor input length mismatch",
                ));
            }
            match bpc {
                8 => {
                    for row in buf.chunks_exact_mut(row_bytes) {
                        for i in colors..row_bytes {
                            row[i] = row[i].wrapping_add(row[i - colors]);
                        }
                    }
                }
                16 => {
                    for row in buf.chunks_exact_mut(row_bytes) {
                        for s in colors..samples_per_row {
                            let idx = s * 2;
                            let prev_idx = (s - colors) * 2;
                            let cur = u16::from_be_bytes([row[idx], row[idx + 1]]);
                            let prev = u16::from_be_bytes([row[prev_idx], row[prev_idx + 1]]);
                            let sum = cur.wrapping_add(prev).to_be_bytes();
                            row[idx] = sum[0];
                            row[idx + 1] = sum[1];
                        }
                    }
                }
                1 | 2 | 4 => {
                    let mask = ((1u16 << bpc) - 1) as u8;
                    let samples_per_byte = 8 / bpc;
                    let mut prev_stack = [0u8; 16];
                    let mut prev_heap = Vec::new();
                    let prev: &mut [u8] = if colors <= prev_stack.len() {
                        &mut prev_stack[..colors]
                    } else {
                        prev_heap.resize(colors, 0);
                        &mut prev_heap[..]
                    };
                    for row in buf.chunks_exact_mut(row_bytes) {
                        prev.fill(0);
                        let mut sample_idx = 0usize;
                        for byte in row.iter_mut() {
                            let src = *byte;
                            let mut dst = 0u8;
                            for slot in 0..samples_per_byte {
                                if sample_idx >= samples_per_row {
                                    break;
                                }
                                let shift = 8 - bpc * (slot + 1);
                                let val = (src >> shift) & mask;
                                let c = sample_idx % colors;
                                let sum = val.wrapping_add(prev[c]) & mask;
                                prev[c] = sum;
                                dst |= sum << shift;
                                sample_idx += 1;
                            }
                            *byte = dst;
                        }
                    }
                }
                _ => return Err(PdfError::UnsupportedPredictor),
            }
            Ok(())
        }
        10..=15 => {
            if params.columns == 0
                || params.colors == 0
                || !matches!(params.bits_per_component, 1 | 2 | 4 | 8 | 16)
            {
                return Err(PdfError::UnsupportedPredictor);
            }
            let bits_per_pixel = params
                .colors
                .checked_mul(params.bits_per_component)
                .ok_or(PdfError::UnsupportedPredictor)?;
            let bits_per_row = params
                .columns
                .checked_mul(bits_per_pixel)
                .ok_or(PdfError::UnsupportedPredictor)?;
            let row_bytes = bits_per_row.div_ceil(8);
            let stride = row_bytes
                .checked_add(1)
                .ok_or(PdfError::UnsupportedPredictor)?;
            let bpp = bits_per_pixel.div_ceil(8).max(1);

            if buf.is_empty() {
                return Ok(());
            }
            if !buf.len().is_multiple_of(stride) {
                return Err(PdfError::InflateError(
                    "png predictor input length mismatch",
                ));
            }

            let num_rows = buf.len() / stride;
            let total_out = num_rows
                .checked_mul(row_bytes)
                .ok_or(PdfError::OutputLimitExceeded)?;

            // Row 0: src starts at index 1, dst starts at index 0 (strictly ahead left-to-right).
            let filter0 = buf[0];
            match filter0 {
                0 | 2 => buf.copy_within(1..1 + row_bytes, 0),
                1 | 3 | 4 => {
                    for i in 0..row_bytes {
                        let byte = buf[1 + i];
                        let left = if i >= bpp { buf[i - bpp] } else { 0 };
                        buf[i] = match filter0 {
                            1 => byte.wrapping_add(left),
                            3 => byte.wrapping_add(left >> 1),
                            _ => byte.wrapping_add(paeth_predictor(left, 0, 0)),
                        };
                    }
                }
                _ => return Err(PdfError::UnsupportedPredictor),
            }

            // Rows 1..num_rows: `src_off = r` inside `buf[dst_start..]`, so `r + 1 + i > i` always.
            for r in 1..num_rows {
                let dst_start = r * row_bytes;
                let (prev_part, cur_part) = buf.split_at_mut(dst_start);
                let prev_row = &prev_part[dst_start - row_bytes..];
                let filter = cur_part[r];
                let src_base = r + 1;

                match filter {
                    0 => cur_part.copy_within(src_base..src_base + row_bytes, 0),
                    1 => {
                        for i in 0..row_bytes {
                            let left = if i >= bpp { cur_part[i - bpp] } else { 0 };
                            cur_part[i] = cur_part[src_base + i].wrapping_add(left);
                        }
                    }
                    2 => {
                        for i in 0..row_bytes {
                            cur_part[i] = cur_part[src_base + i].wrapping_add(prev_row[i]);
                        }
                    }
                    3 => {
                        for i in 0..row_bytes {
                            let left = if i >= bpp {
                                cur_part[i - bpp] as u16
                            } else {
                                0
                            };
                            let up = prev_row[i] as u16;
                            cur_part[i] =
                                cur_part[src_base + i].wrapping_add(((left + up) >> 1) as u8);
                        }
                    }
                    4 => {
                        for i in 0..row_bytes {
                            let a = if i >= bpp { cur_part[i - bpp] } else { 0 };
                            let b = prev_row[i];
                            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
                            cur_part[i] =
                                cur_part[src_base + i].wrapping_add(paeth_predictor(a, b, c));
                        }
                    }
                    _ => return Err(PdfError::UnsupportedPredictor),
                }
            }

            buf.truncate(total_out);
            Ok(())
        }
        _ => Err(PdfError::UnsupportedPredictor),
    }
}

/// Reverses PDF TIFF (Predictor 2) or PNG (Predictors 10..=15) row filtering.
pub fn decode_predictor(data: &[u8], params: PredictorParams) -> Result<Vec<u8>, PdfError> {
    let mut out = data.to_vec();
    decode_predictor_in_place(&mut out, params)?;
    Ok(out)
}

/// Decompresses a `/FlateDecode` PDF stream and optionally applies a PDF predictor in place.
pub fn decode_flate_stream(
    raw: &[u8],
    params: Option<PredictorParams>,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    let mut decoded = decompress_zlib(raw, max_output)?;
    if let Some(p) = params {
        decode_predictor_in_place(&mut decoded, p)?;
    }
    Ok(decoded)
}

#[inline]
const fn is_pdf_whitespace(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes an `/ASCIIHexDecode` PDF stream (ISO 32000-1 §7.4.2).
pub fn decode_ascii_hex(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let mut out = Vec::new();
    let mut high: Option<u8> = None;

    for &b in input {
        if is_pdf_whitespace(b) {
            continue;
        }
        if b == b'>' {
            break;
        }
        let nib = hex_nibble(b).ok_or(PdfError::FilterError("invalid asciihex digit"))?;
        match high {
            None => high = Some(nib),
            Some(hi) => {
                if out.len() >= max_output {
                    return Err(PdfError::OutputLimitExceeded);
                }
                out.push((hi << 4) | nib);
                high = None;
            }
        }
    }

    if let Some(hi) = high {
        if out.len() >= max_output {
            return Err(PdfError::OutputLimitExceeded);
        }
        out.push(hi << 4);
    }

    Ok(out)
}

/// Decodes an `/ASCII85Decode` PDF stream (ISO 32000-1 §7.4.3).
pub fn decode_ascii85(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let mut out = Vec::new();
    let mut val = 0u64;
    let mut count = 0usize;
    let mut i = 0usize;

    while i < input.len() {
        let b = input[i];
        i += 1;

        if is_pdf_whitespace(b) {
            continue;
        }
        if b == b'~' {
            if i < input.len() && input[i] == b'>' {
                break;
            }
            return Err(PdfError::FilterError("invalid ascii85 eod"));
        }
        if b == b'z' {
            if count != 0 {
                return Err(PdfError::FilterError("ascii85 z inside tuple"));
            }
            if out.len().checked_add(4).is_none_or(|n| n > max_output) {
                return Err(PdfError::OutputLimitExceeded);
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            return Err(PdfError::FilterError("invalid ascii85 digit"));
        }

        val = val * 85 + (b - b'!') as u64;
        count += 1;
        if count == 5 {
            if val > u32::MAX as u64 {
                return Err(PdfError::FilterError("ascii85 tuple overflow"));
            }
            if out.len().checked_add(4).is_none_or(|n| n > max_output) {
                return Err(PdfError::OutputLimitExceeded);
            }
            out.extend_from_slice(&(val as u32).to_be_bytes());
            val = 0;
            count = 0;
        }
    }

    if count == 1 {
        return Err(PdfError::FilterError("ascii85 partial tuple of length 1"));
    }
    if count > 1 {
        for _ in count..5 {
            val = val * 85 + 84;
        }
        if val > u32::MAX as u64 {
            return Err(PdfError::FilterError("ascii85 tuple overflow"));
        }
        let emit = count - 1;
        if out.len().checked_add(emit).is_none_or(|n| n > max_output) {
            return Err(PdfError::OutputLimitExceeded);
        }
        let bytes = (val as u32).to_be_bytes();
        out.extend_from_slice(&bytes[..emit]);
    }

    Ok(out)
}

/// Decodes a `/RunLengthDecode` PDF stream (ISO 32000-1 §7.4.5).
pub fn decode_run_length(input: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < input.len() {
        let n = input[i];
        i += 1;

        match n {
            0..=127 => {
                let count = n as usize + 1;
                let end = i.checked_add(count).ok_or(PdfError::UnexpectedEof)?;
                if end > input.len() {
                    return Err(PdfError::UnexpectedEof);
                }
                if out.len().checked_add(count).is_none_or(|m| m > max_output) {
                    return Err(PdfError::OutputLimitExceeded);
                }
                out.extend_from_slice(&input[i..end]);
                i = end;
            }
            128 => break,
            129..=255 => {
                if i >= input.len() {
                    return Err(PdfError::UnexpectedEof);
                }
                let byte = input[i];
                i += 1;
                let count = 257 - n as usize;
                let new_len = out
                    .len()
                    .checked_add(count)
                    .ok_or(PdfError::OutputLimitExceeded)?;
                if new_len > max_output {
                    return Err(PdfError::OutputLimitExceeded);
                }
                out.resize(new_len, byte);
            }
        }
    }

    Ok(out)
}

#[derive(Clone, Copy)]
struct CcittCode {
    left_aligned: u16,
    code: u16,
    len: u8,
    run: u16,
}

const fn ccitt(code: u16, len: u8, run: u16) -> CcittCode {
    CcittCode {
        left_aligned: code << (16 - len),
        code,
        len,
        run,
    }
}

const fn sort_ccitt_table<const N: usize>(mut arr: [CcittCode; N]) -> [CcittCode; N] {
    let mut i = 1;
    while i < N {
        let key = arr[i];
        let mut j = i;
        while j > 0 && arr[j - 1].left_aligned > key.left_aligned {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = key;
        i += 1;
    }
    arr
}

const WHITE_TABLE_SIZE: usize = 104;
const BLACK_TABLE_SIZE: usize = 104;

/// ITU-T T.4 Table 1 (White terminating 0..=63, makeup 64..=1728, extended 1792..=2560),
/// sorted by `left_aligned` for O(log N) MSB-first prefix lookup.
static CCITT_WHITE_TABLE: [CcittCode; WHITE_TABLE_SIZE] = sort_ccitt_table([
    // Terminating 0..=63
    ccitt(0b00110101, 8, 0),
    ccitt(0b000111, 6, 1),
    ccitt(0b0111, 4, 2),
    ccitt(0b1000, 4, 3),
    ccitt(0b1011, 4, 4),
    ccitt(0b1100, 4, 5),
    ccitt(0b1110, 4, 6),
    ccitt(0b1111, 4, 7),
    ccitt(0b10011, 5, 8),
    ccitt(0b10100, 5, 9),
    ccitt(0b00111, 5, 10),
    ccitt(0b01000, 5, 11),
    ccitt(0b001000, 6, 12),
    ccitt(0b000011, 6, 13),
    ccitt(0b110100, 6, 14),
    ccitt(0b110101, 6, 15),
    ccitt(0b101010, 6, 16),
    ccitt(0b101011, 6, 17),
    ccitt(0b0100111, 7, 18),
    ccitt(0b0001100, 7, 19),
    ccitt(0b0001000, 7, 20),
    ccitt(0b0010111, 7, 21),
    ccitt(0b0000011, 7, 22),
    ccitt(0b0000100, 7, 23),
    ccitt(0b0101000, 7, 24),
    ccitt(0b0101011, 7, 25),
    ccitt(0b0010011, 7, 26),
    ccitt(0b0100100, 7, 27),
    ccitt(0b0011000, 7, 28),
    ccitt(0b00000010, 8, 29),
    ccitt(0b00000011, 8, 30),
    ccitt(0b00011010, 8, 31),
    ccitt(0b00011011, 8, 32),
    ccitt(0b00010010, 8, 33),
    ccitt(0b00010011, 8, 34),
    ccitt(0b00010100, 8, 35),
    ccitt(0b00010101, 8, 36),
    ccitt(0b00010110, 8, 37),
    ccitt(0b00010111, 8, 38),
    ccitt(0b00101000, 8, 39),
    ccitt(0b00101001, 8, 40),
    ccitt(0b00101010, 8, 41),
    ccitt(0b00101011, 8, 42),
    ccitt(0b00101100, 8, 43),
    ccitt(0b00101101, 8, 44),
    ccitt(0b00000100, 8, 45),
    ccitt(0b00000101, 8, 46),
    ccitt(0b00001010, 8, 47),
    ccitt(0b00001011, 8, 48),
    ccitt(0b01010010, 8, 49),
    ccitt(0b01010011, 8, 50),
    ccitt(0b01010100, 8, 51),
    ccitt(0b01010101, 8, 52),
    ccitt(0b00100100, 8, 53),
    ccitt(0b00100101, 8, 54),
    ccitt(0b01011000, 8, 55),
    ccitt(0b01011001, 8, 56),
    ccitt(0b01011010, 8, 57),
    ccitt(0b01011011, 8, 58),
    ccitt(0b01001010, 8, 59),
    ccitt(0b01001011, 8, 60),
    ccitt(0b00110010, 8, 61),
    ccitt(0b00110011, 8, 62),
    ccitt(0b00110100, 8, 63),
    // Makeup 64..=1728
    ccitt(0b11011, 5, 64),
    ccitt(0b10010, 5, 128),
    ccitt(0b010111, 6, 192),
    ccitt(0b0110111, 7, 256),
    ccitt(0b00110110, 8, 320),
    ccitt(0b00110111, 8, 384),
    ccitt(0b01100100, 8, 448),
    ccitt(0b01100101, 8, 512),
    ccitt(0b01101000, 8, 576),
    ccitt(0b01100111, 8, 640),
    ccitt(0b011001100, 9, 704),
    ccitt(0b011001101, 9, 768),
    ccitt(0b011010010, 9, 832),
    ccitt(0b011010011, 9, 896),
    ccitt(0b011010100, 9, 960),
    ccitt(0b011010101, 9, 1024),
    ccitt(0b011010110, 9, 1088),
    ccitt(0b011010111, 9, 1152),
    ccitt(0b011011000, 9, 1216),
    ccitt(0b011011001, 9, 1280),
    ccitt(0b011011010, 9, 1344),
    ccitt(0b011011011, 9, 1408),
    ccitt(0b010011000, 9, 1472),
    ccitt(0b010011001, 9, 1536),
    ccitt(0b010011010, 9, 1600),
    ccitt(0b011000, 6, 1664),
    ccitt(0b010011011, 9, 1728),
    // Extended makeup 1792..=2560
    ccitt(0b00000001000, 11, 1792),
    ccitt(0b00000001100, 11, 1856),
    ccitt(0b00000001101, 11, 1920),
    ccitt(0b000000010010, 12, 1984),
    ccitt(0b000000010011, 12, 2048),
    ccitt(0b000000010100, 12, 2112),
    ccitt(0b000000010101, 12, 2176),
    ccitt(0b000000010110, 12, 2240),
    ccitt(0b000000010111, 12, 2304),
    ccitt(0b000000011100, 12, 2368),
    ccitt(0b000000011101, 12, 2432),
    ccitt(0b000000011110, 12, 2496),
    ccitt(0b000000011111, 12, 2560),
]);

/// ITU-T T.4 Table 2 (Black terminating 0..=63, makeup 64..=1728, extended 1792..=2560),
/// sorted by `left_aligned` for O(log N) MSB-first prefix lookup.
static CCITT_BLACK_TABLE: [CcittCode; BLACK_TABLE_SIZE] = sort_ccitt_table([
    // Terminating 0..=63
    ccitt(0b0000110111, 10, 0),
    ccitt(0b010, 3, 1),
    ccitt(0b11, 2, 2),
    ccitt(0b10, 2, 3),
    ccitt(0b011, 3, 4),
    ccitt(0b0011, 4, 5),
    ccitt(0b0010, 4, 6),
    ccitt(0b00011, 5, 7),
    ccitt(0b000101, 6, 8),
    ccitt(0b000100, 6, 9),
    ccitt(0b0000100, 7, 10),
    ccitt(0b0000101, 7, 11),
    ccitt(0b0000111, 7, 12),
    ccitt(0b00000100, 8, 13),
    ccitt(0b00000111, 8, 14),
    ccitt(0b000011000, 9, 15),
    ccitt(0b0000010111, 10, 16),
    ccitt(0b0000011000, 10, 17),
    ccitt(0b0000001000, 10, 18),
    ccitt(0b00001100111, 11, 19),
    ccitt(0b00001101000, 11, 20),
    ccitt(0b00001101100, 11, 21),
    ccitt(0b00000110111, 11, 22),
    ccitt(0b00000101000, 11, 23),
    ccitt(0b00000010111, 11, 24),
    ccitt(0b00000011000, 11, 25),
    ccitt(0b000011001010, 12, 26),
    ccitt(0b000011001011, 12, 27),
    ccitt(0b000011001100, 12, 28),
    ccitt(0b000011001101, 12, 29),
    ccitt(0b000001101000, 12, 30),
    ccitt(0b000001101001, 12, 31),
    ccitt(0b000001101010, 12, 32),
    ccitt(0b000001101011, 12, 33),
    ccitt(0b000011010010, 12, 34),
    ccitt(0b000011010011, 12, 35),
    ccitt(0b000011010100, 12, 36),
    ccitt(0b000011010101, 12, 37),
    ccitt(0b000011010110, 12, 38),
    ccitt(0b000011010111, 12, 39),
    ccitt(0b000001101100, 12, 40),
    ccitt(0b000001101101, 12, 41),
    ccitt(0b000011011010, 12, 42),
    ccitt(0b000011011011, 12, 43),
    ccitt(0b000001010100, 12, 44),
    ccitt(0b000001010101, 12, 45),
    ccitt(0b000001010110, 12, 46),
    ccitt(0b000001010111, 12, 47),
    ccitt(0b000001100100, 12, 48),
    ccitt(0b000001100101, 12, 49),
    ccitt(0b000001010010, 12, 50),
    ccitt(0b000001010011, 12, 51),
    ccitt(0b000000100100, 12, 52),
    ccitt(0b000000110111, 12, 53),
    ccitt(0b000000111000, 12, 54),
    ccitt(0b000000100111, 12, 55),
    ccitt(0b000000101000, 12, 56),
    ccitt(0b000001011000, 12, 57),
    ccitt(0b000001011001, 12, 58),
    ccitt(0b000000101011, 12, 59),
    ccitt(0b000000101100, 12, 60),
    ccitt(0b000001011010, 12, 61),
    ccitt(0b000001100110, 12, 62),
    ccitt(0b000001100111, 12, 63),
    // Makeup 64..=1728
    ccitt(0b0000001111, 10, 64),
    ccitt(0b000011001000, 12, 128),
    ccitt(0b000011001001, 12, 192),
    ccitt(0b000001011011, 12, 256),
    ccitt(0b000000110011, 12, 320),
    ccitt(0b000000110100, 12, 384),
    ccitt(0b000000110101, 12, 448),
    ccitt(0b0000001101100, 13, 512),
    ccitt(0b0000001101101, 13, 576),
    ccitt(0b0000001001010, 13, 640),
    ccitt(0b0000001001011, 13, 704),
    ccitt(0b0000001001100, 13, 768),
    ccitt(0b0000001001101, 13, 832),
    ccitt(0b0000001110010, 13, 896),
    ccitt(0b0000001110011, 13, 960),
    ccitt(0b0000001110100, 13, 1024),
    ccitt(0b0000001110101, 13, 1088),
    ccitt(0b0000001110110, 13, 1152),
    ccitt(0b0000001110111, 13, 1216),
    ccitt(0b0000001010010, 13, 1280),
    ccitt(0b0000001010011, 13, 1344),
    ccitt(0b0000001010100, 13, 1408),
    ccitt(0b0000001010101, 13, 1472),
    ccitt(0b0000001011010, 13, 1536),
    ccitt(0b0000001011011, 13, 1600),
    ccitt(0b0000001100100, 13, 1664),
    ccitt(0b0000001100101, 13, 1728),
    // Extended makeup 1792..=2560
    ccitt(0b00000001000, 11, 1792),
    ccitt(0b00000001100, 11, 1856),
    ccitt(0b00000001101, 11, 1920),
    ccitt(0b000000010010, 12, 1984),
    ccitt(0b000000010011, 12, 2048),
    ccitt(0b000000010100, 12, 2112),
    ccitt(0b000000010101, 12, 2176),
    ccitt(0b000000010110, 12, 2240),
    ccitt(0b000000010111, 12, 2304),
    ccitt(0b000000011100, 12, 2368),
    ccitt(0b000000011101, 12, 2432),
    ccitt(0b000000011110, 12, 2496),
    ccitt(0b000000011111, 12, 2560),
]);

/// MSB-first bit reader for ITU-T T.4 / T.6 CCITT fax streams.
struct CcittBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> CcittBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        // Keep `self.bits <= 63` so `consume(leading)` never shifts a `u64` by 64.
        while self.bits < 56 && self.pos < self.data.len() {
            let byte = self.data[self.pos] as u64;
            self.buf |= byte << (56 - self.bits);
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn peek_u16(&self) -> u16 {
        (self.buf >> 48) as u16
    }

    #[inline]
    fn peek_bits(&self, n: u8) -> u16 {
        debug_assert!(n > 0 && n <= 16);
        (self.buf >> (64 - n)) as u16
    }

    #[inline]
    fn consume(&mut self, n: u8) {
        debug_assert!(n <= self.bits && n <= 63);
        if n > 0 {
            self.buf <<= n;
            self.bits -= n;
        }
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let discard = self.bits & 7;
        if discard > 0 {
            self.buf <<= discard;
            self.bits -= discard;
        }
    }

    #[inline]
    fn bytes_consumed(&self) -> usize {
        self.pos.saturating_sub((self.bits / 8) as usize)
    }

    #[inline]
    fn is_at_eof_or_zero_pad(&mut self) -> bool {
        self.refill();
        self.bits == 0
            || (self.pos == self.data.len() && self.bits < 8 && self.peek_bits(self.bits) == 0)
    }

    /// Attempts to consume an EOL (`000000000001`, preceded by optional fill zeros).
    /// Returns `Ok(true)` if an EOL was consumed, `Ok(false)` if next bits are not EOL,
    /// or `Err` if truncated zeros hit EOF without a `1`.
    fn try_consume_eol(&mut self) -> Result<bool, PdfError> {
        self.refill();
        if self.bits < 12 {
            // Check if all remaining bits are zeros (truncated / trailing zero padding).
            if self.bits == 0 || self.peek_bits(self.bits) == 0 {
                return Err(PdfError::UnexpectedEof);
            }
            return Ok(false);
        }
        if self.peek_bits(11) != 0 {
            return Ok(false);
        }
        // Consume 11+ zeros until the terminating `1` bit.
        let mut zeros = 0usize;
        loop {
            self.refill();
            if self.bits == 0 {
                return Err(PdfError::UnexpectedEof);
            }
            let leading = (self.buf.leading_zeros() as u8).min(self.bits);
            if leading > 0 {
                zeros += leading as usize;
                self.consume(leading);
                if zeros > 1024 {
                    return Err(PdfError::FilterError("excessive ccitt fill zeros"));
                }
            }
            self.refill();
            if self.bits == 0 {
                return Err(PdfError::UnexpectedEof);
            }
            if self.peek_bits(1) == 1 {
                self.consume(1);
                return Ok(true);
            }
        }
    }
}

#[inline]
fn decode_ccitt_code(
    reader: &mut CcittBitReader<'_>,
    table: &[CcittCode],
) -> Result<u16, PdfError> {
    reader.refill();
    if reader.bits == 0 {
        return Err(PdfError::UnexpectedEof);
    }
    let w = reader.peek_u16();
    let idx = table.partition_point(|e| e.left_aligned <= w);
    if idx == 0 {
        if reader.bits < 13 {
            return Err(PdfError::UnexpectedEof);
        }
        return Err(PdfError::FilterError("invalid ccitt huffman code"));
    }
    let entry = table[idx - 1];
    if reader.bits < entry.len {
        return Err(PdfError::UnexpectedEof);
    }
    if (w >> (16 - entry.len)) != entry.code {
        return Err(PdfError::FilterError("invalid ccitt huffman code"));
    }
    reader.consume(entry.len);
    Ok(entry.run)
}

fn decode_ccitt_run(reader: &mut CcittBitReader<'_>, is_white: bool) -> Result<usize, PdfError> {
    let table: &[CcittCode] = if is_white {
        &CCITT_WHITE_TABLE
    } else {
        &CCITT_BLACK_TABLE
    };
    let mut total = 0usize;
    loop {
        let run = decode_ccitt_code(reader, table)? as usize;
        total = total
            .checked_add(run)
            .ok_or(PdfError::FilterError("ccitt run overflow"))?;
        if run < 64 {
            return Ok(total);
        }
    }
}

/// Sets pixels `[start..end)` to black (`1`) inside a zero-initialized MSB-first 1-bpp row buffer.
#[inline]
fn set_black_bits(row: &mut [u8], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first_byte = start >> 3;
    let last_byte = (end - 1) >> 3;
    let start_mask = 0xFFu8 >> (start & 7);
    let end_shift = (8 - (end & 7)) & 7;
    let end_mask = 0xFFu8 << end_shift;

    if first_byte == last_byte {
        row[first_byte] |= start_mask & end_mask;
    } else {
        row[first_byte] |= start_mask;
        row[first_byte + 1..last_byte].fill(0xFF);
        row[last_byte] |= end_mask;
    }
}

#[inline]
fn finalize_ccitt_row(out: &mut Vec<u8>, row: &[u8], black_is_1: bool) {
    if black_is_1 {
        out.extend_from_slice(row);
    } else {
        out.extend(row.iter().map(|&b| !b));
    }
}

#[inline]
fn find_b1_b2(
    ref_changes: &[usize],
    ref_idx: &mut usize,
    a0: usize,
    a0_start: bool,
    color: u8,
    columns: usize,
) -> (usize, usize) {
    while *ref_idx > 0 && (a0_start || ref_changes[*ref_idx - 1] > a0) {
        *ref_idx -= 1;
    }
    // Even index transitions to black (1); odd index transitions to white (0).
    // Opposite color to `color` (0=white, 1=black) therefore has parity `color as usize`.
    let target_parity = color as usize;
    let len = ref_changes.len();
    let mut k = *ref_idx;
    while k < len {
        let pos = ref_changes[k];
        if pos == columns {
            *ref_idx = k;
            return (columns, columns);
        }
        if (a0_start || pos > a0) && (k & 1) == target_parity {
            *ref_idx = k;
            let b2 = if k + 1 < len {
                ref_changes[k + 1]
            } else {
                columns
            };
            return (pos, b2);
        }
        k += 1;
    }
    (columns, columns)
}

#[inline(never)]
fn decode_ccitt_g3_1d(
    reader: &mut CcittBitReader<'_>,
    params: CcittParams,
    row_bytes: usize,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    let mut out = Vec::new();
    let mut row = vec![0u8; row_bytes];
    let mut decoded_rows = 0usize;

    loop {
        if params.rows > 0 && decoded_rows >= params.rows {
            if params.end_of_block {
                let saved_pos = reader.pos;
                let saved_buf = reader.buf;
                let saved_bits = reader.bits;
                if let Ok(true) = reader.try_consume_eol() {
                    if !matches!(reader.try_consume_eol(), Ok(true)) {
                        reader.pos = saved_pos;
                        reader.buf = saved_buf;
                        reader.bits = saved_bits;
                    }
                } else {
                    reader.pos = saved_pos;
                    reader.buf = saved_buf;
                    reader.bits = saved_bits;
                }
            }
            break;
        }
        if params.encoded_byte_align && !params.end_of_line {
            reader.align_to_byte();
        }
        if reader.is_at_eof_or_zero_pad() {
            if params.rows == 0 {
                break;
            }
            return Err(PdfError::UnexpectedEof);
        }

        // Consume optional (or required after row 0) EOL and detect RTC (2+ consecutive EOLs).
        match reader.try_consume_eol() {
            Ok(true) => {
                if params.end_of_block {
                    if reader.is_at_eof_or_zero_pad() {
                        break;
                    }
                    if matches!(reader.try_consume_eol(), Ok(true)) {
                        break;
                    }
                } else if reader.is_at_eof_or_zero_pad() && params.rows == 0 {
                    break;
                }
            }
            Ok(false) => {
                if params.end_of_line && decoded_rows > 0 {
                    return Err(PdfError::FilterError("missing ccitt eol"));
                }
            }
            Err(_) if params.rows == 0 => break,
            Err(e) => return Err(e),
        }

        if reader.is_at_eof_or_zero_pad() {
            if params.rows == 0 {
                break;
            }
            return Err(PdfError::UnexpectedEof);
        }

        if out
            .len()
            .checked_add(row_bytes)
            .is_none_or(|n| n > max_output)
        {
            return Err(PdfError::OutputLimitExceeded);
        }

        row.fill(0);
        let mut col = 0usize;
        let mut is_white = true;
        while col < params.columns {
            let run = decode_ccitt_run(reader, is_white)?;
            let next_col = col
                .checked_add(run)
                .ok_or(PdfError::FilterError("ccitt run exceeds columns"))?;
            if next_col > params.columns {
                return Err(PdfError::FilterError("ccitt run exceeds columns"));
            }
            if !is_white {
                set_black_bits(&mut row, col, next_col);
            }
            col = next_col;
            is_white = !is_white;
        }

        finalize_ccitt_row(&mut out, &row, params.black_is_1);
        decoded_rows += 1;
    }

    Ok(out)
}

#[derive(Clone, Copy)]
enum Mode2D {
    Pass,
    Horizontal,
    Vertical(isize),
}

fn decode_ccitt_2d_mode(reader: &mut CcittBitReader<'_>) -> Result<Mode2D, PdfError> {
    reader.refill();
    if reader.bits == 0 {
        return Err(PdfError::UnexpectedEof);
    }
    let w = reader.peek_u16();
    if (w & 0x8000) != 0 {
        reader.consume(1);
        return Ok(Mode2D::Vertical(0));
    }
    if (w & 0xE000) == 0x6000 {
        if reader.bits < 3 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(3);
        return Ok(Mode2D::Vertical(1));
    }
    if (w & 0xE000) == 0x4000 {
        if reader.bits < 3 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(3);
        return Ok(Mode2D::Vertical(-1));
    }
    if (w & 0xE000) == 0x2000 {
        if reader.bits < 3 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(3);
        return Ok(Mode2D::Horizontal);
    }
    if (w & 0xF000) == 0x1000 {
        if reader.bits < 4 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(4);
        return Ok(Mode2D::Pass);
    }
    if (w & 0xFC00) == 0x0C00 {
        if reader.bits < 6 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(6);
        return Ok(Mode2D::Vertical(2));
    }
    if (w & 0xFC00) == 0x0800 {
        if reader.bits < 6 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(6);
        return Ok(Mode2D::Vertical(-2));
    }
    if (w & 0xFE00) == 0x0600 {
        if reader.bits < 7 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(7);
        return Ok(Mode2D::Vertical(3));
    }
    if (w & 0xFE00) == 0x0400 {
        if reader.bits < 7 {
            return Err(PdfError::UnexpectedEof);
        }
        reader.consume(7);
        return Ok(Mode2D::Vertical(-3));
    }
    if reader.bits < 7 {
        return Err(PdfError::UnexpectedEof);
    }
    Err(PdfError::FilterError("invalid ccitt 2d mode code"))
}

#[inline(never)]
fn decode_ccitt_g4_2d(
    reader: &mut CcittBitReader<'_>,
    params: CcittParams,
    row_bytes: usize,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    let columns = params.columns;
    let mut out = Vec::new();
    let mut row = vec![0u8; row_bytes];
    let mut ref_changes = vec![columns];
    let mut cur_changes = Vec::new();
    let mut decoded_rows = 0usize;

    loop {
        if params.rows > 0 && decoded_rows >= params.rows {
            if params.end_of_block {
                let saved_pos = reader.pos;
                let saved_buf = reader.buf;
                let saved_bits = reader.bits;
                if let Ok(true) = reader.try_consume_eol() {
                    if !matches!(reader.try_consume_eol(), Ok(true)) {
                        reader.pos = saved_pos;
                        reader.buf = saved_buf;
                        reader.bits = saved_bits;
                    }
                } else {
                    reader.pos = saved_pos;
                    reader.buf = saved_buf;
                    reader.bits = saved_bits;
                }
            }
            break;
        }
        if params.encoded_byte_align && !params.end_of_line {
            reader.align_to_byte();
        }
        if reader.is_at_eof_or_zero_pad() {
            if params.rows == 0 {
                break;
            }
            return Err(PdfError::UnexpectedEof);
        }

        // Detect EOFB (two consecutive EOL patterns: 000000000001_000000000001).
        match reader.try_consume_eol() {
            Ok(true) => {
                if params.end_of_block {
                    let _ = reader.try_consume_eol();
                    break;
                }
                if reader.is_at_eof_or_zero_pad() && params.rows == 0 {
                    break;
                }
            }
            Ok(false) => {}
            Err(PdfError::UnexpectedEof) if params.rows == 0 => break,
            Err(e) => return Err(e),
        }

        if out
            .len()
            .checked_add(row_bytes)
            .is_none_or(|n| n > max_output)
        {
            return Err(PdfError::OutputLimitExceeded);
        }

        row.fill(0);
        cur_changes.clear();
        let mut col = 0usize;
        let mut a0_start = true;
        let mut color = 0u8; // 0 = white, 1 = black
        let mut ref_idx = 0usize;

        while col < columns {
            match decode_ccitt_2d_mode(reader)? {
                Mode2D::Pass => {
                    let (_b1, b2) =
                        find_b1_b2(&ref_changes, &mut ref_idx, col, a0_start, color, columns);
                    if b2 <= col {
                        return Err(PdfError::FilterError("ccitt pass made no progress"));
                    }
                    if color == 1 {
                        set_black_bits(&mut row, col, b2);
                    }
                    col = b2;
                    a0_start = false;
                }
                Mode2D::Horizontal => {
                    let run1 = decode_ccitt_run(reader, color == 0)?;
                    let run2 = decode_ccitt_run(reader, color != 0)?;
                    if run1 == 0 && run2 == 0 {
                        return Err(PdfError::FilterError("ccitt horizontal zero run"));
                    }
                    let a1 = col
                        .checked_add(run1)
                        .ok_or(PdfError::FilterError("ccitt run exceeds columns"))?;
                    let a2 = a1
                        .checked_add(run2)
                        .ok_or(PdfError::FilterError("ccitt run exceeds columns"))?;
                    if a2 > columns {
                        return Err(PdfError::FilterError("ccitt run exceeds columns"));
                    }
                    if color == 1 {
                        set_black_bits(&mut row, col, a1);
                    } else {
                        set_black_bits(&mut row, a1, a2);
                    }
                    if a1 < columns {
                        if run1 == 0 && !a0_start && cur_changes.last() == Some(&a1) {
                            cur_changes.pop();
                        } else {
                            cur_changes.push(a1);
                        }
                    }
                    if a2 < columns {
                        if run2 == 0 && cur_changes.last() == Some(&a2) {
                            cur_changes.pop();
                        } else {
                            cur_changes.push(a2);
                        }
                    }
                    col = a2;
                    a0_start = false;
                }
                Mode2D::Vertical(delta) => {
                    let (b1, _b2) =
                        find_b1_b2(&ref_changes, &mut ref_idx, col, a0_start, color, columns);
                    let a1 = b1
                        .checked_add_signed(delta)
                        .ok_or(PdfError::FilterError("invalid ccitt 2d vertical offset"))?;
                    if a1 > columns {
                        return Err(PdfError::FilterError("invalid ccitt 2d vertical offset"));
                    }
                    if !a0_start && a1 <= col {
                        return Err(PdfError::FilterError("invalid ccitt 2d vertical offset"));
                    }
                    if color == 1 {
                        set_black_bits(&mut row, col, a1);
                    }
                    if a1 < columns {
                        cur_changes.push(a1);
                    }
                    col = a1;
                    color = 1 - color;
                    a0_start = false;
                }
            }
        }

        cur_changes.push(columns);
        core::mem::swap(&mut ref_changes, &mut cur_changes);
        finalize_ccitt_row(&mut out, &row, params.black_is_1);
        decoded_rows += 1;
    }

    Ok(out)
}

/// Decodes a `/CCITTFaxDecode` PDF stream (ITU-T T.4 Group 3 1D `k == 0` and T.6 Group 4 2D `k < 0`),
/// returning `(decoded_bytes, bytes_consumed)` where `bytes_consumed` is the byte offset in `input`
/// immediately after the decoded rows / EOFB / end-of-data.
#[inline(never)]
pub fn decode_ccitt_with_consumed(
    input: &[u8],
    params: CcittParams,
    max_output: usize,
) -> Result<(Vec<u8>, usize), PdfError> {
    if params.columns == 0 {
        return Err(PdfError::FilterError("invalid ccitt columns"));
    }
    if params.k > 0 {
        return Err(PdfError::UnsupportedFilter);
    }

    let row_bytes = params.columns.div_ceil(8);
    if row_bytes > max_output {
        return Err(PdfError::OutputLimitExceeded);
    }
    if params.rows > 0
        && params
            .rows
            .checked_mul(row_bytes)
            .is_none_or(|total| total > max_output)
    {
        return Err(PdfError::OutputLimitExceeded);
    }

    let mut reader = CcittBitReader::new(input);
    let out = if params.k == 0 {
        decode_ccitt_g3_1d(&mut reader, params, row_bytes, max_output)?
    } else {
        decode_ccitt_g4_2d(&mut reader, params, row_bytes, max_output)?
    };
    Ok((out, reader.bytes_consumed()))
}

/// Decodes a `/CCITTFaxDecode` PDF stream (ITU-T T.4 Group 3 1D `k == 0` and T.6 Group 4 2D `k < 0`).
#[inline(never)]
pub fn decode_ccitt_fax(
    input: &[u8],
    params: CcittParams,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    decode_ccitt_with_consumed(input, params, max_output).map(|(out, _)| out)
}

/// Decodes a JBIG2 embedded ITU-T T.6 MMR (Group 4 2D) stream with `1 = black` polarity,
/// returning `(decoded_bytes, bytes_consumed)`.
pub(crate) fn decode_ccitt_g4_mmr(
    input: &[u8],
    width: usize,
    height: usize,
    max_output: usize,
) -> Result<(Vec<u8>, usize), PdfError> {
    decode_ccitt_with_consumed(
        input,
        CcittParams {
            k: -1,
            end_of_line: false,
            encoded_byte_align: false,
            columns: width,
            rows: height,
            end_of_block: true,
            black_is_1: true,
        },
        max_output,
    )
}

/// Decodes an ISO 32000-1 §7.4.4 `/LZWDecode` stream (MSB-first 9..=12-bit variable codes).
pub fn decode_lzw(
    raw: &[u8],
    early_change: u8,
    predictor: Option<PredictorParams>,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    const CLEAR: u16 = 256;
    const EOD: u16 = 257;
    const MAX_TABLE: usize = 4096;

    let early = if early_change == 0 { 0usize } else { 1usize };
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    let mut pos = 0usize;
    let mut code_size = 9usize;

    // Flat dictionary: `(prefix_idx_or_u16_max, byte)`.
    let mut prefixes = vec![u16::MAX; MAX_TABLE];
    let mut last_byte = vec![0u8; MAX_TABLE];
    let mut next_code = 258usize;
    for b in 0..256u16 {
        last_byte[b as usize] = b as u8;
    }

    let mut out = Vec::new();
    let mut stack = Vec::with_capacity(64);
    let mut prev_code: Option<u16> = None;

    loop {
        while bits < code_size {
            let Some(&b) = raw.get(pos) else {
                break;
            };
            pos += 1;
            bit_buf = (bit_buf << 8) | u64::from(b);
            bits += 8;
        }
        if bits < code_size {
            break;
        }
        bits -= code_size;
        let code = ((bit_buf >> bits) & ((1u64 << code_size) - 1)) as u16;
        bit_buf &= (1u64 << bits) - 1;

        if code == EOD {
            break;
        }
        if code == CLEAR {
            code_size = 9;
            next_code = 258;
            prev_code = None;
            continue;
        }

        let code_idx = code as usize;
        let first_b = if code_idx < next_code {
            stack.clear();
            let mut cur = code;
            let mut steps = 0usize;
            while cur != u16::MAX && steps <= MAX_TABLE {
                stack.push(last_byte[cur as usize]);
                cur = prefixes[cur as usize];
                steps += 1;
            }
            if steps > MAX_TABLE {
                return Err(PdfError::FilterError("corrupt lzw dictionary cycle"));
            }
            let fb = *stack.last().unwrap_or(&0);
            if out.len().saturating_add(stack.len()) > max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            for &b in stack.iter().rev() {
                out.push(b);
            }
            fb
        } else if code_idx == next_code
            && let Some(prev) = prev_code
        {
            stack.clear();
            let mut cur = prev;
            let mut steps = 0usize;
            while cur != u16::MAX && steps <= MAX_TABLE {
                stack.push(last_byte[cur as usize]);
                cur = prefixes[cur as usize];
                steps += 1;
            }
            if steps > MAX_TABLE {
                return Err(PdfError::FilterError("corrupt lzw dictionary cycle"));
            }
            let fb = *stack.last().unwrap_or(&0);
            if out.len().saturating_add(stack.len() + 1) > max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            for &b in stack.iter().rev() {
                out.push(b);
            }
            out.push(fb);
            fb
        } else {
            return Err(PdfError::FilterError("invalid lzw code"));
        };

        if let Some(prev) = prev_code
            && next_code < MAX_TABLE
        {
            prefixes[next_code] = prev;
            last_byte[next_code] = first_b;
            next_code += 1;
            if code_size < 12 && next_code >= (1usize << code_size) - early {
                code_size += 1;
            }
        }
        prev_code = Some(code);
    }

    if let Some(p) = predictor {
        decode_predictor_in_place(&mut out, p)?;
    }
    Ok(out)
}

/// Decodes a single PDF stream filter with optional decode parameters, enforcing `max_output`.
#[inline(never)]
pub fn decode_filter(
    filter: StreamFilter,
    raw: &[u8],
    parms: FilterDecodeParms,
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    match filter {
        StreamFilter::FlateDecode => match parms {
            FilterDecodeParms::None => decode_flate_stream(raw, None, max_output),
            FilterDecodeParms::Predictor(p) => decode_flate_stream(raw, Some(p), max_output),
            FilterDecodeParms::Ccitt(_) | FilterDecodeParms::Lzw(_) => {
                Err(PdfError::FilterError("invalid decode parms for flate"))
            }
        },
        StreamFilter::LzwDecode => match parms {
            FilterDecodeParms::None => decode_lzw(raw, 1, None, max_output),
            FilterDecodeParms::Lzw(p) => decode_lzw(raw, p.early_change, p.predictor, max_output),
            FilterDecodeParms::Predictor(p) => decode_lzw(raw, 1, Some(p), max_output),
            FilterDecodeParms::Ccitt(_) => {
                Err(PdfError::FilterError("invalid decode parms for lzw"))
            }
        },
        StreamFilter::AsciiHexDecode => match parms {
            FilterDecodeParms::None => decode_ascii_hex(raw, max_output),
            _ => Err(PdfError::FilterError(
                "decode parms not supported for asciihex",
            )),
        },
        StreamFilter::Ascii85Decode => match parms {
            FilterDecodeParms::None => decode_ascii85(raw, max_output),
            _ => Err(PdfError::FilterError(
                "decode parms not supported for ascii85",
            )),
        },
        StreamFilter::RunLengthDecode => match parms {
            FilterDecodeParms::None => decode_run_length(raw, max_output),
            _ => Err(PdfError::FilterError(
                "decode parms not supported for runlength",
            )),
        },
        StreamFilter::CcittFaxDecode => match parms {
            FilterDecodeParms::None => decode_ccitt_fax(raw, CcittParams::default(), max_output),
            FilterDecodeParms::Ccitt(p) => decode_ccitt_fax(raw, p, max_output),
            FilterDecodeParms::Predictor(_) | FilterDecodeParms::Lzw(_) => {
                Err(PdfError::FilterError("invalid decode parms for ccitt"))
            }
        },
        StreamFilter::DctDecode => match parms {
            FilterDecodeParms::None => {
                crate::jpeg::decode_jpeg(raw, max_output).map(|img| img.data)
            }
            _ => Err(PdfError::FilterError("decode parms not supported for dct")),
        },
        StreamFilter::Jbig2Decode => crate::jbig2::decode_jbig2(&[], raw, max_output),
    }
}

/// Sequentially decodes a pipeline of PDF stream filters, enforcing `max_output` at each stage.
pub fn decode_filter_chain(
    filters: &[(StreamFilter, FilterDecodeParms)],
    raw: &[u8],
    max_output: usize,
) -> Result<Vec<u8>, PdfError> {
    if filters.is_empty() {
        if raw.len() > max_output {
            return Err(PdfError::OutputLimitExceeded);
        }
        return Ok(raw.to_vec());
    }

    let mut buf = decode_filter(filters[0].0, raw, filters[0].1, max_output)?;
    for &(filter, parms) in &filters[1..] {
        buf = decode_filter(filter, &buf, parms, max_output)?;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u64,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn push_bits(&mut self, val: u32, n: u8) {
            self.cur |= (val as u64) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.bytes.push((self.cur & 0xFF) as u8);
                self.cur >>= 8;
                self.bits -= 8;
            }
        }

        fn push_canonical(&mut self, code: u16, len: u8) {
            let rev = code.reverse_bits() >> (16 - len);
            self.push_bits(rev as u32, len);
        }

        fn align(&mut self) {
            if self.bits > 0 {
                self.bytes.push((self.cur & 0xFF) as u8);
                self.cur = 0;
                self.bits = 0;
            }
        }

        fn push_bytes_aligned(&mut self, data: &[u8]) {
            self.align();
            self.bytes.extend_from_slice(data);
        }

        fn finish_zlib(mut self, payload: &[u8]) -> Vec<u8> {
            self.align();
            let mut out = vec![0x78, 0x9C];
            out.extend_from_slice(&self.bytes);
            out.extend_from_slice(&adler32(payload).to_be_bytes());
            out
        }
    }

    struct MsbBitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits: u8,
    }

    impl MsbBitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn push_bits(&mut self, val: u16, len: u8) {
            for i in (0..len).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }

        fn align(&mut self) {
            if self.bits > 0 {
                self.cur <<= 8 - self.bits;
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }

        fn push_white_run(&mut self, mut run: usize) {
            while run >= 2560 {
                let e = CCITT_WHITE_TABLE.iter().find(|c| c.run == 2560).unwrap();
                self.push_bits(e.code, e.len);
                run -= 2560;
            }
            if run >= 64 {
                let makeup = (run / 64) * 64;
                let e = CCITT_WHITE_TABLE
                    .iter()
                    .find(|c| c.run as usize == makeup)
                    .unwrap();
                self.push_bits(e.code, e.len);
                run -= makeup;
            }
            let e = CCITT_WHITE_TABLE
                .iter()
                .find(|c| c.run as usize == run)
                .unwrap();
            self.push_bits(e.code, e.len);
        }

        fn push_black_run(&mut self, mut run: usize) {
            while run >= 2560 {
                let e = CCITT_BLACK_TABLE.iter().find(|c| c.run == 2560).unwrap();
                self.push_bits(e.code, e.len);
                run -= 2560;
            }
            if run >= 64 {
                let makeup = (run / 64) * 64;
                let e = CCITT_BLACK_TABLE
                    .iter()
                    .find(|c| c.run as usize == makeup)
                    .unwrap();
                self.push_bits(e.code, e.len);
                run -= makeup;
            }
            let e = CCITT_BLACK_TABLE
                .iter()
                .find(|c| c.run as usize == run)
                .unwrap();
            self.push_bits(e.code, e.len);
        }

        fn push_eol(&mut self) {
            self.push_bits(0b0000_0000_0001, 12);
        }

        fn finish(mut self) -> Vec<u8> {
            self.align();
            self.bytes
        }
    }

    fn encode_stored_zlib(data: &[u8]) -> Vec<u8> {
        let mut bw = BitWriter::new();
        let mut pos = 0usize;
        if data.is_empty() {
            bw.push_bits(1, 1);
            bw.push_bits(0, 2);
            bw.push_bytes_aligned(&[0, 0, 0xFF, 0xFF]);
        } else {
            while pos < data.len() {
                let chunk_len = (data.len() - pos).min(65535);
                let is_last = pos + chunk_len == data.len();
                bw.push_bits(u32::from(is_last), 1);
                bw.push_bits(0, 2);
                let len_u16 = chunk_len as u16;
                let nlen_u16 = !len_u16;
                bw.push_bytes_aligned(&len_u16.to_le_bytes());
                bw.push_bytes_aligned(&nlen_u16.to_le_bytes());
                bw.push_bytes_aligned(&data[pos..pos + chunk_len]);
                pos += chunk_len;
            }
        }
        bw.finish_zlib(data)
    }

    fn fixed_code(sym: u16) -> (u16, u8) {
        match sym {
            0..=143 => (0b0011_0000 + sym, 8),
            144..=255 => (0b1_1001_0000 + (sym - 144), 9),
            256..=279 => (sym - 256, 7),
            280..=287 => (0b1100_0000 + (sym - 280), 8),
            _ => unreachable!(),
        }
    }

    #[test]
    fn test_stored_block() {
        let msg = b"Hello zero-dependency zlib stored block!";
        let z = encode_stored_zlib(msg);
        let dec = decompress_zlib(&z, 1024).unwrap();
        assert_eq!(dec, msg);
        assert_eq!(decompress_zlib_scalar(&z, 1024).unwrap(), msg);
        assert_eq!(decompress_zlib_wide_scalar(&z, 1024).unwrap(), msg);
    }

    #[test]
    fn test_fixed_huffman_and_rle_overlap() {
        let expected = b"ABBBBBBBBBB";
        let mut bw = BitWriter::new();
        bw.push_bits(1, 1); // bfinal
        bw.push_bits(1, 2); // btype = fixed
        let (c, l) = fixed_code(b'A' as u16);
        bw.push_canonical(c, l);
        let (c, l) = fixed_code(b'B' as u16);
        bw.push_canonical(c, l);
        let (c, l) = fixed_code(263);
        bw.push_canonical(c, l);
        bw.push_canonical(0, 5);
        let (c, l) = fixed_code(256);
        bw.push_canonical(c, l);

        let z = bw.finish_zlib(expected);
        assert_eq!(decompress_zlib(&z, 1024).unwrap(), expected);
        assert_eq!(decompress_zlib_scalar(&z, 1024).unwrap(), expected);
        assert_eq!(decompress_zlib_bmi2(&z, 1024).unwrap(), expected);
    }

    #[test]
    fn test_dynamic_huffman_empty_dist_and_cross_hlit_repeat() {
        let mut bw = BitWriter::new();
        bw.push_bits(1, 1); // bfinal
        bw.push_bits(2, 2); // btype = dynamic
        bw.push_bits(29, 5); // HLIT = 257 + 29 = 286
        bw.push_bits(0, 5); // HDIST = 1
        bw.push_bits(14, 4); // HCLEN = 18

        for &sym in &CL_ORDER[..18] {
            let len = match sym {
                1 | 18 => 1,
                _ => 0,
            };
            bw.push_bits(len, 3);
        }
        bw.push_canonical(1, 1);
        bw.push_bits(54, 7);
        bw.push_canonical(0, 1);
        bw.push_canonical(1, 1);
        bw.push_bits(127, 7);
        bw.push_canonical(1, 1);
        bw.push_bits(52 - 11, 7);
        bw.push_canonical(0, 1);
        bw.push_canonical(1, 1);
        bw.push_bits(19, 7);

        bw.push_canonical(0, 1);
        bw.push_canonical(0, 1);
        bw.push_canonical(0, 1);
        bw.push_canonical(1, 1);

        let expected = b"AAA";
        let z = bw.finish_zlib(expected);
        assert_eq!(decompress_zlib(&z, 64).unwrap(), expected);
        assert_eq!(decompress_zlib_scalar(&z, 64).unwrap(), expected);
        assert_eq!(decompress_zlib_wide_scalar(&z, 64).unwrap(), expected);
    }

    #[test]
    fn test_dynamic_huffman_single_symbol_dist_tree() {
        let mut bw = BitWriter::new();
        bw.push_bits(1, 1);
        bw.push_bits(2, 2);
        bw.push_bits(1, 5); // HLIT = 258
        bw.push_bits(0, 5); // HDIST = 1
        bw.push_bits(14, 4); // HCLEN = 18

        for &sym in &CL_ORDER[..18] {
            let len = match sym {
                0 | 1 | 2 | 18 => 2,
                _ => 0,
            };
            bw.push_bits(len, 3);
        }
        bw.push_canonical(0b11, 2);
        bw.push_bits(65 - 11, 7);
        bw.push_canonical(0b10, 2);
        bw.push_canonical(0b11, 2);
        bw.push_bits(127, 7);
        bw.push_canonical(0b11, 2);
        bw.push_bits(52 - 11, 7);
        bw.push_canonical(0b10, 2);
        bw.push_canonical(0b01, 2);
        bw.push_canonical(0b01, 2);

        bw.push_canonical(0b10, 2); // 'A'
        bw.push_canonical(0b0, 1); // len 3
        bw.push_canonical(0b0, 1); // dist 1
        bw.push_canonical(0b11, 2); // EOB

        let expected = b"AAAA";
        let z = bw.finish_zlib(expected);
        assert_eq!(decompress_zlib(&z, 64).unwrap(), expected);
        assert_eq!(decompress_zlib_scalar(&z, 64).unwrap(), expected);
        assert_eq!(decompress_zlib_wide_scalar(&z, 64).unwrap(), expected);
    }

    #[test]
    fn test_adler32_mismatch_and_output_limit() {
        let msg = b"0123456789";
        let mut z = encode_stored_zlib(msg);
        assert_eq!(decompress_zlib(&z, 5), Err(PdfError::OutputLimitExceeded));
        assert_eq!(
            decompress_zlib_scalar(&z, 5),
            Err(PdfError::OutputLimitExceeded)
        );
        let last = z.len() - 1;
        z[last] ^= 0x01;
        assert_eq!(
            decompress_zlib(&z, 100),
            Err(PdfError::InflateError("adler32 mismatch"))
        );
        assert_eq!(
            decompress_zlib_scalar(&z, 100),
            Err(PdfError::InflateError("adler32 mismatch"))
        );
    }

    #[test]
    fn test_tiff_predictor_2() {
        let original = [10u8, 20, 30, 40, 50, 60, 5, 10, 15, 25, 35, 45];
        let mut encoded = Vec::new();
        for row in original.as_chunks::<6>().0 {
            encoded.push(row[0]);
            encoded.push(row[1]);
            for i in 2..6 {
                encoded.push(row[i].wrapping_sub(row[i - 2]));
            }
        }
        let params = PredictorParams {
            predictor: 2,
            columns: 3,
            colors: 2,
            bits_per_component: 8,
        };
        let decoded = decode_predictor(&encoded, params).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_png_predictors_all_five_filters() {
        let rows: [[u8; 8]; 5] = [
            [10, 20, 30, 40, 50, 60, 70, 80],
            [15, 25, 35, 45, 55, 65, 75, 85],
            [20, 30, 40, 50, 60, 70, 80, 90],
            [22, 33, 44, 55, 66, 77, 88, 99],
            [12, 24, 36, 48, 60, 72, 84, 96],
        ];
        let bpp = 2usize;
        let row_bytes = 8usize;
        let mut encoded = Vec::new();

        for (r, row) in rows.iter().enumerate() {
            let filter = r as u8;
            encoded.push(filter);
            for i in 0..row_bytes {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                let up = if r > 0 { rows[r - 1][i] } else { 0 };
                let up_left = if r > 0 && i >= bpp {
                    rows[r - 1][i - bpp]
                } else {
                    0
                };
                let pred = match filter {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => ((left as u16 + up as u16) >> 1) as u8,
                    4 => paeth_predictor(left, up, up_left),
                    _ => unreachable!(),
                };
                encoded.push(row[i].wrapping_sub(pred));
            }
        }

        let params = PredictorParams {
            predictor: 15,
            columns: 4,
            colors: 2,
            bits_per_component: 8,
        };
        let decoded = decode_predictor(&encoded, params).unwrap();
        let expected: Vec<u8> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        assert_eq!(decoded, expected);

        encoded[0] = 5;
        assert_eq!(
            decode_predictor(&encoded, params),
            Err(PdfError::UnsupportedPredictor)
        );
    }

    #[test]
    fn test_differential_bmi2_vs_scalar_slow_codes_and_multi_kb_lz77() {
        // Build a dynamic Huffman stream containing 15-bit codes (exercising `decode_slow`),
        // `distance = 1` RLE, `distance >= copy_len` fast copy, and overlapping `1 < distance < copy_len` copy,
        // producing > 4 KB of output.
        //
        // Litlen code lengths:
        // - 65 ('A'): len 1 (code 0)
        // - 66 ('B'): len 2 (code 10)
        // - 67 ('C'): len 3 (code 110)
        // - 285 (len=258): len 4 (code 1110)
        // - 256 (EOB): len 15 (code 1111_0000_0000_000)
        // - 257 (len=3): len 15 (code 1111_0000_0000_001)
        // Wait: 1/2 + 1/4 + 1/8 + 1/16 + 2/32768 <= 1 (valid under-subscribed tree!).
        // Dist code lengths:
        // - dist_sym 0 (dist=1): len 1 (code 0)
        // - dist_sym 3 (dist=4): len 14 (code 1_0000_0000_0000_0)
        // - dist_sym 8 (dist=17..24, 3 extra): len 15 (code 1_0000_0000_0000_10)
        // - dist_sym 16 (dist=257..384, 7 extra): len 15 (code 1_0000_0000_0000_11)
        let mut litlen_lens = [0u8; 286];
        litlen_lens[65] = 1;
        litlen_lens[66] = 2;
        litlen_lens[67] = 3;
        litlen_lens[285] = 4;
        litlen_lens[256] = 15;
        litlen_lens[257] = 15;

        let mut dist_lens = [0u8; 17];
        dist_lens[0] = 1;
        dist_lens[3] = 14;
        dist_lens[8] = 15;
        dist_lens[16] = 15;

        // Encode CL lengths directly (only lengths 0, 1, 2, 3, 4, 14, 15, plus repeat 18 for zeros).
        let mut bw = BitWriter::new();
        bw.push_bits(1, 1); // bfinal
        bw.push_bits(2, 2); // btype = dynamic
        bw.push_bits(29, 5); // HLIT = 286
        bw.push_bits(16, 5); // HDIST = 17
        bw.push_bits(15, 4); // HCLEN = 19

        // CL tree with 8 symbols of length 3 (0, 1, 2, 3, 4, 14, 15, 18).
        for &sym in &CL_ORDER[..19] {
            let len = match sym {
                0 | 1 | 2 | 3 | 4 | 14 | 15 | 18 => 3,
                _ => 0,
            };
            bw.push_bits(len, 3);
        }
        let cl_code = |s: u16| -> (u16, u8) {
            match s {
                0 => (0b000, 3),
                1 => (0b001, 3),
                2 => (0b010, 3),
                3 => (0b011, 3),
                4 => (0b100, 3),
                14 => (0b101, 3),
                15 => (0b110, 3),
                18 => (0b111, 3),
                _ => unreachable!(),
            }
        };

        let mut combined = [0u8; 286 + 17];
        combined[..286].copy_from_slice(&litlen_lens);
        combined[286..].copy_from_slice(&dist_lens);

        let mut idx = 0usize;
        while idx < combined.len() {
            if combined[idx] == 0 {
                let mut run = 0usize;
                while idx + run < combined.len() && combined[idx + run] == 0 && run < 138 {
                    run += 1;
                }
                if run >= 11 {
                    let (c, l) = cl_code(18);
                    bw.push_canonical(c, l);
                    bw.push_bits((run - 11) as u32, 7);
                    idx += run;
                } else {
                    let (c, l) = cl_code(0);
                    bw.push_canonical(c, l);
                    idx += 1;
                }
            } else {
                let (c, l) = cl_code(combined[idx] as u16);
                bw.push_canonical(c, l);
                idx += 1;
            }
        }

        // Canonical codes for litlen:
        // 65 (len 1): 0
        // 66 (len 2): 10
        // 67 (len 3): 110
        // 285 (len 4): 1110
        // 256 (len 15): 0b1111_0000_0000_000
        // 257 (len 15): 0b1111_0000_0000_001
        // Canonical codes for dist:
        // 0 (len 1): 0
        // 3 (len 14): 0b10_0000_0000_0000
        // 8 (len 15): 0b10_0000_0000_0001_0
        // 15 (len 15): 0b10_0000_0000_0001_1
        let mut expected = Vec::new();

        // Emit 'A', then distance=1 RLE len=258 -> 259 'A's
        bw.push_canonical(0, 1);
        expected.push(b'A');
        bw.push_canonical(0b1110, 4); // len 258
        bw.push_canonical(0, 1); // dist 1
        expected.resize(expected.len() + 258, b'A');

        // Emit "BCBC" then overlapping copy distance=4 (14-bit slow code!) len=258
        bw.push_canonical(0b10, 2); // 'B'
        bw.push_canonical(0b110, 3); // 'C'
        bw.push_canonical(0b10, 2); // 'B'
        bw.push_canonical(0b110, 3); // 'C'
        expected.extend_from_slice(b"BCBC");
        bw.push_canonical(0b1110, 4); // len 258
        bw.push_canonical(0b10_0000_0000_0000, 14); // dist 4 (14-bit slow code)
        for _ in 0..258 {
            let b = expected[expected.len() - 4];
            expected.push(b);
        }

        // Emit 16 repeats of distance=300 (15-bit slow code + 7 extra bits) len=258 (> 4 KB!)
        for _ in 0..16 {
            bw.push_canonical(0b1110, 4); // len 258
            bw.push_canonical(0b100_0000_0000_0011, 15); // dist_sym 16 (base 257, extra 7)
            bw.push_bits(43, 7); // 257 + 43 = 300
            let start = expected.len() - 300;
            expected.extend_from_within(start..start + 258);
        }

        // Exercise 15-bit litlen slow code (257, len=3) + 15-bit dist slow code (sym 8, dist=20)
        bw.push_canonical(0b111_1000_0000_0001, 15); // len 3
        bw.push_canonical(0b100_0000_0000_0010, 15); // dist_sym 8 (base 17, extra 3)
        bw.push_bits(3, 3); // 17 + 3 = 20
        let start = expected.len() - 20;
        expected.extend_from_within(start..start + 3);

        // EOB (15-bit slow code 256)
        bw.push_canonical(0b111_1000_0000_0000, 15);

        assert!(expected.len() > 4096);
        let z = bw.finish_zlib(&expected);

        let dec_scalar = decompress_zlib_scalar(&z, 16384).unwrap();
        let dec_wide = decompress_zlib_wide_scalar(&z, 16384).unwrap();
        let dec_bmi2 = decompress_zlib_bmi2(&z, 16384).unwrap();

        assert_eq!(dec_scalar, expected);
        assert_eq!(dec_wide, expected);
        assert_eq!(dec_bmi2, expected);
    }

    #[test]
    fn test_ascii_hex_decode() {
        assert_eq!(decode_ascii_hex(b"48 65 6C 6C\n6F>", 64).unwrap(), b"Hello");
        // Odd trailing nibble padded with low zero: 'A' -> 0xA0
        assert_eq!(decode_ascii_hex(b"41A>", 64).unwrap(), [0x41, 0xA0]);
        assert_eq!(
            decode_ascii_hex(b"4G>", 64),
            Err(PdfError::FilterError("invalid asciihex digit"))
        );
        assert_eq!(
            decode_ascii_hex(b"4142>", 1),
            Err(PdfError::OutputLimitExceeded)
        );
    }

    #[test]
    fn test_ascii85_decode() {
        // "Man " -> "9jqo^"
        assert_eq!(decode_ascii85(b"9jqo^~>", 64).unwrap(), b"Man ");
        // 'z' shortcut -> 4 zero bytes
        assert_eq!(decode_ascii85(b"z\n9jqo^~>", 64).unwrap(), b"\0\0\0\0Man ");
        // Partial tuple of length 2 ("rr" -> [0xFF])
        assert_eq!(decode_ascii85(b"rr~>", 64).unwrap(), [0xFF]);
        // Partial tuple of length 4 ("9jqo" -> "Man")
        assert_eq!(decode_ascii85(b"9jqo~>", 64).unwrap(), b"Man");
        // Reject lone '~'
        assert!(matches!(
            decode_ascii85(b"9jqo^~", 64),
            Err(PdfError::FilterError(_))
        ));
        // Reject 'z' mid-group
        assert!(matches!(
            decode_ascii85(b"9z~>", 64),
            Err(PdfError::FilterError(_))
        ));
        // Reject partial tuple of length 1
        assert!(matches!(
            decode_ascii85(b"9~>", 64),
            Err(PdfError::FilterError(_))
        ));
        // Reject u32 overflow ("s8W-\"" = 2^32)
        assert!(matches!(
            decode_ascii85(b"s8W-\"~>", 64),
            Err(PdfError::FilterError(_))
        ));
        assert_eq!(
            decode_ascii85(b"z~>", 3),
            Err(PdfError::OutputLimitExceeded)
        );
    }

    #[test]
    fn test_run_length_decode() {
        // Copy 3 ("ABC"), repeat 'X' 4 times (257 - 253 = 4), EOD (128), trailing ignored
        let input = [2, b'A', b'B', b'C', 253, b'X', 128, 0, b'Z'];
        assert_eq!(decode_run_length(&input, 64).unwrap(), b"ABCXXXX");
        assert_eq!(
            decode_run_length(&[2, b'A'], 64),
            Err(PdfError::UnexpectedEof)
        );
        assert_eq!(decode_run_length(&[253], 64), Err(PdfError::UnexpectedEof));
        assert_eq!(
            decode_run_length(&input, 5),
            Err(PdfError::OutputLimitExceeded)
        );
    }

    #[test]
    fn test_lzw_decode_early_change_1_and_0() {
        // Encode b"ABABAB" in MSB-first 9-bit LZW: Clear(256), 'A'(65), 'B'(66), 258("AB"), 258("AB"), EOD(257).
        let mut w = MsbBitWriter::new();
        for &code in &[256u16, 65, 66, 258, 258, 257] {
            w.push_bits(code, 9);
        }
        let encoded = w.finish();
        assert_eq!(decode_lzw(&encoded, 1, None, 64).unwrap(), b"ABABAB");
        assert_eq!(decode_lzw(&encoded, 0, None, 64).unwrap(), b"ABABAB");
        assert_eq!(
            decode_lzw(&encoded, 1, None, 4),
            Err(PdfError::OutputLimitExceeded)
        );
    }

    #[test]
    fn test_ccitt_g3_1d_makeup_eol_and_black_is_1() {
        // Encode 2 rows of 160 columns:
        // Row 0: 70 white + 90 black (uses white makeup 64 + 6, black makeup 64 + 26)
        // Row 1: 0 white + 160 black (uses white term 0, black makeup 128 + 32)
        let mut w = MsbBitWriter::new();
        w.push_eol();
        w.push_white_run(70);
        w.push_black_run(90);
        w.push_eol();
        w.push_white_run(0);
        w.push_black_run(160);
        // RTC (2+ EOLs)
        w.push_eol();
        w.push_eol();
        let encoded = w.finish();

        let params_b1 = CcittParams {
            k: 0,
            end_of_line: true,
            encoded_byte_align: false,
            columns: 160,
            rows: 0,
            end_of_block: true,
            black_is_1: true,
        };
        let dec_b1 = decode_ccitt_fax(&encoded, params_b1, 1024).unwrap();
        assert_eq!(dec_b1.len(), 40);
        // Row 0: first 70 bits = 0 (8 bytes 0x00, 6 bits 0 + 2 bits 1 = 0x03), remaining 11 bytes 0xFF
        assert!(dec_b1[..8].iter().all(|&b| b == 0x00));
        assert_eq!(dec_b1[8], 0x03);
        assert!(dec_b1[9..20].iter().all(|&b| b == 0xFF));
        // Row 1: all 160 pixels black = 0xFF
        assert!(dec_b1[20..40].iter().all(|&b| b == 0xFF));

        // Default black_is_1 = false: bitwise inverted (1 = white, 0 = black)
        let params_b0 = CcittParams {
            black_is_1: false,
            ..params_b1
        };
        let dec_b0 = decode_ccitt_fax(&encoded, params_b0, 1024).unwrap();
        for (a, b) in dec_b1.iter().zip(dec_b0.iter()) {
            assert_eq!(a ^ b, 0xFF);
        }
    }

    #[test]
    fn test_ccitt_g4_2d_modes_and_eofb() {
        // 16 columns, 3 rows:
        // Ref (imaginary): all white [0..16]
        // Row 0: Horizontal (0 white, 6 black) + V(0) (remaining 10 white) => 11111100 00000000 (0xFC, 0x00)
        // Row 1: Pass (b1=0, b2=6 -> stays white 0..6), Horizontal (2 white, 4 black -> 6..8 white, 8..12 black),
        //        V(0) (b1=16 -> 12..16 white) => 00000000 11110000 (0x00, 0xF0)
        // Row 2: V_L(1) (b1=8 -> a1=7, white 0..7), V_R(2) (b1=12 -> a1=14, black 7..14),
        //        V(0) (b1=16 -> white 14..16) => 00000001 11111100 (0x01, 0xFC)
        let mut w = MsbBitWriter::new();
        // Row 0: H(0, 6) + V(0)
        w.push_bits(0b001, 3); // Horizontal
        w.push_white_run(0);
        w.push_black_run(6);
        w.push_bits(0b1, 1); // V(0)
        // Row 1: P + H(2, 4) + V(0)
        w.push_bits(0b0001, 4); // Pass
        w.push_bits(0b001, 3); // Horizontal
        w.push_white_run(2);
        w.push_black_run(4);
        w.push_bits(0b1, 1); // V(0)
        // Row 2: V_L(1) + V_R(2) + V(0)
        w.push_bits(0b010, 3); // V_L(1)
        w.push_bits(0b000011, 6); // V_R(2)
        w.push_bits(0b1, 1); // V(0)
        // EOFB (2 * EOL)
        w.push_eol();
        w.push_eol();
        let encoded = w.finish();

        let params = CcittParams {
            k: -1,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 16,
            rows: 0,
            end_of_block: true,
            black_is_1: true,
        };
        let dec = decode_ccitt_fax(&encoded, params, 1024).unwrap();
        assert_eq!(dec, vec![0xFC, 0x00, 0x00, 0xF0, 0x01, 0xFC]);

        // Mixed G3 2D (k > 0) and zero columns must be rejected.
        assert_eq!(
            decode_ccitt_fax(&encoded, CcittParams { k: 2, ..params }, 1024),
            Err(PdfError::UnsupportedFilter)
        );
        assert_eq!(
            decode_ccitt_fax(
                &encoded,
                CcittParams {
                    columns: 0,
                    ..params
                },
                1024
            ),
            Err(PdfError::FilterError("invalid ccitt columns"))
        );
    }

    #[test]
    fn test_filter_chain_ascii85_to_flate() {
        let msg = b"Filter chain ASCII85 -> FlateDecode works!";
        let z = encode_stored_zlib(msg);

        // Encode `z` as ASCII85
        let mut a85 = Vec::new();
        for chunk in z.chunks(4) {
            if chunk.len() == 4 {
                let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if v == 0 {
                    a85.push(b'z');
                } else {
                    let mut x = v;
                    let mut digs = [0u8; 5];
                    for d in digs.iter_mut().rev() {
                        *d = (x % 85) as u8 + b'!';
                        x /= 85;
                    }
                    a85.extend_from_slice(&digs);
                }
            } else {
                let mut padded = [0u8; 4];
                padded[..chunk.len()].copy_from_slice(chunk);
                let mut x = u32::from_be_bytes(padded);
                let mut digs = [0u8; 5];
                for d in digs.iter_mut().rev() {
                    *d = (x % 85) as u8 + b'!';
                    x /= 85;
                }
                a85.extend_from_slice(&digs[..chunk.len() + 1]);
            }
        }
        a85.extend_from_slice(b"~>");

        let chain = [
            (StreamFilter::Ascii85Decode, FilterDecodeParms::None),
            (StreamFilter::FlateDecode, FilterDecodeParms::None),
        ];
        let dec = decode_filter_chain(&chain, &a85, 4096).unwrap();
        assert_eq!(dec, msg);

        // Empty filter chain copies raw within max_output
        assert_eq!(decode_filter_chain(&[], b"raw", 10).unwrap(), b"raw");
        assert_eq!(
            decode_filter_chain(&[], b"raw", 2),
            Err(PdfError::OutputLimitExceeded)
        );
    }

    #[test]
    fn test_ccitt_many_leading_zero_bytes_no_panic() {
        // 16 zero bytes (128 fill zeros) followed by `1` bit to terminate EOL, then EOF.
        let mut data = vec![0u8; 16];
        data.push(0x80);
        let params = CcittParams {
            k: -1,
            columns: 8,
            rows: 0,
            end_of_block: true,
            ..CcittParams::default()
        };
        let out = decode_ccitt_fax(&data, params, 1024).unwrap();
        assert!(out.is_empty());

        // Over 1024 fill zeros returns FilterError instead of panicking or being swallowed.
        let too_many_zeros = vec![0u8; 140];
        assert_eq!(
            decode_ccitt_fax(&too_many_zeros, params, 1024),
            Err(PdfError::FilterError("excessive ccitt fill zeros"))
        );
    }

    #[test]
    fn test_tiff_predictor_2_bpc_1_2_4_16() {
        // bpc = 1, 1 color, 10 columns (row_bytes = 2)
        // Row 0: [1,0,1,1,0,0,1,0, 1,0] -> packed [0b10110010, 0b10000000]
        let orig1 = vec![0b1011_0010u8, 0b1000_0000];
        // Horizontal differencing mod 2 (XOR): [1,1,1,0,1,0,1,1, 1,1]
        let enc1 = vec![0b1110_1011u8, 0b1100_0000];
        let dec1 = decode_predictor(
            &enc1,
            PredictorParams {
                predictor: 2,
                columns: 10,
                colors: 1,
                bits_per_component: 1,
            },
        )
        .unwrap();
        assert_eq!(dec1, orig1);

        // bpc = 2, 1 color, 4 columns (row_bytes = 1)
        // Samples: [1, 3, 2, 0] -> diffs mod 4: [1, 2, 3, 2]
        let orig2 = vec![(1 << 6) | (3 << 4) | (2 << 2)];
        let enc2 = vec![(1 << 6) | (2 << 4) | (3 << 2) | 2];
        let dec2 = decode_predictor(
            &enc2,
            PredictorParams {
                predictor: 2,
                columns: 4,
                colors: 1,
                bits_per_component: 2,
            },
        )
        .unwrap();
        assert_eq!(dec2, orig2);

        // bpc = 4, 3 colors (RGB), 2 columns (6 samples = 3 bytes)
        // Pixel 0: (5, 10, 15), Pixel 1: (3, 12, 2)
        // Diffs mod 16: (5, 10, 15), (14, 2, 3)
        let orig4 = vec![0x5A, 0xF3, 0xC2];
        let enc4 = vec![0x5A, 0xFE, 0x23];
        let dec4 = decode_predictor(
            &enc4,
            PredictorParams {
                predictor: 2,
                columns: 2,
                colors: 3,
                bits_per_component: 4,
            },
        )
        .unwrap();
        assert_eq!(dec4, orig4);

        // bpc = 16, 2 colors, 2 columns (row_bytes = 8)
        // Sample values: [1000, 50000, 500, 1000]
        // Diffs mod 65536: [1000, 50000, 65036, 16536]
        let orig16 = [1000u16, 50000, 500, 1000]
            .into_iter()
            .flat_map(|v| v.to_be_bytes())
            .collect::<Vec<_>>();
        let enc16 = [
            1000u16,
            50000,
            500u16.wrapping_sub(1000),
            1000u16.wrapping_sub(50000),
        ]
        .into_iter()
        .flat_map(|v| v.to_be_bytes())
        .collect::<Vec<_>>();
        let dec16 = decode_predictor(
            &enc16,
            PredictorParams {
                predictor: 2,
                columns: 2,
                colors: 2,
                bits_per_component: 16,
            },
        )
        .unwrap();
        assert_eq!(dec16, orig16);
    }

    #[test]
    fn test_png_predictors_bpc_1_4_16() {
        // bpc = 1, 1 color, 16 columns (row_bytes = 2, bpp = 1)
        let r0 = [0xAAu8, 0x55];
        let r1 = [0xF0u8, 0x0F];
        let enc1 = vec![
            1,
            r0[0],
            r0[1].wrapping_sub(r0[0]),
            2,
            r1[0].wrapping_sub(r0[0]),
            r1[1].wrapping_sub(r0[1]),
        ];
        let dec1 = decode_predictor(
            &enc1,
            PredictorParams {
                predictor: 15,
                columns: 16,
                colors: 1,
                bits_per_component: 1,
            },
        )
        .unwrap();
        assert_eq!(dec1, vec![0xAA, 0x55, 0xF0, 0x0F]);

        // bpc = 4, 3 colors, 2 columns (bits_per_pixel = 12, bpp = 2, row_bytes = 3)
        let r0 = [0x12u8, 0x34, 0x56];
        let enc4 = vec![1, r0[0], r0[1], r0[2].wrapping_sub(r0[0])];
        let dec4 = decode_predictor(
            &enc4,
            PredictorParams {
                predictor: 11,
                columns: 2,
                colors: 3,
                bits_per_component: 4,
            },
        )
        .unwrap();
        assert_eq!(dec4, r0);

        // bpc = 16, 1 color, 3 columns (bits_per_pixel = 16, bpp = 2, row_bytes = 6)
        let r0 = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06];
        let enc16 = vec![
            1,
            r0[0],
            r0[1],
            r0[2].wrapping_sub(r0[0]),
            r0[3].wrapping_sub(r0[1]),
            r0[4].wrapping_sub(r0[2]),
            r0[5].wrapping_sub(r0[3]),
        ];
        let dec16 = decode_predictor(
            &enc16,
            PredictorParams {
                predictor: 11,
                columns: 3,
                colors: 1,
                bits_per_component: 16,
            },
        )
        .unwrap();
        assert_eq!(dec16, r0);
    }

    #[test]
    fn test_decode_ccitt_with_consumed_trailing_ei() {
        // Encode 2 rows of 16 columns (G3 1D, EndOfBlock false) followed by " EI trailing".
        let mut w = MsbBitWriter::new();
        w.push_white_run(8);
        w.push_black_run(8);
        w.push_white_run(16);
        let mut stream = w.finish();
        let expected_consumed = stream.len();
        stream.extend_from_slice(b" EI trailing garbage");

        let params = CcittParams {
            k: 0,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 16,
            rows: 2,
            end_of_block: false,
            black_is_1: true,
        };
        let (decoded, consumed) = decode_ccitt_with_consumed(&stream, params, 1024).unwrap();
        assert_eq!(decoded, vec![0x00, 0xFF, 0x00, 0x00]);
        assert_eq!(consumed, expected_consumed);
        assert_eq!(&stream[consumed..consumed + 4], b" EI ");
    }
}
