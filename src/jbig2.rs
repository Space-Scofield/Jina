//! Pure-Rust ITU-T T.88 / ISO 14492 JBIG2 bi-level image decoder.
//!
//! Supports sequential and random-access streams, `/JBIG2Globals`, MQ arithmetic coding
//! (Annex E, including stripped trailing `0x7FFF` handling), standard Huffman tables
//! `B.1`–`B.15` and custom tables (segment type `53`), generic regions (`36`/`38`/`39`,
//! templates `0`–`3`, custom AT pixels, `TPGDON`, MMR via [`crate::inflate::decode_ccitt_g4_mmr`]),
//! refinement regions (`40`/`42`/`43`, templates `0`–`1`, `TPGRON`, page-bitmap refinement),
//! pattern dictionaries (`16`), halftone regions (`20`/`22`/`23`, `HSKIP`, arbitrary bpp Gray-code),
//! symbol dictionaries (`0`, arithmetic/Huffman/MMR/refinement/aggregate/context reuse),
//! text regions (`4`/`6`/`7`, all 8 `(refcorner, transposed)` combinations, signed `SBDSOFFSET`),
//! unknown-height/striped pages (`48`/`50`), and anti-bomb limits.

use crate::PdfError;
use crate::inflate::decode_ccitt_g4_mmr;

const MAX_DIM: u32 = 32_768;
const MAX_BITMAP_BYTES: usize = 32 * 1024 * 1024;
const MAX_TOTAL_ALLOC_BYTES: usize = 64 * 1024 * 1024;
const MAX_SEGMENTS: usize = 65_536;
const MAX_SYMBOLS_PER_DICT: usize = 262_144;
const MAX_TEXT_INSTANCES: usize = 1_000_000;
const MAX_HUFF_CODE_LEN: u8 = 32;

const FILE_HEADER_ID: [u8; 8] = [0x97, 0x4A, 0x42, 0x32, 0x0D, 0x0A, 0x1A, 0x0A];

/// ITU-T T.88 Table E.1 MQ-coder probability estimation state machine `(qe, nmps, nlps, switch)`.
const QE_TABLE: [(u16, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0AC1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1C01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1C01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0AC1, 31, 28, false),
    (0x09C1, 32, 29, false),
    (0x08A1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02A1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum CombOp {
    Or = 0,
    And = 1,
    Xor = 2,
    Xnor = 3,
    Replace = 4,
}

impl CombOp {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Or,
            1 => Self::And,
            2 => Self::Xor,
            3 => Self::Xnor,
            _ => Self::Replace,
        }
    }
}

struct AllocBudget {
    used: usize,
    limit: usize,
}

impl AllocBudget {
    #[inline]
    fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    #[inline]
    fn charge(&mut self, bytes: usize) -> Result<(), PdfError> {
        let next = self
            .used
            .checked_add(bytes)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if next > self.limit {
            return Err(PdfError::OutputLimitExceeded);
        }
        self.used = next;
        Ok(())
    }

    #[inline]
    fn uncharge(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }
}

/// Flat MSB-first packed bi-level bitmap (`1` = black ink, `0` = white background).
#[derive(Clone)]
struct Bitmap {
    w: u32,
    h: u32,
    stride: usize,
    data: Vec<u8>,
}

impl Bitmap {
    fn new_filled(w: u32, h: u32, fill_bit: u8) -> Result<Self, PdfError> {
        if w > MAX_DIM || h > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let stride = (w as usize).div_ceil(8);
        let bytes = stride
            .checked_mul(h as usize)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if bytes > MAX_BITMAP_BYTES {
            return Err(PdfError::OutputLimitExceeded);
        }
        let fill = if fill_bit & 1 != 0 { 0xFF } else { 0x00 };
        Ok(Self {
            w,
            h,
            stride,
            data: vec![fill; bytes],
        })
    }

    fn from_packed_collective(w: u32, h: u32, data: Vec<u8>) -> Result<Self, PdfError> {
        if h > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let stride = (w as usize).div_ceil(8);
        let needed = stride
            .checked_mul(h as usize)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if needed > MAX_BITMAP_BYTES {
            return Err(PdfError::OutputLimitExceeded);
        }
        if data.len() < needed {
            return Err(PdfError::UnexpectedEof);
        }
        let mut owned = data;
        owned.truncate(needed);
        Ok(Self {
            w,
            h,
            stride,
            data: owned,
        })
    }

    fn from_packed(w: u32, h: u32, data: Vec<u8>) -> Result<Self, PdfError> {
        if w > MAX_DIM || h > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        Self::from_packed_collective(w, h, data)
    }

    fn grow_height(&mut self, new_h: u32, fill_bit: u8) -> Result<(), PdfError> {
        if new_h <= self.h {
            return Ok(());
        }
        if new_h > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let new_bytes = self
            .stride
            .checked_mul(new_h as usize)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if new_bytes > MAX_BITMAP_BYTES {
            return Err(PdfError::OutputLimitExceeded);
        }
        let fill = if fill_bit & 1 != 0 { 0xFF } else { 0x00 };
        self.data.resize(new_bytes, fill);
        self.h = new_h;
        Ok(())
    }

    fn truncate_height(&mut self, new_h: u32) {
        if new_h < self.h {
            let bytes = self.stride.saturating_mul(new_h as usize);
            self.data.truncate(bytes);
            self.h = new_h;
        }
    }

    #[inline]
    fn get_pixel(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return 0;
        }
        let ux = x as usize;
        let uy = y as usize;
        (self.data[uy * self.stride + (ux >> 3)] >> (7 - (ux & 7))) & 1
    }

    #[inline]
    fn set_pixel(&mut self, x: u32, y: u32, val: u8) {
        let ux = x as usize;
        let uy = y as usize;
        let idx = uy * self.stride + (ux >> 3);
        let mask = 1u8 << (7 - (ux & 7));
        if val & 1 != 0 {
            self.data[idx] |= mask;
        } else {
            self.data[idx] &= !mask;
        }
    }

    fn slice_sub(&self, x0: u32, y0: u32, sw: u32, sh: u32) -> Result<Bitmap, PdfError> {
        let mut out = Bitmap::new_filled(sw, sh, 0)?;
        for ry in 0..sh {
            let sy = y0.saturating_add(ry);
            if sy >= self.h {
                break;
            }
            for rx in 0..sw {
                let sx = x0.saturating_add(rx);
                if sx >= self.w {
                    break;
                }
                let p = self.get_pixel(sx as i32, sy as i32);
                if p != 0 {
                    out.set_pixel(rx, ry, 1);
                }
            }
        }
        Ok(out)
    }

    fn compose(&mut self, src: &Bitmap, dst_x: i32, dst_y: i32, op: CombOp) {
        if self.w == 0 || self.h == 0 || src.w == 0 || src.h == 0 {
            return;
        }
        let x0 = dst_x.max(0);
        let y0 = dst_y.max(0);
        let x1 = dst_x.saturating_add(src.w as i32).min(self.w as i32);
        let y1 = dst_y.saturating_add(src.h as i32).min(self.h as i32);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        let width_px = (x1 - x0) as usize;
        let src_x0 = (x0 - dst_x) as usize;

        for dy in y0..y1 {
            let sy = (dy - dst_y) as usize;
            let d_row = dy as usize * self.stride;
            let s_row = sy * src.stride;

            if (x0 as usize & 7) == 0 && (src_x0 & 7) == 0 {
                let full_bytes = width_px >> 3;
                let db = x0 as usize >> 3;
                let sb = src_x0 >> 3;
                for i in 0..full_bytes {
                    let s = src.data[s_row + sb + i];
                    let d = &mut self.data[d_row + db + i];
                    *d = match op {
                        CombOp::Or => *d | s,
                        CombOp::And => *d & s,
                        CombOp::Xor => *d ^ s,
                        CombOp::Xnor => !(*d ^ s),
                        CombOp::Replace => s,
                    };
                }
                let tail_start = full_bytes << 3;
                for t in tail_start..width_px {
                    let dx = x0 as usize + t;
                    let sx = src_x0 + t;
                    let sbit = (src.data[s_row + (sx >> 3)] >> (7 - (sx & 7))) & 1;
                    let d_idx = d_row + (dx >> 3);
                    let shift = 7 - (dx & 7);
                    let dbit = (self.data[d_idx] >> shift) & 1;
                    let res = match op {
                        CombOp::Or => dbit | sbit,
                        CombOp::And => dbit & sbit,
                        CombOp::Xor => dbit ^ sbit,
                        CombOp::Xnor => (dbit ^ sbit) ^ 1,
                        CombOp::Replace => sbit,
                    };
                    if res != dbit {
                        self.data[d_idx] ^= 1u8 << shift;
                    }
                }
            } else {
                // Fast word-shifted row composition handling arbitrary bit offsets.
                let mut rem = width_px;
                let mut dx = x0 as usize;
                let mut sx = src_x0;
                while rem > 0 {
                    let d_bit = dx & 7;
                    let s_bit = sx & 7;
                    let take = rem.min(8 - d_bit);
                    let sb = s_row + (sx >> 3);
                    let s_word = if sb + 1 < s_row + src.stride {
                        u16::from_be_bytes([src.data[sb], src.data[sb + 1]])
                    } else {
                        u16::from(src.data[sb]) << 8
                    };
                    let s_aligned = ((s_word << s_bit) >> (8 + d_bit)) as u8;
                    let mask = (((1u16 << take) - 1) << (8 - d_bit - take)) as u8;
                    let d = &mut self.data[d_row + (dx >> 3)];
                    let res = match op {
                        CombOp::Or => *d | s_aligned,
                        CombOp::And => *d & s_aligned,
                        CombOp::Xor => *d ^ s_aligned,
                        CombOp::Xnor => !(*d ^ s_aligned),
                        CombOp::Replace => s_aligned,
                    };
                    *d = (*d & !mask) | (res & mask);
                    dx += take;
                    sx += take;
                    rem -= take;
                }
            }
        }
    }
}

/// ITU-T T.88 Annex E MQ arithmetic decoder with EOF `0xFF` stuffing semantics.
struct MqDecoder<'a> {
    data: &'a [u8],
    bp: usize,
    c: u32,
    a: u32,
    ct: u32,
    /// True once `bp` has moved past the last real byte of `data` (feeding virtual `0xFF`).
    eof_ff: bool,
}

impl<'a> MqDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            data,
            bp: 0,
            c: 0,
            a: 0x8000,
            ct: 0,
            eof_ff: data.is_empty(),
        };
        if !data.is_empty() {
            dec.c = u32::from(data[0]) << 16;
            dec.byte_in();
            dec.c <<= 7;
            dec.ct = dec.ct.saturating_sub(7);
        } else {
            dec.c = 0xFFFF_0000;
            dec.ct = 8;
        }
        dec
    }

    #[inline]
    fn cur_byte(&self) -> u8 {
        if self.bp < self.data.len() {
            self.data[self.bp]
        } else {
            0xFF
        }
    }

    #[inline]
    fn next_byte(&self) -> u8 {
        if self.bp + 1 < self.data.len() {
            self.data[self.bp + 1]
        } else {
            0xFF
        }
    }

    #[inline]
    fn byte_in(&mut self) {
        let b = self.cur_byte();
        if b == 0xFF {
            let b1 = self.next_byte();
            if b1 > 0x8F {
                self.c = self.c.wrapping_add(0xFF00);
                self.ct = 8;
            } else {
                self.bp += 1;
                self.c = self.c.wrapping_add(u32::from(b1) << 9);
                self.ct = 7;
            }
        } else {
            self.bp += 1;
            let b1 = self.cur_byte();
            if self.bp >= self.data.len() {
                self.eof_ff = true;
            }
            self.c = self.c.wrapping_add(u32::from(b1) << 8);
            self.ct = 8;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        loop {
            if self.ct == 0 {
                self.byte_in();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.a >= 0x8000 {
                break;
            }
        }
    }

    #[inline]
    fn decode(&mut self, cx: &mut u8) -> u32 {
        let i = usize::from(*cx >> 1);
        let mps = u32::from(*cx & 1);
        let (qe_u16, nmps, nlps, switch) = QE_TABLE[i];
        let qe = u32::from(qe_u16);

        self.a -= qe;
        let c_hi = self.c >> 16;
        let d;
        if c_hi < qe {
            // LPS exchange path
            if self.a < qe {
                self.a = qe;
                d = mps;
                *cx = (nmps << 1) | (mps as u8);
            } else {
                self.a = qe;
                d = 1 - mps;
                let new_mps = if switch { 1 - mps } else { mps };
                *cx = (nlps << 1) | (new_mps as u8);
            }
            self.renorm();
        } else {
            self.c -= qe << 16;
            if (self.a & 0x8000) == 0 {
                if self.a < qe {
                    d = 1 - mps;
                    let new_mps = if switch { 1 - mps } else { mps };
                    *cx = (nlps << 1) | (new_mps as u8);
                } else {
                    d = mps;
                    *cx = (nmps << 1) | (mps as u8);
                }
                self.renorm();
            } else {
                d = mps;
            }
        }
        d
    }

    /// ITU-T T.88 Annex A.2 arithmetic integer decoding (`None` represents OOB).
    fn decode_int(&mut self, stats: &mut [u8; 512]) -> Option<i32> {
        let mut prev = 1u32;
        let mut next_bit = |s: &mut MqDecoder<'_>, stats: &mut [u8; 512]| -> u32 {
            let d = s.decode(&mut stats[prev as usize]);
            prev = if prev < 256 {
                (prev << 1) | d
            } else {
                (((prev << 1) | d) & 511) | 256
            };
            d
        };

        let s = next_bit(self, stats);
        let v: u32 = if next_bit(self, stats) == 0 {
            let mut val = 0u32;
            for _ in 0..2 {
                val = (val << 1) | next_bit(self, stats);
            }
            val
        } else if next_bit(self, stats) == 0 {
            let mut val = 0u32;
            for _ in 0..4 {
                val = (val << 1) | next_bit(self, stats);
            }
            val + 4
        } else if next_bit(self, stats) == 0 {
            let mut val = 0u32;
            for _ in 0..6 {
                val = (val << 1) | next_bit(self, stats);
            }
            val + 20
        } else if next_bit(self, stats) == 0 {
            let mut val = 0u32;
            for _ in 0..8 {
                val = (val << 1) | next_bit(self, stats);
            }
            val + 84
        } else if next_bit(self, stats) == 0 {
            let mut val = 0u32;
            for _ in 0..12 {
                val = (val << 1) | next_bit(self, stats);
            }
            val + 340
        } else {
            let mut val = 0u32;
            for _ in 0..32 {
                val = (val << 1) | next_bit(self, stats);
            }
            val.wrapping_add(4436)
        };

        if s == 1 {
            if v == 0 {
                None
            } else {
                Some(v.wrapping_neg() as i32)
            }
        } else {
            Some(v as i32)
        }
    }

    /// ITU-T T.88 Annex A.3 arithmetic symbol ID decoding.
    fn decode_iaid(&mut self, stats: &mut [u8], code_len: u8) -> u32 {
        let mut prev = 1usize;
        for _ in 0..code_len {
            let d = self.decode(&mut stats[prev]);
            prev = (prev << 1) | (d as usize);
        }
        (prev - (1usize << code_len)) as u32
    }

    /// Conservative byte position advanced into `data` (used for unknown-length segments).
    #[inline]
    fn bytes_consumed(&self) -> usize {
        self.bp.min(self.data.len())
    }
}

/// MSB-first bit reader over a byte slice for JBIG2 Huffman decoding and headers.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, PdfError> {
        let Some(&b) = self.data.get(self.byte_pos) else {
            return Err(PdfError::UnexpectedEof);
        };
        let bit = u32::from((b >> (7 - self.bit_pos)) & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u32, PdfError> {
        let mut val = 0u32;
        for _ in 0..count {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    #[inline]
    fn skip_bytes(&mut self, n: usize) {
        self.align_byte();
        self.byte_pos = self.byte_pos.saturating_add(n).min(self.data.len());
    }

    #[inline]
    fn remaining_slice(&self) -> &'a [u8] {
        let p = self.byte_pos.min(self.data.len());
        &self.data[p..]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HuffKind {
    Normal,
    Lower,
    Upper,
    Oob,
}

#[derive(Clone, Copy)]
struct HuffLine {
    low: i32,
    preflen: u8,
    rangelen: u8,
    kind: HuffKind,
    code: u32,
}

/// Canonical prefix Huffman table (ITU-T T.88 Annex B.3).
#[derive(Clone)]
struct HuffTable {
    lines: Vec<HuffLine>,
    /// Start/end index into `sorted` for each code length `1..=32`.
    by_len_start: [usize; 33],
    by_len_end: [usize; 33],
    /// Line indices sorted by `(preflen, code)`.
    sorted: Vec<usize>,
    /// Fast 10-bit lookup table for short codes: `(line_idx, preflen)` or `u32::MAX`.
    fast: Box<[u32; 1024]>,
    min_len: u8,
    max_len: u8,
}

impl HuffTable {
    fn build(specs: &[(i32, u8, u8, HuffKind)]) -> Result<Self, PdfError> {
        let mut lines = Vec::with_capacity(specs.len());
        let mut len_counts = [0u32; 33];
        let mut max_len = 0u8;
        let mut min_len = u8::MAX;
        for &(low, preflen, rangelen, kind) in specs {
            if preflen > MAX_HUFF_CODE_LEN {
                return Err(PdfError::FilterError("jbig2 huffman code length > 32"));
            }
            if preflen > 0 {
                len_counts[usize::from(preflen)] += 1;
                max_len = max_len.max(preflen);
                min_len = min_len.min(preflen);
            }
            lines.push(HuffLine {
                low,
                preflen,
                rangelen,
                kind,
                code: 0,
            });
        }
        if max_len == 0 {
            return Ok(Self {
                lines,
                by_len_start: [0; 33],
                by_len_end: [0; 33],
                sorted: Vec::new(),
                fast: Box::new([u32::MAX; 1024]),
                min_len: 0,
                max_len: 0,
            });
        }
        let mut first_code = [0u32; 33];
        for len in 1..=usize::from(max_len) {
            first_code[len] = (first_code[len - 1].wrapping_add(len_counts[len - 1])) << 1;
        }
        let mut next_code = first_code;
        let mut sorted = Vec::with_capacity(lines.len());
        for (idx, line) in lines.iter_mut().enumerate() {
            if line.preflen > 0 {
                let l = usize::from(line.preflen);
                line.code = next_code[l];
                next_code[l] = next_code[l].wrapping_add(1);
                sorted.push(idx);
            }
        }
        sorted.sort_by_key(|&idx| (lines[idx].preflen, lines[idx].code));

        let mut by_len_start = [0usize; 33];
        let mut by_len_end = [0usize; 33];
        for (pos, &idx) in sorted.iter().enumerate() {
            let l = usize::from(lines[idx].preflen);
            if by_len_end[l] == 0 {
                by_len_start[l] = pos;
            }
            by_len_end[l] = pos + 1;
        }

        let mut fast = Box::new([u32::MAX; 1024]);
        for &idx in &sorted {
            let line = lines[idx];
            if line.preflen > 0 && line.preflen <= 10 {
                let shift = 10 - line.preflen;
                let start = (line.code as usize) << shift;
                let count = 1usize << shift;
                let packed = ((idx as u32) << 8) | u32::from(line.preflen);
                if start + count <= 1024 {
                    fast[start..start + count].fill(packed);
                }
            }
        }

        Ok(Self {
            lines,
            by_len_start,
            by_len_end,
            sorted,
            fast,
            min_len,
            max_len,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<Option<i32>, PdfError> {
        if self.max_len == 0 {
            return Err(PdfError::FilterError("empty jbig2 huffman table"));
        }

        let matched = if self.min_len <= 10 && br.byte_pos < br.data.len() {
            // Fast peek up to 10 bits without losing position.
            let saved_byte = br.byte_pos;
            let saved_bit = br.bit_pos;
            let mut bits10 = 0u32;
            let mut got = 0u8;
            while got < 10 && br.byte_pos < br.data.len() {
                bits10 = (bits10 << 1) | br.read_bit()?;
                got += 1;
            }
            let padded = (bits10 << (10 - got)) as usize;
            let entry = self.fast[padded];
            br.byte_pos = saved_byte;
            br.bit_pos = saved_bit;
            if entry != u32::MAX {
                let plen = (entry & 0xFF) as u8;
                if plen <= got {
                    let _ = br.read_bits(plen)?;
                    Some(self.lines[(entry >> 8) as usize])
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let line = match matched {
            Some(l) => l,
            None => {
                let mut code = 0u32;
                let mut found = None;
                for len in 1..=self.max_len {
                    code = (code << 1) | br.read_bit()?;
                    let li = usize::from(len);
                    let start = self.by_len_start[li];
                    let end = self.by_len_end[li];
                    if start < end {
                        let first = self.lines[self.sorted[start]].code;
                        let count = (end - start) as u32;
                        if code >= first && code - first < count {
                            found = Some(self.lines[self.sorted[start + (code - first) as usize]]);
                            break;
                        }
                    }
                }
                found.ok_or(PdfError::FilterError("invalid jbig2 huffman code"))?
            }
        };

        match line.kind {
            HuffKind::Oob => Ok(None),
            HuffKind::Normal => {
                let extra = if line.rangelen > 0 {
                    br.read_bits(line.rangelen)?
                } else {
                    0
                };
                Ok(Some(line.low.wrapping_add(extra as i32)))
            }
            HuffKind::Upper => {
                let extra = if line.rangelen > 0 {
                    br.read_bits(line.rangelen)?
                } else {
                    0
                };
                Ok(Some(line.low.wrapping_add(extra as i32)))
            }
            HuffKind::Lower => {
                let extra = if line.rangelen > 0 {
                    br.read_bits(line.rangelen)?
                } else {
                    0
                };
                Ok(Some(line.low.wrapping_sub(extra as i32)))
            }
        }
    }
}

/// Builds one of the 15 ITU-T T.88 Annex B standard Huffman tables (`1..=15`).
fn standard_huff_table(id: u8) -> Result<HuffTable, PdfError> {
    use HuffKind::{Lower as L, Normal as N, Oob as O, Upper as U};
    let specs: &[(i32, u8, u8, HuffKind)] = match id {
        1 => &[
            (0, 1, 4, N),
            (16, 2, 8, N),
            (272, 3, 16, N),
            (65808, 3, 32, U),
        ],
        2 => &[
            (0, 1, 0, N),
            (1, 2, 0, N),
            (2, 3, 0, N),
            (3, 4, 3, N),
            (11, 5, 6, N),
            (75, 6, 32, U),
            (0, 6, 0, O),
        ],
        3 => &[
            (-256, 8, 8, N),
            (0, 1, 0, N),
            (1, 2, 0, N),
            (2, 3, 0, N),
            (3, 4, 3, N),
            (11, 5, 6, N),
            (75, 7, 32, U),
            (-257, 8, 32, L),
            (0, 6, 0, O),
        ],
        4 => &[
            (1, 1, 0, N),
            (2, 2, 0, N),
            (3, 3, 0, N),
            (4, 4, 3, N),
            (12, 5, 6, N),
            (76, 5, 32, U),
        ],
        5 => &[
            (-255, 7, 8, N),
            (1, 1, 0, N),
            (2, 2, 0, N),
            (3, 3, 0, N),
            (4, 4, 3, N),
            (12, 5, 6, N),
            (76, 6, 32, U),
            (-256, 7, 32, L),
        ],
        6 => &[
            (-2048, 5, 10, N),
            (-1024, 4, 9, N),
            (-512, 4, 8, N),
            (-256, 4, 7, N),
            (-128, 5, 6, N),
            (-64, 5, 5, N),
            (-32, 4, 5, N),
            (0, 2, 7, N),
            (128, 3, 7, N),
            (256, 3, 8, N),
            (512, 4, 9, N),
            (1024, 4, 10, N),
            (-2049, 6, 32, L),
            (2048, 6, 32, U),
        ],
        7 => &[
            (-1024, 4, 9, N),
            (-512, 3, 8, N),
            (-256, 4, 7, N),
            (-128, 5, 6, N),
            (-64, 5, 5, N),
            (-32, 4, 5, N),
            (0, 4, 5, N),
            (32, 5, 5, N),
            (64, 5, 6, N),
            (128, 4, 7, N),
            (256, 3, 8, N),
            (512, 3, 9, N),
            (1024, 3, 10, N),
            (-1025, 5, 32, L),
            (2048, 5, 32, U),
        ],
        8 => &[
            (-15, 8, 3, N),
            (-7, 9, 1, N),
            (-5, 8, 1, N),
            (-3, 9, 0, N),
            (-2, 7, 0, N),
            (-1, 4, 0, N),
            (0, 2, 1, N),
            (2, 5, 0, N),
            (3, 6, 0, N),
            (4, 3, 4, N),
            (20, 6, 1, N),
            (22, 4, 4, N),
            (38, 4, 5, N),
            (70, 5, 6, N),
            (134, 5, 7, N),
            (262, 6, 7, N),
            (390, 7, 8, N),
            (646, 6, 10, N),
            (-16, 9, 32, L),
            (1670, 9, 32, U),
            (0, 2, 0, O),
        ],
        9 => &[
            (-31, 8, 4, N),
            (-15, 9, 2, N),
            (-11, 8, 2, N),
            (-7, 9, 1, N),
            (-5, 7, 1, N),
            (-3, 4, 1, N),
            (-1, 3, 1, N),
            (1, 3, 1, N),
            (3, 5, 1, N),
            (5, 6, 1, N),
            (7, 3, 5, N),
            (39, 6, 2, N),
            (43, 4, 5, N),
            (75, 4, 6, N),
            (139, 5, 7, N),
            (267, 5, 8, N),
            (523, 6, 8, N),
            (779, 7, 9, N),
            (1291, 6, 11, N),
            (-32, 9, 32, L),
            (3339, 9, 32, U),
            (0, 2, 0, O),
        ],
        10 => &[
            (-21, 7, 4, N),
            (-5, 8, 0, N),
            (-4, 7, 0, N),
            (-3, 5, 0, N),
            (-2, 2, 2, N),
            (2, 5, 0, N),
            (3, 6, 0, N),
            (4, 7, 0, N),
            (5, 8, 0, N),
            (6, 2, 6, N),
            (70, 5, 5, N),
            (102, 6, 5, N),
            (134, 6, 6, N),
            (198, 6, 7, N),
            (326, 6, 8, N),
            (582, 6, 9, N),
            (1094, 6, 10, N),
            (2118, 7, 11, N),
            (-22, 8, 32, L),
            (4166, 8, 32, U),
            (0, 2, 0, O),
        ],
        11 => &[
            (1, 1, 0, N),
            (2, 2, 1, N),
            (4, 4, 0, N),
            (5, 4, 1, N),
            (7, 5, 1, N),
            (9, 5, 2, N),
            (13, 6, 2, N),
            (17, 7, 2, N),
            (21, 7, 3, N),
            (29, 7, 4, N),
            (45, 7, 5, N),
            (77, 7, 6, N),
            (141, 7, 32, U),
        ],
        12 => &[
            (1, 1, 0, N),
            (2, 2, 0, N),
            (3, 3, 1, N),
            (5, 5, 0, N),
            (6, 5, 1, N),
            (8, 6, 1, N),
            (10, 7, 0, N),
            (11, 7, 1, N),
            (13, 7, 2, N),
            (17, 7, 3, N),
            (25, 7, 4, N),
            (41, 8, 5, N),
            (73, 8, 32, U),
        ],
        13 => &[
            (1, 1, 0, N),
            (2, 3, 0, N),
            (3, 4, 0, N),
            (4, 5, 0, N),
            (5, 4, 1, N),
            (7, 3, 3, N),
            (15, 6, 1, N),
            (17, 6, 2, N),
            (21, 6, 3, N),
            (29, 6, 4, N),
            (45, 6, 5, N),
            (77, 7, 6, N),
            (141, 7, 32, U),
        ],
        14 => &[
            (-2, 3, 0, N),
            (-1, 3, 0, N),
            (0, 1, 0, N),
            (1, 3, 0, N),
            (2, 3, 0, N),
        ],
        15 => &[
            (-24, 7, 4, N),
            (-8, 6, 2, N),
            (-4, 5, 1, N),
            (-2, 4, 0, N),
            (-1, 3, 0, N),
            (0, 1, 0, N),
            (1, 3, 0, N),
            (2, 4, 0, N),
            (3, 5, 1, N),
            (5, 6, 2, N),
            (9, 7, 4, N),
            (-25, 7, 32, L),
            (25, 7, 32, U),
        ],
        _ => {
            return Err(PdfError::FilterError(
                "invalid standard jbig2 huffman table",
            ));
        }
    };
    HuffTable::build(specs)
}

/// Parses a custom Huffman table segment (type 53, ITU-T T.88 §7.4.9 / Annex B.2).
fn parse_custom_huff_table(data: &[u8]) -> Result<HuffTable, PdfError> {
    if data.len() < 9 {
        return Err(PdfError::UnexpectedEof);
    }
    let flags = data[0];
    let ht_oob = (flags & 1) != 0;
    let ht_ps = ((flags >> 1) & 7) + 1;
    let ht_rs = ((flags >> 4) & 7) + 1;
    let ht_low = i32::from_be_bytes([data[1], data[2], data[3], data[4]]);
    let ht_high = i32::from_be_bytes([data[5], data[6], data[7], data[8]]);
    if ht_high < ht_low {
        return Err(PdfError::FilterError("invalid jbig2 custom huffman bounds"));
    }

    let mut br = BitReader::new(&data[9..]);
    let mut specs = Vec::new();
    let mut cur = i64::from(ht_low);
    let high = i64::from(ht_high);
    while cur < high {
        if specs.len() > 65_536 {
            return Err(PdfError::OutputLimitExceeded);
        }
        let preflen = br.read_bits(ht_ps)? as u8;
        let rangelen = br.read_bits(ht_rs)? as u8;
        if rangelen > 32 {
            return Err(PdfError::FilterError("jbig2 custom huffman rangelen > 32"));
        }
        specs.push((cur as i32, preflen, rangelen, HuffKind::Normal));
        cur = cur.saturating_add(1i64 << rangelen);
    }
    let lower_len = br.read_bits(ht_ps)? as u8;
    specs.push((ht_low.wrapping_sub(1), lower_len, 32, HuffKind::Lower));
    let upper_len = br.read_bits(ht_ps)? as u8;
    specs.push((ht_high, upper_len, 32, HuffKind::Upper));
    if ht_oob {
        let oob_len = br.read_bits(ht_ps)? as u8;
        specs.push((0, oob_len, 0, HuffKind::Oob));
    }
    HuffTable::build(&specs)
}

/// Decodes the dynamic symbol ID Huffman table from a TextRegion bitstream (T.88 §7.4.3.1.7).
fn decode_symbol_id_huff(br: &mut BitReader<'_>, num_syms: usize) -> Result<HuffTable, PdfError> {
    if num_syms > MAX_SYMBOLS_PER_DICT {
        return Err(PdfError::OutputLimitExceeded);
    }
    let mut run_specs = [(0i32, 0u8, 0u8, HuffKind::Normal); 35];
    for (k, slot) in run_specs.iter_mut().enumerate() {
        let len = br.read_bits(4)? as u8;
        *slot = (k as i32, len, 0, HuffKind::Normal);
    }
    let run_table = HuffTable::build(&run_specs)?;

    let mut sym_specs = Vec::with_capacity(num_syms);
    let mut prev_len = 0u8;
    while sym_specs.len() < num_syms {
        let Some(code) = run_table.decode(br)? else {
            return Err(PdfError::FilterError("unexpected OOB in symbol id huff"));
        };
        match code {
            0..=31 => {
                let l = code as u8;
                sym_specs.push((sym_specs.len() as i32, l, 0, HuffKind::Normal));
                prev_len = l;
            }
            32 => {
                if sym_specs.is_empty() {
                    return Err(PdfError::FilterError("symbol id runcode 32 with no prev"));
                }
                let repeat = br.read_bits(2)? as usize + 3;
                for _ in 0..repeat {
                    if sym_specs.len() >= num_syms {
                        break;
                    }
                    sym_specs.push((sym_specs.len() as i32, prev_len, 0, HuffKind::Normal));
                }
            }
            33 => {
                let repeat = br.read_bits(3)? as usize + 3;
                for _ in 0..repeat {
                    if sym_specs.len() >= num_syms {
                        break;
                    }
                    sym_specs.push((sym_specs.len() as i32, 0, 0, HuffKind::Normal));
                }
                prev_len = 0;
            }
            34 => {
                let repeat = br.read_bits(7)? as usize + 11;
                for _ in 0..repeat {
                    if sym_specs.len() >= num_syms {
                        break;
                    }
                    sym_specs.push((sym_specs.len() as i32, 0, 0, HuffKind::Normal));
                }
                prev_len = 0;
            }
            _ => return Err(PdfError::FilterError("invalid symbol id runcode")),
        }
    }
    br.align_byte();
    HuffTable::build(&sym_specs)
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> Result<u16, PdfError> {
    let s = b.get(off..off + 2).ok_or(PdfError::UnexpectedEof)?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> Result<u32, PdfError> {
    let s = b.get(off..off + 4).ok_or(PdfError::UnexpectedEof)?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i32(b: &[u8], off: usize) -> Result<i32, PdfError> {
    Ok(read_u32(b, off)? as i32)
}

#[inline]
fn read_i8(b: &[u8], off: usize) -> Result<i8, PdfError> {
    let v = *b.get(off).ok_or(PdfError::UnexpectedEof)?;
    Ok(v as i8)
}

#[derive(Clone, Copy)]
struct RegionSegmentInfo {
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    comb_op: CombOp,
    header_len: usize,
}

fn parse_region_segment_info(data: &[u8]) -> Result<RegionSegmentInfo, PdfError> {
    if data.len() < 17 {
        return Err(PdfError::UnexpectedEof);
    }
    let width = read_u32(data, 0)?;
    let height = read_u32(data, 4)?;
    let x = read_i32(data, 8)?;
    let y = read_i32(data, 12)?;
    let comb_op = CombOp::from_u8(data[16] & 7);
    if width > MAX_DIM || height > MAX_DIM {
        return Err(PdfError::OutputLimitExceeded);
    }
    Ok(RegionSegmentInfo {
        width,
        height,
        x,
        y,
        comb_op,
        header_len: 17,
    })
}

/// Decodes a generic region (ITU-T T.88 §6.2) using arithmetic coding.
#[allow(clippy::too_many_arguments)]
fn decode_generic_arith(
    mq: &mut MqDecoder<'_>,
    w: u32,
    h: u32,
    template: u8,
    tpgdon: bool,
    at: &[(i8, i8); 4],
    skip: Option<&Bitmap>,
    gb_stats: &mut [u8],
) -> Result<Bitmap, PdfError> {
    let mut bmp = Bitmap::new_filled(w, h, 0)?;
    let ltp_cx: usize = match template {
        0 => 0x9B25,
        1 => 0x0795,
        2 => 0x00E5,
        _ => 0x0195,
    };
    let mut ltp = 0u8;

    for y in 0..h {
        let yi = y as i32;
        if tpgdon {
            let sltp = mq.decode(&mut gb_stats[ltp_cx]) as u8;
            ltp ^= sltp;
        }
        if ltp != 0 {
            if y > 0 {
                let dst_off = y as usize * bmp.stride;
                let src_off = (y as usize - 1) * bmp.stride;
                bmp.data.copy_within(src_off..src_off + bmp.stride, dst_off);
            }
            continue;
        }

        // Exact T.88 §6.2.5 context construction (correct for all templates, AT pixels, and skip).
        for x in 0..w {
            let xi = x as i32;
            if let Some(sk) = skip
                && sk.get_pixel(xi, yi) != 0
            {
                continue;
            }
            let cx: u32 = match template {
                0 => {
                    (u32::from(bmp.get_pixel(xi + i32::from(at[3].0), yi + i32::from(at[3].1)))
                        << 15)
                        | (u32::from(bmp.get_pixel(xi - 1, yi - 2)) << 14)
                        | (u32::from(bmp.get_pixel(xi, yi - 2)) << 13)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 2)) << 12)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[2].0), yi + i32::from(at[2].1)),
                        ) << 11)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[1].0), yi + i32::from(at[1].1)),
                        ) << 10)
                        | (u32::from(bmp.get_pixel(xi - 2, yi - 1)) << 9)
                        | (u32::from(bmp.get_pixel(xi - 1, yi - 1)) << 8)
                        | (u32::from(bmp.get_pixel(xi, yi - 1)) << 7)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 6)
                        | (u32::from(bmp.get_pixel(xi + 2, yi - 1)) << 5)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[0].0), yi + i32::from(at[0].1)),
                        ) << 4)
                        | (u32::from(bmp.get_pixel(xi - 4, yi)) << 3)
                        | (u32::from(bmp.get_pixel(xi - 3, yi)) << 2)
                        | (u32::from(bmp.get_pixel(xi - 2, yi)) << 1)
                        | u32::from(bmp.get_pixel(xi - 1, yi))
                }
                1 => {
                    (u32::from(bmp.get_pixel(xi - 1, yi - 2)) << 12)
                        | (u32::from(bmp.get_pixel(xi, yi - 2)) << 11)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 2)) << 10)
                        | (u32::from(bmp.get_pixel(xi + 2, yi - 2)) << 9)
                        | (u32::from(bmp.get_pixel(xi - 2, yi - 1)) << 8)
                        | (u32::from(bmp.get_pixel(xi - 1, yi - 1)) << 7)
                        | (u32::from(bmp.get_pixel(xi, yi - 1)) << 6)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 5)
                        | (u32::from(bmp.get_pixel(xi + 2, yi - 1)) << 4)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[0].0), yi + i32::from(at[0].1)),
                        ) << 3)
                        | (u32::from(bmp.get_pixel(xi - 3, yi)) << 2)
                        | (u32::from(bmp.get_pixel(xi - 2, yi)) << 1)
                        | u32::from(bmp.get_pixel(xi - 1, yi))
                }
                2 => {
                    (u32::from(bmp.get_pixel(xi - 1, yi - 2)) << 9)
                        | (u32::from(bmp.get_pixel(xi, yi - 2)) << 8)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 2)) << 7)
                        | (u32::from(bmp.get_pixel(xi - 2, yi - 1)) << 6)
                        | (u32::from(bmp.get_pixel(xi - 1, yi - 1)) << 5)
                        | (u32::from(bmp.get_pixel(xi, yi - 1)) << 4)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 3)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[0].0), yi + i32::from(at[0].1)),
                        ) << 2)
                        | (u32::from(bmp.get_pixel(xi - 2, yi)) << 1)
                        | u32::from(bmp.get_pixel(xi - 1, yi))
                }
                _ => {
                    (u32::from(bmp.get_pixel(xi - 3, yi - 1)) << 9)
                        | (u32::from(bmp.get_pixel(xi - 2, yi - 1)) << 8)
                        | (u32::from(bmp.get_pixel(xi - 1, yi - 1)) << 7)
                        | (u32::from(bmp.get_pixel(xi, yi - 1)) << 6)
                        | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 5)
                        | (u32::from(
                            bmp.get_pixel(xi + i32::from(at[0].0), yi + i32::from(at[0].1)),
                        ) << 4)
                        | (u32::from(bmp.get_pixel(xi - 4, yi)) << 3)
                        | (u32::from(bmp.get_pixel(xi - 3, yi)) << 2)
                        | (u32::from(bmp.get_pixel(xi - 2, yi)) << 1)
                        | u32::from(bmp.get_pixel(xi - 1, yi))
                }
            };
            let pix = mq.decode(&mut gb_stats[cx as usize]) as u8;
            if pix != 0 {
                bmp.set_pixel(x, y, 1);
            }
        }
    }
    Ok(bmp)
}

#[inline]
fn gb_stats_size(template: u8) -> usize {
    match template {
        0 => 1 << 16,
        1 => 1 << 13,
        _ => 1 << 10,
    }
}

#[inline]
fn gr_stats_size(template: u8) -> usize {
    if template == 0 { 1 << 13 } else { 1 << 10 }
}

/// Decodes a refinement region (ITU-T T.88 §6.3) using arithmetic coding.
#[allow(clippy::too_many_arguments)]
fn decode_refinement_arith(
    mq: &mut MqDecoder<'_>,
    w: u32,
    h: u32,
    template: u8,
    tpgron: bool,
    ref_bmp: &Bitmap,
    ref_dx: i32,
    ref_dy: i32,
    at: &[(i8, i8); 2],
    gr_stats: &mut [u8],
) -> Result<Bitmap, PdfError> {
    let mut bmp = Bitmap::new_filled(w, h, 0)?;
    let ltp_cx: usize = if template == 0 { 0x0010 } else { 0x0008 };
    let mut ltp = 0u8;

    for y in 0..h {
        let yi = y as i32;
        if tpgron {
            let sltp = mq.decode(&mut gr_stats[ltp_cx]) as u8;
            ltp ^= sltp;
        }
        for x in 0..w {
            let xi = x as i32;
            let rx = xi - ref_dx;
            let ry = yi - ref_dy;

            if ltp != 0 {
                let c = ref_bmp.get_pixel(rx, ry);
                let mut same = true;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if ref_bmp.get_pixel(rx + dx, ry + dy) != c {
                            same = false;
                            break;
                        }
                    }
                    if !same {
                        break;
                    }
                }
                if same {
                    if c != 0 {
                        bmp.set_pixel(x, y, 1);
                    }
                    continue;
                }
            }

            let cx: u32 = if template == 0 {
                (u32::from(bmp.get_pixel(xi + i32::from(at[0].0), yi + i32::from(at[0].1))) << 12)
                    | (u32::from(bmp.get_pixel(xi, yi - 1)) << 11)
                    | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 10)
                    | (u32::from(bmp.get_pixel(xi - 1, yi)) << 9)
                    | (u32::from(
                        ref_bmp.get_pixel(rx + i32::from(at[1].0), ry + i32::from(at[1].1)),
                    ) << 8)
                    | (u32::from(ref_bmp.get_pixel(rx, ry - 1)) << 7)
                    | (u32::from(ref_bmp.get_pixel(rx + 1, ry - 1)) << 6)
                    | (u32::from(ref_bmp.get_pixel(rx - 1, ry)) << 5)
                    | (u32::from(ref_bmp.get_pixel(rx, ry)) << 4)
                    | (u32::from(ref_bmp.get_pixel(rx + 1, ry)) << 3)
                    | (u32::from(ref_bmp.get_pixel(rx - 1, ry + 1)) << 2)
                    | (u32::from(ref_bmp.get_pixel(rx, ry + 1)) << 1)
                    | u32::from(ref_bmp.get_pixel(rx + 1, ry + 1))
            } else {
                (u32::from(bmp.get_pixel(xi - 1, yi - 1)) << 9)
                    | (u32::from(bmp.get_pixel(xi, yi - 1)) << 8)
                    | (u32::from(bmp.get_pixel(xi + 1, yi - 1)) << 7)
                    | (u32::from(bmp.get_pixel(xi - 1, yi)) << 6)
                    | (u32::from(ref_bmp.get_pixel(rx, ry - 1)) << 5)
                    | (u32::from(ref_bmp.get_pixel(rx - 1, ry)) << 4)
                    | (u32::from(ref_bmp.get_pixel(rx, ry)) << 3)
                    | (u32::from(ref_bmp.get_pixel(rx + 1, ry)) << 2)
                    | (u32::from(ref_bmp.get_pixel(rx, ry + 1)) << 1)
                    | u32::from(ref_bmp.get_pixel(rx + 1, ry + 1))
            };
            let pix = mq.decode(&mut gr_stats[cx as usize]) as u8;
            if pix != 0 {
                bmp.set_pixel(x, y, 1);
            }
        }
    }
    Ok(bmp)
}

#[derive(Clone)]
struct ArithCtx {
    gb_stats: Vec<u8>,
    gr_stats: Vec<u8>,
    iadh: [u8; 512],
    iadw: [u8; 512],
    iaex: [u8; 512],
    iaai: [u8; 512],
    iadt: [u8; 512],
    iafs: [u8; 512],
    iads: [u8; 512],
    iait: [u8; 512],
    iaid: Vec<u8>,
    iari: [u8; 512],
    iardw: [u8; 512],
    iardh: [u8; 512],
    iardx: [u8; 512],
    iardy: [u8; 512],
}

impl ArithCtx {
    fn new(gb_len: usize, gr_len: usize) -> Self {
        Self {
            gb_stats: vec![0u8; gb_len],
            gr_stats: vec![0u8; gr_len],
            iadh: [0u8; 512],
            iadw: [0u8; 512],
            iaex: [0u8; 512],
            iaai: [0u8; 512],
            iadt: [0u8; 512],
            iafs: [0u8; 512],
            iads: [0u8; 512],
            iait: [0u8; 512],
            iaid: Vec::new(),
            iari: [0u8; 512],
            iardw: [0u8; 512],
            iardh: [0u8; 512],
            iardx: [0u8; 512],
            iardy: [0u8; 512],
        }
    }
}

struct SymbolDict {
    exported: Vec<Bitmap>,
    gb_stats: Vec<u8>,
    gr_stats: Vec<u8>,
}

enum SegData {
    None,
    Bitmap(Bitmap),
    Symbols(SymbolDict),
    Patterns(Vec<Bitmap>),
    Huff(Box<HuffTable>),
}

struct SegmentRecord {
    num: u32,
    data: SegData,
}

#[derive(Clone, Copy)]
struct SegHeader {
    num: u32,
    seg_type: u8,
    refs_start: usize,
    refs_len: usize,
    data_len: u32,
}

fn parse_seg_header(
    src: &[u8],
    pos: &mut usize,
    all_refs: &mut Vec<u32>,
) -> Result<SegHeader, PdfError> {
    let start = *pos;
    let num = read_u32(src, start)?;
    let flags = *src.get(start + 4).ok_or(PdfError::UnexpectedEof)?;
    let seg_type = flags & 0x3F;
    let page_4b = (flags & 0x40) != 0;

    let rc_byte = *src.get(start + 5).ok_or(PdfError::UnexpectedEof)?;
    let mut cur = start + 6;
    let ref_count: usize;
    if (rc_byte >> 5) == 7 {
        let rc_word = read_u32(src, start + 5)?;
        ref_count = (rc_word & 0x1FFF_FFFF) as usize;
        if ref_count > MAX_SEGMENTS {
            return Err(PdfError::OutputLimitExceeded);
        }
        let retain_bytes = (ref_count + 1).div_ceil(8);
        cur = start + 9 + retain_bytes;
        if cur > src.len() {
            return Err(PdfError::UnexpectedEof);
        }
    } else {
        ref_count = (rc_byte >> 5) as usize;
    }

    let ref_size = if num <= 256 {
        1usize
    } else if num <= 65_536 {
        2usize
    } else {
        4usize
    };
    let refs_start = all_refs.len();
    for _ in 0..ref_count {
        let r = match ref_size {
            1 => u32::from(*src.get(cur).ok_or(PdfError::UnexpectedEof)?),
            2 => u32::from(read_u16(src, cur)?),
            _ => read_u32(src, cur)?,
        };
        cur += ref_size;
        all_refs.push(r);
    }

    let _page = if page_4b {
        let p = read_u32(src, cur)?;
        cur += 4;
        p
    } else {
        let p = u32::from(*src.get(cur).ok_or(PdfError::UnexpectedEof)?);
        cur += 1;
        p
    };

    let data_len = read_u32(src, cur)?;
    cur += 4;
    *pos = cur;

    Ok(SegHeader {
        num,
        seg_type,
        refs_start,
        refs_len: ref_count,
        data_len,
    })
}

struct PageState {
    width: u32,
    height: u32,
    unknown_height: bool,
    default_pixel: u8,
    default_comb_op: CombOp,
    bmp: Option<Bitmap>,
}

struct DecoderState {
    segments: Vec<SegmentRecord>,
    page: Option<PageState>,
    budget: AllocBudget,
}

impl DecoderState {
    fn new() -> Self {
        Self {
            segments: Vec::new(),
            page: None,
            budget: AllocBudget::new(MAX_TOTAL_ALLOC_BYTES),
        }
    }

    fn find_segment(&self, num: u32) -> Option<&SegmentRecord> {
        self.segments.iter().rev().find(|s| s.num == num)
    }

    fn collect_input_symbols(&self, refs: &[u32]) -> Vec<&Bitmap> {
        let mut out = Vec::new();
        for &r in refs {
            if let Some(seg) = self.find_segment(r)
                && let SegData::Symbols(ref sd) = seg.data
            {
                for bmp in &sd.exported {
                    out.push(bmp);
                }
            }
        }
        out
    }

    fn collect_custom_huffs(&self, refs: &[u32]) -> Vec<&HuffTable> {
        let mut out = Vec::new();
        for &r in refs {
            if let Some(seg) = self.find_segment(r)
                && let SegData::Huff(ref ht) = seg.data
            {
                out.push(ht.as_ref());
            }
        }
        out
    }

    fn find_ref_bitmap(&self, refs: &[u32]) -> Option<&Bitmap> {
        for &r in refs {
            if let Some(seg) = self.find_segment(r)
                && let SegData::Bitmap(ref bmp) = seg.data
            {
                return Some(bmp);
            }
        }
        None
    }

    fn find_patterns(&self, refs: &[u32]) -> Option<&[Bitmap]> {
        for &r in refs {
            if let Some(seg) = self.find_segment(r)
                && let SegData::Patterns(ref pats) = seg.data
            {
                return Some(pats.as_slice());
            }
        }
        None
    }

    fn place_on_page(&mut self, reg: &Bitmap, x: i32, y: i32, op: CombOp) -> Result<(), PdfError> {
        let Some(ref mut page) = self.page else {
            return Ok(());
        };
        if page.bmp.is_none() {
            let init_h = if page.unknown_height {
                let end_y = y.saturating_add(reg.h as i32).max(0) as u32;
                end_y.max(1)
            } else {
                page.height
            };
            page.bmp = Some(Bitmap::new_filled(page.width, init_h, page.default_pixel)?);
        }
        if page.unknown_height
            && let Some(ref mut bmp) = page.bmp
        {
            let needed = y.saturating_add(reg.h as i32);
            if needed > bmp.h as i32 {
                bmp.grow_height(needed as u32, page.default_pixel)?;
            }
        }
        if let Some(ref mut bmp) = page.bmp {
            bmp.compose(reg, x, y, op);
        }
        Ok(())
    }

    fn process_segment(
        &mut self,
        hdr: SegHeader,
        refs: Vec<u32>,
        data: &[u8],
        unknown_len: bool,
    ) -> Result<usize, PdfError> {
        let mut consumed = data.len();
        match hdr.seg_type {
            // Symbol Dictionary (§6.5 / §7.4.2)
            0 => {
                let sd = self.decode_symbol_dict(&refs, data)?;
                let mut total_bytes = 0usize;
                for b in &sd.exported {
                    total_bytes = total_bytes.saturating_add(b.data.len());
                }
                self.budget.charge(total_bytes)?;
                self.segments.push(SegmentRecord {
                    num: hdr.num,
                    data: SegData::Symbols(sd),
                });
            }
            // Text Region (§6.4 / §7.4.3)
            4 | 6 | 7 => {
                let (info, bmp) = self.decode_text_region(&refs, data)?;
                if hdr.seg_type == 4 {
                    self.budget.charge(bmp.data.len())?;
                    self.segments.push(SegmentRecord {
                        num: hdr.num,
                        data: SegData::Bitmap(bmp),
                    });
                } else {
                    self.place_on_page(&bmp, info.x, info.y, info.comb_op)?;
                }
            }
            // Pattern Dictionary (§6.7 / §7.4.4)
            16 => {
                let pats = self.decode_pattern_dict(data)?;
                let mut total_bytes = 0usize;
                for b in &pats {
                    total_bytes = total_bytes.saturating_add(b.data.len());
                }
                self.budget.charge(total_bytes)?;
                self.segments.push(SegmentRecord {
                    num: hdr.num,
                    data: SegData::Patterns(pats),
                });
            }
            // Halftone Region (§6.6 / §7.4.5)
            20 | 22 | 23 => {
                let (info, bmp) = self.decode_halftone_region(&refs, data)?;
                if hdr.seg_type == 20 {
                    self.budget.charge(bmp.data.len())?;
                    self.segments.push(SegmentRecord {
                        num: hdr.num,
                        data: SegData::Bitmap(bmp),
                    });
                } else {
                    self.place_on_page(&bmp, info.x, info.y, info.comb_op)?;
                }
            }
            // Generic Region (§6.2 / §7.4.6)
            36 | 38 | 39 => {
                let (info, bmp, used) = self.decode_generic_region(data, unknown_len)?;
                if unknown_len {
                    consumed = used;
                }
                if hdr.seg_type == 36 {
                    self.budget.charge(bmp.data.len())?;
                    self.segments.push(SegmentRecord {
                        num: hdr.num,
                        data: SegData::Bitmap(bmp),
                    });
                } else {
                    self.place_on_page(&bmp, info.x, info.y, info.comb_op)?;
                }
            }
            // Generic Refinement Region (§6.3 / §7.4.7)
            40 | 42 | 43 => {
                let (info, bmp) = self.decode_refinement_region(&refs, data)?;
                if hdr.seg_type == 40 {
                    self.budget.charge(bmp.data.len())?;
                    self.segments.push(SegmentRecord {
                        num: hdr.num,
                        data: SegData::Bitmap(bmp),
                    });
                } else {
                    self.place_on_page(&bmp, info.x, info.y, info.comb_op)?;
                }
            }
            // Page Information (§7.4.8)
            48 => {
                if data.len() < 19 {
                    return Err(PdfError::UnexpectedEof);
                }
                let width = read_u32(data, 0)?;
                let raw_h = read_u32(data, 4)?;
                let unknown_height = raw_h == 0xFFFF_FFFF;
                let height = if unknown_height { 0 } else { raw_h };
                if width > MAX_DIM || (!unknown_height && height > MAX_DIM) {
                    return Err(PdfError::OutputLimitExceeded);
                }
                let pflags = data[16];
                let default_pixel = (pflags >> 2) & 1;
                let default_comb_op = CombOp::from_u8((pflags >> 3) & 3);
                let bmp = if unknown_height {
                    None
                } else {
                    let b = Bitmap::new_filled(width, height, default_pixel)?;
                    self.budget.charge(b.data.len())?;
                    Some(b)
                };
                if let Some(old) = self.page.take()
                    && let Some(ob) = old.bmp
                {
                    self.budget.uncharge(ob.data.len());
                }
                self.page = Some(PageState {
                    width,
                    height,
                    unknown_height,
                    default_pixel,
                    default_comb_op,
                    bmp,
                });
            }
            // End of Stripe (§7.4.10)
            50 => {
                if data.len() < 4 {
                    return Err(PdfError::UnexpectedEof);
                }
                let end_row = read_u32(data, 0)?;
                if let Some(ref mut page) = self.page
                    && page.unknown_height
                {
                    let target_h = end_row.saturating_add(1);
                    if target_h <= MAX_DIM {
                        if let Some(ref mut bmp) = page.bmp {
                            bmp.grow_height(target_h, page.default_pixel)?;
                        } else {
                            let b = Bitmap::new_filled(page.width, target_h, page.default_pixel)?;
                            self.budget.charge(b.data.len())?;
                            page.bmp = Some(b);
                        }
                    }
                }
            }
            // Tables (§7.4.9 / custom Huffman)
            53 => {
                let ht = parse_custom_huff_table(data)?;
                self.segments.push(SegmentRecord {
                    num: hdr.num,
                    data: SegData::Huff(Box::new(ht)),
                });
            }
            // End of Page (49), End of File (51), Profiles (52), Extension (62), unknown
            _ => {
                let _ = SegData::None;
            }
        }
        Ok(consumed)
    }

    fn decode_generic_region(
        &self,
        data: &[u8],
        unknown_len: bool,
    ) -> Result<(RegionSegmentInfo, Bitmap, usize), PdfError> {
        let mut info = parse_region_segment_info(data)?;
        let off = info.header_len;
        let flags = *data.get(off).ok_or(PdfError::UnexpectedEof)?;
        let mmr = (flags & 1) != 0;
        let template = (flags >> 1) & 3;
        let tpgdon = ((flags >> 3) & 1) != 0;
        let mut cur = off + 1;
        let mut at = [(0i8, 0i8); 4];
        if !mmr {
            let n_at = if template == 0 { 4 } else { 1 };
            for slot in at.iter_mut().take(n_at) {
                let ax = read_i8(data, cur)?;
                let ay = read_i8(data, cur + 1)?;
                cur += 2;
                *slot = (ax, ay);
            }
        }
        let payload = data.get(cur..).ok_or(PdfError::UnexpectedEof)?;
        let mut consumed = data.len();

        let mut bmp = if mmr {
            let stride = (info.width as usize).div_ceil(8);
            let max_bytes = stride
                .checked_mul(info.height as usize)
                .ok_or(PdfError::OutputLimitExceeded)?
                .min(MAX_BITMAP_BYTES);
            let (raw, used) = decode_ccitt_g4_mmr(
                payload,
                info.width as usize,
                info.height as usize,
                max_bytes,
            )?;
            consumed = cur + used;
            Bitmap::from_packed(info.width, info.height, raw)?
        } else {
            let mut mq = MqDecoder::new(payload);
            let mut stats = vec![0u8; gb_stats_size(template)];
            let b = decode_generic_arith(
                &mut mq,
                info.width,
                info.height,
                template,
                tpgdon,
                &at,
                None,
                &mut stats,
            )?;
            if unknown_len {
                consumed = cur + mq.bytes_consumed();
            }
            b
        };

        if unknown_len {
            // Check optional 0xFF 0xAC terminator followed by 4-byte row count.
            if let Some(tail) = data.get(cur..)
                && let Some(pos) = find_ffac_after(tail, consumed.saturating_sub(cur))
            {
                let rc_off = cur + pos + 2;
                if rc_off + 4 <= data.len() {
                    let actual_h = read_u32(data, rc_off)?;
                    if actual_h <= info.height {
                        bmp.truncate_height(actual_h);
                        info.height = actual_h;
                    }
                    consumed = rc_off + 4;
                }
            }
        }
        Ok((info, bmp, consumed))
    }

    fn decode_refinement_region(
        &self,
        refs: &[u32],
        data: &[u8],
    ) -> Result<(RegionSegmentInfo, Bitmap), PdfError> {
        let info = parse_region_segment_info(data)?;
        let off = info.header_len;
        let flags = *data.get(off).ok_or(PdfError::UnexpectedEof)?;
        let template = flags & 1;
        let tpgron = ((flags >> 1) & 1) != 0;
        let mut cur = off + 1;
        let mut at = [(0i8, 0i8); 2];
        if template == 0 {
            for slot in &mut at {
                let ax = read_i8(data, cur)?;
                let ay = read_i8(data, cur + 1)?;
                cur += 2;
                *slot = (ax, ay);
            }
        }
        let payload = data.get(cur..).ok_or(PdfError::UnexpectedEof)?;

        let (ref_bmp, ref_dx, ref_dy): (&Bitmap, i32, i32) =
            if let Some(rb) = self.find_ref_bitmap(refs) {
                (rb, 0, 0)
            } else if let Some(ref page) = self.page
                && let Some(ref pb) = page.bmp
            {
                (pb, -info.x, -info.y)
            } else {
                // Empty fallback reference bitmap if none exists yet.
                return Ok((info, Bitmap::new_filled(info.width, info.height, 0)?));
            };

        let mut mq = MqDecoder::new(payload);
        let mut stats = vec![0u8; gr_stats_size(template)];
        let bmp = decode_refinement_arith(
            &mut mq,
            info.width,
            info.height,
            template,
            tpgron,
            ref_bmp,
            ref_dx,
            ref_dy,
            &at,
            &mut stats,
        )?;
        Ok((info, bmp))
    }

    fn decode_pattern_dict(&self, data: &[u8]) -> Result<Vec<Bitmap>, PdfError> {
        if data.len() < 7 {
            return Err(PdfError::UnexpectedEof);
        }
        let flags = data[0];
        let hdmmr = (flags & 1) != 0;
        let hdtemplate = (flags >> 1) & 3;
        let hdpw = u32::from(data[1]);
        let hdph = u32::from(data[2]);
        let graymax = read_u32(data, 3)?;
        if hdpw == 0 || hdph == 0 || hdpw > MAX_DIM || hdph > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let num_pats = (graymax as usize)
            .checked_add(1)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if num_pats > MAX_SYMBOLS_PER_DICT {
            return Err(PdfError::OutputLimitExceeded);
        }
        let col_w = hdpw
            .checked_mul(num_pats as u32)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if col_w > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let payload = &data[7..];
        let collective = if hdmmr {
            let stride = (col_w as usize).div_ceil(8);
            let max_bytes = stride
                .checked_mul(hdph as usize)
                .ok_or(PdfError::OutputLimitExceeded)?
                .min(MAX_BITMAP_BYTES);
            let (raw, _) = decode_ccitt_g4_mmr(payload, col_w as usize, hdph as usize, max_bytes)?;
            Bitmap::from_packed(col_w, hdph, raw)?
        } else {
            let at = [(-(hdpw as i8), 0i8), (-3, -1), (2, -2), (-2, -2)];
            let mut mq = MqDecoder::new(payload);
            let mut stats = vec![0u8; gb_stats_size(hdtemplate)];
            decode_generic_arith(
                &mut mq, col_w, hdph, hdtemplate, false, &at, None, &mut stats,
            )?
        };
        let mut pats = Vec::with_capacity(num_pats);
        for i in 0..num_pats {
            pats.push(collective.slice_sub(i as u32 * hdpw, 0, hdpw, hdph)?);
        }
        Ok(pats)
    }

    fn decode_halftone_region(
        &self,
        refs: &[u32],
        data: &[u8],
    ) -> Result<(RegionSegmentInfo, Bitmap), PdfError> {
        let info = parse_region_segment_info(data)?;
        let off = info.header_len;
        if data.len() < off + 21 {
            return Err(PdfError::UnexpectedEof);
        }
        let flags = data[off];
        let hmmr = (flags & 1) != 0;
        let htemplate = (flags >> 1) & 3;
        let henableskip = ((flags >> 3) & 1) != 0;
        let hcombop = CombOp::from_u8((flags >> 4) & 7);
        let hdefpixel = (flags >> 7) & 1;

        let hgw = read_u32(data, off + 1)?;
        let hgh = read_u32(data, off + 5)?;
        let hgx = read_i32(data, off + 9)?;
        let hgy = read_i32(data, off + 13)?;
        let hrx = i32::from(read_u16(data, off + 17)? as i16);
        let hry = i32::from(read_u16(data, off + 19)? as i16);
        let payload = &data[off + 21..];

        let Some(pats) = self.find_patterns(refs) else {
            return Err(PdfError::FilterError("halftone missing pattern dict"));
        };
        if pats.is_empty() || hgw > MAX_DIM || hgh > MAX_DIM {
            return Err(PdfError::OutputLimitExceeded);
        }
        let grid_cells = (hgw as usize)
            .checked_mul(hgh as usize)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if grid_cells > 4_000_000 {
            return Err(PdfError::OutputLimitExceeded);
        }

        let hp_w = pats[0].w as i32;
        let hp_h = pats[0].h as i32;
        let mut hbpp = 0u32;
        while (1usize << hbpp) < pats.len() {
            hbpp += 1;
        }
        hbpp = hbpp.max(1);

        let skip_bmp = if henableskip && !hmmr {
            let mut sk = Bitmap::new_filled(hgw, hgh, 0)?;
            for m in 0..hgh {
                for n in 0..hgw {
                    let x = (hgx + m as i32 * hry + n as i32 * hrx) >> 8;
                    let y = (hgy + m as i32 * hrx - n as i32 * hry) >> 8;
                    if x + hp_w <= 0
                        || x >= info.width as i32
                        || y + hp_h <= 0
                        || y >= info.height as i32
                    {
                        sk.set_pixel(n, m, 1);
                    }
                }
            }
            Some(sk)
        } else {
            None
        };

        let mut gray_vals = vec![0u32; grid_cells];
        if hmmr {
            let mut pos = 0usize;
            let stride = (hgw as usize).div_ceil(8);
            let plane_max = stride
                .checked_mul(hgh as usize)
                .ok_or(PdfError::OutputLimitExceeded)?
                .min(MAX_BITMAP_BYTES);
            let mut prev_plane: Option<Bitmap> = None;
            for p_idx in (0..hbpp).rev() {
                let (raw, used) = decode_ccitt_g4_mmr(
                    payload.get(pos..).ok_or(PdfError::UnexpectedEof)?,
                    hgw as usize,
                    hgh as usize,
                    plane_max,
                )?;
                pos += used;
                let mut plane = Bitmap::from_packed(hgw, hgh, raw)?;
                if let Some(ref prev) = prev_plane {
                    plane.compose(prev, 0, 0, CombOp::Xor);
                }
                for m in 0..hgh {
                    for n in 0..hgw {
                        if plane.get_pixel(n as i32, m as i32) != 0 {
                            gray_vals[m as usize * hgw as usize + n as usize] |= 1u32 << p_idx;
                        }
                    }
                }
                prev_plane = Some(plane);
            }
        } else {
            let at: [(i8, i8); 4] = if htemplate <= 1 {
                [(3, -1), (-3, -1), (2, -2), (-2, -2)]
            } else {
                [(2, -1), (-3, -1), (2, -2), (-2, -2)]
            };
            let mut mq = MqDecoder::new(payload);
            let mut stats = vec![0u8; gb_stats_size(htemplate)];
            let mut prev_plane: Option<Bitmap> = None;
            for p_idx in (0..hbpp).rev() {
                let mut plane = decode_generic_arith(
                    &mut mq,
                    hgw,
                    hgh,
                    htemplate,
                    false,
                    &at,
                    skip_bmp.as_ref(),
                    &mut stats,
                )?;
                if let Some(ref prev) = prev_plane {
                    plane.compose(prev, 0, 0, CombOp::Xor);
                }
                for m in 0..hgh {
                    for n in 0..hgw {
                        if plane.get_pixel(n as i32, m as i32) != 0 {
                            gray_vals[m as usize * hgw as usize + n as usize] |= 1u32 << p_idx;
                        }
                    }
                }
                prev_plane = Some(plane);
            }
        }

        let mut bmp = Bitmap::new_filled(info.width, info.height, hdefpixel)?;
        let last_pat = pats.len() - 1;
        for m in 0..hgh {
            for n in 0..hgw {
                let val =
                    (gray_vals[m as usize * hgw as usize + n as usize] as usize).min(last_pat);
                let x = (hgx + m as i32 * hry + n as i32 * hrx) >> 8;
                let y = (hgy + m as i32 * hrx - n as i32 * hry) >> 8;
                bmp.compose(&pats[val], x, y, hcombop);
            }
        }
        Ok((info, bmp))
    }

    fn decode_symbol_dict(&self, refs: &[u32], data: &[u8]) -> Result<SymbolDict, PdfError> {
        if data.len() < 2 {
            return Err(PdfError::UnexpectedEof);
        }
        let flags = read_u16(data, 0)?;
        let sdhuff = (flags & 1) != 0;
        let sdrefagg = ((flags >> 1) & 1) != 0;
        let sdhuffdh_sel = ((flags >> 2) & 3) as u8;
        let sdhuffdw_sel = ((flags >> 4) & 3) as u8;
        let sdhuffbmsize_sel = ((flags >> 6) & 1) as u8;
        let sdhuffagginst_sel = ((flags >> 7) & 1) as u8;
        let reuse_used = ((flags >> 8) & 1) != 0;
        let reuse_retain = ((flags >> 9) & 1) != 0;
        let sdtemplate = ((flags >> 10) & 3) as u8;
        let sdrtemplate = ((flags >> 12) & 1) as u8;

        let mut cur = 2usize;
        let mut sd_at = [(0i8, 0i8); 4];
        if !sdhuff {
            let n_at = if sdtemplate == 0 { 4 } else { 1 };
            for slot in sd_at.iter_mut().take(n_at) {
                let ax = read_i8(data, cur)?;
                let ay = read_i8(data, cur + 1)?;
                cur += 2;
                *slot = (ax, ay);
            }
        }
        let mut sdr_at = [(0i8, 0i8); 2];
        if sdrefagg && sdrtemplate == 0 {
            for slot in &mut sdr_at {
                let ax = read_i8(data, cur)?;
                let ay = read_i8(data, cur + 1)?;
                cur += 2;
                *slot = (ax, ay);
            }
        }

        let num_ex_syms = read_u32(data, cur)? as usize;
        let num_new_syms = read_u32(data, cur + 4)? as usize;
        cur += 8;
        if num_new_syms > MAX_SYMBOLS_PER_DICT || num_ex_syms > MAX_SYMBOLS_PER_DICT {
            return Err(PdfError::OutputLimitExceeded);
        }

        let in_syms = self.collect_input_symbols(refs);
        let num_in_syms = in_syms.len();
        let total_syms = num_in_syms
            .checked_add(num_new_syms)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if total_syms > MAX_SYMBOLS_PER_DICT {
            return Err(PdfError::OutputLimitExceeded);
        }
        let mut sym_code_len = 0u8;
        while (1usize << sym_code_len) < total_syms.max(1) {
            sym_code_len += 1;
        }
        if sdrefagg && sdhuff {
            sym_code_len = sym_code_len.max(1);
        }

        // Context reuse from the last referred-to symbol dictionary.
        let last_sd = refs.iter().rev().find_map(|&r| {
            if let Some(seg) = self.find_segment(r)
                && let SegData::Symbols(ref sd) = seg.data
            {
                Some(sd)
            } else {
                None
            }
        });
        let gb_len = gb_stats_size(sdtemplate);
        let gr_len = gr_stats_size(sdrtemplate);
        let mut ctx = ArithCtx::new(gb_len, gr_len);
        if reuse_used && let Some(prev) = last_sd {
            if prev.gb_stats.len() == gb_len {
                ctx.gb_stats.copy_from_slice(&prev.gb_stats);
            }
            if prev.gr_stats.len() == gr_len {
                ctx.gr_stats.copy_from_slice(&prev.gr_stats);
            }
        }
        if sdrefagg && !sdhuff {
            ctx.iaid = vec![0u8; 1usize << sym_code_len];
        }

        let custom_huffs = self.collect_custom_huffs(refs);
        let mut ch_idx = 0usize;
        let mut next_custom = || -> Result<HuffTable, PdfError> {
            let ht = custom_huffs
                .get(ch_idx)
                .ok_or(PdfError::FilterError("missing custom huffman table"))?;
            ch_idx += 1;
            Ok((*ht).clone())
        };

        let (huff_dh, huff_dw, huff_bmsize, huff_agginst) = if sdhuff {
            let dh = match sdhuffdh_sel {
                0 => standard_huff_table(4)?,
                1 => standard_huff_table(5)?,
                _ => next_custom()?,
            };
            let dw = match sdhuffdw_sel {
                0 => standard_huff_table(2)?,
                1 => standard_huff_table(3)?,
                _ => next_custom()?,
            };
            let bm = if sdhuffbmsize_sel == 0 {
                standard_huff_table(1)?
            } else {
                next_custom()?
            };
            let ai = if sdhuffagginst_sel == 0 {
                standard_huff_table(1)?
            } else {
                next_custom()?
            };
            (Some(dh), Some(dw), Some(bm), Some(ai))
        } else {
            (None, None, None, None)
        };
        let b1_table = if sdhuff {
            Some(standard_huff_table(1)?)
        } else {
            None
        };
        let b15_table = if sdhuff && sdrefagg {
            Some(standard_huff_table(15)?)
        } else {
            None
        };

        let payload = data.get(cur..).ok_or(PdfError::UnexpectedEof)?;
        let mut mq = MqDecoder::new(payload);
        let mut br = BitReader::new(payload);
        let mut new_syms: Vec<Bitmap> = Vec::with_capacity(num_new_syms.min(1024));
        let mut hc_height = 0i32;
        let mut local_bytes = 0usize;
        let mut empty_classes = 0usize;

        while new_syms.len() < num_new_syms {
            let dh = if sdhuff {
                huff_dh
                    .as_ref()
                    .ok_or(PdfError::InvalidObject)?
                    .decode(&mut br)?
                    .ok_or(PdfError::FilterError("unexpected OOB in SDHUFFDH"))?
            } else {
                mq.decode_int(&mut ctx.iadh)
                    .ok_or(PdfError::FilterError("unexpected OOB in IADH"))?
            };
            hc_height = hc_height.wrapping_add(dh);
            if hc_height < 0 || hc_height as u32 > MAX_DIM {
                return Err(PdfError::OutputLimitExceeded);
            }
            let sy_h = hc_height as u32;
            let mut sym_width = 0i32;
            let class_start = new_syms.len();
            let mut class_widths: Vec<u32> = Vec::new();
            let mut tot_width = 0u32;

            loop {
                let dw_opt = if sdhuff {
                    huff_dw
                        .as_ref()
                        .ok_or(PdfError::InvalidObject)?
                        .decode(&mut br)?
                } else {
                    mq.decode_int(&mut ctx.iadw)
                };
                let Some(dw) = dw_opt else {
                    break;
                };
                if new_syms.len() >= num_new_syms {
                    return Err(PdfError::FilterError("too many symbols in height class"));
                }
                sym_width = sym_width.wrapping_add(dw);
                if sym_width < 0 || sym_width as u32 > MAX_DIM {
                    return Err(PdfError::OutputLimitExceeded);
                }
                let sw = sym_width as u32;

                if sdhuff && !sdrefagg {
                    class_widths.push(sw);
                    tot_width = tot_width
                        .checked_add(sw)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    // Placeholder; sliced from collective bitmap at end of height class.
                    new_syms.push(Bitmap {
                        w: sw,
                        h: sy_h,
                        stride: (sw as usize).div_ceil(8),
                        data: Vec::new(),
                    });
                } else if sdrefagg {
                    let refagg_ninst = if sdhuff {
                        huff_agginst
                            .as_ref()
                            .ok_or(PdfError::InvalidObject)?
                            .decode(&mut br)?
                            .ok_or(PdfError::FilterError("unexpected OOB in SDHUFFAGGINST"))?
                    } else {
                        mq.decode_int(&mut ctx.iaai)
                            .ok_or(PdfError::FilterError("unexpected OOB in IAAI"))?
                    };
                    if refagg_ninst <= 0 {
                        return Err(PdfError::FilterError("invalid refagg_ninst"));
                    }
                    let bmp = if refagg_ninst == 1 {
                        let sym_id = if sdhuff {
                            br.read_bits(sym_code_len)?
                        } else {
                            mq.decode_iaid(&mut ctx.iaid, sym_code_len)
                        } as usize;
                        let (rdx, rdy) = if sdhuff {
                            let b15 = b15_table.as_ref().ok_or(PdfError::InvalidObject)?;
                            let dx = b15
                                .decode(&mut br)?
                                .ok_or(PdfError::FilterError("unexpected OOB in rdx"))?;
                            let dy = b15
                                .decode(&mut br)?
                                .ok_or(PdfError::FilterError("unexpected OOB in rdy"))?;
                            (dx, dy)
                        } else {
                            let dx = mq
                                .decode_int(&mut ctx.iardx)
                                .ok_or(PdfError::FilterError("unexpected OOB in IARDX"))?;
                            let dy = mq
                                .decode_int(&mut ctx.iardy)
                                .ok_or(PdfError::FilterError("unexpected OOB in IARDY"))?;
                            (dx, dy)
                        };
                        let ref_sym = if sym_id < num_in_syms {
                            in_syms[sym_id]
                        } else {
                            new_syms
                                .get(sym_id - num_in_syms)
                                .ok_or(PdfError::FilterError("refagg sym_id out of range"))?
                        };
                        if sdhuff {
                            let bmsize = huff_bmsize
                                .as_ref()
                                .ok_or(PdfError::InvalidObject)?
                                .decode(&mut br)?
                                .ok_or(PdfError::FilterError("unexpected OOB in refagg bmsize"))?
                                as usize;
                            br.align_byte();
                            let rem = br.remaining_slice();
                            if bmsize > rem.len() {
                                return Err(PdfError::UnexpectedEof);
                            }
                            let mut rmq = MqDecoder::new(&rem[..bmsize]);
                            let b = decode_refinement_arith(
                                &mut rmq,
                                sw,
                                sy_h,
                                sdrtemplate,
                                false,
                                ref_sym,
                                rdx,
                                rdy,
                                &sdr_at,
                                &mut ctx.gr_stats,
                            )?;
                            br.skip_bytes(bmsize);
                            b
                        } else {
                            decode_refinement_arith(
                                &mut mq,
                                sw,
                                sy_h,
                                sdrtemplate,
                                false,
                                ref_sym,
                                rdx,
                                rdy,
                                &sdr_at,
                                &mut ctx.gr_stats,
                            )?
                        }
                    } else {
                        // refagg_ninst > 1: aggregate text region (§6.5.8.2.1).
                        let sb_huff_dt = standard_huff_table(11)?;
                        let sb_huff_fs = standard_huff_table(6)?;
                        let sb_huff_ds = standard_huff_table(8)?;
                        let sb_huff_rdw = standard_huff_table(15)?;
                        let sb_huff_rdh = standard_huff_table(15)?;
                        let sb_huff_rdx = standard_huff_table(15)?;
                        let sb_huff_rdy = standard_huff_table(15)?;
                        self.decode_text_region_inner(
                            sw,
                            sy_h,
                            sdhuff,
                            true,
                            1,
                            0,
                            0,
                            CombOp::Or,
                            false,
                            1, // TOPLEFT
                            sdrtemplate,
                            &sdr_at,
                            refagg_ninst as u32,
                            &in_syms,
                            &new_syms,
                            sym_code_len,
                            None,
                            TextHuffs {
                                fs: Some(&sb_huff_fs),
                                ds: Some(&sb_huff_ds),
                                dt: Some(&sb_huff_dt),
                                rdw: Some(&sb_huff_rdw),
                                rdh: Some(&sb_huff_rdh),
                                rdx: Some(&sb_huff_rdx),
                                rdy: Some(&sb_huff_rdy),
                                rsize: b1_table.as_ref(),
                                sym_id: None,
                            },
                            &mut ctx,
                            if sdhuff { None } else { Some(&mut mq) },
                            if sdhuff { Some(&mut br) } else { None },
                            true,
                        )?
                    };
                    local_bytes = local_bytes.saturating_add(bmp.data.len());
                    if local_bytes > MAX_TOTAL_ALLOC_BYTES {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    new_syms.push(bmp);
                } else {
                    let bmp = decode_generic_arith(
                        &mut mq,
                        sw,
                        sy_h,
                        sdtemplate,
                        false,
                        &sd_at,
                        None,
                        &mut ctx.gb_stats,
                    )?;
                    local_bytes = local_bytes.saturating_add(bmp.data.len());
                    if local_bytes > MAX_TOTAL_ALLOC_BYTES {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    new_syms.push(bmp);
                }
            }

            // Huffman non-refagg height-class collective bitmap (§6.5.9).
            if new_syms.len() == class_start {
                empty_classes += 1;
                if empty_classes > 64 {
                    return Err(PdfError::FilterError("jbig2 empty height class loop"));
                }
            } else {
                empty_classes = 0;
            }
            if sdhuff && !sdrefagg {
                let bmsize = huff_bmsize
                    .as_ref()
                    .ok_or(PdfError::InvalidObject)?
                    .decode(&mut br)?
                    .ok_or(PdfError::FilterError("unexpected OOB in BMSIZE"))?
                    as usize;
                br.align_byte();
                let rem = br.remaining_slice();
                let collective = if bmsize == 0 {
                    let stride = (tot_width as usize).div_ceil(8);
                    let needed = stride
                        .checked_mul(sy_h as usize)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    if needed > MAX_BITMAP_BYTES || needed > rem.len() {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    let b =
                        Bitmap::from_packed_collective(tot_width, sy_h, rem[..needed].to_vec())?;
                    br.skip_bytes(needed);
                    b
                } else {
                    if bmsize > rem.len() {
                        return Err(PdfError::UnexpectedEof);
                    }
                    let stride = (tot_width as usize).div_ceil(8);
                    let max_bytes = stride
                        .checked_mul(sy_h as usize)
                        .ok_or(PdfError::OutputLimitExceeded)?
                        .min(MAX_BITMAP_BYTES);
                    let (raw, _) = decode_ccitt_g4_mmr(
                        &rem[..bmsize],
                        tot_width as usize,
                        sy_h as usize,
                        max_bytes,
                    )?;
                    br.skip_bytes(bmsize);
                    Bitmap::from_packed_collective(tot_width, sy_h, raw)?
                };
                let mut x_off = 0u32;
                for (k, &cw) in class_widths.iter().enumerate() {
                    let sliced = collective.slice_sub(x_off, 0, cw, sy_h)?;
                    local_bytes = local_bytes.saturating_add(sliced.data.len());
                    if local_bytes > MAX_TOTAL_ALLOC_BYTES {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    new_syms[class_start + k] = sliced;
                    x_off += cw;
                }
            }
        }

        // Export flags (§6.5.10).
        let mut exported = Vec::with_capacity(num_ex_syms.min(1024));
        let mut ex_flag = false;
        let mut idx = 0usize;
        let mut exported_bytes = 0usize;
        let mut export_iters = 0usize;
        let mut zero_runs = 0usize;
        let max_export_iters = total_syms.saturating_mul(2).saturating_add(32);
        while idx < total_syms {
            export_iters += 1;
            if export_iters > max_export_iters {
                return Err(PdfError::FilterError(
                    "jbig2 export run loop exceeded limit",
                ));
            }
            let run = if sdhuff {
                b1_table
                    .as_ref()
                    .ok_or(PdfError::InvalidObject)?
                    .decode(&mut br)?
                    .ok_or(PdfError::FilterError("unexpected OOB in exrunlength"))?
            } else {
                mq.decode_int(&mut ctx.iaex)
                    .ok_or(PdfError::FilterError("unexpected OOB in IAEX"))?
            };
            if run < 0 {
                return Err(PdfError::FilterError("negative export run length"));
            }
            let r = run as usize;
            if r == 0 {
                zero_runs += 1;
                if zero_runs > 16 {
                    return Err(PdfError::FilterError("jbig2 consecutive zero export runs"));
                }
            } else {
                zero_runs = 0;
            }
            if idx.saturating_add(r) > total_syms {
                return Err(PdfError::FilterError("export run exceeds total symbols"));
            }
            if ex_flag {
                for j in idx..idx + r {
                    let bmp = if j < num_in_syms {
                        in_syms[j].clone()
                    } else {
                        new_syms[j - num_in_syms].clone()
                    };
                    exported_bytes = exported_bytes.saturating_add(bmp.data.len());
                    if exported_bytes > MAX_TOTAL_ALLOC_BYTES {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    exported.push(bmp);
                }
            }
            idx += r;
            ex_flag = !ex_flag;
        }
        if exported.len() != num_ex_syms {
            // Keep tolerant only if strictly fewer? No: T.88 guarantees match.
            return Err(PdfError::FilterError("exported symbol count mismatch"));
        }

        let (gb_stats, gr_stats) = if reuse_retain {
            (ctx.gb_stats, ctx.gr_stats)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(SymbolDict {
            exported,
            gb_stats,
            gr_stats,
        })
    }

    fn decode_text_region(
        &self,
        refs: &[u32],
        data: &[u8],
    ) -> Result<(RegionSegmentInfo, Bitmap), PdfError> {
        let info = parse_region_segment_info(data)?;
        let off = info.header_len;
        if data.len() < off + 2 {
            return Err(PdfError::UnexpectedEof);
        }
        let flags = read_u16(data, off)?;
        let sbhuff = (flags & 1) != 0;
        let sbrefine = ((flags >> 1) & 1) != 0;
        let sblog_strips = ((flags >> 2) & 3) as u32;
        let sbstrips = 1u32 << sblog_strips;
        let refcorner = ((flags >> 4) & 3) as u8;
        let transposed = ((flags >> 6) & 1) != 0;
        let sbcombop = CombOp::from_u8(((flags >> 7) & 3) as u8);
        let sbdefpixel = ((flags >> 9) & 1) as u8;
        let ds_raw = (flags >> 10) & 0x1F;
        let sbdsoffset = if ds_raw >= 16 {
            ds_raw as i32 - 32
        } else {
            ds_raw as i32
        };
        let sbrtemplate = ((flags >> 15) & 1) as u8;
        let mut cur = off + 2;

        let mut h_fs = None;
        let mut h_ds = None;
        let mut h_dt = None;
        let mut h_rdw = None;
        let mut h_rdh = None;
        let mut h_rdx = None;
        let mut h_rdy = None;
        let mut h_rsize = None;
        let custom_huffs = self.collect_custom_huffs(refs);
        let mut ch_idx = 0usize;
        let mut next_custom = || -> Result<HuffTable, PdfError> {
            let ht = custom_huffs
                .get(ch_idx)
                .ok_or(PdfError::FilterError("missing custom huffman table"))?;
            ch_idx += 1;
            Ok((*ht).clone())
        };

        if sbhuff {
            let hf = read_u16(data, cur)?;
            cur += 2;
            h_fs = Some(match hf & 3 {
                0 => standard_huff_table(6)?,
                1 => standard_huff_table(7)?,
                _ => next_custom()?,
            });
            h_ds = Some(match (hf >> 2) & 3 {
                0 => standard_huff_table(8)?,
                1 => standard_huff_table(9)?,
                2 => standard_huff_table(10)?,
                _ => next_custom()?,
            });
            h_dt = Some(match (hf >> 4) & 3 {
                0 => standard_huff_table(11)?,
                1 => standard_huff_table(12)?,
                2 => standard_huff_table(13)?,
                _ => next_custom()?,
            });
            h_rdw = Some(match (hf >> 6) & 3 {
                0 => standard_huff_table(14)?,
                1 => standard_huff_table(15)?,
                _ => next_custom()?,
            });
            h_rdh = Some(match (hf >> 8) & 3 {
                0 => standard_huff_table(14)?,
                1 => standard_huff_table(15)?,
                _ => next_custom()?,
            });
            h_rdx = Some(match (hf >> 10) & 3 {
                0 => standard_huff_table(14)?,
                1 => standard_huff_table(15)?,
                _ => next_custom()?,
            });
            h_rdy = Some(match (hf >> 12) & 3 {
                0 => standard_huff_table(14)?,
                1 => standard_huff_table(15)?,
                _ => next_custom()?,
            });
            h_rsize = Some(if ((hf >> 14) & 1) == 0 {
                standard_huff_table(1)?
            } else {
                next_custom()?
            });
        }

        let mut sbr_at = [(0i8, 0i8); 2];
        if sbrefine && sbrtemplate == 0 {
            for slot in &mut sbr_at {
                let ax = read_i8(data, cur)?;
                let ay = read_i8(data, cur + 1)?;
                cur += 2;
                *slot = (ax, ay);
            }
        }

        let num_instances = read_u32(data, cur)?;
        cur += 4;
        if num_instances as usize > MAX_TEXT_INSTANCES {
            return Err(PdfError::OutputLimitExceeded);
        }

        let syms = self.collect_input_symbols(refs);
        if syms.is_empty() && num_instances > 0 {
            return Err(PdfError::FilterError("text region has no symbols"));
        }
        let mut sym_code_len = 0u8;
        while (1usize << sym_code_len) < syms.len().max(1) {
            sym_code_len += 1;
        }

        let payload = data.get(cur..).ok_or(PdfError::UnexpectedEof)?;
        let mut ctx = ArithCtx::new(0, gr_stats_size(sbrtemplate));
        if !sbhuff {
            ctx.iaid = vec![0u8; 1usize << sym_code_len];
        }

        let mut mq = MqDecoder::new(payload);
        let mut br = BitReader::new(payload);
        let sym_id_table = if sbhuff {
            Some(decode_symbol_id_huff(&mut br, syms.len())?)
        } else {
            None
        };

        let bmp = self.decode_text_region_inner(
            info.width,
            info.height,
            sbhuff,
            sbrefine,
            sbstrips,
            sbdefpixel,
            sbdsoffset,
            sbcombop,
            transposed,
            refcorner,
            sbrtemplate,
            &sbr_at,
            num_instances,
            &syms,
            &[],
            sym_code_len,
            None,
            TextHuffs {
                fs: h_fs.as_ref(),
                ds: h_ds.as_ref(),
                dt: h_dt.as_ref(),
                rdw: h_rdw.as_ref(),
                rdh: h_rdh.as_ref(),
                rdx: h_rdx.as_ref(),
                rdy: h_rdy.as_ref(),
                rsize: h_rsize.as_ref(),
                sym_id: sym_id_table.as_ref(),
            },
            &mut ctx,
            if sbhuff { None } else { Some(&mut mq) },
            if sbhuff { Some(&mut br) } else { None },
            false,
        )?;
        Ok((info, bmp))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_text_region_inner(
        &self,
        w: u32,
        h: u32,
        sbhuff: bool,
        sbrefine: bool,
        sbstrips: u32,
        sbdefpixel: u8,
        sbdsoffset: i32,
        sbcombop: CombOp,
        transposed: bool,
        refcorner: u8,
        sbrtemplate: u8,
        sbr_at: &[(i8, i8); 2],
        num_instances: u32,
        in_syms: &[&Bitmap],
        new_syms: &[Bitmap],
        sym_code_len: u8,
        agg_sym_id_override: Option<HuffTable>,
        huffs: TextHuffs<'_>,
        ctx: &mut ArithCtx,
        mut mq: Option<&mut MqDecoder<'_>>,
        mut br: Option<&mut BitReader<'_>>,
        consume_strip_oob: bool,
    ) -> Result<Bitmap, PdfError> {
        let _ = agg_sym_id_override;
        let mut bmp = Bitmap::new_filled(w, h, sbdefpixel)?;
        if num_instances == 0 {
            return Ok(bmp);
        }
        let num_in = in_syms.len();
        let total_syms = num_in + new_syms.len();
        let mut strip_t = if sbhuff {
            let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
            huffs
                .dt
                .ok_or(PdfError::InvalidObject)?
                .decode(b)?
                .ok_or(PdfError::FilterError("unexpected OOB in initial STRIPT"))?
        } else {
            let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
            m.decode_int(&mut ctx.iadt)
                .ok_or(PdfError::FilterError("unexpected OOB in initial IADT"))?
        }
        .wrapping_neg()
        .wrapping_mul(sbstrips as i32);

        let mut first_s = 0i32;
        let mut ninst = 0u32;
        let mut log_strips = 0u8;
        while (1u32 << log_strips) < sbstrips {
            log_strips += 1;
        }

        while ninst < num_instances {
            let dt = if sbhuff {
                let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                huffs
                    .dt
                    .ok_or(PdfError::InvalidObject)?
                    .decode(b)?
                    .ok_or(PdfError::FilterError("unexpected OOB in DT"))?
            } else {
                let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                m.decode_int(&mut ctx.iadt)
                    .ok_or(PdfError::FilterError("unexpected OOB in IADT"))?
            };
            strip_t = strip_t.wrapping_add(dt.wrapping_mul(sbstrips as i32));

            let mut first_in_strip = true;
            let mut cur_s = 0i32;
            while ninst < num_instances {
                if first_in_strip {
                    let dfs = if sbhuff {
                        let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        huffs
                            .fs
                            .ok_or(PdfError::InvalidObject)?
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in DFS"))?
                    } else {
                        let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        m.decode_int(&mut ctx.iafs)
                            .ok_or(PdfError::FilterError("unexpected OOB in IAFS"))?
                    };
                    first_s = first_s.wrapping_add(dfs);
                    cur_s = first_s;
                    first_in_strip = false;
                } else {
                    let ids_opt = if sbhuff {
                        let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        huffs.ds.ok_or(PdfError::InvalidObject)?.decode(b)?
                    } else {
                        let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        m.decode_int(&mut ctx.iads)
                    };
                    let Some(ids) = ids_opt else {
                        break;
                    };
                    cur_s = cur_s.wrapping_add(ids).wrapping_add(sbdsoffset);
                }

                let t_off = if sbstrips == 1 {
                    0
                } else if sbhuff {
                    let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    b.read_bits(log_strips)? as i32
                } else {
                    let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    m.decode_int(&mut ctx.iait)
                        .ok_or(PdfError::FilterError("unexpected OOB in IAIT"))?
                };
                let t = strip_t.wrapping_add(t_off);

                let sym_id = if sbhuff {
                    let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    if let Some(id_ht) = huffs.sym_id {
                        id_ht
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in sym id"))?
                            as usize
                    } else {
                        b.read_bits(sym_code_len)? as usize
                    }
                } else {
                    let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    m.decode_iaid(&mut ctx.iaid, sym_code_len) as usize
                };
                if sym_id >= total_syms {
                    return Err(PdfError::FilterError("text region sym_id out of range"));
                }
                let base_sym = if sym_id < num_in {
                    in_syms[sym_id]
                } else {
                    &new_syms[sym_id - num_in]
                };

                let ri = if !sbrefine {
                    0
                } else if sbhuff {
                    let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    b.read_bit()? as i32
                } else {
                    let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                    m.decode_int(&mut ctx.iari)
                        .ok_or(PdfError::FilterError("unexpected OOB in IARI"))?
                };

                let refined_owned: Option<Bitmap> = if ri != 0 {
                    let (rdw, rdh, rdx, rdy) = if sbhuff {
                        let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        let dw = huffs
                            .rdw
                            .ok_or(PdfError::InvalidObject)?
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in RDW"))?;
                        let dh = huffs
                            .rdh
                            .ok_or(PdfError::InvalidObject)?
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in RDH"))?;
                        let dx = huffs
                            .rdx
                            .ok_or(PdfError::InvalidObject)?
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in RDX"))?;
                        let dy = huffs
                            .rdy
                            .ok_or(PdfError::InvalidObject)?
                            .decode(b)?
                            .ok_or(PdfError::FilterError("unexpected OOB in RDY"))?;
                        (dw, dh, dx, dy)
                    } else {
                        let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        let dw = m
                            .decode_int(&mut ctx.iardw)
                            .ok_or(PdfError::FilterError("unexpected OOB in IARDW"))?;
                        let dh = m
                            .decode_int(&mut ctx.iardh)
                            .ok_or(PdfError::FilterError("unexpected OOB in IARDH"))?;
                        let dx = m
                            .decode_int(&mut ctx.iardx)
                            .ok_or(PdfError::FilterError("unexpected OOB in IARDX"))?;
                        let dy = m
                            .decode_int(&mut ctx.iardy)
                            .ok_or(PdfError::FilterError("unexpected OOB in IARDY"))?;
                        (dw, dh, dx, dy)
                    };
                    let rw_i = (base_sym.w as i32).wrapping_add(rdw);
                    let rh_i = (base_sym.h as i32).wrapping_add(rdh);
                    if rw_i < 0 || rh_i < 0 || rw_i as u32 > MAX_DIM || rh_i as u32 > MAX_DIM {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    let ref_dx = (rdw >> 1).wrapping_add(rdx);
                    let ref_dy = (rdh >> 1).wrapping_add(rdy);
                    let b = if sbhuff {
                        let br_mut = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        let rsize = huffs
                            .rsize
                            .ok_or(PdfError::InvalidObject)?
                            .decode(br_mut)?
                            .ok_or(PdfError::FilterError("unexpected OOB in RSIZE"))?
                            as usize;
                        br_mut.align_byte();
                        let rem = br_mut.remaining_slice();
                        if rsize > rem.len() {
                            return Err(PdfError::UnexpectedEof);
                        }
                        let mut rmq = MqDecoder::new(&rem[..rsize]);
                        let dec = decode_refinement_arith(
                            &mut rmq,
                            rw_i as u32,
                            rh_i as u32,
                            sbrtemplate,
                            false,
                            base_sym,
                            ref_dx,
                            ref_dy,
                            sbr_at,
                            &mut ctx.gr_stats,
                        )?;
                        br_mut.skip_bytes(rsize);
                        dec
                    } else {
                        let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        decode_refinement_arith(
                            m,
                            rw_i as u32,
                            rh_i as u32,
                            sbrtemplate,
                            false,
                            base_sym,
                            ref_dx,
                            ref_dy,
                            sbr_at,
                            &mut ctx.gr_stats,
                        )?
                    };
                    Some(b)
                } else {
                    None
                };

                let sym = refined_owned.as_ref().unwrap_or(base_sym);
                let wi = sym.w as i32;
                let hi = sym.h as i32;

                // Exact ITU-T T.88 §6.4.11 placement across all 8 (refcorner, transposed) cases.
                let (px, py) = if !transposed {
                    match refcorner {
                        0 => {
                            // BOTTOMLEFT
                            let p = (cur_s, t.wrapping_sub(hi - 1));
                            cur_s = cur_s.wrapping_add(wi - 1);
                            p
                        }
                        1 => {
                            // TOPLEFT
                            let p = (cur_s, t);
                            cur_s = cur_s.wrapping_add(wi - 1);
                            p
                        }
                        2 => {
                            // BOTTOMRIGHT
                            cur_s = cur_s.wrapping_add(wi - 1);
                            (cur_s.wrapping_sub(wi - 1), t.wrapping_sub(hi - 1))
                        }
                        _ => {
                            // TOPRIGHT
                            cur_s = cur_s.wrapping_add(wi - 1);
                            (cur_s.wrapping_sub(wi - 1), t)
                        }
                    }
                } else {
                    match refcorner {
                        0 => {
                            // BOTTOMLEFT
                            cur_s = cur_s.wrapping_add(hi - 1);
                            (t, cur_s.wrapping_sub(hi - 1))
                        }
                        1 => {
                            // TOPLEFT
                            let p = (t, cur_s);
                            cur_s = cur_s.wrapping_add(hi - 1);
                            p
                        }
                        2 => {
                            // BOTTOMRIGHT
                            cur_s = cur_s.wrapping_add(hi - 1);
                            (t.wrapping_sub(wi - 1), cur_s.wrapping_sub(hi - 1))
                        }
                        _ => {
                            // TOPRIGHT
                            let p = (t.wrapping_sub(wi - 1), cur_s);
                            cur_s = cur_s.wrapping_add(hi - 1);
                            p
                        }
                    }
                };

                bmp.compose(sym, px, py, sbcombop);
                ninst += 1;
                if ninst == num_instances && consume_strip_oob {
                    let _ = if sbhuff {
                        let b = br.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        huffs.ds.ok_or(PdfError::InvalidObject)?.decode(b)?
                    } else {
                        let m = mq.as_deref_mut().ok_or(PdfError::InvalidObject)?;
                        m.decode_int(&mut ctx.iads)
                    };
                }
            }
        }
        Ok(bmp)
    }
}

struct TextHuffs<'a> {
    fs: Option<&'a HuffTable>,
    ds: Option<&'a HuffTable>,
    dt: Option<&'a HuffTable>,
    rdw: Option<&'a HuffTable>,
    rdh: Option<&'a HuffTable>,
    rdx: Option<&'a HuffTable>,
    rdy: Option<&'a HuffTable>,
    rsize: Option<&'a HuffTable>,
    sym_id: Option<&'a HuffTable>,
}

fn find_ffac_after(buf: &[u8], start: usize) -> Option<usize> {
    let mut i = start.saturating_sub(4);
    while i + 6 <= buf.len() {
        if buf[i] == 0xFF && buf[i + 1] == 0xAC {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn process_stream(state: &mut DecoderState, src: &[u8]) -> Result<(), PdfError> {
    if src.is_empty() {
        return Ok(());
    }
    let mut pos = 0usize;
    let mut random_access = false;
    if src.len() >= 9 && src[..8] == FILE_HEADER_ID {
        let fflags = src[8];
        random_access = (fflags & 1) == 0;
        let unknown_pages = (fflags & 2) != 0;
        pos = if unknown_pages { 9 } else { 13 };
        if pos > src.len() {
            return Err(PdfError::UnexpectedEof);
        }
    }

    let mut all_refs = Vec::new();
    if random_access {
        let mut headers = Vec::new();
        while pos < src.len() && headers.len() < MAX_SEGMENTS {
            let hdr = parse_seg_header(src, &mut pos, &mut all_refs)?;
            let is_eof = hdr.seg_type == 51;
            headers.push(hdr);
            if is_eof {
                break;
            }
        }
        let mut data_pos = pos;
        for hdr in headers {
            let refs = all_refs[hdr.refs_start..hdr.refs_start + hdr.refs_len].to_vec();
            let unknown_len = hdr.data_len == 0xFFFF_FFFF;
            if unknown_len {
                let slice = src.get(data_pos..).ok_or(PdfError::UnexpectedEof)?;
                let used = state.process_segment(hdr, refs, slice, true)?;
                data_pos = data_pos.saturating_add(used).min(src.len());
            } else {
                let end = data_pos
                    .checked_add(hdr.data_len as usize)
                    .ok_or(PdfError::UnexpectedEof)?;
                let slice = src.get(data_pos..end).ok_or(PdfError::UnexpectedEof)?;
                state.process_segment(hdr, refs, slice, false)?;
                data_pos = end;
            }
            if hdr.seg_type == 51 {
                break;
            }
        }
    } else {
        let mut count = 0usize;
        while pos < src.len() && count < MAX_SEGMENTS {
            let hdr = parse_seg_header(src, &mut pos, &mut all_refs)?;
            let refs = all_refs[hdr.refs_start..hdr.refs_start + hdr.refs_len].to_vec();
            let unknown_len = hdr.data_len == 0xFFFF_FFFF;
            if unknown_len {
                let slice = src.get(pos..).ok_or(PdfError::UnexpectedEof)?;
                let used = state.process_segment(hdr, refs, slice, true)?;
                pos = pos.saturating_add(used).min(src.len());
            } else {
                let end = pos
                    .checked_add(hdr.data_len as usize)
                    .ok_or(PdfError::UnexpectedEof)?;
                let slice = src.get(pos..end).ok_or(PdfError::UnexpectedEof)?;
                state.process_segment(hdr, refs, slice, false)?;
                pos = end;
            }
            count += 1;
            if hdr.seg_type == 51 {
                break;
            }
        }
    }
    Ok(())
}

/// Decodes a JBIG2 stream (plus optional `/JBIG2Globals`) returning `(width, height, bytes)`
/// in native JBIG2 polarity (`1` = black ink, `0` = white background).
pub(crate) fn decode_jbig2_bitmap(
    globals: &[u8],
    data: &[u8],
    max_output: usize,
) -> Result<(u32, u32, Vec<u8>), PdfError> {
    let mut state = DecoderState::new();
    if !globals.is_empty() {
        process_stream(&mut state, globals)?;
    }
    process_stream(&mut state, data)?;

    let Some(page) = state.page else {
        return Err(PdfError::FilterError("jbig2 stream missing page info"));
    };
    let mut bmp = match page.bmp {
        Some(b) => b,
        None => Bitmap::new_filled(page.width, page.height.max(1), page.default_pixel)?,
    };
    let rem = bmp.w & 7;
    if rem != 0 && bmp.stride > 0 {
        let mask = 0xFFu8 << (8 - rem);
        for row in 0..bmp.h as usize {
            bmp.data[row * bmp.stride + bmp.stride - 1] &= mask;
        }
    }
    let _ = page.default_comb_op;
    if bmp.data.len() > max_output {
        return Err(PdfError::OutputLimitExceeded);
    }
    Ok((bmp.w, bmp.h, bmp.data))
}

/// Decodes a PDF `/JBIG2Decode` stream (plus optional `/JBIG2Globals`) into packed 1-bpc rows
/// using PDF polarity (`0` = black ink, `1` = white background).
pub fn decode_jbig2(globals: &[u8], data: &[u8], max_output: usize) -> Result<Vec<u8>, PdfError> {
    let (_w, _h, mut bytes) = decode_jbig2_bitmap(globals, data, max_output)?;
    for b in &mut bytes {
        *b ^= 0xFF;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_huff_tables_all_build() {
        for id in 1..=15 {
            let ht = standard_huff_table(id).expect("standard table builds");
            assert!(ht.max_len > 0 && ht.max_len <= 10);
        }
    }

    #[test]
    fn rejects_huge_dimensions_and_delgado() {
        // PageInfo 1 x 536870912
        let mut s = Vec::new();
        s.extend_from_slice(&0u32.to_be_bytes());
        s.push(48);
        s.push(0);
        s.push(1);
        s.extend_from_slice(&19u32.to_be_bytes());
        s.extend_from_slice(&1u32.to_be_bytes());
        s.extend_from_slice(&536_870_912u32.to_be_bytes());
        s.extend_from_slice(&[0u8; 11]);
        assert!(decode_jbig2(&[], &s, 1024 * 1024).is_err());
    }

    #[test]
    fn decodes_all_111_serenity_jbig2_streams_if_present() {
        let dir = std::path::Path::new("pdf_arena_repo/jbig2");
        let pbm_path = dir.join("imagen.pbm");
        if !pbm_path.exists() {
            return;
        }
        let pbm = std::fs::read(&pbm_path).expect("read imagen.pbm");
        let mut parts = pbm.splitn(3, |&b| b == b'\n');
        let _magic = parts.next().unwrap();
        let _dims = parts.next().unwrap();
        let expected = parts.next().unwrap();

        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                name.ends_with(".jb2") && !name.ends_with(".globales.jb2")
            })
            .collect();
        entries.sort();
        assert_eq!(entries.len(), 111, "expected 111 SerenityOS streams");

        let mut failed = Vec::new();
        for path in &entries {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap();
            let data = std::fs::read(path).expect("read .jb2");
            let glob_path = dir.join(format!("{stem}.globales.jb2"));
            let globals = if glob_path.exists() {
                std::fs::read(glob_path).expect("read .globales.jb2")
            } else {
                Vec::new()
            };
            match decode_jbig2_bitmap(&globals, &data, 4 * 1024 * 1024) {
                Ok((w, h, got)) => {
                    if w != 399 || h != 400 || got.len() != expected.len() || got != expected {
                        let diff_bits: u64 = got
                            .iter()
                            .zip(expected.iter())
                            .map(|(&a, &b)| u64::from((a ^ b).count_ones()))
                            .sum();
                        failed.push(format!("{stem}: w={w} h={h} diff_bits={diff_bits}"));
                    }
                }
                Err(e) => {
                    failed.push(format!("{stem}: ERR {e:?}"));
                }
            }
        }
        assert!(
            failed.is_empty(),
            "{}/{} JBIG2 streams failed:\n{}",
            failed.len(),
            entries.len(),
            failed.join("\n")
        );
    }

    #[test]
    fn hostile_jbig2_export_zero_run_loop_returns_err_fast() {
        // SymbolDict segment: flags=0 (arith), retained=0, num_ex_syms=1, num_new_syms=1,
        // followed by crafted EOF-stuffing payload that repeats zero IAEX runs.
        let mut seg = Vec::new();
        seg.extend_from_slice(&0u32.to_be_bytes()); // seg num 0
        seg.push(0); // type 0 (SymbolDict), short refs
        seg.push(0); // ref count 0
        seg.push(0); // page assoc 0
        let mut body = Vec::new();
        body.extend_from_slice(&0u16.to_be_bytes()); // flags = 0
        body.extend_from_slice(&[0x02, 0xFF, 0xFD, 0xFF, 0xFE, 0xFE, 0xFE, 0xFE]); // AT pixels
        body.extend_from_slice(&1u32.to_be_bytes()); // num_ex_syms = 1
        body.extend_from_slice(&1u32.to_be_bytes()); // num_new_syms = 1
        body.extend_from_slice(&[0x94, 0xa8, 0xba, 0x7f, 0xff, 0x7f, 0xff, 0xac]);
        seg.extend_from_slice(&(body.len() as u32).to_be_bytes());
        seg.extend_from_slice(&body);

        let res = decode_jbig2_bitmap(&[], &seg, 1024 * 1024);
        assert!(res.is_err(), "expected fast error on hostile SymbolDict");
    }
}
