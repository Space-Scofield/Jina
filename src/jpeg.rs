//! Zero-dependency Baseline (`SOF0`) and Extended Sequential 8-bit (`SOF1`) JPEG decoder.
//!
//! Pure safe Rust implementation of ISO/IEC 10918-1 for PDF `/DCTDecode` streams:
//! supports `DQT` (8/16-bit), `DHT` (canonical Huffman with 8-bit fast LUT),
//! `DRI`/`RST0..=RST7`, `APP14` Adobe color transform (`0`, `1`, `2`), arbitrary
//! `1..=4` sampling factors, interleaved and non-interleaved scans, and integer
//! IJG-style 8x8 IDCT.

use crate::PdfError;
use crate::display_list::rgba8;
use crate::rasterizer::{cmyk_to_srgb, gray_to_srgb};

const MAX_JPEG_DIM: u32 = 32_768;
const MAX_COMPONENTS: usize = 4;
const MAX_TABLES: usize = 4;
const MAX_PADDED_PLANE_BYTES: usize = 128 * 1024 * 1024;

/// Zigzag scan index -> natural 8x8 row-major index.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Decoded raw pixel buffer returned by [`decode_jpeg`].
#[derive(Debug, Clone)]
pub struct DecodedJpeg {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub is_cmyk: bool,
    pub data: Vec<u8>,
}

#[derive(Clone)]
struct HuffTable {
    /// 8-bit fast LUT: `(bit_len << 8) | sym` when `1 <= bit_len <= 8`, else `0`.
    fast: [u16; 256],
    /// Minimum canonical code for bit length `len` (`1..=16`).
    first_code: [u32; 17],
    /// Starting index in `vals` for bit length `len` (`1..=16`).
    first_idx: [usize; 17],
    /// Number of codes for bit length `len` (`1..=16`).
    counts: [u32; 17],
    vals: Vec<u8>,
    valid: bool,
}

impl Default for HuffTable {
    fn default() -> Self {
        Self {
            fast: [0u16; 256],
            first_code: [0u32; 17],
            first_idx: [0usize; 17],
            counts: [0u32; 17],
            vals: Vec::new(),
            valid: false,
        }
    }
}

impl HuffTable {
    fn build(&mut self, counts_16: &[u8; 16], syms: &[u8]) -> Result<(), PdfError> {
        self.fast = [0u16; 256];
        self.first_code = [0u32; 17];
        self.first_idx = [0usize; 17];
        self.counts = [0u32; 17];
        self.vals.clear();
        self.vals.extend_from_slice(syms);

        let mut code = 0u32;
        let mut idx = 0usize;
        for len in 1..=16usize {
            let cnt = u32::from(counts_16[len - 1]);
            self.counts[len] = cnt;
            self.first_code[len] = code;
            self.first_idx[len] = idx;

            if code.saturating_add(cnt) > (1u32 << len) {
                return Err(PdfError::FilterError("invalid jpeg huffman table"));
            }

            if len <= 8 {
                let shift = 8 - len;
                let span = 1usize << shift;
                for j in 0..cnt {
                    let sym = syms[idx + j as usize];
                    let entry = ((len as u16) << 8) | u16::from(sym);
                    let base = ((code + j) as usize) << shift;
                    for slot in &mut self.fast[base..base + span] {
                        *slot = entry;
                    }
                }
            }

            code += cnt;
            idx += cnt as usize;
            code <<= 1;
        }
        self.valid = true;
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct ComponentSpec {
    id: u8,
    h_samp: u8,
    v_samp: u8,
    tq: u8,
    /// Active dimensions in pixels (unpadded).
    comp_w: usize,
    comp_h: usize,
    /// Stride and height rounded up to full 8x8 blocks (or MCU multiples).
    stride: usize,
    padded_h: usize,
}

/// MSB-first bit reader over JPEG entropy-coded scan data with `0xFF 0x00` unstuffing.
struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
    hit_marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            hit_marker: None,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bits <= 56 && self.hit_marker.is_none() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == 0xFF {
                match self.data.get(self.pos + 1).copied() {
                    Some(0x00) => {
                        self.pos += 2;
                        self.buf = (self.buf << 8) | 0xFF;
                        self.bits += 8;
                    }
                    Some(0xFF) => {
                        self.pos += 1;
                    }
                    Some(m) => {
                        self.hit_marker = Some(m);
                        break;
                    }
                    None => {
                        break;
                    }
                }
            } else {
                self.pos += 1;
                self.buf = (self.buf << 8) | u64::from(b);
                self.bits += 8;
            }
        }
    }

    #[inline]
    fn peek_bits(&mut self, n: u8) -> u32 {
        if self.bits < n {
            self.refill();
        }
        if n == 0 || self.bits == 0 {
            return 0;
        }
        let avail = self.bits;
        if avail >= n {
            ((self.buf >> (avail - n)) & ((1u64 << n) - 1)) as u32
        } else {
            ((self.buf & ((1u64 << avail) - 1)) << (n - avail)) as u32
        }
    }

    #[inline]
    fn consume(&mut self, n: u8) {
        if n >= self.bits {
            self.buf = 0;
            self.bits = 0;
        } else {
            self.bits -= n;
            self.buf &= (1u64 << self.bits) - 1;
        }
    }

    #[inline]
    fn decode_huff(&mut self, table: &HuffTable) -> Result<u8, PdfError> {
        if self.bits < 16 {
            self.refill();
        }
        if self.bits == 0 {
            return Err(PdfError::FilterError("unexpected end of jpeg scan"));
        }

        let top8 = if self.bits >= 8 {
            ((self.buf >> (self.bits - 8)) & 0xFF) as usize
        } else {
            ((self.buf & ((1u64 << self.bits) - 1)) << (8 - self.bits)) as usize
        };
        let entry = table.fast[top8];
        if entry != 0 {
            let len = (entry >> 8) as u8;
            if len <= self.bits {
                self.consume(len);
                return Ok((entry & 0xFF) as u8);
            }
            return Err(PdfError::FilterError("truncated jpeg huffman code"));
        }

        // Slow path for codes of length 9..=16.
        let mut code = 0u32;
        for len in 1..=16u8 {
            if self.bits < len {
                self.refill();
                if self.bits < len {
                    return Err(PdfError::FilterError("truncated jpeg huffman code"));
                }
            }
            let bit = ((self.buf >> (self.bits - len)) & 1) as u32;
            code = (code << 1) | bit;
            let l = len as usize;
            let cnt = table.counts[l];
            if cnt > 0 {
                let first = table.first_code[l];
                if code >= first && code - first < cnt {
                    let sym = table.vals[table.first_idx[l] + (code - first) as usize];
                    self.consume(len);
                    return Ok(sym);
                }
            }
        }
        Err(PdfError::FilterError("invalid jpeg huffman code"))
    }

    #[inline]
    fn receive_extend(&mut self, n: u8) -> Result<i32, PdfError> {
        if n == 0 {
            return Ok(0);
        }
        if n > 16 {
            return Err(PdfError::FilterError("invalid jpeg magnitude bits"));
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(PdfError::FilterError("truncated jpeg coefficient bits"));
            }
        }
        let v = self.peek_bits(n) as i32;
        self.consume(n);
        let half = 1i32 << (n - 1);
        if v < half {
            Ok(v - (2 * half - 1))
        } else {
            Ok(v)
        }
    }

    fn consume_restart(&mut self) {
        self.buf = 0;
        self.bits = 0;
        if let Some(m) = self.hit_marker {
            if (0xD0..=0xD7).contains(&m) {
                self.hit_marker = None;
                self.pos = (self.pos + 2).min(self.data.len());
            }
            return;
        }
        while self.pos < self.data.len() && self.data[self.pos] != 0xFF {
            self.pos += 1;
        }
        while self.pos + 1 < self.data.len()
            && self.data[self.pos] == 0xFF
            && self.data[self.pos + 1] == 0xFF
        {
            self.pos += 1;
        }
        if self.pos + 1 < self.data.len()
            && self.data[self.pos] == 0xFF
            && (0xD0..=0xD7).contains(&self.data[self.pos + 1])
        {
            self.pos += 2;
        }
    }

    fn finish_scan_pos(&mut self) -> usize {
        if let Some(m) = self.hit_marker {
            let _ = m;
            return self.pos;
        }
        let mut p = self.pos;
        while p + 1 < self.data.len() {
            if self.data[p] == 0xFF {
                let next = self.data[p + 1];
                if next == 0x00 {
                    p += 2;
                    continue;
                }
                if next == 0xFF {
                    p += 1;
                    continue;
                }
                return p;
            }
            p += 1;
        }
        self.data.len()
    }
}

/// Arithmetic right shift after adding rounding bias `1 << (n - 1)`.
#[inline]
const fn descale(x: i64, n: u32) -> i64 {
    (x + (1i64 << (n - 1))) >> n
}

/// Integer IJG ISLOW 8x8 IDCT with level shift `+128` and clamp to `[0, 255]`.
fn idct_8x8(coeffs: &[i32; 64], dst: &mut [u8], stride: usize, dst_off: usize) {
    const FIX_0_298631336: i64 = 2446;
    const FIX_0_390180644: i64 = 3196;
    const FIX_0_541196100: i64 = 4433;
    const FIX_0_765366865: i64 = 6270;
    const FIX_0_899976223: i64 = 7373;
    const FIX_1_175875602: i64 = 9633;
    const FIX_1_501321110: i64 = 12299;
    const FIX_1_847759065: i64 = 15137;
    const FIX_1_961570560: i64 = 16069;
    const FIX_2_053119869: i64 = 16819;
    const FIX_2_562915447: i64 = 20995;
    const FIX_3_072711026: i64 = 25172;
    const CONST_BITS: u32 = 13;
    const PASS1_BITS: u32 = 2;

    let mut ws = [0i64; 64];

    // Pass 1: columns.
    for col in 0..8 {
        let c0 = i64::from(coeffs[col]);
        let c1 = i64::from(coeffs[8 + col]);
        let c2 = i64::from(coeffs[16 + col]);
        let c3 = i64::from(coeffs[24 + col]);
        let c4 = i64::from(coeffs[32 + col]);
        let c5 = i64::from(coeffs[40 + col]);
        let c6 = i64::from(coeffs[48 + col]);
        let c7 = i64::from(coeffs[56 + col]);

        if (c1 | c2 | c3 | c4 | c5 | c6 | c7) == 0 {
            let dc = c0 << PASS1_BITS;
            for r in 0..8 {
                ws[r * 8 + col] = dc;
            }
            continue;
        }

        let z1 = (c2 + c6) * FIX_0_541196100;
        let tmp2 = z1 + c6 * (-FIX_1_847759065);
        let tmp3 = z1 + c2 * FIX_0_765366865;
        let tmp0 = (c0 + c4) << CONST_BITS;
        let tmp1 = (c0 - c4) << CONST_BITS;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        let mut o0 = c7;
        let mut o1 = c5;
        let mut o2 = c3;
        let mut o3 = c1;

        let mut oz1 = o0 + o3;
        let mut oz2 = o1 + o2;
        let mut oz3 = o0 + o2;
        let mut oz4 = o1 + o3;
        let oz5 = (oz3 + oz4) * FIX_1_175875602;

        o0 *= FIX_0_298631336;
        o1 *= FIX_2_053119869;
        o2 *= FIX_3_072711026;
        o3 *= FIX_1_501321110;
        oz1 *= -FIX_0_899976223;
        oz2 *= -FIX_2_562915447;
        oz3 = oz3 * (-FIX_1_961570560) + oz5;
        oz4 = oz4 * (-FIX_0_390180644) + oz5;

        o0 += oz1 + oz3;
        o1 += oz2 + oz4;
        o2 += oz2 + oz3;
        o3 += oz1 + oz4;

        let shift1 = CONST_BITS - PASS1_BITS;
        ws[col] = descale(tmp10 + o3, shift1);
        ws[56 + col] = descale(tmp10 - o3, shift1);
        ws[8 + col] = descale(tmp11 + o2, shift1);
        ws[48 + col] = descale(tmp11 - o2, shift1);
        ws[16 + col] = descale(tmp12 + o1, shift1);
        ws[40 + col] = descale(tmp12 - o1, shift1);
        ws[24 + col] = descale(tmp13 + o0, shift1);
        ws[32 + col] = descale(tmp13 - o0, shift1);
    }

    // Pass 2: rows.
    let shift2 = CONST_BITS + PASS1_BITS + 3;
    for row in 0..8 {
        let base = row * 8;
        let r0 = ws[base];
        let r1 = ws[base + 1];
        let r2 = ws[base + 2];
        let r3 = ws[base + 3];
        let r4 = ws[base + 4];
        let r5 = ws[base + 5];
        let r6 = ws[base + 6];
        let r7 = ws[base + 7];
        let out_base = dst_off + row * stride;

        if (r1 | r2 | r3 | r4 | r5 | r6 | r7) == 0 {
            let v = (descale(r0, PASS1_BITS + 3) + 128).clamp(0, 255) as u8;
            dst[out_base..out_base + 8].fill(v);
            continue;
        }

        let z1 = (r2 + r6) * FIX_0_541196100;
        let tmp2 = z1 + r6 * (-FIX_1_847759065);
        let tmp3 = z1 + r2 * FIX_0_765366865;
        let tmp0 = (r0 + r4) << CONST_BITS;
        let tmp1 = (r0 - r4) << CONST_BITS;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        let mut o0 = r7;
        let mut o1 = r5;
        let mut o2 = r3;
        let mut o3 = r1;

        let mut oz1 = o0 + o3;
        let mut oz2 = o1 + o2;
        let mut oz3 = o0 + o2;
        let mut oz4 = o1 + o3;
        let oz5 = (oz3 + oz4) * FIX_1_175875602;

        o0 *= FIX_0_298631336;
        o1 *= FIX_2_053119869;
        o2 *= FIX_3_072711026;
        o3 *= FIX_1_501321110;
        oz1 *= -FIX_0_899976223;
        oz2 *= -FIX_2_562915447;
        oz3 = oz3 * (-FIX_1_961570560) + oz5;
        oz4 = oz4 * (-FIX_0_390180644) + oz5;

        o0 += oz1 + oz3;
        o1 += oz2 + oz4;
        o2 += oz2 + oz3;
        o3 += oz1 + oz4;

        dst[out_base] = (descale(tmp10 + o3, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 7] = (descale(tmp10 - o3, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 1] = (descale(tmp11 + o2, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 6] = (descale(tmp11 - o2, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 2] = (descale(tmp12 + o1, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 5] = (descale(tmp12 - o1, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 3] = (descale(tmp13 + o0, shift2) + 128).clamp(0, 255) as u8;
        dst[out_base + 4] = (descale(tmp13 - o0, shift2) + 128).clamp(0, 255) as u8;
    }
}

#[inline]
fn read_u16_be(data: &[u8], pos: usize) -> Result<u16, PdfError> {
    let b = data
        .get(pos..pos + 2)
        .ok_or(PdfError::FilterError("truncated jpeg marker"))?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

#[inline]
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let y_i = i32::from(y);
    let cb_i = i32::from(cb) - 128;
    let cr_i = i32::from(cr) - 128;
    let r = (y_i + ((91881 * cr_i + 32768) >> 16)).clamp(0, 255) as u8;
    let g = (y_i - ((22554 * cb_i + 46802 * cr_i + 32768) >> 16)).clamp(0, 255) as u8;
    let b = (y_i + ((116130 * cb_i + 32768) >> 16)).clamp(0, 255) as u8;
    [r, g, b]
}

fn decode_block(
    reader: &mut JpegBitReader<'_>,
    dc_table: &HuffTable,
    ac_table: &HuffTable,
    qt: &[u16; 64],
    dc_pred: &mut i32,
    coeffs: &mut [i32; 64],
) -> Result<(), PdfError> {
    *coeffs = [0i32; 64];

    let dc_len = reader.decode_huff(dc_table)?;
    let dc_diff = reader.receive_extend(dc_len)?;
    *dc_pred = dc_pred.wrapping_add(dc_diff);
    coeffs[0] = dc_pred.wrapping_mul(i32::from(qt[0]));

    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huff(ac_table)?;
        let run = (rs >> 4) as usize;
        let size = rs & 0x0F;
        if size == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += run;
        if k >= 64 {
            return Err(PdfError::FilterError("jpeg ac coefficient out of bounds"));
        }
        let val = reader.receive_extend(size)?;
        coeffs[ZIGZAG[k]] = val.wrapping_mul(i32::from(qt[k]));
        k += 1;
    }

    Ok(())
}

/// Decodes a Baseline (`SOF0`) or Extended Sequential 8-bit (`SOF1`) JPEG stream.
///
/// Output component order:
/// - `1` component: Grayscale (`is_cmyk = false`).
/// - `3` components: sRGB (`is_cmyk = false`; YCbCr converted unless Adobe `APP14` transform == `0`).
/// - `4` components: CMYK (`is_cmyk = true`; YCCK converted when Adobe `APP14` transform == `2`).
pub fn decode_jpeg(input: &[u8], max_output: usize) -> Result<DecodedJpeg, PdfError> {
    if input.len() < 4 || input[0] != 0xFF || input[1] != 0xD8 {
        return Err(PdfError::FilterError("missing jpeg soi marker"));
    }

    let mut quant_tables = [[0u16; 64]; MAX_TABLES];
    let mut quant_valid = [false; MAX_TABLES];
    let mut dc_tables: [HuffTable; MAX_TABLES] = core::array::from_fn(|_| HuffTable::default());
    let mut ac_tables: [HuffTable; MAX_TABLES] = core::array::from_fn(|_| HuffTable::default());

    let mut comps = [ComponentSpec::default(); MAX_COMPONENTS];
    let mut planes: [Vec<u8>; MAX_COMPONENTS] = core::array::from_fn(|_| Vec::new());
    let mut width = 0u32;
    let mut height = 0u32;
    let mut num_comp = 0usize;
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut has_sof = false;
    let mut decoded_any_scan = false;
    let mut restart_interval = 0u32;
    let mut adobe_transform: Option<u8> = None;

    let mut pos = 2usize;
    while pos < input.len() {
        while pos < input.len() && input[pos] == 0xFF {
            pos += 1;
        }
        if pos >= input.len() {
            break;
        }
        let marker = input[pos];
        pos += 1;

        match marker {
            0xD9 => break, // EOI
            0x01 | 0xD0..=0xD8 => continue,
            0xC2 => {
                return Err(PdfError::FilterError("progressive jpeg (SOF2) unsupported"));
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(PdfError::FilterError("unsupported jpeg frame type"));
            }
            0xC0 | 0xC1 => {
                if has_sof {
                    return Err(PdfError::FilterError("duplicate jpeg sof marker"));
                }
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 8 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg sof length"));
                }
                let seg = &input[pos + 2..pos + seg_len];
                let precision = seg[0];
                if precision != 8 {
                    return Err(PdfError::FilterError("unsupported jpeg bit precision"));
                }
                height = u32::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = u32::from(u16::from_be_bytes([seg[3], seg[4]]));
                num_comp = usize::from(seg[5]);
                if width == 0
                    || height == 0
                    || width > MAX_JPEG_DIM
                    || height > MAX_JPEG_DIM
                    || !matches!(num_comp, 1 | 3 | 4)
                {
                    return Err(PdfError::FilterError("invalid jpeg dimensions/components"));
                }
                if seg.len() != 6 + num_comp * 3 {
                    return Err(PdfError::FilterError("invalid jpeg sof component list"));
                }

                let out_bytes = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|px| px.checked_mul(num_comp))
                    .ok_or(PdfError::OutputLimitExceeded)?;
                if out_bytes > max_output {
                    return Err(PdfError::OutputLimitExceeded);
                }

                max_h = 1;
                max_v = 1;
                for (i, comp) in comps[..num_comp].iter_mut().enumerate() {
                    let base = 6 + i * 3;
                    let id = seg[base];
                    let hv = seg[base + 1];
                    let h = hv >> 4;
                    let v = hv & 0x0F;
                    let tq = seg[base + 2];
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq as usize >= MAX_TABLES {
                        return Err(PdfError::FilterError("invalid jpeg sampling/qt spec"));
                    }
                    comp.id = id;
                    comp.h_samp = h;
                    comp.v_samp = v;
                    comp.tq = tq;
                    max_h = max_h.max(usize::from(h));
                    max_v = max_v.max(usize::from(v));
                }
                for i in 0..num_comp {
                    for j in (i + 1)..num_comp {
                        if comps[i].id == comps[j].id {
                            return Err(PdfError::FilterError("duplicate jpeg component id"));
                        }
                    }
                }

                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcu_cols = (width as usize).div_ceil(mcu_w);
                let mcu_rows = (height as usize).div_ceil(mcu_h);

                let mut total_plane_bytes = 0usize;
                for i in 0..num_comp {
                    let h = usize::from(comps[i].h_samp);
                    let v = usize::from(comps[i].v_samp);
                    let cw = (width as usize * h).div_ceil(max_h);
                    let ch = (height as usize * v).div_ceil(max_v);
                    let stride = mcu_cols
                        .checked_mul(h * 8)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    let padded_h = mcu_rows
                        .checked_mul(v * 8)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    let bytes = stride
                        .checked_mul(padded_h)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    total_plane_bytes = total_plane_bytes
                        .checked_add(bytes)
                        .ok_or(PdfError::OutputLimitExceeded)?;
                    if total_plane_bytes > MAX_PADDED_PLANE_BYTES {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    comps[i].comp_w = cw;
                    comps[i].comp_h = ch;
                    comps[i].stride = stride;
                    comps[i].padded_h = padded_h;
                    planes[i] = vec![128u8; bytes];
                }

                has_sof = true;
                pos += seg_len;
            }
            0xDB => {
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 2 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg dqt length"));
                }
                let end = pos + seg_len;
                pos += 2;
                while pos < end {
                    let info = input[pos];
                    pos += 1;
                    let pq = info >> 4;
                    let tq = (info & 0x0F) as usize;
                    if tq >= MAX_TABLES || pq > 1 {
                        return Err(PdfError::FilterError("invalid jpeg dqt selector"));
                    }
                    let table = &mut quant_tables[tq];
                    if pq == 0 {
                        if pos + 64 > end {
                            return Err(PdfError::FilterError("truncated jpeg 8-bit dqt"));
                        }
                        for (dst, &b) in table.iter_mut().zip(&input[pos..pos + 64]) {
                            *dst = u16::from(b);
                        }
                        pos += 64;
                    } else {
                        if pos + 128 > end {
                            return Err(PdfError::FilterError("truncated jpeg 16-bit dqt"));
                        }
                        for (k, dst) in table.iter_mut().enumerate() {
                            *dst = u16::from_be_bytes([input[pos + k * 2], input[pos + k * 2 + 1]]);
                        }
                        pos += 128;
                    }
                    quant_valid[tq] = true;
                }
            }
            0xC4 => {
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 2 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg dht length"));
                }
                let end = pos + seg_len;
                pos += 2;
                while pos < end {
                    let info = input[pos];
                    pos += 1;
                    let tc = info >> 4;
                    let th = (info & 0x0F) as usize;
                    if tc > 1 || th >= MAX_TABLES || pos + 16 > end {
                        return Err(PdfError::FilterError("invalid jpeg dht header"));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&input[pos..pos + 16]);
                    pos += 16;
                    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if total > 256 || pos + total > end {
                        return Err(PdfError::FilterError("invalid jpeg dht symbols"));
                    }
                    let syms = &input[pos..pos + total];
                    pos += total;
                    if tc == 0 {
                        dc_tables[th].build(&counts, syms)?;
                    } else {
                        ac_tables[th].build(&counts, syms)?;
                    }
                }
            }
            0xDD => {
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len != 4 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg dri length"));
                }
                restart_interval = u32::from(read_u16_be(input, pos + 2)?);
                pos += seg_len;
            }
            0xEE => {
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 2 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg app14 length"));
                }
                let payload = &input[pos + 2..pos + seg_len];
                if payload.len() >= 12 && &payload[..5] == b"Adobe" {
                    adobe_transform = Some(payload[11]);
                }
                pos += seg_len;
            }
            0xDA => {
                if !has_sof {
                    return Err(PdfError::FilterError("jpeg sos before sof"));
                }
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 6 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg sos length"));
                }
                let seg = &input[pos + 2..pos + seg_len];
                let ns = usize::from(seg[0]);
                if ns == 0 || ns > num_comp || seg.len() != 4 + ns * 2 {
                    return Err(PdfError::FilterError("invalid jpeg sos component list"));
                }

                let mut scan_spec = [(0usize, 0usize, 0usize); MAX_COMPONENTS];
                for (i, slot) in scan_spec[..ns].iter_mut().enumerate() {
                    let cs = seg[1 + i * 2];
                    let tdta = seg[2 + i * 2];
                    let td = usize::from(tdta >> 4);
                    let ta = usize::from(tdta & 0x0F);
                    if td >= MAX_TABLES || ta >= MAX_TABLES {
                        return Err(PdfError::FilterError("invalid jpeg huffman selector"));
                    }
                    let Some(ci) = comps[..num_comp].iter().position(|c| c.id == cs) else {
                        return Err(PdfError::FilterError("unknown jpeg scan component"));
                    };
                    if !dc_tables[td].valid
                        || !ac_tables[ta].valid
                        || !quant_valid[usize::from(comps[ci].tq)]
                    {
                        return Err(PdfError::FilterError(
                            "missing jpeg quantization/huff table",
                        ));
                    }
                    *slot = (ci, td, ta);
                }
                let ss = seg[1 + ns * 2];
                let se = seg[2 + ns * 2];
                let ah_al = seg[3 + ns * 2];
                if ss != 0 || se != 63 || ah_al != 0 {
                    return Err(PdfError::FilterError("non-baseline jpeg scan parameters"));
                }
                pos += seg_len;

                let mut reader = JpegBitReader::new(input, pos);
                let mut dc_pred = [0i32; MAX_COMPONENTS];
                let mut coeffs = [0i32; 64];

                if ns == 1 {
                    let (ci, td, ta) = scan_spec[0];
                    let blocks_x = comps[ci].comp_w.div_ceil(8);
                    let blocks_y = comps[ci].comp_h.div_ceil(8);
                    let stride = comps[ci].stride;
                    let qt = &quant_tables[usize::from(comps[ci].tq)];
                    let total_mcus = blocks_x * blocks_y;
                    let mut mcu_idx = 0usize;
                    let mut until_rst = restart_interval;

                    for by in 0..blocks_y {
                        for bx in 0..blocks_x {
                            if restart_interval > 0 {
                                if until_rst == 0 && mcu_idx < total_mcus {
                                    reader.consume_restart();
                                    dc_pred[ci] = 0;
                                    until_rst = restart_interval;
                                }
                                until_rst -= 1;
                            }
                            decode_block(
                                &mut reader,
                                &dc_tables[td],
                                &ac_tables[ta],
                                qt,
                                &mut dc_pred[ci],
                                &mut coeffs,
                            )?;
                            let dst_off = by * 8 * stride + bx * 8;
                            idct_8x8(&coeffs, &mut planes[ci], stride, dst_off);
                            mcu_idx += 1;
                        }
                    }
                } else {
                    let mcu_cols = (width as usize).div_ceil(max_h * 8);
                    let mcu_rows = (height as usize).div_ceil(max_v * 8);
                    let total_mcus = mcu_cols * mcu_rows;
                    let mut mcu_idx = 0usize;
                    let mut until_rst = restart_interval;

                    for my in 0..mcu_rows {
                        for mx in 0..mcu_cols {
                            if restart_interval > 0 {
                                if until_rst == 0 && mcu_idx < total_mcus {
                                    reader.consume_restart();
                                    dc_pred = [0i32; MAX_COMPONENTS];
                                    until_rst = restart_interval;
                                }
                                until_rst -= 1;
                            }

                            for &(ci, td, ta) in &scan_spec[..ns] {
                                let h = usize::from(comps[ci].h_samp);
                                let v = usize::from(comps[ci].v_samp);
                                let stride = comps[ci].stride;
                                let qt = &quant_tables[usize::from(comps[ci].tq)];
                                let plane = &mut planes[ci];

                                for vy in 0..v {
                                    let by = my * v + vy;
                                    for hx in 0..h {
                                        let bx = mx * h + hx;
                                        decode_block(
                                            &mut reader,
                                            &dc_tables[td],
                                            &ac_tables[ta],
                                            qt,
                                            &mut dc_pred[ci],
                                            &mut coeffs,
                                        )?;
                                        let dst_off = by * 8 * stride + bx * 8;
                                        idct_8x8(&coeffs, plane, stride, dst_off);
                                    }
                                }
                            }
                            mcu_idx += 1;
                        }
                    }
                }

                decoded_any_scan = true;
                pos = reader.finish_scan_pos();
            }
            _ => {
                // Skip APPn, COM, DNL, etc.
                let seg_len = read_u16_be(input, pos)? as usize;
                if seg_len < 2 || pos + seg_len > input.len() {
                    return Err(PdfError::FilterError("invalid jpeg segment length"));
                }
                pos += seg_len;
            }
        }
    }

    if !has_sof || !decoded_any_scan {
        return Err(PdfError::FilterError("incomplete jpeg stream"));
    }

    let w = width as usize;
    let h = height as usize;
    let mut data = vec![0u8; w * h * num_comp];
    let is_cmyk = num_comp == 4;

    match num_comp {
        1 => {
            let s0 = comps[0].stride;
            let p0 = &planes[0];
            for y in 0..h {
                let dst = y * w;
                let src = y * s0;
                data[dst..dst + w].copy_from_slice(&p0[src..src + w]);
            }
        }
        3 => {
            let is_rgb = adobe_transform == Some(0);
            let h0 = usize::from(comps[0].h_samp);
            let v0 = usize::from(comps[0].v_samp);
            let h1 = usize::from(comps[1].h_samp);
            let v1 = usize::from(comps[1].v_samp);
            let h2 = usize::from(comps[2].h_samp);
            let v2 = usize::from(comps[2].v_samp);
            let s0 = comps[0].stride;
            let s1 = comps[1].stride;
            let s2 = comps[2].stride;
            let p0 = &planes[0];
            let p1 = &planes[1];
            let p2 = &planes[2];
            let is_444 = h0 == 1 && v0 == 1 && h1 == 1 && v1 == 1 && h2 == 1 && v2 == 1;
            let is_420 = h0 == 2 && v0 == 2 && h1 == 1 && v1 == 1 && h2 == 1 && v2 == 1;

            if is_444 {
                for y in 0..h {
                    let row_dst = y * w * 3;
                    for x in 0..w {
                        let a = p0[y * s0 + x];
                        let b = p1[y * s1 + x];
                        let c = p2[y * s2 + x];
                        let rgb = if is_rgb {
                            [a, b, c]
                        } else {
                            ycbcr_to_rgb(a, b, c)
                        };
                        let o = row_dst + x * 3;
                        data[o..o + 3].copy_from_slice(&rgb);
                    }
                }
            } else if is_420 {
                for y in 0..h {
                    let row_dst = y * w * 3;
                    let cy = y >> 1;
                    for x in 0..w {
                        let cx = x >> 1;
                        let a = p0[y * s0 + x];
                        let b = p1[cy * s1 + cx];
                        let c = p2[cy * s2 + cx];
                        let rgb = if is_rgb {
                            [a, b, c]
                        } else {
                            ycbcr_to_rgb(a, b, c)
                        };
                        let o = row_dst + x * 3;
                        data[o..o + 3].copy_from_slice(&rgb);
                    }
                }
            } else {
                for y in 0..h {
                    let row_dst = y * w * 3;
                    let y0 = (y * v0) / max_v;
                    let y1 = (y * v1) / max_v;
                    let y2 = (y * v2) / max_v;
                    for x in 0..w {
                        let x0 = (x * h0) / max_h;
                        let x1 = (x * h1) / max_h;
                        let x2 = (x * h2) / max_h;
                        let a = p0[y0 * s0 + x0];
                        let b = p1[y1 * s1 + x1];
                        let c = p2[y2 * s2 + x2];
                        let rgb = if is_rgb {
                            [a, b, c]
                        } else {
                            ycbcr_to_rgb(a, b, c)
                        };
                        let o = row_dst + x * 3;
                        data[o..o + 3].copy_from_slice(&rgb);
                    }
                }
            }
        }
        4 => {
            let is_ycck = adobe_transform == Some(2);
            let h0 = usize::from(comps[0].h_samp);
            let v0 = usize::from(comps[0].v_samp);
            let h1 = usize::from(comps[1].h_samp);
            let v1 = usize::from(comps[1].v_samp);
            let h2 = usize::from(comps[2].h_samp);
            let v2 = usize::from(comps[2].v_samp);
            let h3 = usize::from(comps[3].h_samp);
            let v3 = usize::from(comps[3].v_samp);
            let s0 = comps[0].stride;
            let s1 = comps[1].stride;
            let s2 = comps[2].stride;
            let s3 = comps[3].stride;
            let p0 = &planes[0];
            let p1 = &planes[1];
            let p2 = &planes[2];
            let p3 = &planes[3];

            for y in 0..h {
                let row_dst = y * w * 4;
                let y0 = (y * v0) / max_v;
                let y1 = (y * v1) / max_v;
                let y2 = (y * v2) / max_v;
                let y3 = (y * v3) / max_v;
                for x in 0..w {
                    let x0 = (x * h0) / max_h;
                    let x1 = (x * h1) / max_h;
                    let x2 = (x * h2) / max_h;
                    let x3 = (x * h3) / max_h;
                    let c0 = p0[y0 * s0 + x0];
                    let c1 = p1[y1 * s1 + x1];
                    let c2 = p2[y2 * s2 + x2];
                    let c3 = p3[y3 * s3 + x3];
                    let o = row_dst + x * 4;
                    if is_ycck {
                        // Match libjpeg ycck_cmyk_convert and ISO 32000-1 /DCTDecode.
                        let [r, g, b] = ycbcr_to_rgb(c0, c1, c2);
                        data[o] = 255 - r;
                        data[o + 1] = 255 - g;
                        data[o + 2] = 255 - b;
                        data[o + 3] = c3;
                    } else {
                        data[o] = c0;
                        data[o + 1] = c1;
                        data[o + 2] = c2;
                        data[o + 3] = c3;
                    }
                }
            }
        }
        _ => return Err(PdfError::FilterError("unsupported jpeg component count")),
    }

    Ok(DecodedJpeg {
        width,
        height,
        components: num_comp as u8,
        is_cmyk,
        data,
    })
}

/// Decodes a Baseline/Extended Sequential JPEG directly into RGBA8888 `u32` pixels.
pub fn decode_jpeg_to_rgba(
    input: &[u8],
    max_pixels: usize,
) -> Result<(u32, u32, Vec<u32>), PdfError> {
    decode_jpeg_to_rgba_with_decode(input, max_pixels, false)
}

/// Decodes a JPEG into RGBA8888, optionally inverting raw component samples (`/Decode [1 0 ...]`).
pub fn decode_jpeg_to_rgba_with_decode(
    input: &[u8],
    max_pixels: usize,
    invert_components: bool,
) -> Result<(u32, u32, Vec<u32>), PdfError> {
    let max_bytes = max_pixels
        .checked_mul(4)
        .ok_or(PdfError::OutputLimitExceeded)?;
    let mut decoded = decode_jpeg(input, max_bytes)?;
    if invert_components {
        for b in &mut decoded.data {
            *b = 255 - *b;
        }
    }
    let pixel_count = (decoded.width as usize)
        .checked_mul(decoded.height as usize)
        .ok_or(PdfError::OutputLimitExceeded)?;
    if pixel_count > max_pixels {
        return Err(PdfError::OutputLimitExceeded);
    }

    let mut rgba = vec![0u32; pixel_count];
    match decoded.components {
        1 => {
            gray_to_srgb(&decoded.data, &mut rgba);
        }
        3 => {
            let (chunks, _) = decoded.data.as_chunks::<3>();
            for (dst, rgb) in rgba.iter_mut().zip(chunks) {
                *dst = rgba8(rgb[0], rgb[1], rgb[2], 255);
            }
        }
        4 => {
            cmyk_to_srgb(&decoded.data, &mut rgba);
        }
        _ => return Err(PdfError::FilterError("unsupported jpeg component count")),
    }

    Ok((decoded.width, decoded.height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        out: Vec<u8>,
        cur: u32,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn push_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.cur = (self.cur << 1) | ((val >> i) & 1);
                self.bits += 1;
                if self.bits == 8 {
                    let b = self.cur as u8;
                    self.out.push(b);
                    if b == 0xFF {
                        self.out.push(0x00);
                    }
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }

        fn flush_pad_ones(&mut self) {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                self.push_bits((1u32 << pad) - 1, pad);
            }
        }
    }

    /// Encodes constant-color DC-only 8x8 blocks with minimal DHT/DQT tables for round-trip tests.
    fn encode_dc_only_jpeg(
        width: u16,
        height: u16,
        is_color_420: bool,
        blocks_dc: &[Vec<i16>],
        restart_interval: Option<u16>,
    ) -> Vec<u8> {
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT 0: all ones.
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        jpeg.extend_from_slice(&[1u8; 64]);

        // SOF0
        if is_color_420 {
            jpeg.extend_from_slice(&[
                0xFF,
                0xC0,
                0x00,
                17,
                8,
                (height >> 8) as u8,
                height as u8,
                (width >> 8) as u8,
                width as u8,
                3,
                1,
                0x22,
                0,
                2,
                0x11,
                0,
                3,
                0x11,
                0,
            ]);
        } else {
            jpeg.extend_from_slice(&[
                0xFF,
                0xC0,
                0x00,
                11,
                8,
                (height >> 8) as u8,
                height as u8,
                (width >> 8) as u8,
                width as u8,
                1,
                1,
                0x11,
                0,
            ]);
        }

        // DHT DC table 0: symbols 0..=11 using fixed 4-bit codes (12 codes fit in 16 slots).
        jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 31, 0x00]);
        jpeg.extend_from_slice(&[0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        for s in 0..12u8 {
            jpeg.push(s);
        }

        // DHT AC table 0: single symbol 0x00 (EOB) with 1-bit code `0`.
        jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        jpeg.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        jpeg.push(0x00);

        if let Some(dri) = restart_interval {
            jpeg.extend_from_slice(&[0xFF, 0xDD, 0x00, 4, (dri >> 8) as u8, dri as u8]);
        }

        // SOS
        if is_color_420 {
            jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);
        } else {
            jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        }

        let num_comp = if is_color_420 { 3 } else { 1 };
        let mut pred = vec![0i16; num_comp];
        let mut bw = BitWriter::new();
        let mut rst_num = 0u8;

        for (mcu_idx, mcu_blocks) in blocks_dc.iter().enumerate() {
            if let Some(dri) = restart_interval
                && dri > 0
                && mcu_idx > 0
                && mcu_idx % usize::from(dri) == 0
            {
                bw.flush_pad_ones();
                bw.out.push(0xFF);
                bw.out.push(0xD0 + (rst_num & 7));
                rst_num = rst_num.wrapping_add(1);
                pred.fill(0);
            }

            let mut bi = 0usize;
            for (c, p) in pred.iter_mut().enumerate() {
                let count = if is_color_420 && c == 0 { 4 } else { 1 };
                for _ in 0..count {
                    let dc = mcu_blocks[bi];
                    bi += 1;
                    let diff = dc - *p;
                    *p = dc;
                    let mag = diff.unsigned_abs();
                    let s = if mag == 0 {
                        0u8
                    } else {
                        (16 - mag.leading_zeros()) as u8
                    };
                    bw.push_bits(u32::from(s), 4);
                    if s > 0 {
                        let bits = if diff > 0 {
                            diff as u32
                        } else {
                            ((1i32 << s) - 1 + i32::from(diff)) as u32
                        };
                        bw.push_bits(bits, s);
                    }
                    // AC EOB = 1-bit `0`.
                    bw.push_bits(0, 1);
                }
            }
        }
        bw.flush_pad_ones();
        jpeg.extend_from_slice(&bw.out);
        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI
        jpeg
    }

    #[test]
    fn idct_matches_f64_reference_all_basis_functions() {
        let pi = core::f64::consts::PI;
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let mut max_err = 0i32;

        for v in 0..8 {
            for u in 0..8 {
                let mut coeffs = [0i32; 64];
                coeffs[v * 8 + u] = 256;
                let mut out = [0u8; 64];
                idct_8x8(&coeffs, &mut out, 8, 0);

                let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
                let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
                for y in 0..8 {
                    for x in 0..8 {
                        let ref_val = 0.25
                            * cu
                            * cv
                            * 256.0
                            * (((2 * x + 1) * u) as f64 * pi / 16.0).cos()
                            * (((2 * y + 1) * v) as f64 * pi / 16.0).cos()
                            + 128.0;
                        let ref_u8 = ref_val.round().clamp(0.0, 255.0) as i32;
                        let err = (i32::from(out[y * 8 + x]) - ref_u8).abs();
                        max_err = max_err.max(err);
                    }
                }
            }
        }
        assert!(max_err <= 1, "IDCT max error {max_err} > 1 LSB");
    }

    #[test]
    fn roundtrip_grayscale_420_and_restart_markers() {
        // 1. Grayscale 16x8 with DRI=1 restart marker and DC yielding byte stuffing (`0xFF`).
        let gray_jpeg = encode_dc_only_jpeg(
            16,
            8,
            false,
            &[vec![1016], vec![-1024]], // +1016/8+128 = 255, -1024/8+128 = 0
            Some(1),
        );
        let gray = decode_jpeg(&gray_jpeg, 16 * 8).unwrap();
        assert_eq!((gray.width, gray.height, gray.components), (16, 8, 1));
        assert!(!gray.is_cmyk);
        assert_eq!(gray.data[0], 255);
        assert_eq!(gray.data[8], 0);

        // 2. Color 4:2:0 with non-multiple-of-8 dimensions (10x10).
        // Y=0 (128), Cb=-128*8=-1024 (0), Cr=+127*8=1016 (255) -> bright red/orange.
        let ycbcr_jpeg = encode_dc_only_jpeg(10, 10, true, &[vec![0, 0, 0, 0, -1024, 1016]], None);
        let (w, h, rgba) = decode_jpeg_to_rgba(&ycbcr_jpeg, 100).unwrap();
        assert_eq!((w, h, rgba.len()), (10, 10, 100));
        let [r, g, b, a] = rgba[0].to_le_bytes();
        assert_eq!(a, 255);
        assert!(r > 240 && g < 100 && b < 20, "unexpected rgb=({r},{g},{b})");
    }

    #[test]
    fn rejects_progressive_truncated_and_oversized() {
        let sof2 = [
            0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x08, 8, 0, 8, 0, 8, 1, 0xFF, 0xD9,
        ];
        assert!(decode_jpeg(&sof2, 1024).is_err());

        let truncated = [0xFF, 0xD8, 0xFF, 0xC0];
        assert!(decode_jpeg(&truncated, 1024).is_err());

        let gray = encode_dc_only_jpeg(16, 8, false, &[vec![0], vec![0]], None);
        assert_eq!(
            decode_jpeg(&gray, 16).unwrap_err(),
            PdfError::OutputLimitExceeded
        );
    }

    #[test]
    fn decodes_all_embedded_jpegs_in_pdf32000_if_present() {
        let path = std::path::Path::new("bench_pdfs/PDF32000_2008.pdf");
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let mut pos = 0usize;
        let mut decoded_ok = 0usize;
        while let Some(rel) = data[pos..].windows(3).position(|w| w == [0xFF, 0xD8, 0xFF]) {
            let start = pos + rel;
            pos = start + 3;
            let res = decode_jpeg_to_rgba(&data[start..], 16 * 1024 * 1024);
            assert!(
                res.is_ok(),
                "embedded JPEG at byte {start} failed: {:?}",
                res.err()
            );
            decoded_ok += 1;
        }
        assert_eq!(decoded_ok, 128);
    }
}
