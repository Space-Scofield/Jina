//! Step 2: AVX2 (`x86_64`) / NEON (`aarch64`) SIMD PDF lexer and branchless ASCII number parser.
//!
//! Zero-copy, zero-allocation PDF tokenizer targeting 32 bytes/cycle on AVX2 and 16 bytes/cycle
//! on ARM64 NEON with scalar fallback and differential test coverage.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16_t, vaddv_u8, vandq_u8, vceqq_u8, vdupq_n_u8, vget_high_u8, vget_low_u8, vld1q_u8,
    vmaxvq_u8, vminvq_u8, vorrq_u8, vqtbl1q_u8, vshrq_n_u8, vtstq_u8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_or_si256, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16,
};

use crate::{PdfError, Span};

/// Runtime-detected ISA extensions used by `zpdf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub avx512f: bool,
    pub bmi2: bool,
    pub neon: bool,
}

impl CpuFeatures {
    /// Detects supported CPU features at runtime.
    #[inline]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                avx2: false,
                avx512f: false,
                bmi2: false,
                neon: true,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                avx2: false,
                avx512f: false,
                bmi2: false,
                neon: false,
            }
        }
    }
}

const WS_BIT: u8 = 0x01;
const DELIM_BIT: u8 = 0x02;

/// 256-entry lookup table classifying PDF whitespace (`WS_BIT`) and delimiters (`DELIM_BIT`).
const PDF_CHAR_CLASS: [u8; 256] = {
    let mut table = [0u8; 256];
    table[0x00] = WS_BIT;
    table[0x09] = WS_BIT;
    table[0x0A] = WS_BIT;
    table[0x0C] = WS_BIT;
    table[0x0D] = WS_BIT;
    table[0x20] = WS_BIT;

    table[b'(' as usize] = DELIM_BIT;
    table[b')' as usize] = DELIM_BIT;
    table[b'<' as usize] = DELIM_BIT;
    table[b'>' as usize] = DELIM_BIT;
    table[b'[' as usize] = DELIM_BIT;
    table[b']' as usize] = DELIM_BIT;
    table[b'{' as usize] = DELIM_BIT;
    table[b'}' as usize] = DELIM_BIT;
    table[b'/' as usize] = DELIM_BIT;
    table[b'%' as usize] = DELIM_BIT;
    table
};

/// Returns `true` if `b` is one of the 6 PDF whitespace bytes (`0x00, 0x09, 0x0A, 0x0C, 0x0D, 0x20`).
#[inline]
pub const fn is_pdf_ws(b: u8) -> bool {
    (PDF_CHAR_CLASS[b as usize] & WS_BIT) != 0
}

/// Returns `true` if `b` is one of the 10 PDF delimiter bytes (`( ) < > [ ] { } / %`).
#[inline]
pub const fn is_pdf_delim(b: u8) -> bool {
    (PDF_CHAR_CLASS[b as usize] & DELIM_BIT) != 0
}

/// Returns `true` if `b` is a PDF whitespace or delimiter byte.
#[inline]
pub const fn is_ws_or_delim(b: u8) -> bool {
    PDF_CHAR_CLASS[b as usize] != 0
}

/// Scalar scanner skipping contiguous PDF whitespace bytes starting at `pos`.
#[inline]
pub fn skip_ws_scalar(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    while p < data.len() && is_pdf_ws(data[p]) {
        p += 1;
    }
    p
}

/// AVX2 32-byte-wide scanner skipping contiguous PDF whitespace bytes starting at `pos`.
///
/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn skip_ws_avx2(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 32 {
        let ws_00 = _mm256_set1_epi8(0x00);
        let ws_09 = _mm256_set1_epi8(0x09);
        let ws_0a = _mm256_set1_epi8(0x0A);
        let ws_0c = _mm256_set1_epi8(0x0C);
        let ws_0d = _mm256_set1_epi8(0x0D);
        let ws_20 = _mm256_set1_epi8(0x20);

        while len - p >= 32 {
            // SAFETY: `len - p >= 32` ensures `p + 32 <= data.len()`, so the 32-byte load
            // stays strictly within `data`; `_mm256_loadu_si256` permits unaligned pointers.
            #[allow(clippy::cast_ptr_alignment)]
            let chunk = unsafe { _mm256_loadu_si256(data.as_ptr().add(p).cast::<__m256i>()) };

            let eq_00 = _mm256_cmpeq_epi8(chunk, ws_00);
            let eq_09 = _mm256_cmpeq_epi8(chunk, ws_09);
            let eq_0a = _mm256_cmpeq_epi8(chunk, ws_0a);
            let eq_0c = _mm256_cmpeq_epi8(chunk, ws_0c);
            let eq_0d = _mm256_cmpeq_epi8(chunk, ws_0d);
            let eq_20 = _mm256_cmpeq_epi8(chunk, ws_20);

            let ab = _mm256_or_si256(eq_00, eq_09);
            let cd = _mm256_or_si256(eq_0a, eq_0c);
            let ef = _mm256_or_si256(eq_0d, eq_20);
            let is_ws = _mm256_or_si256(_mm256_or_si256(ab, cd), ef);

            let mask = _mm256_movemask_epi8(is_ws) as u32;
            let non_ws = !mask;
            if non_ws != 0 {
                return p + non_ws.trailing_zeros() as usize;
            }
            p += 32;
        }
    }

    skip_ws_scalar(data, p)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_movemask_u8(v: uint8x16_t) -> u16 {
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `WEIGHTS` is a static 16-byte array valid for NEON load.
    let w = unsafe { vld1q_u8(WEIGHTS.as_ptr()) };
    let masked = vandq_u8(v, w);
    let lo = u16::from(vaddv_u8(vget_low_u8(masked)));
    let hi = u16::from(vaddv_u8(vget_high_u8(masked)));
    lo | (hi << 8)
}

/// ARM64 NEON 16-byte-wide scanner skipping contiguous PDF whitespace bytes starting at `pos`.
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn skip_ws_neon(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 16 {
        let ws_00 = vdupq_n_u8(0x00);
        let ws_09 = vdupq_n_u8(0x09);
        let ws_0a = vdupq_n_u8(0x0A);
        let ws_0c = vdupq_n_u8(0x0C);
        let ws_0d = vdupq_n_u8(0x0D);
        let ws_20 = vdupq_n_u8(0x20);

        while len - p >= 16 {
            // SAFETY: `len - p >= 16` ensures 16 bytes at `data.as_ptr().add(p)` are in bounds.
            let chunk = unsafe { vld1q_u8(data.as_ptr().add(p)) };
            let ab = vorrq_u8(vceqq_u8(chunk, ws_00), vceqq_u8(chunk, ws_09));
            let cd = vorrq_u8(vceqq_u8(chunk, ws_0a), vceqq_u8(chunk, ws_0c));
            let ef = vorrq_u8(vceqq_u8(chunk, ws_0d), vceqq_u8(chunk, ws_20));
            let is_ws = vorrq_u8(vorrq_u8(ab, cd), ef);
            if vminvq_u8(is_ws) == 0 {
                let non_ws = !neon_movemask_u8(is_ws);
                return p + non_ws.trailing_zeros() as usize;
            }
            p += 16;
        }
    }

    skip_ws_scalar(data, p)
}

/// Skips contiguous PDF whitespace bytes starting at `pos` using SIMD dispatch.
#[inline]
pub fn skip_ws(data: &[u8], pos: usize) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled statically at compile time.
        unsafe { skip_ws_avx2(data, pos) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support at runtime.
            unsafe { skip_ws_avx2(data, pos) }
        } else {
            skip_ws_scalar(data, pos)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
        unsafe { skip_ws_neon(data, pos) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        skip_ws_scalar(data, pos)
    }
}

/// Scalar scanner finding the first PDF whitespace or delimiter byte at or after `pos`.
#[inline]
pub fn find_ws_or_delim_scalar(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    while p < data.len() && !is_ws_or_delim(data[p]) {
        p += 1;
    }
    p
}

/// AVX2 32-byte-wide nibble-LUT scanner finding the first PDF whitespace or delimiter byte.
///
/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn find_ws_or_delim_avx2(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 32 {
        // High-nibble classes: 0->0x01, 2->0x02, 3->0x04, 5->0x08, 7->0x10.
        let hi_lut = _mm256_setr_epi8(
            0x01, 0, 0x02, 0x04, 0, 0x08, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, //
            0x01, 0, 0x02, 0x04, 0, 0x08, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        // Low-nibble bitsets matching the exact 16 PDF whitespace/delimiter bytes.
        let lo_lut = _mm256_setr_epi8(
            0x03, 0, 0, 0, 0, 0x02, 0, 0, 0x02, 0x03, 0x01, 0x18, 0x05, 0x19, 0x04, 0x02, //
            0x03, 0, 0, 0, 0, 0x02, 0, 0, 0x02, 0x03, 0x01, 0x18, 0x05, 0x19, 0x04, 0x02,
        );
        let mask_0f = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();

        while len - p >= 32 {
            // SAFETY: `len - p >= 32` ensures `p + 32 <= data.len()`, so the 32-byte load
            // stays strictly within `data`; `_mm256_loadu_si256` permits unaligned pointers.
            #[allow(clippy::cast_ptr_alignment)]
            let v = unsafe { _mm256_loadu_si256(data.as_ptr().add(p).cast::<__m256i>()) };

            let lo = _mm256_and_si256(v, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let hit = _mm256_and_si256(
                _mm256_shuffle_epi8(hi_lut, hi),
                _mm256_shuffle_epi8(lo_lut, lo),
            );
            let is_zero = _mm256_cmpeq_epi8(hit, zero);
            let match_mask = !(_mm256_movemask_epi8(is_zero) as u32);
            if match_mask != 0 {
                return p + match_mask.trailing_zeros() as usize;
            }
            p += 32;
        }
    }

    find_ws_or_delim_scalar(data, p)
}

/// ARM64 NEON 16-byte-wide nibble-LUT scanner finding the first PDF whitespace or delimiter byte.
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn find_ws_or_delim_neon(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 16 {
        const HI_LUT: [u8; 16] = [
            0x01, 0, 0x02, 0x04, 0, 0x08, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        const LO_LUT: [u8; 16] = [
            0x03, 0, 0, 0, 0, 0x02, 0, 0, 0x02, 0x03, 0x01, 0x18, 0x05, 0x19, 0x04, 0x02,
        ];
        // SAFETY: `HI_LUT` and `LO_LUT` are static 16-byte arrays valid for NEON loads.
        let (hi_lut, lo_lut) = unsafe { (vld1q_u8(HI_LUT.as_ptr()), vld1q_u8(LO_LUT.as_ptr())) };
        let mask_0f = vdupq_n_u8(0x0F);

        while len - p >= 16 {
            // SAFETY: `len - p >= 16` ensures 16 bytes at `data.as_ptr().add(p)` are in bounds.
            let v = unsafe { vld1q_u8(data.as_ptr().add(p)) };
            let lo = vandq_u8(v, mask_0f);
            let hi = vshrq_n_u8::<4>(v);
            let hit = vandq_u8(vqtbl1q_u8(hi_lut, hi), vqtbl1q_u8(lo_lut, lo));
            if vmaxvq_u8(hit) != 0 {
                let is_hit = vtstq_u8(hit, hit);
                return p + neon_movemask_u8(is_hit).trailing_zeros() as usize;
            }
            p += 16;
        }
    }

    find_ws_or_delim_scalar(data, p)
}

/// Finds the first PDF whitespace or delimiter byte at or after `pos` using SIMD dispatch.
#[inline]
pub fn find_ws_or_delim(data: &[u8], pos: usize) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled statically at compile time.
        unsafe { find_ws_or_delim_avx2(data, pos) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support at runtime.
            unsafe { find_ws_or_delim_avx2(data, pos) }
        } else {
            find_ws_or_delim_scalar(data, pos)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
        unsafe { find_ws_or_delim_neon(data, pos) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        find_ws_or_delim_scalar(data, pos)
    }
}

#[inline]
fn find_eol_scalar(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    while p < data.len() {
        let b = data[p];
        if b == b'\n' || b == b'\r' {
            break;
        }
        p += 1;
    }
    p
}

/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_eol_avx2(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 32 {
        let lf = _mm256_set1_epi8(b'\n' as i8);
        let cr = _mm256_set1_epi8(b'\r' as i8);

        while len - p >= 32 {
            // SAFETY: `len - p >= 32` ensures `p + 32 <= data.len()`, so the 32-byte load
            // stays strictly within `data`; `_mm256_loadu_si256` permits unaligned pointers.
            #[allow(clippy::cast_ptr_alignment)]
            let v = unsafe { _mm256_loadu_si256(data.as_ptr().add(p).cast::<__m256i>()) };
            let hit = _mm256_or_si256(_mm256_cmpeq_epi8(v, lf), _mm256_cmpeq_epi8(v, cr));
            let mask = _mm256_movemask_epi8(hit) as u32;
            if mask != 0 {
                return p + mask.trailing_zeros() as usize;
            }
            p += 32;
        }
    }

    find_eol_scalar(data, p)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn find_eol_neon(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();
    if len - p >= 16 {
        let lf = vdupq_n_u8(b'\n');
        let cr = vdupq_n_u8(b'\r');
        while len - p >= 16 {
            // SAFETY: `len - p >= 16` ensures 16 bytes at `data.as_ptr().add(p)` are in bounds.
            let v = unsafe { vld1q_u8(data.as_ptr().add(p)) };
            let hit = vorrq_u8(vceqq_u8(v, lf), vceqq_u8(v, cr));
            if vmaxvq_u8(hit) != 0 {
                return p + neon_movemask_u8(hit).trailing_zeros() as usize;
            }
            p += 16;
        }
    }
    find_eol_scalar(data, p)
}

#[inline]
fn find_lit_special_scalar(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    while p < data.len() {
        let b = data[p];
        if b == b'(' || b == b')' || b == b'\\' {
            break;
        }
        p += 1;
    }
    p
}

/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_lit_special_avx2(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 32 {
        let lparen = _mm256_set1_epi8(b'(' as i8);
        let rparen = _mm256_set1_epi8(b')' as i8);
        let bslash = _mm256_set1_epi8(b'\\' as i8);

        while len - p >= 32 {
            // SAFETY: `len - p >= 32` ensures `p + 32 <= data.len()`, so the 32-byte load
            // stays strictly within `data`; `_mm256_loadu_si256` permits unaligned pointers.
            #[allow(clippy::cast_ptr_alignment)]
            let v = unsafe { _mm256_loadu_si256(data.as_ptr().add(p).cast::<__m256i>()) };
            let hit = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, lparen), _mm256_cmpeq_epi8(v, rparen)),
                _mm256_cmpeq_epi8(v, bslash),
            );
            let mask = _mm256_movemask_epi8(hit) as u32;
            if mask != 0 {
                return p + mask.trailing_zeros() as usize;
            }
            p += 32;
        }
    }

    find_lit_special_scalar(data, p)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn find_lit_special_neon(data: &[u8], pos: usize) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();
    if len - p >= 16 {
        let lparen = vdupq_n_u8(b'(');
        let rparen = vdupq_n_u8(b')');
        let bslash = vdupq_n_u8(b'\\');
        while len - p >= 16 {
            // SAFETY: `len - p >= 16` ensures 16 bytes at `data.as_ptr().add(p)` are in bounds.
            let v = unsafe { vld1q_u8(data.as_ptr().add(p)) };
            let hit = vorrq_u8(
                vorrq_u8(vceqq_u8(v, lparen), vceqq_u8(v, rparen)),
                vceqq_u8(v, bslash),
            );
            if vmaxvq_u8(hit) != 0 {
                return p + neon_movemask_u8(hit).trailing_zeros() as usize;
            }
            p += 16;
        }
    }
    find_lit_special_scalar(data, p)
}

#[inline]
fn find_byte_scalar(data: &[u8], pos: usize, needle: u8) -> usize {
    let mut p = pos.min(data.len());
    while p < data.len() && data[p] != needle {
        p += 1;
    }
    p
}

/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_byte_avx2(data: &[u8], pos: usize, needle: u8) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();

    if len - p >= 32 {
        let target = _mm256_set1_epi8(needle as i8);

        while len - p >= 32 {
            // SAFETY: `len - p >= 32` ensures `p + 32 <= data.len()`, so the 32-byte load
            // stays strictly within `data`; `_mm256_loadu_si256` permits unaligned pointers.
            #[allow(clippy::cast_ptr_alignment)]
            let v = unsafe { _mm256_loadu_si256(data.as_ptr().add(p).cast::<__m256i>()) };
            let hit = _mm256_cmpeq_epi8(v, target);
            let mask = _mm256_movemask_epi8(hit) as u32;
            if mask != 0 {
                return p + mask.trailing_zeros() as usize;
            }
            p += 32;
        }
    }

    find_byte_scalar(data, p, needle)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn find_byte_neon(data: &[u8], pos: usize, needle: u8) -> usize {
    let mut p = pos.min(data.len());
    let len = data.len();
    if len - p >= 16 {
        let target = vdupq_n_u8(needle);
        while len - p >= 16 {
            // SAFETY: `len - p >= 16` ensures 16 bytes at `data.as_ptr().add(p)` are in bounds.
            let v = unsafe { vld1q_u8(data.as_ptr().add(p)) };
            let hit = vceqq_u8(v, target);
            if vmaxvq_u8(hit) != 0 {
                return p + neon_movemask_u8(hit).trailing_zeros() as usize;
            }
            p += 16;
        }
    }
    find_byte_scalar(data, p, needle)
}

/// Exact powers of 10 representable without rounding in IEEE 754 `f64` (`10^0 ..= 10^22`).
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Parses a signed ASCII integer (`[+-]?[0-9]+`) into `i64` with exact overflow checks.
#[inline]
pub fn parse_i64_fast(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let first = bytes[0];
    let neg = first == b'-';
    let has_sign = neg || first == b'+';
    let mut i = usize::from(has_sign);
    if i == bytes.len() {
        return None;
    }

    let limit = (i64::MAX as u64) + u64::from(neg);
    let mut acc: u64 = 0;

    while i < bytes.len() {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        let d = u64::from(d);
        if acc > (limit - d) / 10 {
            return None;
        }
        acc = acc * 10 + d;
        i += 1;
    }

    if neg {
        Some(acc.wrapping_neg() as i64)
    } else {
        Some(acc as i64)
    }
}

/// Parses a PDF real/number (`[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)`) into `f64` without allocations.
#[inline]
pub fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let first = bytes[0];
    let neg = first == b'-';
    let mut i = usize::from(neg || first == b'+');
    if i == bytes.len() {
        return None;
    }

    let sign_bit = u64::from(neg) << 63;

    // Fast path for typical PDF coordinates/matrices (<= 18 bytes after sign: zero overflow risk,
    // tight branch-minimal integer and fractional digit loops).
    if bytes.len() - i <= 18 {
        let int_start = i;
        let mut mantissa: u64 = 0;
        while i < bytes.len() {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            mantissa = mantissa * 10 + u64::from(d);
            i += 1;
        }
        let int_digits = i - int_start;
        if i == bytes.len() {
            if int_digits == 0 {
                return None;
            }
            return Some(f64::from_bits((mantissa as f64).to_bits() | sign_bit));
        }
        if bytes[i] == b'.' {
            i += 1;
            let frac_start = i;
            while i < bytes.len() {
                let d = bytes[i].wrapping_sub(b'0');
                if d > 9 {
                    return None;
                }
                mantissa = mantissa * 10 + u64::from(d);
                i += 1;
            }
            let frac_digits = i - frac_start;
            if int_digits == 0 && frac_digits == 0 {
                return None;
            }
            if mantissa == 0 {
                return Some(f64::from_bits(sign_bit));
            }
            if mantissa <= (1u64 << 53) && frac_digits < POW10_F64.len() {
                let v = (mantissa as f64) / POW10_F64[frac_digits];
                return Some(f64::from_bits(v.to_bits() | sign_bit));
            }
            // Fall through to general path for > 53-bit mantissa precision.
            i = usize::from(neg || first == b'+');
        } else {
            return None;
        }
    }

    let mut mantissa: u64 = 0;
    let mut sig_digits: u32 = 0;
    let mut frac_digits: i32 = 0;
    let mut extra_int_digits: i32 = 0;
    let mut in_frac = false;
    let mut saw_digit = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' {
            if in_frac {
                return None;
            }
            in_frac = true;
        } else {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            saw_digit = true;
            if sig_digits < 19 {
                if mantissa != 0 || d != 0 {
                    mantissa = mantissa * 10 + u64::from(d);
                    sig_digits += 1;
                }
                if in_frac {
                    frac_digits = frac_digits.saturating_add(1);
                }
            } else if !in_frac {
                extra_int_digits = extra_int_digits.saturating_add(1);
            }
        }
        i += 1;
    }

    if !saw_digit {
        return None;
    }

    let sign_bit = (u64::from(neg)) << 63;
    if mantissa == 0 {
        return Some(f64::from_bits(sign_bit));
    }

    let exp10 = extra_int_digits.saturating_sub(frac_digits);
    let val = if exp10 > 308 {
        f64::INFINITY
    } else if exp10 < -342 {
        0.0
    } else {
        let mut v = mantissa as f64;
        let mut exp = exp10;
        if exp > 0 {
            while exp > 22 {
                v *= POW10_F64[22];
                exp -= 22;
            }
            v *= POW10_F64[exp as usize];
        } else if exp < 0 {
            while exp < -22 {
                v /= POW10_F64[22];
                exp += 22;
            }
            v /= POW10_F64[(-exp) as usize];
        }
        v
    };

    Some(f64::from_bits(val.to_bits() | sign_bit))
}

/// Parses a PDF real/number into `f32` without allocations.
#[inline]
pub fn parse_f32_fast(bytes: &[u8]) -> Option<f32> {
    parse_f64_fast(bytes).map(|v| v as f32)
}

/// Zero-copy PDF token referencing byte spans inside the source buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Token {
    DictStart,
    DictEnd,
    ArrayStart,
    ArrayEnd,
    Name(Span),
    LitString(Span),
    HexString(Span),
    Int(i64),
    Real(f64),
    Bool(bool),
    Null,
    Keyword(Span),
}

/// Zero-copy, zero-allocation PDF lexer with runtime SIMD acceleration.
#[derive(Debug, Clone, Copy)]
pub struct SimdLexer<'a> {
    data: &'a [u8],
    pos: usize,
    use_simd: bool,
}

impl<'a> SimdLexer<'a> {
    /// Creates a new lexer starting at byte offset 0 using runtime CPU feature detection.
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self::new_at(data, 0)
    }

    /// Creates a new lexer starting at `pos` using compile-time or runtime SIMD detection.
    #[inline]
    pub fn new_at(data: &'a [u8], pos: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_simd = if cfg!(target_feature = "avx2") {
            true
        } else {
            std::arch::is_x86_feature_detected!("avx2")
        };
        #[cfg(target_arch = "aarch64")]
        let use_simd = true;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let use_simd = false;

        Self {
            data,
            pos: pos.min(data.len()),
            use_simd,
        }
    }

    /// Creates a new scalar-only lexer starting at `pos` (for benchmarking and differential tests).
    #[inline]
    pub fn new_scalar(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos: pos.min(data.len()),
            use_simd: false,
        }
    }

    /// Returns the current byte offset in `data`.
    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Moves the lexer cursor to `pos`, clamped to `data.len()`.
    #[inline]
    pub fn set_pos(&mut self, pos: usize) {
        self.pos = pos.min(self.data.len());
    }

    /// Returns the underlying source buffer.
    #[inline]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Returns `true` when the cursor has reached the end of `data`.
    #[inline]
    pub fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    fn skip_ws_at(&self, pos: usize) -> usize {
        let mut p = pos.min(self.data.len());
        // Fast inline exit for single-byte whitespace gaps typical in PDF content streams.
        if p >= self.data.len() || !is_pdf_ws(self.data[p]) {
            return p;
        }
        p += 1;
        if p >= self.data.len() || !is_pdf_ws(self.data[p]) {
            return p;
        }
        p += 1;
        #[cfg(target_arch = "x86_64")]
        if self.use_simd && self.data.len() - p >= 32 {
            // SAFETY: `self.use_simd` is private and only set when AVX2 is enabled via
            // `target_feature` or `std::arch::is_x86_feature_detected!("avx2")`.
            return unsafe { skip_ws_avx2(self.data, p) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_simd && self.data.len() - p >= 16 {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            return unsafe { skip_ws_neon(self.data, p) };
        }
        skip_ws_scalar(self.data, p)
    }

    #[inline]
    fn find_ws_or_delim_at(&self, pos: usize) -> usize {
        let mut p = pos.min(self.data.len());
        // Inline prefix scan avoids crossing into SIMD setup on short tokens.
        let inline_end = (p + 8).min(self.data.len());
        while p < inline_end {
            if is_ws_or_delim(self.data[p]) {
                return p;
            }
            p += 1;
        }
        #[cfg(target_arch = "x86_64")]
        if self.use_simd && self.data.len() - p >= 32 {
            // SAFETY: `self.use_simd` is private and only set when AVX2 is enabled via
            // `target_feature` or `std::arch::is_x86_feature_detected!("avx2")`.
            return unsafe { find_ws_or_delim_avx2(self.data, p) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_simd && self.data.len() - p >= 16 {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            return unsafe { find_ws_or_delim_neon(self.data, p) };
        }
        find_ws_or_delim_scalar(self.data, p)
    }

    #[inline]
    fn find_eol_at(&self, pos: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.use_simd {
            // SAFETY: `self.use_simd` is private and only set when AVX2 is enabled.
            return unsafe { find_eol_avx2(self.data, pos) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_simd {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            return unsafe { find_eol_neon(self.data, pos) };
        }
        find_eol_scalar(self.data, pos)
    }

    #[inline]
    fn find_lit_special_at(&self, pos: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.use_simd {
            // SAFETY: `self.use_simd` is private and only set when AVX2 is enabled.
            return unsafe { find_lit_special_avx2(self.data, pos) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_simd {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            return unsafe { find_lit_special_neon(self.data, pos) };
        }
        find_lit_special_scalar(self.data, pos)
    }

    #[inline]
    fn find_byte_at(&self, pos: usize, needle: u8) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.use_simd {
            // SAFETY: `self.use_simd` is private and only set when AVX2 is enabled.
            return unsafe { find_byte_avx2(self.data, pos, needle) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_simd {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            return unsafe { find_byte_neon(self.data, pos, needle) };
        }
        find_byte_scalar(self.data, pos, needle)
    }

    /// Advances `pos` past all PDF whitespace and `% ...` comments.
    pub fn skip_ws_and_comments(&mut self) {
        loop {
            self.pos = self.skip_ws_at(self.pos);
            if self.pos >= self.data.len() || self.data[self.pos] != b'%' {
                break;
            }
            self.pos = self.find_eol_at(self.pos + 1);
        }
    }

    /// Reads and returns the next PDF token, or `Ok(None)` at EOF.
    #[inline]
    pub fn next_token(&mut self) -> Result<Option<Token>, PdfError> {
        self.skip_ws_and_comments();
        if self.pos >= self.data.len() {
            return Ok(None);
        }

        match self.data[self.pos] {
            b'<' => {
                if self.data.get(self.pos + 1) == Some(&b'<') {
                    self.pos += 2;
                    Ok(Some(Token::DictStart))
                } else {
                    let start = self.pos + 1;
                    let end = self.find_byte_at(start, b'>');
                    if end >= self.data.len() {
                        return Err(PdfError::UnexpectedEof);
                    }
                    let span = Span::from_range(start, end).ok_or(PdfError::InvalidToken)?;
                    self.pos = end + 1;
                    Ok(Some(Token::HexString(span)))
                }
            }
            b'>' => {
                if self.data.get(self.pos + 1) == Some(&b'>') {
                    self.pos += 2;
                    Ok(Some(Token::DictEnd))
                } else {
                    Err(PdfError::InvalidToken)
                }
            }
            b'[' => {
                self.pos += 1;
                Ok(Some(Token::ArrayStart))
            }
            b']' => {
                self.pos += 1;
                Ok(Some(Token::ArrayEnd))
            }
            b'/' => {
                let start = self.pos + 1;
                let end = self.find_ws_or_delim_at(start);
                let span = Span::from_range(start, end).ok_or(PdfError::InvalidToken)?;
                self.pos = end;
                Ok(Some(Token::Name(span)))
            }
            b'(' => self.scan_lit_string(),
            b')' | b'{' | b'}' => Err(PdfError::InvalidToken),
            first => {
                let start = self.pos;
                let end = self.find_ws_or_delim_at(start);
                let word = &self.data[start..end];
                self.pos = end;

                match word {
                    b"true" => return Ok(Some(Token::Bool(true))),
                    b"false" => return Ok(Some(Token::Bool(false))),
                    b"null" => return Ok(Some(Token::Null)),
                    _ => {}
                }

                if matches!(first, b'0'..=b'9' | b'+' | b'-' | b'.') {
                    if let Some(n) = parse_i64_fast(word) {
                        return Ok(Some(Token::Int(n)));
                    }
                    if let Some(f) = parse_f64_fast(word) {
                        return Ok(Some(Token::Real(f)));
                    }
                }

                let span = Span::from_range(start, end).ok_or(PdfError::InvalidToken)?;
                Ok(Some(Token::Keyword(span)))
            }
        }
    }

    fn scan_lit_string(&mut self) -> Result<Option<Token>, PdfError> {
        let start = self.pos + 1;
        let mut p = start;
        let mut depth: u32 = 1;

        while depth > 0 {
            p = self.find_lit_special_at(p);
            if p >= self.data.len() {
                return Err(PdfError::UnexpectedEof);
            }
            match self.data[p] {
                b'(' => {
                    depth += 1;
                    p += 1;
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        let span = Span::from_range(start, p).ok_or(PdfError::InvalidToken)?;
                        self.pos = p + 1;
                        return Ok(Some(Token::LitString(span)));
                    }
                    p += 1;
                }
                b'\\' => {
                    p += 1;
                    if p >= self.data.len() {
                        return Err(PdfError::UnexpectedEof);
                    }
                    if self.data[p] == b'\r' && self.data.get(p + 1) == Some(&b'\n') {
                        p += 2;
                    } else {
                        p += 1;
                    }
                }
                _ => unreachable!("find_lit_special_at only stops on (, ), or \\"),
            }
        }

        unreachable!("loop only exits via return")
    }

    /// Peeks the next PDF token without advancing `self.pos`.
    #[inline]
    pub fn peek_token(&self) -> Result<Option<Token>, PdfError> {
        let mut clone = *self;
        clone.next_token()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_features_detect() {
        let features = CpuFeatures::detect();
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(features.avx2, std::arch::is_x86_feature_detected!("avx2"));
            assert_eq!(
                features.avx512f,
                std::arch::is_x86_feature_detected!("avx512f")
            );
            assert_eq!(features.bmi2, std::arch::is_x86_feature_detected!("bmi2"));
            assert!(!features.neon);
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert!(features.neon);
            assert!(!features.avx2);
        }
    }

    #[test]
    fn test_char_classes() {
        let ws = [0x00u8, 0x09, 0x0A, 0x0C, 0x0D, 0x20];
        let delims = b"()<>[]{}/%";

        for b in 0u8..=255 {
            let expected_ws = ws.contains(&b);
            let expected_delim = delims.contains(&b);
            assert_eq!(is_pdf_ws(b), expected_ws, "ws mismatch for {b:#04x}");
            assert_eq!(
                is_pdf_delim(b),
                expected_delim,
                "delim mismatch for {b:#04x}"
            );
            assert_eq!(
                is_ws_or_delim(b),
                expected_ws || expected_delim,
                "ws_or_delim mismatch for {b:#04x}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_skip_ws_avx2_exhaustive() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for b in 0u8..=255 {
            for lane in 0..32 {
                let mut buf = [b' '; 65];
                buf[lane] = b;
                let expected = skip_ws_scalar(&buf, 0);
                // SAFETY: AVX2 availability was checked at the start of this test.
                let actual = unsafe { skip_ws_avx2(&buf, 0) };
                assert_eq!(
                    actual, expected,
                    "skip_ws mismatch for byte {b:#04x} lane {lane}"
                );
            }
        }

        for len in 0..=65 {
            let ws_only = vec![b'\t'; len];
            assert_eq!(
                // SAFETY: AVX2 availability was checked at the start of this test.
                unsafe { skip_ws_avx2(&ws_only, 0) },
                skip_ws_scalar(&ws_only, 0)
            );
            assert_eq!(
                // SAFETY: AVX2 availability was checked at the start of this test.
                unsafe { skip_ws_avx2(&ws_only, len + 10) },
                len
            );

            for hit in 0..len {
                let mut buf = vec![0x00u8; len];
                buf[hit] = b'X';
                let expected = skip_ws_scalar(&buf, 0);
                // SAFETY: AVX2 availability was checked at the start of this test.
                let actual = unsafe { skip_ws_avx2(&buf, 0) };
                assert_eq!(actual, expected, "tail len={len} hit={hit}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_find_ws_or_delim_avx2_exhaustive() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for b in 0u8..=255 {
            for lane in 0..32 {
                let mut buf = [b'a'; 65];
                buf[lane] = b;
                let expected = find_ws_or_delim_scalar(&buf, 0);
                // SAFETY: AVX2 availability was checked at the start of this test.
                let actual = unsafe { find_ws_or_delim_avx2(&buf, 0) };
                assert_eq!(
                    actual, expected,
                    "find_ws_or_delim mismatch for byte {b:#04x} lane {lane}"
                );
            }
        }

        for len in 0..=65 {
            let reg_only = vec![b'Z'; len];
            assert_eq!(
                // SAFETY: AVX2 availability was checked at the start of this test.
                unsafe { find_ws_or_delim_avx2(&reg_only, 0) },
                find_ws_or_delim_scalar(&reg_only, 0)
            );
            assert_eq!(
                // SAFETY: AVX2 availability was checked at the start of this test.
                unsafe { find_ws_or_delim_avx2(&reg_only, len + 5) },
                len
            );

            for hit in 0..len {
                let mut buf = vec![b'A'; len];
                buf[hit] = b'/';
                let expected = find_ws_or_delim_scalar(&buf, 0);
                // SAFETY: AVX2 availability was checked at the start of this test.
                let actual = unsafe { find_ws_or_delim_avx2(&buf, 0) };
                assert_eq!(actual, expected, "tail len={len} hit={hit}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_internal_scanners_avx2_vs_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for b in 0u8..=255 {
            for lane in 0..32 {
                let mut buf = [b'x'; 65];
                buf[lane] = b;

                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(unsafe { find_eol_avx2(&buf, 0) }, find_eol_scalar(&buf, 0));
                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(
                    unsafe { find_lit_special_avx2(&buf, 0) },
                    find_lit_special_scalar(&buf, 0)
                );
                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(
                    unsafe { find_byte_avx2(&buf, 0, b'>') },
                    find_byte_scalar(&buf, 0, b'>')
                );
            }
        }

        for len in 0..=65 {
            let mut buf = vec![b'm'; len];
            if len > 0 {
                let pos = len - 1;
                buf[pos] = b'\r';
                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(unsafe { find_eol_avx2(&buf, 0) }, find_eol_scalar(&buf, 0));
                buf[pos] = b'\\';
                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(
                    unsafe { find_lit_special_avx2(&buf, 0) },
                    find_lit_special_scalar(&buf, 0)
                );
                buf[pos] = b'>';
                // SAFETY: AVX2 availability was checked at the start of this test.
                assert_eq!(
                    unsafe { find_byte_avx2(&buf, 0, b'>') },
                    find_byte_scalar(&buf, 0, b'>')
                );
            }
        }
    }

    #[test]
    fn test_parse_i64_fast() {
        assert_eq!(parse_i64_fast(b"0"), Some(0));
        assert_eq!(parse_i64_fast(b"-0"), Some(0));
        assert_eq!(parse_i64_fast(b"+0"), Some(0));
        assert_eq!(parse_i64_fast(b"42"), Some(42));
        assert_eq!(parse_i64_fast(b"+42"), Some(42));
        assert_eq!(parse_i64_fast(b"-42"), Some(-42));
        assert_eq!(parse_i64_fast(b"000000000000000000000042"), Some(42));
        assert_eq!(parse_i64_fast(b"9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_i64_fast(b"+9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_i64_fast(b"-9223372036854775808"), Some(i64::MIN));

        assert_eq!(parse_i64_fast(b"9223372036854775808"), None);
        assert_eq!(parse_i64_fast(b"-9223372036854775809"), None);
        assert_eq!(parse_i64_fast(b"99999999999999999999"), None);
        assert_eq!(parse_i64_fast(b""), None);
        assert_eq!(parse_i64_fast(b"+"), None);
        assert_eq!(parse_i64_fast(b"-"), None);
        assert_eq!(parse_i64_fast(b"12a"), None);
        assert_eq!(parse_i64_fast(b"1.0"), None);
        assert_eq!(parse_i64_fast(b" 1"), None);
    }

    #[test]
    fn test_parse_f64_fast_and_f32() {
        let neg_zero = parse_f64_fast(b"-0.0").expect("valid -0.0");
        assert_eq!(neg_zero.to_bits(), (-0.0_f64).to_bits());
        let neg_zero_int = parse_f64_fast(b"-0").expect("valid -0");
        assert_eq!(neg_zero_int.to_bits(), (-0.0_f64).to_bits());
        let pos_zero = parse_f64_fast(b"0.0").expect("valid 0.0");
        assert_eq!(pos_zero.to_bits(), 0.0_f64.to_bits());

        let exact_cases = [
            "0",
            "42",
            "42.",
            "-42.",
            ".25",
            "-.25",
            "+.25",
            "0.70710678",
            "-0.70710678",
            "612.0",
            "792.0",
            "0.000123456",
            "-12345.6789",
            "0.00000000000000000000123",
            "100000000000000000000.0",
        ];

        for s in exact_cases {
            let expected: f64 = s.parse().expect("std parse");
            let actual = parse_f64_fast(s.as_bytes()).expect("fast parse");
            let diff = (actual - expected).abs();
            let tol = 4.0 * f64::EPSILON * expected.abs();
            assert!(
                diff <= tol,
                "f64 mismatch for {s}: actual={actual}, expected={expected}"
            );
        }

        // 25+ digit decimals compared against std `str::parse::<f64>()`.
        let long_cases = [
            "0.12345678901234567890123456789",
            "-9876543210987654321098765.4321",
            "0.000000000000000000000000123456789012345678901",
            "123456789012345678901234567890.0",
        ];
        for s in long_cases {
            let expected: f64 = s.parse().expect("std parse");
            let actual = parse_f64_fast(s.as_bytes()).expect("fast parse");
            let diff = (actual - expected).abs();
            let tol = 8.0 * f64::EPSILON * expected.abs();
            assert!(
                diff <= tol,
                "long f64 mismatch for {s}: actual={actual}, expected={expected}"
            );
        }

        // Absurdly long inputs must not overflow exponents or fail.
        let mut huge_small = String::from("0.");
        huge_small.extend(std::iter::repeat_n('0', 500));
        huge_small.push('1');
        assert_eq!(parse_f64_fast(huge_small.as_bytes()), Some(0.0));

        let mut huge_pos = String::from("1");
        huge_pos.extend(std::iter::repeat_n('0', 500));
        assert_eq!(parse_f64_fast(huge_pos.as_bytes()), Some(f64::INFINITY));

        let mut huge_neg = String::from("-1");
        huge_neg.extend(std::iter::repeat_n('0', 500));
        assert_eq!(parse_f64_fast(huge_neg.as_bytes()), Some(f64::NEG_INFINITY));

        let mut many_zeros = String::from("0.");
        many_zeros.extend(std::iter::repeat_n('0', 5000));
        assert_eq!(parse_f64_fast(many_zeros.as_bytes()), Some(0.0));

        // Rejected inputs.
        for bad in [
            "", "+", "-", ".", "+.", "-.", "1..2", "1e5", "1E-5", "12a", "inf", "NaN", " 1.0",
        ] {
            assert_eq!(
                parse_f64_fast(bad.as_bytes()),
                None,
                "expected None for {bad:?}"
            );
        }

        // f32 fast parser checks.
        assert_eq!(
            parse_f32_fast(b"-0.0").expect("f32 -0.0").to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(parse_f32_fast(b"-.25"), Some(-0.25_f32));
        assert_eq!(parse_f32_fast(b"42."), Some(42.0_f32));
        assert_eq!(parse_f32_fast(b"1e2"), None);
    }

    #[test]
    fn test_simd_lexer_differential() {
        let pdf = b"%PDF-1.7\r\n\
            % comment with spaces and symbols << /Ignored >>\n\
            1 0 obj\r\n\
            << /Type /Catalog /Pages 2 0 R /Count 42 /Scale -0.75 /Flag true /Opt false /Missing null >>\n\
            [ .25 -.25 42. -0.0 (hello \\(nested (parens)\\) \\\\ line\ncont\\\r\nend) <48656c6c6f 20 576f726c64> / ]\n\
            BT /F1 12 Tf 0.70710678 0.70710678 -0.70710678 0.70710678 72 720 Tm (Hi) Tj ET\n\
            endobj\n";

        let mut lex_fast = SimdLexer::new(pdf);
        let mut lex_scalar = SimdLexer::new_scalar(pdf, 0);

        let mut tokens_fast = Vec::new();
        let mut tokens_scalar = Vec::new();

        while let Some(tok) = lex_fast.next_token().expect("fast lex") {
            tokens_fast.push(tok);
        }
        while let Some(tok) = lex_scalar.next_token().expect("scalar lex") {
            tokens_scalar.push(tok);
        }

        assert_eq!(tokens_fast, tokens_scalar);
        assert!(lex_fast.is_eof());
        assert!(lex_scalar.is_eof());
        assert_eq!(lex_fast.pos(), pdf.len());
        assert_eq!(lex_scalar.pos(), pdf.len());

        // Verify key token variants and zero-copy spans.
        assert_eq!(tokens_fast[0], Token::Int(1));
        assert_eq!(tokens_fast[1], Token::Int(0));
        assert_eq!(
            match tokens_fast[2] {
                Token::Keyword(s) => s.as_bytes(pdf),
                other => panic!("expected Keyword, got {other:?}"),
            },
            Some(b"obj".as_slice())
        );
        assert_eq!(tokens_fast[3], Token::DictStart);
        assert_eq!(
            match tokens_fast[4] {
                Token::Name(s) => s.as_bytes(pdf),
                other => panic!("expected Name, got {other:?}"),
            },
            Some(b"Type".as_slice())
        );
        assert!(tokens_fast.contains(&Token::Bool(true)));
        assert!(tokens_fast.contains(&Token::Bool(false)));
        assert!(tokens_fast.contains(&Token::Null));
        assert!(tokens_fast.contains(&Token::DictEnd));
        assert!(tokens_fast.contains(&Token::ArrayStart));
        assert!(tokens_fast.contains(&Token::ArrayEnd));
        assert!(
            tokens_fast.contains(&Token::Name(Span::new(
                tokens_fast
                    .iter()
                    .find_map(|t| match *t {
                        Token::Name(s) if s.as_bytes(pdf) == Some(b"".as_slice()) => Some(s.offset),
                        _ => None,
                    })
                    .expect("empty name / present"),
                0
            )))
        );

        let has_neg_zero = tokens_fast.iter().any(|t| match *t {
            Token::Real(v) => v.to_bits() == (-0.0_f64).to_bits(),
            _ => false,
        });
        assert!(has_neg_zero, "expected -0.0 token");

        let has_hex = tokens_fast.iter().any(|t| match *t {
            Token::HexString(s) => s.as_bytes(pdf) == Some(b"48656c6c6f 20 576f726c64".as_slice()),
            _ => false,
        });
        assert!(has_hex, "expected HexString token");

        let has_lit = tokens_fast.iter().any(|t| match *t {
            Token::LitString(s) => {
                s.as_bytes(pdf)
                    == Some(b"hello \\(nested (parens)\\) \\\\ line\ncont\\\r\nend".as_slice())
            }
            _ => false,
        });
        assert!(has_lit, "expected LitString token");
    }

    #[test]
    fn test_simd_lexer_peek_and_errors() {
        let data = b"  /Name 123 ";
        let mut lex = SimdLexer::new(data);
        assert_eq!(lex.data(), data);
        let p0 = lex.pos();
        let peeked = lex.peek_token().expect("peek").expect("token");
        assert_eq!(lex.pos(), p0);
        let next = lex.next_token().expect("next").expect("token");
        assert_eq!(peeked, next);
        assert_eq!(lex.next_token().expect("int"), Some(Token::Int(123)));
        assert_eq!(lex.next_token().expect("eof"), None);

        lex.set_pos(0);
        assert_eq!(lex.pos(), 0);
        assert!(!lex.is_eof());

        // Error cases.
        assert_eq!(
            SimdLexer::new(b"(unclosed").next_token(),
            Err(PdfError::UnexpectedEof)
        );
        assert_eq!(
            SimdLexer::new(b"(abc\\").next_token(),
            Err(PdfError::UnexpectedEof)
        );
        assert_eq!(
            SimdLexer::new(b"<4142").next_token(),
            Err(PdfError::UnexpectedEof)
        );
        assert_eq!(
            SimdLexer::new(b">").next_token(),
            Err(PdfError::InvalidToken)
        );
        assert_eq!(
            SimdLexer::new(b")").next_token(),
            Err(PdfError::InvalidToken)
        );
        assert_eq!(
            SimdLexer::new(b"{").next_token(),
            Err(PdfError::InvalidToken)
        );
        assert_eq!(
            SimdLexer::new(b"}").next_token(),
            Err(PdfError::InvalidToken)
        );
    }
}
