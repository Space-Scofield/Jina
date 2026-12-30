//! Step 4: Fixed-memory LRU `TileCache`, AVX2 Porter-Duff `src_over` alpha blending,
//! AVX2 `CMYK`/`Grayscale -> sRGB` conversions, and analytical anti-aliased `256x256`
//! tile rasterizer.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_loadl_epi64, _mm_mulhi_epu16,
    _mm_mullo_epi16, _mm_set1_epi16, _mm_srli_si128, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    _mm256_add_epi16, _mm256_blend_epi16, _mm256_loadu_si256, _mm256_mulhi_epu16,
    _mm256_mullo_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_set_m128i, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpackhi_epi32, _mm256_unpacklo_epi8,
    _mm256_unpacklo_epi32, _mm256_xor_si256,
};

use crate::display_list::{
    BlendMode, COLOR_WHITE, DisplayList, DrawKind, FillRule, PaintMode, ShadingKind, VERB_CLOSE,
    VERB_CUBIC, VERB_LINE, VERB_MOVE, rgba8,
};
use crate::font::{FontRegistry, GlyphAtlas, GlyphKey};
use crate::simd_asm;

/// Width and height of a rendered tile in pixels.
pub const TILE_SIZE: usize = 256;

/// Total number of RGBA8888 pixels in a single tile (`256 * 256`).
pub const TILE_PIXELS: usize = TILE_SIZE * TILE_SIZE;

const MAX_FLATTEN_DEPTH: u8 = 10;
const CUBIC_TOL_SQ: f32 = (0.25 * 4.0 / 3.0) * (0.25 * 4.0 / 3.0);
const SENTINEL: u32 = u32::MAX;

/// Exact rounded division by 255 for `x in 0..=65025` (`x + 128 <= 65153 <= 65535`).
///
/// Mathematically identical to `((x + 128) * 257) >> 16`, which AVX2 computes via
/// `_mm256_mulhi_epu16(x + 128, 0x0101)`.
#[inline]
const fn div255_u16(x: u16) -> u16 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

// ---------------------------------------------------------------------------
// 1. Porter-Duff `src_over` Alpha Blending (Scalar & AVX2)
// ---------------------------------------------------------------------------

#[inline]
fn blend_pixel_u16(sr: u16, sg: u16, sb: u16, eff_a: u16, dst_px: u32) -> u32 {
    let d = dst_px.to_le_bytes();
    let inv_a = 255 - eff_a;
    let r = div255_u16(sr * eff_a + u16::from(d[0]) * inv_a) as u8;
    let g = div255_u16(sg * eff_a + u16::from(d[1]) * inv_a) as u8;
    let b = div255_u16(sb * eff_a + u16::from(d[2]) * inv_a) as u8;
    let a = div255_u16(255 * eff_a + u16::from(d[3]) * inv_a) as u8;
    rgba8(r, g, b, a)
}

/// Scalar straight-source Porter-Duff `src_over` blend of `src` over `dst` (`RGBA8888`).
pub fn blend_rgba_src_over_scalar(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    for (d_px, &s_px) in dst[..n].iter_mut().zip(&src[..n]) {
        let s = s_px.to_le_bytes();
        *d_px = blend_pixel_u16(
            u16::from(s[0]),
            u16::from(s[1]),
            u16::from(s[2]),
            u16::from(s[3]),
            *d_px,
        );
    }
}

/// AVX2 straight-source Porter-Duff `src_over` blend of `src` over `dst` (8 pixels/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn blend_rgba_src_over_avx2(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    // SAFETY: Caller guarantees AVX2 is available on this CPU.
    unsafe {
        let zero = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);
        let c0101 = _mm256_set1_epi16(0x0101u16 as i16);

        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= dst.len().min(src.len())`, so 32 bytes from `src_ptr.add(i)`
            // and `dst_ptr.add(i)` are in bounds; `loadu`/`storeu` allow unaligned access, and
            // `&mut [u32]` / `&[u32]` are guaranteed non-aliasing by Rust's borrow rules.
            let s_vec = _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>());
            let d_vec = _mm256_loadu_si256(dst_ptr.add(i).cast::<__m256i>());

            let s_lo = _mm256_unpacklo_epi8(s_vec, zero);
            let s_hi = _mm256_unpackhi_epi8(s_vec, zero);
            let d_lo = _mm256_unpacklo_epi8(d_vec, zero);
            let d_hi = _mm256_unpackhi_epi8(d_vec, zero);

            let sa_lo = _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(s_lo));
            let sa_hi = _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(s_hi));
            let inv_lo = _mm256_sub_epi16(c255, sa_lo);
            let inv_hi = _mm256_sub_epi16(c255, sa_hi);

            let s_rgb255_lo = _mm256_blend_epi16::<0x88>(s_lo, c255);
            let s_rgb255_hi = _mm256_blend_epi16::<0x88>(s_hi, c255);

            let sum_lo = _mm256_add_epi16(
                _mm256_mullo_epi16(s_rgb255_lo, sa_lo),
                _mm256_mullo_epi16(d_lo, inv_lo),
            );
            let sum_hi = _mm256_add_epi16(
                _mm256_mullo_epi16(s_rgb255_hi, sa_hi),
                _mm256_mullo_epi16(d_hi, inv_hi),
            );

            let out_lo = _mm256_mulhi_epu16(_mm256_add_epi16(sum_lo, c128), c0101);
            let out_hi = _mm256_mulhi_epu16(_mm256_add_epi16(sum_hi, c128), c0101);

            let packed = _mm256_packus_epi16(out_lo, out_hi);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), packed);
            i += 8;
        }
    }

    if i < n {
        blend_rgba_src_over_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// Blends `src` over `dst` using Porter-Duff `src_over`, dispatching to AVX2.
#[inline]
pub fn blend_rgba_src_over(dst: &mut [u32], src: &[u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        blend_rgba_src_over_avx2(dst, src);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 support on this CPU.
            unsafe {
                blend_rgba_src_over_avx2(dst, src);
            }
            return;
        }
        blend_rgba_src_over_scalar(dst, src);
    }
    #[cfg(not(target_arch = "x86_64"))]
    blend_rgba_src_over_scalar(dst, src);
}

/// Scalar coverage-modulated solid-color Porter-Duff `src_over` blend.
pub fn blend_coverage_src_over_scalar(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let c = color.to_le_bytes();
    let sr = u16::from(c[0]);
    let sg = u16::from(c[1]);
    let sb = u16::from(c[2]);
    let ca = u16::from(c[3]);

    for (d_px, &cv) in dst[..n].iter_mut().zip(&cov[..n]) {
        let eff_a = div255_u16(ca * u16::from(cv));
        *d_px = blend_pixel_u16(sr, sg, sb, eff_a, *d_px);
    }
}

/// AVX2 coverage-modulated solid-color Porter-Duff `src_over` blend (8 pixels/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn blend_coverage_src_over_avx2(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let mut i = 0usize;
    let c = color.to_le_bytes();

    // SAFETY: Caller guarantees AVX2 is available on this CPU.
    unsafe {
        let zero = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);
        let c0101 = _mm256_set1_epi16(0x0101u16 as i16);

        let ca_128 = _mm_set1_epi16(i16::from(c[3]));
        let c128_128 = _mm_set1_epi16(128);
        let c0101_128 = _mm_set1_epi16(0x0101u16 as i16);

        let src_rgb255 = _mm256_set1_epi32(rgba8(c[0], c[1], c[2], 255) as i32);
        let src_lo = _mm256_unpacklo_epi8(src_rgb255, zero);

        let dst_ptr = dst.as_mut_ptr();
        let cov_ptr = cov.as_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= dst.len().min(cov.len())`, so 8 bytes from `cov_ptr.add(i)`
            // and 32 bytes from `dst_ptr.add(i)` are valid; `dst` and `cov` cannot alias.
            let cov8 = _mm_loadl_epi64(cov_ptr.add(i).cast::<__m128i>());
            let cov16 = _mm_cvtepu8_epi16(cov8);
            let eff_a = _mm_mulhi_epu16(
                _mm_add_epi16(_mm_mullo_epi16(cov16, ca_128), c128_128),
                c0101_128,
            );

            let dup_lo = _mm_unpacklo_epi16(eff_a, eff_a);
            let dup_hi = _mm_unpackhi_epi16(eff_a, eff_a);
            let eff_lanes = _mm256_set_m128i(dup_hi, dup_lo);
            let eff_lo = _mm256_unpacklo_epi32(eff_lanes, eff_lanes);
            let eff_hi = _mm256_unpackhi_epi32(eff_lanes, eff_lanes);

            let inv_lo = _mm256_sub_epi16(c255, eff_lo);
            let inv_hi = _mm256_sub_epi16(c255, eff_hi);

            let d_vec = _mm256_loadu_si256(dst_ptr.add(i).cast::<__m256i>());
            let d_lo = _mm256_unpacklo_epi8(d_vec, zero);
            let d_hi = _mm256_unpackhi_epi8(d_vec, zero);

            let sum_lo = _mm256_add_epi16(
                _mm256_mullo_epi16(src_lo, eff_lo),
                _mm256_mullo_epi16(d_lo, inv_lo),
            );
            let sum_hi = _mm256_add_epi16(
                _mm256_mullo_epi16(src_lo, eff_hi),
                _mm256_mullo_epi16(d_hi, inv_hi),
            );

            let out_lo = _mm256_mulhi_epu16(_mm256_add_epi16(sum_lo, c128), c0101);
            let out_hi = _mm256_mulhi_epu16(_mm256_add_epi16(sum_hi, c128), c0101);

            let packed = _mm256_packus_epi16(out_lo, out_hi);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), packed);
            i += 8;
        }
    }

    if i < n {
        blend_coverage_src_over_scalar(&mut dst[i..n], &cov[i..n], color);
    }
}

/// Coverage-modulated solid-color `src_over` blend with AVX2 dispatch.
#[inline]
pub fn blend_coverage_src_over(dst: &mut [u32], cov: &[u8], color: u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        blend_coverage_src_over_avx2(dst, cov, color);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 support on this CPU.
            unsafe {
                blend_coverage_src_over_avx2(dst, cov, color);
            }
            return;
        }
        blend_coverage_src_over_scalar(dst, cov, color);
    }
    #[cfg(not(target_arch = "x86_64"))]
    blend_coverage_src_over_scalar(dst, cov, color);
}

// ---------------------------------------------------------------------------
// 2. Color Space Conversions: CMYK & Grayscale -> sRGB (Scalar & AVX2)
// ---------------------------------------------------------------------------

/// Scalar `DeviceCMYK` (4 bytes/pixel) to opaque `sRGB` `RGBA8888` conversion.
pub fn cmyk_to_srgb_scalar(cmyk: &[u8], dst: &mut [u32]) {
    let n = (cmyk.len() / 4).min(dst.len());
    let (chunks, _) = cmyk[..n * 4].as_chunks::<4>();
    for (out, chunk) in dst[..n].iter_mut().zip(chunks) {
        let inv_k = 255 - u16::from(chunk[3]);
        let r = div255_u16((255 - u16::from(chunk[0])) * inv_k) as u8;
        let g = div255_u16((255 - u16::from(chunk[1])) * inv_k) as u8;
        let b = div255_u16((255 - u16::from(chunk[2])) * inv_k) as u8;
        *out = rgba8(r, g, b, 255);
    }
}

/// AVX2 `DeviceCMYK` (4 bytes/pixel) to opaque `sRGB` `RGBA8888` conversion (8 pixels/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn cmyk_to_srgb_avx2(cmyk: &[u8], dst: &mut [u32]) {
    let n = (cmyk.len() / 4).min(dst.len());
    let mut i = 0usize;

    // SAFETY: Caller guarantees AVX2 is available on this CPU.
    unsafe {
        let zero = _mm256_setzero_si256();
        let all_ff = _mm256_set1_epi8(-1);
        let c128 = _mm256_set1_epi16(128);
        let c0101 = _mm256_set1_epi16(0x0101u16 as i16);
        let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

        let src_ptr = cmyk.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= (cmyk.len() / 4).min(dst.len())`, so 32 bytes at
            // `src_ptr.add(i * 4)` and `dst_ptr.add(i)` are within bounds and non-aliasing.
            let raw = _mm256_loadu_si256(src_ptr.add(i * 4).cast::<__m256i>());
            let inv = _mm256_xor_si256(raw, all_ff);

            let inv_lo = _mm256_unpacklo_epi8(inv, zero);
            let inv_hi = _mm256_unpackhi_epi8(inv, zero);

            let k_lo = _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(inv_lo));
            let k_hi = _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(inv_hi));

            let out_lo = _mm256_mulhi_epu16(
                _mm256_add_epi16(_mm256_mullo_epi16(inv_lo, k_lo), c128),
                c0101,
            );
            let out_hi = _mm256_mulhi_epu16(
                _mm256_add_epi16(_mm256_mullo_epi16(inv_hi, k_hi), c128),
                c0101,
            );

            let packed = _mm256_or_si256(_mm256_packus_epi16(out_lo, out_hi), alpha_mask);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), packed);
            i += 8;
        }
    }

    if i < n {
        cmyk_to_srgb_scalar(&cmyk[i * 4..], &mut dst[i..n]);
    }
}

/// Converts `DeviceCMYK` pixels into opaque `sRGB` `RGBA8888`, dispatching to AVX2.
#[inline]
pub fn cmyk_to_srgb(cmyk: &[u8], dst: &mut [u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        cmyk_to_srgb_avx2(cmyk, dst);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 support on this CPU.
            unsafe {
                cmyk_to_srgb_avx2(cmyk, dst);
            }
            return;
        }
        cmyk_to_srgb_scalar(cmyk, dst);
    }
    #[cfg(not(target_arch = "x86_64"))]
    cmyk_to_srgb_scalar(cmyk, dst);
}

/// Scalar `DeviceGray` (1 byte/pixel) to opaque `sRGB` `RGBA8888` conversion.
pub fn gray_to_srgb_scalar(gray: &[u8], dst: &mut [u32]) {
    let n = gray.len().min(dst.len());
    for (out, &g) in dst[..n].iter_mut().zip(&gray[..n]) {
        *out = rgba8(g, g, g, 255);
    }
}

/// AVX2 `DeviceGray` (1 byte/pixel) to opaque `sRGB` `RGBA8888` conversion (8 pixels/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn gray_to_srgb_avx2(gray: &[u8], dst: &mut [u32]) {
    let n = gray.len().min(dst.len());
    let mut i = 0usize;

    // SAFETY: Caller guarantees AVX2 is available on this CPU.
    unsafe {
        let shuf = _mm256_setr_epi8(
            0, 0, 0, -1, 1, 1, 1, -1, 2, 2, 2, -1, 3, 3, 3, -1, 0, 0, 0, -1, 1, 1, 1, -1, 2, 2, 2,
            -1, 3, 3, 3, -1,
        );
        let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

        let src_ptr = gray.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= gray.len().min(dst.len())`, so 8 bytes from `src_ptr.add(i)`
            // and 32 bytes at `dst_ptr.add(i)` are valid and non-aliasing.
            let g8 = _mm_loadl_epi64(src_ptr.add(i).cast::<__m128i>());
            let g_lanes = _mm256_set_m128i(_mm_srli_si128::<4>(g8), g8);
            let out = _mm256_or_si256(_mm256_shuffle_epi8(g_lanes, shuf), alpha_mask);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), out);
            i += 8;
        }
    }

    if i < n {
        gray_to_srgb_scalar(&gray[i..n], &mut dst[i..n]);
    }
}

/// Converts `DeviceGray` pixels into opaque `sRGB` `RGBA8888`, dispatching to AVX2.
#[inline]
pub fn gray_to_srgb(gray: &[u8], dst: &mut [u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        gray_to_srgb_avx2(gray, dst);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 support on this CPU.
            unsafe {
                gray_to_srgb_avx2(gray, dst);
            }
            return;
        }
        gray_to_srgb_scalar(gray, dst);
    }
    #[cfg(not(target_arch = "x86_64"))]
    gray_to_srgb_scalar(gray, dst);
}

// ---------------------------------------------------------------------------
// 3. Fixed-Memory LRU `TileCache`
// ---------------------------------------------------------------------------

/// Cache key identifying a rendered tile by page, tile coordinates, and quantized zoom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileKey {
    pub page: u32,
    pub tile_x: i32,
    pub tile_y: i32,
    pub zoom_q: u16,
}

#[derive(Debug, Clone, Copy)]
struct TileSlot {
    key: TileKey,
    prev: u32,
    next: u32,
    occupied: bool,
}

impl Default for TileSlot {
    #[inline]
    fn default() -> Self {
        Self {
            key: TileKey {
                page: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_q: 0,
            },
            prev: SENTINEL,
            next: SENTINEL,
            occupied: false,
        }
    }
}

/// Fixed-memory intrusive LRU cache for `256x256` RGBA8888 tiles (zero `HashMap`).
#[derive(Debug)]
pub struct TileCache {
    slots: Vec<TileSlot>,
    pixels: Vec<u32>,
    head: u32,
    tail: u32,
    free_head: u32,
    len: usize,
    cap: usize,
    hits: u64,
    misses: u64,
}

impl TileCache {
    /// Allocates a fixed-capacity tile cache holding `max_tiles.max(1)` tiles.
    pub fn new(max_tiles: usize) -> Self {
        let cap = max_tiles.max(1);
        let mut slots = vec![TileSlot::default(); cap];
        for (idx, slot) in slots.iter_mut().enumerate() {
            slot.next = if idx + 1 < cap {
                (idx + 1) as u32
            } else {
                SENTINEL
            };
        }
        let total_pixels = cap
            .checked_mul(TILE_PIXELS)
            .expect("TileCache pixel slab overflow");
        Self {
            slots,
            pixels: vec![0u32; total_pixels],
            head: SENTINEL,
            tail: SENTINEL,
            free_head: 0,
            len: 0,
            cap,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn find_slot(&self, key: TileKey) -> Option<u32> {
        let mut cur = self.head;
        while cur != SENTINEL {
            let slot = &self.slots[cur as usize];
            if slot.occupied && slot.key == key {
                return Some(cur);
            }
            cur = slot.next;
        }
        None
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let (prev, next) = {
            let slot = &self.slots[idx as usize];
            (slot.prev, slot.next)
        };
        if prev != SENTINEL {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SENTINEL {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].prev = SENTINEL;
        self.slots[idx as usize].next = SENTINEL;
    }

    #[inline]
    fn push_front(&mut self, idx: u32) {
        let old_head = self.head;
        self.slots[idx as usize].prev = SENTINEL;
        self.slots[idx as usize].next = old_head;
        if old_head != SENTINEL {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn move_to_front(&mut self, idx: u32) {
        if self.head == idx {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    /// Looks up `key`, promoting it to MRU on hit and returning its `TILE_PIXELS` slice.
    pub fn get(&mut self, key: TileKey) -> Option<&[u32]> {
        let idx = self.find_slot(key)?;
        self.hits = self.hits.saturating_add(1);
        self.move_to_front(idx);
        let start = (idx as usize) * TILE_PIXELS;
        Some(&self.pixels[start..start + TILE_PIXELS])
    }

    /// Returns cached pixels for `key` or renders into an allocated/evicted slot on miss.
    pub fn get_or_render(&mut self, key: TileKey, render: impl FnOnce(&mut [u32])) -> &[u32] {
        if let Some(idx) = self.find_slot(key) {
            self.hits = self.hits.saturating_add(1);
            self.move_to_front(idx);
            let start = (idx as usize) * TILE_PIXELS;
            return &self.pixels[start..start + TILE_PIXELS];
        }

        self.misses = self.misses.saturating_add(1);
        let idx = if self.free_head != SENTINEL {
            let slot_idx = self.free_head;
            self.free_head = self.slots[slot_idx as usize].next;
            self.len += 1;
            slot_idx
        } else {
            let victim = self.tail;
            self.unlink(victim);
            victim
        };

        self.slots[idx as usize].key = key;
        self.slots[idx as usize].occupied = true;
        self.push_front(idx);

        let start = (idx as usize) * TILE_PIXELS;
        let range = start..start + TILE_PIXELS;
        render(&mut self.pixels[range.clone()]);
        &self.pixels[range]
    }

    /// Evicts all cached tiles belonging to `page` while preserving remaining LRU order.
    pub fn invalidate_page(&mut self, page: u32) {
        let mut cur = self.head;
        while cur != SENTINEL {
            let next = self.slots[cur as usize].next;
            if self.slots[cur as usize].occupied && self.slots[cur as usize].key.page == page {
                self.unlink(cur);
                self.slots[cur as usize].occupied = false;
                self.slots[cur as usize].next = self.free_head;
                self.free_head = cur;
                self.len -= 1;
            }
            cur = next;
        }
    }

    /// Clears all cached tiles without releasing the preallocated pixel slab.
    pub fn clear(&mut self) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            slot.occupied = false;
            slot.prev = SENTINEL;
            slot.next = if idx + 1 < self.cap {
                (idx + 1) as u32
            } else {
                SENTINEL
            };
        }
        self.head = SENTINEL;
        self.tail = SENTINEL;
        self.free_head = 0;
        self.len = 0;
    }

    /// Returns the number of cached tiles currently stored.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the maximum tile capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns `true` when zero tiles are cached.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the cumulative cache hit count.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the cumulative cache miss count.
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }
}

// ---------------------------------------------------------------------------
// 4. Analytical Anti-Aliased `256x256` Tile Rasterizer
// ---------------------------------------------------------------------------

/// Viewport mapping PDF bottom-up page coordinates into top-down `256x256` tile space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileView {
    pub page_height: f32,
    pub media_x0: f32,
    pub media_y0: f32,
    pub zoom: f32,
    pub tile_x: i32,
    pub tile_y: i32,
}

impl TileView {
    #[inline]
    fn map_x(self, px: f32) -> f32 {
        (px - self.media_x0) * self.zoom - (self.tile_x as f32) * (TILE_SIZE as f32)
    }

    #[inline]
    fn map_y(self, py: f32) -> f32 {
        (self.page_height - (py - self.media_y0)) * self.zoom
            - (self.tile_y as f32) * (TILE_SIZE as f32)
    }
}

/// Pre-decoded opaque/transparent RGBA8888 image pixel buffer passed to [`render_tile`].
#[derive(Debug, Clone, Copy)]
pub struct DecodedImage<'a> {
    pub obj_num: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [u32],
}

/// Reusable scratch buffers for tile rasterization (avoids per-tile heap allocations).
pub struct RasterScratch {
    fill_edges: Vec<[f32; 4]>,
    clip_edges: Vec<[f32; 4]>,
    stroke_segs: Vec<[f32; 4]>,
    stroke_edges: Vec<[f32; 4]>,
    stroke_dots: Vec<[f32; 2]>,
    subpaths: Vec<(usize, usize, bool)>,
    dash_segs: Vec<[f32; 4]>,
    dash_sps: Vec<(usize, usize, bool)>,
    dash_pat: Vec<f32>,
    active: Vec<[f32; 5]>,
    area: [f32; TILE_SIZE],
    cover: [f32; TILE_SIZE],
    cov_row: [u8; TILE_SIZE],
    clip_cov_row: [u8; TILE_SIZE],
    img_row: [u32; TILE_SIZE],
    clip_mask: Box<[u8; TILE_PIXELS]>,
    clip_tmp: Box<[u8; TILE_PIXELS]>,
    clip_chain: Vec<u32>,
    cached_clip_id: u32,
    cached_clip_active: bool,
}

impl Default for RasterScratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl RasterScratch {
    /// Allocates empty reusable scratch buffers for [`render_tile_with_scratch`].
    pub fn new() -> Self {
        Self {
            fill_edges: Vec::new(),
            clip_edges: Vec::new(),
            stroke_segs: Vec::new(),
            stroke_edges: Vec::new(),
            stroke_dots: Vec::new(),
            subpaths: Vec::new(),
            dash_segs: Vec::new(),
            dash_sps: Vec::new(),
            dash_pat: Vec::new(),
            active: Vec::new(),
            area: [0.0; TILE_SIZE],
            cover: [0.0; TILE_SIZE],
            cov_row: [0; TILE_SIZE],
            clip_cov_row: [0; TILE_SIZE],
            img_row: [0; TILE_SIZE],
            clip_mask: vec![255u8; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            clip_tmp: vec![0u8; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            clip_chain: Vec::new(),
            cached_clip_id: 0,
            cached_clip_active: false,
        }
    }
}

#[inline]
fn push_segment(
    scratch: &mut RasterScratch,
    needs_fill: bool,
    needs_stroke: bool,
    p0: [f32; 2],
    p1: [f32; 2],
) {
    if !p0[0].is_finite() || !p0[1].is_finite() || !p1[0].is_finite() || !p1[1].is_finite() {
        return;
    }
    if (p0[0] - p1[0]).abs() <= 1e-6 && (p0[1] - p1[1]).abs() <= 1e-6 {
        return;
    }
    let seg = [p0[0], p0[1], p1[0], p1[1]];
    if needs_fill {
        scratch.fill_edges.push(seg);
    }
    if needs_stroke {
        scratch.stroke_segs.push(seg);
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_cubic_path(
    scratch: &mut RasterScratch,
    needs_fill: bool,
    needs_stroke: bool,
    p0: [f32; 2],
    c1: [f32; 2],
    c2: [f32; 2],
    p1: [f32; 2],
    depth: u8,
) {
    if !c1[0].is_finite()
        || !c1[1].is_finite()
        || !c2[0].is_finite()
        || !c2[1].is_finite()
        || !p1[0].is_finite()
        || !p1[1].is_finite()
    {
        return;
    }
    let d1x = c1[0] - (p0[0] * (2.0 / 3.0) + p1[0] * (1.0 / 3.0));
    let d1y = c1[1] - (p0[1] * (2.0 / 3.0) + p1[1] * (1.0 / 3.0));
    let d2x = c2[0] - (p0[0] * (1.0 / 3.0) + p1[0] * (2.0 / 3.0));
    let d2y = c2[1] - (p0[1] * (1.0 / 3.0) + p1[1] * (2.0 / 3.0));
    let err_sq = (d1x * d1x + d1y * d1y).max(d2x * d2x + d2y * d2y);
    if depth >= MAX_FLATTEN_DEPTH || err_sq <= CUBIC_TOL_SQ {
        push_segment(scratch, needs_fill, needs_stroke, p0, p1);
        return;
    }
    let m01 = [0.5 * (p0[0] + c1[0]), 0.5 * (p0[1] + c1[1])];
    let m12 = [0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1])];
    let m23 = [0.5 * (c2[0] + p1[0]), 0.5 * (c2[1] + p1[1])];
    let q0 = [0.5 * (m01[0] + m12[0]), 0.5 * (m01[1] + m12[1])];
    let q1 = [0.5 * (m12[0] + m23[0]), 0.5 * (m12[1] + m23[1])];
    let mid = [0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])];
    flatten_cubic_path(
        scratch,
        needs_fill,
        needs_stroke,
        p0,
        m01,
        q0,
        mid,
        depth + 1,
    );
    flatten_cubic_path(
        scratch,
        needs_fill,
        needs_stroke,
        mid,
        q1,
        m23,
        p1,
        depth + 1,
    );
}

pub(crate) fn accumulate_scanline_edges(
    active: &[[f32; 5]],
    ry: i32,
    width: i32,
    area: &mut [f32],
    cover: &mut [f32],
) -> f32 {
    accumulate_scanline_edges_inner(active, ry, width, false, area, cover)
}

fn accumulate_scanline_edges_inner(
    active: &[[f32; 5]],
    ry: i32,
    width: i32,
    sorted_by_y0: bool,
    area: &mut [f32],
    cover: &mut [f32],
) -> f32 {
    let w = (width.max(0) as usize).min(area.len()).min(cover.len());
    let w_i = w.min(i32::MAX as usize) as i32;
    let area = &mut area[..w];
    let cover = &mut cover[..w];
    area.fill(0.0);
    cover.fill(0.0);

    let mut winding_left = 0.0f32;
    let row_top = ry as f32;
    let row_bot = row_top + 1.0;

    for e in active {
        let x0 = e[0];
        let y0 = e[1];
        let y1 = e[2];
        if sorted_by_y0 && y0 >= row_bot {
            break;
        }
        if !y0.is_finite() || !y1.is_finite() || y1 <= row_top || y0 >= row_bot {
            continue;
        }
        let inv_slope = e[3];
        let dir = e[4];

        let sy0 = y0.max(row_top);
        let sy1 = y1.min(row_bot);
        let dy = sy1 - sy0;
        if dy <= 0.0 {
            continue;
        }
        let sx0 = x0 + (sy0 - y0) * inv_slope;
        let sx1 = x0 + (sy1 - y0) * inv_slope;
        if !sx0.is_finite() || !sx1.is_finite() {
            continue;
        }
        let x_lo = sx0.min(sx1);
        let x_hi = sx0.max(sx1);
        let dx = x_hi - x_lo;

        if dx <= 1e-5 {
            let px = x_lo.floor() as i32;
            let signed_dy = dir * dy;
            if px < 0 {
                winding_left += signed_dy;
            } else if px < w_i {
                let pidx = px as usize;
                let x_mid = (0.5 * (x_lo + x_hi) - px as f32).clamp(0.0, 1.0);
                area[pidx] += signed_dy * (1.0 - x_mid);
                cover[pidx] += signed_dy;
            }
        } else if x_hi <= 0.0 {
            winding_left += dir * dy;
        } else {
            if x_lo < 0.0 {
                let frac_left = (x_hi.min(0.0) - x_lo) / dx;
                if frac_left > 0.0 {
                    winding_left += dir * dy * frac_left;
                }
            }
            let px_lo = (x_lo.floor() as i32).max(0);
            let px_hi = (x_hi.ceil() as i32).min(w_i);
            for px in px_lo..px_hi {
                let ix0 = (px as f32).max(x_lo);
                let ix1 = ((px + 1) as f32).min(x_hi);
                let frac_dx = ix1 - ix0;
                if frac_dx <= 0.0 {
                    continue;
                }
                let sub_dy = dir * dy * (frac_dx / dx);
                let pidx = px as usize;
                let x_mid = (0.5 * (ix0 + ix1) - px as f32).clamp(0.0, 1.0);
                area[pidx] += sub_dy * (1.0 - x_mid);
                cover[pidx] += sub_dy;
            }
        }
    }

    winding_left
}

#[inline]
fn blend_channel_pdf(cb: f32, cs: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        BlendMode::HardLight => {
            if cs <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        BlendMode::Overlay => {
            if cb <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        BlendMode::ColorDodge => {
            if cb == 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
        BlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
    }
}

fn blend_coverage_mode(dst: &mut [u32], cov: &[u8], color: u32, mode: BlendMode) {
    match mode {
        BlendMode::Normal => blend_coverage_src_over(dst, cov, color),
        BlendMode::Multiply => simd_asm::blend_multiply_coverage(dst, cov, color),
        _ => {
            let [sr, sg, sb, sa] = color.to_le_bytes();
            let cs_r = f32::from(sr) / 255.0;
            let cs_g = f32::from(sg) / 255.0;
            let cs_b = f32::from(sb) / 255.0;
            for (px, &c) in dst.iter_mut().zip(cov) {
                if c == 0 || sa == 0 {
                    continue;
                }
                let a = div255_u16(u16::from(sa) * u16::from(c));
                let inv_a = 255 - a;
                let [dr, dg, db, da] = px.to_le_bytes();
                let br =
                    (blend_channel_pdf(f32::from(dr) / 255.0, cs_r, mode) * 255.0 + 0.5) as u16;
                let bg =
                    (blend_channel_pdf(f32::from(dg) / 255.0, cs_g, mode) * 255.0 + 0.5) as u16;
                let bb =
                    (blend_channel_pdf(f32::from(db) / 255.0, cs_b, mode) * 255.0 + 0.5) as u16;
                let r = div255_u16(br * a + u16::from(dr) * inv_a) as u8;
                let g = div255_u16(bg * a + u16::from(dg) * inv_a) as u8;
                let b = div255_u16(bb * a + u16::from(db) * inv_a) as u8;
                let oa = div255_u16(255 * a + u16::from(da) * inv_a) as u8;
                *px = rgba8(r, g, b, oa);
            }
        }
    }
}

fn push_circle_poly(cx: f32, cy: f32, radius: f32, out_edges: &mut Vec<[f32; 4]>) {
    if !radius.is_finite() || radius <= 0.0 {
        return;
    }
    let segs = ((radius * 2.0).ceil() as usize).clamp(16, 48);
    let step = core::f32::consts::TAU / segs as f32;
    let mut px = cx + radius;
    let mut py = cy;
    for i in 1..=segs {
        let ang = i as f32 * step;
        let nx = cx + radius * ang.cos();
        let ny = cy + radius * ang.sin();
        out_edges.push([px, py, nx, ny]);
        px = nx;
        py = ny;
    }
}

fn push_arc_wedge(
    cx: f32,
    cy: f32,
    radius: f32,
    a0: f32,
    a1: f32,
    ccw: bool,
    out_edges: &mut Vec<[f32; 4]>,
) {
    let mut delta = a1 - a0;
    if ccw {
        while delta < 0.0 {
            delta += core::f32::consts::TAU;
        }
    } else {
        while delta > 0.0 {
            delta -= core::f32::consts::TAU;
        }
    }
    let steps = ((delta.abs() * radius * 0.5).ceil() as usize).clamp(4, 24);
    let d_ang = delta / steps as f32;
    let mut px = cx + radius * a0.cos();
    let mut py = cy + radius * a0.sin();
    out_edges.push([cx, cy, px, py]);
    for i in 1..=steps {
        let a = a0 + d_ang * i as f32;
        let nx = cx + radius * a.cos();
        let ny = cy + radius * a.sin();
        out_edges.push([px, py, nx, ny]);
        px = nx;
        py = ny;
    }
    out_edges.push([px, py, cx, cy]);
}

#[allow(clippy::too_many_arguments)]
fn expand_stroke_join(
    x: f32,
    y: f32,
    n0x: f32,
    n0y: f32,
    n1x: f32,
    n1y: f32,
    half_w: f32,
    line_join: u8,
    miter_limit: f32,
    out_edges: &mut Vec<[f32; 4]>,
) {
    let cross = n0x * n1y - n0y * n1x;
    if cross.abs() <= 1e-6 * half_w * half_w {
        return;
    }
    let (p0x, p0y, p1x, p1y, ccw) = if cross > 0.0 {
        (x - n0x, y - n0y, x - n1x, y - n1y, true)
    } else {
        (x + n0x, y + n0y, x + n1x, y + n1y, false)
    };
    match line_join {
        1 => {
            let a0 = (p0y - y).atan2(p0x - x);
            let a1 = (p1y - y).atan2(p1x - x);
            push_arc_wedge(x, y, half_w, a0, a1, ccw, out_edges);
        }
        0 => {
            // ISO 32000-1 §8.4.3.5: miter_len / line_width = 1 / sin(theta/2).
            let dot = ((n0x * n1x + n0y * n1y) / (half_w * half_w)).clamp(-1.0, 1.0);
            let sin_half = ((1.0 + dot) * 0.5).max(0.0).sqrt();
            let miter_ratio = if sin_half > 1e-7 {
                1.0 / sin_half
            } else {
                f32::INFINITY
            };
            if miter_ratio <= miter_limit && miter_ratio.is_finite() {
                let d0x = n0y;
                let d0y = -n0x;
                let d1x = n1y;
                let d1y = -n1x;
                let denom = d0x * d1y - d0y * d1x;
                if denom.abs() > 1e-9 {
                    let rx = p1x - p0x;
                    let ry = p1y - p0y;
                    let t = (rx * d1y - ry * d1x) / denom;
                    let mx = p0x + d0x * t;
                    let my = p0y + d0y * t;
                    if mx.is_finite() && my.is_finite() {
                        out_edges.push([x, y, p0x, p0y]);
                        out_edges.push([p0x, p0y, mx, my]);
                        out_edges.push([mx, my, p1x, p1y]);
                        out_edges.push([p1x, p1y, x, y]);
                        return;
                    }
                }
            }
            // Fallback to bevel join.
            out_edges.push([x, y, p0x, p0y]);
            out_edges.push([p0x, p0y, p1x, p1y]);
            out_edges.push([p1x, p1y, x, y]);
        }
        _ => {
            // Bevel join.
            out_edges.push([x, y, p0x, p0y]);
            out_edges.push([p0x, p0y, p1x, p1y]);
            out_edges.push([p1x, p1y, x, y]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_stroke_subpaths(
    segs: &[[f32; 4]],
    subpaths: &[(usize, usize, bool)],
    half_w: f32,
    line_cap: u8,
    line_join: u8,
    miter_limit: f32,
    out_edges: &mut Vec<[f32; 4]>,
) {
    out_edges.clear();
    let tile_f = TILE_SIZE as f32;
    let pad = half_w * miter_limit.clamp(1.0, 200.0) + 2.0;

    for &(s_start, s_end, closed) in subpaths {
        if out_edges.len() >= 64_000 {
            break;
        }
        if s_start >= s_end || s_end > segs.len() {
            continue;
        }
        let sp = &segs[s_start..s_end];

        // Zero-length subpath (`m h S` or degenerate `m l S`).
        let mut all_zero = true;
        for &[x0, y0, x1, y1] in sp {
            let dx = x1 - x0;
            let dy = y1 - y0;
            if dx * dx + dy * dy > 1e-10 {
                all_zero = false;
                break;
            }
        }
        if all_zero {
            if line_cap == 1 {
                let [cx, cy, _, _] = sp[0];
                if cx + half_w >= 0.0
                    && cx - half_w <= tile_f
                    && cy + half_w >= 0.0
                    && cy - half_w <= tile_f
                {
                    push_circle_poly(cx, cy, half_w, out_edges);
                }
            }
            continue;
        }

        let mut prev_norm: Option<(f32, f32, f32, f32)> = None;
        let mut first_norm: Option<(f32, f32, f32, f32)> = None;

        for &[x0, y0, x1, y1] in sp {
            if out_edges.len() >= 64_000 {
                break;
            }
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len_sq = dx * dx + dy * dy;
            if !len_sq.is_finite() || len_sq <= 1e-10 {
                continue;
            }
            let inv_len = 1.0 / len_sq.sqrt();
            let ux = dx * inv_len;
            let uy = dy * inv_len;
            let nx = -uy * half_w;
            let ny = ux * half_w;

            // Per-segment tile-bbox cull (prevents hangs on giant off-screen paths).
            let smin_x = x0.min(x1) - pad;
            let smax_x = x0.max(x1) + pad;
            let smin_y = y0.min(y1) - pad;
            let smax_y = y0.max(y1) + pad;
            if smax_x >= 0.0 && smin_x <= tile_f && smax_y >= 0.0 && smin_y <= tile_f {
                let (ax, ay, bx, by) = if prev_norm.is_none() && !closed && line_cap == 2 {
                    (x0 - ux * half_w, y0 - uy * half_w, x1, y1)
                } else {
                    (x0, y0, x1, y1)
                };
                out_edges.push([ax + nx, ay + ny, bx + nx, by + ny]);
                out_edges.push([bx + nx, by + ny, bx - nx, by - ny]);
                out_edges.push([bx - nx, by - ny, ax - nx, ay - ny]);
                out_edges.push([ax - nx, ay - ny, ax + nx, ay + ny]);

                if let Some((pnx, pny, px, py)) = prev_norm
                    && (px - x0).abs() <= 1e-3
                    && (py - y0).abs() <= 1e-3
                {
                    expand_stroke_join(
                        x0,
                        y0,
                        pnx,
                        pny,
                        nx,
                        ny,
                        half_w,
                        line_join,
                        miter_limit,
                        out_edges,
                    );
                }
            }

            if first_norm.is_none() {
                first_norm = Some((nx, ny, x0, y0));
                if !closed && line_cap == 1 {
                    let a0 = ny.atan2(nx);
                    push_arc_wedge(
                        x0,
                        y0,
                        half_w,
                        a0,
                        a0 + core::f32::consts::PI,
                        true,
                        out_edges,
                    );
                }
            }
            prev_norm = Some((nx, ny, x1, y1));
        }

        if let (Some((fnx, fny, fx, fy)), Some((lnx, lny, lx, ly))) = (first_norm, prev_norm) {
            if closed {
                if (lx - fx).abs() <= 1e-3 && (ly - fy).abs() <= 1e-3 {
                    expand_stroke_join(
                        fx,
                        fy,
                        lnx,
                        lny,
                        fnx,
                        fny,
                        half_w,
                        line_join,
                        miter_limit,
                        out_edges,
                    );
                }
            } else if line_cap == 2 {
                let ux = lny / half_w;
                let uy = -lnx / half_w;
                let ex = lx + ux * half_w;
                let ey = ly + uy * half_w;
                out_edges.push([lx + lnx, ly + lny, ex + lnx, ey + lny]);
                out_edges.push([ex + lnx, ey + lny, ex - lnx, ey - lny]);
                out_edges.push([ex - lnx, ey - lny, lx - lnx, ly - lny]);
                out_edges.push([lx - lnx, ly - lny, lx + lnx, ly + lny]);
            } else if line_cap == 1 {
                let a0 = (-lny).atan2(-lnx);
                push_arc_wedge(
                    lx,
                    ly,
                    half_w,
                    a0,
                    a0 + core::f32::consts::PI,
                    true,
                    out_edges,
                );
            }
        }
    }
}

/// Applies PDF dashing to `segs`, returning an alpha multiplier for sub-pixel periods.
#[allow(clippy::too_many_arguments)]
fn apply_dash_pattern(
    segs: &[[f32; 4]],
    subpaths: &[(usize, usize, bool)],
    dash_values: &[f32],
    dash_phase: f32,
    zoom: f32,
    pat: &mut Vec<f32>,
    out_segs: &mut Vec<[f32; 4]>,
    out_subpaths: &mut Vec<(usize, usize, bool)>,
) -> f32 {
    const MAX_DASH_SEGS: usize = 100_000;
    let n = dash_values.len();
    if n == 0 {
        return 1.0;
    }
    pat.clear();
    pat.extend(dash_values.iter().map(|&v| (v * zoom).max(0.0)));
    let mut period = 0.0f32;
    let mut on_sum = 0.0f32;
    let pat_len = if n.is_multiple_of(2) { n } else { n * 2 };
    for i in 0..pat_len {
        let len = pat[i % n];
        period += len;
        if i.is_multiple_of(2) {
            on_sum += len;
        }
    }
    if !period.is_finite() || period <= 1e-9 {
        return 1.0;
    }
    if period < 0.75 {
        return (on_sum / period).clamp(0.0, 1.0);
    }

    out_segs.clear();
    out_subpaths.clear();
    let phase = (dash_phase * zoom).rem_euclid(period);

    for &(s_start, s_end, _closed) in subpaths {
        let mut pat_idx = 0usize;
        let mut remaining = pat[0];
        let mut draw_on = true;
        let mut skip = phase;
        while skip > remaining && remaining >= 0.0 {
            skip -= remaining;
            pat_idx = (pat_idx + 1) % pat_len;
            draw_on = pat_idx.is_multiple_of(2);
            remaining = pat[pat_idx % n];
        }
        remaining -= skip;

        for &[x0, y0, x1, y1] in &segs[s_start..s_end] {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let seg_len = (dx * dx + dy * dy).sqrt();
            if seg_len <= 1e-6 || !seg_len.is_finite() {
                continue;
            }
            let inv = 1.0 / seg_len;
            let mut traveled = 0.0f32;
            while traveled < seg_len && out_segs.len() < MAX_DASH_SEGS {
                let take = remaining.min(seg_len - traveled);
                if take > 1e-6 && draw_on {
                    let t0 = traveled * inv;
                    let t1 = (traveled + take) * inv;
                    let start_idx = out_segs.len();
                    out_segs.push([x0 + dx * t0, y0 + dy * t0, x0 + dx * t1, y0 + dy * t1]);
                    out_subpaths.push((start_idx, start_idx + 1, false));
                }
                traveled += take;
                remaining -= take;
                if remaining <= 1e-6 {
                    pat_idx = (pat_idx + 1) % pat_len;
                    draw_on = pat_idx.is_multiple_of(2);
                    remaining = pat[pat_idx % n].max(0.0);
                }
            }
        }
    }
    1.0
}

#[inline(never)]
fn rasterize_edges_to_mask(edges: &[[f32; 4]], fill_rule: FillRule, scratch: &mut RasterScratch) {
    scratch.clip_tmp.fill(0);
    if edges.is_empty() {
        return;
    }
    let tile_f = TILE_SIZE as f32;
    let tile_i = TILE_SIZE as i32;
    scratch.active.clear();
    let mut min_y = tile_i;
    let mut max_y = 0i32;

    for e in edges {
        let mut x0 = e[0];
        let mut y0 = e[1];
        let mut x1 = e[2];
        let mut y1 = e[3];
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            continue;
        }
        if (y1 - y0).abs() <= 1e-6 {
            continue;
        }
        let dir = if y1 > y0 {
            1.0f32
        } else {
            core::mem::swap(&mut x0, &mut x1);
            core::mem::swap(&mut y0, &mut y1);
            -1.0f32
        };
        if y1 <= 0.0 || y0 >= tile_f {
            continue;
        }
        let inv_slope = (x1 - x0) / (y1 - y0);
        if !inv_slope.is_finite() {
            continue;
        }
        min_y = min_y.min((y0.floor() as i32).clamp(0, tile_i));
        max_y = max_y.max((y1.ceil() as i32).clamp(0, tile_i));
        scratch.active.push([x0, y0, y1, inv_slope, dir]);
    }

    if scratch.active.is_empty() || min_y >= max_y {
        return;
    }

    for ry in min_y..max_y {
        let winding_left = accumulate_scanline_edges(
            &scratch.active,
            ry,
            tile_i,
            &mut scratch.area,
            &mut scratch.cover,
        );
        let mut acc = winding_left;
        let row_start = (ry as usize) * TILE_SIZE;
        let dst_row = &mut scratch.clip_tmp[row_start..row_start + TILE_SIZE];
        for x in 0..TILE_SIZE {
            let winding = acc + scratch.area[x];
            acc += scratch.cover[x];
            let cov = match fill_rule {
                FillRule::NonZero => winding.abs().min(1.0),
                FillRule::EvenOdd => {
                    let w = winding.abs();
                    let m = w - 2.0 * (w * 0.5).floor();
                    if m > 1.0 { 2.0 - m } else { m }.clamp(0.0, 1.0)
                }
            };
            dst_row[x] = (cov * 255.0 + 0.5) as u8;
        }
    }
}

fn flatten_clip_node_edges(
    verbs: &[u8],
    coords: &[f32],
    view: TileView,
    out_edges: &mut Vec<[f32; 4]>,
) {
    out_edges.clear();
    let mut c_idx = 0usize;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut has = false;
    let mut closed = false;
    let mut tmp = RasterScratch::new();
    for &verb in verbs {
        match verb {
            VERB_MOVE => {
                let Some(&[px, py]) = coords.get(c_idx..c_idx + 2) else {
                    break;
                };
                c_idx += 2;
                if has && !closed {
                    out_edges.push([cx, cy, sx, sy]);
                }
                let tx = view.map_x(px);
                let ty = view.map_y(py);
                if tx.is_finite() && ty.is_finite() {
                    sx = tx;
                    sy = ty;
                    cx = tx;
                    cy = ty;
                    has = true;
                    closed = false;
                } else {
                    has = false;
                }
            }
            VERB_LINE => {
                let Some(&[px, py]) = coords.get(c_idx..c_idx + 2) else {
                    break;
                };
                c_idx += 2;
                let tx = view.map_x(px);
                let ty = view.map_y(py);
                if has && tx.is_finite() && ty.is_finite() {
                    out_edges.push([cx, cy, tx, ty]);
                    cx = tx;
                    cy = ty;
                    closed = false;
                }
            }
            VERB_CUBIC => {
                let Some(&[p1x, p1y, p2x, p2y, p3x, p3y]) = coords.get(c_idx..c_idx + 6) else {
                    break;
                };
                c_idx += 6;
                if has {
                    tmp.fill_edges.clear();
                    flatten_cubic_path(
                        &mut tmp,
                        true,
                        false,
                        [cx, cy],
                        [view.map_x(p1x), view.map_y(p1y)],
                        [view.map_x(p2x), view.map_y(p2y)],
                        [view.map_x(p3x), view.map_y(p3y)],
                        0,
                    );
                    out_edges.extend_from_slice(&tmp.fill_edges);
                    let tx = view.map_x(p3x);
                    let ty = view.map_y(p3y);
                    if tx.is_finite() && ty.is_finite() {
                        cx = tx;
                        cy = ty;
                        closed = false;
                    }
                }
            }
            VERB_CLOSE => {
                if has {
                    out_edges.push([cx, cy, sx, sy]);
                    cx = sx;
                    cy = sy;
                    closed = true;
                }
            }
            _ => break,
        }
    }
    if has && !closed {
        out_edges.push([cx, cy, sx, sy]);
    }
}

fn rasterize_rect_to_mask(rx0: f32, ry0: f32, rx1: f32, ry1: f32, out: &mut [u8; TILE_PIXELS]) {
    out.fill(0);
    let tile_f = TILE_SIZE as f32;
    let x0 = rx0.max(0.0);
    let y0 = ry0.max(0.0);
    let x1 = rx1.min(tile_f);
    let y1 = ry1.min(tile_f);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let x_start = x0.floor() as usize;
    let x_end = (x1.ceil() as usize).min(TILE_SIZE);
    let y_start = y0.floor() as usize;
    let y_end = (y1.ceil() as usize).min(TILE_SIZE);
    let ix0 = (x0.ceil() as usize).clamp(x_start, x_end);
    let ix1 = (x1.floor() as usize).clamp(ix0, x_end);

    for py in y_start..y_end {
        let cov_y = (((py + 1) as f32).min(y1) - (py as f32).max(y0)).clamp(0.0, 1.0);
        if cov_y <= 0.0 {
            continue;
        }
        let row_base = py * TILE_SIZE;
        let full_q = (cov_y * 255.0 + 0.5) as u8;
        if ix0 >= ix1 {
            for px in x_start..x_end {
                let cov_x = (((px + 1) as f32).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                out[row_base + px] = (cov_x * cov_y * 255.0 + 0.5) as u8;
            }
        } else {
            if x_start < ix0 {
                let cov_x =
                    (((x_start + 1) as f32).min(x1) - (x_start as f32).max(x0)).clamp(0.0, 1.0);
                out[row_base + x_start] = (cov_x * cov_y * 255.0 + 0.5) as u8;
            }
            out[row_base + ix0..row_base + ix1].fill(full_q);
            if x_end > ix1 {
                let px = x_end - 1;
                let cov_x = (((px + 1) as f32).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                out[row_base + px] = (cov_x * cov_y * 255.0 + 0.5) as u8;
            }
        }
    }
}

fn ensure_clip_mask(
    dl: &DisplayList,
    clip_id: u32,
    view: TileView,
    scratch: &mut RasterScratch,
) -> bool {
    if clip_id == 0 {
        return false;
    }
    if scratch.cached_clip_id == clip_id {
        return scratch.cached_clip_active;
    }
    scratch.clip_chain.clear();
    let mut cur = clip_id;
    let mut steps = 0usize;
    while cur != 0 && steps < 256 {
        let Some(node) = dl.clips.nodes.get((cur - 1) as usize) else {
            break;
        };
        scratch.clip_chain.push(cur);
        cur = node.parent_clip_id;
        steps += 1;
    }
    if scratch.clip_chain.is_empty() {
        scratch.cached_clip_id = clip_id;
        scratch.cached_clip_active = false;
        return false;
    }
    let tile_f = TILE_SIZE as f32;
    let mut initialized = false;
    let chain = core::mem::take(&mut scratch.clip_chain);
    let mut clip_edges = core::mem::take(&mut scratch.clip_edges);
    for &nid in chain.iter().rev() {
        let Some(node) = dl.clips.nodes.get((nid - 1) as usize) else {
            continue;
        };
        if node.is_rect {
            let x_a = view.map_x(node.rect[0]);
            let x_b = view.map_x(node.rect[2]);
            let y_a = view.map_y(node.rect[1]);
            let y_b = view.map_y(node.rect[3]);
            let rx0 = x_a.min(x_b);
            let rx1 = x_a.max(x_b);
            let ry0 = y_a.min(y_b);
            let ry1 = y_a.max(y_b);
            if rx0 <= 0.0 && ry0 <= 0.0 && rx1 >= tile_f && ry1 >= tile_f {
                continue;
            }
            if rx1 <= 0.0 || ry1 <= 0.0 || rx0 >= tile_f || ry0 >= tile_f {
                scratch.clip_mask.fill(0);
                initialized = true;
                break;
            }
            if !initialized {
                rasterize_rect_to_mask(rx0, ry0, rx1, ry1, &mut scratch.clip_mask);
                initialized = true;
            } else {
                rasterize_rect_to_mask(rx0, ry0, rx1, ry1, &mut scratch.clip_tmp);
                simd_asm::apply_clip_mask(&mut scratch.clip_mask[..], &scratch.clip_tmp[..]);
            }
        } else {
            let vs = node.verb_start as usize;
            let Some(ve) = vs.checked_add(node.verb_count as usize) else {
                continue;
            };
            let Some(verbs) = dl.clips.verbs.get(vs..ve) else {
                continue;
            };
            let Some(coords) = dl.clips.coords.as_slice().get(node.coord_start as usize..) else {
                continue;
            };
            flatten_clip_node_edges(verbs, coords, view, &mut clip_edges);
            rasterize_edges_to_mask(&clip_edges, node.fill_rule, scratch);
            if !initialized {
                scratch.clip_mask.copy_from_slice(&scratch.clip_tmp[..]);
                initialized = true;
            } else {
                simd_asm::apply_clip_mask(&mut scratch.clip_mask[..], &scratch.clip_tmp[..]);
            }
        }
        if !scratch.clip_mask.iter().any(|&v| v != 0) {
            break;
        }
    }
    scratch.clip_edges = clip_edges;
    scratch.clip_chain = chain;
    scratch.cached_clip_id = clip_id;
    scratch.cached_clip_active = initialized;
    initialized
}

#[inline(never)]
fn rasterize_edges_to_tile(
    edges: &[[f32; 4]],
    fill_rule: FillRule,
    color: u32,
    blend_mode: BlendMode,
    use_clip: bool,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    if edges.is_empty() || (color >> 24) == 0 {
        return;
    }

    let tile_f = TILE_SIZE as f32;
    let tile_i = TILE_SIZE as i32;
    scratch.active.clear();
    let mut min_y = tile_i;
    let mut max_y = 0i32;

    for e in edges {
        let mut x0 = e[0];
        let mut y0 = e[1];
        let mut x1 = e[2];
        let mut y1 = e[3];
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            continue;
        }
        if (y1 - y0).abs() <= 1e-6 {
            continue;
        }
        let dir = if y1 > y0 {
            1.0f32
        } else {
            core::mem::swap(&mut x0, &mut x1);
            core::mem::swap(&mut y0, &mut y1);
            -1.0f32
        };
        if y1 <= 0.0 || y0 >= tile_f {
            continue;
        }
        let inv_slope = (x1 - x0) / (y1 - y0);
        if !inv_slope.is_finite() {
            continue;
        }
        min_y = min_y.min((y0.floor() as i32).clamp(0, tile_i));
        max_y = max_y.max((y1.ceil() as i32).clamp(0, tile_i));
        scratch.active.push([x0, y0, y1, inv_slope, dir]);
    }

    if scratch.active.is_empty() || min_y >= max_y {
        return;
    }
    let sorted = scratch.active.len() > 256;
    if sorted {
        scratch
            .active
            .sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
    }

    for ry in min_y..max_y {
        let winding_left = accumulate_scanline_edges_inner(
            &scratch.active,
            ry,
            TILE_SIZE as i32,
            sorted,
            &mut scratch.area,
            &mut scratch.cover,
        );

        let mut acc = winding_left;
        let mut nz_lo = TILE_SIZE;
        let mut nz_hi = 0usize;
        for x in 0..TILE_SIZE {
            let winding = acc + scratch.area[x];
            acc += scratch.cover[x];
            let cov = match fill_rule {
                FillRule::NonZero => winding.abs().min(1.0),
                FillRule::EvenOdd => {
                    let w = winding.abs();
                    let m = w - 2.0 * (w * 0.5).floor();
                    if m > 1.0 { 2.0 - m } else { m }.clamp(0.0, 1.0)
                }
            };
            let q = (cov * 255.0 + 0.5) as u8;
            scratch.cov_row[x] = q;
            if q != 0 {
                if x < nz_lo {
                    nz_lo = x;
                }
                nz_hi = x + 1;
            }
        }

        if nz_lo < nz_hi {
            let row_start = (ry as usize) * TILE_SIZE;
            if use_clip {
                simd_asm::apply_clip_mask(
                    &mut scratch.cov_row[nz_lo..nz_hi],
                    &scratch.clip_mask[row_start + nz_lo..row_start + nz_hi],
                );
            }
            blend_coverage_mode(
                &mut tile_out[row_start + nz_lo..row_start + nz_hi],
                &scratch.cov_row[nz_lo..nz_hi],
                color,
                blend_mode,
            );
        }
    }
}

fn fill_axis_aligned_rect(
    rx0: f32,
    ry0: f32,
    rx1: f32,
    ry1: f32,
    color: u32,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let tile_f = TILE_SIZE as f32;
    let x0 = rx0.max(0.0);
    let y0 = ry0.max(0.0);
    let x1 = rx1.min(tile_f);
    let y1 = ry1.min(tile_f);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let c = color.to_le_bytes();
    let (sr, sg, sb, ca) = (
        u16::from(c[0]),
        u16::from(c[1]),
        u16::from(c[2]),
        u16::from(c[3]),
    );
    if ca == 0 {
        return;
    }

    let y_start = y0.floor() as usize;
    let y_end = (y1.ceil() as usize).min(TILE_SIZE);
    let x_start = x0.floor() as usize;
    let x_end = (x1.ceil() as usize).min(TILE_SIZE);
    let ix0 = x0.ceil() as usize;
    let ix1 = (x1.floor() as usize).min(TILE_SIZE);

    for py in y_start..y_end {
        let cov_y = (((py + 1) as f32).min(y1) - (py as f32).max(y0)).clamp(0.0, 1.0);
        if cov_y <= 0.0 {
            continue;
        }
        let row_base = py * TILE_SIZE;
        let full_row = cov_y >= 1.0 - 1e-5;

        if !full_row || ix0 >= ix1 {
            for px in x_start..x_end {
                let cov_x = (((px + 1) as f32).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                let q = (cov_x * cov_y * 255.0 + 0.5) as u16;
                if q > 0 {
                    let eff_a = div255_u16(ca * q);
                    let dst = &mut tile_out[row_base + px];
                    *dst = blend_pixel_u16(sr, sg, sb, eff_a, *dst);
                }
            }
        } else {
            if x_start < ix0 {
                let cov_x =
                    (((x_start + 1) as f32).min(x1) - (x_start as f32).max(x0)).clamp(0.0, 1.0);
                let q = (cov_x * 255.0 + 0.5) as u16;
                if q > 0 {
                    let eff_a = div255_u16(ca * q);
                    let dst = &mut tile_out[row_base + x_start];
                    *dst = blend_pixel_u16(sr, sg, sb, eff_a, *dst);
                }
            }
            if ca == 255 {
                tile_out[row_base + ix0..row_base + ix1].fill(color);
            } else {
                for dst in &mut tile_out[row_base + ix0..row_base + ix1] {
                    *dst = blend_pixel_u16(sr, sg, sb, ca, *dst);
                }
            }
            if x_end > ix1 {
                let px = x_end - 1;
                let cov_x = (((px + 1) as f32).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                let q = (cov_x * 255.0 + 0.5) as u16;
                if q > 0 {
                    let eff_a = div255_u16(ca * q);
                    let dst = &mut tile_out[row_base + px];
                    *dst = blend_pixel_u16(sr, sg, sb, eff_a, *dst);
                }
            }
        }
    }
}

fn path_bbox_outside_tile(verbs: &[u8], coords: &[f32], view: TileView, pad: f32) -> bool {
    let mut c_idx = 0usize;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for &verb in verbs {
        let step = match verb {
            VERB_MOVE | VERB_LINE => 2,
            VERB_CUBIC => 6,
            VERB_CLOSE => 0,
            _ => return false,
        };
        let Some(slice) = coords.get(c_idx..c_idx + step) else {
            return false;
        };
        let (pairs, _) = slice.as_chunks::<2>();
        for &[px, py] in pairs {
            let tx = view.map_x(px);
            let ty = view.map_y(py);
            if !tx.is_finite() || !ty.is_finite() {
                return false;
            }
            min_x = min_x.min(tx);
            min_y = min_y.min(ty);
            max_x = max_x.max(tx);
            max_y = max_y.max(ty);
        }
        c_idx += step;
    }

    if min_x > max_x {
        return true;
    }
    let tile_f = TILE_SIZE as f32;
    max_x <= -pad || min_x >= tile_f + pad || max_y <= -pad || min_y >= tile_f + pad
}

fn render_path_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    pixel_budget: &mut usize,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    const MAX_TILE_PIXEL_WORK: usize = 48_000_000;
    let Some(styles) = dl.paths.styles.get(start..end) else {
        return;
    };
    let coords = dl.paths.coords.as_slice();
    let tile_f = TILE_SIZE as f32;

    for (offset, style) in styles.iter().enumerate() {
        if *pixel_budget >= MAX_TILE_PIXEL_WORK {
            return;
        }
        let path_idx = start + offset;
        let blend_mode = dl.paths.blend_mode(path_idx);
        let dash = dl.paths.dash(path_idx);
        let dash_slice = dl.paths.dash_slice(path_idx);
        let v_start = style.verb_start as usize;
        let Some(v_end) = v_start.checked_add(style.verb_count as usize) else {
            continue;
        };
        let Some(verbs) = dl.paths.verbs.get(v_start..v_end) else {
            continue;
        };

        let needs_fill = matches!(style.paint_mode, PaintMode::Fill | PaintMode::FillStroke);
        let needs_stroke = matches!(style.paint_mode, PaintMode::Stroke | PaintMode::FillStroke);
        let raw_half = style.line_width * view.zoom * 0.5;
        let half_w = if raw_half.is_finite() {
            raw_half.max(0.5)
        } else {
            0.5
        };
        let c_start = style.coord_start as usize;
        let pad = if needs_stroke {
            half_w * style.miter_limit.clamp(1.0, 200.0) + 2.0
        } else {
            0.0
        };
        // Fast O(1) SoA bbox cull before touching verbs/coords.
        if let Some(bb) = dl.paths.bbox(path_idx) {
            let bx0 = view.map_x(bb[0]);
            let bx1 = view.map_x(bb[2]);
            let by0 = view.map_y(bb[1]);
            let by1 = view.map_y(bb[3]);
            if bx0.is_finite() && bx1.is_finite() && by0.is_finite() && by1.is_finite() {
                let min_x = bx0.min(bx1);
                let max_x = bx0.max(bx1);
                let min_y = by0.min(by1);
                let max_y = by0.max(by1);
                if max_x <= -pad || min_x >= tile_f + pad || max_y <= -pad || min_y >= tile_f + pad
                {
                    continue;
                }
            }
        } else if let Some(p_coords) = coords.get(c_start..)
            && path_bbox_outside_tile(verbs, p_coords, view, pad)
        {
            continue;
        }

        // Fast path for unclipped Normal axis-aligned filled rectangles.
        if needs_fill
            && !needs_stroke
            && style.clip_id == 0
            && blend_mode == BlendMode::Normal
            && verbs == [VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
            && let Some(&[x0, y0, x1, y1, x2, y2, x3, y3]) = coords.get(c_start..c_start + 8)
        {
            let tx0 = view.map_x(x0);
            let ty0 = view.map_y(y0);
            let tx1 = view.map_x(x1);
            let ty1 = view.map_y(y1);
            let tx2 = view.map_x(x2);
            let ty2 = view.map_y(y2);
            let tx3 = view.map_x(x3);
            let ty3 = view.map_y(y3);
            if tx0.is_finite()
                && ty0.is_finite()
                && tx1.is_finite()
                && ty1.is_finite()
                && tx2.is_finite()
                && ty2.is_finite()
                && tx3.is_finite()
                && ty3.is_finite()
            {
                let horiz_first = (ty0 - ty1).abs() <= 1e-4
                    && (tx1 - tx2).abs() <= 1e-4
                    && (ty2 - ty3).abs() <= 1e-4
                    && (tx3 - tx0).abs() <= 1e-4;
                let vert_first = (tx0 - tx1).abs() <= 1e-4
                    && (ty1 - ty2).abs() <= 1e-4
                    && (tx2 - tx3).abs() <= 1e-4
                    && (ty3 - ty0).abs() <= 1e-4;
                if horiz_first || vert_first {
                    let rx0 = tx0.min(tx2);
                    let ry0 = ty0.min(ty2);
                    let rx1 = tx0.max(tx2);
                    let ry1 = ty0.max(ty2);
                    let cw = (rx1.min(tile_f) - rx0.max(0.0)).max(0.0) as usize;
                    let ch = (ry1.min(tile_f) - ry0.max(0.0)).max(0.0) as usize;
                    *pixel_budget = pixel_budget.saturating_add(cw * ch);
                    fill_axis_aligned_rect(rx0, ry0, rx1, ry1, style.fill_color, tile_out);
                    continue;
                }
            }
        }

        scratch.fill_edges.clear();
        scratch.stroke_segs.clear();
        scratch.stroke_dots.clear();
        scratch.subpaths.clear();

        let mut c_idx = c_start;
        let mut start_x = 0.0f32;
        let mut start_y = 0.0f32;
        let mut cur_x = 0.0f32;
        let mut cur_y = 0.0f32;
        let mut has_contour = false;
        let mut contour_closed = false;
        let mut had_degen_op = false;
        let mut sp_start = 0usize;

        for &verb in verbs {
            match verb {
                VERB_MOVE => {
                    let Some(&[px, py]) = coords.get(c_idx..c_idx + 2) else {
                        break;
                    };
                    c_idx += 2;
                    if has_contour {
                        if !contour_closed && needs_fill {
                            push_segment(scratch, true, false, [cur_x, cur_y], [start_x, start_y]);
                        }
                        if needs_stroke {
                            if scratch.stroke_segs.len() > sp_start {
                                scratch.subpaths.push((
                                    sp_start,
                                    scratch.stroke_segs.len(),
                                    contour_closed,
                                ));
                            } else if had_degen_op {
                                scratch.stroke_dots.push([start_x, start_y]);
                            }
                        }
                    }
                    let tx = view.map_x(px);
                    let ty = view.map_y(py);
                    sp_start = scratch.stroke_segs.len();
                    had_degen_op = false;
                    if tx.is_finite() && ty.is_finite() {
                        start_x = tx;
                        start_y = ty;
                        cur_x = tx;
                        cur_y = ty;
                        has_contour = true;
                        contour_closed = false;
                    } else {
                        has_contour = false;
                    }
                }
                VERB_LINE => {
                    let Some(&[px, py]) = coords.get(c_idx..c_idx + 2) else {
                        break;
                    };
                    c_idx += 2;
                    let tx = view.map_x(px);
                    let ty = view.map_y(py);
                    if has_contour {
                        if (tx - cur_x).abs() <= 1e-4 && (ty - cur_y).abs() <= 1e-4 {
                            had_degen_op = true;
                        }
                        push_segment(scratch, needs_fill, needs_stroke, [cur_x, cur_y], [tx, ty]);
                        if tx.is_finite() && ty.is_finite() {
                            cur_x = tx;
                            cur_y = ty;
                        }
                        contour_closed = false;
                    } else if tx.is_finite() && ty.is_finite() {
                        start_x = tx;
                        start_y = ty;
                        cur_x = tx;
                        cur_y = ty;
                        sp_start = scratch.stroke_segs.len();
                        had_degen_op = false;
                        has_contour = true;
                        contour_closed = false;
                    }
                }
                VERB_CUBIC => {
                    let Some(&[p1x, p1y, p2x, p2y, p3x, p3y]) = coords.get(c_idx..c_idx + 6) else {
                        break;
                    };
                    c_idx += 6;
                    let c1x = view.map_x(p1x);
                    let c1y = view.map_y(p1y);
                    let c2x = view.map_x(p2x);
                    let c2y = view.map_y(p2y);
                    let tx = view.map_x(p3x);
                    let ty = view.map_y(p3y);
                    if has_contour {
                        flatten_cubic_path(
                            scratch,
                            needs_fill,
                            needs_stroke,
                            [cur_x, cur_y],
                            [c1x, c1y],
                            [c2x, c2y],
                            [tx, ty],
                            0,
                        );
                        if tx.is_finite() && ty.is_finite() {
                            cur_x = tx;
                            cur_y = ty;
                        }
                        contour_closed = false;
                    }
                }
                VERB_CLOSE => {
                    if has_contour {
                        push_segment(
                            scratch,
                            needs_fill,
                            needs_stroke,
                            [cur_x, cur_y],
                            [start_x, start_y],
                        );
                        if needs_stroke {
                            if scratch.stroke_segs.len() > sp_start {
                                scratch
                                    .subpaths
                                    .push((sp_start, scratch.stroke_segs.len(), true));
                            } else {
                                scratch.stroke_dots.push([start_x, start_y]);
                            }
                            sp_start = scratch.stroke_segs.len();
                            had_degen_op = false;
                        }
                        cur_x = start_x;
                        cur_y = start_y;
                        contour_closed = true;
                    }
                }
                _ => break,
            }
        }

        if has_contour {
            if !contour_closed && needs_fill {
                push_segment(scratch, true, false, [cur_x, cur_y], [start_x, start_y]);
            }
            if needs_stroke {
                if scratch.stroke_segs.len() > sp_start {
                    scratch
                        .subpaths
                        .push((sp_start, scratch.stroke_segs.len(), contour_closed));
                } else if had_degen_op {
                    scratch.stroke_dots.push([start_x, start_y]);
                }
            }
        }

        let use_clip = ensure_clip_mask(dl, style.clip_id, view, scratch);

        if needs_fill && !scratch.fill_edges.is_empty() {
            let edges = core::mem::take(&mut scratch.fill_edges);
            let est_area = edge_bbox_area_clamped(&edges);
            *pixel_budget = pixel_budget.saturating_add(est_area);
            rasterize_edges_to_tile(
                &edges,
                style.fill_rule,
                style.fill_color,
                blend_mode,
                use_clip,
                scratch,
                tile_out,
            );
            scratch.fill_edges = edges;
        }

        if needs_stroke
            && (!scratch.stroke_segs.is_empty()
                || (!scratch.stroke_dots.is_empty() && style.line_cap == 1))
        {
            let segs = core::mem::take(&mut scratch.stroke_segs);
            let subpaths = core::mem::take(&mut scratch.subpaths);
            let dots = core::mem::take(&mut scratch.stroke_dots);
            let mut stroke_color = style.stroke_color;
            let mut dashed = false;
            let mut dash_segs = core::mem::take(&mut scratch.dash_segs);
            let mut dash_sps = core::mem::take(&mut scratch.dash_sps);
            let mut dash_pat = core::mem::take(&mut scratch.dash_pat);
            if !dash_slice.is_empty() && !segs.is_empty() {
                let duty = apply_dash_pattern(
                    &segs,
                    &subpaths,
                    dash_slice,
                    dash.phase,
                    view.zoom,
                    &mut dash_pat,
                    &mut dash_segs,
                    &mut dash_sps,
                );
                if duty < 1.0 {
                    let [r, g, b, a] = stroke_color.to_le_bytes();
                    let na = (f32::from(a) * duty + 0.5) as u8;
                    stroke_color = rgba8(r, g, b, na);
                } else {
                    dashed = true;
                }
            }
            let mut edges = core::mem::take(&mut scratch.stroke_edges);
            if dashed {
                expand_stroke_subpaths(
                    &dash_segs,
                    &dash_sps,
                    half_w,
                    style.line_cap,
                    style.line_join,
                    style.miter_limit,
                    &mut edges,
                );
            } else {
                expand_stroke_subpaths(
                    &segs,
                    &subpaths,
                    half_w,
                    style.line_cap,
                    style.line_join,
                    style.miter_limit,
                    &mut edges,
                );
            }
            if style.line_cap == 1 && !dots.is_empty() {
                for &[cx, cy] in &dots {
                    if cx + half_w >= 0.0
                        && cx - half_w <= tile_f
                        && cy + half_w >= 0.0
                        && cy - half_w <= tile_f
                    {
                        push_circle_poly(cx, cy, half_w, &mut edges);
                    }
                }
            }
            if !edges.is_empty() {
                let est_area = edge_bbox_area_clamped(&edges);
                *pixel_budget = pixel_budget.saturating_add(est_area);
                rasterize_edges_to_tile(
                    &edges,
                    FillRule::NonZero,
                    stroke_color,
                    blend_mode,
                    use_clip,
                    scratch,
                    tile_out,
                );
            }
            scratch.dash_pat = dash_pat;
            scratch.dash_sps = dash_sps;
            scratch.dash_segs = dash_segs;
            scratch.stroke_dots = dots;
            scratch.stroke_segs = segs;
            scratch.subpaths = subpaths;
            scratch.stroke_edges = edges;
        }
    }
}

#[inline]
fn edge_bbox_area_clamped(edges: &[[f32; 4]]) -> usize {
    let tile_f = TILE_SIZE as f32;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x0, y0, x1, y1] in edges {
        min_x = min_x.min(x0).min(x1);
        min_y = min_y.min(y0).min(y1);
        max_x = max_x.max(x0).max(x1);
        max_y = max_y.max(y0).max(y1);
    }
    let w = (max_x.min(tile_f) - min_x.max(0.0)).max(0.0) as usize;
    let h = (max_y.min(tile_f) - min_y.max(0.0)).max(0.0) as usize;
    w.saturating_mul(h)
}

fn render_glyph_batch(
    dl: &DisplayList,
    range: core::ops::Range<usize>,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let tile_i = TILE_SIZE as i32;
    let total = dl.glyphs.len();
    let start = range.start;
    let end = range.end.min(total);
    if start >= end {
        return;
    }

    for i in start..end {
        let color = dl.glyphs.color[i];
        if (color >> 24) == 0 {
            continue;
        }
        let scale = dl.glyphs.scale[i];
        let tx = view.map_x(dl.glyphs.x[i]);
        let ty = view.map_y(dl.glyphs.y[i]);
        if !tx.is_finite() || !ty.is_finite() || !scale.is_finite() || scale <= 0.0 {
            continue;
        }
        let scale_px = scale * view.zoom;
        let margin = scale_px.clamp(16.0, 256.0) * 2.0;
        let tile_f = TILE_SIZE as f32;
        if tx < -margin || tx > tile_f + margin || ty < -margin || ty > tile_f + margin {
            continue;
        }
        let quantized_size = GlyphKey::quantize_size(scale_px);
        if quantized_size == 0 {
            continue;
        }
        let key = GlyphKey {
            font_id: dl.glyphs.font_id[i],
            glyph_id: dl.glyphs.glyph_id[i],
            quantized_size,
        };
        let Some(g) = atlas.get_or_rasterize(key, registry) else {
            continue;
        };

        // Reject glyphs far outside the tile before converting float coordinates to `i32`.
        if tx < -512.0 || tx > (tile_i + 512) as f32 || ty < -512.0 || ty > (tile_i + 512) as f32 {
            continue;
        }
        let gx0 = (tx.round() as i32).saturating_add(i32::from(g.bearing_x));
        let gy0 = (ty.round() as i32).saturating_sub(i32::from(g.bearing_y));
        let gw = i32::from(g.width);
        let gh = i32::from(g.height);

        let x_start = gx0.max(0);
        let x_end = gx0.saturating_add(gw).min(tile_i);
        let y_start = gy0.max(0);
        let y_end = gy0.saturating_add(gh).min(tile_i);
        if x_start >= x_end || y_start >= y_end {
            continue;
        }

        let clip_id = dl.glyphs.clip_id.get(i).copied().unwrap_or(0);
        let use_clip = ensure_clip_mask(dl, clip_id, view, scratch);
        let src_x0 = (x_start - gx0) as usize;
        let src_x1 = (x_end - gx0) as usize;
        let dst_x0 = x_start as usize;
        let dst_x1 = x_end as usize;
        let span_len = dst_x1 - dst_x0;

        for row_y in y_start..y_end {
            let g_row = (row_y - gy0) as usize;
            let src_row = atlas.alpha_row(g, g_row);
            if src_row.len() < src_x1 {
                continue;
            }
            let row_base = (row_y as usize) * TILE_SIZE;
            if use_clip {
                scratch.clip_cov_row[..span_len].copy_from_slice(&src_row[src_x0..src_x1]);
                simd_asm::apply_clip_mask(
                    &mut scratch.clip_cov_row[..span_len],
                    &scratch.clip_mask[row_base + dst_x0..row_base + dst_x1],
                );
                blend_coverage_src_over(
                    &mut tile_out[row_base + dst_x0..row_base + dst_x1],
                    &scratch.clip_cov_row[..span_len],
                    color,
                );
            } else {
                blend_coverage_src_over(
                    &mut tile_out[row_base + dst_x0..row_base + dst_x1],
                    &src_row[src_x0..src_x1],
                    color,
                );
            }
        }
    }
}

fn render_shading_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let Some(draws) = dl
        .shadings
        .draws
        .get(start..end.min(dl.shadings.draws.len()))
    else {
        return;
    };
    let tile_i = TILE_SIZE as i32;

    for draw in draws {
        if draw.alpha == 0 {
            continue;
        }
        let (mut ix0, mut iy0, mut ix1, mut iy1) = (0i32, 0i32, tile_i, tile_i);
        if let Some(bb) = draw.bbox {
            let bx0 = view.map_x(bb[0]).min(view.map_x(bb[2]));
            let bx1 = view.map_x(bb[0]).max(view.map_x(bb[2]));
            let by0 = view.map_y(bb[1]).min(view.map_y(bb[3]));
            let by1 = view.map_y(bb[1]).max(view.map_y(bb[3]));
            ix0 = (bx0.floor() as i32).max(0);
            ix1 = (bx1.ceil() as i32).min(tile_i);
            iy0 = (by0.floor() as i32).max(0);
            iy1 = (by1.ceil() as i32).min(tile_i);
            if ix0 >= ix1 || iy0 >= iy1 {
                continue;
            }
        }

        let use_clip = ensure_clip_mask(dl, draw.clip_id, view, scratch);

        match draw.kind {
            ShadingKind::FunctionBased {
                inv_matrix,
                domain,
                func_idx,
                ..
            } => {
                let Some(entry) = dl.shading_funcs.get(func_idx as usize) else {
                    continue;
                };
                if entry.funcs.is_empty() {
                    continue;
                }
                let inv_zoom = 1.0 / view.zoom;
                let tx_off = (view.tile_x as f32) * (TILE_SIZE as f32);
                let ty_off = (view.tile_y as f32) * (TILE_SIZE as f32);
                let mut comp_buf = [0.0f32; 16];
                let mut ps_budget: usize = 4_000_000;
                'rows: for py in iy0..iy1 {
                    let uy =
                        view.page_height - (py as f32 + 0.5 + ty_off) * inv_zoom + view.media_y0;
                    let row_base = (py as usize) * TILE_SIZE;
                    for px in ix0..ix1 {
                        if ps_budget == 0 {
                            break 'rows;
                        }
                        let dst_i = row_base + px as usize;
                        let mask_a = if use_clip {
                            u16::from(scratch.clip_mask[dst_i])
                        } else {
                            255u16
                        };
                        let eff_a = div255_u16(u16::from(draw.alpha) * mask_a);
                        if eff_a == 0 {
                            continue;
                        }
                        let ux = (px as f32 + 0.5 + tx_off) * inv_zoom + view.media_x0;
                        let (u, v) = inv_matrix.transform_point(ux, uy);
                        if u < domain[0] || u > domain[1] || v < domain[2] || v > domain[3] {
                            continue;
                        }
                        let mut ncomp = 0usize;
                        if entry.funcs.len() == 1 {
                            ncomp = entry.funcs[0].eval_budgeted(
                                &[u, v],
                                &mut comp_buf,
                                &mut ps_budget,
                            );
                        } else {
                            for f in &entry.funcs {
                                if ncomp >= comp_buf.len() || ps_budget == 0 {
                                    break;
                                }
                                let mut tmp = [0.0f32; 4];
                                let got = f.eval_budgeted(&[u, v], &mut tmp, &mut ps_budget);
                                if got > 0 {
                                    comp_buf[ncomp] = tmp[0];
                                    ncomp += 1;
                                }
                            }
                        }
                        let Some([r, g, b]) = entry.cs.eval_to_rgb(&comp_buf[..ncomp]) else {
                            continue;
                        };
                        if draw.blend_mode == BlendMode::Normal {
                            tile_out[dst_i] = blend_pixel_u16(
                                u16::from(r),
                                u16::from(g),
                                u16::from(b),
                                eff_a,
                                tile_out[dst_i],
                            );
                        } else {
                            let mut dst1 = [tile_out[dst_i]];
                            blend_coverage_mode(
                                &mut dst1,
                                &[eff_a as u8],
                                rgba8(r, g, b, 255),
                                draw.blend_mode,
                            );
                            tile_out[dst_i] = dst1[0];
                        }
                    }
                }
            }
            ShadingKind::Axial {
                x0,
                y0,
                x1,
                y1,
                extend0,
                extend1,
                ..
            } => {
                let Some(lut) = dl.shadings.luts.get(draw.lut_idx as usize) else {
                    continue;
                };
                let tx0 = view.map_x(x0);
                let ty0 = view.map_y(y0);
                let tx1 = view.map_x(x1);
                let ty1 = view.map_y(y1);
                let dx = tx1 - tx0;
                let dy = ty1 - ty0;
                let len_sq = dx * dx + dy * dy;
                if !len_sq.is_finite() || len_sq <= 1e-8 {
                    continue;
                }
                let inv_len_sq = 1.0 / len_sq;
                let dt = dx * inv_len_sq;

                for py in iy0..iy1 {
                    let y = py as f32 + 0.5;
                    let base_y = (y - ty0) * dy * inv_len_sq;
                    let t_start = ((ix0 as f32 + 0.5) - tx0) * dt + base_y;
                    let mut xs = ix0;
                    let mut xe = ix1;
                    if !extend0 || !extend1 {
                        if dt.abs() <= 1e-8 {
                            if (!extend0 && t_start < 0.0) || (!extend1 && t_start > 1.0) {
                                continue;
                            }
                        } else {
                            let mut lo = f32::NEG_INFINITY;
                            let mut hi = f32::INFINITY;
                            let x_at_0 = tx0 - base_y / dt;
                            let x_at_1 = x_at_0 + 1.0 / dt;
                            if dt > 0.0 {
                                if !extend0 {
                                    lo = x_at_0;
                                }
                                if !extend1 {
                                    hi = x_at_1;
                                }
                            } else {
                                if !extend1 {
                                    lo = x_at_1;
                                }
                                if !extend0 {
                                    hi = x_at_0;
                                }
                            }
                            xs = xs.max(lo.floor() as i32);
                            xe = xe.min(hi.ceil() as i32);
                            if xs >= xe {
                                continue;
                            }
                        }
                    }

                    let span_len = (xe - xs) as usize;
                    let t_xs = ((xs as f32 + 0.5) - tx0) * dt + base_y;
                    simd_asm::eval_axial_shading_row(
                        &mut scratch.img_row[..span_len],
                        lut,
                        t_xs,
                        dt,
                    );

                    let row_base = (py as usize) * TILE_SIZE + (xs as usize);
                    for k in 0..span_len {
                        let px = scratch.img_row[k];
                        let [r, g, b, _] = px.to_le_bytes();
                        let mask_a = if use_clip {
                            u16::from(scratch.clip_mask[row_base + k])
                        } else {
                            255u16
                        };
                        let eff_a = div255_u16(u16::from(draw.alpha) * mask_a);
                        if eff_a == 0 {
                            continue;
                        }
                        if draw.blend_mode == BlendMode::Normal {
                            tile_out[row_base + k] = blend_pixel_u16(
                                u16::from(r),
                                u16::from(g),
                                u16::from(b),
                                eff_a,
                                tile_out[row_base + k],
                            );
                        } else {
                            let mut dst1 = [tile_out[row_base + k]];
                            blend_coverage_mode(
                                &mut dst1,
                                &[eff_a as u8],
                                rgba8(r, g, b, 255),
                                draw.blend_mode,
                            );
                            tile_out[row_base + k] = dst1[0];
                        }
                    }
                }
            }
            ShadingKind::Radial {
                x0,
                y0,
                r0,
                x1,
                y1,
                r1,
                extend0,
                extend1,
                ..
            } => {
                let Some(lut) = dl.shadings.luts.get(draw.lut_idx as usize) else {
                    continue;
                };
                let tx0 = view.map_x(x0);
                let ty0 = view.map_y(y0);
                let tx1 = view.map_x(x1);
                let ty1 = view.map_y(y1);
                let tr0 = r0 * view.zoom;
                let tr1 = r1 * view.zoom;
                let cdx = tx1 - tx0;
                let cdy = ty1 - ty0;
                let dr = tr1 - tr0;
                let a_q = cdx * cdx + cdy * cdy - dr * dr;
                let is_valid =
                    |s: f32| tr0 + s * dr >= 0.0 && (s >= 0.0 || extend0) && (s <= 1.0 || extend1);

                for py in iy0..iy1 {
                    let y = py as f32 + 0.5;
                    let py0 = y - ty0;
                    let row_base = (py as usize) * TILE_SIZE;
                    for px in ix0..ix1 {
                        let x = px as f32 + 0.5;
                        let px0 = x - tx0;
                        let b_q = -2.0 * (px0 * cdx + py0 * cdy + tr0 * dr);
                        let c_q = px0 * px0 + py0 * py0 - tr0 * tr0;

                        let s_opt = if a_q.abs() <= 1e-6 {
                            if b_q.abs() <= 1e-6 {
                                None
                            } else {
                                let s = -c_q / b_q;
                                if is_valid(s) { Some(s) } else { None }
                            }
                        } else {
                            let disc = b_q * b_q - 4.0 * a_q * c_q;
                            if disc < 0.0 {
                                None
                            } else {
                                let sq = disc.sqrt();
                                let inv_2a = 0.5 / a_q;
                                let s1 = (-b_q - sq) * inv_2a;
                                let s2 = (-b_q + sq) * inv_2a;
                                let hi = s1.max(s2);
                                let lo = s1.min(s2);
                                if is_valid(hi) {
                                    Some(hi)
                                } else if is_valid(lo) {
                                    Some(lo)
                                } else {
                                    None
                                }
                            }
                        };

                        let Some(s) = s_opt else {
                            continue;
                        };
                        let idx = (s.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
                        let [r, g, b, _] = lut[idx.min(255)].to_le_bytes();
                        let mask_a = if use_clip {
                            u16::from(scratch.clip_mask[row_base + px as usize])
                        } else {
                            255u16
                        };
                        let eff_a = div255_u16(u16::from(draw.alpha) * mask_a);
                        if eff_a == 0 {
                            continue;
                        }
                        let dst_i = row_base + px as usize;
                        if draw.blend_mode == BlendMode::Normal {
                            tile_out[dst_i] = blend_pixel_u16(
                                u16::from(r),
                                u16::from(g),
                                u16::from(b),
                                eff_a,
                                tile_out[dst_i],
                            );
                        } else {
                            let mut dst1 = [tile_out[dst_i]];
                            blend_coverage_mode(
                                &mut dst1,
                                &[eff_a as u8],
                                rgba8(r, g, b, 255),
                                draw.blend_mode,
                            );
                            tile_out[dst_i] = dst1[0];
                        }
                    }
                }
            }
        }
    }
}

#[inline(never)]
fn render_image_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let tile_i = TILE_SIZE as i32;
    let end = end.min(dl.images.len());
    if start >= end {
        return;
    }

    for i in start..end {
        let src_ref = dl.images.src_refs[i];
        let Some(img) = images.iter().find(|im| im.obj_num == src_ref.obj_num) else {
            continue;
        };
        if img.width == 0 || img.height == 0 {
            continue;
        }
        let w_usize = img.width as usize;
        let h_usize = img.height as usize;
        let Some(expected_pixels) = w_usize.checked_mul(h_usize) else {
            continue;
        };
        if img.pixels.len() < expected_pixels {
            continue;
        }

        let rect = dl.images.dst_rects[i];
        let x_a = view.map_x(rect[0]);
        let x_b = view.map_x(rect[2]);
        let y_a = view.map_y(rect[3]);
        let y_b = view.map_y(rect[1]);
        if !x_a.is_finite() || !x_b.is_finite() || !y_a.is_finite() || !y_b.is_finite() {
            continue;
        }

        let rx0 = x_a.min(x_b);
        let rx1 = x_a.max(x_b);
        let ry0 = y_a.min(y_b);
        let ry1 = y_a.max(y_b);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw <= 1e-6 || rh <= 1e-6 {
            continue;
        }

        let ix0 = (rx0.floor() as i32).max(0);
        let ix1 = (rx1.ceil() as i32).min(tile_i);
        let iy0 = (ry0.floor() as i32).max(0);
        let iy1 = (ry1.ceil() as i32).min(tile_i);
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }

        let clip_id = dl.images.clip_ids.get(i).copied().unwrap_or(0);
        let blend_mode = dl
            .images
            .blend_modes
            .get(i)
            .copied()
            .unwrap_or(BlendMode::Normal);
        let use_clip = ensure_clip_mask(dl, clip_id, view, scratch);

        let span_len = (ix1 - ix0) as usize;
        let w_f = img.width as f32;
        let h_f = img.height as f32;
        let inv_rw = 1.0 / rw;
        let inv_rh = 1.0 / rh;

        for py in iy0..iy1 {
            let v = ((py as f32 + 0.5 - ry0) * inv_rh).clamp(0.0, 1.0);
            let sy = ((v * h_f) as usize).min(h_usize - 1);
            let src_row_start = sy * w_usize;
            let dst_base = (py as usize) * TILE_SIZE + (ix0 as usize);

            if !use_clip && blend_mode == BlendMode::Normal {
                for (dx, px) in (ix0..ix1).enumerate() {
                    let u = ((px as f32 + 0.5 - rx0) * inv_rw).clamp(0.0, 1.0);
                    let sx = ((u * w_f) as usize).min(w_usize - 1);
                    scratch.img_row[dx] = img.pixels[src_row_start + sx];
                }
                blend_rgba_src_over(
                    &mut tile_out[dst_base..dst_base + span_len],
                    &scratch.img_row[..span_len],
                );
            } else if blend_mode == BlendMode::Normal {
                for (dx, px) in (ix0..ix1).enumerate() {
                    let u = ((px as f32 + 0.5 - rx0) * inv_rw).clamp(0.0, 1.0);
                    let sx = ((u * w_f) as usize).min(w_usize - 1);
                    let [r, g, b, a] = img.pixels[src_row_start + sx].to_le_bytes();
                    let m = u16::from(scratch.clip_mask[dst_base + dx]);
                    let eff_a = div255_u16(u16::from(a) * m) as u8;
                    scratch.img_row[dx] = rgba8(r, g, b, eff_a);
                }
                blend_rgba_src_over(
                    &mut tile_out[dst_base..dst_base + span_len],
                    &scratch.img_row[..span_len],
                );
            } else {
                for (dx, px) in (ix0..ix1).enumerate() {
                    let u = ((px as f32 + 0.5 - rx0) * inv_rw).clamp(0.0, 1.0);
                    let sx = ((u * w_f) as usize).min(w_usize - 1);
                    let [r, g, b, a] = img.pixels[src_row_start + sx].to_le_bytes();
                    let eff_a = if use_clip {
                        div255_u16(u16::from(a) * u16::from(scratch.clip_mask[dst_base + dx])) as u8
                    } else {
                        a
                    };
                    if eff_a == 0 {
                        continue;
                    }
                    let mut dst1 = [tile_out[dst_base + dx]];
                    blend_coverage_mode(&mut dst1, &[eff_a], rgba8(r, g, b, 255), blend_mode);
                    tile_out[dst_base + dx] = dst1[0];
                }
            }
        }
    }
}

/// Rasterizes `dl` within the `256x256` viewport `view` into `tile_out` (`RGBA8888`).
#[inline(never)]
pub fn render_tile(
    dl: &DisplayList,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let mut scratch = RasterScratch::new();
    render_tile_with_scratch(dl, view, registry, atlas, images, &mut scratch, tile_out);
}

/// Rasterizes `dl` into `tile_out` reusing caller-owned [`RasterScratch`] allocations.
#[inline(never)]
pub fn render_tile_with_scratch(
    dl: &DisplayList,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    tile_out.fill(COLOR_WHITE);
    scratch.cached_clip_id = 0;
    scratch.cached_clip_active = false;
    let mut pixel_budget = 0usize;

    if !view.zoom.is_finite()
        || view.zoom <= 0.0
        || !view.page_height.is_finite()
        || !view.media_x0.is_finite()
        || !view.media_y0.is_finite()
    {
        return;
    }

    for batch in &dl.batches {
        if batch.count == 0 {
            continue;
        }
        let start = batch.start as usize;
        let Some(end) = start.checked_add(batch.count as usize) else {
            continue;
        };
        match batch.kind {
            DrawKind::Path => {
                render_path_batch(dl, start, end, view, &mut pixel_budget, scratch, tile_out);
            }
            DrawKind::GlyphRun => {
                render_glyph_batch(dl, start..end, view, registry, atlas, scratch, tile_out);
            }
            DrawKind::Image => {
                render_image_batch(dl, start, end, view, images, scratch, tile_out);
            }
            DrawKind::Shading => {
                render_shading_batch(dl, start, end, view, scratch, tile_out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_list::{PathStyle, StreamSpan};
    use crate::font::FontFace;
    use crate::{Span, display_list::ImageColorSpace};

    fn lcg_next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn div255_mulhi_identity_exhaustive() {
        for a in 0u16..=255 {
            for b in 0u16..=255 {
                let x = a * b;
                let scalar = div255_u16(x);
                let t = u32::from(x) + 128;
                let mulhi = ((t * 257) >> 16) as u16;
                assert_eq!(scalar, mulhi, "mismatch for a={a}, b={b}, x={x}");
            }
        }
        assert_eq!(div255_u16(0), 0);
        assert_eq!(div255_u16(255 * 255), 255);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_blend_rgba_differential() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for len in 0..=65 {
            let mut dst_scalar = Vec::with_capacity(len);
            let mut src = Vec::with_capacity(len);
            for idx in 0..len {
                let d = match idx {
                    0 => rgba8(0, 0, 0, 0),
                    1 => rgba8(255, 255, 255, 255),
                    2 => rgba8(128, 64, 32, 255),
                    _ => lcg_next(&mut seed),
                };
                let s = match idx {
                    0 => rgba8(255, 255, 255, 255),
                    1 => rgba8(0, 0, 0, 0),
                    2 => rgba8(255, 0, 0, 128),
                    _ => lcg_next(&mut seed),
                };
                dst_scalar.push(d);
                src.push(s);
            }
            let mut dst_avx2 = dst_scalar.clone();
            blend_rgba_src_over_scalar(&mut dst_scalar, &src);
            // SAFETY: `is_x86_feature_detected!("avx2")` was checked above.
            unsafe {
                blend_rgba_src_over_avx2(&mut dst_avx2, &src);
            }
            assert_eq!(dst_avx2, dst_scalar, "blend_rgba mismatch at len={len}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_blend_coverage_differential() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
        let colors = [
            rgba8(255, 0, 0, 128),
            rgba8(0, 255, 128, 255),
            rgba8(17, 42, 99, 0),
            rgba8(255, 255, 255, 255),
        ];
        for &color in &colors {
            for len in 0..=65 {
                let mut dst_scalar = Vec::with_capacity(len);
                let mut cov = Vec::with_capacity(len);
                for idx in 0..len {
                    dst_scalar.push(lcg_next(&mut seed));
                    let c = match idx {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        _ => (lcg_next(&mut seed) & 0xFF) as u8,
                    };
                    cov.push(c);
                }
                let mut dst_avx2 = dst_scalar.clone();
                blend_coverage_src_over_scalar(&mut dst_scalar, &cov, color);
                // SAFETY: `is_x86_feature_detected!("avx2")` was checked above.
                unsafe {
                    blend_coverage_src_over_avx2(&mut dst_avx2, &cov, color);
                }
                assert_eq!(
                    dst_avx2, dst_scalar,
                    "blend_coverage mismatch at len={len}, color={color:#x}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_cmyk_differential() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        for len in 0..=65 {
            let mut cmyk = Vec::with_capacity(len * 4);
            for idx in 0..len {
                match idx {
                    0 => cmyk.extend_from_slice(&[0, 0, 0, 0]),
                    1 => cmyk.extend_from_slice(&[255, 255, 255, 255]),
                    2 => cmyk.extend_from_slice(&[0, 255, 255, 0]),
                    3 => cmyk.extend_from_slice(&[128, 64, 32, 128]),
                    _ => {
                        let v = lcg_next(&mut seed).to_le_bytes();
                        cmyk.extend_from_slice(&v);
                    }
                }
            }
            let mut out_scalar = vec![0u32; len];
            let mut out_avx2 = vec![0u32; len];
            cmyk_to_srgb_scalar(&cmyk, &mut out_scalar);
            // SAFETY: `is_x86_feature_detected!("avx2")` was checked above.
            unsafe {
                cmyk_to_srgb_avx2(&cmyk, &mut out_avx2);
            }
            assert_eq!(out_avx2, out_scalar, "cmyk mismatch at len={len}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_gray_differential() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0xFEDC_BA98_7654_3210u64;
        for len in 0..=65 {
            let mut gray = Vec::with_capacity(len);
            for idx in 0..len {
                let g = match idx {
                    0 => 0,
                    1 => 255,
                    2 => 127,
                    _ => (lcg_next(&mut seed) & 0xFF) as u8,
                };
                gray.push(g);
            }
            let mut out_scalar = vec![0u32; len];
            let mut out_avx2 = vec![0u32; len];
            gray_to_srgb_scalar(&gray, &mut out_scalar);
            // SAFETY: `is_x86_feature_detected!("avx2")` was checked above.
            unsafe {
                gray_to_srgb_avx2(&gray, &mut out_avx2);
            }
            assert_eq!(out_avx2, out_scalar, "gray mismatch at len={len}");
        }
    }

    #[test]
    fn tile_cache_cap_one_and_lru_eviction() {
        let mut c1 = TileCache::new(0);
        assert_eq!(c1.capacity(), 1);
        assert!(c1.is_empty());

        let k0 = TileKey {
            page: 0,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        let k1 = TileKey {
            page: 0,
            tile_x: 1,
            tile_y: 0,
            zoom_q: 100,
        };

        assert_eq!(c1.get_or_render(k0, |buf| buf.fill(11))[0], 11);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1.misses(), 1);
        assert_eq!(c1.get(k0).unwrap()[0], 11);
        assert_eq!(c1.hits(), 1);

        assert_eq!(c1.get_or_render(k1, |buf| buf.fill(22))[0], 22);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1.misses(), 2);
        assert!(c1.get(k0).is_none());
        assert_eq!(c1.get(k1).unwrap()[0], 22);
        assert_eq!(c1.hits(), 2);

        // 3-slot LRU promotion & tail eviction test
        let mut c3 = TileCache::new(3);
        let a = TileKey {
            page: 1,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        let b = TileKey {
            page: 1,
            tile_x: 1,
            tile_y: 0,
            zoom_q: 100,
        };
        let c = TileKey {
            page: 2,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        let d = TileKey {
            page: 2,
            tile_x: 1,
            tile_y: 0,
            zoom_q: 100,
        };

        c3.get_or_render(a, |buf| buf.fill(1));
        c3.get_or_render(b, |buf| buf.fill(2));
        c3.get_or_render(c, |buf| buf.fill(3));
        assert_eq!(c3.len(), 3);

        // Promote `a` (currently tail) -> MRU order becomes [a, c, b]
        assert_eq!(c3.get(a).unwrap()[0], 1);
        // Inserting `d` evicts `b` (now tail)
        c3.get_or_render(d, |buf| buf.fill(4));
        assert!(c3.get(b).is_none());
        assert_eq!(c3.get(a).unwrap()[0], 1);
        assert_eq!(c3.get(c).unwrap()[0], 3);
        assert_eq!(c3.get(d).unwrap()[0], 4);

        // Invalidate page 2 (evicts both `c` and `d`, leaving only `a`)
        c3.invalidate_page(2);
        assert_eq!(c3.len(), 1);
        assert!(c3.get(c).is_none());
        assert!(c3.get(d).is_none());
        assert_eq!(c3.get(a).unwrap()[0], 1);

        c3.clear();
        assert_eq!(c3.len(), 0);
        assert!(c3.is_empty());
        assert!(c3.get(a).is_none());
    }

    fn default_view() -> TileView {
        TileView {
            page_height: 256.0,
            media_x0: 0.0,
            media_y0: 0.0,
            zoom: 1.0,
            tile_x: 0,
            tile_y: 0,
        }
    }

    fn add_rect(dl: &mut DisplayList, x0: f32, y0: f32, x1: f32, y1: f32) {
        dl.paths.verbs.push(VERB_MOVE);
        dl.paths.coords.push(x0);
        dl.paths.coords.push(y0);
        dl.paths.verbs.push(VERB_LINE);
        dl.paths.coords.push(x1);
        dl.paths.coords.push(y0);
        dl.paths.verbs.push(VERB_LINE);
        dl.paths.coords.push(x1);
        dl.paths.coords.push(y1);
        dl.paths.verbs.push(VERB_LINE);
        dl.paths.coords.push(x0);
        dl.paths.coords.push(y1);
        dl.paths.verbs.push(VERB_CLOSE);
    }

    #[test]
    fn render_tile_filled_rect_and_diagonal_aa() {
        let mut dl = DisplayList::new();
        let red = rgba8(255, 0, 0, 255);
        let v_start = dl.paths.verbs.len() as u32;
        let c_start = dl.paths.coords.len() as u32;
        // PDF bottom-up rect [20, 156, 60, 236] -> top-down y in [20, 100]
        add_rect(&mut dl, 20.0, 156.0, 60.0, 236.0);
        dl.paths.styles.push(PathStyle {
            verb_start: v_start,
            verb_count: (dl.paths.verbs.len() as u32) - v_start,
            coord_start: c_start,
            fill_color: red,
            stroke_color: 0,
            line_width: 1.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Fill,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 0, 1);

        // Diagonal triangle covering top-right corner area with anti-aliased hypotenuse
        let blue = rgba8(0, 0, 255, 255);
        let v2_start = dl.paths.verbs.len() as u32;
        let c2_start = dl.paths.coords.len() as u32;
        dl.paths
            .verbs
            .extend_from_slice(&[VERB_MOVE, VERB_LINE, VERB_LINE, VERB_CLOSE]);
        dl.paths
            .coords
            .extend_from_slice(&[100.0, 200.0, 200.0, 200.0, 200.0, 100.0]);
        dl.paths.styles.push(PathStyle {
            verb_start: v2_start,
            verb_count: 4,
            coord_start: c2_start,
            fill_color: blue,
            stroke_color: 0,
            line_width: 1.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Fill,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 1, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 128);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        assert_eq!(tile[5 * TILE_SIZE + 5], COLOR_WHITE);
        assert_eq!(tile[50 * TILE_SIZE + 40], red);

        // Check hypotenuse pixels of triangle: (100, 56) -> (200, 156) has y - 56 == x - 100
        let edge_px = tile[100 * TILE_SIZE + 144];
        assert_ne!(edge_px, COLOR_WHITE);
        assert_ne!(edge_px, blue);
        let [er, eg, eb, ea] = edge_px.to_le_bytes();
        assert_eq!(ea, 255);
        assert!(er > 0 && er < 255);
        assert_eq!(er, eg);
        assert_eq!(eb, 255);
    }

    #[test]
    fn render_tile_nonzero_vs_evenodd_hole() {
        let mut dl_nz = DisplayList::new();
        let mut dl_eo = DisplayList::new();
        let black = rgba8(0, 0, 0, 255);

        for (dl, rule) in [
            (&mut dl_nz, FillRule::NonZero),
            (&mut dl_eo, FillRule::EvenOdd),
        ] {
            let v_start = dl.paths.verbs.len() as u32;
            let c_start = dl.paths.coords.len() as u32;
            // Same winding direction for outer [20..120] and inner [40..100]
            add_rect(dl, 20.0, 20.0, 120.0, 120.0);
            add_rect(dl, 40.0, 40.0, 100.0, 100.0);
            dl.paths.styles.push(PathStyle {
                verb_start: v_start,
                verb_count: (dl.paths.verbs.len() as u32) - v_start,
                coord_start: c_start,
                fill_color: black,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: rule,
                clip_id: 0,
            });
            dl.push_batch(DrawKind::Path, 0, 1);
        }

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 128);
        let mut tile_nz = [0u32; TILE_PIXELS];
        let mut tile_eo = [0u32; TILE_PIXELS];
        render_tile(&dl_nz, default_view(), &reg, &mut atlas, &[], &mut tile_nz);
        render_tile(&dl_eo, default_view(), &reg, &mut atlas, &[], &mut tile_eo);

        // PDF y=70 -> top-down y=186, x=70 is inside inner square
        assert_eq!(tile_nz[186 * TILE_SIZE + 70], black);
        assert_eq!(tile_eo[186 * TILE_SIZE + 70], COLOR_WHITE);
        // PDF y=30 -> top-down y=226, x=30 is in outer ring
        assert_eq!(tile_eo[226 * TILE_SIZE + 30], black);
    }

    #[test]
    fn render_tile_stroke_glyph_and_image() {
        let mut dl = DisplayList::new();
        let green = rgba8(0, 180, 0, 255);

        // 1. Stroked horizontal line at PDF y = 200 (top-down y = 56), x from 10 to 90
        dl.paths.verbs.extend_from_slice(&[VERB_MOVE, VERB_LINE]);
        dl.paths
            .coords
            .extend_from_slice(&[10.0, 200.0, 90.0, 200.0]);
        dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: 2,
            coord_start: 0,
            fill_color: 0,
            stroke_color: green,
            line_width: 4.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Stroke,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 0, 1);

        // 2. Glyph using BuiltinFallback font ('A' = 65) at PDF (20, 120) -> top-down baseline (20, 136)
        let mut reg = FontRegistry::new();
        let font_id = dl.intern_font(b"Helvetica", None);
        reg.register(font_id, FontFace::BuiltinFallback, None);
        let text_color = rgba8(0, 0, 0, 255);
        dl.glyphs
            .push(20.0, 120.0, b'A' as u32, font_id, text_color, 32.0);
        dl.push_batch(DrawKind::GlyphRun, 0, 1);

        // 3. 2x2 Image blit at PDF [150, 50, 170, 70] -> top-down x=[150,170), y=[186,206)
        let img_pixels = [
            rgba8(255, 0, 0, 255),
            rgba8(0, 255, 0, 255),
            rgba8(0, 0, 255, 255),
            rgba8(255, 255, 0, 255),
        ];
        let decoded = DecodedImage {
            obj_num: 42,
            width: 2,
            height: 2,
            pixels: &img_pixels,
        };
        dl.images.push(
            [150.0, 50.0, 170.0, 70.0],
            StreamSpan {
                obj_num: 42,
                span: Span::new(0, 0),
                width: 2,
                height: 2,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        dl.push_batch(DrawKind::Image, 0, 1);

        let mut atlas = GlyphAtlas::new(256, 256);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[decoded], &mut tile);

        // Stroke pixel on line center
        assert_eq!(tile[56 * TILE_SIZE + 50], green);
        assert_eq!(tile[50 * TILE_SIZE + 50], COLOR_WHITE);

        // Glyph rendered non-white pixels around (20..45, 104..140)
        let mut glyph_ink = 0usize;
        for y in 104..140 {
            for x in 18..50 {
                if tile[y * TILE_SIZE + x] != COLOR_WHITE {
                    glyph_ink += 1;
                }
            }
        }
        assert!(glyph_ink > 0, "expected glyph pixels to be composited");

        // Image quadrants
        assert_eq!(tile[190 * TILE_SIZE + 154], img_pixels[0]);
        assert_eq!(tile[190 * TILE_SIZE + 165], img_pixels[1]);
        assert_eq!(tile[200 * TILE_SIZE + 154], img_pixels[2]);
        assert_eq!(tile[200 * TILE_SIZE + 165], img_pixels[3]);
    }

    #[test]
    fn tile_cache_invalidate_head_middle_tail_and_cap_two() {
        let mut c2 = TileCache::new(2);
        let k1 = TileKey {
            page: 1,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        let k2 = TileKey {
            page: 2,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        let k3 = TileKey {
            page: 3,
            tile_x: 0,
            tile_y: 0,
            zoom_q: 100,
        };
        c2.get_or_render(k1, |b| b.fill(1));
        c2.get_or_render(k2, |b| b.fill(2));
        // Promote k1 (tail -> head), then insert k3 -> evicts k2
        assert_eq!(c2.get(k1).unwrap()[0], 1);
        c2.get_or_render(k3, |b| b.fill(3));
        assert!(c2.get(k2).is_none());
        assert_eq!(c2.get(k1).unwrap()[0], 1);
        assert_eq!(c2.get(k3).unwrap()[0], 3);

        // Invalidate head, middle, and tail on 3-slot cache
        let mut c3 = TileCache::new(3);
        c3.get_or_render(k1, |b| b.fill(1));
        c3.get_or_render(k2, |b| b.fill(2));
        c3.get_or_render(k3, |b| b.fill(3));
        // Order: head=k3, mid=k2, tail=k1
        c3.invalidate_page(2); // remove middle
        assert_eq!(c3.len(), 2);
        c3.invalidate_page(3); // remove head
        assert_eq!(c3.len(), 1);
        c3.invalidate_page(1); // remove tail (last)
        assert_eq!(c3.len(), 0);
        assert!(c3.is_empty());
    }

    #[test]
    fn render_tile_cubic_fill_stroke_and_zoom_offset() {
        let mut dl = DisplayList::new();
        let fill = rgba8(200, 220, 255, 255);
        let stroke = rgba8(20, 40, 80, 255);

        // Closed cubic shape in PDF [150..200] x [50..100], viewed at zoom=2.0, tile=(1, 1)
        // With page_height=256:
        // x_tile = px * 2 - 256 -> [44..144]
        // y_tile = (256 - py) * 2 - 256 -> [56..156]
        dl.paths
            .verbs
            .extend_from_slice(&[VERB_MOVE, VERB_CUBIC, VERB_LINE, VERB_LINE, VERB_CLOSE]);
        dl.paths.coords.extend_from_slice(&[
            150.0, 100.0, // move to top-left (44, 56)
            166.0, 100.0, 184.0, 100.0, 200.0, 100.0, // cubic top edge to (144, 56)
            200.0, 50.0, // right edge to (144, 156)
            150.0, 50.0, // bottom edge to (44, 156)
        ]);
        dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: 5,
            coord_start: 0,
            fill_color: fill,
            stroke_color: stroke,
            line_width: 2.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::FillStroke,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 0, 1);

        let view = TileView {
            page_height: 256.0,
            media_x0: 0.0,
            media_y0: 0.0,
            zoom: 2.0,
            tile_x: 1,
            tile_y: 1,
        };
        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 128);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, view, &reg, &mut atlas, &[], &mut tile);

        assert_eq!(tile[100 * TILE_SIZE + 94], fill);
        assert_eq!(tile[56 * TILE_SIZE + 94], stroke);
        assert_eq!(tile[10 * TILE_SIZE + 10], COLOR_WHITE);

        // Smoke-check runtime dispatch wrappers match expected output
        let mut d = [COLOR_WHITE; 4];
        let s = [rgba8(255, 0, 0, 128); 4];
        blend_rgba_src_over(&mut d, &s);
        assert_eq!(d[0], rgba8(255, 127, 127, 255));

        let mut gray_out = [0u32; 2];
        gray_to_srgb(&[10, 200], &mut gray_out);
        assert_eq!(
            gray_out,
            [rgba8(10, 10, 10, 255), rgba8(200, 200, 200, 255)]
        );

        let mut cmyk_out = [0u32; 1];
        cmyk_to_srgb(&[0, 255, 255, 0], &mut cmyk_out);
        assert_eq!(cmyk_out[0], rgba8(255, 0, 0, 255));
    }

    #[test]
    fn axis_aligned_rect_fast_path_matches_general_rasterizer() {
        let cases = [
            (10.0f32, 20.0f32, 60.0f32, 70.0f32, rgba8(30, 120, 220, 255)),
            (10.25, 20.75, 59.5, 69.25, rgba8(200, 40, 80, 180)),
            (5.1, 5.2, 5.7, 5.8, rgba8(0, 200, 100, 255)),
            (-10.0, 250.25, 20.5, 270.0, rgba8(255, 160, 0, 200)),
        ];
        for (x0, y0, x1, y1, color) in cases {
            let mut fast = [COLOR_WHITE; TILE_PIXELS];
            fill_axis_aligned_rect(x0, y0, x1, y1, color, &mut fast);

            let edges = [
                [x0, y0, x1, y0],
                [x1, y0, x1, y1],
                [x1, y1, x0, y1],
                [x0, y1, x0, y0],
            ];
            let mut general = [COLOR_WHITE; TILE_PIXELS];
            let mut scratch = RasterScratch::new();
            rasterize_edges_to_tile(
                &edges,
                FillRule::NonZero,
                color,
                BlendMode::Normal,
                false,
                &mut scratch,
                &mut general,
            );

            for i in 0..TILE_PIXELS {
                let a = fast[i].to_le_bytes();
                let b = general[i].to_le_bytes();
                for ch in 0..4 {
                    assert!(
                        a[ch].abs_diff(b[ch]) <= 1,
                        "mismatch rect=({x0},{y0},{x1},{y1}) color={color:#x} px={i} ch={ch}: fast={} general={}",
                        a[ch],
                        b[ch]
                    );
                }
            }
        }
    }
}
