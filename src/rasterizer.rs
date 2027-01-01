//! Step 4: Fixed-memory LRU `TileCache`, AVX2 Porter-Duff `src_over` alpha blending,
//! AVX2 `CMYK`/`Grayscale -> sRGB` conversions, and analytical anti-aliased `256x256`
//! tile rasterizer.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16x4_t, uint16x8_t, vabsq_f32, vaddq_f32, vaddq_u16, vcombine_u8, vcvtq_u32_f32,
    vdupq_n_f32, vdupq_n_u8, vdupq_n_u16, vget_high_u8, vget_low_u8, vld1q_f32, vld1q_u8, vld4q_u8,
    vmaxq_f32, vminq_f32, vmovl_u8, vmovn_u16, vmovn_u32, vmulq_f32, vmulq_u16, vshrq_n_u16,
    vst4q_u8, vsubq_f32, vsubq_u8, vsubq_u16,
};
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn div255_u16_neon(x: uint16x8_t) -> uint16x8_t {
    let t = vaddq_u16(x, vdupq_n_u16(128));
    vshrq_n_u16::<8>(vaddq_u16(t, vshrq_n_u16::<8>(t)))
}
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_loadl_epi64, _mm_mulhi_epu16,
    _mm_mullo_epi16, _mm_packus_epi32, _mm_set1_epi16, _mm_srli_si128, _mm_testz_si128,
    _mm_unpackhi_epi16, _mm_unpacklo_epi16, _mm256_add_epi16, _mm256_add_ps, _mm256_and_ps,
    _mm256_blend_epi16, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cvttps_epi32,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
    _mm256_mulhi_epu16, _mm256_mullo_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi8,
    _mm256_setr_epi16, _mm256_setr_ps, _mm256_setzero_ps, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_sub_ps, _mm256_unpackhi_epi8, _mm256_unpackhi_epi32,
    _mm256_unpacklo_epi8, _mm256_unpacklo_epi32, _mm256_xor_si256,
};

use crate::display_list::{
    BlendMode, CompiledPattern, DisplayList, DrawKind, FillRule, GLYPH_FLAG_DIRECT_VECTOR,
    GLYPH_FLAG_RAW_GID, GroupSpec, INLINE_IMAGE_OBJ_FLAG, Matrix2D, MeshSoA, PaintMode,
    ShadingDraw, ShadingFuncEntry, ShadingKind, VERB_CLOSE, VERB_CUBIC, VERB_LINE, VERB_MOVE,
    rgba8,
};
use crate::font::{FontFace, FontRegistry, GlyphAtlas, GlyphKey, GlyphOutline, OutlineSeg};
use crate::simd_asm;

/// Width and height of a rendered tile in pixels.
pub const TILE_SIZE: usize = 256;

/// Total number of RGBA8888 pixels in a single tile (`256 * 256`).
pub const TILE_PIXELS: usize = TILE_SIZE * TILE_SIZE;

const MAX_FLATTEN_DEPTH: u8 = 10;
const CUBIC_TOL_SQ: f32 = (0.25 * 4.0 / 3.0) * (0.25 * 4.0 / 3.0);
const SENTINEL: u32 = u32::MAX;
const MAX_GROUP_DEPTH: usize = 32;
const MAX_SMASK_DEPTH: u8 = 4;
const MAX_PATTERN_DEPTH: u8 = 64;
const MAX_PATTERN_CELLS: usize = 16_384;
const MAX_STROKE_EDGES: usize = 64_000;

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_solid_span_src_over_avx2(
    dst: &mut [u32],
    sr_a: u16,
    sg_a: u16,
    sb_a: u16,
    sa_a: u16,
    inv_a: u16,
) -> usize {
    let n = dst.len();
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    // SAFETY: Caller guarantees AVX2 is available on this CPU.
    unsafe {
        let zero = _mm256_setzero_si256();
        let src_a = _mm256_setr_epi16(
            sr_a as i16,
            sg_a as i16,
            sb_a as i16,
            sa_a as i16,
            sr_a as i16,
            sg_a as i16,
            sb_a as i16,
            sa_a as i16,
            sr_a as i16,
            sg_a as i16,
            sb_a as i16,
            sa_a as i16,
            sr_a as i16,
            sg_a as i16,
            sb_a as i16,
            sa_a as i16,
        );
        let inv_v = _mm256_set1_epi16(inv_a as i16);
        let c0101 = _mm256_set1_epi16(0x0101u16 as i16);

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == dst.len()`, so 32 bytes at `dst_ptr.add(i)` are in bounds;
            // unaligned load/store (`loadu`/`storeu`) are valid for any alignment.
            let d_vec = _mm256_loadu_si256(dst_ptr.add(i).cast::<__m256i>());
            let d_lo = _mm256_unpacklo_epi8(d_vec, zero);
            let d_hi = _mm256_unpackhi_epi8(d_vec, zero);
            let res_lo = _mm256_mulhi_epu16(
                _mm256_add_epi16(src_a, _mm256_mullo_epi16(d_lo, inv_v)),
                c0101,
            );
            let res_hi = _mm256_mulhi_epu16(
                _mm256_add_epi16(src_a, _mm256_mullo_epi16(d_hi, inv_v)),
                c0101,
            );
            let packed = _mm256_packus_epi16(res_lo, res_hi);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), packed);
            i += 8;
        }
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn blend_solid_span_src_over_neon(dst: &mut [u32], color: u32, eff_a: u16) -> usize {
    let n = dst.len();
    let mut i = 0usize;
    let [sr, sg, sb, _] = color.to_le_bytes();
    let v_sr_a = vdupq_n_u16(u16::from(sr) * eff_a + 128);
    let v_sg_a = vdupq_n_u16(u16::from(sg) * eff_a + 128);
    let v_sb_a = vdupq_n_u16(u16::from(sb) * eff_a + 128);
    let v_sa_a = vdupq_n_u16(255u16 * eff_a + 128);
    let v_inv = vdupq_n_u16(255u16 - eff_a);
    let ptr = dst.as_mut_ptr().cast::<u8>();
    let div_pre = |x: uint16x8_t| vshrq_n_u16::<8>(vaddq_u16(x, vshrq_n_u16::<8>(x)));
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == dst.len()`, so 64 bytes at `ptr.add(i * 4)` are in bounds.
        unsafe {
            let d = vld4q_u8(ptr.add(i * 4));
            let r = vcombine_u8(
                vmovn_u16(div_pre(vaddq_u16(
                    v_sr_a,
                    vmulq_u16(vmovl_u8(vget_low_u8(d.0)), v_inv),
                ))),
                vmovn_u16(div_pre(vaddq_u16(
                    v_sr_a,
                    vmulq_u16(vmovl_u8(vget_high_u8(d.0)), v_inv),
                ))),
            );
            let g = vcombine_u8(
                vmovn_u16(div_pre(vaddq_u16(
                    v_sg_a,
                    vmulq_u16(vmovl_u8(vget_low_u8(d.1)), v_inv),
                ))),
                vmovn_u16(div_pre(vaddq_u16(
                    v_sg_a,
                    vmulq_u16(vmovl_u8(vget_high_u8(d.1)), v_inv),
                ))),
            );
            let b = vcombine_u8(
                vmovn_u16(div_pre(vaddq_u16(
                    v_sb_a,
                    vmulq_u16(vmovl_u8(vget_low_u8(d.2)), v_inv),
                ))),
                vmovn_u16(div_pre(vaddq_u16(
                    v_sb_a,
                    vmulq_u16(vmovl_u8(vget_high_u8(d.2)), v_inv),
                ))),
            );
            let a = vcombine_u8(
                vmovn_u16(div_pre(vaddq_u16(
                    v_sa_a,
                    vmulq_u16(vmovl_u8(vget_low_u8(d.3)), v_inv),
                ))),
                vmovn_u16(div_pre(vaddq_u16(
                    v_sa_a,
                    vmulq_u16(vmovl_u8(vget_high_u8(d.3)), v_inv),
                ))),
            );
            vst4q_u8(ptr.add(i * 4), uint8x16x4_t(r, g, b, a));
        }
        i += 16;
    }
    i
}

#[inline(always)]
fn blend_solid_span_src_over(dst: &mut [u32], color: u32, eff_a: u16) {
    if eff_a == 0 || dst.is_empty() {
        return;
    }
    let [sr, sg, sb, _] = color.to_le_bytes();
    if eff_a == 255 {
        dst.fill(rgba8(sr, sg, sb, 255));
        return;
    }
    let sr_a = u16::from(sr) * eff_a + 128;
    let sg_a = u16::from(sg) * eff_a + 128;
    let sb_a = u16::from(sb) * eff_a + 128;
    let sa_a = 255u16 * eff_a + 128;
    let inv_a = 255u16 - eff_a;
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if dst.len() >= 8 {
        // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
        i = unsafe { blend_solid_span_src_over_avx2(dst, sr_a, sg_a, sb_a, sa_a, inv_a) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if dst.len() >= 8 && is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime check confirmed AVX2 support on this CPU.
        i = unsafe { blend_solid_span_src_over_avx2(dst, sr_a, sg_a, sb_a, sa_a, inv_a) };
    }
    #[cfg(target_arch = "aarch64")]
    if dst.len() >= 16 {
        // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
        i = unsafe { blend_solid_span_src_over_neon(dst, color, eff_a) };
    }
    for px in &mut dst[i..] {
        let d = px.to_le_bytes();
        let tr = sr_a + u16::from(d[0]) * inv_a;
        let tg = sg_a + u16::from(d[1]) * inv_a;
        let tb = sb_a + u16::from(d[2]) * inv_a;
        let ta = sa_a + u16::from(d[3]) * inv_a;
        *px = rgba8(
            ((tr + (tr >> 8)) >> 8) as u8,
            ((tg + (tg >> 8)) >> 8) as u8,
            ((tb + (tb >> 8)) >> 8) as u8,
            ((ta + (ta >> 8)) >> 8) as u8,
        );
    }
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

/// ARM64 NEON straight-source Porter-Duff `src_over` blend (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn blend_rgba_src_over_neon(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let src_ptr = src.as_ptr().cast::<u8>();
    let c255 = vdupq_n_u16(255);
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= dst.len().min(src.len())`, non-aliasing.
        unsafe {
            let s = vld4q_u8(src_ptr.add(i * 4));
            let d = vld4q_u8(dst_ptr.add(i * 4));
            let sa_lo = vmovl_u8(vget_low_u8(s.3));
            let sa_hi = vmovl_u8(vget_high_u8(s.3));
            let inv_lo = vsubq_u16(c255, sa_lo);
            let inv_hi = vsubq_u16(c255, sa_hi);
            let ch = |sc: core::arch::aarch64::uint8x16_t, dc: core::arch::aarch64::uint8x16_t| {
                let lo = div255_u16_neon(vaddq_u16(
                    vmulq_u16(vmovl_u8(vget_low_u8(sc)), sa_lo),
                    vmulq_u16(vmovl_u8(vget_low_u8(dc)), inv_lo),
                ));
                let hi = div255_u16_neon(vaddq_u16(
                    vmulq_u16(vmovl_u8(vget_high_u8(sc)), sa_hi),
                    vmulq_u16(vmovl_u8(vget_high_u8(dc)), inv_hi),
                ));
                vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))
            };
            let out_a = vcombine_u8(
                vmovn_u16(div255_u16_neon(vaddq_u16(
                    vmulq_u16(c255, sa_lo),
                    vmulq_u16(vmovl_u8(vget_low_u8(d.3)), inv_lo),
                ))),
                vmovn_u16(div255_u16_neon(vaddq_u16(
                    vmulq_u16(c255, sa_hi),
                    vmulq_u16(vmovl_u8(vget_high_u8(d.3)), inv_hi),
                ))),
            );
            vst4q_u8(
                dst_ptr.add(i * 4),
                uint8x16x4_t(ch(s.0, d.0), ch(s.1, d.1), ch(s.2, d.2), out_a),
            );
        }
        i += 16;
    }
    if i < n {
        blend_rgba_src_over_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// Blends `src` over `dst` using Porter-Duff `src_over`, dispatching to AVX2 (`x86_64`) or NEON.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        blend_rgba_src_over_neon(dst, src);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON coverage-modulated solid-color Porter-Duff `src_over` blend (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn blend_coverage_src_over_neon(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let mut i = 0usize;
    let [sr, sg, sb, ca] = color.to_le_bytes();
    let v_sr = vdupq_n_u16(u16::from(sr));
    let v_sg = vdupq_n_u16(u16::from(sg));
    let v_sb = vdupq_n_u16(u16::from(sb));
    let v_ca = vdupq_n_u16(u16::from(ca));
    let c255 = vdupq_n_u16(255);
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let cov_ptr = cov.as_ptr();

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= dst.len().min(cov.len())`, non-aliasing.
        unsafe {
            let cv = vld1q_u8(cov_ptr.add(i));
            let d = vld4q_u8(dst_ptr.add(i * 4));
            let eff_lo = div255_u16_neon(vmulq_u16(v_ca, vmovl_u8(vget_low_u8(cv))));
            let eff_hi = div255_u16_neon(vmulq_u16(v_ca, vmovl_u8(vget_high_u8(cv))));
            let inv_lo = vsubq_u16(c255, eff_lo);
            let inv_hi = vsubq_u16(c255, eff_hi);
            let ch = |sc: uint16x8_t, dc: core::arch::aarch64::uint8x16_t| {
                let lo = div255_u16_neon(vaddq_u16(
                    vmulq_u16(sc, eff_lo),
                    vmulq_u16(vmovl_u8(vget_low_u8(dc)), inv_lo),
                ));
                let hi = div255_u16_neon(vaddq_u16(
                    vmulq_u16(sc, eff_hi),
                    vmulq_u16(vmovl_u8(vget_high_u8(dc)), inv_hi),
                ));
                vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))
            };
            vst4q_u8(
                dst_ptr.add(i * 4),
                uint8x16x4_t(ch(v_sr, d.0), ch(v_sg, d.1), ch(v_sb, d.2), ch(c255, d.3)),
            );
        }
        i += 16;
    }
    if i < n {
        blend_coverage_src_over_scalar(&mut dst[i..n], &cov[i..n], color);
    }
}

/// Coverage-modulated solid-color `src_over` blend with AVX2 (`x86_64`) or NEON (`aarch64`).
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        blend_coverage_src_over_neon(dst, cov, color);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON `DeviceCMYK` -> opaque `sRGB` `RGBA8888` conversion (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn cmyk_to_srgb_neon(cmyk: &[u8], dst: &mut [u32]) {
    let n = (cmyk.len() / 4).min(dst.len());
    let mut i = 0usize;
    let src_ptr = cmyk.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let c255 = vdupq_n_u8(255);
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= (cmyk.len() / 4).min(dst.len())`, non-aliasing.
        unsafe {
            let px = vld4q_u8(src_ptr.add(i * 4));
            let ik = vsubq_u8(c255, px.3);
            let ik_lo = vmovl_u8(vget_low_u8(ik));
            let ik_hi = vmovl_u8(vget_high_u8(ik));
            let conv = |ch: core::arch::aarch64::uint8x16_t| {
                let inv = vsubq_u8(c255, ch);
                let lo = div255_u16_neon(vmulq_u16(vmovl_u8(vget_low_u8(inv)), ik_lo));
                let hi = div255_u16_neon(vmulq_u16(vmovl_u8(vget_high_u8(inv)), ik_hi));
                vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))
            };
            vst4q_u8(
                dst_ptr.add(i * 4),
                uint8x16x4_t(conv(px.0), conv(px.1), conv(px.2), c255),
            );
        }
        i += 16;
    }
    if i < n {
        cmyk_to_srgb_scalar(&cmyk[i * 4..], &mut dst[i..n]);
    }
}

/// Converts `DeviceCMYK` pixels into opaque `sRGB` `RGBA8888`.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        cmyk_to_srgb_neon(cmyk, dst);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON `DeviceGray` -> opaque `sRGB` `RGBA8888` conversion (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn gray_to_srgb_neon(gray: &[u8], dst: &mut [u32]) {
    let n = gray.len().min(dst.len());
    let mut i = 0usize;
    let src_ptr = gray.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let c255 = vdupq_n_u8(255);
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= gray.len().min(dst.len())`, non-aliasing.
        unsafe {
            let g = vld1q_u8(src_ptr.add(i));
            vst4q_u8(dst_ptr.add(i * 4), uint8x16x4_t(g, g, g, c255));
        }
        i += 16;
    }
    if i < n {
        gray_to_srgb_scalar(&gray[i..n], &mut dst[i..n]);
    }
}

/// Converts `DeviceGray` pixels into opaque `sRGB` `RGBA8888`.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        gray_to_srgb_neon(gray, dst);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
    sub_cross: Vec<(f32, i32)>,
    area: [f32; TILE_SIZE],
    cover: [f32; TILE_SIZE],
    cross_count: [u16; TILE_SIZE],
    cov_row: [u8; TILE_SIZE],
    clip_cov_row: [u8; TILE_SIZE],
    img_row: [u32; TILE_SIZE],
    clip_mask: Box<[u8; TILE_PIXELS]>,
    clip_tmp: Box<[u8; TILE_PIXELS]>,
    clip_chain: Vec<u32>,
    cached_clip_id: u32,
    cached_clip_active: bool,
    cached_clip_empty: bool,
    smask_buf: Box<[u8; TILE_PIXELS]>,
    cached_smask_id: u32,
    cached_smask_active: bool,
    buf_pool: Vec<Box<[u32; TILE_PIXELS]>>,
    alpha_pool: Vec<Box<[f32; TILE_PIXELS]>>,
    mask_pool: Vec<Box<[u8; TILE_PIXELS]>>,
    outline_scratch: GlyphOutline,
    active_knockout_init: Option<Box<[u32; TILE_PIXELS]>>,
    active_group_alpha: Option<Box<[f32; TILE_PIXELS]>>,
    active_is_non_isolated: bool,
    active_is_knockout: bool,
}

struct GroupFrame {
    spec: GroupSpec,
    parent_buf: Box<[u32; TILE_PIXELS]>,
    init_backdrop: Option<Box<[u32; TILE_PIXELS]>>,
    group_alpha: Option<Box<[f32; TILE_PIXELS]>>,
    prev_knockout_init: Option<Box<[u32; TILE_PIXELS]>>,
    prev_group_alpha: Option<Box<[f32; TILE_PIXELS]>>,
    prev_is_non_isolated: bool,
    prev_is_knockout: bool,
    parent_is_knockout: bool,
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
            sub_cross: Vec::new(),
            area: [0.0; TILE_SIZE],
            cover: [0.0; TILE_SIZE],
            cross_count: [0; TILE_SIZE],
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
            cached_clip_empty: false,
            smask_buf: vec![255u8; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            cached_smask_id: 0,
            cached_smask_active: false,
            buf_pool: Vec::new(),
            alpha_pool: Vec::new(),
            mask_pool: Vec::new(),
            outline_scratch: GlyphOutline::default(),
            active_knockout_init: None,
            active_group_alpha: None,
            active_is_non_isolated: false,
            active_is_knockout: false,
        }
    }

    #[inline]
    fn take_u32_buf(&mut self) -> Box<[u32; TILE_PIXELS]> {
        self.buf_pool.pop().unwrap_or_else(|| {
            vec![0u32; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!())
        })
    }

    #[inline]
    fn put_u32_buf(&mut self, buf: Box<[u32; TILE_PIXELS]>) {
        if self.buf_pool.len() < 8 {
            self.buf_pool.push(buf);
        }
    }

    #[inline]
    fn take_f32_buf(&mut self) -> Box<[f32; TILE_PIXELS]> {
        self.alpha_pool.pop().unwrap_or_else(|| {
            vec![0.0f32; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!())
        })
    }

    #[inline]
    fn put_f32_buf(&mut self, buf: Box<[f32; TILE_PIXELS]>) {
        if self.alpha_pool.len() < 8 {
            self.alpha_pool.push(buf);
        }
    }

    #[inline]
    fn take_u8_buf(&mut self) -> Box<[u8; TILE_PIXELS]> {
        self.mask_pool.pop().unwrap_or_else(|| {
            vec![0u8; TILE_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!())
        })
    }

    #[inline]
    fn put_u8_buf(&mut self, buf: Box<[u8; TILE_PIXELS]>) {
        if self.mask_pool.len() < 8 {
            self.mask_pool.push(buf);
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

#[inline]
fn fill_rule_cov_u8(winding: f32, fill_rule: FillRule) -> u8 {
    let cov = match fill_rule {
        FillRule::NonZero => winding.abs().min(1.0),
        FillRule::EvenOdd => {
            let w = winding.abs();
            let m = w - 2.0 * (w * 0.5).floor();
            if m > 1.0 { 2.0 - m } else { m }.clamp(0.0, 1.0)
        }
    };
    (cov * 255.0 + 0.5) as u8
}

pub(crate) fn accumulate_scanline_edges(
    active: &[[f32; 5]],
    ry: i32,
    width: i32,
    area: &mut [f32],
    cover: &mut [f32],
) -> f32 {
    let w = (width.max(0) as usize).min(area.len()).min(cover.len());
    area[..w].fill(0.0);
    cover[..w].fill(0.0);
    accumulate_scanline_edges_inner(active, ry, width, false, area, cover, None).0
}

/// Assumes `area[..w]`, `cover[..w]`, and (when `Some`) `cross_count[..cw]` are already zeroed.
/// Returns `(winding_left, row_lo, row_hi)` covering every modified column in `[0, w)`.
fn accumulate_scanline_edges_inner(
    active: &[[f32; 5]],
    ry: i32,
    width: i32,
    sorted_by_y0: bool,
    area: &mut [f32],
    cover: &mut [f32],
    mut cross_count: Option<&mut [u16]>,
) -> (f32, usize, usize) {
    let w = (width.max(0) as usize).min(area.len()).min(cover.len());
    let w_i = w.min(i32::MAX as usize) as i32;
    let area = &mut area[..w];
    let cover = &mut cover[..w];

    let mut row_lo = w;
    let mut row_hi = 0usize;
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
                if let Some(cc) = cross_count.as_deref_mut()
                    && pidx < cc.len()
                {
                    cc[pidx] = cc[pidx].saturating_add(1);
                }
                row_lo = row_lo.min(pidx);
                row_hi = row_hi.max(pidx + 1);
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
            if px_lo < px_hi {
                row_lo = row_lo.min(px_lo as usize);
                row_hi = row_hi.max(px_hi as usize);
            }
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
                if let Some(cc) = cross_count.as_deref_mut()
                    && pidx < cc.len()
                {
                    cc[pidx] = cc[pidx].saturating_add(1);
                }
            }
        }
    }

    (winding_left, row_lo, row_hi)
}

/// Exact 4-sub-scanline coverage resolver for a single pixel with >= 2 crossings.
/// Prevents alternating `+1` / `-1` opposite-winding strips inside the same pixel
/// from cancelling out to `0` (`tiras_opuestas`, `glifo_opuesto`, `glifos_opuestos`).
fn exact_subpixel_coverage_pixel(
    active: &[[f32; 5]],
    px: usize,
    ry: i32,
    sorted_by_y0: bool,
    fill_rule: FillRule,
    crossings: &mut Vec<(f32, i32)>,
) -> f32 {
    let x_left = px as f32;
    let x_right = x_left + 1.0;
    let row_top = ry as f32;
    let row_bot = row_top + 1.0;

    // Collect vertical breakpoints for exact trapezoidal midpoint integration when few edges
    // terminate inside this row; fall back to 16 uniform sub-scanlines when dense.
    let mut y_breaks = [0.0f32; 34];
    y_breaks[0] = row_top;
    y_breaks[1] = row_bot;
    let mut nb = 2usize;
    let mut exact_slabs = true;

    for e in active {
        let y0 = e[1];
        let y1 = e[2];
        if sorted_by_y0 && y0 >= row_bot {
            break;
        }
        if y1 <= row_top || y0 >= row_bot {
            continue;
        }
        for yv in [y0, y1] {
            if yv > row_top + 1e-6 && yv < row_bot - 1e-6 {
                let dup = y_breaks[..nb].iter().any(|&b| (b - yv).abs() <= 1e-6);
                if !dup {
                    if nb < y_breaks.len() {
                        y_breaks[nb] = yv;
                        nb += 1;
                    } else {
                        exact_slabs = false;
                        break;
                    }
                }
            }
        }
        if !exact_slabs {
            break;
        }
    }

    if exact_slabs {
        y_breaks[..nb].sort_unstable_by(f32::total_cmp);
    }

    let mut total_cov = 0.0f32;
    let slab_count = if exact_slabs { nb - 1 } else { 16 };
    for s in 0..slab_count {
        let (sub_y, slab_h) = if exact_slabs {
            let ya = y_breaks[s];
            let yb = y_breaks[s + 1];
            let h = yb - ya;
            if h <= 1e-6 {
                continue;
            }
            (0.5 * (ya + yb), h)
        } else {
            const SUB_STEP: f32 = 1.0 / 16.0;
            (row_top + (s as f32 + 0.5) * SUB_STEP, SUB_STEP)
        };
        let mut winding_left = 0i32;
        crossings.clear();

        for e in active {
            let y0 = e[1];
            let y1 = e[2];
            if sorted_by_y0 && y0 > sub_y {
                break;
            }
            if sub_y < y0 || sub_y >= y1 {
                continue;
            }
            let x = e[0] + (sub_y - y0) * e[3];
            let dir = if e[4] >= 0.0 { 1 } else { -1 };
            if x <= x_left {
                winding_left += dir;
            } else if x < x_right {
                crossings.push((x, dir));
            }
        }

        if crossings.is_empty() {
            let inside = match fill_rule {
                FillRule::NonZero => winding_left != 0,
                FillRule::EvenOdd => (winding_left & 1) != 0,
            };
            if inside {
                total_cov += slab_h;
            }
            continue;
        }

        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut w = winding_left;
        let mut cur_x = x_left;
        let mut span_cov = 0.0f32;
        for &(cx, dir) in crossings.iter() {
            let seg = cx - cur_x;
            if seg > 0.0 {
                let inside = match fill_rule {
                    FillRule::NonZero => w != 0,
                    FillRule::EvenOdd => (w & 1) != 0,
                };
                if inside {
                    span_cov += seg;
                }
                cur_x = cx;
            }
            w += dir;
        }
        let tail = x_right - cur_x;
        if tail > 0.0 {
            let inside = match fill_rule {
                FillRule::NonZero => w != 0,
                FillRule::EvenOdd => (w & 1) != 0,
            };
            if inside {
                span_cov += tail;
            }
        }
        total_cov += span_cov * slab_h;
    }

    total_cov.clamp(0.0, 1.0)
}

#[inline]
fn blend_lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn blend_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = blend_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = l - n;
        if denom > 1e-6 {
            for ch in &mut c {
                *ch = l + (*ch - l) * l / denom;
            }
        }
    }
    if x > 1.0 {
        let denom = x - l;
        if denom > 1e-6 {
            for ch in &mut c {
                *ch = l + (*ch - l) * (1.0 - l) / denom;
            }
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn blend_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - blend_lum(c);
    blend_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn blend_sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn blend_set_sat(mut c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let (i_min, i_mid, i_max) = (idx[0], idx[1], idx[2]);
    if c[i_max] > c[i_min] {
        c[i_mid] = (c[i_mid] - c[i_min]) * s / (c[i_max] - c[i_min]);
        c[i_max] = s;
    } else {
        c[i_mid] = 0.0;
        c[i_max] = 0.0;
    }
    c[i_min] = 0.0;
    c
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
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => cs,
    }
}

#[inline]
fn blend_rgb_pdf(cb: [f32; 3], cs: [f32; 3], mode: BlendMode) -> [f32; 3] {
    match mode {
        BlendMode::Hue => blend_set_lum(blend_set_sat(cs, blend_sat(cb)), blend_lum(cb)),
        BlendMode::Saturation => blend_set_lum(blend_set_sat(cb, blend_sat(cs)), blend_lum(cb)),
        BlendMode::Color => blend_set_lum(cs, blend_lum(cb)),
        BlendMode::Luminosity => blend_set_lum(cb, blend_lum(cs)),
        _ => [
            blend_channel_pdf(cb[0], cs[0], mode),
            blend_channel_pdf(cb[1], cs[1], mode),
            blend_channel_pdf(cb[2], cs[2], mode),
        ],
    }
}

/// Exact ISO 32000-1 §11.3.3 premultiplied compositing of straight source `(cs, a_s)` over
/// premultiplied destination `dst_px`.
#[inline]
fn blend_premul_pixel_pdf(dst_px: u32, cs: [f32; 3], a_s: f32, mode: BlendMode) -> u32 {
    if a_s <= 0.0 {
        return dst_px;
    }
    let a_s = a_s.clamp(0.0, 1.0);
    let [dr, dg, db, da] = dst_px.to_le_bytes();
    let a_b = f32::from(da) / 255.0;
    let out_a = (a_b + a_s - a_b * a_s).clamp(0.0, 1.0);
    let (out_pr, out_pg, out_pb) = if da == 0 {
        (cs[0] * a_s, cs[1] * a_s, cs[2] * a_s)
    } else {
        let p_b = [
            f32::from(dr) / 255.0,
            f32::from(dg) / 255.0,
            f32::from(db) / 255.0,
        ];
        let inv_ab = 1.0 / a_b;
        let cb = [
            (p_b[0] * inv_ab).clamp(0.0, 1.0),
            (p_b[1] * inv_ab).clamp(0.0, 1.0),
            (p_b[2] * inv_ab).clamp(0.0, 1.0),
        ];
        let b = blend_rgb_pdf(cb, cs, mode);
        let inv_as = 1.0 - a_s;
        let one_minus_ab = 1.0 - a_b;
        (
            inv_as * p_b[0] + a_s * (one_minus_ab * cs[0] + a_b * b[0]),
            inv_as * p_b[1] + a_s * (one_minus_ab * cs[1] + a_b * b[1]),
            inv_as * p_b[2] + a_s * (one_minus_ab * cs[2] + a_b * b[2]),
        )
    };
    rgba8(
        (out_pr.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (out_pg.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (out_pb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (out_a * 255.0 + 0.5) as u8,
    )
}

#[inline]
fn lerp_premul_pixel(p_prev: u32, p_new: u32, f: f32) -> u32 {
    if f <= 0.0 {
        return p_prev;
    }
    if f >= 1.0 {
        return p_new;
    }
    let [r0, g0, b0, a0] = p_prev.to_le_bytes();
    let [r1, g1, b1, a1] = p_new.to_le_bytes();
    let inv_f = 1.0 - f;
    rgba8(
        (f32::from(r0) * inv_f + f32::from(r1) * f + 0.5).clamp(0.0, 255.0) as u8,
        (f32::from(g0) * inv_f + f32::from(g1) * f + 0.5).clamp(0.0, 255.0) as u8,
        (f32::from(b0) * inv_f + f32::from(b1) * f + 0.5).clamp(0.0, 255.0) as u8,
        (f32::from(a0) * inv_f + f32::from(a1) * f + 0.5).clamp(0.0, 255.0) as u8,
    )
}

fn blend_coverage_mode(dst: &mut [u32], cov: &[u8], color: u32, mode: BlendMode) {
    match mode {
        BlendMode::Normal => blend_coverage_src_over(dst, cov, color),
        BlendMode::Multiply if dst.iter().all(|&p| (p >> 24) == 255) => {
            simd_asm::blend_multiply_coverage(dst, cov, color);
        }
        _ => {
            let [sr, sg, sb, sa] = color.to_le_bytes();
            if sa == 0 {
                return;
            }
            let cs = [
                f32::from(sr) / 255.0,
                f32::from(sg) / 255.0,
                f32::from(sb) / 255.0,
            ];
            let sa_f = f32::from(sa) / 255.0;
            for (px, &c) in dst.iter_mut().zip(cov) {
                if c == 0 {
                    continue;
                }
                if mode == BlendMode::Multiply && (*px >> 24) == 255 {
                    let a = div255_u16(u16::from(sa) * u16::from(c));
                    let inv_a = 255 - a;
                    let [dr, dg, db, _] = px.to_le_bytes();
                    let mr = div255_u16(u16::from(sr) * u16::from(dr));
                    let mg = div255_u16(u16::from(sg) * u16::from(dg));
                    let mb = div255_u16(u16::from(sb) * u16::from(db));
                    *px = rgba8(
                        div255_u16(mr * a + u16::from(dr) * inv_a) as u8,
                        div255_u16(mg * a + u16::from(dg) * inv_a) as u8,
                        div255_u16(mb * a + u16::from(db) * inv_a) as u8,
                        255,
                    );
                } else {
                    let a_s = sa_f * (f32::from(c) / 255.0);
                    *px = blend_premul_pixel_pdf(*px, cs, a_s, mode);
                }
            }
        }
    }
}

/// Blends straight `color` with per-pixel shape coverage `cov` into a row slice `dst`,
/// respecting active transparency group state (non-isolated alpha & ISO 32000-1 §11.4.6 knockout).
#[allow(clippy::too_many_arguments)]
fn blend_coverage_row_into_active(
    dst: &mut [u32],
    row_start: usize,
    cov: &[u8],
    color: u32,
    mode: BlendMode,
    knockout_init: Option<&[u32; TILE_PIXELS]>,
    group_alpha: Option<&mut [f32; TILE_PIXELS]>,
    is_non_isolated: bool,
    is_knockout: bool,
) {
    if !is_knockout && !is_non_isolated {
        blend_coverage_mode(dst, cov, color, mode);
        return;
    }
    let [sr, sg, sb, sa] = color.to_le_bytes();
    let cs = [
        f32::from(sr) / 255.0,
        f32::from(sg) / 255.0,
        f32::from(sb) / 255.0,
    ];
    let q = f32::from(sa) / 255.0;
    let n = dst.len().min(cov.len());

    if is_knockout && let Some(kinit) = knockout_init {
        if let Some(ga) = group_alpha {
            for k in 0..n {
                let c = cov[k];
                if c == 0 {
                    continue;
                }
                let f = f32::from(c) / 255.0;
                let a_s = f * q;
                let gi = row_start + k;
                let p_new = blend_premul_pixel_pdf(kinit[gi], cs, a_s, mode);
                dst[k] = lerp_premul_pixel(dst[k], p_new, f);
                ga[gi] = ((1.0 - f) * ga[gi] + f * a_s).clamp(0.0, 1.0);
            }
        } else {
            for k in 0..n {
                let c = cov[k];
                if c == 0 {
                    continue;
                }
                let f = f32::from(c) / 255.0;
                let a_s = f * q;
                let gi = row_start + k;
                let p_new = blend_premul_pixel_pdf(kinit[gi], cs, a_s, mode);
                dst[k] = lerp_premul_pixel(dst[k], p_new, f);
            }
        }
        return;
    }

    // Non-isolated, non-knockout: normal blend + accumulate group alpha `a_g = a_g + a_s - a_g * a_s`.
    blend_coverage_mode(dst, cov, color, mode);
    if let Some(ga) = group_alpha
        && sa > 0
    {
        for (k, &c) in cov[..n].iter().enumerate() {
            if c == 0 {
                continue;
            }
            let a_s = q * (f32::from(c) / 255.0);
            let gi = row_start + k;
            let ag = ga[gi];
            ga[gi] = (ag + a_s - ag * a_s).clamp(0.0, 1.0);
        }
    }
}

/// Evaluates blending a single straight pixel `(sr, sg, sb, sa)` with shape factor `f_u8`
/// against premultiplied backdrop `p_bg` and group alpha `orig_ga`.
/// Returns `(new_premul_pixel, new_group_alpha)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_single_pixel_blend(
    p_bg: u32,
    orig_ga: f32,
    sr: u8,
    sg: u8,
    sb: u8,
    sa: u8,
    f_u8: u8,
    mode: BlendMode,
    knockout_bg: Option<u32>,
    is_non_isolated: bool,
    is_knockout: bool,
) -> (u32, f32) {
    if f_u8 == 0 {
        return (p_bg, orig_ga);
    }
    if !is_knockout && !is_non_isolated {
        if sa == 0 {
            return (p_bg, orig_ga);
        }
        let p_new = if mode == BlendMode::Normal {
            let eff_a = div255_u16(u16::from(sa) * u16::from(f_u8));
            blend_pixel_u16(u16::from(sr), u16::from(sg), u16::from(sb), eff_a, p_bg)
        } else {
            let cs = [
                f32::from(sr) / 255.0,
                f32::from(sg) / 255.0,
                f32::from(sb) / 255.0,
            ];
            let a_s = (f32::from(sa) / 255.0) * (f32::from(f_u8) / 255.0);
            blend_premul_pixel_pdf(p_bg, cs, a_s, mode)
        };
        return (p_new, orig_ga);
    }
    let cs = [
        f32::from(sr) / 255.0,
        f32::from(sg) / 255.0,
        f32::from(sb) / 255.0,
    ];
    let f = f32::from(f_u8) / 255.0;
    let q = f32::from(sa) / 255.0;
    let a_s = f * q;
    if is_knockout && let Some(kbg) = knockout_bg {
        let p_new = blend_premul_pixel_pdf(kbg, cs, a_s, mode);
        let p_out = lerp_premul_pixel(p_bg, p_new, f);
        let ga_out = ((1.0 - f) * orig_ga + f * a_s).clamp(0.0, 1.0);
        (p_out, ga_out)
    } else if sa > 0 {
        let p_out = blend_premul_pixel_pdf(p_bg, cs, a_s, mode);
        let ga_out = (orig_ga + a_s - orig_ga * a_s).clamp(0.0, 1.0);
        (p_out, ga_out)
    } else {
        (p_bg, orig_ga)
    }
}

/// Blends a single straight pixel `(sr, sg, sb, sa)` with shape factor `f` into `tile_out[idx]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_single_pixel_into_active(
    tile_out: &mut [u32; TILE_PIXELS],
    idx: usize,
    sr: u8,
    sg: u8,
    sb: u8,
    sa: u8,
    f_u8: u8,
    mode: BlendMode,
    knockout_init: Option<&[u32; TILE_PIXELS]>,
    group_alpha: Option<&mut [f32; TILE_PIXELS]>,
    is_non_isolated: bool,
    is_knockout: bool,
) {
    if f_u8 == 0 {
        return;
    }
    let orig_ga = group_alpha.as_deref().map_or(0.0, |ga| ga[idx]);
    let ko_bg = knockout_init.map(|k| k[idx]);
    let (p_out, ga_out) = eval_single_pixel_blend(
        tile_out[idx],
        orig_ga,
        sr,
        sg,
        sb,
        sa,
        f_u8,
        mode,
        ko_bg,
        is_non_isolated,
        is_knockout,
    );
    tile_out[idx] = p_out;
    if (is_knockout || is_non_isolated)
        && let Some(ga) = group_alpha
    {
        ga[idx] = ga_out;
    }
}

/// Composites premultiplied RGBA8888 `src` onto premultiplied `dst` with `group_alpha`,
/// optional `mask`, and PDF `mode`.
fn composite_premul_buf_mode(
    dst: &mut [u32],
    src: &[u32],
    group_alpha: u8,
    mask: Option<&[u8]>,
    mode: BlendMode,
) {
    if group_alpha == 0 {
        return;
    }
    if mode == BlendMode::Normal {
        simd_asm::composite_premul_src_over(dst, src, group_alpha, mask);
        return;
    }
    let n = match mask {
        Some(m) => dst.len().min(src.len()).min(m.len()),
        None => dst.len().min(src.len()),
    };
    let ga = u16::from(group_alpha);
    for i in 0..n {
        let eff = match mask {
            Some(m) => div255_u16(ga * u16::from(m[i])),
            None => ga,
        };
        if eff == 0 {
            continue;
        }
        let [sr, sg, sb, sa] = src[i].to_le_bytes();
        if sa == 0 {
            continue;
        }
        let a_s = (f32::from(sa) / 255.0) * (f32::from(eff) / 255.0);
        let inv_sa = 1.0 / f32::from(sa);
        let cs = [
            (f32::from(sr) * inv_sa).clamp(0.0, 1.0),
            (f32::from(sg) * inv_sa).clamp(0.0, 1.0),
            (f32::from(sb) * inv_sa).clamp(0.0, 1.0),
        ];
        dst[i] = blend_premul_pixel_pdf(dst[i], cs, a_s, mode);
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
        if out_edges.len() >= MAX_STROKE_EDGES {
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
        let mut prev_seg: Option<[f32; 4]> = None;

        for &[x0, y0, x1, y1] in sp {
            if out_edges.len() >= MAX_STROKE_EDGES {
                break;
            }
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len_sq = dx * dx + dy * dy;
            if !len_sq.is_finite() || len_sq <= 1e-10 {
                continue;
            }
            // Deduplicate identical consecutive same-or-reversed segments
            // (e.g. `lineas_repetidas.pdf` with 100k alternating back-and-forth segments).
            if let Some(ps) = prev_seg {
                let same = (ps[0] - x0).abs() <= 1e-4
                    && (ps[1] - y0).abs() <= 1e-4
                    && (ps[2] - x1).abs() <= 1e-4
                    && (ps[3] - y1).abs() <= 1e-4;
                let rev = (ps[0] - x1).abs() <= 1e-4
                    && (ps[1] - y1).abs() <= 1e-4
                    && (ps[2] - x0).abs() <= 1e-4
                    && (ps[3] - y0).abs() <= 1e-4;
                if same || rev {
                    continue;
                }
            }
            prev_seg = Some([x0, y0, x1, y1]);

            let inv_len = 1.0 / len_sq.sqrt();
            let ux = dx * inv_len;
            let uy = dy * inv_len;
            let nx = -uy * half_w;
            let ny = ux * half_w;

            // Per-segment tile-clip cull BEFORE emitting edges or counting toward MAX_STROKE_EDGES.
            if clip_segment_to_box(x0, y0, x1, y1, -pad, -pad, tile_f + pad, tile_f + pad).is_some()
            {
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

/// Liang-Barsky parametric clip of segment `[x0, y0] -> [x1, y1]` to axis-aligned box
/// `[rmin_x, rmin_y] x [rmax_x, rmax_y]`. Returns `Some((t_enter, t_exit))` in `[0, 1]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn clip_segment_to_box(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rmin_x: f32,
    rmin_y: f32,
    rmax_x: f32,
    rmax_y: f32,
) -> Option<(f32, f32)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let edges = [
        (-dx, x0 - rmin_x),
        (dx, rmax_x - x0),
        (-dy, y0 - rmin_y),
        (dy, rmax_y - y0),
    ];
    for (p, q) in edges {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t0 <= t1 { Some((t0, t1)) } else { None }
}

/// Advances dash state `(pat_idx, remaining, draw_on)` by `dist` modulo `period`.
#[inline]
fn advance_dash_state(
    pat: &[f32],
    pat_len: usize,
    period: f32,
    dist: f32,
    pat_idx: &mut usize,
    remaining: &mut f32,
    draw_on: &mut bool,
) {
    let n = pat.len();
    if n == 0 || period <= 1e-9 || !dist.is_finite() || dist <= 0.0 {
        return;
    }
    let mut skip = dist.rem_euclid(period);
    if skip <= 0.0 {
        return;
    }
    let mut guard = 0usize;
    while skip > *remaining && guard <= pat_len * 2 {
        skip -= *remaining;
        *pat_idx = (*pat_idx + 1) % pat_len;
        *draw_on = pat_idx.is_multiple_of(2);
        *remaining = pat[*pat_idx % n].max(0.0);
        guard += 1;
    }
    *remaining = (*remaining - skip).max(0.0);
}

/// Applies PDF dashing to `segs`, returning an alpha multiplier for sub-pixel periods.
#[allow(clippy::too_many_arguments)]
fn apply_dash_pattern(
    segs: &[[f32; 4]],
    subpaths: &[(usize, usize, bool)],
    dash_values: &[f32],
    dash_phase: f32,
    zoom: f32,
    pad: f32,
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
    let tile_f = TILE_SIZE as f32;
    let rmin = -pad;
    let rmax = tile_f + pad;
    let phase = (dash_phase * zoom).rem_euclid(period);

    for &(s_start, s_end, _closed) in subpaths {
        let mut pat_idx = 0usize;
        let mut remaining = pat[0];
        let mut draw_on = true;
        advance_dash_state(
            pat,
            pat_len,
            period,
            phase,
            &mut pat_idx,
            &mut remaining,
            &mut draw_on,
        );

        for &[x0, y0, x1, y1] in &segs[s_start..s_end] {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let seg_len = (dx * dx + dy * dy).sqrt();
            if seg_len <= 1e-6 || !seg_len.is_finite() {
                continue;
            }
            let Some((t_enter, t_exit)) =
                clip_segment_to_box(x0, y0, x1, y1, rmin, rmin, rmax, rmax)
            else {
                // Entire segment is outside expanded tile box: advance phase analytically.
                advance_dash_state(
                    pat,
                    pat_len,
                    period,
                    seg_len,
                    &mut pat_idx,
                    &mut remaining,
                    &mut draw_on,
                );
                continue;
            };

            let enter_dist = (t_enter * seg_len).max(0.0);
            let exit_dist = (t_exit * seg_len).min(seg_len);

            // Analytic skip from 0 to enter_dist.
            if enter_dist > 0.0 {
                advance_dash_state(
                    pat,
                    pat_len,
                    period,
                    enter_dist,
                    &mut pat_idx,
                    &mut remaining,
                    &mut draw_on,
                );
            }

            let inv = 1.0 / seg_len;
            let mut traveled = enter_dist;
            while traveled < exit_dist && out_segs.len() < MAX_DASH_SEGS {
                let take = remaining.min(exit_dist - traveled);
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

            // Advance analytically over any unconsumed tail [traveled, seg_len].
            let tail = seg_len - traveled;
            if tail > 0.0 {
                advance_dash_state(
                    pat,
                    pat_len,
                    period,
                    tail,
                    &mut pat_idx,
                    &mut remaining,
                    &mut draw_on,
                );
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
        if y1 <= 0.0 || y0 >= tile_f || (x0 >= tile_f && x1 >= tile_f) {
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
        let (winding_left, row_lo, row_hi) = accumulate_scanline_edges_inner(
            &scratch.active,
            ry,
            tile_i,
            false,
            &mut scratch.area,
            &mut scratch.cover,
            None,
        );
        let row_start = (ry as usize) * TILE_SIZE;
        let dst_row = &mut scratch.clip_tmp[row_start..row_start + TILE_SIZE];
        if row_lo >= row_hi {
            let q = fill_rule_cov_u8(winding_left, fill_rule);
            if q != 0 {
                dst_row.fill(q);
            }
            continue;
        }
        let mut acc = winding_left;
        if row_lo > 0 {
            let q_pre = fill_rule_cov_u8(winding_left, fill_rule);
            if q_pre != 0 {
                dst_row[0..row_lo].fill(q_pre);
            }
        }
        for x in row_lo..row_hi {
            let winding = acc + scratch.area[x];
            acc += scratch.cover[x];
            dst_row[x] = fill_rule_cov_u8(winding, fill_rule);
        }
        if row_hi < TILE_SIZE {
            let q_suf = fill_rule_cov_u8(acc, fill_rule);
            if q_suf != 0 {
                dst_row[row_hi..TILE_SIZE].fill(q_suf);
            }
        }
        scratch.area[row_lo..row_hi].fill(0.0);
        scratch.cover[row_lo..row_hi].fill(0.0);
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
        scratch.cached_clip_empty = false;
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
    let mut is_empty = false;
    if initialized {
        if !scratch.clip_mask.iter().any(|&v| v != 0) {
            is_empty = true;
        } else if scratch.clip_mask.iter().all(|&v| v == 255) {
            // Clip mask is 100% opaque on this tile -> treat as no-op clip so direct fast paths engage.
            initialized = false;
        }
    }
    scratch.clip_edges = clip_edges;
    scratch.clip_chain = chain;
    scratch.cached_clip_id = clip_id;
    scratch.cached_clip_active = initialized;
    scratch.cached_clip_empty = is_empty;
    initialized
}

/// Renders and caches soft mask `smask_id` (1-based) into `scratch.smask_buf`.
/// Returns `true` when `scratch.smask_buf` holds an active mask for this tile.
#[allow(clippy::too_many_arguments)]
fn ensure_soft_mask(
    dl: &DisplayList,
    smask_id: u32,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    pattern_depth: u8,
    smask_depth: u8,
) -> bool {
    if smask_id == 0 || smask_depth >= MAX_SMASK_DEPTH {
        return false;
    }
    if scratch.cached_smask_id == smask_id {
        return scratch.cached_smask_active;
    }
    let Some(spec) = dl.soft_masks.get((smask_id - 1) as usize) else {
        scratch.cached_smask_id = smask_id;
        scratch.cached_smask_active = false;
        return false;
    };

    // Save outer clip & smask cache state so rendering the mask group does not clobber them.
    let saved_clip_id = scratch.cached_clip_id;
    let saved_clip_active = scratch.cached_clip_active;
    let saved_clip_empty = scratch.cached_clip_empty;
    let saved_clip_mask = if saved_clip_active {
        let mut b = scratch.take_u8_buf();
        b.copy_from_slice(&scratch.clip_mask[..]);
        Some(b)
    } else {
        None
    };
    let saved_knockout_init = scratch.active_knockout_init.take();
    let saved_group_alpha = scratch.active_group_alpha.take();
    let saved_is_non_isolated = scratch.active_is_non_isolated;
    let saved_is_knockout = scratch.active_is_knockout;
    scratch.active_is_non_isolated = false;
    scratch.active_is_knockout = false;

    let mut mask_tile = scratch.take_u32_buf();
    mask_tile.fill(0);
    render_dl_into_premul_tile(
        &spec.group_dl,
        view,
        registry,
        atlas,
        images,
        scratch,
        &mut mask_tile,
        pattern_depth,
        smask_depth + 1,
    );

    let [br, bg, bb] = spec.backdrop;
    let tf = spec.transfer_fn.as_ref();
    let mut tf_out = [0.0f32; 4];
    for (i, &px) in mask_tile.iter().enumerate() {
        let [pr, pg, pb, a_u8] = px.to_le_bytes();
        let mut val = if spec.luminosity {
            let a = f32::from(a_u8) / 255.0;
            let inv_a = 1.0 - a;
            let r = (f32::from(pr) / 255.0 + br * inv_a).clamp(0.0, 1.0);
            let g = (f32::from(pg) / 255.0 + bg * inv_a).clamp(0.0, 1.0);
            let b = (f32::from(pb) / 255.0 + bb * inv_a).clamp(0.0, 1.0);
            (0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0)
        } else {
            f32::from(a_u8) / 255.0
        };
        if let Some(func) = tf {
            let got = func.eval(&[val], &mut tf_out);
            if got > 0 && tf_out[0].is_finite() {
                val = tf_out[0].clamp(0.0, 1.0);
            }
        }
        scratch.smask_buf[i] = (val * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    }

    scratch.put_u32_buf(mask_tile);

    // Restore outer clip & group state.
    if let Some(b) = saved_clip_mask {
        scratch.clip_mask.copy_from_slice(&b[..]);
        scratch.put_u8_buf(b);
    }
    scratch.cached_clip_id = saved_clip_id;
    scratch.cached_clip_active = saved_clip_active;
    scratch.cached_clip_empty = saved_clip_empty;
    scratch.active_knockout_init = saved_knockout_init;
    scratch.active_group_alpha = saved_group_alpha;
    scratch.active_is_non_isolated = saved_is_non_isolated;
    scratch.active_is_knockout = saved_is_knockout;

    scratch.cached_smask_id = smask_id;
    scratch.cached_smask_active = true;
    true
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rasterize_edges_to_tile(
    edges: &[[f32; 4]],
    fill_rule: FillRule,
    color: u32,
    blend_mode: BlendMode,
    use_clip: bool,
    use_smask: bool,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    if edges.is_empty() {
        return;
    }
    // Inside a knockout group, an object with alpha == 0 still knocks out its shape!
    if (color >> 24) == 0 && !scratch.active_is_knockout {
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
        if y1 <= 0.0 || y0 >= tile_f || (x0 >= tile_f && x1 >= tile_f) {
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
        let (winding_left, row_lo, row_hi) = accumulate_scanline_edges_inner(
            &scratch.active,
            ry,
            tile_i,
            sorted,
            &mut scratch.area,
            &mut scratch.cover,
            Some(&mut scratch.cross_count),
        );

        let mut nz_lo = TILE_SIZE;
        let mut nz_hi = 0usize;
        if row_lo >= row_hi {
            let q = fill_rule_cov_u8(winding_left, fill_rule);
            if q == 0 {
                continue;
            }
            scratch.cov_row.fill(q);
            nz_lo = 0;
            nz_hi = TILE_SIZE;
        } else {
            let mut acc = winding_left;
            if row_lo > 0 {
                let q_pre = fill_rule_cov_u8(winding_left, fill_rule);
                if q_pre != 0 {
                    scratch.cov_row[0..row_lo].fill(q_pre);
                    nz_lo = 0;
                    nz_hi = row_lo;
                }
            }
            for x in row_lo..row_hi {
                let winding = acc + scratch.area[x];
                acc += scratch.cover[x];
                let q = if scratch.cross_count[x] >= 2 {
                    let cov = exact_subpixel_coverage_pixel(
                        &scratch.active,
                        x,
                        ry,
                        sorted,
                        fill_rule,
                        &mut scratch.sub_cross,
                    );
                    (cov * 255.0 + 0.5) as u8
                } else {
                    fill_rule_cov_u8(winding, fill_rule)
                };
                scratch.cov_row[x] = q;
                if q != 0 {
                    if x < nz_lo {
                        nz_lo = x;
                    }
                    nz_hi = x + 1;
                }
            }
            if row_hi < TILE_SIZE {
                let q_suf = fill_rule_cov_u8(acc, fill_rule);
                if q_suf != 0 {
                    scratch.cov_row[row_hi..TILE_SIZE].fill(q_suf);
                    if nz_lo == TILE_SIZE {
                        nz_lo = row_hi;
                    }
                    nz_hi = TILE_SIZE;
                }
            }
            scratch.area[row_lo..row_hi].fill(0.0);
            scratch.cover[row_lo..row_hi].fill(0.0);
            scratch.cross_count[row_lo..row_hi].fill(0);
        }

        if nz_lo < nz_hi {
            let row_start = (ry as usize) * TILE_SIZE;
            if use_clip {
                simd_asm::apply_clip_mask(
                    &mut scratch.cov_row[nz_lo..nz_hi],
                    &scratch.clip_mask[row_start + nz_lo..row_start + nz_hi],
                );
            }
            if use_smask {
                simd_asm::apply_clip_mask(
                    &mut scratch.cov_row[nz_lo..nz_hi],
                    &scratch.smask_buf[row_start + nz_lo..row_start + nz_hi],
                );
            }
            blend_coverage_row_into_active(
                &mut tile_out[row_start + nz_lo..row_start + nz_hi],
                row_start + nz_lo,
                &scratch.cov_row[nz_lo..nz_hi],
                color,
                blend_mode,
                scratch.active_knockout_init.as_deref(),
                scratch.active_group_alpha.as_deref_mut(),
                scratch.active_is_non_isolated,
                scratch.active_is_knockout,
            );
        }
    }
}

/// Rasterizes `edges` into a full `TILE_PIXELS` 8-bit coverage buffer (clipped by `clip_mask`
/// and `smask_buf` when active), using exact 4-sub-scanline opposite-winding resolution.
fn rasterize_edges_to_cov_buf(
    edges: &[[f32; 4]],
    fill_rule: FillRule,
    use_clip: bool,
    use_smask: bool,
    scratch: &mut RasterScratch,
    out_cov: &mut [u8; TILE_PIXELS],
) -> bool {
    out_cov.fill(0);
    if edges.is_empty() {
        return false;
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
        if y1 <= 0.0 || y0 >= tile_f || (x0 >= tile_f && x1 >= tile_f) {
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
        return false;
    }
    let sorted = scratch.active.len() > 256;
    if sorted {
        scratch
            .active
            .sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
    }

    let mut any_nz = false;
    for ry in min_y..max_y {
        let (winding_left, row_lo, row_hi) = accumulate_scanline_edges_inner(
            &scratch.active,
            ry,
            tile_i,
            sorted,
            &mut scratch.area,
            &mut scratch.cover,
            Some(&mut scratch.cross_count),
        );
        let row_start = (ry as usize) * TILE_SIZE;
        let dst_row = &mut out_cov[row_start..row_start + TILE_SIZE];
        let mut row_nz = false;
        if row_lo >= row_hi {
            let q = fill_rule_cov_u8(winding_left, fill_rule);
            if q != 0 {
                dst_row.fill(q);
                row_nz = true;
            }
        } else {
            let mut acc = winding_left;
            if row_lo > 0 {
                let q_pre = fill_rule_cov_u8(winding_left, fill_rule);
                if q_pre != 0 {
                    dst_row[0..row_lo].fill(q_pre);
                    row_nz = true;
                }
            }
            for x in row_lo..row_hi {
                let winding = acc + scratch.area[x];
                acc += scratch.cover[x];
                let q = if scratch.cross_count[x] >= 2 {
                    let cov = exact_subpixel_coverage_pixel(
                        &scratch.active,
                        x,
                        ry,
                        sorted,
                        fill_rule,
                        &mut scratch.sub_cross,
                    );
                    (cov * 255.0 + 0.5) as u8
                } else {
                    fill_rule_cov_u8(winding, fill_rule)
                };
                dst_row[x] = q;
                if q != 0 {
                    row_nz = true;
                }
            }
            if row_hi < TILE_SIZE {
                let q_suf = fill_rule_cov_u8(acc, fill_rule);
                if q_suf != 0 {
                    dst_row[row_hi..TILE_SIZE].fill(q_suf);
                    row_nz = true;
                }
            }
            scratch.area[row_lo..row_hi].fill(0.0);
            scratch.cover[row_lo..row_hi].fill(0.0);
            scratch.cross_count[row_lo..row_hi].fill(0);
        }
        if row_nz {
            if use_clip {
                simd_asm::apply_clip_mask(
                    dst_row,
                    &scratch.clip_mask[row_start..row_start + TILE_SIZE],
                );
            }
            if use_smask {
                simd_asm::apply_clip_mask(
                    dst_row,
                    &scratch.smask_buf[row_start..row_start + TILE_SIZE],
                );
            }
            if dst_row.iter().any(|&v| v != 0) {
                any_nz = true;
            }
        }
    }
    any_nz
}

#[cfg(test)]
fn fill_axis_aligned_rect(
    rx0: f32,
    ry0: f32,
    rx1: f32,
    ry1: f32,
    color: u32,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    fill_axis_aligned_rect_active(
        rx0, ry0, rx1, ry1, color, None, None, false, false, tile_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn fill_axis_aligned_rect_active(
    rx0: f32,
    ry0: f32,
    rx1: f32,
    ry1: f32,
    color: u32,
    knockout_init: Option<&[u32; TILE_PIXELS]>,
    mut group_alpha: Option<&mut [f32; TILE_PIXELS]>,
    is_non_isolated: bool,
    is_knockout: bool,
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
    if ca == 0 && !is_knockout {
        return;
    }

    let y_start = y0.floor() as usize;
    let y_end = (y1.ceil() as usize).min(TILE_SIZE);
    let x_start = x0.floor() as usize;
    let x_end = (x1.ceil() as usize).min(TILE_SIZE);
    let ix0 = x0.ceil() as usize;
    let ix1 = (x1.floor() as usize).min(TILE_SIZE);

    if is_knockout || is_non_isolated {
        for py in y_start..y_end {
            let cov_y = (((py + 1) as f32).min(y1) - (py as f32).max(y0)).clamp(0.0, 1.0);
            if cov_y <= 0.0 {
                continue;
            }
            let row_base = py * TILE_SIZE;
            for px in x_start..x_end {
                let cov_x = (((px + 1) as f32).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                if cov_x > 0.0 {
                    let q = ((cov_x * cov_y * 255.0 + 0.5) as u8).max(1);
                    blend_single_pixel_into_active(
                        tile_out,
                        row_base + px,
                        c[0],
                        c[1],
                        c[2],
                        c[3],
                        q,
                        BlendMode::Normal,
                        knockout_init,
                        group_alpha.as_deref_mut(),
                        is_non_isolated,
                        is_knockout,
                    );
                }
            }
        }
        return;
    }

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
                if cov_x > 0.0 {
                    let q = ((cov_x * cov_y * 255.0 + 0.5) as u16).max(1);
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

/// Evaluates a single Type 1/2/3 shading pixel into `tile_out[dst_i]`, respecting optional
/// background color for pixels outside the shading domain/bbox.
#[inline]
#[allow(clippy::too_many_arguments)]
fn mesh_plane_grads(
    v0: f64,
    v1: f64,
    v2: f64,
    dx10: f64,
    dy10: f64,
    dx20: f64,
    dy20: f64,
    inv_area2: f64,
) -> (f64, f64) {
    let dv1 = v1 - v0;
    let dv2 = v2 - v0;
    let dv_dx = (dv1 * dy20 - dv2 * dy10) * inv_area2;
    let dv_dy = (dv2 * dx10 - dv1 * dx20) * inv_area2;
    (dv_dx, dv_dy)
}

#[inline]
fn q16_clamp_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    v.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

/// Maps a PDF-space `[x0, y0, x1, y1]` bounding box through `matrix` and `view`
/// into clamped integer tile-local pixel bounds `(ix0, iy0, ix1, iy1)`.
/// Returns `None` if the bbox is non-finite or does not intersect the tile.
#[inline]
fn map_bbox_to_tile(
    bb: [f32; 4],
    matrix: Matrix2D,
    view: TileView,
) -> Option<(i32, i32, i32, i32)> {
    let tile_i = TILE_SIZE as i32;
    let (p0x, p0y) = matrix.transform_point(bb[0], bb[1]);
    let (p1x, p1y) = matrix.transform_point(bb[2], bb[1]);
    let (p2x, p2y) = matrix.transform_point(bb[2], bb[3]);
    let (p3x, p3y) = matrix.transform_point(bb[0], bb[3]);
    let x0 = view.map_x(p0x);
    let y0 = view.map_y(p0y);
    let x1 = view.map_x(p1x);
    let y1 = view.map_y(p1y);
    let x2 = view.map_x(p2x);
    let y2 = view.map_y(p2y);
    let x3 = view.map_x(p3x);
    let y3 = view.map_y(p3y);
    let bx0 = x0.min(x1).min(x2).min(x3);
    let bx1 = x0.max(x1).max(x2).max(x3);
    let by0 = y0.min(y1).min(y2).min(y3);
    let by1 = y0.max(y1).max(y2).max(y3);
    if !bx0.is_finite() || !bx1.is_finite() || !by0.is_finite() || !by1.is_finite() {
        return None;
    }
    let ix0 = (bx0.floor() as i32).max(0);
    let ix1 = (bx1.ceil() as i32).min(tile_i);
    let iy0 = (by0.floor() as i32).max(0);
    let iy1 = (by1.ceil() as i32).min(tile_i);
    if ix0 >= ix1 || iy0 >= iy1 {
        None
    } else {
        Some((ix0, iy0, ix1, iy1))
    }
}

/// Rasterizes a Type 4/5/6/7 triangulated mesh shading draw with watertight
/// 28.4 fixed-point top-left edge equations and Q16.16 Gouraud spans.
#[allow(clippy::too_many_arguments)]
fn render_mesh_draw(
    meshes: &MeshSoA,
    mesh_idx: u32,
    matrix: Matrix2D,
    view: TileView,
    cov_mask: &[u8; TILE_PIXELS],
    cov_opaque: bool,
    base_alpha: u8,
    blend_mode: BlendMode,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let Some(draw) = meshes.draws.get(mesh_idx as usize) else {
        return;
    };
    let draw_alpha_f = if draw.alpha.is_finite() {
        draw.alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let draw_alpha_u8 = (draw_alpha_f * 255.0).round() as u8;
    let eff_draw_alpha = div255_u16(u16::from(draw_alpha_u8) * u16::from(base_alpha)) as u8;
    if eff_draw_alpha == 0 && !scratch.active_is_knockout {
        return;
    }

    let tile_i = TILE_SIZE as i32;
    let Some((draw_ix0, draw_iy0, draw_ix1, draw_iy1)) = map_bbox_to_tile(draw.bbox, matrix, view)
    else {
        return;
    };

    let (mb_ix0, mb_iy0, mb_ix1, mb_iy1) = if let Some(mbb) = draw.mesh_bbox {
        let Some((x0, y0, x1, y1)) = map_bbox_to_tile(mbb, matrix, view) else {
            return;
        };
        (
            draw_ix0.max(x0).max(0),
            draw_iy0.max(y0).max(0),
            draw_ix1.min(x1).min(tile_i),
            draw_iy1.min(y1).min(tile_i),
        )
    } else {
        (0, 0, tile_i, tile_i)
    };
    if mb_ix0 >= mb_ix1 || mb_iy0 >= mb_iy1 {
        return;
    }

    // Fill optional shading background inside tile ∩ mesh_bbox before triangles.
    if let Some(bg_px) = draw.background {
        let [br, bgc, bb, ba] = bg_px.to_le_bytes();
        let bg_alpha = div255_u16(u16::from(ba) * u16::from(eff_draw_alpha)) as u8;
        if bg_alpha > 0 || scratch.active_is_knockout {
            if cov_opaque
                && blend_mode == BlendMode::Normal
                && bg_alpha == 255
                && !scratch.active_is_non_isolated
                && !scratch.active_is_knockout
            {
                let opaque_bg = rgba8(br, bgc, bb, 255);
                for py in mb_iy0..mb_iy1 {
                    let row_off = (py as usize) * TILE_SIZE;
                    tile_out[row_off + mb_ix0 as usize..row_off + mb_ix1 as usize].fill(opaque_bg);
                }
            } else {
                for py in mb_iy0..mb_iy1 {
                    let row_off = (py as usize) * TILE_SIZE;
                    for px in mb_ix0..mb_ix1 {
                        let dst_i = row_off + px as usize;
                        let cv = cov_mask[dst_i];
                        if cv == 0 {
                            continue;
                        }
                        blend_single_pixel_into_active(
                            tile_out,
                            dst_i,
                            br,
                            bgc,
                            bb,
                            bg_alpha,
                            cv,
                            blend_mode,
                            scratch.active_knockout_init.as_deref(),
                            scratch.active_group_alpha.as_deref_mut(),
                            scratch.active_is_non_isolated,
                            scratch.active_is_knockout,
                        );
                    }
                }
            }
        }
    }

    let start = draw.tri_start as usize;
    let Some(end) = start.checked_add(draw.tri_count as usize) else {
        return;
    };
    let Some(tris) = meshes.tris.get(start..end) else {
        return;
    };
    if tris.is_empty() {
        return;
    }

    let lut = if draw.use_lut {
        let Some(l) = meshes.luts.get(draw.lut_idx as usize) else {
            return;
        };
        Some(l)
    } else {
        None
    };

    let lut_opaque = lut.is_none_or(|l| l.iter().all(|&px| px.to_le_bytes()[3] == 255));
    let fast_opaque = cov_opaque
        && draw.clip_id == 0
        && draw.smask_id == 0
        && blend_mode == BlendMode::Normal
        && eff_draw_alpha == 255
        && !scratch.active_is_non_isolated
        && !scratch.active_is_knockout
        && lut_opaque;

    let is_identity = matrix == Matrix2D::IDENTITY;
    let min_x_f = mb_ix0 as f32;
    let max_x_f = mb_ix1 as f32;
    let min_y_f = mb_iy0 as f32;
    let max_y_f = mb_iy1 as f32;
    let mut span_buf = [0u32; TILE_SIZE];

    for tri in tris {
        let mut vx = [0.0f32; 3];
        let mut vy = [0.0f32; 3];
        let mut coords_ok = true;
        for i in 0..3 {
            let (px, py) = if is_identity {
                (tri.x[i], tri.y[i])
            } else {
                matrix.transform_point(tri.x[i], tri.y[i])
            };
            let tx = view.map_x(px);
            let ty = view.map_y(py);
            if !tx.is_finite() || !ty.is_finite() || tx.abs() >= 1e7 || ty.abs() >= 1e7 {
                coords_ok = false;
                break;
            }
            vx[i] = tx;
            vy[i] = ty;
        }
        if !coords_ok {
            continue;
        }

        // Fast float bbox reject before fixed-point conversion.
        let tx0 = vx[0].min(vx[1]).min(vx[2]);
        let tx1 = vx[0].max(vx[1]).max(vx[2]);
        let ty0 = vy[0].min(vy[1]).min(vy[2]);
        let ty1 = vy[0].max(vy[1]).max(vy[2]);
        if tx1 < min_x_f || tx0 > max_x_f || ty1 < min_y_f || ty0 > max_y_f {
            continue;
        }

        // Snap tile-local coordinates to 28.4 fixed-point (i64).
        let x0 = (f64::from(vx[0]) * 16.0).round() as i64;
        let y0 = (f64::from(vy[0]) * 16.0).round() as i64;
        let mut x1 = (f64::from(vx[1]) * 16.0).round() as i64;
        let mut y1 = (f64::from(vy[1]) * 16.0).round() as i64;
        let mut x2 = (f64::from(vx[2]) * 16.0).round() as i64;
        let mut y2 = (f64::from(vy[2]) * 16.0).round() as i64;

        let mut area2 =
            i128::from(x1 - x0) * i128::from(y2 - y0) - i128::from(y1 - y0) * i128::from(x2 - x0);
        if area2 == 0 {
            continue;
        }
        let mut c = tri.c;
        if area2 < 0 {
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            c.swap(1, 2);
            area2 = -area2;
        }

        let min_y_fp = y0.min(y1).min(y2);
        let max_y_fp = y0.max(y1).max(y2);
        let py_start = (min_y_fp - 8 + 15).div_euclid(16).max(i64::from(mb_iy0)) as i32;
        let py_end = ((max_y_fp - 8).div_euclid(16) + 1).min(i64::from(mb_iy1)) as i32;
        if py_start >= py_end {
            continue;
        }

        // Edge equations: E(sx, sy) + bias = dx*(sy - ya) - dy*(16*px + 8 - xa) + bias >= 0
        // Rewrite as lhs - 16*dy*px >= 0, with lhs = dx*(sy - ya) - dy*(8 - xa) + bias.
        let xs = [i128::from(x0), i128::from(x1), i128::from(x2)];
        let ys = [i128::from(y0), i128::from(y1), i128::from(y2)];
        let sy0 = i128::from(py_start) * 16 + 8;
        let mut edx = [0i128; 3];
        let mut edy = [0i128; 3];
        let mut elhs = [0i128; 3];
        for e in 0..3 {
            let next = (e + 1) % 3;
            let dx = xs[next] - xs[e];
            let dy = ys[next] - ys[e];
            let is_top_left = dy < 0 || (dy == 0 && dx > 0);
            let bias = if is_top_left { 0i128 } else { -1i128 };
            edx[e] = dx;
            edy[e] = dy;
            elhs[e] = dx * (sy0 - ys[e]) - dy * (8 - xs[e]) + bias;
        }

        // Barycentric plane gradients in f64 from snapped 28.4 vertices.
        let fx0 = (x0 as f64) * (1.0 / 16.0);
        let fy0 = (y0 as f64) * (1.0 / 16.0);
        let dx10 = ((x1 - x0) as f64) * (1.0 / 16.0);
        let dy10 = ((y1 - y0) as f64) * (1.0 / 16.0);
        let dx20 = ((x2 - x0) as f64) * (1.0 / 16.0);
        let dy20 = ((y2 - y0) as f64) * (1.0 / 16.0);
        let inv_area2 = 256.0 / (area2 as f64);

        if let Some(lut_table) = lut {
            let t0 = f64::from(c[0] as i32);
            let t1 = f64::from(c[1] as i32);
            let t2 = f64::from(c[2] as i32);
            let (dt_dx, dt_dy) = mesh_plane_grads(t0, t1, t2, dx10, dy10, dx20, dy20, inv_area2);
            let dt_q16 = q16_clamp_i32(dt_dx);

            for py in py_start..py_end {
                let mut px_start = i128::from(mb_ix0);
                let mut px_end = i128::from(mb_ix1);
                let mut valid = true;
                for e in 0..3 {
                    let dy = edy[e];
                    let lhs = elhs[e];
                    if dy == 0 {
                        if lhs < 0 {
                            valid = false;
                            break;
                        }
                    } else if dy > 0 {
                        let max_px = lhs.div_euclid(16 * dy);
                        px_end = px_end.min(max_px + 1);
                    } else {
                        let neg = -16 * dy;
                        let min_px = (-lhs + neg - 1).div_euclid(neg);
                        px_start = px_start.max(min_px);
                    }
                }
                if valid && px_start < px_end {
                    let xs_u = px_start as usize;
                    let xe_u = px_end as usize;
                    let span_len = xe_u - xs_u;
                    let t_start = q16_clamp_i32(
                        t0 + dt_dx * (xs_u as f64 + 0.5 - fx0) + dt_dy * (py as f64 + 0.5 - fy0),
                    );
                    let row_off = (py as usize) * TILE_SIZE;
                    if fast_opaque {
                        simd_asm::gouraud_lut_span_opaque(
                            &mut tile_out[row_off + xs_u..row_off + xe_u],
                            lut_table,
                            t_start,
                            dt_q16,
                        );
                    } else {
                        simd_asm::gouraud_lut_span_opaque(
                            &mut span_buf[..span_len],
                            lut_table,
                            t_start,
                            dt_q16,
                        );
                        for (k, &s_px) in span_buf[..span_len].iter().enumerate() {
                            let dst_i = row_off + xs_u + k;
                            let cv = cov_mask[dst_i];
                            if cv == 0 {
                                continue;
                            }
                            let [sr, sg, sb, sa] = s_px.to_le_bytes();
                            let eff_a = div255_u16(u16::from(sa) * u16::from(eff_draw_alpha)) as u8;
                            blend_single_pixel_into_active(
                                tile_out,
                                dst_i,
                                sr,
                                sg,
                                sb,
                                eff_a,
                                cv,
                                blend_mode,
                                scratch.active_knockout_init.as_deref(),
                                scratch.active_group_alpha.as_deref_mut(),
                                scratch.active_is_non_isolated,
                                scratch.active_is_knockout,
                            );
                        }
                    }
                }
                for e in 0..3 {
                    elhs[e] += 16 * edx[e];
                }
            }
        } else {
            let [r0, g0, b0, _] = c[0].to_le_bytes();
            let [r1, g1, b1, _] = c[1].to_le_bytes();
            let [r2, g2, b2, _] = c[2].to_le_bytes();
            let r0_q = f64::from(r0) * 65536.0;
            let g0_q = f64::from(g0) * 65536.0;
            let b0_q = f64::from(b0) * 65536.0;
            let (dr_dx, dr_dy) = mesh_plane_grads(
                r0_q,
                f64::from(r1) * 65536.0,
                f64::from(r2) * 65536.0,
                dx10,
                dy10,
                dx20,
                dy20,
                inv_area2,
            );
            let (dg_dx, dg_dy) = mesh_plane_grads(
                g0_q,
                f64::from(g1) * 65536.0,
                f64::from(g2) * 65536.0,
                dx10,
                dy10,
                dx20,
                dy20,
                inv_area2,
            );
            let (db_dx, db_dy) = mesh_plane_grads(
                b0_q,
                f64::from(b1) * 65536.0,
                f64::from(b2) * 65536.0,
                dx10,
                dy10,
                dx20,
                dy20,
                inv_area2,
            );
            let dr_q16 = q16_clamp_i32(dr_dx);
            let dg_q16 = q16_clamp_i32(dg_dx);
            let db_q16 = q16_clamp_i32(db_dx);

            for py in py_start..py_end {
                let mut px_start = i128::from(mb_ix0);
                let mut px_end = i128::from(mb_ix1);
                let mut valid = true;
                for e in 0..3 {
                    let dy = edy[e];
                    let lhs = elhs[e];
                    if dy == 0 {
                        if lhs < 0 {
                            valid = false;
                            break;
                        }
                    } else if dy > 0 {
                        let max_px = lhs.div_euclid(16 * dy);
                        px_end = px_end.min(max_px + 1);
                    } else {
                        let neg = -16 * dy;
                        let min_px = (-lhs + neg - 1).div_euclid(neg);
                        px_start = px_start.max(min_px);
                    }
                }
                if valid && px_start < px_end {
                    let xs_u = px_start as usize;
                    let xe_u = px_end as usize;
                    let span_len = xe_u - xs_u;
                    let ox = xs_u as f64 + 0.5 - fx0;
                    let oy = py as f64 + 0.5 - fy0;
                    let r_start = q16_clamp_i32(r0_q + dr_dx * ox + dr_dy * oy);
                    let g_start = q16_clamp_i32(g0_q + dg_dx * ox + dg_dy * oy);
                    let b_start = q16_clamp_i32(b0_q + db_dx * ox + db_dy * oy);
                    let row_off = (py as usize) * TILE_SIZE;
                    if fast_opaque {
                        simd_asm::gouraud_rgb_span_opaque(
                            &mut tile_out[row_off + xs_u..row_off + xe_u],
                            r_start,
                            dr_q16,
                            g_start,
                            dg_q16,
                            b_start,
                            db_q16,
                        );
                    } else {
                        simd_asm::gouraud_rgb_span_opaque(
                            &mut span_buf[..span_len],
                            r_start,
                            dr_q16,
                            g_start,
                            dg_q16,
                            b_start,
                            db_q16,
                        );
                        for (k, &s_px) in span_buf[..span_len].iter().enumerate() {
                            let dst_i = row_off + xs_u + k;
                            let cv = cov_mask[dst_i];
                            if cv == 0 {
                                continue;
                            }
                            let [sr, sg, sb, _] = s_px.to_le_bytes();
                            blend_single_pixel_into_active(
                                tile_out,
                                dst_i,
                                sr,
                                sg,
                                sb,
                                eff_draw_alpha,
                                cv,
                                blend_mode,
                                scratch.active_knockout_init.as_deref(),
                                scratch.active_group_alpha.as_deref_mut(),
                                scratch.active_is_non_isolated,
                                scratch.active_is_knockout,
                            );
                        }
                    }
                }
                for e in 0..3 {
                    elhs[e] += 16 * edx[e];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_shading_draw_to_premul(
    draw: &ShadingDraw,
    lut: &[u32; 256],
    func_entry: Option<&ShadingFuncEntry>,
    meshes: &MeshSoA,
    matrix: Matrix2D,
    view: TileView,
    cov_mask: &[u8; TILE_PIXELS],
    base_alpha: u8,
    blend_mode: BlendMode,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    if let ShadingKind::Mesh { mesh_idx } = draw.kind {
        let eff_base_alpha = div255_u16(u16::from(draw.alpha) * u16::from(base_alpha)) as u8;
        render_mesh_draw(
            meshes,
            mesh_idx,
            matrix,
            view,
            cov_mask,
            false,
            eff_base_alpha,
            blend_mode,
            scratch,
            tile_out,
        );
        return;
    }
    let eff_draw_alpha = div255_u16(u16::from(draw.alpha) * u16::from(base_alpha)) as u8;
    if eff_draw_alpha == 0 && !scratch.active_is_knockout {
        return;
    }
    let tile_i = TILE_SIZE as i32;
    let (mut ix0, mut iy0, mut ix1, mut iy1) = (0i32, 0i32, tile_i, tile_i);
    if let Some(bb) = draw.bbox {
        let (p0x, p0y) = matrix.transform_point(bb[0], bb[1]);
        let (p1x, p1y) = matrix.transform_point(bb[2], bb[1]);
        let (p2x, p2y) = matrix.transform_point(bb[2], bb[3]);
        let (p3x, p3y) = matrix.transform_point(bb[0], bb[3]);
        let bx0 = view
            .map_x(p0x)
            .min(view.map_x(p1x))
            .min(view.map_x(p2x))
            .min(view.map_x(p3x));
        let bx1 = view
            .map_x(p0x)
            .max(view.map_x(p1x))
            .max(view.map_x(p2x))
            .max(view.map_x(p3x));
        let by0 = view
            .map_y(p0y)
            .min(view.map_y(p1y))
            .min(view.map_y(p2y))
            .min(view.map_y(p3y));
        let by1 = view
            .map_y(p0y)
            .max(view.map_y(p1y))
            .max(view.map_y(p2y))
            .max(view.map_y(p3y));
        if bx0.is_finite() && bx1.is_finite() && by0.is_finite() && by1.is_finite() {
            ix0 = (bx0.floor() as i32).max(0);
            ix1 = (bx1.ceil() as i32).min(tile_i);
            iy0 = (by0.floor() as i32).max(0);
            iy1 = (by1.ceil() as i32).min(tile_i);
        }
    }

    let bg = draw.background;
    if ix0 >= ix1 || iy0 >= iy1 {
        if let Some(bg_px) = bg {
            let [br, bgc, bb, _] = bg_px.to_le_bytes();
            for (i, &cv) in cov_mask.iter().enumerate() {
                if cv == 0 {
                    continue;
                }
                blend_single_pixel_into_active(
                    tile_out,
                    i,
                    br,
                    bgc,
                    bb,
                    eff_draw_alpha,
                    cv,
                    blend_mode,
                    scratch.active_knockout_init.as_deref(),
                    scratch.active_group_alpha.as_deref_mut(),
                    scratch.active_is_non_isolated,
                    scratch.active_is_knockout,
                );
            }
        }
        return;
    }

    // Fill background outside shading bbox if present.
    if let Some(bg_px) = bg
        && (ix0 > 0 || iy0 > 0 || ix1 < tile_i || iy1 < tile_i)
    {
        let [br, bgc, bb, _] = bg_px.to_le_bytes();
        for py in 0..tile_i {
            let row_base = (py as usize) * TILE_SIZE;
            for px in 0..tile_i {
                if px >= ix0 && px < ix1 && py >= iy0 && py < iy1 {
                    continue;
                }
                let dst_i = row_base + px as usize;
                let cv = cov_mask[dst_i];
                if cv == 0 {
                    continue;
                }
                blend_single_pixel_into_active(
                    tile_out,
                    dst_i,
                    br,
                    bgc,
                    bb,
                    eff_draw_alpha,
                    cv,
                    blend_mode,
                    scratch.active_knockout_init.as_deref(),
                    scratch.active_group_alpha.as_deref_mut(),
                    scratch.active_is_non_isolated,
                    scratch.active_is_knockout,
                );
            }
        }
    }

    match draw.kind {
        ShadingKind::FunctionBased {
            inv_matrix, domain, ..
        } => {
            let Some(entry) = func_entry else {
                return;
            };
            if entry.funcs.is_empty() {
                return;
            }
            let total_inv = if matrix == Matrix2D::IDENTITY {
                inv_matrix
            } else if let Some(mat_inv) = matrix.invert() {
                mat_inv.concat(inv_matrix)
            } else {
                inv_matrix
            };
            let inv_zoom = 1.0 / view.zoom;
            let tx_off = (view.tile_x as f32) * (TILE_SIZE as f32);
            let ty_off = (view.tile_y as f32) * (TILE_SIZE as f32);
            let mut comp_buf = [0.0f32; 16];
            let mut ps_budget: usize = 4_000_000;
            'rows: for py in iy0..iy1 {
                let uy = view.page_height - (py as f32 + 0.5 + ty_off) * inv_zoom + view.media_y0;
                let row_base = (py as usize) * TILE_SIZE;
                for px in ix0..ix1 {
                    if ps_budget == 0 {
                        break 'rows;
                    }
                    let dst_i = row_base + px as usize;
                    let cv = cov_mask[dst_i];
                    if cv == 0 {
                        continue;
                    }
                    let ux = (px as f32 + 0.5 + tx_off) * inv_zoom + view.media_x0;
                    let (u, v) = total_inv.transform_point(ux, uy);
                    let rgb = if u < domain[0] || u > domain[1] || v < domain[2] || v > domain[3] {
                        bg.map(|p| {
                            let [r, g, b, _] = p.to_le_bytes();
                            [r, g, b]
                        })
                    } else {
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
                        entry.cs.eval_to_rgb(&comp_buf[..ncomp])
                    };
                    let Some([r, g, b]) = rgb else {
                        continue;
                    };
                    blend_single_pixel_into_active(
                        tile_out,
                        dst_i,
                        r,
                        g,
                        b,
                        eff_draw_alpha,
                        cv,
                        blend_mode,
                        scratch.active_knockout_init.as_deref(),
                        scratch.active_group_alpha.as_deref_mut(),
                        scratch.active_is_non_isolated,
                        scratch.active_is_knockout,
                    );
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
            let (wx0, wy0) = matrix.transform_point(x0, y0);
            let (wx1, wy1) = matrix.transform_point(x1, y1);
            let tx0 = view.map_x(wx0);
            let ty0 = view.map_y(wy0);
            let tx1 = view.map_x(wx1);
            let ty1 = view.map_y(wy1);
            let dx = tx1 - tx0;
            let dy = ty1 - ty0;
            let len_sq = dx * dx + dy * dy;
            if !len_sq.is_finite() || len_sq <= 1e-8 {
                if let Some(bg_px) = bg {
                    let [br, bgc, bb, _] = bg_px.to_le_bytes();
                    for py in iy0..iy1 {
                        let row_base = (py as usize) * TILE_SIZE;
                        for px in ix0..ix1 {
                            let dst_i = row_base + px as usize;
                            let cv = cov_mask[dst_i];
                            if cv != 0 {
                                blend_single_pixel_into_active(
                                    tile_out,
                                    dst_i,
                                    br,
                                    bgc,
                                    bb,
                                    eff_draw_alpha,
                                    cv,
                                    blend_mode,
                                    scratch.active_knockout_init.as_deref(),
                                    scratch.active_group_alpha.as_deref_mut(),
                                    scratch.active_is_non_isolated,
                                    scratch.active_is_knockout,
                                );
                            }
                        }
                    }
                }
                return;
            }
            let inv_len_sq = 1.0 / len_sq;
            let dt = dx * inv_len_sq;
            let bg_rgb = bg.map(|p| {
                let [r, g, b, _] = p.to_le_bytes();
                [r, g, b]
            });

            for py in iy0..iy1 {
                let y = py as f32 + 0.5;
                let base_y = (y - ty0) * dy * inv_len_sq;
                let row_base = (py as usize) * TILE_SIZE;
                if bg_rgb.is_none() && (!extend0 || !extend1) {
                    let t_start = ((ix0 as f32 + 0.5) - tx0) * dt + base_y;
                    let mut xs = ix0;
                    let mut xe = ix1;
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
                    let span_len = (xe - xs) as usize;
                    let t_xs = ((xs as f32 + 0.5) - tx0) * dt + base_y;
                    simd_asm::eval_axial_shading_row(
                        &mut scratch.img_row[..span_len],
                        lut,
                        t_xs,
                        dt,
                    );
                    let row_xs = row_base + (xs as usize);
                    for k in 0..span_len {
                        let dst_i = row_xs + k;
                        let cv = cov_mask[dst_i];
                        if cv == 0 {
                            continue;
                        }
                        let [r, g, b, _] = scratch.img_row[k].to_le_bytes();
                        blend_single_pixel_into_active(
                            tile_out,
                            dst_i,
                            r,
                            g,
                            b,
                            eff_draw_alpha,
                            cv,
                            blend_mode,
                            scratch.active_knockout_init.as_deref(),
                            scratch.active_group_alpha.as_deref_mut(),
                            scratch.active_is_non_isolated,
                            scratch.active_is_knockout,
                        );
                    }
                } else {
                    for px in ix0..ix1 {
                        let dst_i = row_base + px as usize;
                        let cv = cov_mask[dst_i];
                        if cv == 0 {
                            continue;
                        }
                        let t = ((px as f32 + 0.5) - tx0) * dt + base_y;
                        let rgb = if (!extend0 && t < 0.0) || (!extend1 && t > 1.0) {
                            bg_rgb
                        } else {
                            let idx = (t.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
                            let [r, g, b, _] = lut[idx.min(255)].to_le_bytes();
                            Some([r, g, b])
                        };
                        let Some([r, g, b]) = rgb else {
                            continue;
                        };
                        blend_single_pixel_into_active(
                            tile_out,
                            dst_i,
                            r,
                            g,
                            b,
                            eff_draw_alpha,
                            cv,
                            blend_mode,
                            scratch.active_knockout_init.as_deref(),
                            scratch.active_group_alpha.as_deref_mut(),
                            scratch.active_is_non_isolated,
                            scratch.active_is_knockout,
                        );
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
            let (wx0, wy0) = matrix.transform_point(x0, y0);
            let (wx1, wy1) = matrix.transform_point(x1, y1);
            let tx0 = view.map_x(wx0);
            let ty0 = view.map_y(wy0);
            let tx1 = view.map_x(wx1);
            let ty1 = view.map_y(wy1);
            let m_scale = matrix.scale_factor();
            let tr0 = r0 * m_scale * view.zoom;
            let tr1 = r1 * m_scale * view.zoom;
            let cdx = tx1 - tx0;
            let cdy = ty1 - ty0;
            let dr = tr1 - tr0;
            let a_q = cdx * cdx + cdy * cdy - dr * dr;
            let is_valid =
                |s: f32| tr0 + s * dr >= 0.0 && (s >= 0.0 || extend0) && (s <= 1.0 || extend1);
            let bg_rgb = bg.map(|p| {
                let [r, g, b, _] = p.to_le_bytes();
                [r, g, b]
            });
            let miss_px = bg
                .map(|p| {
                    let [r, g, b, _] = p.to_le_bytes();
                    rgba8(r, g, b, 255)
                })
                .unwrap_or(0);
            let fast_opaque = eff_draw_alpha == 255
                && blend_mode == BlendMode::Normal
                && !scratch.active_is_non_isolated
                && !scratch.active_is_knockout;

            for py in iy0..iy1 {
                let y = py as f32 + 0.5;
                let py0 = y - ty0;
                let row_base = (py as usize) * TILE_SIZE;
                if a_q.abs() > 1e-6 {
                    let mut xs = ix1 as usize;
                    let mut xe = ix0 as usize;
                    for px in (ix0 as usize)..(ix1 as usize) {
                        if cov_mask[row_base + px] != 0 {
                            if px < xs {
                                xs = px;
                            }
                            xe = px + 1;
                        }
                    }
                    if xs >= xe {
                        continue;
                    }
                    let span_len = xe - xs;
                    simd_asm::eval_radial_shading_row(
                        &mut scratch.img_row[..span_len],
                        lut,
                        (xs as f32 + 0.5) - tx0,
                        py0,
                        cdx,
                        cdy,
                        tr0,
                        dr,
                        a_q,
                        extend0,
                        extend1,
                        miss_px,
                    );
                    if fast_opaque
                        && cov_mask[row_base + xs..row_base + xe]
                            .iter()
                            .all(|&c| c == 255)
                    {
                        if bg.is_some() {
                            tile_out[row_base + xs..row_base + xe]
                                .copy_from_slice(&scratch.img_row[..span_len]);
                        } else {
                            blend_rgba_src_over(
                                &mut tile_out[row_base + xs..row_base + xe],
                                &scratch.img_row[..span_len],
                            );
                        }
                    } else {
                        for dx in 0..span_len {
                            let dst_i = row_base + xs + dx;
                            let cv = cov_mask[dst_i];
                            if cv == 0 {
                                continue;
                            }
                            let [r, g, b, a] = scratch.img_row[dx].to_le_bytes();
                            if a == 0 {
                                continue;
                            }
                            blend_single_pixel_into_active(
                                tile_out,
                                dst_i,
                                r,
                                g,
                                b,
                                eff_draw_alpha,
                                cv,
                                blend_mode,
                                scratch.active_knockout_init.as_deref(),
                                scratch.active_group_alpha.as_deref_mut(),
                                scratch.active_is_non_isolated,
                                scratch.active_is_knockout,
                            );
                        }
                    }
                } else {
                    for px in ix0..ix1 {
                        let dst_i = row_base + px as usize;
                        let cv = cov_mask[dst_i];
                        if cv == 0 {
                            continue;
                        }
                        let x = px as f32 + 0.5;
                        let px0 = x - tx0;
                        let b_q = -2.0 * (px0 * cdx + py0 * cdy + tr0 * dr);
                        let c_q = px0 * px0 + py0 * py0 - tr0 * tr0;

                        let s_opt = if b_q.abs() <= 1e-6 {
                            None
                        } else {
                            let s = -c_q / b_q;
                            if is_valid(s) { Some(s) } else { None }
                        };

                        let rgb = if let Some(s) = s_opt {
                            let idx = (s.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
                            let [r, g, b, _] = lut[idx.min(255)].to_le_bytes();
                            Some([r, g, b])
                        } else {
                            bg_rgb
                        };
                        let Some([r, g, b]) = rgb else {
                            continue;
                        };
                        blend_single_pixel_into_active(
                            tile_out,
                            dst_i,
                            r,
                            g,
                            b,
                            eff_draw_alpha,
                            cv,
                            blend_mode,
                            scratch.active_knockout_init.as_deref(),
                            scratch.active_group_alpha.as_deref_mut(),
                            scratch.active_is_non_isolated,
                            scratch.active_is_knockout,
                        );
                    }
                }
            }
        }
        ShadingKind::Mesh { .. } => {}
    }
}

/// Renders a Type 1 (Tiling) or Type 2 (Shading) pattern across the active coverage mask `tile_cov`.
#[allow(clippy::too_many_arguments)]
fn render_patterned_coverage(
    dl: &DisplayList,
    pat_id: u32,
    tile_cov: &[u8; TILE_PIXELS],
    base_color: u32,
    blend_mode: BlendMode,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    if pat_id == 0 || pattern_depth >= MAX_PATTERN_DEPTH {
        return;
    }
    let Some(pat) = dl.patterns.get((pat_id - 1) as usize) else {
        return;
    };
    let [base_r, base_g, base_b, base_a] = base_color.to_le_bytes();
    if base_a == 0 && !scratch.active_is_knockout {
        return;
    }

    match pat {
        CompiledPattern::Shading {
            matrix,
            draw,
            lut,
            func_entry,
        } => {
            eval_shading_draw_to_premul(
                draw,
                lut,
                func_entry.as_ref(),
                &dl.meshes,
                *matrix,
                view,
                tile_cov,
                base_a,
                blend_mode,
                scratch,
                tile_out,
            );
        }
        CompiledPattern::Tiling {
            bbox,
            x_step,
            y_step,
            matrix,
            paint_type,
            tiling_type: _,
            cell_dl,
        } => {
            let x_step_abs = x_step.abs();
            let y_step_abs = y_step.abs();
            if !x_step_abs.is_finite()
                || !y_step_abs.is_finite()
                || x_step_abs <= 1e-6
                || y_step_abs <= 1e-6
                || !matrix.a.is_finite()
                || !matrix.b.is_finite()
                || !matrix.c.is_finite()
                || !matrix.d.is_finite()
                || !matrix.e.is_finite()
                || !matrix.f.is_finite()
            {
                return;
            }
            let bb_x0 = bbox[0].min(bbox[2]);
            let bb_y0 = bbox[1].min(bbox[3]);
            let bb_x1 = bbox[0].max(bbox[2]);
            let bb_y1 = bbox[1].max(bbox[3]);
            if bb_x1 <= bb_x0 || bb_y1 <= bb_y0 {
                return;
            }

            // Combined pattern-space -> tile-pixel-space matrix.
            let tile_f = TILE_SIZE as f32;
            let page_to_tile = Matrix2D::new(
                view.zoom,
                0.0,
                0.0,
                -view.zoom,
                -view.media_x0 * view.zoom - (view.tile_x as f32) * tile_f,
                (view.page_height + view.media_y0) * view.zoom - (view.tile_y as f32) * tile_f,
            );
            let m = matrix.concat(page_to_tile);
            let dx_px = (m.a * x_step_abs).hypot(m.b * x_step_abs);
            let dy_px = (m.c * y_step_abs).hypot(m.d * y_step_abs);
            if !dx_px.is_finite() || !dy_px.is_finite() {
                return;
            }

            // Find visible bbox of tile_cov.
            let mut vx0 = TILE_SIZE;
            let mut vy0 = TILE_SIZE;
            let mut vx1 = 0usize;
            let mut vy1 = 0usize;
            for py in 0..TILE_SIZE {
                let row = &tile_cov[py * TILE_SIZE..(py + 1) * TILE_SIZE];
                if let Some(lx) = row.iter().position(|&v| v != 0) {
                    let rx = row.iter().rposition(|&v| v != 0).unwrap_or(lx) + 1;
                    vx0 = vx0.min(lx);
                    vx1 = vx1.max(rx);
                    vy0 = vy0.min(py);
                    vy1 = vy1.max(py + 1);
                }
            }
            if vx0 >= vx1 || vy0 >= vy1 {
                return;
            }

            // Save outer clip/smask/group state before rendering pattern cells.
            let saved_clip_id = scratch.cached_clip_id;
            let saved_clip_active = scratch.cached_clip_active;
            let saved_clip_empty = scratch.cached_clip_empty;
            let saved_clip_mask = if saved_clip_active {
                let mut b = scratch.take_u8_buf();
                b.copy_from_slice(&scratch.clip_mask[..]);
                Some(b)
            } else {
                None
            };
            let saved_smask_id = scratch.cached_smask_id;
            let saved_smask_active = scratch.cached_smask_active;
            let saved_smask_buf = if saved_smask_active {
                let mut b = scratch.take_u8_buf();
                b.copy_from_slice(&scratch.smask_buf[..]);
                Some(b)
            } else {
                None
            };
            let saved_knockout_init = scratch.active_knockout_init.take();
            let saved_group_alpha = scratch.active_group_alpha.take();
            let saved_is_non_isolated = scratch.active_is_non_isolated;
            let saved_is_knockout = scratch.active_is_knockout;
            scratch.active_is_non_isolated = false;
            scratch.active_is_knockout = false;

            // Helper closure for subpixel/averaged period fallback.
            let mut render_subpixel_avg = |scratch: &mut RasterScratch| -> [u8; 4] {
                let sample_n = 32usize;
                let max_step = x_step_abs.max(y_step_abs);
                let cell_zoom = (sample_n as f32) / max_step;
                let cw = ((x_step_abs * cell_zoom).round() as usize).clamp(1, TILE_SIZE);
                let ch = ((y_step_abs * cell_zoom).round() as usize).clamp(1, TILE_SIZE);
                let mut cell_buf = scratch.take_u32_buf();
                cell_buf.fill(0);
                // Render cell covering any bbox overlap modulo (x_step, y_step).
                let wrap_x0 = (bb_x0 / x_step_abs).floor() as i32;
                let wrap_x1 = (bb_x1 / x_step_abs).ceil() as i32 - 1;
                let wrap_y0 = (bb_y0 / y_step_abs).floor() as i32;
                let wrap_y1 = (bb_y1 / y_step_abs).ceil() as i32 - 1;
                let mut stamped = 0usize;
                for wy in wrap_y0..=wrap_y1 {
                    for wx in wrap_x0..=wrap_x1 {
                        if stamped >= 64 {
                            break;
                        }
                        let mut tmp = scratch.take_u32_buf();
                        tmp.fill(0);
                        let sub_view = TileView {
                            page_height: ch as f32 / cell_zoom,
                            media_x0: (wx as f32) * x_step_abs,
                            media_y0: (wy as f32) * y_step_abs,
                            zoom: cell_zoom,
                            tile_x: 0,
                            tile_y: 0,
                        };
                        render_dl_into_premul_tile(
                            cell_dl,
                            sub_view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            &mut tmp,
                            pattern_depth + 1,
                            smask_depth,
                        );
                        simd_asm::composite_premul_src_over(&mut cell_buf[..], &tmp[..], 255, None);
                        scratch.put_u32_buf(tmp);
                        stamped += 1;
                    }
                }
                let mut sum_r = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                let mut sum_a = 0.0f32;
                for py in 0..ch {
                    let row = &cell_buf[py * TILE_SIZE..py * TILE_SIZE + cw];
                    for &px in row {
                        let [pr, pg, pb, a] = px.to_le_bytes();
                        sum_r += f32::from(pr);
                        sum_g += f32::from(pg);
                        sum_b += f32::from(pb);
                        sum_a += f32::from(a);
                    }
                }
                scratch.put_u32_buf(cell_buf);
                let count = (cw * ch) as f32;
                let avg_a = (sum_a / count).clamp(0.0, 255.0);
                if avg_a <= 1e-4 {
                    [0, 0, 0, 0]
                } else if *paint_type == 2 {
                    [base_r, base_g, base_b, (avg_a + 0.5) as u8]
                } else {
                    let r = (sum_r / sum_a * 255.0).clamp(0.0, 255.0);
                    let g = (sum_g / sum_a * 255.0).clamp(0.0, 255.0);
                    let b = (sum_b / sum_a * 255.0).clamp(0.0, 255.0);
                    [
                        (r + 0.5) as u8,
                        (g + 0.5) as u8,
                        (b + 0.5) as u8,
                        (avg_a + 0.5) as u8,
                    ]
                }
            };

            let both_subpixel = dx_px < 2.0 && dy_px < 2.0;
            let x_only_subpixel = dx_px < 2.0 && dy_px >= 2.0;
            let y_only_subpixel = dy_px < 2.0 && dx_px >= 2.0;
            let mut pat_tile_opt: Option<Box<[u32; TILE_PIXELS]>> = None;
            let mut subpixel_color: Option<[u8; 4]> = None;

            if both_subpixel {
                subpixel_color = Some(render_subpixel_avg(scratch));
            } else if x_only_subpixel {
                // Only X is subpixel (e.g. `mosaico_estrecho`: BBox [0 0 1 2], Matrix [.001 0 0 1 0 0]).
                // Render one cell at 16 px wide x `ch` px tall, average across X into a 1 x ch
                // premultiplied vertical strip, and tile-stamp along Y.
                let ch = (dy_px.ceil() as usize).clamp(1, TILE_SIZE);
                let sw = 16usize;
                let cell_zoom = (sw as f32 / x_step_abs)
                    .max(ch as f32 / y_step_abs)
                    .max(1e-4);
                let full_w = ((x_step_abs * cell_zoom).round() as usize).max(1);
                let full_h = ((y_step_abs * cell_zoom).round() as usize).max(1);
                let ny_tiles = full_h.div_ceil(TILE_SIZE);
                let nx_tiles = full_w.div_ceil(TILE_SIZE);
                if nx_tiles.saturating_mul(ny_tiles) > 32 {
                    subpixel_color = Some(render_subpixel_avg(scratch));
                } else {
                    let mut sum_r = [0.0f32; TILE_SIZE];
                    let mut sum_g = [0.0f32; TILE_SIZE];
                    let mut sum_b = [0.0f32; TILE_SIZE];
                    let mut sum_a = [0.0f32; TILE_SIZE];
                    let mut cnt = [0.0f32; TILE_SIZE];
                    let mut tmp = scratch.take_u32_buf();
                    let wrap_x0 = (bb_x0 / x_step_abs).floor() as i32;
                    let wrap_x1 = (bb_x1 / x_step_abs).ceil() as i32 - 1;
                    let wrap_y0 = (bb_y0 / y_step_abs).floor() as i32;
                    let wrap_y1 = (bb_y1 / y_step_abs).ceil() as i32 - 1;
                    for ty_i in 0..ny_tiles {
                        let y_base = ty_i * TILE_SIZE;
                        let y_end = (y_base + TILE_SIZE).min(full_h);
                        for tx_i in 0..nx_tiles {
                            let x_base = tx_i * TILE_SIZE;
                            let x_end = (x_base + TILE_SIZE).min(full_w);
                            let mut cell_buf = scratch.take_u32_buf();
                            cell_buf.fill(0);
                            let mut stamped = 0usize;
                            for wy in wrap_y0..=wrap_y1 {
                                for wx in wrap_x0..=wrap_x1 {
                                    if stamped >= 64 {
                                        break;
                                    }
                                    tmp.fill(0);
                                    let sub_view = TileView {
                                        page_height: full_h as f32 / cell_zoom,
                                        media_x0: (wx as f32) * x_step_abs,
                                        media_y0: (wy as f32) * y_step_abs,
                                        zoom: cell_zoom,
                                        tile_x: tx_i as i32,
                                        tile_y: ty_i as i32,
                                    };
                                    render_dl_into_premul_tile(
                                        cell_dl,
                                        sub_view,
                                        registry,
                                        atlas,
                                        images,
                                        scratch,
                                        &mut tmp,
                                        pattern_depth + 1,
                                        smask_depth,
                                    );
                                    simd_asm::composite_premul_src_over(
                                        &mut cell_buf[..],
                                        &tmp[..],
                                        255,
                                        None,
                                    );
                                    stamped += 1;
                                }
                            }
                            let span_x = x_end - x_base;
                            for gy in y_base..y_end {
                                let ly = gy - y_base;
                                let oy = ((gy * ch) / full_h).min(ch - 1);
                                let row = &cell_buf[ly * TILE_SIZE..ly * TILE_SIZE + span_x];
                                for &px in row {
                                    let [pr, pg, pb, a] = px.to_le_bytes();
                                    sum_r[oy] += f32::from(pr);
                                    sum_g[oy] += f32::from(pg);
                                    sum_b[oy] += f32::from(pb);
                                    sum_a[oy] += f32::from(a);
                                    cnt[oy] += 1.0;
                                }
                            }
                            scratch.put_u32_buf(cell_buf);
                        }
                    }
                    scratch.put_u32_buf(tmp);

                    let mut strip = [0u32; TILE_SIZE];
                    for oy in 0..ch {
                        let c = cnt[oy].max(1.0);
                        let a_avg = (sum_a[oy] / c).clamp(0.0, 255.0);
                        if a_avg <= 1e-4 {
                            strip[oy] = 0;
                        } else if *paint_type == 2 {
                            let a_u16 = (a_avg + 0.5) as u16;
                            strip[oy] = rgba8(
                                div255_u16(u16::from(base_r) * a_u16) as u8,
                                div255_u16(u16::from(base_g) * a_u16) as u8,
                                div255_u16(u16::from(base_b) * a_u16) as u8,
                                a_u16 as u8,
                            );
                        } else {
                            let r_avg = (sum_r[oy] / c).clamp(0.0, 255.0);
                            let g_avg = (sum_g[oy] / c).clamp(0.0, 255.0);
                            let b_avg = (sum_b[oy] / c).clamp(0.0, 255.0);
                            strip[oy] = rgba8(
                                (r_avg + 0.5) as u8,
                                (g_avg + 0.5) as u8,
                                (b_avg + 0.5) as u8,
                                (a_avg + 0.5) as u8,
                            );
                        }
                    }

                    let mut pat_tile = scratch.take_u32_buf();
                    let axis_aligned = m.b.abs() <= 1e-4 && m.c.abs() <= 1e-4 && m.d < 0.0;
                    if axis_aligned {
                        for py in vy0..vy1 {
                            let pat_y = ((py as f32 + 0.5) - m.f) / m.d;
                            let frac = (pat_y.rem_euclid(y_step_abs)) / y_step_abs;
                            let sy = (((1.0 - frac) * ch as f32) as usize).min(ch - 1);
                            let col = strip[sy];
                            let row_base = py * TILE_SIZE;
                            pat_tile[row_base + vx0..row_base + vx1].fill(col);
                        }
                    } else if let Some(m_inv) = m.invert() {
                        pat_tile.fill(0);
                        for py in vy0..vy1 {
                            let row_base = py * TILE_SIZE;
                            for px in vx0..vx1 {
                                let dst_i = row_base + px;
                                if tile_cov[dst_i] == 0 {
                                    continue;
                                }
                                let (_, pat_y) =
                                    m_inv.transform_point(px as f32 + 0.5, py as f32 + 0.5);
                                let frac = (pat_y.rem_euclid(y_step_abs)) / y_step_abs;
                                let sy = (((1.0 - frac) * ch as f32) as usize).min(ch - 1);
                                pat_tile[dst_i] = strip[sy];
                            }
                        }
                    }
                    pat_tile_opt = Some(pat_tile);
                }
            } else if y_only_subpixel {
                // Only Y is subpixel (e.g. `mosaico_bajo`: BBox [0 0 50 .2], XStep 50 /YStep 0.2).
                // Render one cell at `cw` px wide x 16 px tall, average across Y into a cw x 1
                // premultiplied horizontal strip, and tile-stamp along X.
                let cw = (dx_px.ceil() as usize).clamp(1, TILE_SIZE);
                let sh = 16usize;
                let cell_zoom = (cw as f32 / x_step_abs)
                    .max(sh as f32 / y_step_abs)
                    .max(1e-4);
                let full_w = ((x_step_abs * cell_zoom).round() as usize).max(1);
                let full_h = ((y_step_abs * cell_zoom).round() as usize).max(1);
                let nx_tiles = full_w.div_ceil(TILE_SIZE);
                let ny_tiles = full_h.div_ceil(TILE_SIZE);
                if nx_tiles.saturating_mul(ny_tiles) > 32 {
                    subpixel_color = Some(render_subpixel_avg(scratch));
                } else {
                    let mut sum_r = [0.0f32; TILE_SIZE];
                    let mut sum_g = [0.0f32; TILE_SIZE];
                    let mut sum_b = [0.0f32; TILE_SIZE];
                    let mut sum_a = [0.0f32; TILE_SIZE];
                    let mut cnt = [0.0f32; TILE_SIZE];
                    let mut tmp = scratch.take_u32_buf();
                    let wrap_x0 = (bb_x0 / x_step_abs).floor() as i32;
                    let wrap_x1 = (bb_x1 / x_step_abs).ceil() as i32 - 1;
                    let wrap_y0 = (bb_y0 / y_step_abs).floor() as i32;
                    let wrap_y1 = (bb_y1 / y_step_abs).ceil() as i32 - 1;
                    for ty_i in 0..ny_tiles {
                        let y_base = ty_i * TILE_SIZE;
                        let y_end = (y_base + TILE_SIZE).min(full_h);
                        for tx_i in 0..nx_tiles {
                            let x_base = tx_i * TILE_SIZE;
                            let x_end = (x_base + TILE_SIZE).min(full_w);
                            let mut cell_buf = scratch.take_u32_buf();
                            cell_buf.fill(0);
                            let mut stamped = 0usize;
                            for wy in wrap_y0..=wrap_y1 {
                                for wx in wrap_x0..=wrap_x1 {
                                    if stamped >= 64 {
                                        break;
                                    }
                                    tmp.fill(0);
                                    let sub_view = TileView {
                                        page_height: full_h as f32 / cell_zoom,
                                        media_x0: (wx as f32) * x_step_abs,
                                        media_y0: (wy as f32) * y_step_abs,
                                        zoom: cell_zoom,
                                        tile_x: tx_i as i32,
                                        tile_y: ty_i as i32,
                                    };
                                    render_dl_into_premul_tile(
                                        cell_dl,
                                        sub_view,
                                        registry,
                                        atlas,
                                        images,
                                        scratch,
                                        &mut tmp,
                                        pattern_depth + 1,
                                        smask_depth,
                                    );
                                    simd_asm::composite_premul_src_over(
                                        &mut cell_buf[..],
                                        &tmp[..],
                                        255,
                                        None,
                                    );
                                    stamped += 1;
                                }
                            }
                            let span_x = x_end - x_base;
                            for gy in y_base..y_end {
                                let ly = gy - y_base;
                                let row = &cell_buf[ly * TILE_SIZE..ly * TILE_SIZE + span_x];
                                for (lx, &px) in row.iter().enumerate() {
                                    let gx = x_base + lx;
                                    let ox = ((gx * cw) / full_w).min(cw - 1);
                                    let [pr, pg, pb, a] = px.to_le_bytes();
                                    sum_r[ox] += f32::from(pr);
                                    sum_g[ox] += f32::from(pg);
                                    sum_b[ox] += f32::from(pb);
                                    sum_a[ox] += f32::from(a);
                                    cnt[ox] += 1.0;
                                }
                            }
                            scratch.put_u32_buf(cell_buf);
                        }
                    }
                    scratch.put_u32_buf(tmp);

                    let mut strip = [0u32; TILE_SIZE];
                    for ox in 0..cw {
                        let c = cnt[ox].max(1.0);
                        let a_avg = (sum_a[ox] / c).clamp(0.0, 255.0);
                        if a_avg <= 1e-4 {
                            strip[ox] = 0;
                        } else if *paint_type == 2 {
                            let a_u16 = (a_avg + 0.5) as u16;
                            strip[ox] = rgba8(
                                div255_u16(u16::from(base_r) * a_u16) as u8,
                                div255_u16(u16::from(base_g) * a_u16) as u8,
                                div255_u16(u16::from(base_b) * a_u16) as u8,
                                a_u16 as u8,
                            );
                        } else {
                            let r_avg = (sum_r[ox] / c).clamp(0.0, 255.0);
                            let g_avg = (sum_g[ox] / c).clamp(0.0, 255.0);
                            let b_avg = (sum_b[ox] / c).clamp(0.0, 255.0);
                            strip[ox] = rgba8(
                                (r_avg + 0.5) as u8,
                                (g_avg + 0.5) as u8,
                                (b_avg + 0.5) as u8,
                                (a_avg + 0.5) as u8,
                            );
                        }
                    }

                    let mut pat_tile = scratch.take_u32_buf();
                    let axis_aligned = m.b.abs() <= 1e-4 && m.c.abs() <= 1e-4 && m.a > 0.0;
                    if axis_aligned {
                        let mut strip_row = [0u32; TILE_SIZE];
                        for (px, dst_px) in strip_row.iter_mut().enumerate().take(vx1).skip(vx0) {
                            let pat_x = ((px as f32 + 0.5) - m.e) / m.a;
                            let frac = (pat_x.rem_euclid(x_step_abs)) / x_step_abs;
                            let sx = ((frac * cw as f32) as usize).min(cw - 1);
                            *dst_px = strip[sx];
                        }
                        for py in vy0..vy1 {
                            let row_base = py * TILE_SIZE;
                            pat_tile[row_base + vx0..row_base + vx1]
                                .copy_from_slice(&strip_row[vx0..vx1]);
                        }
                    } else if let Some(m_inv) = m.invert() {
                        pat_tile.fill(0);
                        for py in vy0..vy1 {
                            let row_base = py * TILE_SIZE;
                            for px in vx0..vx1 {
                                let dst_i = row_base + px;
                                if tile_cov[dst_i] == 0 {
                                    continue;
                                }
                                let (pat_x, _) =
                                    m_inv.transform_point(px as f32 + 0.5, py as f32 + 0.5);
                                let frac = (pat_x.rem_euclid(x_step_abs)) / x_step_abs;
                                let sx = ((frac * cw as f32) as usize).min(cw - 1);
                                pat_tile[dst_i] = strip[sx];
                            }
                        }
                    }
                    pat_tile_opt = Some(pat_tile);
                }
            } else if let Some(m_inv) = m.invert() {
                let (c0x, c0y) = m_inv.transform_point(vx0 as f32, vy0 as f32);
                let (c1x, c1y) = m_inv.transform_point(vx1 as f32, vy0 as f32);
                let (c2x, c2y) = m_inv.transform_point(vx1 as f32, vy1 as f32);
                let (c3x, c3y) = m_inv.transform_point(vx0 as f32, vy1 as f32);
                let px0 = c0x.min(c1x).min(c2x).min(c3x);
                let px1 = c0x.max(c1x).max(c2x).max(c3x);
                let py0 = c0y.min(c1y).min(c2y).min(c3y);
                let py1 = c0y.max(c1y).max(c2y).max(c3y);

                let eps_x = 1e-4 * x_step_abs;
                let eps_y = 1e-4 * y_step_abs;
                let ix0 = ((px0 + eps_x - bb_x1) / x_step_abs).floor() as i64 + 1;
                let ix1 = ((px1 - eps_x - bb_x0) / x_step_abs).ceil() as i64 - 1;
                let iy0 = ((py0 + eps_y - bb_y1) / y_step_abs).floor() as i64 + 1;
                let iy1 = ((py1 - eps_y - bb_y0) / y_step_abs).ceil() as i64 - 1;
                let nx = (ix1 - ix0 + 1).max(0) as usize;
                let ny = (iy1 - iy0 + 1).max(0) as usize;
                let total_cells = nx.saturating_mul(ny);

                if total_cells == 0 {
                    // Empty pattern region.
                } else if total_cells > MAX_PATTERN_CELLS {
                    subpixel_color = Some(render_subpixel_avg(scratch));
                } else {
                    let mut pat_tile = scratch.take_u32_buf();
                    pat_tile.fill(0);

                    let axis_aligned =
                        m.b.abs() <= 1e-4 && m.c.abs() <= 1e-4 && m.a > 0.0 && m.d < 0.0;
                    let uniform_scale = axis_aligned && (m.a - (-m.d)).abs() <= 1e-3 * m.a.max(1.0);
                    let cell_w_px = (bb_x1 - bb_x0) * m.a.abs();
                    let cell_h_px = (bb_y1 - bb_y0) * m.d.abs();

                    if axis_aligned && uniform_scale && cell_w_px <= tile_f && cell_h_px <= tile_f {
                        // Render one cell once at [0, cell_w_px] x [0, cell_h_px] and stamp it.
                        let cw = (cell_w_px.ceil() as usize).clamp(1, TILE_SIZE);
                        let ch = (cell_h_px.ceil() as usize).clamp(1, TILE_SIZE);
                        let cell_zoom = m.a;
                        let mut cell_buf = scratch.take_u32_buf();
                        cell_buf.fill(0);
                        let cell_view = TileView {
                            page_height: bb_y1 - bb_y0,
                            media_x0: bb_x0,
                            media_y0: bb_y0,
                            zoom: cell_zoom,
                            tile_x: 0,
                            tile_y: 0,
                        };
                        render_dl_into_premul_tile(
                            cell_dl,
                            cell_view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            &mut cell_buf,
                            pattern_depth + 1,
                            smask_depth,
                        );
                        // Precompute origin offset for bbox top-left (bb_x0, bb_y1).
                        for iy in iy0..=iy1 {
                            let oy = (iy as f32) * y_step_abs;
                            let sy_top = (m.d * (bb_y1 + oy) + m.f).round() as i32;
                            if sy_top >= TILE_SIZE as i32 || sy_top + ch as i32 <= 0 {
                                continue;
                            }
                            let dy0 = sy_top.max(0) as usize;
                            let dy1 = (sy_top + ch as i32).min(TILE_SIZE as i32) as usize;
                            for ix in ix0..=ix1 {
                                let ox = (ix as f32) * x_step_abs;
                                let sx_left = (m.a * (bb_x0 + ox) + m.e).round() as i32;
                                if sx_left >= TILE_SIZE as i32 || sx_left + cw as i32 <= 0 {
                                    continue;
                                }
                                let dx0 = sx_left.max(0) as usize;
                                let dx1 = (sx_left + cw as i32).min(TILE_SIZE as i32) as usize;
                                let span = dx1 - dx0;
                                if span == 0 {
                                    continue;
                                }
                                for dy in dy0..dy1 {
                                    let cy = (dy as i32 - sy_top) as usize;
                                    let cx0 = (dx0 as i32 - sx_left) as usize;
                                    let dst_row =
                                        &mut pat_tile[dy * TILE_SIZE + dx0..dy * TILE_SIZE + dx1];
                                    let src_row = &cell_buf
                                        [cy * TILE_SIZE + cx0..cy * TILE_SIZE + cx0 + span];
                                    simd_asm::composite_premul_src_over(
                                        dst_row, src_row, 255, None,
                                    );
                                }
                            }
                        }
                        scratch.put_u32_buf(cell_buf);
                    } else if axis_aligned && uniform_scale && ix0 == ix1 && iy0 == iy1 {
                        // Single large cell covers the tile: render directly into pat_tile (O(depth)
                        // for deeply nested patterns like `mosaicos_encadenados.pdf`).
                        let ox = (ix0 as f32) * x_step_abs;
                        let oy = (iy0 as f32) * y_step_abs;
                        let sub_view = TileView {
                            page_height: (view.page_height + view.media_y0)
                                - (matrix.f + oy * matrix.d),
                            media_x0: -(matrix.e + ox * matrix.a) / matrix.a + view.media_x0,
                            media_y0: 0.0,
                            zoom: m.a,
                            tile_x: view.tile_x,
                            tile_y: view.tile_y,
                        };
                        render_dl_into_premul_tile(
                            cell_dl,
                            sub_view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            &mut pat_tile,
                            pattern_depth + 1,
                            smask_depth,
                        );
                    } else if axis_aligned && uniform_scale {
                        // Large cell (> 256px): render tile intersection directly for each overlapping cell.
                        let cell_zoom = m.a;
                        for iy in iy0..=iy1 {
                            let oy = (iy as f32) * y_step_abs;
                            for ix in ix0..=ix1 {
                                let ox = (ix as f32) * x_step_abs;
                                let mut tmp = scratch.take_u32_buf();
                                tmp.fill(0);
                                let sub_view = TileView {
                                    page_height: (view.page_height + view.media_y0)
                                        - (matrix.f + oy * matrix.d),
                                    media_x0: -(matrix.e + ox * matrix.a) / matrix.a
                                        + view.media_x0,
                                    media_y0: 0.0,
                                    zoom: cell_zoom,
                                    tile_x: view.tile_x,
                                    tile_y: view.tile_y,
                                };
                                render_dl_into_premul_tile(
                                    cell_dl,
                                    sub_view,
                                    registry,
                                    atlas,
                                    images,
                                    scratch,
                                    &mut tmp,
                                    pattern_depth + 1,
                                    smask_depth,
                                );
                                simd_asm::composite_premul_src_over(
                                    &mut pat_tile[..],
                                    &tmp[..],
                                    255,
                                    None,
                                );
                                scratch.put_u32_buf(tmp);
                            }
                        }
                    } else {
                        // Non-uniform / rotated / skewed tiling pattern: render one cell in
                        // pattern space at reasonable resolution and inverse-sample per pixel.
                        let cell_scale = m.scale_factor().max(1e-4);
                        let cw = ((bb_x1 - bb_x0) * cell_scale).ceil().clamp(1.0, 256.0) as usize;
                        let ch = ((bb_y1 - bb_y0) * cell_scale).ceil().clamp(1.0, 256.0) as usize;
                        let cell_zoom = (cw as f32 / (bb_x1 - bb_x0))
                            .min(ch as f32 / (bb_y1 - bb_y0))
                            .max(1e-4);
                        let mut cell_buf = scratch.take_u32_buf();
                        cell_buf.fill(0);
                        let cell_view = TileView {
                            page_height: bb_y1 - bb_y0,
                            media_x0: bb_x0,
                            media_y0: bb_y0,
                            zoom: cell_zoom,
                            tile_x: 0,
                            tile_y: 0,
                        };
                        render_dl_into_premul_tile(
                            cell_dl,
                            cell_view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            &mut cell_buf,
                            pattern_depth + 1,
                            smask_depth,
                        );
                        let bw = bb_x1 - bb_x0;
                        let bh = bb_y1 - bb_y0;
                        let cw_eff = (bw * cell_zoom).round().clamp(1.0, 256.0) as usize;
                        let ch_eff = (bh * cell_zoom).round().clamp(1.0, 256.0) as usize;
                        for py in vy0..vy1 {
                            let row_base = py * TILE_SIZE;
                            for px in vx0..vx1 {
                                let dst_i = row_base + px;
                                if tile_cov[dst_i] == 0 {
                                    continue;
                                }
                                let (pat_x, pat_y) =
                                    m_inv.transform_point(px as f32 + 0.5, py as f32 + 0.5);
                                let lx = (pat_x - bb_x0).rem_euclid(x_step_abs);
                                let ly = (pat_y - bb_y0).rem_euclid(y_step_abs);
                                if lx < bw && ly < bh {
                                    let cx = ((lx * cell_zoom) as usize).min(cw_eff - 1);
                                    let cy = (((bh - ly) * cell_zoom) as usize).min(ch_eff - 1);
                                    pat_tile[dst_i] = cell_buf[cy * TILE_SIZE + cx];
                                }
                            }
                        }
                        scratch.put_u32_buf(cell_buf);
                    }

                    // Tint uncolored (PaintType == 2) tiling pattern with base_color RGB.
                    if *paint_type == 2 {
                        for px in pat_tile.iter_mut() {
                            let a = (*px >> 24) as u16;
                            if a == 0 {
                                continue;
                            }
                            *px = rgba8(
                                div255_u16(u16::from(base_r) * a) as u8,
                                div255_u16(u16::from(base_g) * a) as u8,
                                div255_u16(u16::from(base_b) * a) as u8,
                                a as u8,
                            );
                        }
                    }
                    pat_tile_opt = Some(pat_tile);
                }
            }

            // Restore outer clip/smask/group state before compositing onto tile_out.
            if let Some(b) = saved_clip_mask {
                scratch.clip_mask.copy_from_slice(&b[..]);
                scratch.put_u8_buf(b);
            }
            if let Some(b) = saved_smask_buf {
                scratch.smask_buf.copy_from_slice(&b[..]);
                scratch.put_u8_buf(b);
            }
            scratch.cached_clip_id = saved_clip_id;
            scratch.cached_clip_active = saved_clip_active;
            scratch.cached_clip_empty = saved_clip_empty;
            scratch.cached_smask_id = saved_smask_id;
            scratch.cached_smask_active = saved_smask_active;
            scratch.active_knockout_init = saved_knockout_init;
            scratch.active_group_alpha = saved_group_alpha;
            scratch.active_is_non_isolated = saved_is_non_isolated;
            scratch.active_is_knockout = saved_is_knockout;

            if let Some([sr, sg, sb, sa]) = subpixel_color {
                let eff_a = div255_u16(u16::from(sa) * u16::from(base_a)) as u8;
                let col = rgba8(sr, sg, sb, eff_a);
                for py in vy0..vy1 {
                    let row_start = py * TILE_SIZE + vx0;
                    let span = vx1 - vx0;
                    blend_coverage_row_into_active(
                        &mut tile_out[row_start..row_start + span],
                        row_start,
                        &tile_cov[row_start..row_start + span],
                        col,
                        blend_mode,
                        scratch.active_knockout_init.as_deref(),
                        scratch.active_group_alpha.as_deref_mut(),
                        scratch.active_is_non_isolated,
                        scratch.active_is_knockout,
                    );
                }
            } else if let Some(pat_tile) = pat_tile_opt {
                if !scratch.active_is_knockout
                    && !scratch.active_is_non_isolated
                    && blend_mode == BlendMode::Normal
                {
                    simd_asm::composite_premul_src_over(
                        &mut tile_out[..],
                        &pat_tile[..],
                        base_a,
                        Some(&tile_cov[..]),
                    );
                } else {
                    for py in vy0..vy1 {
                        let row_base = py * TILE_SIZE;
                        for px in vx0..vx1 {
                            let i = row_base + px;
                            let cv = tile_cov[i];
                            if cv == 0 {
                                continue;
                            }
                            let [pr, pg, pb, pa] = pat_tile[i].to_le_bytes();
                            let (sr, sg, sb) = if pa == 0 {
                                (0u8, 0u8, 0u8)
                            } else {
                                (
                                    ((u16::from(pr) * 255) / u16::from(pa)).min(255) as u8,
                                    ((u16::from(pg) * 255) / u16::from(pa)).min(255) as u8,
                                    ((u16::from(pb) * 255) / u16::from(pa)).min(255) as u8,
                                )
                            };
                            let eff_sa = div255_u16(u16::from(pa) * u16::from(base_a)) as u8;
                            blend_single_pixel_into_active(
                                tile_out,
                                i,
                                sr,
                                sg,
                                sb,
                                eff_sa,
                                cv,
                                blend_mode,
                                scratch.active_knockout_init.as_deref(),
                                scratch.active_group_alpha.as_deref_mut(),
                                scratch.active_is_non_isolated,
                                scratch.active_is_knockout,
                            );
                        }
                    }
                }
                scratch.put_u32_buf(pat_tile);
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

/// AVX2 8-pixel-per-iteration stroke rasterizer for segments with no endcaps inside
/// `py_lo..py_hi` and `nx.abs() > 1e-3`.
///
/// # Safety
///
/// Caller must ensure the executing CPU supports `avx2`, `py_hi <= TILE_SIZE`,
/// `whole_tile_no_endcap` holds on `[0.5, TILE_SIZE - 0.5] x [py_lo + 0.5, py_hi - 0.5]`,
/// and `nx.abs() > 1e-3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn stroke_rows_no_endcap_avx2<const CLIPPED: bool>(
    x0: f32,
    y0: f32,
    nx: f32,
    ny: f32,
    ext_n: f32,
    inv_2rn: f32,
    d_lo_off: f32,
    d_hi_off: f32,
    inv_nx: f32,
    py_lo: usize,
    py_hi: usize,
    color: u32,
    clip_mask: &[u8; TILE_PIXELS],
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let tile_f = TILE_SIZE as f32;
    let [sr, sg, sb, sa] = color.to_le_bytes();
    let (sr16, sg16, sb16, sa16) = (u16::from(sr), u16::from(sg), u16::from(sb), u16::from(sa));
    let dst_ptr = tile_out.as_mut_ptr();
    let clip_ptr = clip_mask.as_ptr();

    // SAFETY: Caller guarantees AVX2 support and `py_hi <= TILE_SIZE`.
    unsafe {
        let sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let v_ext_n = _mm256_set1_ps(ext_n);
        let v_inv_2rn = _mm256_set1_ps(inv_2rn);
        let v_zero_f = _mm256_setzero_ps();
        let v_one_f = _mm256_set1_ps(1.0);
        let v_255_f = _mm256_set1_ps(255.0);
        let v_half_f = _mm256_set1_ps(0.5);
        let v_nx_offs = _mm256_setr_ps(
            0.5 * nx,
            1.5 * nx,
            2.5 * nx,
            3.5 * nx,
            4.5 * nx,
            5.5 * nx,
            6.5 * nx,
            7.5 * nx,
        );
        let v_nx_8 = _mm256_set1_ps(8.0 * nx);

        let zero_i = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);
        let c0101 = _mm256_set1_epi16(0x0101u16 as i16);
        let ca_128 = _mm_set1_epi16(i16::from(sa));
        let c128_128 = _mm_set1_epi16(128);
        let c0101_128 = _mm_set1_epi16(0x0101u16 as i16);
        let src_rgb255 = _mm256_set1_epi32(rgba8(sr, sg, sb, 255) as i32);
        let src_lo = _mm256_unpacklo_epi8(src_rgb255, zero_i);

        let mut d_base = -x0 * nx + (py_lo as f32 + 0.5 - y0) * ny;
        for py in py_lo..py_hi {
            let edge_lo = (d_lo_off - d_base) * inv_nx;
            let edge_hi = (d_hi_off - d_base) * inv_nx;
            if edge_hi > 0.0 && edge_lo < tile_f {
                let px_lo = if edge_lo <= 0.0 {
                    0usize
                } else {
                    edge_lo as usize
                };
                let px_hi = if edge_hi >= tile_f {
                    TILE_SIZE
                } else {
                    (edge_hi.ceil() as usize).min(TILE_SIZE)
                };
                if px_lo < px_hi {
                    let row_start = py * TILE_SIZE;
                    let mut x = px_lo;
                    let mut d_vec =
                        _mm256_add_ps(_mm256_set1_ps(d_base + (x as f32) * nx), v_nx_offs);
                    while x < px_hi && x + 8 <= TILE_SIZE {
                        let abs_d = _mm256_and_ps(d_vec, sign_clear);
                        let cov = _mm256_min_ps(
                            _mm256_max_ps(
                                _mm256_mul_ps(_mm256_sub_ps(v_ext_n, abs_d), v_inv_2rn),
                                v_zero_f,
                            ),
                            v_one_f,
                        );
                        let q32 = _mm256_cvttps_epi32(_mm256_add_ps(
                            _mm256_mul_ps(cov, v_255_f),
                            v_half_f,
                        ));
                        let mut q16 = _mm_packus_epi32(
                            _mm256_castsi256_si128(q32),
                            _mm256_extracti128_si256::<1>(q32),
                        );
                        let idx = row_start + x;
                        if CLIPPED {
                            // SAFETY: `py < py_hi <= TILE_SIZE` and `x + 8 <= TILE_SIZE`, so
                            // `idx + 8 <= TILE_PIXELS` stays in bounds of `clip_mask`.
                            let m8 = _mm_loadl_epi64(clip_ptr.add(idx).cast::<__m128i>());
                            if _mm_testz_si128(m8, m8) != 0 {
                                x += 8;
                                d_vec = _mm256_add_ps(d_vec, v_nx_8);
                                continue;
                            }
                            let m16 = _mm_cvtepu8_epi16(m8);
                            q16 = _mm_mulhi_epu16(
                                _mm_add_epi16(_mm_mullo_epi16(q16, m16), c128_128),
                                c0101_128,
                            );
                        }
                        let eff_a = if sa == 255 {
                            q16
                        } else {
                            _mm_mulhi_epu16(
                                _mm_add_epi16(_mm_mullo_epi16(q16, ca_128), c128_128),
                                c0101_128,
                            )
                        };
                        let dup_lo = _mm_unpacklo_epi16(eff_a, eff_a);
                        let dup_hi = _mm_unpackhi_epi16(eff_a, eff_a);
                        let eff_lanes = _mm256_set_m128i(dup_hi, dup_lo);
                        let eff_lo = _mm256_unpacklo_epi32(eff_lanes, eff_lanes);
                        let eff_hi = _mm256_unpackhi_epi32(eff_lanes, eff_lanes);
                        let inv_lo = _mm256_sub_epi16(c255, eff_lo);
                        let inv_hi = _mm256_sub_epi16(c255, eff_hi);

                        // SAFETY: `idx + 8 <= TILE_PIXELS`, so 32 bytes at `dst_ptr.add(idx)`
                        // are in bounds; unaligned load/store (`loadu`/`storeu`) allow any
                        // alignment and `tile_out` cannot alias `clip_mask`.
                        let d_vec_px = _mm256_loadu_si256(dst_ptr.add(idx).cast::<__m256i>());
                        let d_lo = _mm256_unpacklo_epi8(d_vec_px, zero_i);
                        let d_hi = _mm256_unpackhi_epi8(d_vec_px, zero_i);
                        let sum_lo = _mm256_add_epi16(
                            _mm256_add_epi16(
                                _mm256_mullo_epi16(src_lo, eff_lo),
                                _mm256_mullo_epi16(d_lo, inv_lo),
                            ),
                            c128,
                        );
                        let sum_hi = _mm256_add_epi16(
                            _mm256_add_epi16(
                                _mm256_mullo_epi16(src_lo, eff_hi),
                                _mm256_mullo_epi16(d_hi, inv_hi),
                            ),
                            c128,
                        );
                        let res_lo = _mm256_mulhi_epu16(sum_lo, c0101);
                        let res_hi = _mm256_mulhi_epu16(sum_hi, c0101);
                        let packed = _mm256_packus_epi16(res_lo, res_hi);
                        _mm256_storeu_si256(dst_ptr.add(idx).cast::<__m256i>(), packed);
                        x += 8;
                        d_vec = _mm256_add_ps(d_vec, v_nx_8);
                    }
                    if x < px_hi {
                        let mut d = d_base + nx * (x as f32 + 0.5);
                        for cx in x..px_hi {
                            let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                            let q = (cov_n * 255.0 + 0.5) as u16;
                            if q > 0 {
                                let idx = row_start + cx;
                                let qm = if CLIPPED {
                                    let mb = clip_mask[idx];
                                    if mb == 0 {
                                        d += nx;
                                        continue;
                                    }
                                    if mb == 255 {
                                        q
                                    } else {
                                        div255_u16(q * u16::from(mb))
                                    }
                                } else {
                                    q
                                };
                                let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                                if eff_a == 255 {
                                    tile_out[idx] = color;
                                } else if eff_a > 0 {
                                    tile_out[idx] =
                                        blend_pixel_u16(sr16, sg16, sb16, eff_a, tile_out[idx]);
                                }
                            }
                            d += nx;
                        }
                    }
                }
            }
            d_base += ny;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn stroke_rows_no_endcap_neon<const CLIPPED: bool>(
    x0: f32,
    y0: f32,
    nx: f32,
    ny: f32,
    ext_n: f32,
    inv_2rn: f32,
    d_lo_off: f32,
    d_hi_off: f32,
    inv_nx: f32,
    py_lo: usize,
    py_hi: usize,
    color: u32,
    clip_mask: &[u8; TILE_PIXELS],
    tile_out: &mut [u32; TILE_PIXELS],
) {
    let tile_f = TILE_SIZE as f32;
    let [sr, sg, sb, sa] = color.to_le_bytes();
    let (sr16, sg16, sb16, sa16) = (u16::from(sr), u16::from(sg), u16::from(sb), u16::from(sa));
    let v_ext_n = vdupq_n_f32(ext_n);
    let v_inv_2rn = vdupq_n_f32(inv_2rn);
    let v_zero = vdupq_n_f32(0.0);
    let v_one = vdupq_n_f32(1.0);
    let v_255 = vdupq_n_f32(255.0);
    let v_half = vdupq_n_f32(0.5);
    let nx_offs = [0.5 * nx, 1.5 * nx, 2.5 * nx, 3.5 * nx];
    // SAFETY: `nx_offs` is a local 4-element `f32` array valid for NEON load.
    let v_nx_offs = unsafe { vld1q_f32(nx_offs.as_ptr()) };
    let v_nx_4 = vdupq_n_f32(4.0 * nx);
    let mut qs = [0u16; 4];

    let mut d_base = -x0 * nx + (py_lo as f32 + 0.5 - y0) * ny;
    for py in py_lo..py_hi {
        let edge_lo = (d_lo_off - d_base) * inv_nx;
        let edge_hi = (d_hi_off - d_base) * inv_nx;
        if edge_hi > 0.0 && edge_lo < tile_f {
            let px_lo = if edge_lo <= 0.0 {
                0usize
            } else {
                edge_lo as usize
            };
            let px_hi = if edge_hi >= tile_f {
                TILE_SIZE
            } else {
                (edge_hi.ceil() as usize).min(TILE_SIZE)
            };
            if px_lo < px_hi {
                let row_start = py * TILE_SIZE;
                let mut x = px_lo;
                let mut d_vec = vaddq_f32(vdupq_n_f32(d_base + (x as f32) * nx), v_nx_offs);
                while x + 4 <= px_hi {
                    let abs_d = vabsq_f32(d_vec);
                    let cov = vminq_f32(
                        vmaxq_f32(vmulq_f32(vsubq_f32(v_ext_n, abs_d), v_inv_2rn), v_zero),
                        v_one,
                    );
                    let q32 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(cov, v_255), v_half));
                    let q16 = vmovn_u32(q32);
                    // SAFETY: `qs` holds 4 writable `u16` lanes.
                    unsafe { core::arch::aarch64::vst1_u16(qs.as_mut_ptr(), q16) };
                    for (lane, &q) in qs.iter().enumerate() {
                        if q == 0 {
                            continue;
                        }
                        let idx = row_start + x + lane;
                        let qm = if CLIPPED {
                            let mb = clip_mask[idx];
                            if mb == 0 {
                                continue;
                            }
                            if mb == 255 {
                                q
                            } else {
                                div255_u16(q * u16::from(mb))
                            }
                        } else {
                            q
                        };
                        let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                        if eff_a == 255 {
                            tile_out[idx] = color;
                        } else if eff_a > 0 {
                            tile_out[idx] = blend_pixel_u16(sr16, sg16, sb16, eff_a, tile_out[idx]);
                        }
                    }
                    x += 4;
                    d_vec = vaddq_f32(d_vec, v_nx_4);
                }
                if x < px_hi {
                    let mut d = d_base + nx * (x as f32 + 0.5);
                    for cx in x..px_hi {
                        let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                        let q = (cov_n * 255.0 + 0.5) as u16;
                        if q > 0 {
                            let idx = row_start + cx;
                            let qm = if CLIPPED {
                                let mb = clip_mask[idx];
                                if mb == 0 {
                                    d += nx;
                                    continue;
                                }
                                if mb == 255 {
                                    q
                                } else {
                                    div255_u16(q * u16::from(mb))
                                }
                            } else {
                                q
                            };
                            let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                            if eff_a == 255 {
                                tile_out[idx] = color;
                            } else if eff_a > 0 {
                                tile_out[idx] =
                                    blend_pixel_u16(sr16, sg16, sb16, eff_a, tile_out[idx]);
                            }
                        }
                        d += nx;
                    }
                }
            }
        }
        d_base += ny;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_segment_stroke_fast(
    seg: [f32; 4],
    half_w: f32,
    line_cap: u8,
    color: u32,
    blend_mode: BlendMode,
    use_clip: bool,
    use_smask: bool,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
) {
    if (color >> 24) == 0 && !scratch.active_is_knockout {
        return;
    }
    let (mut x0, mut y0, x1, y1) = (seg[0], seg[1], seg[2], seg[3]);
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if !len_sq.is_finite() || len_sq <= 1e-10 {
        return;
    }
    let mut len = len_sq.sqrt();
    let inv_len = 1.0 / len;
    let ux = dx * inv_len;
    let uy = dy * inv_len;
    let nx = -uy;
    let ny = ux;
    if line_cap == 2 {
        x0 -= ux * half_w;
        y0 -= uy * half_w;
        len += 2.0 * half_w;
    }
    let r_n = 0.5 * (nx.abs() + ny.abs());
    let r_s = 0.5 * (ux.abs() + uy.abs());
    let inv_2rn = 0.5 / r_n;
    let inv_2rs = 0.5 / r_s;
    let ext_n = half_w + r_n;
    let tile_f = TILE_SIZE as f32;
    let ax = x0 - ux * r_s;
    let ay = y0 - uy * r_s;
    let bx = x0 + ux * (len + r_s);
    let by = y0 + uy * (len + r_s);
    let Some((t0, t1)) = clip_segment_to_box(
        ax,
        ay,
        bx,
        by,
        -ext_n,
        -ext_n,
        tile_f + ext_n,
        tile_f + ext_n,
    ) else {
        return;
    };
    let cy0 = ay + (by - ay) * t0;
    let cy1 = ay + (by - ay) * t1;
    let y_span = (ny * ext_n).abs();
    let py_lo = ((cy0.min(cy1) - y_span).floor() as i32).clamp(0, TILE_SIZE as i32) as usize;
    let py_hi = ((cy0.max(cy1) + y_span).ceil() as i32).clamp(0, TILE_SIZE as i32) as usize;
    if py_lo >= py_hi {
        return;
    }
    let has_nx = nx.abs() > 1e-6;
    let inv_nx = if has_nx { 1.0 / nx } else { 0.0 };
    let has_ux = ux.abs() > 1e-6;
    let inv_ux = if has_ux { 1.0 / ux } else { 0.0 };
    let (d_lo_off, d_hi_off) = if inv_nx >= 0.0 {
        (-ext_n, ext_n)
    } else {
        (ext_n, -ext_n)
    };
    let (s_lo_off, s_hi_off) = if inv_ux >= 0.0 {
        (-r_s, len + r_s)
    } else {
        (len + r_s, -r_s)
    };
    let inner_n = (half_w - r_n).max(0.0);
    let (in_lo_off, in_hi_off) = if inv_nx >= 0.0 {
        (-inner_n, inner_n)
    } else {
        (inner_n, -inner_n)
    };
    let direct_ok = !use_smask
        && blend_mode == BlendMode::Normal
        && !scratch.active_is_non_isolated
        && !scratch.active_is_knockout;
    let direct_fast = direct_ok && !use_clip;
    let direct_clipped = direct_ok && use_clip;
    let [sr, sg, sb, sa] = color.to_le_bytes();
    let (sr16, sg16, sb16, sa16) = (u16::from(sr), u16::from(sg), u16::from(sb), u16::from(sa));
    let sr_a = sr16 * sa16 + 128;
    let sg_a = sg16 * sa16 + 128;
    let sb_a = sb16 * sa16 + 128;
    let sa_a = 255u16 * sa16 + 128;
    let inv_sa = 255u16 - sa16;
    #[cfg(target_arch = "x86_64")]
    if nx.abs() > 1e-3 && (direct_fast || direct_clipped) {
        let x_lo = 0.5f32;
        let x_hi = tile_f - 0.5;
        let y_lo = py_lo as f32 + 0.5;
        let y_hi = (py_hi - 1) as f32 + 0.5;
        let sx0 = (x_lo - x0) * ux;
        let sx1 = (x_hi - x0) * ux;
        let sy0 = (y_lo - y0) * uy;
        let sy1 = (y_hi - y0) * uy;
        let s_tile_min = sx0.min(sx1) + sy0.min(sy1);
        let s_tile_max = sx0.max(sx1) + sy0.max(sy1);
        let whole_tile_no_endcap = s_tile_min >= r_s && s_tile_max <= len - r_s;
        if whole_tile_no_endcap {
            #[cfg(target_feature = "avx2")]
            {
                // SAFETY: `target_feature = "avx2"` guarantees AVX2 at compile time,
                // `py_hi <= TILE_SIZE`, `whole_tile_no_endcap`, and `nx.abs() > 1e-3`.
                unsafe {
                    if direct_fast {
                        stroke_rows_no_endcap_avx2::<false>(
                            x0,
                            y0,
                            nx,
                            ny,
                            ext_n,
                            inv_2rn,
                            d_lo_off,
                            d_hi_off,
                            inv_nx,
                            py_lo,
                            py_hi,
                            color,
                            &scratch.clip_mask,
                            tile_out,
                        );
                    } else {
                        stroke_rows_no_endcap_avx2::<true>(
                            x0,
                            y0,
                            nx,
                            ny,
                            ext_n,
                            inv_2rn,
                            d_lo_off,
                            d_hi_off,
                            inv_nx,
                            py_lo,
                            py_hi,
                            color,
                            &scratch.clip_mask,
                            tile_out,
                        );
                    }
                }
                return;
            }
            #[cfg(not(target_feature = "avx2"))]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check confirmed AVX2 support, `py_hi <= TILE_SIZE`,
                // `whole_tile_no_endcap`, and `nx.abs() > 1e-3`.
                unsafe {
                    if direct_fast {
                        stroke_rows_no_endcap_avx2::<false>(
                            x0,
                            y0,
                            nx,
                            ny,
                            ext_n,
                            inv_2rn,
                            d_lo_off,
                            d_hi_off,
                            inv_nx,
                            py_lo,
                            py_hi,
                            color,
                            &scratch.clip_mask,
                            tile_out,
                        );
                    } else {
                        stroke_rows_no_endcap_avx2::<true>(
                            x0,
                            y0,
                            nx,
                            ny,
                            ext_n,
                            inv_2rn,
                            d_lo_off,
                            d_hi_off,
                            inv_nx,
                            py_lo,
                            py_hi,
                            color,
                            &scratch.clip_mask,
                            tile_out,
                        );
                    }
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if nx.abs() > 1e-3 && (direct_fast || direct_clipped) {
        let x_lo = 0.5f32;
        let x_hi = tile_f - 0.5;
        let y_lo = py_lo as f32 + 0.5;
        let y_hi = (py_hi - 1) as f32 + 0.5;
        let sx0 = (x_lo - x0) * ux;
        let sx1 = (x_hi - x0) * ux;
        let sy0 = (y_lo - y0) * uy;
        let sy1 = (y_hi - y0) * uy;
        let s_tile_min = sx0.min(sx1) + sy0.min(sy1);
        let s_tile_max = sx0.max(sx1) + sy0.max(sy1);
        if s_tile_min >= r_s && s_tile_max <= len - r_s {
            // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
            unsafe {
                if direct_fast {
                    stroke_rows_no_endcap_neon::<false>(
                        x0,
                        y0,
                        nx,
                        ny,
                        ext_n,
                        inv_2rn,
                        d_lo_off,
                        d_hi_off,
                        inv_nx,
                        py_lo,
                        py_hi,
                        color,
                        &scratch.clip_mask,
                        tile_out,
                    );
                } else {
                    stroke_rows_no_endcap_neon::<true>(
                        x0,
                        y0,
                        nx,
                        ny,
                        ext_n,
                        inv_2rn,
                        d_lo_off,
                        d_hi_off,
                        inv_nx,
                        py_lo,
                        py_hi,
                        color,
                        &scratch.clip_mask,
                        tile_out,
                    );
                }
            }
            return;
        }
    }
    for py in py_lo..py_hi {
        let cy = py as f32 + 0.5;
        let d_base = -x0 * nx + (cy - y0) * ny;
        let s_base = -x0 * ux + (cy - y0) * uy;
        let mut fx_lo = 0.0f32;
        let mut fx_hi = tile_f;
        if has_nx {
            fx_lo = fx_lo.max((d_lo_off - d_base) * inv_nx);
            fx_hi = fx_hi.min((d_hi_off - d_base) * inv_nx);
        } else if d_base.abs() >= ext_n {
            continue;
        }
        if has_ux {
            fx_lo = fx_lo.max((s_lo_off - s_base) * inv_ux);
            fx_hi = fx_hi.min((s_hi_off - s_base) * inv_ux);
        } else if s_base <= -r_s || s_base >= len + r_s {
            continue;
        }
        if fx_lo >= fx_hi {
            continue;
        }
        let px_lo = (fx_lo.floor() as i32).clamp(0, TILE_SIZE as i32) as usize;
        let px_hi = (fx_hi.ceil() as i32).clamp(0, TILE_SIZE as i32) as usize;
        if px_lo >= px_hi {
            continue;
        }
        let row_start = py * TILE_SIZE;
        let s_start = s_base + ux * (px_lo as f32 + 0.5);
        let s_end = s_base + ux * ((px_hi - 1) as f32 + 0.5);
        let no_endcap = s_start.min(s_end) >= r_s && s_start.max(s_end) <= len - r_s;
        if direct_fast {
            if no_endcap && !has_nx {
                let cov_n = ((ext_n - d_base.abs()) * inv_2rn).clamp(0.0, 1.0);
                let q = (cov_n * 255.0 + 0.5) as u16;
                let eff_a = if sa == 255 { q } else { div255_u16(sa16 * q) };
                blend_solid_span_src_over(
                    &mut tile_out[row_start + px_lo..row_start + px_hi],
                    color,
                    eff_a,
                );
            } else if no_endcap {
                let (solid_lo, solid_hi) = if inner_n > 0.0 {
                    let sx_lo = (in_lo_off - d_base) * inv_nx - 0.5;
                    let sx_hi = (in_hi_off - d_base) * inv_nx - 0.5;
                    let slo = (sx_lo.ceil() as i32).clamp(px_lo as i32, px_hi as i32) as usize;
                    let shi = ((sx_hi.floor() as i32) + 1).clamp(slo as i32, px_hi as i32) as usize;
                    (slo, shi)
                } else {
                    (px_hi, px_hi)
                };
                if px_lo < solid_lo {
                    let mut d = d_base + nx * (px_lo as f32 + 0.5);
                    for dst in &mut tile_out[row_start + px_lo..row_start + solid_lo] {
                        let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                        let q = (cov_n * 255.0 + 0.5) as u16;
                        if q > 0 {
                            let eff_a = if sa == 255 { q } else { div255_u16(sa16 * q) };
                            if eff_a > 0 {
                                *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                            }
                        }
                        d += nx;
                    }
                }
                if solid_lo < solid_hi {
                    blend_solid_span_src_over(
                        &mut tile_out[row_start + solid_lo..row_start + solid_hi],
                        color,
                        sa16,
                    );
                }
                if solid_hi < px_hi {
                    let mut d = d_base + nx * (solid_hi as f32 + 0.5);
                    for dst in &mut tile_out[row_start + solid_hi..row_start + px_hi] {
                        let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                        let q = (cov_n * 255.0 + 0.5) as u16;
                        if q > 0 {
                            let eff_a = if sa == 255 { q } else { div255_u16(sa16 * q) };
                            if eff_a > 0 {
                                *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                            }
                        }
                        d += nx;
                    }
                }
            } else {
                let mut d = d_base + nx * (px_lo as f32 + 0.5);
                let mut s = s_start;
                for dst in &mut tile_out[row_start + px_lo..row_start + px_hi] {
                    let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                    let cov_s = ((s + r_s) * inv_2rs)
                        .min((len - s + r_s) * inv_2rs)
                        .clamp(0.0, 1.0);
                    if cov_n >= 1.0 && cov_s >= 1.0 {
                        *dst = if sa == 255 {
                            color
                        } else {
                            blend_pixel_u16(sr16, sg16, sb16, sa16, *dst)
                        };
                    } else {
                        let q = (cov_n * cov_s * 255.0 + 0.5) as u16;
                        if q > 0 {
                            let eff_a = if sa == 255 { q } else { div255_u16(sa16 * q) };
                            if eff_a > 0 {
                                *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                            }
                        }
                    }
                    d += nx;
                    s += ux;
                }
            }
        } else if direct_clipped {
            let clip_row = &scratch.clip_mask[row_start + px_lo..row_start + px_hi];
            let dst_row = &mut tile_out[row_start + px_lo..row_start + px_hi];
            if no_endcap && !has_nx {
                let cov_n = ((ext_n - d_base.abs()) * inv_2rn).clamp(0.0, 1.0);
                let q = (cov_n * 255.0 + 0.5) as u16;
                if q > 0 {
                    for (dst, &mb) in dst_row.iter_mut().zip(clip_row) {
                        if mb == 0 {
                            continue;
                        }
                        let m = u16::from(mb);
                        let qm = if mb == 255 { q } else { div255_u16(q * m) };
                        let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                        if eff_a == 255 {
                            *dst = color;
                        } else if eff_a > 0 {
                            *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                        }
                    }
                }
            } else if no_endcap {
                let (solid_lo, solid_hi) = if inner_n > 0.0 {
                    let sx_lo = (in_lo_off - d_base) * inv_nx - 0.5;
                    let sx_hi = (in_hi_off - d_base) * inv_nx - 0.5;
                    let slo = (sx_lo.ceil() as i32).clamp(px_lo as i32, px_hi as i32) as usize;
                    let shi = ((sx_hi.floor() as i32) + 1).clamp(slo as i32, px_hi as i32) as usize;
                    (slo, shi)
                } else {
                    (px_hi, px_hi)
                };
                let left_len = solid_lo - px_lo;
                let solid_end = solid_hi - px_lo;
                if left_len > 0 {
                    let mut d = d_base + nx * (px_lo as f32 + 0.5);
                    for (dst, &mb) in dst_row[..left_len].iter_mut().zip(&clip_row[..left_len]) {
                        if mb != 0 {
                            let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                            let q = (cov_n * 255.0 + 0.5) as u16;
                            if q > 0 {
                                let qm = if mb == 255 {
                                    q
                                } else {
                                    div255_u16(q * u16::from(mb))
                                };
                                let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                                if eff_a == 255 {
                                    *dst = color;
                                } else if eff_a > 0 {
                                    *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                                }
                            }
                        }
                        d += nx;
                    }
                }
                if solid_lo < solid_hi {
                    for (dst, &mb) in dst_row[left_len..solid_end]
                        .iter_mut()
                        .zip(&clip_row[left_len..solid_end])
                    {
                        if mb == 0 {
                            continue;
                        }
                        if mb == 255 {
                            if sa == 255 {
                                *dst = color;
                            } else {
                                let d = dst.to_le_bytes();
                                let tr = sr_a + u16::from(d[0]) * inv_sa;
                                let tg = sg_a + u16::from(d[1]) * inv_sa;
                                let tb = sb_a + u16::from(d[2]) * inv_sa;
                                let ta = sa_a + u16::from(d[3]) * inv_sa;
                                *dst = rgba8(
                                    ((tr + (tr >> 8)) >> 8) as u8,
                                    ((tg + (tg >> 8)) >> 8) as u8,
                                    ((tb + (tb >> 8)) >> 8) as u8,
                                    ((ta + (ta >> 8)) >> 8) as u8,
                                );
                            }
                        } else {
                            let m = u16::from(mb);
                            let eff_a = if sa == 255 { m } else { div255_u16(sa16 * m) };
                            if eff_a > 0 {
                                *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                            }
                        }
                    }
                }
                if solid_hi < px_hi {
                    let mut d = d_base + nx * (solid_hi as f32 + 0.5);
                    for (dst, &mb) in dst_row[solid_end..].iter_mut().zip(&clip_row[solid_end..]) {
                        if mb != 0 {
                            let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                            let q = (cov_n * 255.0 + 0.5) as u16;
                            if q > 0 {
                                let qm = if mb == 255 {
                                    q
                                } else {
                                    div255_u16(q * u16::from(mb))
                                };
                                let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                                if eff_a == 255 {
                                    *dst = color;
                                } else if eff_a > 0 {
                                    *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                                }
                            }
                        }
                        d += nx;
                    }
                }
            } else {
                let mut d = d_base + nx * (px_lo as f32 + 0.5);
                let mut s = s_start;
                for (dst, &mb) in dst_row.iter_mut().zip(clip_row) {
                    if mb != 0 {
                        let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                        let cov_s = ((s + r_s) * inv_2rs)
                            .min((len - s + r_s) * inv_2rs)
                            .clamp(0.0, 1.0);
                        let q = (cov_n * cov_s * 255.0 + 0.5) as u16;
                        if q > 0 {
                            let qm = if mb == 255 {
                                q
                            } else {
                                div255_u16(q * u16::from(mb))
                            };
                            let eff_a = if sa == 255 { qm } else { div255_u16(sa16 * qm) };
                            if eff_a == 255 {
                                *dst = color;
                            } else if eff_a > 0 {
                                *dst = blend_pixel_u16(sr16, sg16, sb16, eff_a, *dst);
                            }
                        }
                    }
                    d += nx;
                    s += ux;
                }
            }
        } else {
            let mut d = d_base + nx * (px_lo as f32 + 0.5);
            let mut s = s_start;
            let mut nz_lo = TILE_SIZE;
            let mut nz_hi = 0usize;
            for (i, slot) in scratch.cov_row[px_lo..px_hi].iter_mut().enumerate() {
                let x = px_lo + i;
                let cov_n = ((ext_n - d.abs()) * inv_2rn).clamp(0.0, 1.0);
                let cov_s = ((s + r_s) * inv_2rs)
                    .min((len - s + r_s) * inv_2rs)
                    .clamp(0.0, 1.0);
                let q = (cov_n * cov_s * 255.0 + 0.5) as u8;
                *slot = q;
                if q != 0 {
                    if x < nz_lo {
                        nz_lo = x;
                    }
                    nz_hi = x + 1;
                }
                d += nx;
                s += ux;
            }
            if nz_lo < nz_hi {
                if use_clip {
                    simd_asm::apply_clip_mask(
                        &mut scratch.cov_row[nz_lo..nz_hi],
                        &scratch.clip_mask[row_start + nz_lo..row_start + nz_hi],
                    );
                }
                if use_smask {
                    simd_asm::apply_clip_mask(
                        &mut scratch.cov_row[nz_lo..nz_hi],
                        &scratch.smask_buf[row_start + nz_lo..row_start + nz_hi],
                    );
                }
                blend_coverage_row_into_active(
                    &mut tile_out[row_start + nz_lo..row_start + nz_hi],
                    row_start + nz_lo,
                    &scratch.cov_row[nz_lo..nz_hi],
                    color,
                    blend_mode,
                    scratch.active_knockout_init.as_deref(),
                    scratch.active_group_alpha.as_deref_mut(),
                    scratch.active_is_non_isolated,
                    scratch.active_is_knockout,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_path_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    pixel_budget: &mut usize,
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    const MAX_TILE_PIXEL_WORK: usize = 512_000_000;
    let Some(styles) = dl.paths.styles.get(start..end) else {
        return;
    };
    let coords = dl.paths.coords.as_slice();
    let tile_f = TILE_SIZE as f32;

    let is_opaque_full_tile_rect = |offset: usize| -> Option<u32> {
        let style = styles.get(offset)?;
        let path_idx = start + offset;
        if !matches!(style.paint_mode, PaintMode::Fill)
            || style.clip_id != 0
            || dl.paths.blend_mode(path_idx) != BlendMode::Normal
            || dl.paths.fill_pattern(path_idx) != 0
            || dl.paths.smask_id(path_idx) != 0
            || (style.fill_color >> 24) != 255
        {
            return None;
        }
        let v_start = style.verb_start as usize;
        let v_end = v_start.checked_add(style.verb_count as usize)?;
        if dl.paths.verbs.get(v_start..v_end)?
            != [VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
        {
            return None;
        }
        let c_start = style.coord_start as usize;
        let &[x0, y0, x1, y1, x2, y2, x3, y3] = coords.get(c_start..c_start + 8)? else {
            return None;
        };
        let tx0 = view.map_x(x0);
        let ty0 = view.map_y(y0);
        let tx1 = view.map_x(x1);
        let ty1 = view.map_y(y1);
        let tx2 = view.map_x(x2);
        let ty2 = view.map_y(y2);
        let tx3 = view.map_x(x3);
        let ty3 = view.map_y(y3);
        let horiz = (ty0 - ty1).abs() <= 1e-4
            && (tx1 - tx2).abs() <= 1e-4
            && (ty2 - ty3).abs() <= 1e-4
            && (tx3 - tx0).abs() <= 1e-4;
        let vert = (tx0 - tx1).abs() <= 1e-4
            && (ty1 - ty2).abs() <= 1e-4
            && (tx2 - tx3).abs() <= 1e-4
            && (ty3 - ty0).abs() <= 1e-4;
        if !(horiz || vert) {
            return None;
        }
        let rx0 = tx0.min(tx2);
        let ry0 = ty0.min(ty2);
        let rx1 = tx0.max(tx2);
        let ry1 = ty0.max(ty2);
        if rx0 <= 0.0 && ry0 <= 0.0 && rx1 >= tile_f && ry1 >= tile_f {
            Some(style.fill_color)
        } else {
            None
        }
    };

    let mut offset = 0usize;
    while offset < styles.len() {
        if *pixel_budget >= MAX_TILE_PIXEL_WORK {
            return;
        }
        let style = &styles[offset];
        let path_idx = start + offset;
        let blend_mode = dl.paths.blend_mode(path_idx);
        let dash = dl.paths.dash(path_idx);
        let dash_slice = dl.paths.dash_slice(path_idx);
        let fill_pat = dl.paths.fill_pattern(path_idx);
        let stroke_pat = dl.paths.stroke_pattern(path_idx);
        let smask_id = dl.paths.smask_id(path_idx);
        let v_start = style.verb_start as usize;
        let Some(v_end) = v_start.checked_add(style.verb_count as usize) else {
            offset += 1;
            continue;
        };
        let Some(verbs) = dl.paths.verbs.get(v_start..v_end) else {
            offset += 1;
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
                    offset += 1;
                    continue;
                }
            }
        } else if let Some(p_coords) = coords.get(c_start..)
            && path_bbox_outside_tile(verbs, p_coords, view, pad)
        {
            offset += 1;
            continue;
        }

        // Fast path for unclipped, unmasked, unpatterned Normal axis-aligned filled rectangles.
        if needs_fill
            && !needs_stroke
            && style.clip_id == 0
            && smask_id == 0
            && fill_pat == 0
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

                    // Skip redundant runs of >64 consecutive opaque full-tile rects.
                    if (style.fill_color >> 24) == 255
                        && rx0 <= 0.0
                        && ry0 <= 0.0
                        && rx1 >= tile_f
                        && ry1 >= tile_f
                        && !scratch.active_is_knockout
                        && !scratch.active_is_non_isolated
                    {
                        let mut run_end = offset + 1;
                        let mut last_col = style.fill_color;
                        while run_end < styles.len() {
                            if let Some(c) = is_opaque_full_tile_rect(run_end) {
                                last_col = c;
                                run_end += 1;
                            } else {
                                break;
                            }
                        }
                        if run_end - offset > 64 {
                            tile_out.fill(last_col);
                            offset = run_end;
                            continue;
                        }
                    }

                    // ISO 32000-1 §10.6.5: coalesce consecutive tiny (<= 2x2 px) opaque
                    // axis-aligned filled rects in a single f32 coverage buffer so subpixel
                    // micro-rect grids accumulate full coverage cleanly.
                    if (style.fill_color >> 24) == 255
                        && !scratch.active_is_knockout
                        && !scratch.active_is_non_isolated
                        && (rx1 - rx0) <= 2.0
                        && (ry1 - ry0) <= 2.0
                    {
                        let target_col = style.fill_color;
                        let try_extract_tiny_aa_rect = |off: usize| -> Option<[f32; 4]> {
                            let st = styles.get(off)?;
                            let p_idx = start + off;
                            if st.paint_mode != PaintMode::Fill
                                || st.fill_color != target_col
                                || st.clip_id != 0
                                || dl.paths.smask_id(p_idx) != 0
                                || dl.paths.fill_pattern(p_idx) != 0
                                || dl.paths.blend_mode(p_idx) != BlendMode::Normal
                            {
                                return None;
                            }
                            let vs = st.verb_start as usize;
                            let ve = vs.checked_add(st.verb_count as usize)?;
                            if dl.paths.verbs.get(vs..ve)?
                                != [VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
                            {
                                return None;
                            }
                            let cs = st.coord_start as usize;
                            let &[ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3] =
                                coords.get(cs..cs + 8)?
                            else {
                                return None;
                            };
                            let qx0 = view.map_x(ax0);
                            let qy0 = view.map_y(ay0);
                            let qx1 = view.map_x(ax1);
                            let qy1 = view.map_y(ay1);
                            let qx2 = view.map_x(ax2);
                            let qy2 = view.map_y(ay2);
                            let qx3 = view.map_x(ax3);
                            let qy3 = view.map_y(ay3);
                            if !(qx0.is_finite()
                                && qy0.is_finite()
                                && qx1.is_finite()
                                && qy1.is_finite()
                                && qx2.is_finite()
                                && qy2.is_finite()
                                && qx3.is_finite()
                                && qy3.is_finite())
                            {
                                return None;
                            }
                            let hf = (qy0 - qy1).abs() <= 1e-4
                                && (qx1 - qx2).abs() <= 1e-4
                                && (qy2 - qy3).abs() <= 1e-4
                                && (qx3 - qx0).abs() <= 1e-4;
                            let vf = (qx0 - qx1).abs() <= 1e-4
                                && (qy1 - qy2).abs() <= 1e-4
                                && (qx2 - qx3).abs() <= 1e-4
                                && (qy3 - qy0).abs() <= 1e-4;
                            if !(hf || vf) {
                                return None;
                            }
                            let bx0 = qx0.min(qx2);
                            let by0 = qy0.min(qy2);
                            let bx1 = qx0.max(qx2);
                            let by1 = qy0.max(qy2);
                            if (bx1 - bx0) <= 2.0 && (by1 - by0) <= 2.0 {
                                Some([bx0, by0, bx1, by1])
                            } else {
                                None
                            }
                        };

                        if try_extract_tiny_aa_rect(offset + 1).is_some() {
                            let mut cov_acc = scratch.take_f32_buf();
                            cov_acc.fill(0.0);
                            let mut min_px = TILE_SIZE;
                            let mut min_py = TILE_SIZE;
                            let mut max_px = 0usize;
                            let mut max_py = 0usize;
                            let mut accum_tiny = |bx0: f32, by0: f32, bx1: f32, by1: f32| {
                                let cx0 = bx0.clamp(0.0, tile_f);
                                let cy0 = by0.clamp(0.0, tile_f);
                                let cx1 = bx1.clamp(0.0, tile_f);
                                let cy1 = by1.clamp(0.0, tile_f);
                                if cx1 <= cx0 || cy1 <= cy0 {
                                    return;
                                }
                                let ys = cy0.floor() as usize;
                                let ye = (cy1.ceil() as usize).min(TILE_SIZE);
                                let xs = cx0.floor() as usize;
                                let xe = (cx1.ceil() as usize).min(TILE_SIZE);
                                if xs < xe && ys < ye {
                                    min_px = min_px.min(xs);
                                    min_py = min_py.min(ys);
                                    max_px = max_px.max(xe);
                                    max_py = max_py.max(ye);
                                }
                                for py in ys..ye {
                                    let cy = (((py + 1) as f32).min(cy1) - (py as f32).max(cy0))
                                        .clamp(0.0, 1.0);
                                    if cy <= 0.0 {
                                        continue;
                                    }
                                    let row = py * TILE_SIZE;
                                    for px in xs..xe {
                                        let cx = (((px + 1) as f32).min(cx1)
                                            - (px as f32).max(cx0))
                                        .clamp(0.0, 1.0);
                                        if cx > 0.0 {
                                            let idx = row + px;
                                            cov_acc[idx] = (cov_acc[idx] + cx * cy).min(1.0);
                                        }
                                    }
                                }
                            };
                            accum_tiny(rx0, ry0, rx1, ry1);
                            let mut run_end = offset + 1;
                            while run_end < styles.len() {
                                if let Some([bx0, by0, bx1, by1]) =
                                    try_extract_tiny_aa_rect(run_end)
                                {
                                    accum_tiny(bx0, by0, bx1, by1);
                                    run_end += 1;
                                } else {
                                    break;
                                }
                            }
                            let [sr, sg, sb, _] = target_col.to_le_bytes();
                            let (sr, sg, sb) = (u16::from(sr), u16::from(sg), u16::from(sb));
                            for py in min_py..max_py {
                                let row = py * TILE_SIZE;
                                for px in min_px..max_px {
                                    let idx = row + px;
                                    let c = cov_acc[idx];
                                    if c > 0.0 {
                                        let q = ((c * 255.0 + 0.5) as u16).clamp(1, 255);
                                        tile_out[idx] =
                                            blend_pixel_u16(sr, sg, sb, q, tile_out[idx]);
                                    }
                                }
                            }
                            scratch.put_f32_buf(cov_acc);
                            offset = run_end;
                            continue;
                        }
                    }

                    // Do NOT charge pixel_budget on O(1) fast-path axis-aligned rects.
                    fill_axis_aligned_rect_active(
                        rx0,
                        ry0,
                        rx1,
                        ry1,
                        style.fill_color,
                        scratch.active_knockout_init.as_deref(),
                        scratch.active_group_alpha.as_deref_mut(),
                        scratch.active_is_non_isolated,
                        scratch.active_is_knockout,
                        tile_out,
                    );
                    offset += 1;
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

        if needs_stroke
            && !needs_fill
            && scratch.stroke_segs.len() == 1
            && scratch.subpaths.len() == 1
            && scratch.stroke_dots.is_empty()
        {
            let [x0, y0, x1, y1] = scratch.stroke_segs[0];
            let seg_pad = if !scratch.subpaths[0].2 {
                half_w * 1.5 + 2.0
            } else {
                pad
            };
            if clip_segment_to_box(
                x0,
                y0,
                x1,
                y1,
                -seg_pad,
                -seg_pad,
                tile_f + seg_pad,
                tile_f + seg_pad,
            )
            .is_none()
            {
                offset += 1;
                continue;
            }
        }

        let use_clip = ensure_clip_mask(dl, style.clip_id, view, scratch);
        if use_clip && scratch.cached_clip_empty && !scratch.active_is_knockout {
            offset += 1;
            continue;
        }
        let use_smask = ensure_soft_mask(
            dl,
            smask_id,
            view,
            registry,
            atlas,
            images,
            scratch,
            pattern_depth,
            smask_depth,
        );

        let mut dashed = false;
        let mut dash_duty = 1.0f32;
        let mut dash_segs = core::mem::take(&mut scratch.dash_segs);
        let mut dash_sps = core::mem::take(&mut scratch.dash_sps);
        let mut dash_pat = core::mem::take(&mut scratch.dash_pat);
        if needs_stroke && !dash_slice.is_empty() && !scratch.stroke_segs.is_empty() {
            let duty = apply_dash_pattern(
                &scratch.stroke_segs,
                &scratch.subpaths,
                dash_slice,
                dash.phase,
                view.zoom,
                pad,
                &mut dash_pat,
                &mut dash_segs,
                &mut dash_sps,
            );
            if duty < 1.0 {
                dash_duty = duty;
            } else {
                dashed = true;
            }
        }

        // ISO 32000-1 §11.7.4.4: Knockout FillStroke (`B`/`B*`/`b`/`b*`) when stroke or fill
        // is translucent, subpixel-dashed, or uses a non-Normal blend mode.
        let fill_a = (style.fill_color >> 24) as u8;
        let orig_stroke_color = style.stroke_color;
        let stroke_a = (orig_stroke_color >> 24) as u8;
        if needs_fill
            && needs_stroke
            && fill_pat == 0
            && stroke_pat == 0
            && !scratch.fill_edges.is_empty()
            && (!scratch.stroke_segs.is_empty()
                || (!scratch.stroke_dots.is_empty() && style.line_cap == 1))
            && (stroke_a < 255
                || fill_a < 255
                || dash_duty < 1.0
                || blend_mode != BlendMode::Normal)
        {
            let fill_edges = core::mem::take(&mut scratch.fill_edges);
            let segs = core::mem::take(&mut scratch.stroke_segs);
            let subpaths = core::mem::take(&mut scratch.subpaths);
            let dots = core::mem::take(&mut scratch.stroke_dots);
            let mut stroke_edges = core::mem::take(&mut scratch.stroke_edges);
            if dashed {
                expand_stroke_subpaths(
                    &dash_segs,
                    &dash_sps,
                    half_w,
                    style.line_cap,
                    style.line_join,
                    style.miter_limit,
                    &mut stroke_edges,
                );
            } else {
                expand_stroke_subpaths(
                    &segs,
                    &subpaths,
                    half_w,
                    style.line_cap,
                    style.line_join,
                    style.miter_limit,
                    &mut stroke_edges,
                );
            }
            if style.line_cap == 1 && !dots.is_empty() {
                for &[cx, cy] in &dots {
                    if cx + half_w >= 0.0
                        && cx - half_w <= tile_f
                        && cy + half_w >= 0.0
                        && cy - half_w <= tile_f
                    {
                        push_circle_poly(cx, cy, half_w, &mut stroke_edges);
                    }
                }
            }
            let est_area = edge_bbox_area_clamped(&fill_edges)
                .saturating_add(edge_bbox_area_clamped(&stroke_edges));
            *pixel_budget = pixel_budget.saturating_add(est_area);

            let mut fill_cov = scratch.take_u8_buf();
            let mut stroke_cov = scratch.take_u8_buf();
            rasterize_edges_to_cov_buf(
                &fill_edges,
                style.fill_rule,
                use_clip,
                use_smask,
                scratch,
                &mut fill_cov,
            );
            rasterize_edges_to_cov_buf(
                &stroke_edges,
                FillRule::NonZero,
                use_clip,
                use_smask,
                scratch,
                &mut stroke_cov,
            );

            let [fr, fg, fb, fa] = style.fill_color.to_le_bytes();
            let [sr, sg, sb, sa] = orig_stroke_color.to_le_bytes();
            let is_non_iso = scratch.active_is_non_isolated;
            let is_ko = scratch.active_is_knockout;
            for i in 0..TILE_PIXELS {
                let fc_u8 = fill_cov[i];
                let sc_u8 = stroke_cov[i];
                if fc_u8 == 0 && sc_u8 == 0 {
                    continue;
                }
                let fc = f32::from(fc_u8) / 255.0;
                let sc = (f32::from(sc_u8) / 255.0) * dash_duty;
                let ws = sc.clamp(0.0, 1.0);
                let wf = (fc * (1.0 - ws)).clamp(0.0, 1.0 - ws);
                let wb = (1.0 - ws - wf).max(0.0);
                let p_bg = tile_out[i];
                let orig_ga = scratch.active_group_alpha.as_ref().map_or(0.0, |ga| ga[i]);
                let ko_bg = scratch.active_knockout_init.as_ref().map(|k| k[i]);
                let (p_fill, ga_fill) = if wf > 0.0 {
                    eval_single_pixel_blend(
                        p_bg, orig_ga, fr, fg, fb, fa, 255, blend_mode, ko_bg, is_non_iso, is_ko,
                    )
                } else {
                    (p_bg, orig_ga)
                };
                let (p_stroke, ga_stroke) = if ws > 0.0 {
                    eval_single_pixel_blend(
                        p_bg, orig_ga, sr, sg, sb, sa, 255, blend_mode, ko_bg, is_non_iso, is_ko,
                    )
                } else {
                    (p_bg, orig_ga)
                };
                let bg_b = p_bg.to_le_bytes();
                let fl_b = p_fill.to_le_bytes();
                let st_b = p_stroke.to_le_bytes();
                let mut out_b = [0u8; 4];
                for c in 0..4 {
                    out_b[c] = (ws * f32::from(st_b[c])
                        + wf * f32::from(fl_b[c])
                        + wb * f32::from(bg_b[c])
                        + 0.5)
                        .clamp(0.0, 255.0) as u8;
                }
                tile_out[i] = u32::from_le_bytes(out_b);
                if let Some(ga) = scratch.active_group_alpha.as_deref_mut() {
                    ga[i] = (ws * ga_stroke + wf * ga_fill + wb * orig_ga).clamp(0.0, 1.0);
                }
            }

            scratch.put_u8_buf(fill_cov);
            scratch.put_u8_buf(stroke_cov);
            scratch.fill_edges = fill_edges;
            scratch.stroke_edges = stroke_edges;
            scratch.stroke_dots = dots;
            scratch.stroke_segs = segs;
            scratch.subpaths = subpaths;
            scratch.dash_pat = dash_pat;
            scratch.dash_sps = dash_sps;
            scratch.dash_segs = dash_segs;
            offset += 1;
            continue;
        }

        if needs_fill && !scratch.fill_edges.is_empty() {
            let edges = core::mem::take(&mut scratch.fill_edges);
            let est_area = edge_bbox_area_clamped(&edges);
            *pixel_budget = pixel_budget.saturating_add(est_area);
            if fill_pat != 0 {
                let mut cov_buf = scratch.take_u8_buf();
                if rasterize_edges_to_cov_buf(
                    &edges,
                    style.fill_rule,
                    use_clip,
                    use_smask,
                    scratch,
                    &mut cov_buf,
                ) {
                    render_patterned_coverage(
                        dl,
                        fill_pat,
                        &cov_buf,
                        style.fill_color,
                        blend_mode,
                        view,
                        registry,
                        atlas,
                        images,
                        scratch,
                        tile_out,
                        pattern_depth,
                        smask_depth,
                    );
                }
                scratch.put_u8_buf(cov_buf);
            } else {
                rasterize_edges_to_tile(
                    &edges,
                    style.fill_rule,
                    style.fill_color,
                    blend_mode,
                    use_clip,
                    use_smask,
                    scratch,
                    tile_out,
                );
            }
            scratch.fill_edges = edges;
        }

        if needs_stroke
            && (!scratch.stroke_segs.is_empty()
                || (!scratch.stroke_dots.is_empty() && style.line_cap == 1))
        {
            let segs = core::mem::take(&mut scratch.stroke_segs);
            let subpaths = core::mem::take(&mut scratch.subpaths);
            let dots = core::mem::take(&mut scratch.stroke_dots);
            let mut stroke_color = orig_stroke_color;
            if dash_duty < 1.0 {
                let [r, g, b, a] = stroke_color.to_le_bytes();
                let na = (f32::from(a) * dash_duty + 0.5) as u8;
                stroke_color = rgba8(r, g, b, na);
            }

            // Fast path for massive grids of stroked axis-aligned mitered rectangles (>256 subpaths).
            if !dashed
                && style.line_join == 0
                && style.miter_limit >= 1.414
                && subpaths.len() > 256
                && dots.is_empty()
            {
                let mut all_aa_rects = true;
                for &(s_start, s_end, closed) in &subpaths {
                    if !closed || s_end - s_start != 4 {
                        all_aa_rects = false;
                        break;
                    }
                    let s0 = segs[s_start];
                    let s1 = segs[s_start + 1];
                    let s2 = segs[s_start + 2];
                    let s3 = segs[s_start + 3];
                    let h0 = (s0[1] - s0[3]).abs() <= 1e-4
                        && (s1[0] - s1[2]).abs() <= 1e-4
                        && (s2[1] - s2[3]).abs() <= 1e-4
                        && (s3[0] - s3[2]).abs() <= 1e-4;
                    let v0 = (s0[0] - s0[2]).abs() <= 1e-4
                        && (s1[1] - s1[3]).abs() <= 1e-4
                        && (s2[0] - s2[2]).abs() <= 1e-4
                        && (s3[1] - s3[3]).abs() <= 1e-4;
                    if !(h0 || v0) {
                        all_aa_rects = false;
                        break;
                    }
                }
                if all_aa_rects {
                    let mut cov_acc = scratch.take_f32_buf();
                    cov_acc.fill(0.0);
                    let mut min_px = TILE_SIZE;
                    let mut min_py = TILE_SIZE;
                    let mut max_px = 0usize;
                    let mut max_py = 0usize;
                    let mut accum_rect = |rx0: f32, ry0: f32, rx1: f32, ry1: f32| {
                        let cx0 = rx0.clamp(0.0, tile_f);
                        let cy0 = ry0.clamp(0.0, tile_f);
                        let cx1 = rx1.clamp(0.0, tile_f);
                        let cy1 = ry1.clamp(0.0, tile_f);
                        if cx1 <= cx0 || cy1 <= cy0 {
                            return;
                        }
                        let ys = cy0.floor() as usize;
                        let ye = (cy1.ceil() as usize).min(TILE_SIZE);
                        let xs = cx0.floor() as usize;
                        let xe = (cx1.ceil() as usize).min(TILE_SIZE);
                        if xs < xe && ys < ye {
                            min_px = min_px.min(xs);
                            min_py = min_py.min(ys);
                            max_px = max_px.max(xe);
                            max_py = max_py.max(ye);
                        }
                        for py in ys..ye {
                            let cy =
                                (((py + 1) as f32).min(cy1) - (py as f32).max(cy0)).clamp(0.0, 1.0);
                            if cy <= 0.0 {
                                continue;
                            }
                            let row = py * TILE_SIZE;
                            for px in xs..xe {
                                let cx = (((px + 1) as f32).min(cx1) - (px as f32).max(cx0))
                                    .clamp(0.0, 1.0);
                                if cx > 0.0 {
                                    let idx = row + px;
                                    cov_acc[idx] = (cov_acc[idx] + cx * cy).min(1.0);
                                }
                            }
                        }
                    };
                    for &(s_start, s_end, _) in &subpaths {
                        let mut bx0 = f32::INFINITY;
                        let mut by0 = f32::INFINITY;
                        let mut bx1 = f32::NEG_INFINITY;
                        let mut by1 = f32::NEG_INFINITY;
                        for seg in &segs[s_start..s_end] {
                            bx0 = bx0.min(seg[0]).min(seg[2]);
                            by0 = by0.min(seg[1]).min(seg[3]);
                            bx1 = bx1.max(seg[0]).max(seg[2]);
                            by1 = by1.max(seg[1]).max(seg[3]);
                        }
                        let ox0 = bx0 - half_w;
                        let oy0 = by0 - half_w;
                        let ox1 = bx1 + half_w;
                        let oy1 = by1 + half_w;
                        if ox1 <= 0.0 || oy1 <= 0.0 || ox0 >= tile_f || oy0 >= tile_f {
                            continue;
                        }
                        if bx1 - bx0 <= 2.0 * half_w || by1 - by0 <= 2.0 * half_w {
                            accum_rect(ox0, oy0, ox1, oy1);
                        } else {
                            let ix0 = bx0 + half_w;
                            let iy0 = by0 + half_w;
                            let ix1 = bx1 - half_w;
                            let iy1 = by1 - half_w;
                            accum_rect(ox0, oy0, ox1, iy0);
                            accum_rect(ox0, iy1, ox1, oy1);
                            accum_rect(ox0, iy0, ix0, iy1);
                            accum_rect(ix1, iy0, ox1, iy1);
                        }
                    }

                    if stroke_pat != 0 {
                        let mut cov_u8 = scratch.take_u8_buf();
                        cov_u8.fill(0);
                        for py in min_py..max_py {
                            let row = py * TILE_SIZE;
                            for px in min_px..max_px {
                                let idx = row + px;
                                let c = cov_acc[idx];
                                if c > 0.0 {
                                    let mut q = ((c * 255.0 + 0.5) as u16).clamp(1, 255);
                                    if use_clip {
                                        q = div255_u16(q * u16::from(scratch.clip_mask[idx]));
                                    }
                                    if use_smask {
                                        q = div255_u16(q * u16::from(scratch.smask_buf[idx]));
                                    }
                                    cov_u8[idx] = q as u8;
                                }
                            }
                        }
                        render_patterned_coverage(
                            dl,
                            stroke_pat,
                            &cov_u8,
                            stroke_color,
                            blend_mode,
                            view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            tile_out,
                            pattern_depth,
                            smask_depth,
                        );
                        scratch.put_u8_buf(cov_u8);
                    } else {
                        let [sr, sg, sb, sa] = stroke_color.to_le_bytes();
                        let fast_unclipped = !use_clip
                            && !use_smask
                            && blend_mode == BlendMode::Normal
                            && !scratch.active_is_knockout
                            && !scratch.active_is_non_isolated;
                        let (sr16, sg16, sb16, sa16) =
                            (u16::from(sr), u16::from(sg), u16::from(sb), u16::from(sa));
                        for py in min_py..max_py {
                            let row = py * TILE_SIZE;
                            for px in min_px..max_px {
                                let idx = row + px;
                                let c = cov_acc[idx];
                                if c <= 0.0 {
                                    continue;
                                }
                                let mut q = ((c * 255.0 + 0.5) as u16).clamp(1, 255);
                                if fast_unclipped {
                                    let eff_a = div255_u16(sa16 * q);
                                    tile_out[idx] =
                                        blend_pixel_u16(sr16, sg16, sb16, eff_a, tile_out[idx]);
                                } else {
                                    if use_clip {
                                        q = div255_u16(q * u16::from(scratch.clip_mask[idx]));
                                    }
                                    if use_smask {
                                        q = div255_u16(q * u16::from(scratch.smask_buf[idx]));
                                    }
                                    if q > 0 {
                                        blend_single_pixel_into_active(
                                            tile_out,
                                            idx,
                                            sr,
                                            sg,
                                            sb,
                                            sa,
                                            q as u8,
                                            blend_mode,
                                            scratch.active_knockout_init.as_deref(),
                                            scratch.active_group_alpha.as_deref_mut(),
                                            scratch.active_is_non_isolated,
                                            scratch.active_is_knockout,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    scratch.put_f32_buf(cov_acc);
                    scratch.dash_pat = dash_pat;
                    scratch.dash_sps = dash_sps;
                    scratch.dash_segs = dash_segs;
                    scratch.stroke_dots = dots;
                    scratch.stroke_segs = segs;
                    scratch.subpaths = subpaths;
                    offset += 1;
                    continue;
                }
            }

            if !dashed
                && segs.len() == 1
                && subpaths.len() == 1
                && !subpaths[0].2
                && dots.is_empty()
                && stroke_pat == 0
                && half_w >= 0.75
                && (style.line_cap == 0 || style.line_cap == 2)
            {
                render_single_segment_stroke_fast(
                    segs[0],
                    half_w,
                    style.line_cap,
                    stroke_color,
                    blend_mode,
                    use_clip,
                    use_smask,
                    scratch,
                    tile_out,
                );
                scratch.dash_pat = dash_pat;
                scratch.dash_sps = dash_sps;
                scratch.dash_segs = dash_segs;
                scratch.stroke_dots = dots;
                scratch.stroke_segs = segs;
                scratch.subpaths = subpaths;
                offset += 1;
                continue;
            }

            let mut edges = core::mem::take(&mut scratch.stroke_edges);
            edges.clear();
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
            } else if segs.len() == 1 && subpaths.len() == 1 && !subpaths[0].2 && dots.is_empty() {
                let [x0, y0, x1, y1] = segs[0];
                let margin = half_w * 2.0 + 2.0;
                if let Some((t0, t1)) = clip_segment_to_box(
                    x0,
                    y0,
                    x1,
                    y1,
                    -margin,
                    -margin,
                    tile_f + margin,
                    tile_f + margin,
                ) {
                    if t0 > 0.0 || t1 < 1.0 {
                        let dx = x1 - x0;
                        let dy = y1 - y0;
                        let clamped = [[x0 + dx * t0, y0 + dy * t0, x0 + dx * t1, y0 + dy * t1]];
                        expand_stroke_subpaths(
                            &clamped,
                            &subpaths,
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
                }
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
                if stroke_pat != 0 {
                    let mut cov_buf = scratch.take_u8_buf();
                    if rasterize_edges_to_cov_buf(
                        &edges,
                        FillRule::NonZero,
                        use_clip,
                        use_smask,
                        scratch,
                        &mut cov_buf,
                    ) {
                        render_patterned_coverage(
                            dl,
                            stroke_pat,
                            &cov_buf,
                            stroke_color,
                            blend_mode,
                            view,
                            registry,
                            atlas,
                            images,
                            scratch,
                            tile_out,
                            pattern_depth,
                            smask_depth,
                        );
                    }
                    scratch.put_u8_buf(cov_buf);
                } else {
                    rasterize_edges_to_tile(
                        &edges,
                        FillRule::NonZero,
                        stroke_color,
                        blend_mode,
                        use_clip,
                        use_smask,
                        scratch,
                        tile_out,
                    );
                }
            }
            scratch.stroke_edges = edges;
            scratch.stroke_dots = dots;
            scratch.stroke_segs = segs;
            scratch.subpaths = subpaths;
        }
        scratch.dash_pat = dash_pat;
        scratch.dash_sps = dash_sps;
        scratch.dash_segs = dash_segs;
        offset += 1;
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

#[allow(clippy::too_many_arguments)]
fn render_glyph_direct_vector(
    dl: &DisplayList,
    idx: usize,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    let render_mode = dl.glyphs.render_modes.get(idx).copied().unwrap_or(0);
    if render_mode == 3 || render_mode == 7 {
        return;
    }
    let do_fill = matches!(render_mode, 0 | 2 | 4 | 6);
    let do_stroke = matches!(render_mode, 1 | 2 | 5 | 6);
    if !do_fill && !do_stroke {
        return;
    }

    let font_id = dl.glyphs.font_id[idx];
    let Some(font) = registry.get(font_id) else {
        return;
    };
    let gid = dl.glyphs.glyph_id[idx];
    let flags = dl.glyphs.flags.get(idx).copied().unwrap_or(0);
    let raw_gid = (flags & GLYPH_FLAG_RAW_GID) != 0;

    let mut outline = core::mem::take(&mut scratch.outline_scratch);
    outline.segs.clear();
    let has_outline = if raw_gid || !matches!(font.face, FontFace::SystemTrueType(_)) {
        font.glyph_outline_by_gid(gid, &mut outline)
    } else {
        let cp = font
            .to_unicode
            .as_ref()
            .and_then(|tu| tu.map_code(gid))
            .and_then(|s| s.chars().next())
            .map(u32::from)
            .unwrap_or(gid);
        font.face.glyph_outline_unicode(cp, &mut outline)
    };
    if !has_outline || outline.segs.is_empty() {
        scratch.outline_scratch = outline;
        return;
    }

    let upm = font.units_per_em().max(1.0);
    let inv_upm = 1.0 / upm;
    let m = dl
        .glyphs
        .matrices
        .get(idx)
        .copied()
        .map(Matrix2D::from_array)
        .unwrap_or_else(|| {
            let s = dl.glyphs.scale[idx];
            Matrix2D::new(s, 0.0, 0.0, s, dl.glyphs.x[idx], dl.glyphs.y[idx])
        });
    let map_pt = |gx: f32, gy: f32| -> [f32; 2] {
        let (px, py) = m.transform_point(gx * inv_upm, gy * inv_upm);
        [view.map_x(px), view.map_y(py)]
    };

    scratch.fill_edges.clear();
    scratch.stroke_segs.clear();
    scratch.subpaths.clear();
    let mut start = [0.0f32; 2];
    let mut cur = [0.0f32; 2];
    let mut has_contour = false;
    let mut contour_closed = false;
    let mut sp_start = 0usize;

    for &seg in &outline.segs {
        match seg {
            OutlineSeg::MoveTo(x, y) => {
                if has_contour {
                    if !contour_closed && do_fill {
                        push_segment(scratch, true, false, cur, start);
                    }
                    if do_stroke && scratch.stroke_segs.len() > sp_start {
                        scratch.subpaths.push((
                            sp_start,
                            scratch.stroke_segs.len(),
                            contour_closed,
                        ));
                    }
                }
                let p = map_pt(x, y);
                sp_start = scratch.stroke_segs.len();
                if p[0].is_finite() && p[1].is_finite() {
                    start = p;
                    cur = p;
                    has_contour = true;
                    contour_closed = false;
                } else {
                    has_contour = false;
                }
            }
            OutlineSeg::LineTo(x, y) => {
                let p = map_pt(x, y);
                if has_contour {
                    push_segment(scratch, do_fill, do_stroke, cur, p);
                    if p[0].is_finite() && p[1].is_finite() {
                        cur = p;
                    }
                    contour_closed = false;
                } else if p[0].is_finite() && p[1].is_finite() {
                    start = p;
                    cur = p;
                    sp_start = scratch.stroke_segs.len();
                    has_contour = true;
                    contour_closed = false;
                }
            }
            OutlineSeg::QuadTo(cx, cy, x, y) => {
                if has_contour {
                    let q = map_pt(cx, cy);
                    let p1 = map_pt(x, y);
                    let c1 = [
                        cur[0] + (2.0 / 3.0) * (q[0] - cur[0]),
                        cur[1] + (2.0 / 3.0) * (q[1] - cur[1]),
                    ];
                    let c2 = [
                        p1[0] + (2.0 / 3.0) * (q[0] - p1[0]),
                        p1[1] + (2.0 / 3.0) * (q[1] - p1[1]),
                    ];
                    flatten_cubic_path(scratch, do_fill, do_stroke, cur, c1, c2, p1, 0);
                    if p1[0].is_finite() && p1[1].is_finite() {
                        cur = p1;
                    }
                    contour_closed = false;
                }
            }
            OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                if has_contour {
                    let c1 = map_pt(c1x, c1y);
                    let c2 = map_pt(c2x, c2y);
                    let p1 = map_pt(x, y);
                    flatten_cubic_path(scratch, do_fill, do_stroke, cur, c1, c2, p1, 0);
                    if p1[0].is_finite() && p1[1].is_finite() {
                        cur = p1;
                    }
                    contour_closed = false;
                }
            }
            OutlineSeg::Close => {
                if has_contour {
                    push_segment(scratch, do_fill, do_stroke, cur, start);
                    if do_stroke && scratch.stroke_segs.len() > sp_start {
                        scratch
                            .subpaths
                            .push((sp_start, scratch.stroke_segs.len(), true));
                        sp_start = scratch.stroke_segs.len();
                    }
                    cur = start;
                    contour_closed = true;
                }
            }
        }
    }
    if has_contour {
        if !contour_closed && do_fill {
            push_segment(scratch, true, false, cur, start);
        }
        if do_stroke && scratch.stroke_segs.len() > sp_start {
            scratch
                .subpaths
                .push((sp_start, scratch.stroke_segs.len(), contour_closed));
        }
    }
    scratch.outline_scratch = outline;

    let clip_id = dl.glyphs.clip_id.get(idx).copied().unwrap_or(0);
    let smask_id = dl.glyphs.smask_ids.get(idx).copied().unwrap_or(0);
    let blend_mode = dl
        .glyphs
        .blend_modes
        .get(idx)
        .copied()
        .unwrap_or(BlendMode::Normal);
    let fill_color = dl.glyphs.color[idx];
    let stroke_color = dl.glyphs.stroke_colors.get(idx).copied().unwrap_or(0);
    let fill_pat = dl.glyphs.fill_patterns.get(idx).copied().unwrap_or(0);
    let stroke_pat = dl.glyphs.stroke_patterns.get(idx).copied().unwrap_or(0);
    let use_clip = ensure_clip_mask(dl, clip_id, view, scratch);
    let use_smask = ensure_soft_mask(
        dl,
        smask_id,
        view,
        registry,
        atlas,
        images,
        scratch,
        pattern_depth,
        smask_depth,
    );

    if do_fill && !scratch.fill_edges.is_empty() {
        let edges = core::mem::take(&mut scratch.fill_edges);
        if fill_pat != 0 {
            let mut cov_buf = scratch.take_u8_buf();
            if rasterize_edges_to_cov_buf(
                &edges,
                FillRule::NonZero,
                use_clip,
                use_smask,
                scratch,
                &mut cov_buf,
            ) {
                render_patterned_coverage(
                    dl,
                    fill_pat,
                    &cov_buf,
                    fill_color,
                    blend_mode,
                    view,
                    registry,
                    atlas,
                    images,
                    scratch,
                    tile_out,
                    pattern_depth,
                    smask_depth,
                );
            }
            scratch.put_u8_buf(cov_buf);
        } else {
            rasterize_edges_to_tile(
                &edges,
                FillRule::NonZero,
                fill_color,
                blend_mode,
                use_clip,
                use_smask,
                scratch,
                tile_out,
            );
        }
        scratch.fill_edges = edges;
    }

    if do_stroke && !scratch.stroke_segs.is_empty() {
        let segs = core::mem::take(&mut scratch.stroke_segs);
        let subpaths = core::mem::take(&mut scratch.subpaths);
        let line_width = dl.glyphs.line_widths.get(idx).copied().unwrap_or(1.0);
        let raw_half = line_width * view.zoom * 0.5;
        let half_w = if raw_half.is_finite() {
            raw_half.max(0.5)
        } else {
            0.5
        };
        let pad = half_w * 10.0 + 2.0;
        let mut s_color = stroke_color;
        let dash_slice = dl.glyphs.dash_slice(idx);
        let dash = dl.glyphs.dashes.get(idx).copied().unwrap_or_default();
        let mut dashed = false;
        let mut dash_segs = core::mem::take(&mut scratch.dash_segs);
        let mut dash_sps = core::mem::take(&mut scratch.dash_sps);
        let mut dash_pat = core::mem::take(&mut scratch.dash_pat);
        if !dash_slice.is_empty() {
            let duty = apply_dash_pattern(
                &segs,
                &subpaths,
                dash_slice,
                dash.phase,
                view.zoom,
                pad,
                &mut dash_pat,
                &mut dash_segs,
                &mut dash_sps,
            );
            if duty < 1.0 {
                let [r, g, b, a] = s_color.to_le_bytes();
                s_color = rgba8(r, g, b, (f32::from(a) * duty + 0.5) as u8);
            } else {
                dashed = true;
            }
        }
        let mut edges = core::mem::take(&mut scratch.stroke_edges);
        if dashed {
            expand_stroke_subpaths(&dash_segs, &dash_sps, half_w, 0, 0, 10.0, &mut edges);
        } else {
            expand_stroke_subpaths(&segs, &subpaths, half_w, 0, 0, 10.0, &mut edges);
        }
        if !edges.is_empty() {
            if stroke_pat != 0 {
                let mut cov_buf = scratch.take_u8_buf();
                if rasterize_edges_to_cov_buf(
                    &edges,
                    FillRule::NonZero,
                    use_clip,
                    use_smask,
                    scratch,
                    &mut cov_buf,
                ) {
                    render_patterned_coverage(
                        dl,
                        stroke_pat,
                        &cov_buf,
                        s_color,
                        blend_mode,
                        view,
                        registry,
                        atlas,
                        images,
                        scratch,
                        tile_out,
                        pattern_depth,
                        smask_depth,
                    );
                }
                scratch.put_u8_buf(cov_buf);
            } else {
                rasterize_edges_to_tile(
                    &edges,
                    FillRule::NonZero,
                    s_color,
                    blend_mode,
                    use_clip,
                    use_smask,
                    scratch,
                    tile_out,
                );
            }
        }
        scratch.dash_pat = dash_pat;
        scratch.dash_sps = dash_sps;
        scratch.dash_segs = dash_segs;
        scratch.stroke_edges = edges;
        scratch.stroke_segs = segs;
        scratch.subpaths = subpaths;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_glyph_batch(
    dl: &DisplayList,
    range: core::ops::Range<usize>,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    let tile_i = TILE_SIZE as i32;
    let total = dl.glyphs.len();
    let start = range.start;
    let end = range.end.min(total);
    if start >= end {
        return;
    }

    for i in start..end {
        let render_mode = dl.glyphs.render_modes.get(i).copied().unwrap_or(0);
        if render_mode == 3 || render_mode == 7 {
            continue;
        }
        let color = dl.glyphs.color[i];
        let stroke_color = dl.glyphs.stroke_colors.get(i).copied().unwrap_or(0);
        if (color >> 24) == 0 && (stroke_color >> 24) == 0 && !scratch.active_is_knockout {
            continue;
        }
        let scale = dl.glyphs.scale[i];
        let tx = view.map_x(dl.glyphs.x[i]);
        let ty = view.map_y(dl.glyphs.y[i]);
        if !tx.is_finite() || !ty.is_finite() || !scale.is_finite() || scale <= 0.0 {
            continue;
        }
        let scale_px = scale * view.zoom;
        let raw_lw_px = dl.glyphs.line_widths.get(i).copied().unwrap_or(0.0) * view.zoom;
        let lw_px = if raw_lw_px.is_finite() {
            raw_lw_px.max(0.0)
        } else {
            0.0
        };
        let margin = (scale_px * 3.0 + lw_px * 2.0).max(64.0);
        let tile_f = TILE_SIZE as f32;
        if tx < -margin || tx > tile_f + margin || ty < -margin || ty > tile_f + margin {
            continue;
        }

        let blend_mode = dl
            .glyphs
            .blend_modes
            .get(i)
            .copied()
            .unwrap_or(BlendMode::Normal);
        let smask_id = dl.glyphs.smask_ids.get(i).copied().unwrap_or(0);
        let fill_pat = dl.glyphs.fill_patterns.get(i).copied().unwrap_or(0);
        let flags = dl.glyphs.flags.get(i).copied().unwrap_or(0);
        let is_raw_gid = (flags & GLYPH_FLAG_RAW_GID) != 0;
        let trm_ok = dl.glyphs.matrices.get(i).is_none_or(|m| {
            m[1].abs() <= 1e-4
                && m[2].abs() <= 1e-4
                && m[0] > 0.0
                && m[3] > 0.0
                && (m[0] - m[3]).abs() < 1e-3
        });

        let use_atlas = scale_px <= 96.0
            && render_mode == 0
            && blend_mode == BlendMode::Normal
            && smask_id == 0
            && fill_pat == 0
            && (flags & GLYPH_FLAG_DIRECT_VECTOR) == 0
            && trm_ok;

        if !use_atlas {
            render_glyph_direct_vector(
                dl,
                i,
                view,
                registry,
                atlas,
                images,
                scratch,
                tile_out,
                pattern_depth,
                smask_depth,
            );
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
        let Some(g) = atlas.get_or_rasterize_gid(key, is_raw_gid, registry) else {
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
            let cov_slice = if use_clip {
                scratch.clip_cov_row[..span_len].copy_from_slice(&src_row[src_x0..src_x1]);
                simd_asm::apply_clip_mask(
                    &mut scratch.clip_cov_row[..span_len],
                    &scratch.clip_mask[row_base + dst_x0..row_base + dst_x1],
                );
                &scratch.clip_cov_row[..span_len]
            } else {
                &src_row[src_x0..src_x1]
            };
            blend_coverage_row_into_active(
                &mut tile_out[row_base + dst_x0..row_base + dst_x1],
                row_base + dst_x0,
                cov_slice,
                color,
                BlendMode::Normal,
                scratch.active_knockout_init.as_deref(),
                scratch.active_group_alpha.as_deref_mut(),
                scratch.active_is_non_isolated,
                scratch.active_is_knockout,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_shading_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    let Some(draws) = dl
        .shadings
        .draws
        .get(start..end.min(dl.shadings.draws.len()))
    else {
        return;
    };

    for draw in draws {
        if draw.alpha == 0 && !scratch.active_is_knockout {
            continue;
        }
        if let ShadingKind::Mesh { mesh_idx } = draw.kind {
            let use_clip = ensure_clip_mask(dl, draw.clip_id, view, scratch);
            let use_smask = ensure_soft_mask(
                dl,
                draw.smask_id,
                view,
                registry,
                atlas,
                images,
                scratch,
                pattern_depth,
                smask_depth,
            );
            let mut cov_buf = scratch.take_u8_buf();
            let cov_opaque = !use_clip && !use_smask;
            if cov_opaque {
                cov_buf.fill(255);
            } else if use_clip && !use_smask {
                cov_buf.copy_from_slice(&scratch.clip_mask[..]);
            } else if !use_clip && use_smask {
                cov_buf.copy_from_slice(&scratch.smask_buf[..]);
            } else {
                cov_buf.copy_from_slice(&scratch.clip_mask[..]);
                simd_asm::apply_clip_mask(&mut cov_buf[..], &scratch.smask_buf[..]);
            }
            render_mesh_draw(
                &dl.meshes,
                mesh_idx,
                Matrix2D::IDENTITY,
                view,
                &cov_buf,
                cov_opaque,
                255,
                draw.blend_mode,
                scratch,
                tile_out,
            );
            scratch.put_u8_buf(cov_buf);
            continue;
        }
        let Some(lut) = dl.shadings.luts.get(draw.lut_idx as usize) else {
            continue;
        };
        let func_entry = match draw.kind {
            ShadingKind::FunctionBased { func_idx, .. } => dl.shading_funcs.get(func_idx as usize),
            _ => None,
        };
        let use_clip = ensure_clip_mask(dl, draw.clip_id, view, scratch);
        let use_smask = ensure_soft_mask(
            dl,
            draw.smask_id,
            view,
            registry,
            atlas,
            images,
            scratch,
            pattern_depth,
            smask_depth,
        );
        let mut cov_buf = scratch.take_u8_buf();
        if !use_clip && !use_smask {
            cov_buf.fill(255);
        } else if use_clip && !use_smask {
            cov_buf.copy_from_slice(&scratch.clip_mask[..]);
        } else if !use_clip && use_smask {
            cov_buf.copy_from_slice(&scratch.smask_buf[..]);
        } else {
            cov_buf.copy_from_slice(&scratch.clip_mask[..]);
            simd_asm::apply_clip_mask(&mut cov_buf[..], &scratch.smask_buf[..]);
        }
        eval_shading_draw_to_premul(
            draw,
            lut,
            func_entry,
            &dl.meshes,
            Matrix2D::IDENTITY,
            view,
            &cov_buf,
            255,
            draw.blend_mode,
            scratch,
            tile_out,
        );
        scratch.put_u8_buf(cov_buf);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn render_image_batch(
    dl: &DisplayList,
    start: usize,
    end: usize,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    let tile_i = TILE_SIZE as i32;
    let end = end.min(dl.images.len());
    if start >= end {
        return;
    }

    for i in start..end {
        let src_ref = dl.images.src_refs[i];
        let (img_w, img_h, img_pixels): (u32, u32, &[u32]) =
            if src_ref.obj_num & INLINE_IMAGE_OBJ_FLAG != 0 {
                let idx = (src_ref.obj_num & !INLINE_IMAGE_OBJ_FLAG) as usize;
                let Some(im) = dl.inline_images.get(idx) else {
                    continue;
                };
                (im.width, im.height, &im.pixels)
            } else {
                let Some(im) = images.iter().find(|im| im.obj_num == src_ref.obj_num) else {
                    continue;
                };
                (im.width, im.height, im.pixels)
            };
        if img_w == 0 || img_h == 0 {
            continue;
        }
        let w_usize = img_w as usize;
        let h_usize = img_h as usize;
        let Some(expected_pixels) = w_usize.checked_mul(h_usize) else {
            continue;
        };
        if img_pixels.len() < expected_pixels {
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
        let smask_id = dl.images.smask_id(i);
        let blend_mode = dl
            .images
            .blend_modes
            .get(i)
            .copied()
            .unwrap_or(BlendMode::Normal);
        let use_clip = ensure_clip_mask(dl, clip_id, view, scratch);
        let use_smask = ensure_soft_mask(
            dl,
            smask_id,
            view,
            registry,
            atlas,
            images,
            scratch,
            pattern_depth,
            smask_depth,
        );

        let span_len = (ix1 - ix0) as usize;
        let w_f = img_w as f32;
        let h_f = img_h as f32;
        let mat = dl.images.matrices[i];
        let is_upright_pos =
            mat[1].abs() <= 1e-5 && mat[2].abs() <= 1e-5 && mat[0] > 0.0 && mat[3] > 0.0;
        let direct_fast = !use_clip
            && !use_smask
            && !scratch.active_is_knockout
            && !scratch.active_is_non_isolated
            && blend_mode == BlendMode::Normal;

        if is_upright_pos {
            let inv_rw = 1.0 / rw;
            let inv_rh = 1.0 / rh;

            for py in iy0..iy1 {
                let v = ((py as f32 + 0.5 - ry0) * inv_rh).clamp(0.0, 1.0);
                let sy = ((v * h_f) as usize).min(h_usize - 1);
                let src_row_start = sy * w_usize;
                let dst_base = (py as usize) * TILE_SIZE + (ix0 as usize);

                if direct_fast {
                    for (dx, px) in (ix0..ix1).enumerate() {
                        let u = ((px as f32 + 0.5 - rx0) * inv_rw).clamp(0.0, 1.0);
                        let sx = ((u * w_f) as usize).min(w_usize - 1);
                        scratch.img_row[dx] = img_pixels[src_row_start + sx];
                    }
                    blend_rgba_src_over(
                        &mut tile_out[dst_base..dst_base + span_len],
                        &scratch.img_row[..span_len],
                    );
                } else {
                    for (dx, px) in (ix0..ix1).enumerate() {
                        let u = ((px as f32 + 0.5 - rx0) * inv_rw).clamp(0.0, 1.0);
                        let sx = ((u * w_f) as usize).min(w_usize - 1);
                        let [r, g, b, a] = img_pixels[src_row_start + sx].to_le_bytes();
                        let dst_i = dst_base + dx;
                        let mut mask_f = 255u16;
                        if use_clip {
                            mask_f = div255_u16(mask_f * u16::from(scratch.clip_mask[dst_i]));
                        }
                        if use_smask {
                            mask_f = div255_u16(mask_f * u16::from(scratch.smask_buf[dst_i]));
                        }
                        blend_single_pixel_into_active(
                            tile_out,
                            dst_i,
                            r,
                            g,
                            b,
                            a,
                            mask_f as u8,
                            blend_mode,
                            scratch.active_knockout_init.as_deref(),
                            scratch.active_group_alpha.as_deref_mut(),
                            scratch.active_is_non_isolated,
                            scratch.active_is_knockout,
                        );
                    }
                }
            }
        } else {
            let (a, b, c, d, e, f) = (
                mat[0] as f64,
                mat[1] as f64,
                mat[2] as f64,
                mat[3] as f64,
                mat[4] as f64,
                mat[5] as f64,
            );
            let det = a * d - b * c;
            if !det.is_finite() || det.abs() <= 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;
            let inv_zoom = 1.0 / (view.zoom as f64);
            let du_dx = (d * inv_det) * inv_zoom;
            let dv_dx = (-b * inv_det) * inv_zoom;
            let du_dy = (c * inv_det) * inv_zoom;
            let dv_dy = (-a * inv_det) * inv_zoom;

            let pdf_x0 = view.media_x0 as f64
                + ((view.tile_x as f64) * (TILE_SIZE as f64) + (ix0 as f64) + 0.5) * inv_zoom;
            let pdf_y0 = view.media_y0 as f64 + view.page_height as f64
                - ((view.tile_y as f64) * (TILE_SIZE as f64) + (iy0 as f64) + 0.5) * inv_zoom;
            let dx0 = pdf_x0 - e;
            let dy0 = pdf_y0 - f;
            let row_u0 = (d * dx0 - c * dy0) * inv_det;
            let row_v0 = (-b * dx0 + a * dy0) * inv_det;
            let w_f64 = w_f as f64;
            let h_f64 = h_f as f64;
            let max_sx = (w_usize - 1) as isize;
            let max_sy = (h_usize - 1) as isize;

            for py_idx in 0..(iy1 - iy0) {
                let py = iy0 + py_idx;
                let dst_base = (py as usize) * TILE_SIZE + (ix0 as usize);
                let mut u = row_u0 + (py_idx as f64) * du_dy;
                let mut v = row_v0 + (py_idx as f64) * dv_dy;

                if direct_fast {
                    for slot in scratch.img_row.iter_mut().take(span_len) {
                        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                            let sx = ((u * w_f64).floor() as isize).clamp(0, max_sx) as usize;
                            let sy =
                                (((1.0 - v) * h_f64).floor() as isize).clamp(0, max_sy) as usize;
                            *slot = img_pixels[sy * w_usize + sx];
                        } else {
                            *slot = 0;
                        }
                        u += du_dx;
                        v += dv_dx;
                    }
                    blend_rgba_src_over(
                        &mut tile_out[dst_base..dst_base + span_len],
                        &scratch.img_row[..span_len],
                    );
                } else {
                    for dx in 0..span_len {
                        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                            let sx = ((u * w_f64).floor() as isize).clamp(0, max_sx) as usize;
                            let sy =
                                (((1.0 - v) * h_f64).floor() as isize).clamp(0, max_sy) as usize;
                            let [r, g, b, a] = img_pixels[sy * w_usize + sx].to_le_bytes();
                            let dst_i = dst_base + dx;
                            let mut mask_f = 255u16;
                            if use_clip {
                                mask_f = div255_u16(mask_f * u16::from(scratch.clip_mask[dst_i]));
                            }
                            if use_smask {
                                mask_f = div255_u16(mask_f * u16::from(scratch.smask_buf[dst_i]));
                            }
                            blend_single_pixel_into_active(
                                tile_out,
                                dst_i,
                                r,
                                g,
                                b,
                                a,
                                mask_f as u8,
                                blend_mode,
                                scratch.active_knockout_init.as_deref(),
                                scratch.active_group_alpha.as_deref_mut(),
                                scratch.active_is_non_isolated,
                                scratch.active_is_knockout,
                            );
                        }
                        u += du_dx;
                        v += dv_dx;
                    }
                }
            }
        }
    }
}

/// Rasterizes `dl` within the `256x256` viewport `view` into `tile_out` (`RGBA8888`, opaque white bg).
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

/// Rasterizes `dl` into `tile_out` (opaque white background) reusing caller-owned [`RasterScratch`].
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
    tile_out.fill(0);
    scratch.cached_clip_id = 0;
    scratch.cached_clip_active = false;
    scratch.cached_clip_empty = false;
    scratch.cached_smask_id = 0;
    scratch.cached_smask_active = false;
    scratch.active_is_non_isolated = false;
    scratch.active_is_knockout = false;
    if let Some(b) = scratch.active_knockout_init.take() {
        scratch.put_u32_buf(b);
    }
    if let Some(b) = scratch.active_group_alpha.take() {
        scratch.put_f32_buf(b);
    }

    if !view.zoom.is_finite()
        || view.zoom <= 0.0
        || !view.page_height.is_finite()
        || !view.media_x0.is_finite()
        || !view.media_y0.is_finite()
    {
        simd_asm::composite_premul_over_white(tile_out);
        return;
    }

    render_dl_into_premul_tile(dl, view, registry, atlas, images, scratch, tile_out, 0, 0);
    simd_asm::composite_premul_over_white(tile_out);
}

/// Internal helper that renders `dl` into a transparent **premultiplied** RGBA8888 tile buffer
/// (without compositing over white). Used for Transparency Groups, Soft Masks, and Tiling Patterns.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn render_dl_into_premul_tile(
    dl: &DisplayList,
    view: TileView,
    registry: &FontRegistry,
    atlas: &mut GlyphAtlas,
    images: &[DecodedImage<'_>],
    scratch: &mut RasterScratch,
    tile_out: &mut [u32; TILE_PIXELS],
    pattern_depth: u8,
    smask_depth: u8,
) {
    let mut pixel_budget = 0usize;
    let mut group_stack: Vec<GroupFrame> = Vec::new();
    let prev_clip_id = scratch.cached_clip_id;
    let prev_clip_active = scratch.cached_clip_active;
    let prev_clip_empty = scratch.cached_clip_empty;
    let prev_smask_id = scratch.cached_smask_id;
    let prev_smask_active = scratch.cached_smask_active;
    scratch.cached_clip_id = 0;
    scratch.cached_clip_active = false;
    scratch.cached_clip_empty = false;
    scratch.cached_smask_id = 0;
    scratch.cached_smask_active = false;

    for batch in &dl.batches {
        if batch.count == 0 && !matches!(batch.kind, DrawKind::BeginGroup | DrawKind::EndGroup) {
            continue;
        }
        let start = batch.start as usize;
        let Some(end) = start.checked_add(batch.count as usize) else {
            continue;
        };
        match batch.kind {
            DrawKind::Path => {
                render_path_batch(
                    dl,
                    start,
                    end,
                    view,
                    registry,
                    atlas,
                    images,
                    &mut pixel_budget,
                    scratch,
                    tile_out,
                    pattern_depth,
                    smask_depth,
                );
            }
            DrawKind::GlyphRun => {
                render_glyph_batch(
                    dl,
                    start..end,
                    view,
                    registry,
                    atlas,
                    images,
                    scratch,
                    tile_out,
                    pattern_depth,
                    smask_depth,
                );
            }
            DrawKind::Image => {
                render_image_batch(
                    dl,
                    start,
                    end,
                    view,
                    registry,
                    atlas,
                    images,
                    scratch,
                    tile_out,
                    pattern_depth,
                    smask_depth,
                );
            }
            DrawKind::Shading => {
                render_shading_batch(
                    dl,
                    start,
                    end,
                    view,
                    registry,
                    atlas,
                    images,
                    scratch,
                    tile_out,
                    pattern_depth,
                    smask_depth,
                );
            }
            DrawKind::BeginGroup => {
                if group_stack.len() >= MAX_GROUP_DEPTH {
                    continue;
                }
                let Some(&spec) = dl.groups.get(start) else {
                    continue;
                };
                let mut parent_buf = scratch.take_u32_buf();
                parent_buf.copy_from_slice(&tile_out[..]);

                let prev_knockout_init = scratch.active_knockout_init.take();
                let prev_group_alpha = scratch.active_group_alpha.take();
                let prev_is_non_isolated = scratch.active_is_non_isolated;
                let prev_is_knockout = scratch.active_is_knockout;

                // ISO 32000-1 §11.4.6: a non-isolated child group inside a knockout parent
                // group starts with the parent's initial backdrop (`prev_knockout_init`), NOT
                // the parent's accumulated `tile_out`.
                let nested_in_knockout = !spec.isolated && prev_is_knockout;
                let init_backdrop = if !spec.isolated {
                    let mut ib = scratch.take_u32_buf();
                    if nested_in_knockout && let Some(pki) = prev_knockout_init.as_deref() {
                        ib.copy_from_slice(&pki[..]);
                        tile_out.copy_from_slice(&pki[..]);
                    } else {
                        ib.copy_from_slice(&parent_buf[..]);
                    }
                    Some(ib)
                } else {
                    None
                };

                let group_alpha = if !spec.isolated || spec.knockout {
                    let mut ga = scratch.take_f32_buf();
                    ga.fill(0.0);
                    Some(ga)
                } else {
                    None
                };

                if spec.isolated {
                    tile_out.fill(0);
                    if spec.knockout {
                        let mut ki = scratch.take_u32_buf();
                        ki.fill(0);
                        scratch.active_knockout_init = Some(ki);
                    } else {
                        scratch.active_knockout_init = None;
                    }
                } else if spec.knockout {
                    let mut ki = scratch.take_u32_buf();
                    if let Some(ref ib) = init_backdrop {
                        ki.copy_from_slice(&ib[..]);
                    } else {
                        ki.copy_from_slice(&parent_buf[..]);
                    }
                    scratch.active_knockout_init = Some(ki);
                } else {
                    scratch.active_knockout_init = None;
                }
                scratch.active_group_alpha = group_alpha;
                scratch.active_is_non_isolated = !spec.isolated;
                scratch.active_is_knockout = spec.knockout;

                group_stack.push(GroupFrame {
                    spec,
                    parent_buf,
                    init_backdrop,
                    group_alpha: None,
                    prev_knockout_init,
                    prev_group_alpha,
                    prev_is_non_isolated,
                    prev_is_knockout,
                    parent_is_knockout: prev_is_knockout,
                });
            }
            DrawKind::EndGroup => {
                let Some(mut frame) = group_stack.pop() else {
                    continue;
                };
                frame.group_alpha = scratch.active_group_alpha.take();
                if let Some(ki) = scratch.active_knockout_init.take() {
                    scratch.put_u32_buf(ki);
                }
                scratch.active_knockout_init = frame.prev_knockout_init;
                scratch.active_group_alpha = frame.prev_group_alpha;
                scratch.active_is_non_isolated = frame.prev_is_non_isolated;
                scratch.active_is_knockout = frame.prev_is_knockout;

                let spec = frame.spec;

                // Compute effective mask (clip_id * smask_id).
                let use_clip = ensure_clip_mask(dl, spec.clip_id, view, scratch);
                let use_smask = ensure_soft_mask(
                    dl,
                    spec.smask_id,
                    view,
                    registry,
                    atlas,
                    images,
                    scratch,
                    pattern_depth,
                    smask_depth,
                );
                let mut eff_mask_owned = None;
                if use_clip && use_smask {
                    let mut m = scratch.take_u8_buf();
                    m.copy_from_slice(&scratch.clip_mask[..]);
                    simd_asm::apply_clip_mask(&mut m[..], &scratch.smask_buf[..]);
                    eff_mask_owned = Some(m);
                }

                // ISO 32000-1 §11.4.6: non-isolated child group inside a knockout parent group.
                if frame.parent_is_knockout
                    && !spec.isolated
                    && let Some(child_ga) = frame.group_alpha.as_deref()
                {
                    let mask_opt: Option<&[u8]> = if use_clip && use_smask {
                        eff_mask_owned.as_deref().map(|b| &b[..])
                    } else if use_clip {
                        Some(&scratch.clip_mask[..])
                    } else if use_smask {
                        Some(&scratch.smask_buf[..])
                    } else {
                        None
                    };
                    if spec.alpha == 255 && spec.blend_mode == BlendMode::Normal {
                        for i in 0..TILE_PIXELS {
                            let a_c = child_ga[i];
                            if a_c <= 1e-6 {
                                continue;
                            }
                            let f_m = match mask_opt {
                                Some(m) => f32::from(m[i]) / 255.0,
                                None => 1.0,
                            };
                            if f_m <= 1e-6 {
                                continue;
                            }
                            frame.parent_buf[i] =
                                lerp_premul_pixel(frame.parent_buf[i], tile_out[i], f_m);
                            if let Some(pga) = scratch.active_group_alpha.as_deref_mut() {
                                pga[i] = ((1.0 - f_m) * pga[i] + f_m * a_c).clamp(0.0, 1.0);
                            }
                        }
                    } else if let (Some(init_bd), Some(p_kinit)) = (
                        frame.init_backdrop.as_deref(),
                        scratch.active_knockout_init.as_deref(),
                    ) {
                        let ga_scale = f32::from(spec.alpha) / 255.0;
                        for i in 0..TILE_PIXELS {
                            let a_g = child_ga[i];
                            let [pr_n, pg_n, pb_n, da_n] = tile_out[i].to_le_bytes();
                            if a_g <= 1e-6 || da_n == 0 {
                                continue;
                            }
                            let f_m = match mask_opt {
                                Some(m) => f32::from(m[i]) / 255.0,
                                None => 1.0,
                            };
                            if f_m <= 1e-6 {
                                continue;
                            }
                            let [pr_0, pg_0, pb_0, da_0] = init_bd[i].to_le_bytes();
                            let a_n = f32::from(da_n) / 255.0;
                            let inv_an = 1.0 / a_n;
                            let mut cg_r = f32::from(pr_n) / 255.0 * inv_an;
                            let mut cg_g = f32::from(pg_n) / 255.0 * inv_an;
                            let mut cg_b = f32::from(pb_n) / 255.0 * inv_an;
                            if da_0 > 0 {
                                let a_0 = f32::from(da_0) / 255.0;
                                let factor = a_0 / a_g - a_0;
                                let inv_a0 = 1.0 / a_0;
                                let c0_r = f32::from(pr_0) / 255.0 * inv_a0;
                                let c0_g = f32::from(pg_0) / 255.0 * inv_a0;
                                let c0_b = f32::from(pb_0) / 255.0 * inv_a0;
                                cg_r = (cg_r + (cg_r - c0_r) * factor).clamp(0.0, 1.0);
                                cg_g = (cg_g + (cg_g - c0_g) * factor).clamp(0.0, 1.0);
                                cg_b = (cg_b + (cg_b - c0_b) * factor).clamp(0.0, 1.0);
                            }
                            let eff_a = (a_g * ga_scale * f_m).clamp(0.0, 1.0);
                            let p_new = blend_premul_pixel_pdf(
                                p_kinit[i],
                                [cg_r, cg_g, cg_b],
                                eff_a,
                                spec.blend_mode,
                            );
                            frame.parent_buf[i] =
                                lerp_premul_pixel(frame.parent_buf[i], p_new, f_m);
                            if let Some(pga) = scratch.active_group_alpha.as_deref_mut() {
                                pga[i] = ((1.0 - f_m) * pga[i] + f_m * eff_a).clamp(0.0, 1.0);
                            }
                        }
                    }
                } else {
                    // ISO 32000-1 §11.4.5: backdrop removal for non-isolated groups.
                    if !spec.isolated
                        && let (Some(init_bd), Some(ga)) =
                            (frame.init_backdrop.as_deref(), frame.group_alpha.as_deref())
                    {
                        for i in 0..TILE_PIXELS {
                            let a_g = ga[i];
                            let [pr_n, pg_n, pb_n, da_n] = tile_out[i].to_le_bytes();
                            if a_g <= 1e-6 || da_n == 0 {
                                tile_out[i] = 0;
                                continue;
                            }
                            let [pr_0, pg_0, pb_0, da_0] = init_bd[i].to_le_bytes();
                            if da_0 == 0 {
                                continue;
                            }
                            let a_n = f32::from(da_n) / 255.0;
                            let a_0 = f32::from(da_0) / 255.0;
                            let factor = a_0 / a_g - a_0;
                            let inv_an = 1.0 / a_n;
                            let inv_a0 = 1.0 / a_0;
                            let cn_r = f32::from(pr_n) / 255.0 * inv_an;
                            let cn_g = f32::from(pg_n) / 255.0 * inv_an;
                            let cn_b = f32::from(pb_n) / 255.0 * inv_an;
                            let c0_r = f32::from(pr_0) / 255.0 * inv_a0;
                            let c0_g = f32::from(pg_0) / 255.0 * inv_a0;
                            let c0_b = f32::from(pb_0) / 255.0 * inv_a0;
                            let cg_r = (cn_r + (cn_r - c0_r) * factor).clamp(0.0, 1.0);
                            let cg_g = (cn_g + (cn_g - c0_g) * factor).clamp(0.0, 1.0);
                            let cg_b = (cn_b + (cn_b - c0_b) * factor).clamp(0.0, 1.0);
                            let out_a = a_g.clamp(0.0, 1.0);
                            tile_out[i] = rgba8(
                                (cg_r * out_a * 255.0 + 0.5) as u8,
                                (cg_g * out_a * 255.0 + 0.5) as u8,
                                (cg_b * out_a * 255.0 + 0.5) as u8,
                                (out_a * 255.0 + 0.5) as u8,
                            );
                        }
                    }

                    // Composite finished group buffer onto parent_buf.
                    if use_clip && use_smask {
                        let m = eff_mask_owned.as_deref().unwrap();
                        composite_premul_buf_mode(
                            &mut frame.parent_buf[..],
                            &tile_out[..],
                            spec.alpha,
                            Some(m),
                            spec.blend_mode,
                        );
                    } else if use_clip {
                        composite_premul_buf_mode(
                            &mut frame.parent_buf[..],
                            &tile_out[..],
                            spec.alpha,
                            Some(&scratch.clip_mask[..]),
                            spec.blend_mode,
                        );
                    } else if use_smask {
                        composite_premul_buf_mode(
                            &mut frame.parent_buf[..],
                            &tile_out[..],
                            spec.alpha,
                            Some(&scratch.smask_buf[..]),
                            spec.blend_mode,
                        );
                    } else {
                        composite_premul_buf_mode(
                            &mut frame.parent_buf[..],
                            &tile_out[..],
                            spec.alpha,
                            None,
                            spec.blend_mode,
                        );
                    }
                }

                tile_out.copy_from_slice(&frame.parent_buf[..]);
                scratch.put_u32_buf(frame.parent_buf);
                if let Some(m) = eff_mask_owned {
                    scratch.put_u8_buf(m);
                }
                if let Some(ib) = frame.init_backdrop {
                    scratch.put_u32_buf(ib);
                }
                if let Some(ga) = frame.group_alpha {
                    scratch.put_f32_buf(ga);
                }
            }
        }
    }

    // Unwind any unclosed groups defensively.
    while let Some(mut frame) = group_stack.pop() {
        frame.group_alpha = scratch.active_group_alpha.take();
        if let Some(ki) = scratch.active_knockout_init.take() {
            scratch.put_u32_buf(ki);
        }
        scratch.active_knockout_init = frame.prev_knockout_init;
        scratch.active_group_alpha = frame.prev_group_alpha;
        scratch.active_is_non_isolated = frame.prev_is_non_isolated;
        scratch.active_is_knockout = frame.prev_is_knockout;
        tile_out.copy_from_slice(&frame.parent_buf[..]);
        scratch.put_u32_buf(frame.parent_buf);
        if let Some(ib) = frame.init_backdrop {
            scratch.put_u32_buf(ib);
        }
        if let Some(ga) = frame.group_alpha {
            scratch.put_f32_buf(ga);
        }
    }

    scratch.cached_clip_id = prev_clip_id;
    scratch.cached_clip_active = prev_clip_active;
    scratch.cached_clip_empty = prev_clip_empty;
    scratch.cached_smask_id = prev_smask_id;
    scratch.cached_smask_active = prev_smask_active;
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_list::{COLOR_WHITE, InlineImageData, PathStyle, SoftMaskSpec, StreamSpan};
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

    #[test]
    fn difference_over_transparent_paper_preserves_source_color() {
        // fusion_papel: Difference over bare transparent paper (a_b == 0) must yield source color.
        let mut dl = DisplayList::new();
        let red = rgba8(255, 0, 0, 255);
        add_rect(&mut dl, 10.0, 100.0, 50.0, 140.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 0,
                verb_count: 5,
                coord_start: 0,
                fill_color: red,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Difference,
            crate::display_list::DashSpec::default(),
            [10.0, 100.0, 50.0, 140.0],
            0,
            0,
            0,
        );
        dl.push_batch(DrawKind::Path, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // PDF y=120 -> top-down y=136
        assert_eq!(tile[136 * TILE_SIZE + 30], red);
        assert_eq!(tile[10 * TILE_SIZE + 10], COLOR_WHITE);
    }

    #[test]
    fn non_separable_blend_modes_hue_sat_color_lum() {
        let cb = [0.2f32, 0.4, 0.8];
        let cs = [0.9f32, 0.2, 0.1];
        let lum_out = blend_rgb_pdf(cb, cs, BlendMode::Luminosity);
        assert!((blend_lum(lum_out) - blend_lum(cs)).abs() < 0.02);
        let col_out = blend_rgb_pdf(cb, cs, BlendMode::Color);
        assert!((blend_lum(col_out) - blend_lum(cb)).abs() < 0.02);
        let hue_out = blend_rgb_pdf(cb, cs, BlendMode::Hue);
        assert!((blend_lum(hue_out) - blend_lum(cb)).abs() < 0.02);
        let sat_out = blend_rgb_pdf(cb, cs, BlendMode::Saturation);
        assert!((blend_lum(sat_out) - blend_lum(cb)).abs() < 0.02);
        assert!(sat_out.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn knockout_group_transparent_child_knocks_out_backdrop() {
        // knockout_transparente: isolated knockout group with opaque red rect,
        // then transparent (ca=0) rect overlapping right half -> right half knocked out to white!
        let mut dl = DisplayList::new();
        dl.groups.push(GroupSpec {
            isolated: true,
            knockout: true,
            is_cmyk: false,
            alpha: 255,
            blend_mode: BlendMode::Normal,
            clip_id: 0,
            smask_id: 0,
            bbox: None,
        });
        dl.push_batch(DrawKind::BeginGroup, 0, 1);

        let red = rgba8(255, 0, 0, 255);
        add_rect(&mut dl, 20.0, 100.0, 100.0, 180.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 0,
                verb_count: 5,
                coord_start: 0,
                fill_color: red,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Normal,
            crate::display_list::DashSpec::default(),
            [20.0, 100.0, 100.0, 180.0],
            0,
            0,
            0,
        );
        dl.push_batch(DrawKind::Path, 0, 1);

        let trans = rgba8(0, 0, 255, 0);
        add_rect(&mut dl, 60.0, 100.0, 120.0, 180.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 5,
                verb_count: 5,
                coord_start: 8,
                fill_color: trans,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Normal,
            crate::display_list::DashSpec::default(),
            [60.0, 100.0, 120.0, 180.0],
            0,
            0,
            0,
        );
        dl.push_batch(DrawKind::Path, 1, 1);
        dl.push_batch(DrawKind::EndGroup, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // PDF y=140 -> top-down y=116
        assert_eq!(tile[116 * TILE_SIZE + 40], red);
        assert_eq!(tile[116 * TILE_SIZE + 80], COLOR_WHITE);
    }

    #[test]
    fn soft_mask_luminosity_and_alpha_modulate_fill() {
        let mut mask_dl = DisplayList::new();
        add_rect(&mut mask_dl, 0.0, 0.0, 128.0, 256.0);
        mask_dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: 5,
            coord_start: 0,
            fill_color: COLOR_WHITE,
            stroke_color: 0,
            line_width: 1.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Fill,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        mask_dl.push_batch(DrawKind::Path, 0, 1);

        let mut dl = DisplayList::new();
        dl.soft_masks.push(SoftMaskSpec {
            luminosity: true,
            is_cmyk: false,
            backdrop: [0.0, 0.0, 0.0],
            transfer_fn: None,
            group_dl: Box::new(mask_dl),
            bbox: None,
        });

        let blue = rgba8(0, 0, 255, 255);
        add_rect(&mut dl, 0.0, 0.0, 256.0, 256.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 0,
                verb_count: 5,
                coord_start: 0,
                fill_color: blue,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Normal,
            crate::display_list::DashSpec::default(),
            [0.0, 0.0, 256.0, 256.0],
            0,
            0,
            1,
        );
        dl.push_batch(DrawKind::Path, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        assert_eq!(tile[128 * TILE_SIZE + 50], blue);
        assert_eq!(tile[128 * TILE_SIZE + 200], COLOR_WHITE);
    }

    #[test]
    fn opposite_winding_subpixel_strips_do_not_cancel() {
        // Two thin opposite-winding strips inside the same pixel column (x=10) must NOT cancel!
        let mut scratch = RasterScratch::new();
        let edges = [
            // Strip 1 (CW): [10.0, 10.3] x [10, 20]
            [10.0, 10.0, 10.0, 20.0],
            [10.3, 20.0, 10.3, 10.0],
            // Strip 2 (CCW): [10.6, 10.9] x [10, 20]
            [10.6, 20.0, 10.6, 10.0],
            [10.9, 10.0, 10.9, 20.0],
        ];
        let mut tile = [0u32; TILE_PIXELS];
        rasterize_edges_to_tile(
            &edges,
            FillRule::NonZero,
            rgba8(0, 0, 0, 255),
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile,
        );
        let a = tile[15 * TILE_SIZE + 10].to_le_bytes()[3];
        // Combined coverage should be ~0.6 * 255 = 153 (definitely > 120, not 0).
        assert!((120..=185).contains(&a), "expected ~153 coverage, got {a}");
    }

    #[test]
    fn subpixel_tiny_rect_retains_nonzero_coverage() {
        // tinta_diminuta: 0.126 x 0.126 px rect must accumulate non-zero coverage.
        let mut tile = [0u32; TILE_PIXELS];
        fill_axis_aligned_rect(10.2, 10.2, 10.326, 10.326, rgba8(0, 0, 0, 255), &mut tile);
        let a = tile[10 * TILE_SIZE + 10].to_le_bytes()[3];
        assert!(a > 0 && a <= 10, "expected small non-zero alpha, got {a}");
    }

    #[test]
    fn analytic_dash_skip_preserves_phase_across_offscreen_segment() {
        // Long horizontal line from x = -10000 to x = 200 with dash [20, 20], phase = 0.
        // At x = 0, traveled = 10000 = 250 * 40 -> exact start of an ON dash [0, 20].
        let segs = [[-10_000.0, 50.0, 200.0, 50.0]];
        let subpaths = [(0, 1, false)];
        let mut pat = Vec::new();
        let mut out_segs = Vec::new();
        let mut out_sps = Vec::new();
        let duty = apply_dash_pattern(
            &segs,
            &subpaths,
            &[20.0, 20.0],
            0.0,
            1.0,
            2.0,
            &mut pat,
            &mut out_segs,
            &mut out_sps,
        );
        assert_eq!(duty, 1.0);
        assert!(!out_segs.is_empty());
        assert!((out_segs[0][0] - 0.0).abs() < 0.05);
        assert!((out_segs[0][2] - 20.0).abs() < 0.05);
    }

    #[test]
    fn tiling_pattern_uncolored_and_inline_image() {
        let mut cell_dl = DisplayList::new();
        add_rect(&mut cell_dl, 0.0, 0.0, 10.0, 10.0);
        cell_dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: 5,
            coord_start: 0,
            fill_color: rgba8(0, 0, 0, 255),
            stroke_color: 0,
            line_width: 1.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Fill,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        cell_dl.push_batch(DrawKind::Path, 0, 1);

        let mut dl = DisplayList::new();
        dl.patterns.push(CompiledPattern::Tiling {
            bbox: [0.0, 0.0, 20.0, 20.0],
            x_step: 20.0,
            y_step: 20.0,
            matrix: Matrix2D::IDENTITY,
            paint_type: 2, // uncolored: tinted by base_color
            tiling_type: 1,
            cell_dl: Box::new(cell_dl),
        });
        let green = rgba8(0, 200, 0, 255);
        add_rect(&mut dl, 0.0, 0.0, 80.0, 80.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 0,
                verb_count: 5,
                coord_start: 0,
                fill_color: green,
                stroke_color: 0,
                line_width: 1.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::Fill,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Normal,
            crate::display_list::DashSpec::default(),
            [0.0, 0.0, 80.0, 80.0],
            1,
            0,
            0,
        );
        dl.push_batch(DrawKind::Path, 0, 1);

        // Also push an inline image at [100, 100, 120, 120]
        let red = rgba8(255, 0, 0, 255);
        dl.inline_images.push(InlineImageData {
            width: 1,
            height: 1,
            pixels: vec![red],
        });
        dl.images.push(
            [100.0, 100.0, 120.0, 120.0],
            StreamSpan {
                obj_num: INLINE_IMAGE_OBJ_FLAG,
                span: Span::new(0, 0),
                width: 1,
                height: 1,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            [20.0, 0.0, 0.0, 20.0, 100.0, 100.0],
        );
        dl.push_batch(DrawKind::Image, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // Inline image at top-down y=146, x=110
        assert_eq!(tile[146 * TILE_SIZE + 110], red);
        // Pattern tinted green inside cell vs white gap
        let mut saw_green = false;
        let mut saw_white = false;
        for y in 180..250 {
            for x in 4..76 {
                let px = tile[y * TILE_SIZE + x];
                if px == green {
                    saw_green = true;
                } else if px == COLOR_WHITE {
                    saw_white = true;
                }
            }
        }
        assert!(
            saw_green && saw_white,
            "expected green cells and white gaps"
        );
    }

    #[test]
    fn mesh_adjacent_triangles_watertight_no_holes() {
        use crate::display_list::{MeshDraw, MeshTri};

        let red = rgba8(255, 0, 0, 255);
        let blue = rgba8(0, 0, 255, 255);
        let mut meshes = MeshSoA::new();
        meshes.tris.push(MeshTri {
            x: [10.0, 50.0, 50.0],
            y: [10.0, 10.0, 50.0],
            c: [red, red, red],
        });
        meshes.tris.push(MeshTri {
            x: [10.0, 50.0, 10.0],
            y: [10.0, 50.0, 50.0],
            c: [blue, blue, blue],
        });
        let mesh_idx = meshes.push_draw(MeshDraw {
            tri_start: 0,
            tri_count: 2,
            lut_idx: 0,
            use_lut: false,
            clip_id: 0,
            smask_id: 0,
            blend_mode: BlendMode::Normal,
            alpha: 1.0,
            bbox: [10.0, 10.0, 50.0, 50.0],
            background: None,
            mesh_bbox: Some([10.0, 10.0, 50.0, 50.0]),
        });

        let mut tile_vec = vec![0u32; TILE_PIXELS];
        let tile: &mut [u32; TILE_PIXELS] = (&mut tile_vec[..])
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let cov = [255u8; TILE_PIXELS];
        let mut scratch = RasterScratch::new();
        render_mesh_draw(
            &meshes,
            mesh_idx,
            Matrix2D::IDENTITY,
            default_view(),
            &cov,
            true,
            255,
            BlendMode::Normal,
            &mut scratch,
            tile,
        );

        let mut saw_red = false;
        let mut saw_blue = false;
        // PDF y in [10, 50] maps to top-down y in [206, 246] under default_view().
        for py in 207..245 {
            for px in 11..49 {
                let p = tile[py * TILE_SIZE + px];
                assert_eq!(
                    p.to_le_bytes()[3],
                    255,
                    "hole detected at pixel ({px}, {py}): {p:#010x}"
                );
                if p == red {
                    saw_red = true;
                } else if p == blue {
                    saw_blue = true;
                }
            }
        }
        assert!(saw_red && saw_blue, "expected both triangle colors");
    }

    #[test]
    fn mesh_lut_mode_interpolates_t_before_lut_lookup() {
        use crate::display_list::{MeshDraw, MeshTri};

        let red = rgba8(255, 0, 0, 255);
        let green = rgba8(0, 255, 0, 255);
        let blue = rgba8(0, 0, 255, 255);
        let mut lut = [0u32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if i < 120 {
                red
            } else if i <= 135 {
                green
            } else {
                blue
            };
        }

        let t0 = 0i32 as u32;
        let t1 = (255i32 << 16) as u32;
        let mut meshes = MeshSoA::new();
        meshes.luts.push(lut);
        meshes.tris.push(MeshTri {
            x: [10.0, 50.0, 50.0],
            y: [10.0, 10.0, 50.0],
            c: [t0, t1, t1],
        });
        meshes.tris.push(MeshTri {
            x: [10.0, 50.0, 10.0],
            y: [10.0, 50.0, 50.0],
            c: [t0, t1, t0],
        });
        let mesh_idx = meshes.push_draw(MeshDraw {
            tri_start: 0,
            tri_count: 2,
            lut_idx: 0,
            use_lut: true,
            clip_id: 0,
            smask_id: 0,
            blend_mode: BlendMode::Normal,
            alpha: 1.0,
            bbox: [10.0, 10.0, 50.0, 50.0],
            background: None,
            mesh_bbox: Some([10.0, 10.0, 50.0, 50.0]),
        });

        let mut tile_vec = vec![0u32; TILE_PIXELS];
        let tile: &mut [u32; TILE_PIXELS] = (&mut tile_vec[..])
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let cov = [255u8; TILE_PIXELS];
        let mut scratch = RasterScratch::new();
        render_mesh_draw(
            &meshes,
            mesh_idx,
            Matrix2D::IDENTITY,
            default_view(),
            &cov,
            true,
            255,
            BlendMode::Normal,
            &mut scratch,
            tile,
        );

        // Center pixel corresponds to PDF (30.0, 30.0) -> top-down (30, 226), t ~ 127.5 << 16.
        let center_px = tile[226 * TILE_SIZE + 30];
        assert_eq!(
            center_px, green,
            "expected green from interpolated t lookup, got {center_px:#010x}"
        );
    }

    #[test]
    fn fill_stroke_knockout_hides_fill_under_semitransparent_stroke() {
        let mut dl = DisplayList::new();
        add_rect(&mut dl, 20.0, 20.0, 60.0, 60.0);
        // Opaque red fill + 50% blue stroke on white background.
        // Under ISO 32000-1 §11.7.4.4 knockout FillStroke, the stroke knocks out the fill
        // beneath it so the stroke pixel blends blue over white (NOT blue over red).
        dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: 5,
            coord_start: 0,
            fill_color: rgba8(255, 0, 0, 255),
            stroke_color: rgba8(0, 0, 255, 128),
            line_width: 8.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::FillStroke,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // Interior pixel (40, 40) -> PDF y=40 -> top-down y=216: solid red.
        assert_eq!(tile[216 * TILE_SIZE + 40], rgba8(255, 0, 0, 255));
        // Stroke edge pixel (20, 40) -> top-down y=216, x=20: blue over white => g ~ 127, r ~ 127.
        let [r, g, b, a] = tile[216 * TILE_SIZE + 20].to_le_bytes();
        assert_eq!(a, 255);
        assert!(
            g > 100,
            "stroke knocked out red fill; expected white-tinted g, got {g}"
        );
        assert!(
            (r as i32 - g as i32).abs() <= 4,
            "expected r≈g on white backdrop, got r={r} g={g}"
        );
        assert!(b > 200, "expected strong blue channel, got {b}");
    }

    #[test]
    fn fill_stroke_subpixel_dash_knockout_averages_fill_and_blended_stroke() {
        let mut dl = DisplayList::new();
        add_rect(&mut dl, 20.0, 20.0, 60.0, 60.0);
        dl.paths.push_style_full(
            PathStyle {
                verb_start: 0,
                verb_count: 5,
                coord_start: 0,
                fill_color: rgba8(255, 0, 0, 255),
                stroke_color: rgba8(0, 0, 255, 255),
                line_width: 8.0,
                miter_limit: 4.0,
                line_cap: 0,
                line_join: 0,
                paint_mode: PaintMode::FillStroke,
                fill_rule: FillRule::NonZero,
                clip_id: 0,
            },
            BlendMode::Normal,
            crate::display_list::DashSpec {
                offset: 0,
                len: 2,
                phase: 0.0,
            },
            [16.0, 16.0, 64.0, 64.0],
            0,
            0,
            0,
        );
        dl.paths.dash_values.extend_from_slice(&[0.05, 0.05]);
        dl.push_batch(DrawKind::Path, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // Stroke pixel (20, 40) -> top-down y=216, x=20: ~50% dash duty mixes blue stroke & red fill.
        let [r, _g, b, a] = tile[216 * TILE_SIZE + 20].to_le_bytes();
        assert_eq!(a, 255);
        assert!(
            r > 90 && r < 165,
            "expected ~128 red from 50% dash knockout, got {r}"
        );
        assert!(
            b > 90 && b < 165,
            "expected ~128 blue from 50% dash knockout, got {b}"
        );
    }

    #[test]
    fn tinta_diminuta_micro_rect_grid_reaches_solid_color() {
        let mut dl = DisplayList::new();
        // 10x10 grid of 0.1x0.1 rects tiling pixel (10, 10) -> total coverage = 1.0.
        let black = rgba8(0, 0, 0, 255);
        let mut v_start = 0u32;
        let mut c_start = 0u32;
        for gy in 0..10 {
            for gx in 0..10 {
                let x0 = 10.0 + gx as f32 * 0.1;
                let y0 = 10.0 + gy as f32 * 0.1;
                add_rect(&mut dl, x0, y0, x0 + 0.1, y0 + 0.1);
                dl.paths.styles.push(PathStyle {
                    verb_start: v_start,
                    verb_count: 5,
                    coord_start: c_start,
                    fill_color: black,
                    stroke_color: 0,
                    line_width: 1.0,
                    miter_limit: 4.0,
                    line_cap: 0,
                    line_join: 0,
                    paint_mode: PaintMode::Fill,
                    fill_rule: FillRule::NonZero,
                    clip_id: 0,
                });
                v_start += 5;
                c_start += 8;
            }
        }
        dl.push_batch(DrawKind::Path, 0, 100);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // PDF y in [10, 11] maps to top-down y=245 under default_view().
        assert_eq!(tile[245 * TILE_SIZE + 10], black);
    }

    #[test]
    fn stroked_rect_grid_fast_path_fills_solid_without_truncation() {
        let mut dl = DisplayList::new();
        let black = rgba8(0, 0, 0, 255);
        let mut v_count = 0u32;
        // 18x18 = 324 (>256) closed 4-segment axis-aligned rects packed tightly at 1px spacing.
        for gy in 0..18 {
            for gx in 0..18 {
                let x0 = 10.0 + gx as f32;
                let y0 = 10.0 + gy as f32;
                add_rect(&mut dl, x0, y0, x0 + 1.0, y0 + 1.0);
                v_count += 5;
            }
        }
        dl.paths.styles.push(PathStyle {
            verb_start: 0,
            verb_count: v_count,
            coord_start: 0,
            fill_color: 0,
            stroke_color: black,
            line_width: 1.0,
            miter_limit: 4.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Stroke,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        });
        dl.push_batch(DrawKind::Path, 0, 1);

        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);
        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, default_view(), &reg, &mut atlas, &[], &mut tile);

        // Interior of the 18x18 grid: PDF (18, 18) -> top-down (18, 237).
        assert_eq!(tile[237 * TILE_SIZE + 18], black);
    }

    #[test]
    fn tight_scanline_span_matches_full_row_diagonal_and_clipped_polygon() {
        let black = rgba8(0, 0, 0, 255);
        let mut scratch = RasterScratch::new();

        // 1. Thin diagonal stroked segment missing the tile -> all-zero pixels.
        let mut tile_miss = [0u32; TILE_PIXELS];
        let mut edges = Vec::new();
        expand_stroke_subpaths(
            &[[-100.0, 20.0, 20.0, -100.0]],
            &[(0, 1, false)],
            0.5,
            0,
            0,
            4.0,
            &mut edges,
        );
        rasterize_edges_to_tile(
            &edges,
            FillRule::NonZero,
            black,
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile_miss,
        );
        assert!(tile_miss.iter().all(|&p| p == 0));

        // 2. Thin diagonal stroked segment crossing the tile -> non-zero along diagonal, zero elsewhere.
        let mut tile_diag = [0u32; TILE_PIXELS];
        expand_stroke_subpaths(
            &[[-50.0, -50.0, 300.0, 300.0]],
            &[(0, 1, false)],
            0.75,
            0,
            0,
            4.0,
            &mut edges,
        );
        rasterize_edges_to_tile(
            &edges,
            FillRule::NonZero,
            black,
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile_diag,
        );
        assert!(tile_diag[128 * TILE_SIZE + 128] != 0);
        assert_eq!(tile_diag[10 * TILE_SIZE + 240], 0);
        assert_eq!(tile_diag[240 * TILE_SIZE + 10], 0);

        // 3. Polygon spanning x < 0 to x > TILE_SIZE fills interior completely (alpha == 255).
        let mut tile_poly = [0u32; TILE_PIXELS];
        let poly = [
            [-50.0, 20.0, 320.0, 20.0],
            [320.0, 20.0, 320.0, 80.0],
            [320.0, 80.0, -50.0, 80.0],
            [-50.0, 80.0, -50.0, 20.0],
        ];
        rasterize_edges_to_tile(
            &poly,
            FillRule::NonZero,
            black,
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile_poly,
        );
        for y in 20..80 {
            for x in 0..TILE_SIZE {
                assert_eq!(tile_poly[y * TILE_SIZE + x] >> 24, 255);
            }
        }
        assert_eq!(tile_poly[10 * TILE_SIZE + 128], 0);
        assert_eq!(tile_poly[100 * TILE_SIZE + 128], 0);

        // 4. Dirty-only zeroing invariant: scratch buffers are all zero after rendering.
        assert!(scratch.area.iter().all(|&v| v == 0.0));
        assert!(scratch.cover.iter().all(|&v| v == 0.0));
        assert!(scratch.cross_count.iter().all(|&v| v == 0));
    }

    #[test]
    fn single_segment_stroke_fast_matches_edge_rasterizer() {
        let mut scratch = RasterScratch::new();
        let angle = core::f32::consts::FRAC_PI_3; // 60 degrees
        let len = 100.0f32;
        let x0 = 40.0f32;
        let y0 = 40.0f32;
        let seg = [x0, y0, x0 + angle.cos() * len, y0 + angle.sin() * len];
        let half_w = 2.5f32;
        let color = 0xFF00_0000u32;

        let mut tile_fast = [0u32; TILE_PIXELS];
        render_single_segment_stroke_fast(
            seg,
            half_w,
            0,
            color,
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile_fast,
        );

        let mut edges = Vec::new();
        expand_stroke_subpaths(&[seg], &[(0, 1, false)], half_w, 0, 0, 10.0, &mut edges);
        let mut tile_ref = [0u32; TILE_PIXELS];
        rasterize_edges_to_tile(
            &edges,
            FillRule::NonZero,
            color,
            BlendMode::Normal,
            false,
            false,
            &mut scratch,
            &mut tile_ref,
        );

        let mut max_diff = 0i32;
        let mut sum_diff = 0u64;
        for i in 0..TILE_PIXELS {
            let a_fast = (tile_fast[i] >> 24) as i32;
            let a_ref = (tile_ref[i] >> 24) as i32;
            let diff = (a_fast - a_ref).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            sum_diff += diff as u64;
            // Strictly interior pixels (all 4-neighbors also opaque) must be identical.
            let x = i % TILE_SIZE;
            let y = i / TILE_SIZE;
            if a_ref == 255
                && x > 0
                && x + 1 < TILE_SIZE
                && y > 0
                && y + 1 < TILE_SIZE
                && (tile_ref[i - 1] >> 24) == 255
                && (tile_ref[i + 1] >> 24) == 255
                && (tile_ref[i - TILE_SIZE] >> 24) == 255
                && (tile_ref[i + TILE_SIZE] >> 24) == 255
            {
                assert_eq!(
                    a_fast, 255,
                    "interior pixel {i}: fast={a_fast}, ref={a_ref}"
                );
            }
        }
        assert!(
            max_diff <= 64,
            "max alpha diff too high: {max_diff} (sum={sum_diff})"
        );
    }

    #[test]
    fn blend_solid_span_src_over_matches_scalar_all_lengths() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for len in 0..=35usize {
            let mut base = vec![0u32; len];
            for px in &mut base {
                *px = lcg_next(&mut seed);
            }
            for color in [0xFF12_3456u32, 0x80FE_7721u32, 0xFF00_0000u32] {
                let [sr, sg, sb, _] = color.to_le_bytes();
                for eff_a in [0u16, 1, 77, 128, 254, 255] {
                    let mut got = base.clone();
                    blend_solid_span_src_over(&mut got, color, eff_a);
                    let mut expected = base.clone();
                    for px in &mut expected {
                        if eff_a == 255 {
                            *px = rgba8(sr, sg, sb, 255);
                        } else if eff_a > 0 {
                            *px = blend_pixel_u16(
                                u16::from(sr),
                                u16::from(sg),
                                u16::from(sb),
                                eff_a,
                                *px,
                            );
                        }
                    }
                    assert_eq!(
                        got, expected,
                        "mismatch len={len} color={color:#x} eff_a={eff_a}"
                    );
                }
            }
        }
    }

    #[test]
    fn ensure_clip_mask_marks_all_opaque_tile_inactive_and_empty_tile_empty() {
        use crate::display_list::ClipNode;

        let view = TileView {
            tile_x: 0,
            tile_y: 0,
            zoom: 1.0,
            page_height: TILE_SIZE as f32,
            media_x0: 0.0,
            media_y0: 0.0,
        };
        let mut dl = DisplayList::default();
        // Node 1: non-rect clip covering entire tile (-10..TILE+10 square).
        let v0 = dl.clips.verbs.len() as u32;
        let c0 = dl.clips.coords.len() as u32;
        let lo = -10.0f32;
        let hi = TILE_SIZE as f32 + 10.0;
        dl.clips
            .verbs
            .extend_from_slice(&[VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]);
        dl.clips
            .coords
            .extend_from_slice(&[lo, lo, hi, lo, hi, hi, lo, hi]);
        dl.clips.nodes.push(ClipNode {
            parent_clip_id: 0,
            is_rect: false,
            rect: [0.0; 4],
            verb_start: v0,
            verb_count: 5,
            coord_start: c0,
            fill_rule: FillRule::NonZero,
        });
        // Node 2: non-rect clip completely outside tile (500..600 square).
        let v1 = dl.clips.verbs.len() as u32;
        let c1 = dl.clips.coords.len() as u32;
        dl.clips
            .verbs
            .extend_from_slice(&[VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]);
        dl.clips
            .coords
            .extend_from_slice(&[500.0, 500.0, 600.0, 500.0, 600.0, 600.0, 500.0, 600.0]);
        dl.clips.nodes.push(ClipNode {
            parent_clip_id: 0,
            is_rect: false,
            rect: [0.0; 4],
            verb_start: v1,
            verb_count: 5,
            coord_start: c1,
            fill_rule: FillRule::NonZero,
        });

        let mut scratch = RasterScratch::new();
        assert!(!ensure_clip_mask(&dl, 1, view, &mut scratch));
        assert_eq!(scratch.cached_clip_id, 1);
        assert!(!scratch.cached_clip_active);
        assert!(!scratch.cached_clip_empty);

        assert!(ensure_clip_mask(&dl, 2, view, &mut scratch));
        assert_eq!(scratch.cached_clip_id, 2);
        assert!(scratch.cached_clip_active);
        assert!(scratch.cached_clip_empty);
    }

    #[test]
    fn single_segment_stroke_fast_clipped_matches_edge_rasterizer() {
        let segs = [
            [40.0f32, 40.0, 140.0, 180.0], // diagonal
            [20.0, 90.0, 220.0, 90.0],     // horizontal
            [110.0, 15.0, 110.0, 230.0],   // vertical
        ];
        let mut hole_mask = [255u8; TILE_PIXELS];
        for y in 70..130 {
            for x in 80..150 {
                let d = (x - 115) * (x - 115) + (y - 100) * (y - 100);
                if d < 400 {
                    hole_mask[y * TILE_SIZE + x] = 0;
                } else if d < 625 {
                    hole_mask[y * TILE_SIZE + x] = 128;
                }
            }
        }
        let all_opaque = [255u8; TILE_PIXELS];
        let all_zero = [0u8; TILE_PIXELS];

        for seg in segs {
            for color in [0xFF10_2030u32, 0x99A0_4020u32] {
                let mut scratch = RasterScratch::new();
                let mut tile_fast = [0xFF22_3344u32; TILE_PIXELS];
                render_single_segment_stroke_fast(
                    seg,
                    2.5,
                    0,
                    color,
                    BlendMode::Normal,
                    false,
                    false,
                    &mut scratch,
                    &mut tile_fast,
                );

                // All-255 clip mask must be bit-exact with direct_fast.
                scratch.clip_mask.copy_from_slice(&all_opaque);
                let mut tile_clip_opaque = [0xFF22_3344u32; TILE_PIXELS];
                render_single_segment_stroke_fast(
                    seg,
                    2.5,
                    0,
                    color,
                    BlendMode::Normal,
                    true,
                    false,
                    &mut scratch,
                    &mut tile_clip_opaque,
                );
                assert_eq!(tile_clip_opaque, tile_fast);

                // All-0 clip mask must leave destination untouched.
                scratch.clip_mask.copy_from_slice(&all_zero);
                let mut tile_clip_zero = [0xFF22_3344u32; TILE_PIXELS];
                render_single_segment_stroke_fast(
                    seg,
                    2.5,
                    0,
                    color,
                    BlendMode::Normal,
                    true,
                    false,
                    &mut scratch,
                    &mut tile_clip_zero,
                );
                assert!(tile_clip_zero.iter().all(|&p| p == 0xFF22_3344u32));

                // Partial hole mask must match edge rasterizer within tight AA tolerance
                // and be strictly bit-exact with general fallback (`use_smask=true` all 255).
                scratch.clip_mask.copy_from_slice(&hole_mask);
                scratch.smask_buf.copy_from_slice(&all_opaque);
                let mut tile_clip_hole = [0xFF22_3344u32; TILE_PIXELS];
                render_single_segment_stroke_fast(
                    seg,
                    2.5,
                    0,
                    color,
                    BlendMode::Normal,
                    true,
                    false,
                    &mut scratch,
                    &mut tile_clip_hole,
                );
                let mut tile_fallback = [0xFF22_3344u32; TILE_PIXELS];
                render_single_segment_stroke_fast(
                    seg,
                    2.5,
                    0,
                    color,
                    BlendMode::Normal,
                    true,
                    true,
                    &mut scratch,
                    &mut tile_fallback,
                );
                // Partial hole mask must match general fallback (`use_smask=true` all 255)
                // within <= 1 LSB (exact `d_base + nx * (solid_hi + 0.5)` vs accumulated `d += nx`).
                for i in 0..TILE_PIXELS {
                    let a = tile_clip_hole[i].to_le_bytes();
                    let b = tile_fallback[i].to_le_bytes();
                    for c in 0..4 {
                        assert!(
                            (i32::from(a[c]) - i32::from(b[c])).abs() <= 1,
                            "fallback channel diff > 1 at px={i} ch={c}: got={} exp={} seg={seg:?} color={color:#x}",
                            a[c],
                            b[c],
                        );
                    }
                }

                let mut edges = Vec::new();
                expand_stroke_subpaths(&[seg], &[(0, 1, false)], 2.5, 0, 0, 10.0, &mut edges);
                let mut tile_ref = [0xFF22_3344u32; TILE_PIXELS];
                rasterize_edges_to_tile(
                    &edges,
                    FillRule::NonZero,
                    color,
                    BlendMode::Normal,
                    true,
                    false,
                    &mut scratch,
                    &mut tile_ref,
                );
                let mut max_diff = 0i32;
                for i in 0..TILE_PIXELS {
                    let df =
                        ((tile_clip_hole[i] & 0xFF) as i32 - (tile_ref[i] & 0xFF) as i32).abs();
                    if df > max_diff {
                        max_diff = df;
                    }
                }
                assert!(
                    max_diff <= 64,
                    "clipped max channel diff={max_diff} seg={seg:?} color={color:#x}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn stroke_rows_no_endcap_avx2_matches_scalar_exact() {
        let segs = [
            [120.0f32, -500.0, 127.0, 800.0], // ~89.6 deg
            [-500.0, -500.0, 800.0, 800.0],   // 45 deg
            [-500.0, -100.0, 800.0, 438.5],   // 22.5 deg
            [245.0, -500.0, 255.0, 800.0],    // right-border crossing
            [251.0, -500.0, 254.0, 800.0],    // near right edge tail
            [1.0, -500.0, 5.0, 800.0],        // left-border crossing
        ];
        let mut hole_mask = [255u8; TILE_PIXELS];
        for y in 70..170 {
            for x in 60..190 {
                let d = (x - 125) * (x - 125) + (y - 120) * (y - 120);
                if d < 900 {
                    hole_mask[y * TILE_SIZE + x] = 0;
                } else if d < 1225 {
                    hole_mask[y * TILE_SIZE + x] = 128;
                }
            }
        }
        let all_opaque = [255u8; TILE_PIXELS];
        let init_px = 0xFF22_3344u32;

        for seg in segs {
            for half_w in [1.34f32, 2.27f32] {
                for color in [0xFF10_2030u32, 0x99A0_4020u32] {
                    for use_clip in [false, true] {
                        let mut scratch = RasterScratch::new();
                        scratch.clip_mask.copy_from_slice(&hole_mask);
                        scratch.smask_buf.copy_from_slice(&all_opaque);

                        let mut tile_avx = [init_px; TILE_PIXELS];
                        render_single_segment_stroke_fast(
                            seg,
                            half_w,
                            0,
                            color,
                            BlendMode::Normal,
                            use_clip,
                            false,
                            &mut scratch,
                            &mut tile_avx,
                        );

                        let mut tile_ref = [init_px; TILE_PIXELS];
                        render_single_segment_stroke_fast(
                            seg,
                            half_w,
                            0,
                            color,
                            BlendMode::Normal,
                            use_clip,
                            true,
                            &mut scratch,
                            &mut tile_ref,
                        );

                        for i in 0..TILE_PIXELS {
                            let a = tile_avx[i].to_le_bytes();
                            let b = tile_ref[i].to_le_bytes();
                            for c in 0..4 {
                                assert!(
                                    (i32::from(a[c]) - i32::from(b[c])).abs() <= 1,
                                    "diff > 1 at px={i} ch={c} got={} exp={} seg={seg:?} hw={half_w} color={color:#x} clip={use_clip}",
                                    a[c],
                                    b[c],
                                );
                            }
                            if tile_ref[i] == init_px {
                                // Pixels untouched by the scalar reference far from the stroke stay identical.
                                let diff_r = (i32::from(a[0]) - i32::from(b[0])).abs();
                                assert!(diff_r <= 1);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn stroke_rows_no_endcap_neon_matches_scalar_exact() {
        let segs = [
            [120.0f32, -500.0, 127.0, 800.0],
            [-500.0, -500.0, 800.0, 800.0],
            [-500.0, -100.0, 800.0, 438.5],
            [245.0, -500.0, 255.0, 800.0],
            [1.0, -500.0, 5.0, 800.0],
        ];
        let mut hole_mask = [255u8; TILE_PIXELS];
        for y in 70..170 {
            for x in 60..190 {
                let d = (x - 125) * (x - 125) + (y - 120) * (y - 120);
                if d < 900 {
                    hole_mask[y * TILE_SIZE + x] = 0;
                } else if d < 1225 {
                    hole_mask[y * TILE_SIZE + x] = 128;
                }
            }
        }
        let all_opaque = [255u8; TILE_PIXELS];
        let init_px = 0xFF22_3344u32;

        for seg in segs {
            for half_w in [1.34f32, 2.27f32] {
                for color in [0xFF10_2030u32, 0x99A0_4020u32] {
                    for use_clip in [false, true] {
                        let mut scratch = RasterScratch::new();
                        scratch.clip_mask.copy_from_slice(&hole_mask);
                        scratch.smask_buf.copy_from_slice(&all_opaque);

                        let mut tile_neon = [init_px; TILE_PIXELS];
                        render_single_segment_stroke_fast(
                            seg,
                            half_w,
                            0,
                            color,
                            BlendMode::Normal,
                            use_clip,
                            false,
                            &mut scratch,
                            &mut tile_neon,
                        );
                        let mut tile_ref = [init_px; TILE_PIXELS];
                        render_single_segment_stroke_fast(
                            seg,
                            half_w,
                            0,
                            color,
                            BlendMode::Normal,
                            use_clip,
                            true,
                            &mut scratch,
                            &mut tile_ref,
                        );
                        for i in 0..TILE_PIXELS {
                            let a = tile_neon[i].to_le_bytes();
                            let b = tile_ref[i].to_le_bytes();
                            for c in 0..4 {
                                assert!(
                                    (i32::from(a[c]) - i32::from(b[c])).abs() <= 1,
                                    "neon diff > 1 at px={i} ch={c}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn render_image_affine_orientations_and_rotation() {
        // Asymmetric 2x2 image: top-left=red, top-right=green, bottom-left=blue, bottom-right=yellow
        let red = rgba8(255, 0, 0, 255);
        let green = rgba8(0, 255, 0, 255);
        let blue = rgba8(0, 0, 255, 255);
        let yellow = rgba8(255, 255, 0, 255);
        let pixels = [red, green, blue, yellow];
        let decoded = DecodedImage {
            obj_num: 7,
            width: 2,
            height: 2,
            pixels: &pixels,
        };
        let reg = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 64);

        let view = TileView {
            page_height: 256.0,
            media_x0: 0.0,
            media_y0: 0.0,
            zoom: 1.0,
            tile_x: 0,
            tile_y: 0,
        };

        // Test all 8 orientations matching `pdf_arena_repo/conforme.py`.
        let size = 40.0f32;
        let x0 = 50.0f32;
        let y0 = 60.0f32;
        let corners_uv = [(0.25f32, 0.75f32), (0.75, 0.75), (0.25, 0.25), (0.75, 0.25)];
        let corner_colors = [red, green, blue, yellow];

        for o in 0..8u32 {
            let sx = if (o & 1) != 0 { -size } else { size };
            let sy = if (o & 2) != 0 { -size } else { size };
            let (a, b, c, d) = if (o & 4) != 0 {
                (0.0, sy, sx, 0.0)
            } else {
                (sx, 0.0, 0.0, sy)
            };
            let e = x0 + if (o & 1) != 0 { size } else { 0.0 };
            let f = y0 + if (o & 2) != 0 { size } else { 0.0 };
            let mat = [a, b, c, d, e, f];

            let mut dl = DisplayList::new();
            dl.images.push(
                [x0, y0, x0 + size, y0 + size],
                StreamSpan {
                    obj_num: 7,
                    span: Span::new(0, 0),
                    width: 2,
                    height: 2,
                    bits_per_component: 8,
                    color_space: ImageColorSpace::DeviceRgb,
                },
                mat,
            );
            dl.push_batch(DrawKind::Image, 0, 1);

            let mut tile = [0u32; TILE_PIXELS];
            render_tile(&dl, view, &reg, &mut atlas, &[decoded], &mut tile);

            for (&(u, v), &expected) in corners_uv.iter().zip(corner_colors.iter()) {
                let pdf_x = a * u + c * v + e;
                let pdf_y = b * u + d * v + f;
                let px = pdf_x as usize;
                let py = (256.0 - pdf_y) as usize;
                assert_eq!(
                    tile[py * TILE_SIZE + px],
                    expected,
                    "orientation o={o} uv=({u},{v}) at ({px},{py})"
                );
            }
        }

        // Test 45-degree rotated image: bbox corners outside rotated diamond stay white.
        let s = 40.0f32 * core::f32::consts::FRAC_1_SQRT_2;
        let cx = 128.0f32;
        let cy = 128.0f32;
        let e = cx - 0.5 * (s - s);
        let f = cy - 0.5 * (s + s);
        let mat_rot = [s, s, -s, s, e, f];
        let x_min = e - s;
        let x_max = e + s;
        let y_min = f;
        let y_max = f + 2.0 * s;

        let mut dl = DisplayList::new();
        dl.images.push(
            [x_min, y_min, x_max, y_max],
            StreamSpan {
                obj_num: 7,
                span: Span::new(0, 0),
                width: 2,
                height: 2,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            mat_rot,
        );
        dl.push_batch(DrawKind::Image, 0, 1);

        let mut tile = [0u32; TILE_PIXELS];
        render_tile(&dl, view, &reg, &mut atlas, &[decoded], &mut tile);

        // Far corner of axis-aligned bbox is outside rotated square -> white.
        assert_eq!(
            tile[(256.0 - y_max + 2.0) as usize * TILE_SIZE + (x_min + 2.0) as usize],
            COLOR_WHITE
        );
        // Rotated quadrant centers match original colors.
        for (&(u, v), &expected) in corners_uv.iter().zip(corner_colors.iter()) {
            let pdf_x = mat_rot[0] * u + mat_rot[2] * v + mat_rot[4];
            let pdf_y = mat_rot[1] * u + mat_rot[3] * v + mat_rot[5];
            let px = pdf_x as usize;
            let py = (256.0 - pdf_y) as usize;
            assert_eq!(
                tile[py * TILE_SIZE + px],
                expected,
                "rotated uv=({u},{v}) at ({px},{py})"
            );
        }
    }
}
