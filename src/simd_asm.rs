//! Hand-written inline x86-64 AVX2 `asm!` hot-path kernels with scalar fallbacks.
//!
//! All kernels expose runtime CPU feature dispatch (`is_x86_feature_detected!("avx2")`
//! when not compiled with `-C target-feature=+avx2`) and exact scalar parity.

#[cfg(target_arch = "x86_64")]
use core::arch::asm;

#[inline]
const fn div255_u16(x: u16) -> u8 {
    (((x as u32 + 128) * 257) >> 16) as u8
}

// ---------------------------------------------------------------------------
// 1. Clip Mask Intersection (`cov[i] = div255(cov[i] * mask[i])`)
// ---------------------------------------------------------------------------

/// Scalar clip-mask intersection baseline.
#[inline]
pub fn apply_clip_mask_scalar(cov: &mut [u8], mask: &[u8]) {
    let n = cov.len().min(mask.len());
    for (c, &m) in cov[..n].iter_mut().zip(&mask[..n]) {
        *c = div255_u16(u16::from(*c) * u16::from(m));
    }
}

/// Inline x86-64 AVX2 `asm!` clip-mask intersection processing 16 bytes per iteration.
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn apply_clip_mask_asm_avx2(cov: &mut [u8], mask: &[u8]) {
    let n = cov.len().min(mask.len());
    let vec_bytes = n & !15usize;
    if vec_bytes > 0 {
        static C128: [u16; 16] = [128; 16];
        static C257: [u16; 16] = [257; 16];
        let cov_ptr = cov.as_mut_ptr();
        let mask_ptr = mask.as_ptr();
        let rem = vec_bytes;

        // SAFETY: Caller guarantees AVX2 support. `vec_bytes <= cov.len().min(mask.len())`
        // and is a multiple of 16, so every 16-byte load/store stays in bounds. `C128` and
        // `C257` are 32-byte-sized static arrays (loaded via unaligned `vmovdqu`).
        unsafe {
            asm!(
                "vmovdqu ymm6, ymmword ptr [{c128}]",
                "vmovdqu ymm7, ymmword ptr [{c257}]",
                "2:",
                "vpmovzxbw ymm0, xmmword ptr [{cov}]",
                "vpmovzxbw ymm1, xmmword ptr [{mask}]",
                "vpmullw ymm0, ymm0, ymm1",
                "vpaddusw ymm0, ymm0, ymm6",
                "vpmulhuw ymm0, ymm0, ymm7",
                "vextracti128 xmm1, ymm0, 1",
                "vpackuswb xmm0, xmm0, xmm1",
                "vmovdqu xmmword ptr [{cov}], xmm0",
                "add {cov}, 16",
                "add {mask}, 16",
                "sub {rem}, 16",
                "jnz 2b",
                cov = inout(reg) cov_ptr => _,
                mask = inout(reg) mask_ptr => _,
                rem = inout(reg) rem => _,
                c128 = in(reg) C128.as_ptr(),
                c257 = in(reg) C257.as_ptr(),
                out("ymm0") _,
                out("ymm1") _,
                out("ymm6") _,
                out("ymm7") _,
                options(nostack),
            );
        }
    }
    if vec_bytes < n {
        apply_clip_mask_scalar(&mut cov[vec_bytes..n], &mask[vec_bytes..n]);
    }
}

/// Multiplies `cov` coverage bytes by `mask` bytes using AVX2 inline `asm!` when available.
#[inline]
pub fn apply_clip_mask(cov: &mut [u8], mask: &[u8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        apply_clip_mask_asm_avx2(cov, mask);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                apply_clip_mask_asm_avx2(cov, mask);
            }
        } else {
            apply_clip_mask_scalar(cov, mask);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    apply_clip_mask_scalar(cov, mask);
}

// ---------------------------------------------------------------------------
// 2. Axial Shading LUT Gather (`dst[i] = lut[round_even(clamp(t0 + i*dt, 0, 1) * 255)]`)
// ---------------------------------------------------------------------------

/// Scalar axial shading LUT evaluation baseline.
#[inline]
pub fn eval_axial_shading_row_scalar(dst: &mut [u32], lut: &[u32; 256], t0: f32, dt: f32) {
    for (i, out) in dst.iter_mut().enumerate() {
        let t = t0 + (i as f32) * dt;
        let clamped = t.clamp(0.0, 1.0);
        let idx = (clamped * 255.0).round_ties_even() as usize;
        *out = lut[idx.min(255)];
    }
}

/// Inline x86-64 AVX2 `asm!` axial shading row evaluator using `vpgatherdd` (8 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn eval_axial_shading_row_asm_avx2(dst: &mut [u32], lut: &[u32; 256], t0: f32, dt: f32) {
    let n = dst.len();
    let vec_px = n & !7usize;
    if vec_px > 0 {
        static BASE_IDX: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        static INC_8: [f32; 8] = [8.0; 8];
        static ZERO: [f32; 8] = [0.0; 8];
        static ONE: [f32; 8] = [1.0; 8];
        static SCALE: [f32; 8] = [255.0; 8];
        let t0_vec: [f32; 8] = [t0; 8];
        let dt_vec: [f32; 8] = [dt; 8];
        let dst_ptr = dst.as_mut_ptr();
        let chunks = vec_px >> 3;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len()` is a multiple of 8,
        // so every 32-byte `vmovdqu` store stays in bounds. `vcvtps2dq` of `clamp(t,0,1)*255.0`
        // produces indices strictly in `0..=255`, keeping `vpgatherdd` within `lut`.
        // Gather destination (`ymm6`), index (`ymm4`), and mask (`ymm5`) are all distinct.
        unsafe {
            asm!(
                "vmovups ymm0, ymmword ptr [{base_idx}]",
                "vmovups ymm1, ymmword ptr [{inc8}]",
                "vmovups ymm2, ymmword ptr [{zero}]",
                "vmovups ymm3, ymmword ptr [{one}]",
                "vmovups ymm7, ymmword ptr [{scale}]",
                "vmovups ymm8, ymmword ptr [{t0_ptr}]",
                "vmovups ymm9, ymmword ptr [{dt_ptr}]",
                "2:",
                "vmulps ymm4, ymm0, ymm9",
                "vaddps ymm4, ymm4, ymm8",
                "vmaxps ymm4, ymm4, ymm2",
                "vminps ymm4, ymm4, ymm3",
                "vmulps ymm4, ymm4, ymm7",
                "vcvtps2dq ymm4, ymm4",
                "vpcmpeqd ymm5, ymm5, ymm5",
                "vpgatherdd ymm6, dword ptr [{lut} + ymm4*4], ymm5",
                "vmovdqu ymmword ptr [{dst}], ymm6",
                "vaddps ymm0, ymm0, ymm1",
                "add {dst}, 32",
                "sub {chunks}, 1",
                "jnz 2b",
                dst = inout(reg) dst_ptr => _,
                chunks = inout(reg) chunks => _,
                lut = in(reg) lut.as_ptr(),
                base_idx = in(reg) BASE_IDX.as_ptr(),
                inc8 = in(reg) INC_8.as_ptr(),
                zero = in(reg) ZERO.as_ptr(),
                one = in(reg) ONE.as_ptr(),
                scale = in(reg) SCALE.as_ptr(),
                t0_ptr = in(reg) t0_vec.as_ptr(),
                dt_ptr = in(reg) dt_vec.as_ptr(),
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                out("ymm7") _,
                out("ymm8") _,
                out("ymm9") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        let base_t = t0;
        for (k, out) in dst[vec_px..n].iter_mut().enumerate() {
            let i = vec_px + k;
            let t = base_t + (i as f32) * dt;
            let idx = (t.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
            *out = lut[idx.min(255)];
        }
    }
}

/// Evaluates an axial shading row from a 256-entry RGBA8888 LUT using AVX2 inline `asm!`.
#[inline]
pub fn eval_axial_shading_row(dst: &mut [u32], lut: &[u32; 256], t0: f32, dt: f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        eval_axial_shading_row_asm_avx2(dst, lut, t0, dt);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                eval_axial_shading_row_asm_avx2(dst, lut, t0, dt);
            }
        } else {
            eval_axial_shading_row_scalar(dst, lut, t0, dt);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    eval_axial_shading_row_scalar(dst, lut, t0, dt);
}

// ---------------------------------------------------------------------------
// 3. Multiply Blend with Coverage (`src_over` using PDF Multiply separable mode)
// ---------------------------------------------------------------------------

/// Scalar Multiply blend with 8-bit coverage mask.
#[inline]
pub fn blend_multiply_coverage_scalar(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let [sr, sg, sb, sa] = color.to_le_bytes();
    for (px, &c) in dst[..n].iter_mut().zip(&cov[..n]) {
        if c == 0 || sa == 0 {
            continue;
        }
        let a = div255_u16(u16::from(sa) * u16::from(c));
        let inv_a = 255 - u16::from(a);
        let [dr, dg, db, da] = px.to_le_bytes();
        let mr = u16::from(div255_u16(u16::from(sr) * u16::from(dr)));
        let mg = u16::from(div255_u16(u16::from(sg) * u16::from(dg)));
        let mb = u16::from(div255_u16(u16::from(sb) * u16::from(db)));
        let out_r = div255_u16(mr * u16::from(a) + u16::from(dr) * inv_a);
        let out_g = div255_u16(mg * u16::from(a) + u16::from(dg) * inv_a);
        let out_b = div255_u16(mb * u16::from(a) + u16::from(db) * inv_a);
        let out_a = a.saturating_add(div255_u16(u16::from(da) * inv_a));
        *px = u32::from_le_bytes([out_r, out_g, out_b, out_a]);
    }
}

/// Inline x86-64 AVX2 `asm!` Multiply coverage blender processing 4 RGBA8888 pixels per iteration.
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn blend_multiply_coverage_asm_avx2(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let [sr, sg, sb, sa] = color.to_le_bytes();
    if sa == 0 {
        return;
    }
    let vec_px = n & !3usize;
    if vec_px > 0 {
        static COV_BCAST: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        static C255: [u16; 16] = [255; 16];
        static C128: [u16; 16] = [128; 16];
        static C257: [u16; 16] = [257; 16];
        let sr_u = u16::from(sr);
        let sg_u = u16::from(sg);
        let sb_u = u16::from(sb);
        let sa_u = u16::from(sa);
        let src_rgb: [u16; 16] = [
            sr_u, sg_u, sb_u, sa_u, sr_u, sg_u, sb_u, sa_u, sr_u, sg_u, sb_u, sa_u, sr_u, sg_u,
            sb_u, sa_u,
        ];
        let src_a: [u16; 16] = [sa_u; 16];
        let dst_ptr = dst.as_mut_ptr();
        let cov_ptr = cov.as_ptr();
        let rem = vec_px;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len().min(cov.len())` is a
        // multiple of 4, so every 16-byte `dst` load/store and 4-byte `cov` load is in bounds.
        unsafe {
            asm!(
                "vmovdqu xmm10, xmmword ptr [{bcast}]",
                "vmovdqu ymm3, ymmword ptr [{c257}]",
                "vmovdqu ymm4, ymmword ptr [{c128}]",
                "vmovdqu ymm5, ymmword ptr [{c255}]",
                "vmovdqu ymm6, ymmword ptr [{src_a}]",
                "vmovdqu ymm7, ymmword ptr [{src_rgb}]",
                "2:",
                "vpmovzxbw ymm0, xmmword ptr [{dst}]",
                "vmovd xmm1, dword ptr [{cov}]",
                "vpshufb xmm1, xmm1, xmm10",
                "vpmovzxbw ymm1, xmm1",
                // a = div255(sa * cov)
                "vpmullw ymm1, ymm1, ymm6",
                "vpaddusw ymm1, ymm1, ymm4",
                "vpmulhuw ymm1, ymm1, ymm3",
                // inv_a = 255 - a
                "vpsubw ymm2, ymm5, ymm1",
                // mul_c = div255(sr * dr)
                "vpmullw ymm8, ymm7, ymm0",
                "vpaddusw ymm8, ymm8, ymm4",
                "vpmulhuw ymm8, ymm8, ymm3",
                // out_rgb = div255(mul_c * a + dr * inv_a)
                "vpmullw ymm8, ymm8, ymm1",
                "vpmullw ymm9, ymm0, ymm2",
                "vpaddusw ymm8, ymm8, ymm9",
                "vpaddusw ymm8, ymm8, ymm4",
                "vpmulhuw ymm8, ymm8, ymm3",
                // out_a = a + div255(da * inv_a)
                "vpaddusw ymm9, ymm9, ymm4",
                "vpmulhuw ymm9, ymm9, ymm3",
                "vpaddusw ymm9, ymm9, ymm1",
                // Merge RGB from ymm8 and A lanes (3, 7 in each 128-bit half) from ymm9
                "vpblendw ymm0, ymm8, ymm9, 0x88",
                "vextracti128 xmm1, ymm0, 1",
                "vpackuswb xmm0, xmm0, xmm1",
                "vmovdqu xmmword ptr [{dst}], xmm0",
                "add {dst}, 16",
                "add {cov}, 4",
                "sub {rem}, 4",
                "jnz 2b",
                dst = inout(reg) dst_ptr => _,
                cov = inout(reg) cov_ptr => _,
                rem = inout(reg) rem => _,
                bcast = in(reg) COV_BCAST.as_ptr(),
                c257 = in(reg) C257.as_ptr(),
                c128 = in(reg) C128.as_ptr(),
                c255 = in(reg) C255.as_ptr(),
                src_a = in(reg) src_a.as_ptr(),
                src_rgb = in(reg) src_rgb.as_ptr(),
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                out("ymm7") _,
                out("ymm8") _,
                out("ymm9") _,
                out("ymm10") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        blend_multiply_coverage_scalar(&mut dst[vec_px..n], &cov[vec_px..n], color);
    }
}

/// Composites `color` with `cov` coverage onto `dst` using PDF `Multiply` via AVX2 inline `asm!`.
#[inline]
pub fn blend_multiply_coverage(dst: &mut [u32], cov: &[u8], color: u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        blend_multiply_coverage_asm_avx2(dst, cov, color);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                blend_multiply_coverage_asm_avx2(dst, cov, color);
            }
        } else {
            blend_multiply_coverage_scalar(dst, cov, color);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    blend_multiply_coverage_scalar(dst, cov, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_mask_asm_matches_scalar_all_lengths() {
        for len in 0..=67 {
            let mut cov_scalar: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let mask: Vec<u8> = (0..len)
                .map(|i| match i % 5 {
                    0 => 0,
                    1 => 128,
                    2 => 255,
                    _ => ((i * 53 + 7) & 0xFF) as u8,
                })
                .collect();
            let mut cov_asm = cov_scalar.clone();
            apply_clip_mask_scalar(&mut cov_scalar, &mask);
            apply_clip_mask(&mut cov_asm, &mask);
            assert_eq!(cov_asm, cov_scalar, "clip mask mismatch at len={len}");
        }
    }

    #[test]
    fn axial_shading_asm_matches_scalar_all_lengths() {
        let mut lut = [0u32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = i as u8;
            *slot = u32::from_le_bytes([v, 255 - v, v.wrapping_mul(3), 255]);
        }
        for len in 0..=67 {
            for &(t0, dt) in &[
                (0.0f32, 1.0 / 32.0),
                (-0.4, 0.03125),
                (0.75, -0.02),
                (1.5, -0.1),
            ] {
                let mut dst_scalar = vec![0u32; len];
                let mut dst_asm = vec![0xDEAD_BEEFu32; len];
                eval_axial_shading_row_scalar(&mut dst_scalar, &lut, t0, dt);
                eval_axial_shading_row(&mut dst_asm, &lut, t0, dt);
                assert_eq!(
                    dst_asm, dst_scalar,
                    "axial shading mismatch len={len} t0={t0} dt={dt}"
                );
            }
        }
    }

    #[test]
    fn multiply_coverage_asm_matches_scalar_all_lengths() {
        let colors = [
            u32::from_le_bytes([0, 0, 0, 255]),
            u32::from_le_bytes([255, 255, 255, 255]),
            u32::from_le_bytes([200, 100, 50, 180]),
            u32::from_le_bytes([128, 255, 0, 0]),
            u32::from_le_bytes([73, 191, 233, 127]),
        ];
        for &color in &colors {
            for len in 0..=67 {
                let mut dst_scalar: Vec<u32> = (0..len)
                    .map(|i| {
                        let b = ((i * 29 + 11) & 0xFF) as u8;
                        let g = ((i * 61 + 3) & 0xFF) as u8;
                        let r = ((i * 97 + 5) & 0xFF) as u8;
                        let a = if i % 4 == 0 {
                            255
                        } else {
                            ((i * 41) & 0xFF) as u8
                        };
                        u32::from_le_bytes([r, g, b, a])
                    })
                    .collect();
                let cov: Vec<u8> = (0..len)
                    .map(|i| match i % 4 {
                        0 => 0,
                        1 => 128,
                        2 => 255,
                        _ => ((i * 71 + 19) & 0xFF) as u8,
                    })
                    .collect();
                let mut dst_asm = dst_scalar.clone();
                blend_multiply_coverage_scalar(&mut dst_scalar, &cov, color);
                blend_multiply_coverage(&mut dst_asm, &cov, color);
                assert_eq!(
                    dst_asm, dst_scalar,
                    "multiply mismatch color={color:#x} len={len}"
                );
            }
        }
    }
}
