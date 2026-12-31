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

// ---------------------------------------------------------------------------
// 4. RGBA8888 -> RGB24 Packing (8 px / 32 B -> 24 B per iteration)
// ---------------------------------------------------------------------------

/// Scalar `RGBA8888` (`u32`) to packed `RGB24` (`[u8]`) conversion baseline.
#[inline]
pub fn pack_rgba_to_rgb24_scalar(src: &[u32], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    for (i, &px) in src[..n].iter().enumerate() {
        let [r, g, b, _] = px.to_le_bytes();
        let o = i * 3;
        dst[o] = r;
        dst[o + 1] = g;
        dst[o + 2] = b;
    }
}

/// Inline x86-64 AVX2 `asm!` `RGBA8888 -> RGB24` packer (8 pixels per iteration).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn pack_rgba_to_rgb24_asm_avx2(src: &[u32], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    // Each iteration writes 28 bytes (last 4 bytes are overwritten by the next iteration
    // or scalar tail). Keeping `vec_px <= n - 2` ensures `3 * (vec_px - 8) + 28 <= 3 * n - 2`.
    let vec_px = n.saturating_sub(2) & !7usize;
    if vec_px > 0 {
        static SHUF_RGB: [u8; 32] = [
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80, 0, 1, 2, 4, 5, 6, 8, 9,
            10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80,
        ];
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let chunks = vec_px >> 3;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= n` ensures every 32-byte `src`
        // load stays in bounds, and `vec_px <= n.saturating_sub(2)` ensures every 16-byte
        // store at `dst + 12` stays strictly within `dst[..3 * n]`.
        unsafe {
            asm!(
                "vmovdqu ymm2, ymmword ptr [{shuf}]",
                "2:",
                "vmovdqu ymm0, ymmword ptr [{src}]",
                "vpshufb ymm0, ymm0, ymm2",
                "vextracti128 xmm1, ymm0, 1",
                "vmovdqu xmmword ptr [{dst}], xmm0",
                "vmovdqu xmmword ptr [{dst} + 12], xmm1",
                "add {src}, 32",
                "add {dst}, 24",
                "sub {chunks}, 1",
                "jnz 2b",
                src = inout(reg) src_ptr => _,
                dst = inout(reg) dst_ptr => _,
                chunks = inout(reg) chunks => _,
                shuf = in(reg) SHUF_RGB.as_ptr(),
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        pack_rgba_to_rgb24_scalar(&src[vec_px..n], &mut dst[vec_px * 3..n * 3]);
    }
}

/// Converts packed `RGBA8888` pixels into tightly packed `RGB24` bytes using AVX2 inline `asm!`.
#[inline]
pub fn pack_rgba_to_rgb24(src: &[u32], dst: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        pack_rgba_to_rgb24_asm_avx2(src, dst);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                pack_rgba_to_rgb24_asm_avx2(src, dst);
            }
        } else {
            pack_rgba_to_rgb24_scalar(src, dst);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pack_rgba_to_rgb24_scalar(src, dst);
}

// ---------------------------------------------------------------------------
// 5. Premultiplied RGBA8888 Over White (`out_c = min(255, c + (255 - a)), out_a = 255`)
// ---------------------------------------------------------------------------

/// Scalar premultiplied RGBA8888 composite over opaque white baseline.
#[inline]
pub fn composite_premul_over_white_scalar(buf: &mut [u32]) {
    for px in buf.iter_mut() {
        let [pr, pg, pb, a] = px.to_le_bytes();
        let inv_a = 255 - a;
        let out_r = pr.saturating_add(inv_a);
        let out_g = pg.saturating_add(inv_a);
        let out_b = pb.saturating_add(inv_a);
        *px = u32::from_le_bytes([out_r, out_g, out_b, 255]);
    }
}

/// Inline x86-64 AVX2 `asm!` premultiplied RGBA8888 composite over white (8 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn composite_premul_over_white_asm_avx2(buf: &mut [u32]) {
    let n = buf.len();
    let vec_px = n & !7usize;
    if vec_px > 0 {
        static ALPHA_BCAST: [u8; 32] = [
            3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11,
            11, 11, 15, 15, 15, 15,
        ];
        static C255_B: [u8; 32] = [255; 32];
        static ALPHA_FF: [u32; 8] = [0xFF00_0000; 8];
        let buf_ptr = buf.as_mut_ptr();
        let rem = vec_px;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= buf.len()` is a multiple of 8,
        // so every 32-byte `vmovdqu` load/store stays strictly in bounds. Static constant
        // arrays are 32 bytes each and accessed via unaligned `vmovdqu`.
        unsafe {
            asm!(
                "vmovdqu ymm2, ymmword ptr [{bcast}]",
                "vmovdqu ymm3, ymmword ptr [{c255}]",
                "vmovdqu ymm4, ymmword ptr [{alpha_ff}]",
                "2:",
                "vmovdqu ymm0, ymmword ptr [{buf}]",
                "vpshufb ymm1, ymm0, ymm2",
                "vpsubb ymm1, ymm3, ymm1",
                "vpaddusb ymm0, ymm0, ymm1",
                "vpor ymm0, ymm0, ymm4",
                "vmovdqu ymmword ptr [{buf}], ymm0",
                "add {buf}, 32",
                "sub {rem}, 8",
                "jnz 2b",
                buf = inout(reg) buf_ptr => _,
                rem = inout(reg) rem => _,
                bcast = in(reg) ALPHA_BCAST.as_ptr(),
                c255 = in(reg) C255_B.as_ptr(),
                alpha_ff = in(reg) ALPHA_FF.as_ptr(),
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        composite_premul_over_white_scalar(&mut buf[vec_px..n]);
    }
}

/// Composites premultiplied RGBA8888 pixels over opaque white using AVX2 inline `asm!`.
#[inline]
pub fn composite_premul_over_white(buf: &mut [u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        composite_premul_over_white_asm_avx2(buf);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                composite_premul_over_white_asm_avx2(buf);
            }
        } else {
            composite_premul_over_white_scalar(buf);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    composite_premul_over_white_scalar(buf);
}

// ---------------------------------------------------------------------------
// 6. Premultiplied RGBA8888 Source-Over with Group Alpha & Optional Soft Mask
// ---------------------------------------------------------------------------

/// Scalar premultiplied RGBA8888 source-over composite with `group_alpha` and optional `mask`.
#[inline]
pub fn composite_premul_src_over_scalar(
    dst: &mut [u32],
    src: &[u32],
    group_alpha: u8,
    mask: Option<&[u8]>,
) {
    if group_alpha == 0 {
        return;
    }
    let n = match mask {
        Some(m) => dst.len().min(src.len()).min(m.len()),
        None => dst.len().min(src.len()),
    };
    let ga = u16::from(group_alpha);
    for i in 0..n {
        let eff = match mask {
            Some(m) => u16::from(div255_u16(ga * u16::from(m[i]))),
            None => ga,
        };
        if eff == 0 {
            continue;
        }
        let [sr, sg, sb, sa] = src[i].to_le_bytes();
        let sr_s = u16::from(div255_u16(u16::from(sr) * eff));
        let sg_s = u16::from(div255_u16(u16::from(sg) * eff));
        let sb_s = u16::from(div255_u16(u16::from(sb) * eff));
        let sa_s = u16::from(div255_u16(u16::from(sa) * eff));
        let inv_sa = 255 - sa_s;
        let [dr, dg, db, da] = dst[i].to_le_bytes();
        let out_r = (sr_s + u16::from(div255_u16(u16::from(dr) * inv_sa))).min(255) as u8;
        let out_g = (sg_s + u16::from(div255_u16(u16::from(dg) * inv_sa))).min(255) as u8;
        let out_b = (sb_s + u16::from(div255_u16(u16::from(db) * inv_sa))).min(255) as u8;
        let out_a = (sa_s + u16::from(div255_u16(u16::from(da) * inv_sa))).min(255) as u8;
        dst[i] = u32::from_le_bytes([out_r, out_g, out_b, out_a]);
    }
}

/// Inline x86-64 AVX2 `asm!` premultiplied RGBA8888 source-over composite (4 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn composite_premul_src_over_asm_avx2(
    dst: &mut [u32],
    src: &[u32],
    group_alpha: u8,
    mask: Option<&[u8]>,
) {
    if group_alpha == 0 {
        return;
    }
    let n = match mask {
        Some(m) => dst.len().min(src.len()).min(m.len()),
        None => dst.len().min(src.len()),
    };
    let vec_px = n & !3usize;
    if vec_px > 0 {
        static C257: [u16; 16] = [257; 16];
        static C128: [u16; 16] = [128; 16];
        static C255: [u16; 16] = [255; 16];
        static ALPHA16_BCAST: [u8; 32] = [
            6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15, 6, 7, 6, 7, 6, 7, 6, 7, 14, 15,
            14, 15, 14, 15, 14, 15,
        ];
        static COV_BCAST: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        let ga_vec: [u16; 16] = [u16::from(group_alpha); 16];
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let rem = vec_px;

        match mask {
            Some(m) => {
                let mask_ptr = m.as_ptr();
                // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len().min(src.len())
                // .min(m.len())` is a multiple of 4, so every 16-byte `src`/`dst` load/store and
                // 4-byte `mask` load stays in bounds. All static/stack constant arrays are
                // accessed with unaligned `vmovdqu`. For any `x in 0..=65025`, `x + 128 <= 65153`
                // fits in `u16`, so `vpmulhuw(x + 128, 257)` computes `((x + 128) * 257) >> 16`
                // identically to `div255_u16`.
                unsafe {
                    asm!(
                        "vmovdqu ymm3, ymmword ptr [{c257}]",
                        "vmovdqu ymm4, ymmword ptr [{c128}]",
                        "vmovdqu ymm5, ymmword ptr [{c255}]",
                        "vmovdqu ymm6, ymmword ptr [{alpha_bcast}]",
                        "vmovdqu ymm7, ymmword ptr [{ga}]",
                        "vmovdqu xmm8, xmmword ptr [{cov_bcast}]",
                        "2:",
                        "vpmovzxbw ymm0, xmmword ptr [{src}]",
                        "vpmovzxbw ymm2, xmmword ptr [{dst}]",
                        "vmovd xmm1, dword ptr [{mask}]",
                        "vpshufb xmm1, xmm1, xmm8",
                        "vpmovzxbw ymm1, xmm1",
                        "vpmullw ymm1, ymm1, ymm7",
                        "vpaddusw ymm1, ymm1, ymm4",
                        "vpmulhuw ymm1, ymm1, ymm3",
                        "vpmullw ymm0, ymm0, ymm1",
                        "vpaddusw ymm0, ymm0, ymm4",
                        "vpmulhuw ymm0, ymm0, ymm3",
                        "vpshufb ymm1, ymm0, ymm6",
                        "vpsubw ymm1, ymm5, ymm1",
                        "vpmullw ymm2, ymm2, ymm1",
                        "vpaddusw ymm2, ymm2, ymm4",
                        "vpmulhuw ymm2, ymm2, ymm3",
                        "vpaddusw ymm0, ymm0, ymm2",
                        "vextracti128 xmm1, ymm0, 1",
                        "vpackuswb xmm0, xmm0, xmm1",
                        "vmovdqu xmmword ptr [{dst}], xmm0",
                        "add {dst}, 16",
                        "add {src}, 16",
                        "add {mask}, 4",
                        "sub {rem}, 4",
                        "jnz 2b",
                        dst = inout(reg) dst_ptr => _,
                        src = inout(reg) src_ptr => _,
                        mask = inout(reg) mask_ptr => _,
                        rem = inout(reg) rem => _,
                        c257 = in(reg) C257.as_ptr(),
                        c128 = in(reg) C128.as_ptr(),
                        c255 = in(reg) C255.as_ptr(),
                        alpha_bcast = in(reg) ALPHA16_BCAST.as_ptr(),
                        ga = in(reg) ga_vec.as_ptr(),
                        cov_bcast = in(reg) COV_BCAST.as_ptr(),
                        out("ymm0") _,
                        out("ymm1") _,
                        out("ymm2") _,
                        out("ymm3") _,
                        out("ymm4") _,
                        out("ymm5") _,
                        out("ymm6") _,
                        out("ymm7") _,
                        out("ymm8") _,
                        options(nostack),
                    );
                }
            }
            None if group_alpha == 255 => {
                // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len().min(src.len())`
                // is a multiple of 4, so every 16-byte `src`/`dst` load/store stays in bounds.
                // Since `group_alpha == 255` and `mask` is `None`, `div255_u16(c * 255) == c`
                // identically for all `c in 0..=255`, so `src` scaling is skipped without loss.
                unsafe {
                    asm!(
                        "vmovdqu ymm3, ymmword ptr [{c257}]",
                        "vmovdqu ymm4, ymmword ptr [{c128}]",
                        "vmovdqu ymm5, ymmword ptr [{c255}]",
                        "vmovdqu ymm6, ymmword ptr [{alpha_bcast}]",
                        "2:",
                        "vpmovzxbw ymm0, xmmword ptr [{src}]",
                        "vpmovzxbw ymm2, xmmword ptr [{dst}]",
                        "vpshufb ymm1, ymm0, ymm6",
                        "vpsubw ymm1, ymm5, ymm1",
                        "vpmullw ymm2, ymm2, ymm1",
                        "vpaddusw ymm2, ymm2, ymm4",
                        "vpmulhuw ymm2, ymm2, ymm3",
                        "vpaddusw ymm0, ymm0, ymm2",
                        "vextracti128 xmm1, ymm0, 1",
                        "vpackuswb xmm0, xmm0, xmm1",
                        "vmovdqu xmmword ptr [{dst}], xmm0",
                        "add {dst}, 16",
                        "add {src}, 16",
                        "sub {rem}, 4",
                        "jnz 2b",
                        dst = inout(reg) dst_ptr => _,
                        src = inout(reg) src_ptr => _,
                        rem = inout(reg) rem => _,
                        c257 = in(reg) C257.as_ptr(),
                        c128 = in(reg) C128.as_ptr(),
                        c255 = in(reg) C255.as_ptr(),
                        alpha_bcast = in(reg) ALPHA16_BCAST.as_ptr(),
                        out("ymm0") _,
                        out("ymm1") _,
                        out("ymm2") _,
                        out("ymm3") _,
                        out("ymm4") _,
                        out("ymm5") _,
                        out("ymm6") _,
                        options(nostack),
                    );
                }
            }
            None => {
                // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len().min(src.len())`
                // is a multiple of 4, so every 16-byte `src`/`dst` load/store stays in bounds.
                // `x + 128 <= 65153` fits in `u16`, so `vpmulhuw(x + 128, 257)` matches
                // `div255_u16` identically.
                unsafe {
                    asm!(
                        "vmovdqu ymm3, ymmword ptr [{c257}]",
                        "vmovdqu ymm4, ymmword ptr [{c128}]",
                        "vmovdqu ymm5, ymmword ptr [{c255}]",
                        "vmovdqu ymm6, ymmword ptr [{alpha_bcast}]",
                        "vmovdqu ymm7, ymmword ptr [{ga}]",
                        "2:",
                        "vpmovzxbw ymm0, xmmword ptr [{src}]",
                        "vpmovzxbw ymm2, xmmword ptr [{dst}]",
                        "vpmullw ymm0, ymm0, ymm7",
                        "vpaddusw ymm0, ymm0, ymm4",
                        "vpmulhuw ymm0, ymm0, ymm3",
                        "vpshufb ymm1, ymm0, ymm6",
                        "vpsubw ymm1, ymm5, ymm1",
                        "vpmullw ymm2, ymm2, ymm1",
                        "vpaddusw ymm2, ymm2, ymm4",
                        "vpmulhuw ymm2, ymm2, ymm3",
                        "vpaddusw ymm0, ymm0, ymm2",
                        "vextracti128 xmm1, ymm0, 1",
                        "vpackuswb xmm0, xmm0, xmm1",
                        "vmovdqu xmmword ptr [{dst}], xmm0",
                        "add {dst}, 16",
                        "add {src}, 16",
                        "sub {rem}, 4",
                        "jnz 2b",
                        dst = inout(reg) dst_ptr => _,
                        src = inout(reg) src_ptr => _,
                        rem = inout(reg) rem => _,
                        c257 = in(reg) C257.as_ptr(),
                        c128 = in(reg) C128.as_ptr(),
                        c255 = in(reg) C255.as_ptr(),
                        alpha_bcast = in(reg) ALPHA16_BCAST.as_ptr(),
                        ga = in(reg) ga_vec.as_ptr(),
                        out("ymm0") _,
                        out("ymm1") _,
                        out("ymm2") _,
                        out("ymm3") _,
                        out("ymm4") _,
                        out("ymm5") _,
                        out("ymm6") _,
                        out("ymm7") _,
                        options(nostack),
                    );
                }
            }
        }
    }
    if vec_px < n {
        composite_premul_src_over_scalar(
            &mut dst[vec_px..n],
            &src[vec_px..n],
            group_alpha,
            mask.map(|m| &m[vec_px..n]),
        );
    }
}

/// Composites premultiplied RGBA8888 `src` over `dst` with `group_alpha` and optional `mask`
/// using AVX2 inline `asm!` when available.
#[inline]
pub fn composite_premul_src_over(
    dst: &mut [u32],
    src: &[u32],
    group_alpha: u8,
    mask: Option<&[u8]>,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        composite_premul_src_over_asm_avx2(dst, src, group_alpha, mask);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                composite_premul_src_over_asm_avx2(dst, src, group_alpha, mask);
            }
        } else {
            composite_premul_src_over_scalar(dst, src, group_alpha, mask);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    composite_premul_src_over_scalar(dst, src, group_alpha, mask);
}

// ---------------------------------------------------------------------------
// 7. Gouraud RGB Span (opaque RGBA8888, Q16.16 fixed-point linear interpolation)
// ---------------------------------------------------------------------------

/// Scalar opaque Gouraud RGB span baseline using Q16.16 wrapping fixed-point stepping.
#[inline]
pub fn gouraud_rgb_span_opaque_scalar(
    dst: &mut [u32],
    r0_q16: i32,
    dr_q16: i32,
    g0_q16: i32,
    dg_q16: i32,
    b0_q16: i32,
    db_q16: i32,
) {
    let mut r = r0_q16;
    let mut g = g0_q16;
    let mut b = b0_q16;
    for px in dst.iter_mut() {
        let rv = (r >> 16).clamp(0, 255) as u8;
        let gv = (g >> 16).clamp(0, 255) as u8;
        let bv = (b >> 16).clamp(0, 255) as u8;
        *px = u32::from_le_bytes([rv, gv, bv, 255]);
        r = r.wrapping_add(dr_q16);
        g = g.wrapping_add(dg_q16);
        b = b.wrapping_add(db_q16);
    }
}

/// Inline x86-64 AVX2 `asm!` opaque Gouraud RGB span evaluator (8 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn gouraud_rgb_span_opaque_asm_avx2(
    dst: &mut [u32],
    r0_q16: i32,
    dr_q16: i32,
    g0_q16: i32,
    dg_q16: i32,
    b0_q16: i32,
    db_q16: i32,
) {
    let n = dst.len();
    let vec_px = n & !7usize;
    if vec_px > 0 {
        #[repr(C)]
        struct RgbParams {
            r_init: [i32; 8],
            g_init: [i32; 8],
            b_init: [i32; 8],
            dr_step: [i32; 8],
            dg_step: [i32; 8],
            db_step: [i32; 8],
            zero: [i32; 8],
            c255: [i32; 8],
            alpha_ff: [u32; 8],
        }
        let init_lane = |c0: i32, dc: i32| -> [i32; 8] {
            [
                c0,
                c0.wrapping_add(dc),
                c0.wrapping_add(dc.wrapping_mul(2)),
                c0.wrapping_add(dc.wrapping_mul(3)),
                c0.wrapping_add(dc.wrapping_mul(4)),
                c0.wrapping_add(dc.wrapping_mul(5)),
                c0.wrapping_add(dc.wrapping_mul(6)),
                c0.wrapping_add(dc.wrapping_mul(7)),
            ]
        };
        let params = RgbParams {
            r_init: init_lane(r0_q16, dr_q16),
            g_init: init_lane(g0_q16, dg_q16),
            b_init: init_lane(b0_q16, db_q16),
            dr_step: [dr_q16.wrapping_mul(8); 8],
            dg_step: [dg_q16.wrapping_mul(8); 8],
            db_step: [db_q16.wrapping_mul(8); 8],
            zero: [0; 8],
            c255: [255; 8],
            alpha_ff: [0xFF00_0000; 8],
        };
        let dst_ptr = dst.as_mut_ptr();
        let chunks = vec_px >> 3;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len()` is a multiple of 8,
        // so every 32-byte `vmovdqu` store stays strictly in bounds. `RgbParams` is `#[repr(C)]`
        // with nine contiguous 32-byte fields (offsets 0..=256), accessed via unaligned `vmovdqu`.
        // Wrapping two's-complement addition matches `gouraud_rgb_span_opaque_scalar` bit-for-bit.
        unsafe {
            asm!(
                "vmovdqu ymm0, ymmword ptr [{p}]",
                "vmovdqu ymm1, ymmword ptr [{p} + 32]",
                "vmovdqu ymm2, ymmword ptr [{p} + 64]",
                "vmovdqu ymm3, ymmword ptr [{p} + 96]",
                "vmovdqu ymm4, ymmword ptr [{p} + 128]",
                "vmovdqu ymm5, ymmword ptr [{p} + 160]",
                "vmovdqu ymm6, ymmword ptr [{p} + 192]",
                "vmovdqu ymm7, ymmword ptr [{p} + 224]",
                "vmovdqu ymm8, ymmword ptr [{p} + 256]",
                "2:",
                "vpsrad ymm9, ymm0, 16",
                "vpmaxsd ymm9, ymm9, ymm6",
                "vpminsd ymm9, ymm9, ymm7",
                "vpsrad ymm10, ymm1, 16",
                "vpmaxsd ymm10, ymm10, ymm6",
                "vpminsd ymm10, ymm10, ymm7",
                "vpslld ymm10, ymm10, 8",
                "vpor ymm9, ymm9, ymm10",
                "vpsrad ymm11, ymm2, 16",
                "vpmaxsd ymm11, ymm11, ymm6",
                "vpminsd ymm11, ymm11, ymm7",
                "vpslld ymm11, ymm11, 16",
                "vpor ymm9, ymm9, ymm11",
                "vpor ymm9, ymm9, ymm8",
                "vmovdqu ymmword ptr [{dst}], ymm9",
                "vpaddd ymm0, ymm0, ymm3",
                "vpaddd ymm1, ymm1, ymm4",
                "vpaddd ymm2, ymm2, ymm5",
                "add {dst}, 32",
                "sub {chunks}, 1",
                "jnz 2b",
                dst = inout(reg) dst_ptr => _,
                chunks = inout(reg) chunks => _,
                p = in(reg) &params,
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
                out("ymm11") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        let done = vec_px as i32;
        gouraud_rgb_span_opaque_scalar(
            &mut dst[vec_px..n],
            r0_q16.wrapping_add(dr_q16.wrapping_mul(done)),
            dr_q16,
            g0_q16.wrapping_add(dg_q16.wrapping_mul(done)),
            dg_q16,
            b0_q16.wrapping_add(db_q16.wrapping_mul(done)),
            db_q16,
        );
    }
}

/// Evaluates an opaque Gouraud-interpolated RGBA8888 RGB span using AVX2 inline `asm!` when available.
#[inline]
pub fn gouraud_rgb_span_opaque(
    dst: &mut [u32],
    r0_q16: i32,
    dr_q16: i32,
    g0_q16: i32,
    dg_q16: i32,
    b0_q16: i32,
    db_q16: i32,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        gouraud_rgb_span_opaque_asm_avx2(dst, r0_q16, dr_q16, g0_q16, dg_q16, b0_q16, db_q16);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                gouraud_rgb_span_opaque_asm_avx2(
                    dst, r0_q16, dr_q16, g0_q16, dg_q16, b0_q16, db_q16,
                );
            }
        } else {
            gouraud_rgb_span_opaque_scalar(dst, r0_q16, dr_q16, g0_q16, dg_q16, b0_q16, db_q16);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    gouraud_rgb_span_opaque_scalar(dst, r0_q16, dr_q16, g0_q16, dg_q16, b0_q16, db_q16);
}

// ---------------------------------------------------------------------------
// 8. Gouraud LUT Span (Q16.16 fixed-point linear interpolation + `vpgatherdd`)
// ---------------------------------------------------------------------------

/// Scalar Gouraud LUT span baseline using Q16.16 wrapping fixed-point stepping.
#[inline]
pub fn gouraud_lut_span_opaque_scalar(dst: &mut [u32], lut: &[u32; 256], t0_q16: i32, dt_q16: i32) {
    let mut t = t0_q16;
    for px in dst.iter_mut() {
        let idx = (t >> 16).clamp(0, 255) as usize;
        *px = lut[idx];
        t = t.wrapping_add(dt_q16);
    }
}

/// Inline x86-64 AVX2 `asm!` Gouraud LUT span evaluator using `vpgatherdd` (8 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn gouraud_lut_span_opaque_asm_avx2(
    dst: &mut [u32],
    lut: &[u32; 256],
    t0_q16: i32,
    dt_q16: i32,
) {
    let n = dst.len();
    let vec_px = n & !7usize;
    if vec_px > 0 {
        #[repr(C)]
        struct LutParams {
            t_init: [i32; 8],
            t_step: [i32; 8],
            zero: [i32; 8],
            c255: [i32; 8],
        }
        let params = LutParams {
            t_init: [
                t0_q16,
                t0_q16.wrapping_add(dt_q16),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(2)),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(3)),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(4)),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(5)),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(6)),
                t0_q16.wrapping_add(dt_q16.wrapping_mul(7)),
            ],
            t_step: [dt_q16.wrapping_mul(8); 8],
            zero: [0; 8],
            c255: [255; 8],
        };
        let dst_ptr = dst.as_mut_ptr();
        let chunks = vec_px >> 3;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len()` is a multiple of 8,
        // so every 32-byte `vmovdqu` store stays strictly in bounds. `LutParams` is `#[repr(C)]`
        // with four contiguous 32-byte fields (offsets 0..=96), accessed via unaligned `vmovdqu`.
        // `vpsrad` + `vpmaxsd(0)` + `vpminsd(255)` clamps every gather index to `0..=255`, keeping
        // `vpgatherdd` strictly within `lut`. Gather destination (`ymm6`), index (`ymm4`), and
        // mask (`ymm5`) are three distinct YMM registers as required by AVX2.
        unsafe {
            asm!(
                "vmovdqu ymm0, ymmword ptr [{p}]",
                "vmovdqu ymm1, ymmword ptr [{p} + 32]",
                "vmovdqu ymm2, ymmword ptr [{p} + 64]",
                "vmovdqu ymm3, ymmword ptr [{p} + 96]",
                "2:",
                "vpsrad ymm4, ymm0, 16",
                "vpmaxsd ymm4, ymm4, ymm2",
                "vpminsd ymm4, ymm4, ymm3",
                "vpcmpeqd ymm5, ymm5, ymm5",
                "vpgatherdd ymm6, dword ptr [{lut} + ymm4*4], ymm5",
                "vmovdqu ymmword ptr [{dst}], ymm6",
                "vpaddd ymm0, ymm0, ymm1",
                "add {dst}, 32",
                "sub {chunks}, 1",
                "jnz 2b",
                dst = inout(reg) dst_ptr => _,
                chunks = inout(reg) chunks => _,
                lut = in(reg) lut.as_ptr(),
                p = in(reg) &params,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        let done = vec_px as i32;
        gouraud_lut_span_opaque_scalar(
            &mut dst[vec_px..n],
            lut,
            t0_q16.wrapping_add(dt_q16.wrapping_mul(done)),
            dt_q16,
        );
    }
}

/// Evaluates a Gouraud-interpolated span from a 256-entry RGBA8888 LUT using AVX2 inline `asm!`.
#[inline]
pub fn gouraud_lut_span_opaque(dst: &mut [u32], lut: &[u32; 256], t0_q16: i32, dt_q16: i32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        gouraud_lut_span_opaque_asm_avx2(dst, lut, t0_q16, dt_q16);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                gouraud_lut_span_opaque_asm_avx2(dst, lut, t0_q16, dt_q16);
            }
        } else {
            gouraud_lut_span_opaque_scalar(dst, lut, t0_q16, dt_q16);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    gouraud_lut_span_opaque_scalar(dst, lut, t0_q16, dt_q16);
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

    #[test]
    fn pack_rgba_to_rgb24_asm_matches_scalar_all_lengths() {
        for len in 0..=67 {
            let src: Vec<u32> = (0..len)
                .map(|i| {
                    u32::from_le_bytes([
                        ((i * 17 + 3) & 0xFF) as u8,
                        ((i * 43 + 9) & 0xFF) as u8,
                        ((i * 79 + 15) & 0xFF) as u8,
                        0xAA,
                    ])
                })
                .collect();
            let mut dst_scalar = vec![0x55u8; len * 3];
            let mut dst_asm = vec![0xCCu8; len * 3];
            pack_rgba_to_rgb24_scalar(&src, &mut dst_scalar);
            pack_rgba_to_rgb24(&src, &mut dst_asm);
            assert_eq!(dst_asm, dst_scalar, "pack_rgb24 mismatch len={len}");
        }
    }

    #[test]
    fn premul_over_white_asm_matches_scalar_all_lengths() {
        for len in 0..=67 {
            let mut buf_scalar: Vec<u32> = (0..len)
                .map(|i| {
                    let a = match i % 5 {
                        0 => 0,
                        1 => 128,
                        2 => 255,
                        _ => ((i * 53 + 17) & 0xFF) as u8,
                    };
                    // Include both valid premultiplied values (c <= a) and saturating edges.
                    let (r, g, b) = if i % 7 == 0 {
                        (255, ((i * 31) & 0xFF) as u8, 200)
                    } else {
                        (
                            div255_u16(u16::from(((i * 97 + 5) & 0xFF) as u8) * u16::from(a)),
                            div255_u16(u16::from(((i * 61 + 3) & 0xFF) as u8) * u16::from(a)),
                            div255_u16(u16::from(((i * 29 + 11) & 0xFF) as u8) * u16::from(a)),
                        )
                    };
                    u32::from_le_bytes([r, g, b, a])
                })
                .collect();
            let mut buf_asm = buf_scalar.clone();
            composite_premul_over_white_scalar(&mut buf_scalar);
            composite_premul_over_white(&mut buf_asm);
            assert_eq!(buf_asm, buf_scalar, "premul_over_white mismatch len={len}");
        }
    }

    #[test]
    fn premul_src_over_asm_matches_scalar_all_lengths() {
        let group_alphas = [0u8, 1, 127, 128, 254, 255];
        for &ga in &group_alphas {
            for len in 0..=67 {
                let dst_init: Vec<u32> = (0..len)
                    .map(|i| {
                        let a = match i % 4 {
                            0 => 0,
                            1 => 128,
                            2 => 255,
                            _ => ((i * 41 + 9) & 0xFF) as u8,
                        };
                        let r = div255_u16(u16::from(((i * 83 + 7) & 0xFF) as u8) * u16::from(a));
                        let g = div255_u16(u16::from(((i * 59 + 13) & 0xFF) as u8) * u16::from(a));
                        let b = div255_u16(u16::from(((i * 37 + 19) & 0xFF) as u8) * u16::from(a));
                        u32::from_le_bytes([r, g, b, a])
                    })
                    .collect();
                let src: Vec<u32> = (0..len)
                    .map(|i| {
                        let a = match i % 5 {
                            0 => 0,
                            1 => 1,
                            2 => 127,
                            3 => 255,
                            _ => ((i * 73 + 23) & 0xFF) as u8,
                        };
                        // Mix valid premultiplied and clamping edge inputs.
                        let (r, g, b) = if i % 9 == 0 {
                            (255, 255, 255)
                        } else {
                            (
                                div255_u16(u16::from(((i * 67 + 11) & 0xFF) as u8) * u16::from(a)),
                                div255_u16(u16::from(((i * 43 + 5) & 0xFF) as u8) * u16::from(a)),
                                div255_u16(u16::from(((i * 29 + 3) & 0xFF) as u8) * u16::from(a)),
                            )
                        };
                        u32::from_le_bytes([r, g, b, a])
                    })
                    .collect();
                let mask: Vec<u8> = (0..len)
                    .map(|i| match i % 5 {
                        0 => 0,
                        1 => 1,
                        2 => 128,
                        3 => 255,
                        _ => ((i * 61 + 17) & 0xFF) as u8,
                    })
                    .collect();

                // Without mask
                let mut dst_scalar = dst_init.clone();
                let mut dst_asm = dst_init.clone();
                composite_premul_src_over_scalar(&mut dst_scalar, &src, ga, None);
                composite_premul_src_over(&mut dst_asm, &src, ga, None);
                assert_eq!(
                    dst_asm, dst_scalar,
                    "premul_src_over (no mask) mismatch ga={ga} len={len}"
                );

                // With mask
                let mut dst_scalar = dst_init.clone();
                let mut dst_asm = dst_init.clone();
                composite_premul_src_over_scalar(&mut dst_scalar, &src, ga, Some(&mask));
                composite_premul_src_over(&mut dst_asm, &src, ga, Some(&mask));
                assert_eq!(
                    dst_asm, dst_scalar,
                    "premul_src_over (mask) mismatch ga={ga} len={len}"
                );
            }
        }
    }

    #[test]
    fn gouraud_rgb_span_opaque_asm_matches_scalar_all_lengths() {
        let cases: &[(i32, i32, i32, i32, i32, i32)] = &[
            // Normal positive ramp
            (0, 4 << 16, 128 << 16, 2 << 16, 64 << 16, 3 << 16),
            // Negative slopes and sub-zero clamping
            (
                200 << 16,
                -(7 << 16),
                255 << 16,
                -(5 << 16),
                50 << 16,
                -(9 << 16),
            ),
            // Clamping below 0 and above 255 << 16
            (
                -(10 << 16),
                8 << 16,
                240 << 16,
                6 << 16,
                270 << 16,
                -(12 << 16),
            ),
            // Extreme wrapping slopes
            (
                i32::MAX - 1024,
                0x1234_5678,
                i32::MIN + 512,
                -0x2345_6789,
                128 << 16,
                i32::MIN,
            ),
            (
                0,
                i32::MAX / 3,
                255 << 16,
                i32::MIN / 3,
                127 << 16,
                i32::MAX,
            ),
            // Constant / zero slope
            (12 << 16, 0, 234 << 16, 0, 56 << 16, 0),
        ];
        for &(r0, dr, g0, dg, b0, db) in cases {
            for len in 0..=67 {
                let mut dst_scalar = vec![0x1122_3344u32; len];
                let mut dst_dispatch = vec![0xDEAD_BEEFu32; len];
                gouraud_rgb_span_opaque_scalar(&mut dst_scalar, r0, dr, g0, dg, b0, db);
                gouraud_rgb_span_opaque(&mut dst_dispatch, r0, dr, g0, dg, b0, db);
                assert_eq!(
                    dst_dispatch, dst_scalar,
                    "gouraud_rgb dispatch mismatch len={len} r0={r0} dr={dr}"
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut dst_asm = vec![0xCAFE_BABEu32; len];
                    // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        gouraud_rgb_span_opaque_asm_avx2(&mut dst_asm, r0, dr, g0, dg, b0, db);
                    }
                    assert_eq!(
                        dst_asm, dst_scalar,
                        "gouraud_rgb asm_avx2 mismatch len={len} r0={r0} dr={dr}"
                    );
                }
            }
        }
    }

    #[test]
    fn gouraud_lut_span_opaque_asm_matches_scalar_all_lengths() {
        let mut lut = [0u32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = i as u8;
            let a = match i % 5 {
                0 => 0,
                1 => 64,
                2 => 128,
                3 => 200,
                _ => 255,
            };
            *slot = u32::from_le_bytes([v, 255 - v, v.wrapping_mul(7).wrapping_add(13), a]);
        }
        let cases: &[(i32, i32)] = &[
            // Normal positive ramp
            (0, 4 << 16),
            // Fractional Q16.16 step
            (10 << 16, 0x0002_8000),
            // Negative slope
            (255 << 16, -(6 << 16)),
            // Clamping below 0 and above 255 << 16
            (-(16 << 16), 9 << 16),
            (270 << 16, -(11 << 16)),
            // Extreme wrapping slopes
            (i32::MAX - 4096, 0x1357_9BDF),
            (i32::MIN + 4096, -0x2468_ACE1),
            (128 << 16, i32::MIN),
            (0, i32::MAX),
            // Constant / zero slope
            (42 << 16, 0),
        ];
        for &(t0, dt) in cases {
            for len in 0..=67 {
                let mut dst_scalar = vec![0x1122_3344u32; len];
                let mut dst_dispatch = vec![0xDEAD_BEEFu32; len];
                gouraud_lut_span_opaque_scalar(&mut dst_scalar, &lut, t0, dt);
                gouraud_lut_span_opaque(&mut dst_dispatch, &lut, t0, dt);
                assert_eq!(
                    dst_dispatch, dst_scalar,
                    "gouraud_lut dispatch mismatch len={len} t0={t0} dt={dt}"
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut dst_asm = vec![0xCAFE_BABEu32; len];
                    // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        gouraud_lut_span_opaque_asm_avx2(&mut dst_asm, &lut, t0, dt);
                    }
                    assert_eq!(
                        dst_asm, dst_scalar,
                        "gouraud_lut asm_avx2 mismatch len={len} t0={t0} dt={dt}"
                    );
                }
            }
        }
    }
}
