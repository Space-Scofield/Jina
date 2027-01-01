//! Hand-written inline x86-64 AVX2 `asm!` hot-path kernels with scalar fallbacks.
//!
//! All kernels expose runtime CPU feature dispatch (`is_x86_feature_detected!("avx2")`
//! when not compiled with `-C target-feature=+avx2`) and exact scalar parity.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    int32x4_t, uint8x16x3_t, uint8x16x4_t, uint16x8_t, vaddq_f32, vaddq_s32, vaddq_u16, vandq_u32,
    vbslq_f32, vcgeq_f32, vcleq_f32, vcombine_u8, vcvtnq_s32_f32, vdupq_n_f32, vdupq_n_s32,
    vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vget_high_u8, vget_low_u8, vld1q_f32, vld1q_u8, vld4q_u8,
    vmaxq_f32, vmaxq_s32, vminq_f32, vminq_s32, vmovl_u8, vmovn_u16, vmulq_f32, vmulq_u16,
    vorrq_u32, vqaddq_u8, vreinterpretq_u32_s32, vshlq_n_s32, vshrq_n_s32, vshrq_n_u16, vsqrtq_f32,
    vst1q_s32, vst1q_u8, vst1q_u32, vst3q_u8, vst4q_u8, vsubq_f32, vsubq_u8, vsubq_u16,
};
#[cfg(target_arch = "x86_64")]
use core::arch::asm;

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn div255_u16_neon(x: uint16x8_t) -> uint16x8_t {
    let t = vaddq_u16(x, vdupq_n_u16(128));
    vshrq_n_u16::<8>(vaddq_u16(t, vshrq_n_u16::<8>(t)))
}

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

/// ARM64 NEON clip-mask intersection processing 16 bytes per iteration.
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn apply_clip_mask_neon(cov: &mut [u8], mask: &[u8]) {
    let n = cov.len().min(mask.len());
    let mut i = 0usize;
    let cov_ptr = cov.as_mut_ptr();
    let mask_ptr = mask.as_ptr();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= cov.len().min(mask.len())`, non-aliasing.
        unsafe {
            let c = vld1q_u8(cov_ptr.add(i));
            let m = vld1q_u8(mask_ptr.add(i));
            let lo = div255_u16_neon(vmulq_u16(
                vmovl_u8(vget_low_u8(c)),
                vmovl_u8(vget_low_u8(m)),
            ));
            let hi = div255_u16_neon(vmulq_u16(
                vmovl_u8(vget_high_u8(c)),
                vmovl_u8(vget_high_u8(m)),
            ));
            vst1q_u8(cov_ptr.add(i), vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
        }
        i += 16;
    }
    if i < n {
        apply_clip_mask_scalar(&mut cov[i..n], &mask[i..n]);
    }
}

/// Multiplies `cov` coverage bytes by `mask` bytes using AVX2 (`x86_64`) or NEON (`aarch64`).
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        apply_clip_mask_neon(cov, mask);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON axial shading row evaluator (4 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn eval_axial_shading_row_neon(dst: &mut [u32], lut: &[u32; 256], t0: f32, dt: f32) {
    let n = dst.len();
    let mut i = 0usize;
    const BASE: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
    // SAFETY: `BASE` is a static 4-element `f32` array valid for NEON load.
    let mut v_idx = unsafe { vld1q_f32(BASE.as_ptr()) };
    let v_inc = vdupq_n_f32(4.0);
    let v_t0 = vdupq_n_f32(t0);
    let v_dt = vdupq_n_f32(dt);
    let v_zero = vdupq_n_f32(0.0);
    let v_one = vdupq_n_f32(1.0);
    let v_scale = vdupq_n_f32(255.0);
    let mut idxs = [0i32; 4];

    while i + 4 <= n {
        let t = vaddq_f32(v_t0, vmulq_f32(v_idx, v_dt));
        let clamped = vminq_f32(vmaxq_f32(t, v_zero), v_one);
        let q = vcvtnq_s32_f32(vmulq_f32(clamped, v_scale));
        // SAFETY: `idxs` holds 4 writable `i32` slots; clamped `[0, 1] * 255` stays in `0..=255`.
        unsafe { vst1q_s32(idxs.as_mut_ptr(), q) };
        dst[i] = lut[idxs[0] as usize];
        dst[i + 1] = lut[idxs[1] as usize];
        dst[i + 2] = lut[idxs[2] as usize];
        dst[i + 3] = lut[idxs[3] as usize];
        v_idx = vaddq_f32(v_idx, v_inc);
        i += 4;
    }
    if i < n {
        eval_axial_shading_row_scalar(&mut dst[i..n], lut, t0 + (i as f32) * dt, dt);
    }
}

/// Evaluates an axial shading row from a 256-entry RGBA8888 LUT using AVX2 (`x86_64`) or NEON.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        eval_axial_shading_row_neon(dst, lut, t0, dt);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON Multiply coverage blender processing 16 RGBA8888 pixels per iteration.
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn blend_multiply_coverage_neon(dst: &mut [u32], cov: &[u8], color: u32) {
    let n = dst.len().min(cov.len());
    let [sr, sg, sb, sa] = color.to_le_bytes();
    if sa == 0 {
        return;
    }
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let cov_ptr = cov.as_ptr();
    let v_sr = vdupq_n_u16(u16::from(sr));
    let v_sg = vdupq_n_u16(u16::from(sg));
    let v_sb = vdupq_n_u16(u16::from(sb));
    let v_sa = vdupq_n_u16(u16::from(sa));
    let v_255 = vdupq_n_u16(255);

    let blend_half = |s_ch: uint16x8_t, d_ch: uint16x8_t, a: uint16x8_t, inv_a: uint16x8_t| {
        let m = div255_u16_neon(vmulq_u16(s_ch, d_ch));
        vmovn_u16(div255_u16_neon(vaddq_u16(
            vmulq_u16(m, a),
            vmulq_u16(d_ch, inv_a),
        )))
    };

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= dst.len().min(cov.len())`, non-aliasing.
        unsafe {
            let d = vld4q_u8(dst_ptr.add(i * 4));
            let c = vld1q_u8(cov_ptr.add(i));

            let a_lo = div255_u16_neon(vmulq_u16(v_sa, vmovl_u8(vget_low_u8(c))));
            let a_hi = div255_u16_neon(vmulq_u16(v_sa, vmovl_u8(vget_high_u8(c))));
            let inv_lo = vsubq_u16(v_255, a_lo);
            let inv_hi = vsubq_u16(v_255, a_hi);

            let out_r = vcombine_u8(
                blend_half(v_sr, vmovl_u8(vget_low_u8(d.0)), a_lo, inv_lo),
                blend_half(v_sr, vmovl_u8(vget_high_u8(d.0)), a_hi, inv_hi),
            );
            let out_g = vcombine_u8(
                blend_half(v_sg, vmovl_u8(vget_low_u8(d.1)), a_lo, inv_lo),
                blend_half(v_sg, vmovl_u8(vget_high_u8(d.1)), a_hi, inv_hi),
            );
            let out_b = vcombine_u8(
                blend_half(v_sb, vmovl_u8(vget_low_u8(d.2)), a_lo, inv_lo),
                blend_half(v_sb, vmovl_u8(vget_high_u8(d.2)), a_hi, inv_hi),
            );
            let da_lo = div255_u16_neon(vmulq_u16(vmovl_u8(vget_low_u8(d.3)), inv_lo));
            let da_hi = div255_u16_neon(vmulq_u16(vmovl_u8(vget_high_u8(d.3)), inv_hi));
            let out_a = vqaddq_u8(
                vcombine_u8(vmovn_u16(a_lo), vmovn_u16(a_hi)),
                vcombine_u8(vmovn_u16(da_lo), vmovn_u16(da_hi)),
            );
            vst4q_u8(dst_ptr.add(i * 4), uint8x16x4_t(out_r, out_g, out_b, out_a));
        }
        i += 16;
    }
    if i < n {
        blend_multiply_coverage_scalar(&mut dst[i..n], &cov[i..n], color);
    }
}

/// Composites `color` with `cov` coverage onto `dst` using PDF `Multiply`.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        blend_multiply_coverage_neon(dst, cov, color);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON `RGBA8888 -> RGB24` packer (16 pixels/iter via `vld4q_u8`/`vst3q_u8`).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn pack_rgba_to_rgb24_neon(src: &[u32], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    let mut i = 0usize;
    let src_ptr = src.as_ptr().cast::<u8>();
    let dst_ptr = dst.as_mut_ptr();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so 64 bytes from `src` and 48 bytes at `dst` are valid.
        unsafe {
            let px = vld4q_u8(src_ptr.add(i * 4));
            vst3q_u8(dst_ptr.add(i * 3), uint8x16x3_t(px.0, px.1, px.2));
        }
        i += 16;
    }
    if i < n {
        pack_rgba_to_rgb24_scalar(&src[i..n], &mut dst[i * 3..n * 3]);
    }
}

/// Converts packed `RGBA8888` pixels into tightly packed `RGB24` bytes.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        pack_rgba_to_rgb24_neon(src, dst);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON premultiplied RGBA8888 composite over white (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn composite_premul_over_white_neon(buf: &mut [u32]) {
    let n = buf.len();
    let mut i = 0usize;
    let ptr = buf.as_mut_ptr().cast::<u8>();
    let c255 = vdupq_n_u8(255);
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so 64 bytes at `ptr.add(i * 4)` are in bounds.
        unsafe {
            let px = vld4q_u8(ptr.add(i * 4));
            let inv_a = vsubq_u8(c255, px.3);
            vst4q_u8(
                ptr.add(i * 4),
                uint8x16x4_t(
                    vqaddq_u8(px.0, inv_a),
                    vqaddq_u8(px.1, inv_a),
                    vqaddq_u8(px.2, inv_a),
                    c255,
                ),
            );
        }
        i += 16;
    }
    if i < n {
        composite_premul_over_white_scalar(&mut buf[i..n]);
    }
}

/// Composites premultiplied RGBA8888 pixels over opaque white.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        composite_premul_over_white_neon(buf);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON premultiplied RGBA8888 source-over composite (16 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn composite_premul_src_over_neon(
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
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let src_ptr = src.as_ptr().cast::<u8>();
    let v_ga = vdupq_n_u16(u16::from(group_alpha));
    let v_255 = vdupq_n_u16(255);

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, non-aliasing across `dst`, `src`, and optional `mask`.
        unsafe {
            let s = vld4q_u8(src_ptr.add(i * 4));
            let d = vld4q_u8(dst_ptr.add(i * 4));
            let (eff_lo, eff_hi) = match mask {
                Some(m) => {
                    let mv = vld1q_u8(m.as_ptr().add(i));
                    (
                        div255_u16_neon(vmulq_u16(v_ga, vmovl_u8(vget_low_u8(mv)))),
                        div255_u16_neon(vmulq_u16(v_ga, vmovl_u8(vget_high_u8(mv)))),
                    )
                }
                None => (v_ga, v_ga),
            };
            let sa_lo = div255_u16_neon(vmulq_u16(vmovl_u8(vget_low_u8(s.3)), eff_lo));
            let sa_hi = div255_u16_neon(vmulq_u16(vmovl_u8(vget_high_u8(s.3)), eff_hi));
            let inv_lo = vsubq_u16(v_255, sa_lo);
            let inv_hi = vsubq_u16(v_255, sa_hi);

            let comp_ch = |sc: core::arch::aarch64::uint8x16_t,
                           dc: core::arch::aarch64::uint8x16_t| {
                let lo_s = div255_u16_neon(vmulq_u16(vmovl_u8(vget_low_u8(sc)), eff_lo));
                let hi_s = div255_u16_neon(vmulq_u16(vmovl_u8(vget_high_u8(sc)), eff_hi));
                let lo_d = div255_u16_neon(vmulq_u16(vmovl_u8(vget_low_u8(dc)), inv_lo));
                let hi_d = div255_u16_neon(vmulq_u16(vmovl_u8(vget_high_u8(dc)), inv_hi));
                vqaddq_u8(
                    vcombine_u8(vmovn_u16(lo_s), vmovn_u16(hi_s)),
                    vcombine_u8(vmovn_u16(lo_d), vmovn_u16(hi_d)),
                )
            };
            let out_r = comp_ch(s.0, d.0);
            let out_g = comp_ch(s.1, d.1);
            let out_b = comp_ch(s.2, d.2);
            let out_a = vqaddq_u8(
                vcombine_u8(vmovn_u16(sa_lo), vmovn_u16(sa_hi)),
                vcombine_u8(
                    vmovn_u16(div255_u16_neon(vmulq_u16(
                        vmovl_u8(vget_low_u8(d.3)),
                        inv_lo,
                    ))),
                    vmovn_u16(div255_u16_neon(vmulq_u16(
                        vmovl_u8(vget_high_u8(d.3)),
                        inv_hi,
                    ))),
                ),
            );
            vst4q_u8(dst_ptr.add(i * 4), uint8x16x4_t(out_r, out_g, out_b, out_a));
        }
        i += 16;
    }
    if i < n {
        composite_premul_src_over_scalar(
            &mut dst[i..n],
            &src[i..n],
            group_alpha,
            mask.map(|m| &m[i..n]),
        );
    }
}

/// Composites premultiplied RGBA8888 `src` over `dst` with `group_alpha` and optional `mask`.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        composite_premul_src_over_neon(dst, src, group_alpha, mask);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON opaque Gouraud RGB span evaluator (4 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn gouraud_rgb_span_opaque_neon(
    dst: &mut [u32],
    r0_q16: i32,
    dr_q16: i32,
    g0_q16: i32,
    dg_q16: i32,
    b0_q16: i32,
    db_q16: i32,
) {
    let n = dst.len();
    let mut i = 0usize;
    let init4 = |c0: i32, dc: i32| -> int32x4_t {
        let arr = [
            c0,
            c0.wrapping_add(dc),
            c0.wrapping_add(dc.wrapping_mul(2)),
            c0.wrapping_add(dc.wrapping_mul(3)),
        ];
        // SAFETY: `arr` is a local 4-element `i32` array valid for NEON load.
        unsafe { core::arch::aarch64::vld1q_s32(arr.as_ptr()) }
    };
    let mut vr = init4(r0_q16, dr_q16);
    let mut vg = init4(g0_q16, dg_q16);
    let mut vb = init4(b0_q16, db_q16);
    let sr = vdupq_n_s32(dr_q16.wrapping_mul(4));
    let sg = vdupq_n_s32(dg_q16.wrapping_mul(4));
    let sb = vdupq_n_s32(db_q16.wrapping_mul(4));
    let zero = vdupq_n_s32(0);
    let c255 = vdupq_n_s32(255);
    let alpha_ff = vdupq_n_u32(0xFF00_0000);
    let dst_ptr = dst.as_mut_ptr();

    while i + 4 <= n {
        let r = vminq_s32(vmaxq_s32(vshrq_n_s32::<16>(vr), zero), c255);
        let g = vshlq_n_s32::<8>(vminq_s32(vmaxq_s32(vshrq_n_s32::<16>(vg), zero), c255));
        let b = vshlq_n_s32::<16>(vminq_s32(vmaxq_s32(vshrq_n_s32::<16>(vb), zero), c255));
        let px = vorrq_u32(
            vorrq_u32(
                vreinterpretq_u32_s32(r),
                vorrq_u32(vreinterpretq_u32_s32(g), vreinterpretq_u32_s32(b)),
            ),
            alpha_ff,
        );
        // SAFETY: `i + 4 <= n == dst.len()`, so 16 bytes at `dst_ptr.add(i)` are in bounds.
        unsafe { vst1q_u32(dst_ptr.add(i), px) };
        vr = vaddq_s32(vr, sr);
        vg = vaddq_s32(vg, sg);
        vb = vaddq_s32(vb, sb);
        i += 4;
    }
    if i < n {
        let done = i as i32;
        gouraud_rgb_span_opaque_scalar(
            &mut dst[i..n],
            r0_q16.wrapping_add(dr_q16.wrapping_mul(done)),
            dr_q16,
            g0_q16.wrapping_add(dg_q16.wrapping_mul(done)),
            dg_q16,
            b0_q16.wrapping_add(db_q16.wrapping_mul(done)),
            db_q16,
        );
    }
}

/// Evaluates an opaque Gouraud-interpolated RGBA8888 RGB span.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        gouraud_rgb_span_opaque_neon(dst, r0_q16, dr_q16, g0_q16, dg_q16, b0_q16, db_q16);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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

/// ARM64 NEON Gouraud LUT span evaluator (4 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn gouraud_lut_span_opaque_neon(dst: &mut [u32], lut: &[u32; 256], t0_q16: i32, dt_q16: i32) {
    let n = dst.len();
    let mut i = 0usize;
    let init = [
        t0_q16,
        t0_q16.wrapping_add(dt_q16),
        t0_q16.wrapping_add(dt_q16.wrapping_mul(2)),
        t0_q16.wrapping_add(dt_q16.wrapping_mul(3)),
    ];
    // SAFETY: `init` is a local 4-element `i32` array valid for NEON load.
    let mut vt = unsafe { core::arch::aarch64::vld1q_s32(init.as_ptr()) };
    let st = vdupq_n_s32(dt_q16.wrapping_mul(4));
    let zero = vdupq_n_s32(0);
    let c255 = vdupq_n_s32(255);
    let mut idxs = [0i32; 4];

    while i + 4 <= n {
        let q = vminq_s32(vmaxq_s32(vshrq_n_s32::<16>(vt), zero), c255);
        // SAFETY: `idxs` holds 4 writable `i32` slots, clamped to `0..=255`.
        unsafe { vst1q_s32(idxs.as_mut_ptr(), q) };
        dst[i] = lut[idxs[0] as usize];
        dst[i + 1] = lut[idxs[1] as usize];
        dst[i + 2] = lut[idxs[2] as usize];
        dst[i + 3] = lut[idxs[3] as usize];
        vt = vaddq_s32(vt, st);
        i += 4;
    }
    if i < n {
        let done = i as i32;
        gouraud_lut_span_opaque_scalar(
            &mut dst[i..n],
            lut,
            t0_q16.wrapping_add(dt_q16.wrapping_mul(done)),
            dt_q16,
        );
    }
}

/// Evaluates a Gouraud-interpolated span from a 256-entry RGBA8888 LUT.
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        gouraud_lut_span_opaque_neon(dst, lut, t0_q16, dt_q16);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    gouraud_lut_span_opaque_scalar(dst, lut, t0_q16, dt_q16);
}

// ---------------------------------------------------------------------------
// 9. Radial Shading Row (ShadingType 3 quadratic solve + `vpgatherdd`)
// ---------------------------------------------------------------------------

/// Scalar radial shading row evaluator (`ShadingType 3`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_radial_shading_row_scalar(
    dst: &mut [u32],
    lut: &[u32; 256],
    px0_start: f32,
    py0: f32,
    cdx: f32,
    cdy: f32,
    tr0: f32,
    dr: f32,
    a_q: f32,
    extend0: bool,
    extend1: bool,
    miss_px: u32,
) {
    if dst.is_empty() {
        return;
    }
    if a_q.abs() <= 1e-6 {
        dst.fill(miss_px);
        return;
    }
    let b_const = py0 * cdy + tr0 * dr;
    let c_const = py0 * py0 - tr0 * tr0;
    let four_a = 4.0 * a_q;
    let inv_2a = 0.5 / a_q;
    for (i, out) in dst.iter_mut().enumerate() {
        let px0 = px0_start + i as f32;
        let b_q = -2.0 * (px0 * cdx + b_const);
        let c_q = px0 * px0 + c_const;
        let disc = b_q * b_q - four_a * c_q;
        if disc < 0.0 {
            *out = miss_px;
            continue;
        }
        let sq = disc.sqrt();
        let s1 = (-b_q - sq) * inv_2a;
        let s2 = (-b_q + sq) * inv_2a;
        let hi = s1.max(s2);
        let lo = s1.min(s2);
        let valid_hi = tr0 + hi * dr >= 0.0 && (hi >= 0.0 || extend0) && (hi <= 1.0 || extend1);
        let valid_lo = tr0 + lo * dr >= 0.0 && (lo >= 0.0 || extend0) && (lo <= 1.0 || extend1);
        let s = if valid_hi {
            hi
        } else if valid_lo {
            lo
        } else {
            *out = miss_px;
            continue;
        };
        let idx = (s.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
        *out = lut[idx.min(255)];
    }
}

/// Inline x86-64 AVX2 `asm!` radial shading row evaluator (`ShadingType 3`, 8 px/iter).
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn eval_radial_shading_row_asm_avx2(
    dst: &mut [u32],
    lut: &[u32; 256],
    px0_start: f32,
    py0: f32,
    cdx: f32,
    cdy: f32,
    tr0: f32,
    dr: f32,
    a_q: f32,
    extend0: bool,
    extend1: bool,
    miss_px: u32,
) {
    if dst.is_empty() || a_q.abs() <= 1e-6 {
        eval_radial_shading_row_scalar(
            dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
        );
        return;
    }
    let n = dst.len();
    let vec_px = n & !7usize;
    if vec_px > 0 {
        #[repr(C, align(32))]
        struct RadialParams {
            px0_vec: [f32; 8],
            step_8: [f32; 8],
            cdx: [f32; 8],
            neg2: [f32; 8],
            b_const: [f32; 8],
            c_const: [f32; 8],
            four_a: [f32; 8],
            inv_2a: [f32; 8],
            tr0: [f32; 8],
            dr: [f32; 8],
            zero: [f32; 8],
            one: [f32; 8],
            v255: [f32; 8],
            ext0_mask: [u32; 8],
            ext1_mask: [u32; 8],
            miss_vec: [u32; 8],
            i255: [i32; 8],
        }
        const {
            assert!(core::mem::offset_of!(RadialParams, px0_vec) == 0);
            assert!(core::mem::offset_of!(RadialParams, step_8) == 32);
            assert!(core::mem::offset_of!(RadialParams, cdx) == 64);
            assert!(core::mem::offset_of!(RadialParams, neg2) == 96);
            assert!(core::mem::offset_of!(RadialParams, b_const) == 128);
            assert!(core::mem::offset_of!(RadialParams, c_const) == 160);
            assert!(core::mem::offset_of!(RadialParams, four_a) == 192);
            assert!(core::mem::offset_of!(RadialParams, inv_2a) == 224);
            assert!(core::mem::offset_of!(RadialParams, tr0) == 256);
            assert!(core::mem::offset_of!(RadialParams, dr) == 288);
            assert!(core::mem::offset_of!(RadialParams, zero) == 320);
            assert!(core::mem::offset_of!(RadialParams, one) == 352);
            assert!(core::mem::offset_of!(RadialParams, v255) == 384);
            assert!(core::mem::offset_of!(RadialParams, ext0_mask) == 416);
            assert!(core::mem::offset_of!(RadialParams, ext1_mask) == 448);
            assert!(core::mem::offset_of!(RadialParams, miss_vec) == 480);
            assert!(core::mem::offset_of!(RadialParams, i255) == 512);
        }

        let params = RadialParams {
            px0_vec: [
                px0_start,
                px0_start + 1.0,
                px0_start + 2.0,
                px0_start + 3.0,
                px0_start + 4.0,
                px0_start + 5.0,
                px0_start + 6.0,
                px0_start + 7.0,
            ],
            step_8: [8.0; 8],
            cdx: [cdx; 8],
            neg2: [-2.0; 8],
            b_const: [py0 * cdy + tr0 * dr; 8],
            c_const: [py0 * py0 - tr0 * tr0; 8],
            four_a: [4.0 * a_q; 8],
            inv_2a: [0.5 / a_q; 8],
            tr0: [tr0; 8],
            dr: [dr; 8],
            zero: [0.0; 8],
            one: [1.0; 8],
            v255: [255.0; 8],
            ext0_mask: if extend0 { [!0u32; 8] } else { [0u32; 8] },
            ext1_mask: if extend1 { [!0u32; 8] } else { [0u32; 8] },
            miss_vec: [miss_px; 8],
            i255: [255; 8],
        };
        let dst_ptr = dst.as_mut_ptr();
        let chunks = vec_px >> 3;

        // SAFETY: Caller guarantees AVX2 support. `vec_px <= dst.len()` is a multiple of 8,
        // so every 32-byte `vmovdqu` store stays strictly in bounds. `RadialParams` is
        // `#[repr(C, align(32))]` with seventeen contiguous 32-byte fields (offsets 0..=512),
        // verified by the `const` `offset_of!` assertions above, so every aligned `vmovaps`
        // load and memory operand is aligned and in bounds. `vmaxps`/`vminps` with `zero`/`one`
        // as `src2` neutralize NaN lanes, and `vpmaxsd(0)`/`vpminsd(255)` clamp every gather
        // index strictly to `0..=255`, keeping `vpgatherdd` within `lut`. Gather destination
        // (`ymm13`), index (`ymm4`), and mask (`ymm14`) are three distinct YMM registers as
        // required by AVX2. Non-signaling comparisons (`_CMP_GE_OQ = 0x1D`, `_CMP_LE_OQ = 0x12`)
        // prevent FP exceptions on invalid/NaN lanes.
        unsafe {
            asm!(
                "vmovaps ymm0, ymmword ptr [{p}]",
                "vmovaps ymm1, ymmword ptr [{p} + 320]",
                "vmovaps ymm2, ymmword ptr [{p} + 352]",
                "2:",
                // b_q = -2.0 * (px0 * cdx + b_const)
                "vmulps ymm3, ymm0, ymmword ptr [{p} + 64]",
                "vaddps ymm3, ymm3, ymmword ptr [{p} + 128]",
                "vmulps ymm3, ymm3, ymmword ptr [{p} + 96]",
                // c_q = px0 * px0 + c_const
                "vmulps ymm4, ymm0, ymm0",
                "vaddps ymm4, ymm4, ymmword ptr [{p} + 160]",
                // disc = b_q * b_q - four_a * c_q
                "vmulps ymm5, ymm3, ymm3",
                "vmulps ymm4, ymm4, ymmword ptr [{p} + 192]",
                "vsubps ymm5, ymm5, ymm4",
                // disc_ok = (disc >= 0.0)
                "vcmpps ymm6, ymm5, ymm1, 0x1D",
                // sq = sqrt(max(disc, 0.0))
                "vmaxps ymm5, ymm5, ymm1",
                "vsqrtps ymm5, ymm5",
                // s1 = (-b_q - sq) * inv_2a, s2 = (-b_q + sq) * inv_2a
                "vsubps ymm3, ymm1, ymm3",
                "vmovaps ymm7, ymmword ptr [{p} + 224]",
                "vsubps ymm4, ymm3, ymm5",
                "vmulps ymm4, ymm4, ymm7",
                "vaddps ymm3, ymm3, ymm5",
                "vmulps ymm3, ymm3, ymm7",
                // hi = max(s1, s2), lo = min(s1, s2)
                "vmaxps ymm5, ymm4, ymm3",
                "vminps ymm4, ymm4, ymm3",
                // Load tr0, dr, ext0_mask, ext1_mask
                "vmovaps ymm7, ymmword ptr [{p} + 256]",
                "vmovaps ymm8, ymmword ptr [{p} + 288]",
                "vmovaps ymm9, ymmword ptr [{p} + 416]",
                "vmovaps ymm10, ymmword ptr [{p} + 448]",
                // valid_hi = (tr0 + hi*dr >= 0) & ((hi >= 0) | ext0) & ((hi <= 1) | ext1)
                "vmulps ymm11, ymm5, ymm8",
                "vaddps ymm11, ymm11, ymm7",
                "vcmpps ymm11, ymm11, ymm1, 0x1D",
                "vcmpps ymm12, ymm5, ymm1, 0x1D",
                "vorps ymm12, ymm12, ymm9",
                "vandps ymm11, ymm11, ymm12",
                "vcmpps ymm12, ymm5, ymm2, 0x12",
                "vorps ymm12, ymm12, ymm10",
                "vandps ymm11, ymm11, ymm12",
                // valid_lo = (tr0 + lo*dr >= 0) & ((lo >= 0) | ext0) & ((lo <= 1) | ext1)
                "vmulps ymm12, ymm4, ymm8",
                "vaddps ymm12, ymm12, ymm7",
                "vcmpps ymm12, ymm12, ymm1, 0x1D",
                "vcmpps ymm13, ymm4, ymm1, 0x1D",
                "vorps ymm13, ymm13, ymm9",
                "vandps ymm12, ymm12, ymm13",
                "vcmpps ymm13, ymm4, ymm2, 0x12",
                "vorps ymm13, ymm13, ymm10",
                "vandps ymm12, ymm12, ymm13",
                // valid_any = disc_ok & (valid_hi | valid_lo)
                "vorps ymm12, ymm12, ymm11",
                "vandps ymm12, ymm12, ymm6",
                // s = valid_hi ? hi : lo
                "vblendvps ymm4, ymm4, ymm5, ymm11",
                // idx = clamp(round_even(clamp(s, 0.0, 1.0) * 255.0), 0, 255)
                "vmaxps ymm4, ymm4, ymm1",
                "vminps ymm4, ymm4, ymm2",
                "vmulps ymm4, ymm4, ymmword ptr [{p} + 384]",
                "vcvtps2dq ymm4, ymm4",
                "vpmaxsd ymm4, ymm4, ymm1",
                "vpminsd ymm4, ymm4, ymmword ptr [{p} + 512]",
                // gather + blend with miss_px
                "vpcmpeqd ymm14, ymm14, ymm14",
                "vpgatherdd ymm13, dword ptr [{lut} + ymm4*4], ymm14",
                "vmovaps ymm15, ymmword ptr [{p} + 480]",
                "vblendvps ymm13, ymm15, ymm13, ymm12",
                "vmovdqu ymmword ptr [{dst}], ymm13",
                "vaddps ymm0, ymm0, ymmword ptr [{p} + 32]",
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
                out("ymm7") _,
                out("ymm8") _,
                out("ymm9") _,
                out("ymm10") _,
                out("ymm11") _,
                out("ymm12") _,
                out("ymm13") _,
                out("ymm14") _,
                out("ymm15") _,
                options(nostack),
            );
        }
    }
    if vec_px < n {
        let b_const = py0 * cdy + tr0 * dr;
        let c_const = py0 * py0 - tr0 * tr0;
        let four_a = 4.0 * a_q;
        let inv_2a = 0.5 / a_q;
        for (k, out) in dst[vec_px..n].iter_mut().enumerate() {
            let px0 = px0_start + (vec_px + k) as f32;
            let b_q = -2.0 * (px0 * cdx + b_const);
            let c_q = px0 * px0 + c_const;
            let disc = b_q * b_q - four_a * c_q;
            if disc < 0.0 {
                *out = miss_px;
                continue;
            }
            let sq = disc.sqrt();
            let s1 = (-b_q - sq) * inv_2a;
            let s2 = (-b_q + sq) * inv_2a;
            let hi = s1.max(s2);
            let lo = s1.min(s2);
            let valid_hi = tr0 + hi * dr >= 0.0 && (hi >= 0.0 || extend0) && (hi <= 1.0 || extend1);
            let valid_lo = tr0 + lo * dr >= 0.0 && (lo >= 0.0 || extend0) && (lo <= 1.0 || extend1);
            let s = if valid_hi {
                hi
            } else if valid_lo {
                lo
            } else {
                *out = miss_px;
                continue;
            };
            let idx = (s.clamp(0.0, 1.0) * 255.0).round_ties_even() as usize;
            *out = lut[idx.min(255)];
        }
    }
}

/// ARM64 NEON radial shading row evaluator (`ShadingType 3`, 4 px/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub fn eval_radial_shading_row_neon(
    dst: &mut [u32],
    lut: &[u32; 256],
    px0_start: f32,
    py0: f32,
    cdx: f32,
    cdy: f32,
    tr0: f32,
    dr: f32,
    a_q: f32,
    extend0: bool,
    extend1: bool,
    miss_px: u32,
) {
    if dst.is_empty() || a_q.abs() <= 1e-6 {
        eval_radial_shading_row_scalar(
            dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
        );
        return;
    }
    let n = dst.len();
    let mut i = 0usize;
    let b_const = py0 * cdy + tr0 * dr;
    let c_const = py0 * py0 - tr0 * tr0;
    let four_a = 4.0 * a_q;
    let inv_2a = 0.5 / a_q;

    let init_px = [px0_start, px0_start + 1.0, px0_start + 2.0, px0_start + 3.0];
    // SAFETY: `init_px` is a local 4-element `f32` array valid for NEON load.
    let mut v_px = unsafe { vld1q_f32(init_px.as_ptr()) };
    let v_inc = vdupq_n_f32(4.0);
    let v_cdx = vdupq_n_f32(cdx);
    let v_bconst = vdupq_n_f32(b_const);
    let v_neg2 = vdupq_n_f32(-2.0);
    let v_cconst = vdupq_n_f32(c_const);
    let v_4a = vdupq_n_f32(four_a);
    let v_inv2a = vdupq_n_f32(inv_2a);
    let v_tr0 = vdupq_n_f32(tr0);
    let v_dr = vdupq_n_f32(dr);
    let v_zero = vdupq_n_f32(0.0);
    let v_one = vdupq_n_f32(1.0);
    let v_255 = vdupq_n_f32(255.0);
    let v_all = vdupq_n_u32(u32::MAX);
    let v_none = vdupq_n_u32(0);
    let ext0_m = if extend0 { v_all } else { v_none };
    let ext1_m = if extend1 { v_all } else { v_none };
    let mut idxs = [0i32; 4];
    let mut valids = [0u32; 4];

    while i + 4 <= n {
        let b_q = vmulq_f32(v_neg2, vaddq_f32(vmulq_f32(v_px, v_cdx), v_bconst));
        let c_q = vaddq_f32(vmulq_f32(v_px, v_px), v_cconst);
        let disc = vsubq_f32(vmulq_f32(b_q, b_q), vmulq_f32(v_4a, c_q));
        let disc_ok = vcgeq_f32(disc, v_zero);
        let sq = vsqrtq_f32(vmaxq_f32(disc, v_zero));
        let neg_b = vmulq_f32(b_q, vdupq_n_f32(-1.0));
        let s1 = vmulq_f32(vsubq_f32(neg_b, sq), v_inv2a);
        let s2 = vmulq_f32(vaddq_f32(neg_b, sq), v_inv2a);
        let hi = vmaxq_f32(s1, s2);
        let lo = vminq_f32(s1, s2);

        let hi_ok = vandq_u32(
            vandq_u32(
                vcgeq_f32(vaddq_f32(v_tr0, vmulq_f32(hi, v_dr)), v_zero),
                vorrq_u32(vcgeq_f32(hi, v_zero), ext0_m),
            ),
            vorrq_u32(vcleq_f32(hi, v_one), ext1_m),
        );
        let lo_ok = vandq_u32(
            vandq_u32(
                vcgeq_f32(vaddq_f32(v_tr0, vmulq_f32(lo, v_dr)), v_zero),
                vorrq_u32(vcgeq_f32(lo, v_zero), ext0_m),
            ),
            vorrq_u32(vcleq_f32(lo, v_one), ext1_m),
        );
        let any_ok = vandq_u32(disc_ok, vorrq_u32(hi_ok, lo_ok));
        let s = vbslq_f32(hi_ok, hi, lo);
        let clamped = vminq_f32(vmaxq_f32(s, v_zero), v_one);
        let q = vcvtnq_s32_f32(vmulq_f32(clamped, v_255));
        // SAFETY: `idxs` and `valids` are local 4-element arrays; clamped indices stay in `0..=255`.
        unsafe {
            vst1q_s32(idxs.as_mut_ptr(), q);
            vst1q_u32(valids.as_mut_ptr(), any_ok);
        }
        for lane in 0..4 {
            dst[i + lane] = if valids[lane] != 0 {
                lut[idxs[lane] as usize]
            } else {
                miss_px
            };
        }
        v_px = vaddq_f32(v_px, v_inc);
        i += 4;
    }
    if i < n {
        eval_radial_shading_row_scalar(
            &mut dst[i..n],
            lut,
            px0_start + i as f32,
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
    }
}

/// Evaluates a radial shading row (`ShadingType 3`) from a 256-entry RGBA8888 LUT.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_radial_shading_row(
    dst: &mut [u32],
    lut: &[u32; 256],
    px0_start: f32,
    py0: f32,
    cdx: f32,
    cdy: f32,
    tr0: f32,
    dr: f32,
    a_q: f32,
    extend0: bool,
    extend1: bool,
    miss_px: u32,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        eval_radial_shading_row_asm_avx2(
            dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
        );
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            unsafe {
                eval_radial_shading_row_asm_avx2(
                    dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
                );
            }
        } else {
            eval_radial_shading_row_scalar(
                dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        eval_radial_shading_row_neon(
            dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    eval_radial_shading_row_scalar(
        dst, lut, px0_start, py0, cdx, cdy, tr0, dr, a_q, extend0, extend1, miss_px,
    );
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

    #[test]
    fn radial_shading_asm_matches_scalar_all_lengths() {
        let mut lut = [0u32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = i as u8;
            *slot = u32::from_le_bytes([v, 255 - v, v.wrapping_mul(5).wrapping_add(11), 255]);
        }
        // (px0_start, py0, cdx, cdy, tr0, dr, a_q)
        let cases: &[(f32, f32, f32, f32, f32, f32, f32)] = &[
            // a_q > 0: growing outer circle with inner circle offset, disc < 0 outside
            (
                -30.0,
                5.0,
                12.0,
                -4.0,
                4.0,
                18.0,
                12.0 * 12.0 + 16.0 - 18.0 * 18.0 + 300.0,
            ),
            // a_q > 0: positive a_q with tr0 + s*dr < 0 regions
            (-24.0, 2.0, 10.0, 3.0, -6.0, 20.0, 25.0),
            // a_q < 0: standard expanding cone where dr > |center delta|
            (-32.0, -3.0, 6.0, 2.0, 2.0, 24.0, 40.0 - 576.0),
            // a_q < 0: smaller negative a_q with mixed hit/miss spans
            (-20.0, 8.0, -5.0, 6.0, 10.0, 15.0, 61.0 - 225.0),
            // a_q == 0.0: degenerate fallback
            (-16.0, 0.0, 5.0, 0.0, 4.0, 5.0, 0.0),
        ];
        let extends = [(false, false), (true, false), (false, true), (true, true)];
        let misses = [0u32, 0xFF1E_140A];

        for &(px0_start, py0, cdx, cdy, tr0, dr, a_q) in cases {
            for &(ext0, ext1) in &extends {
                for &miss_px in &misses {
                    for len in 0..=67 {
                        let mut dst_scalar = vec![0x1122_3344u32; len];
                        let mut dst_dispatch = vec![0xDEAD_BEEFu32; len];
                        eval_radial_shading_row_scalar(
                            &mut dst_scalar,
                            &lut,
                            px0_start,
                            py0,
                            cdx,
                            cdy,
                            tr0,
                            dr,
                            a_q,
                            ext0,
                            ext1,
                            miss_px,
                        );
                        eval_radial_shading_row(
                            &mut dst_dispatch,
                            &lut,
                            px0_start,
                            py0,
                            cdx,
                            cdy,
                            tr0,
                            dr,
                            a_q,
                            ext0,
                            ext1,
                            miss_px,
                        );
                        assert_eq!(
                            dst_dispatch, dst_scalar,
                            "radial dispatch mismatch len={len} a_q={a_q} ext=({ext0},{ext1}) miss={miss_px:#x}"
                        );
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2") {
                            let mut dst_asm = vec![0xCAFE_BABEu32; len];
                            // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
                            unsafe {
                                eval_radial_shading_row_asm_avx2(
                                    &mut dst_asm,
                                    &lut,
                                    px0_start,
                                    py0,
                                    cdx,
                                    cdy,
                                    tr0,
                                    dr,
                                    a_q,
                                    ext0,
                                    ext1,
                                    miss_px,
                                );
                            }
                            assert_eq!(
                                dst_asm, dst_scalar,
                                "radial asm_avx2 mismatch len={len} a_q={a_q} ext=({ext0},{ext1}) miss={miss_px:#x}"
                            );
                        }
                    }
                }
            }
        }
    }
}
