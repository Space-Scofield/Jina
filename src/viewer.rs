//! Step 5: Lock-free `ViewerEngine` compositor with AVX2 `RGBA8888 -> BGRA/XRGB8888`
//! blitting and core-pinned `SpscQueue` background tile prefetching.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vdupq_n_u32, vld1q_u8, vorrq_u32, vqtbl1q_u8, vreinterpretq_u32_u8, vst1q_u32,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8,
    _mm256_shuffle_epi8, _mm256_storeu_si256,
};
use core::sync::atomic::{AtomicBool, Ordering};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::PdfError;
use crate::arena::PageArena;
use crate::display_list::{COLOR_WHITE, DisplayList, ImageBlitSoA, ImageColorSpace, rgba8};
use crate::font::{DocumentFontCache, FontRegistry, GlyphAtlas, ToUnicodeCache};
use crate::inflate::{self, FilterDecodeParms, StreamFilter};
use crate::jpeg;
use crate::mmap::MmapFile;
use crate::pdf::XRefTable;
use crate::pdf::content::ContentCompiler;
use crate::pdf::object::{PdfDoc, PdfObj};
use crate::pdf::page::{PageSlot, collect_page_table};
use crate::rasterizer::{
    DecodedImage, RasterScratch, TILE_PIXELS, TILE_SIZE, TileCache, TileKey, TileView,
    cmyk_to_srgb, gray_to_srgb, render_tile_with_scratch,
};
use crate::search::{DocumentTextIndex, SearchMatch};
use crate::spsc::{self, SpscConsumer, SpscProducer};
use crate::sys::{
    RawThread, current_rss_kb, pin_current_thread_to_core, rdtsc_end, rdtsc_start, sleep_ms,
};
use crate::window::{Key, NativeWindow, WindowEvent};

const BACKDROP_BGRA: u32 = 0xFF28_2828;
const ARENA_CAPACITY: usize = 2 * 1024 * 1024;
const FONT_CACHE_CAP: usize = 64;
const TILE_CACHE_SLOTS: usize = 48;
const PREFETCH_QUEUE_CAP: usize = 32;
const ATLAS_DIM: u16 = 512;
const MAX_PAGE_IMAGE_BYTES: usize = 64 * 1024 * 1024;
const MAX_SINGLE_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_HUGE_RAW_DECODE_BYTES: usize = 200 * 1024 * 1024;
const MAX_SMASK_OUTPUT_BYTES: usize = MAX_PAGE_IMAGE_BYTES / 2;
const MAX_DL_IMAGE_DEPTH: usize = 64;
const HUD_HEIGHT: usize = 24;
const HUD_BORDER_NORMAL: u32 = 0xFF4C_4C4C;
const HUD_BORDER_ACTIVE: u32 = 0xFFE0_9038;
const HUD_BG_RGB: (u32, u32, u32) = (24, 24, 28);
const HUD_TEXT_RGB: u32 = 0xFFEC_ECEC;
const HUD_HINT_RGB: u32 = 0xFF9C_9C9C;
const HUD_ACCENT_RGB: u32 = 0xFFFF_C864;

/// Decoded RGBA8888 page image owned across tile renders.
struct OwnedImage {
    obj_num: u32,
    width: u32,
    height: u32,
    pixels: Vec<u32>,
}

fn compute_downsample_step(w: u32, h: u32, max_rgba_bytes: usize) -> u32 {
    let max_px = (max_rgba_bytes / 4).max(1);
    let mut step: u32 = 1;
    loop {
        let dw = w.div_ceil(step) as usize;
        let dh = h.div_ceil(step) as usize;
        if let Some(px) = dw.checked_mul(dh)
            && px <= max_px
        {
            return step;
        }
        step = step.saturating_add(1);
        if step >= w.max(h).max(1) {
            return step;
        }
    }
}

fn parse_color_transform_from_dict(
    doc: &PdfDoc<'_>,
    obj: PdfObj<'_>,
    backing: &[u8],
    arena: &PageArena,
) -> Option<u8> {
    let dict = obj.as_dict()?;
    let ct_raw = PdfObj::dict_get_raw(dict, backing, b"ColorTransform")?;
    let ct_res = doc.resolve_obj(ct_raw, backing, arena).ok()?;
    let v = ct_res.obj.as_int()?;
    match v {
        0 => Some(0),
        1 => Some(1),
        _ => None,
    }
}

fn parse_dct_color_transform(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
    filter_idx: usize,
) -> Option<u8> {
    let dp_raw = PdfObj::dict_get_raw(stm.dict, backing, b"DecodeParms")?;
    let dp_res = doc.resolve_obj(dp_raw, backing, arena).ok()?;
    match dp_res.obj {
        PdfObj::Dict(_) => parse_color_transform_from_dict(doc, dp_res.obj, dp_res.backing, arena),
        PdfObj::Array(arr) => {
            let elem = arr
                .get(filter_idx)
                .copied()
                .or_else(|| arr.last().copied())?;
            let er = doc.resolve_obj(elem, dp_res.backing, arena).ok()?;
            parse_color_transform_from_dict(doc, er.obj, er.backing, arena)
        }
        _ => None,
    }
}

fn parse_color_key_mask(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
) -> Option<Vec<(u32, u32)>> {
    let mask_raw = PdfObj::dict_get_raw(stm.dict, backing, b"Mask")?;
    let mask_res = doc.resolve_obj(mask_raw, backing, arena).ok()?;
    let arr = mask_res.obj.as_array()?;
    if arr.len() < 2 || arr.len() % 2 != 0 || arr.len() > 32 {
        return None;
    }
    let mut ranges = Vec::with_capacity(arr.len() / 2);
    let (pairs, _) = arr.as_chunks::<2>();
    for pair in pairs {
        let lo = doc
            .resolve_obj(pair[0], mask_res.backing, arena)
            .ok()?
            .obj
            .as_int()?;
        let hi = doc
            .resolve_obj(pair[1], mask_res.backing, arena)
            .ok()?
            .obj
            .as_int()?;
        if lo < 0 || hi < 0 {
            // Range cannot match unsigned samples if hi < 0.
            let lo_u = lo.max(0) as u32;
            let hi_u = if hi < 0 { 0 } else { hi as u32 };
            ranges.push((lo_u.max(1), hi_u));
        } else {
            ranges.push((u32::try_from(lo).ok()?, u32::try_from(hi).ok()?));
        }
    }
    Some(ranges)
}

fn parse_decode_array(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
) -> Option<Vec<(f32, f32)>> {
    let dec_raw = PdfObj::dict_get_raw(stm.dict, backing, b"Decode")?;
    let dec_res = doc.resolve_obj(dec_raw, backing, arena).ok()?;
    let arr = dec_res.obj.as_array()?;
    if arr.len() < 2 || arr.len() % 2 != 0 || arr.len() > 32 {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len() / 2);
    let (pairs, _) = arr.as_chunks::<2>();
    for pair in pairs {
        let d0 = doc
            .resolve_obj(pair[0], dec_res.backing, arena)
            .ok()?
            .obj
            .as_f64()? as f32;
        let d1 = doc
            .resolve_obj(pair[1], dec_res.backing, arena)
            .ok()?
            .obj
            .as_f64()? as f32;
        if !d0.is_finite() || !d1.is_finite() {
            return None;
        }
        out.push((d0, d1));
    }
    Some(out)
}

fn parse_matte_array(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
) -> Option<Vec<f32>> {
    let raw = PdfObj::dict_get_raw(stm.dict, backing, b"Matte")?;
    let res = doc.resolve_obj(raw, backing, arena).ok()?;
    let arr = res.obj.as_array()?;
    if arr.is_empty() || arr.len() > 16 {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for &elem in arr {
        let v = doc
            .resolve_obj(elem, res.backing, arena)
            .ok()?
            .obj
            .as_f64()? as f32;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

#[inline]
fn matches_color_key(samples: &[u32], mask: &[(u32, u32)]) -> bool {
    !mask.is_empty()
        && samples.len() >= mask.len()
        && mask
            .iter()
            .zip(samples.iter())
            .all(|(&(lo, hi), &v)| v >= lo && v <= hi)
}

fn apply_color_key_mask_to_rgba(pixels: &mut [u32], mask: &[(u32, u32)]) {
    if mask.len() == 3 {
        let (r0, r1) = mask[0];
        let (g0, g1) = mask[1];
        let (b0, b1) = mask[2];
        for px in pixels.iter_mut() {
            let [r, g, b, _a] = px.to_le_bytes();
            let ru = u32::from(r);
            let gu = u32::from(g);
            let bu = u32::from(b);
            if ru >= r0 && ru <= r1 && gu >= g0 && gu <= g1 && bu >= b0 && bu <= b1 {
                *px = rgba8(r, g, b, 0);
            }
        }
    } else if mask.len() == 1 {
        let (v0, v1) = mask[0];
        for px in pixels.iter_mut() {
            let [r, g, b, _a] = px.to_le_bytes();
            let vu = u32::from(r);
            if vu >= v0 && vu <= v1 {
                *px = rgba8(r, g, b, 0);
            }
        }
    }
}

fn default_decode_pair_for_cs(
    cs: &crate::display_list::ResolvedCs,
    comp_idx: usize,
    max_sample: f32,
) -> (f32, f32) {
    match cs {
        crate::display_list::ResolvedCs::Indexed { .. } => (0.0, max_sample),
        crate::display_list::ResolvedCs::Lab { range, .. } => match comp_idx {
            0 => (0.0, 100.0),
            1 => (range[0], range[1]),
            2 => (range[2], range[3]),
            _ => (0.0, 1.0),
        },
        _ => (0.0, 1.0),
    }
}

struct RawImageContext<'a> {
    raw: Vec<u8>,
    src_w: u32,
    src_h: u32,
    bpc: u8,
    #[allow(dead_code)]
    step: u32,
    cs: crate::display_list::ResolvedCs,
    decode_arr: Option<Vec<(f32, f32)>>,
    color_key_mask: Option<&'a [(u32, u32)]>,
}

fn decode_dl_images(
    doc: &PdfDoc<'_>,
    dl: &DisplayList,
    arena: &PageArena,
    out: &mut Vec<OwnedImage>,
) {
    out.clear();
    let mut total_bytes = 0usize;
    decode_dl_images_rec(doc, dl, arena, out, &mut total_bytes, 0);
}

fn decode_dl_images_rec(
    doc: &PdfDoc<'_>,
    dl: &DisplayList,
    arena: &PageArena,
    out: &mut Vec<OwnedImage>,
    total_bytes: &mut usize,
    depth: usize,
) {
    if depth >= MAX_DL_IMAGE_DEPTH {
        return;
    }
    decode_image_soa_into(doc, &dl.images, arena, out, total_bytes);
    for pat in &dl.patterns {
        if let crate::display_list::CompiledPattern::Tiling { cell_dl, .. } = pat {
            decode_dl_images_rec(doc, cell_dl, arena, out, total_bytes, depth + 1);
        }
    }
    for smask in &dl.soft_masks {
        decode_dl_images_rec(doc, &smask.group_dl, arena, out, total_bytes, depth + 1);
    }
}

fn decode_image_soa_into(
    doc: &PdfDoc<'_>,
    images: &ImageBlitSoA,
    arena: &PageArena,
    out: &mut Vec<OwnedImage>,
    total_bytes: &mut usize,
) {
    if images.is_empty() {
        return;
    }

    for (idx, &src_ref) in images.src_refs.iter().enumerate() {
        if src_ref.obj_num == 0
            || (src_ref.obj_num & crate::display_list::INLINE_IMAGE_OBJ_FLAG) != 0
            || src_ref.width == 0
            || src_ref.height == 0
        {
            continue;
        }
        if out.iter().any(|im| im.obj_num == src_ref.obj_num) {
            continue;
        }
        let is_mask = images.image_masks.get(idx).copied().unwrap_or(0) != 0;
        let mask_color = images.mask_colors.get(idx).copied().unwrap_or(0xFF00_0000);
        let decode_invert = images.decode_inverts.get(idx).copied().unwrap_or(0) != 0;

        let Ok(res) = doc.resolve_object_num(src_ref.obj_num, arena) else {
            continue;
        };
        let Some(stm) = res.obj.as_stream() else {
            continue;
        };
        let max_pixels_left = (MAX_PAGE_IMAGE_BYTES.saturating_sub(*total_bytes)) / 4;
        if max_pixels_left == 0 {
            break;
        }

        let smask_info = PdfObj::dict_get_raw(stm.dict, res.backing, b"SMask")
            .and_then(|sm_raw| doc.resolve_obj(sm_raw, res.backing, arena).ok())
            .and_then(|sm_res| {
                let sm_stm = sm_res.obj.as_stream()?;
                Some((sm_stm, sm_res.backing))
            });
        let smask_matte = smask_info
            .and_then(|(sm_stm, sm_backing)| parse_matte_array(doc, sm_stm, sm_backing, arena));
        // Per ISO 32000-1 §8.9.6.4 / §11.6.5.3, when `/SMask` is present on an Image XObject,
        // ignore `/Mask` (color-key masking).
        let color_key_mask = if is_mask || smask_info.is_some() {
            None
        } else {
            parse_color_key_mask(doc, stm, res.backing, arena)
        };
        let decode_arr = parse_decode_array(doc, stm, res.backing, arena);
        let resolved_cs = if is_mask {
            None
        } else {
            PdfObj::dict_get_raw(stm.dict, res.backing, b"ColorSpace").and_then(|cs_raw| {
                crate::pdf::content::parse_pdf_colorspace(doc, cs_raw, res.backing, arena, 0)
            })
        };

        // Fast path for `/DCTDecode` (single filter or outer ASCII/Flate -> DCTDecode).
        let mut pixels_opt = match try_decode_dct_image(
            doc,
            stm,
            res.backing,
            arena,
            max_pixels_left,
            decode_invert,
            resolved_cs.as_ref(),
            decode_arr.as_deref(),
            color_key_mask.as_deref(),
        ) {
            Some(Ok((w, h, pixels))) => Some((w, h, pixels)),
            _ => None,
        };

        let mut raw_ctx: Option<RawImageContext<'_>> = None;

        if pixels_opt.is_none() {
            let Some(px_count) = (src_ref.width as usize).checked_mul(src_ref.height as usize)
            else {
                continue;
            };
            let target_rgba_bytes = max_pixels_left
                .saturating_mul(4)
                .min(MAX_SINGLE_IMAGE_BYTES);
            let step = compute_downsample_step(src_ref.width, src_ref.height, target_rgba_bytes);
            let dw = src_ref.width.div_ceil(step);
            let dh = src_ref.height.div_ceil(step);
            let Some(out_px) = (dw as usize).checked_mul(dh as usize) else {
                continue;
            };
            if out_px > max_pixels_left {
                continue;
            }

            let ncomp = if is_mask {
                1usize
            } else if let Some(ref cs) = resolved_cs {
                cs.components()
            } else {
                match src_ref.color_space {
                    ImageColorSpace::DeviceGray | ImageColorSpace::Indexed => 1,
                    ImageColorSpace::DeviceRgb => 3,
                    ImageColorSpace::DeviceCmyk => 4,
                    ImageColorSpace::Unknown => 4,
                }
            };
            let row_bits = (src_ref.width as usize)
                .checked_mul(ncomp)
                .and_then(|v| v.checked_mul(usize::from(src_ref.bits_per_component)));
            let row_bytes = row_bits.map(|b| b.div_ceil(8));
            let Some(needed_raw) = row_bytes.and_then(|rb| rb.checked_mul(src_ref.height as usize))
            else {
                continue;
            };
            if needed_raw > MAX_HUGE_RAW_DECODE_BYTES {
                continue;
            }
            let max_raw = if step > 1 {
                needed_raw
            } else {
                needed_raw
                    .max(px_count.saturating_mul(4))
                    .min(MAX_HUGE_RAW_DECODE_BYTES)
            };
            let Ok(raw) = doc.decode_stream(stm, res.backing, arena, max_raw) else {
                continue;
            };

            let is_simple_device = matches!(
                src_ref.color_space,
                ImageColorSpace::DeviceGray
                    | ImageColorSpace::DeviceRgb
                    | ImageColorSpace::DeviceCmyk
                    | ImageColorSpace::Unknown
            ) && !matches!(
                resolved_cs,
                Some(
                    crate::display_list::ResolvedCs::Indexed { .. }
                        | crate::display_list::ResolvedCs::Separation { .. }
                        | crate::display_list::ResolvedCs::DeviceN { .. }
                        | crate::display_list::ResolvedCs::Lab { .. }
                )
            );
            let is_default_or_invert_decode = decode_arr.as_ref().is_none_or(|arr| {
                let all_default = arr.iter().all(|&(a, b)| a == 0.0 && b == 1.0);
                let all_invert = arr.iter().all(|&(a, b)| a == 1.0 && b == 0.0);
                all_default || all_invert
            });

            let maybe_pixels = if is_mask
                || (step == 1
                    && color_key_mask.is_none()
                    && is_simple_device
                    && is_default_or_invert_decode
                    && matches!(src_ref.bits_per_component, 1 | 8 | 16)
                    && (src_ref.bits_per_component != 1 || resolved_cs.is_none()))
            {
                convert_raw_image_to_rgba(
                    &raw,
                    src_ref.width,
                    src_ref.height,
                    src_ref.bits_per_component,
                    src_ref.color_space,
                    is_mask,
                    mask_color,
                    decode_invert,
                )
            } else {
                let fallback_cs = resolved_cs.clone().or_else(|| match src_ref.color_space {
                    ImageColorSpace::DeviceGray => Some(crate::display_list::ResolvedCs::Gray),
                    ImageColorSpace::DeviceRgb => Some(crate::display_list::ResolvedCs::Rgb),
                    ImageColorSpace::DeviceCmyk => Some(crate::display_list::ResolvedCs::Cmyk),
                    ImageColorSpace::Unknown => {
                        let bpc = usize::from(src_ref.bits_per_component);
                        let row1 = (src_ref.width as usize).saturating_mul(bpc).div_ceil(8);
                        let row3 = (src_ref.width as usize)
                            .saturating_mul(3)
                            .saturating_mul(bpc)
                            .div_ceil(8);
                        let row4 = (src_ref.width as usize)
                            .saturating_mul(4)
                            .saturating_mul(bpc)
                            .div_ceil(8);
                        let h = src_ref.height as usize;
                        if raw.len() == row1.saturating_mul(h) {
                            Some(crate::display_list::ResolvedCs::Gray)
                        } else if raw.len() == row3.saturating_mul(h) {
                            Some(crate::display_list::ResolvedCs::Rgb)
                        } else if raw.len() == row4.saturating_mul(h) {
                            Some(crate::display_list::ResolvedCs::Cmyk)
                        } else {
                            None
                        }
                    }
                    ImageColorSpace::Indexed => None,
                });
                if let Some(cs) = fallback_cs {
                    let res_px = convert_cs_image_to_rgba(
                        &raw,
                        src_ref.width,
                        src_ref.height,
                        src_ref.bits_per_component,
                        step,
                        &cs,
                        decode_arr.as_deref(),
                        color_key_mask.as_deref(),
                    );
                    if res_px.is_some()
                        && let Some(ref matte) = smask_matte
                        && matte.len() == cs.components()
                    {
                        raw_ctx = Some(RawImageContext {
                            raw,
                            src_w: src_ref.width,
                            src_h: src_ref.height,
                            bpc: src_ref.bits_per_component,
                            step,
                            cs,
                            decode_arr,
                            color_key_mask: color_key_mask.as_deref(),
                        });
                    } else {
                        drop(raw);
                    }
                    res_px
                } else {
                    drop(raw);
                    None
                }
            };
            pixels_opt = maybe_pixels.map(|p| (dw, dh, p));
        }

        let Some((mut img_w, mut img_h, mut pixels)) = pixels_opt else {
            continue;
        };

        // Apply optional `/SMask` soft-mask alpha image if present.
        if let Some((sm_stm, sm_backing)) = smask_info {
            let max_smask_out =
                MAX_SMASK_OUTPUT_BYTES.min(MAX_PAGE_IMAGE_BYTES.saturating_sub(*total_bytes));
            apply_image_smask(
                doc,
                sm_stm,
                sm_backing,
                arena,
                &mut img_w,
                &mut img_h,
                &mut pixels,
                smask_matte.as_deref(),
                raw_ctx.as_ref(),
                max_smask_out,
            );
        }

        let bytes = pixels.len().saturating_mul(4);
        if total_bytes.saturating_add(bytes) <= MAX_PAGE_IMAGE_BYTES {
            *total_bytes += bytes;
            out.push(OwnedImage {
                obj_num: src_ref.obj_num,
                width: img_w,
                height: img_h,
                pixels,
            });
        }
    }
}

fn unpack_sample_at(raw: &[u8], row_bytes: usize, y: usize, x: usize, bpc: u8) -> Option<u32> {
    let row = raw.get(y.checked_mul(row_bytes)?..(y + 1).checked_mul(row_bytes)?)?;
    match bpc {
        1 => Some(u32::from((*row.get(x >> 3)? >> (7 - (x & 7))) & 1)),
        2 => Some(u32::from((*row.get(x >> 2)? >> (6 - (x & 3) * 2)) & 3)),
        4 => Some(u32::from((*row.get(x >> 1)? >> (4 - (x & 1) * 4)) & 15)),
        8 => Some(u32::from(*row.get(x)?)),
        16 => {
            let off = x.checked_mul(2)?;
            let hi = *row.get(off)?;
            let lo = *row.get(off + 1)?;
            Some(u32::from(u16::from_be_bytes([hi, lo])))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_cs_image_to_rgba(
    raw: &[u8],
    width: u32,
    height: u32,
    bpc: u8,
    #[allow(dead_code)] step: u32,
    cs: &crate::display_list::ResolvedCs,
    decode_arr: Option<&[(f32, f32)]>,
    color_key_mask: Option<&[(u32, u32)]>,
) -> Option<Vec<u32>> {
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) || width == 0 || height == 0 {
        return None;
    }
    let ncomp = cs.components();
    if ncomp == 0 || ncomp > 16 {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let step_u = step.max(1) as usize;
    let dw = width.div_ceil(step.max(1)) as usize;
    let dh = height.div_ceil(step.max(1)) as usize;
    let out_px = dw.checked_mul(dh)?;
    let row_bytes = w
        .checked_mul(ncomp)?
        .checked_mul(usize::from(bpc))?
        .div_ceil(8);
    if raw.len() < row_bytes.checked_mul(h)? {
        return None;
    }
    let max_sample = ((1u32 << bpc) - 1) as f32;
    let inv_max = if max_sample > 0.0 {
        1.0 / max_sample
    } else {
        0.0
    };
    let mut dec_pairs = [(0.0f32, 1.0f32); 16];
    for (k, pair) in dec_pairs.iter_mut().enumerate().take(ncomp) {
        *pair = decode_arr
            .and_then(|arr| arr.get(k).copied())
            .unwrap_or_else(|| default_decode_pair_for_cs(cs, k, max_sample));
    }

    let mut out = vec![0u32; out_px];
    let mut raw_samples = [0u32; 16];
    let mut mapped = [0.0f32; 16];
    if step_u == 1 {
        for dy in 0..dh {
            let dst_row = &mut out[dy * dw..(dy + 1) * dw];
            for (dx, dst) in dst_row.iter_mut().enumerate() {
                let base_idx = dx * ncomp;
                for k in 0..ncomp {
                    let s = unpack_sample_at(raw, row_bytes, dy, base_idx + k, bpc)?;
                    raw_samples[k] = s;
                    let (d0, d1) = dec_pairs[k];
                    mapped[k] = d0 + (d1 - d0) * (s as f32) * inv_max;
                }
                let masked = color_key_mask
                    .is_some_and(|mask| matches_color_key(&raw_samples[..ncomp], mask));
                let alpha = if masked { 0 } else { 255 };
                *dst = match cs.eval_to_rgb(&mapped[..ncomp]) {
                    Some([r, g, b]) => rgba8(r, g, b, alpha),
                    None => 0,
                };
            }
        }
    } else {
        for dy in 0..dh {
            let sy0 = dy * step_u;
            let sy1 = (sy0 + step_u).min(h);
            let dst_row = &mut out[dy * dw..(dy + 1) * dw];
            for (dx, dst) in dst_row.iter_mut().enumerate() {
                let sx0 = dx * step_u;
                let sx1 = (sx0 + step_u).min(w);
                let mut r_sum = 0u64;
                let mut g_sum = 0u64;
                let mut b_sum = 0u64;
                let mut a_sum = 0u64;
                let mut count = 0u64;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let base_idx = sx * ncomp;
                        for k in 0..ncomp {
                            let s = unpack_sample_at(raw, row_bytes, sy, base_idx + k, bpc)?;
                            raw_samples[k] = s;
                            let (d0, d1) = dec_pairs[k];
                            mapped[k] = d0 + (d1 - d0) * (s as f32) * inv_max;
                        }
                        let masked = color_key_mask
                            .is_some_and(|mask| matches_color_key(&raw_samples[..ncomp], mask));
                        if !masked && let Some([r, g, b]) = cs.eval_to_rgb(&mapped[..ncomp]) {
                            r_sum += u64::from(r);
                            g_sum += u64::from(g);
                            b_sum += u64::from(b);
                            a_sum += 255;
                        }
                        count += 1;
                    }
                }
                if count == 0 || a_sum == 0 {
                    *dst = 0;
                } else {
                    let opaque_count = a_sum / 255;
                    let r = ((r_sum + opaque_count / 2) / opaque_count) as u8;
                    let g = ((g_sum + opaque_count / 2) / opaque_count) as u8;
                    let b = ((b_sum + opaque_count / 2) / opaque_count) as u8;
                    let a = ((a_sum + count / 2) / count) as u8;
                    *dst = rgba8(r, g, b, a);
                }
            }
        }
    }
    Some(out)
}

fn decode_smask_to_alpha_u8(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
    sw: u32,
    sh: u32,
    max_smask_bytes: usize,
) -> Option<Vec<u8>> {
    let s_px = (sw as usize).checked_mul(sh as usize)?;
    if s_px == 0 || s_px > max_smask_bytes {
        return None;
    }
    let decode_pair =
        parse_decode_array(doc, stm, backing, arena).and_then(|arr| arr.first().copied());
    let (d0, d1) = decode_pair.unwrap_or((0.0, 1.0));

    // Try DCT/JPEG decoding first (e.g. `mascara_jpeg_fina.pdf`).
    if let Some(Ok((jw, jh, jpixels))) =
        try_decode_dct_image(doc, stm, backing, arena, s_px, false, None, None, None)
        && jw == sw
        && jh == sh
        && jpixels.len() == s_px
    {
        let mut alpha = vec![0u8; s_px];
        let inv_255 = 1.0f32 / 255.0;
        for (dst, &px) in alpha.iter_mut().zip(jpixels.iter()) {
            let s = px.to_le_bytes()[0];
            let m_f = (d0 + (d1 - d0) * (f32::from(s) * inv_255)).clamp(0.0, 1.0);
            *dst = (m_f * 255.0 + 0.5) as u8;
        }
        return Some(alpha);
    }

    let bpc = PdfObj::dict_get_raw(stm.dict, backing, b"BitsPerComponent")
        .and_then(|o| doc.resolve_obj(o, backing, arena).ok())
        .and_then(|r| r.obj.as_int())
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or(8);
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let row_bytes = (sw as usize).checked_mul(usize::from(bpc))?.div_ceil(8);
    let max_bytes = row_bytes.checked_mul(sh as usize)?.min(max_smask_bytes);
    let Ok(raw) = doc.decode_stream(stm, backing, arena, max_bytes) else {
        return None;
    };
    if raw.len() < row_bytes.checked_mul(sh as usize)? {
        return None;
    }
    let max_sample = ((1u32 << bpc) - 1) as f32;
    let inv_max = if max_sample > 0.0 {
        1.0 / max_sample
    } else {
        0.0
    };
    let mut alpha = vec![0u8; s_px];
    for y in 0..sh as usize {
        let row_out = &mut alpha[y * sw as usize..(y + 1) * sw as usize];
        for (x, dst) in row_out.iter_mut().enumerate() {
            let sample = unpack_sample_at(&raw, row_bytes, y, x, bpc)? as f32;
            let m_f = (d0 + (d1 - d0) * sample * inv_max).clamp(0.0, 1.0);
            *dst = (m_f * 255.0 + 0.5) as u8;
        }
    }
    Some(alpha)
}

fn unmatte_rgba_pixel(r: u8, g: u8, b: u8, m: u8, matte: &[f32]) -> (u8, u8, u8) {
    if m == 0 {
        return (0, 0, 0);
    }
    if m == 255 {
        return (r, g, b);
    }
    let (mr, mg, mb) = match matte.len() {
        1 => (matte[0], matte[0], matte[0]),
        3 => (matte[0], matte[1], matte[2]),
        _ => return (r, g, b),
    };
    let a = f32::from(m) / 255.0;
    let inv_255 = 1.0 / 255.0;
    let ur = ((mr + (f32::from(r) * inv_255 - mr) / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let ug = ((mg + (f32::from(g) * inv_255 - mg) / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let ub = ((mb + (f32::from(b) * inv_255 - mb) / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    (ur, ug, ub)
}

#[allow(clippy::too_many_arguments)]
fn apply_image_smask(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
    dst_w: &mut u32,
    dst_h: &mut u32,
    pixels: &mut Vec<u32>,
    matte: Option<&[f32]>,
    raw_ctx: Option<&RawImageContext<'_>>,
    max_output_bytes: usize,
) {
    let Some(sw) = PdfObj::dict_get_raw(stm.dict, backing, b"Width")
        .and_then(|o| doc.resolve_obj(o, backing, arena).ok())
        .and_then(|r| r.obj.as_int())
        .and_then(|v| u32::try_from(v).ok())
    else {
        return;
    };
    let Some(sh) = PdfObj::dict_get_raw(stm.dict, backing, b"Height")
        .and_then(|o| doc.resolve_obj(o, backing, arena).ok())
        .and_then(|r| r.obj.as_int())
        .and_then(|v| u32::try_from(v).ok())
    else {
        return;
    };
    if sw == 0 || sh == 0 || *dst_w == 0 || *dst_h == 0 {
        return;
    }
    let Some(smask_alpha) =
        decode_smask_to_alpha_u8(doc, stm, backing, arena, sw, sh, MAX_PAGE_IMAGE_BYTES / 2)
    else {
        return;
    };

    // Upsample base image when SMask has higher resolution (e.g. `mascara_jpeg_fina.pdf`).
    let mut out_w = *dst_w;
    let mut out_h = *dst_h;
    if sw > out_w || sh > out_h {
        let mut target_w = out_w.max(sw);
        let mut target_h = out_h.max(sh);
        let max_px = (max_output_bytes / 4).max(1);
        if (target_w as usize).saturating_mul(target_h as usize) > max_px {
            let scale = (max_px as f64 / ((target_w as f64) * (target_h as f64)))
                .sqrt()
                .min(1.0);
            target_w = ((target_w as f64 * scale).floor() as u32).max(1);
            target_h = ((target_h as f64 * scale).floor() as u32).max(1);
        }
        let ow = target_w as usize;
        let oh = target_h as usize;
        let old_w = *dst_w as usize;
        let old_h = *dst_h as usize;
        if let Some(new_len) = ow.checked_mul(oh) {
            let mut resized = vec![0u32; new_len];
            for y in 0..oh {
                let sy = (y * old_h) / oh;
                for x in 0..ow {
                    let sx = (x * old_w) / ow;
                    resized[y * ow + x] = pixels[sy * old_w + sx];
                }
            }
            *pixels = resized;
            *dst_w = target_w;
            *dst_h = target_h;
            out_w = target_w;
            out_h = target_h;
        }
    }

    let dw = out_w as usize;
    let dh = out_h as usize;
    let sw_u = sw as usize;
    let sh_u = sh as usize;

    // Preferred path (ISO 32000-1 §11.6.5.3): un-matte in original color space before CS eval.
    if let (Some(matte), Some(ctx)) = (matte, raw_ctx)
        && matte.len() == ctx.cs.components()
        && matches!(ctx.bpc, 1 | 2 | 4 | 8 | 16)
    {
        let ncomp = ctx.cs.components();
        let src_w = ctx.src_w as usize;
        let src_h = ctx.src_h as usize;
        let row_bytes = src_w
            .saturating_mul(ncomp)
            .saturating_mul(usize::from(ctx.bpc))
            .div_ceil(8);
        if ncomp <= 16 && ctx.raw.len() >= row_bytes.saturating_mul(src_h) {
            let max_sample = ((1u32 << ctx.bpc) - 1) as f32;
            let inv_max = if max_sample > 0.0 {
                1.0 / max_sample
            } else {
                0.0
            };
            let mut dec_pairs = [(0.0f32, 1.0f32); 16];
            for (k, pair) in dec_pairs.iter_mut().enumerate().take(ncomp) {
                *pair = ctx
                    .decode_arr
                    .as_deref()
                    .and_then(|arr| arr.get(k).copied())
                    .unwrap_or_else(|| default_decode_pair_for_cs(&ctx.cs, k, max_sample));
            }
            let mut raw_samples = [0u32; 16];
            let mut unmatted = [0.0f32; 16];
            for y in 0..dh {
                let sy_mask = (y * sh_u) / dh;
                let sy_img = ((y * src_h) / dh).min(src_h - 1);
                for x in 0..dw {
                    let sx_mask = (x * sw_u) / dw;
                    let sx_img = ((x * src_w) / dw).min(src_w - 1);
                    let m = smask_alpha[sy_mask * sw_u + sx_mask];
                    let idx = y * dw + x;
                    let base_a = pixels[idx].to_le_bytes()[3];
                    if m == 0 || base_a == 0 {
                        pixels[idx] = 0;
                        continue;
                    }
                    let a = f32::from(m) / 255.0;
                    let base_idx = sx_img * ncomp;
                    let mut ok = true;
                    for k in 0..ncomp {
                        let Some(s) =
                            unpack_sample_at(&ctx.raw, row_bytes, sy_img, base_idx + k, ctx.bpc)
                        else {
                            ok = false;
                            break;
                        };
                        raw_samples[k] = s;
                        let (d0, d1) = dec_pairs[k];
                        let c_prime = d0 + (d1 - d0) * (s as f32) * inv_max;
                        let d_lo = d0.min(d1);
                        let d_hi = d0.max(d1);
                        unmatted[k] = (matte[k] + (c_prime - matte[k]) / a).clamp(d_lo, d_hi);
                    }
                    if !ok {
                        continue;
                    }
                    if ctx
                        .color_key_mask
                        .is_some_and(|mask| matches_color_key(&raw_samples[..ncomp], mask))
                    {
                        pixels[idx] = 0;
                        continue;
                    }
                    let na = ((((u32::from(base_a) * u32::from(m)) + 128) * 257) >> 16) as u8;
                    pixels[idx] = match ctx.cs.eval_to_rgb(&unmatted[..ncomp]) {
                        Some([r, g, b]) => rgba8(r, g, b, na),
                        None => 0,
                    };
                }
            }
            return;
        }
    }

    // Standard SMask multiply (+ optional RGB un-matting fallback).
    for y in 0..dh {
        let sy = (y * sh_u) / dh;
        for x in 0..dw {
            let sx = (x * sw_u) / dw;
            let m = smask_alpha[sy * sw_u + sx];
            let idx = y * dw + x;
            let [r, g, b, a] = pixels[idx].to_le_bytes();
            let (nr, ng, nb) = if let Some(matte) = matte {
                unmatte_rgba_pixel(r, g, b, m, matte)
            } else {
                (r, g, b)
            };
            let na = ((((u32::from(a) * u32::from(m)) + 128) * 257) >> 16) as u8;
            pixels[idx] = rgba8(nr, ng, nb, na);
        }
    }
}

type DecodedRgbaImage = (u32, u32, Vec<u32>);

#[allow(clippy::too_many_arguments)]
fn try_decode_dct_image(
    doc: &PdfDoc<'_>,
    stm: crate::pdf::object::PdfStream<'_>,
    backing: &[u8],
    arena: &PageArena,
    max_pixels: usize,
    decode_invert: bool,
    resolved_cs: Option<&crate::display_list::ResolvedCs>,
    decode_arr: Option<&[(f32, f32)]>,
    color_key_mask: Option<&[(u32, u32)]>,
) -> Option<Result<DecodedRgbaImage, PdfError>> {
    let filter_raw = PdfObj::dict_get_raw(stm.dict, backing, b"Filter")?;
    let filter_res = doc.resolve_obj(filter_raw, backing, arena).ok()?;
    let (ct, jpeg_bytes): (Option<u8>, std::borrow::Cow<'_, [u8]>) = match filter_res.obj {
        PdfObj::Name(sp) => {
            let name = sp.as_bytes(filter_res.backing)?;
            if name != b"DCTDecode" && name != b"DCT" {
                return None;
            }
            let raw = doc.raw_stream_bytes(stm, backing).ok()?;
            let ct = parse_dct_color_transform(doc, stm, backing, arena, 0);
            (ct, raw)
        }
        PdfObj::Array(arr) if !arr.is_empty() => {
            let last_idx = arr.len() - 1;
            let last_res = doc
                .resolve_obj(arr[last_idx], filter_res.backing, arena)
                .ok()?;
            let last_name = last_res.obj.as_name(last_res.backing)?;
            if last_name != b"DCTDecode" && last_name != b"DCT" {
                return None;
            }
            let ct = parse_dct_color_transform(doc, stm, backing, arena, last_idx);
            let raw = doc.raw_stream_bytes(stm, backing).ok()?;
            if arr.len() == 1 {
                (ct, raw)
            } else {
                let mut chain = Vec::with_capacity(last_idx);
                for &elem in &arr[..last_idx] {
                    let er = doc.resolve_obj(elem, filter_res.backing, arena).ok()?;
                    let name = er.obj.as_name(er.backing)?;
                    let filter = match name {
                        b"FlateDecode" | b"Fl" => StreamFilter::FlateDecode,
                        b"LZWDecode" | b"LZW" => StreamFilter::LzwDecode,
                        b"ASCIIHexDecode" | b"AHx" => StreamFilter::AsciiHexDecode,
                        b"ASCII85Decode" | b"A85" => StreamFilter::Ascii85Decode,
                        b"RunLengthDecode" | b"RL" => StreamFilter::RunLengthDecode,
                        _ => return None,
                    };
                    chain.push((filter, FilterDecodeParms::None));
                }
                let max_jpeg_bytes = 64 * 1024 * 1024;
                let outer = match inflate::decode_filter_chain(&chain, &raw, max_jpeg_bytes) {
                    Ok(b) => b,
                    Err(err) => return Some(Err(err)),
                };
                (ct, std::borrow::Cow::Owned(outer))
            }
        }
        _ => return None,
    };

    let decoded = match jpeg::decode_jpeg_downsampled(
        &jpeg_bytes,
        max_pixels.min(MAX_SINGLE_IMAGE_BYTES / 4),
        ct,
    ) {
        Ok(d) => d,
        Err(err) => return Some(Err(err)),
    };

    let is_nontrivial_cs = matches!(
        resolved_cs,
        Some(
            crate::display_list::ResolvedCs::Separation { .. }
                | crate::display_list::ResolvedCs::DeviceN { .. }
                | crate::display_list::ResolvedCs::Indexed { .. }
                | crate::display_list::ResolvedCs::Lab { .. }
        )
    );
    let is_custom_decode = decode_arr.is_some_and(|arr| {
        let all_default = arr.iter().all(|&(a, b)| a == 0.0 && b == 1.0);
        let all_invert = arr.iter().all(|&(a, b)| a == 1.0 && b == 0.0);
        !all_default && !all_invert
    });

    if let Some(cs) = resolved_cs
        && (is_nontrivial_cs || is_custom_decode)
        && usize::from(decoded.components) == cs.components()
    {
        let rgba = convert_cs_image_to_rgba(
            &decoded.data,
            decoded.width,
            decoded.height,
            8,
            1,
            cs,
            decode_arr,
            color_key_mask,
        )?;
        return Some(Ok((decoded.width, decoded.height, rgba)));
    }

    let px_count = (decoded.width as usize).checked_mul(decoded.height as usize)?;
    let mut out = vec![0u32; px_count];
    match decoded.components {
        1 => {
            if decoded.data.len() < px_count {
                return Some(Err(PdfError::FilterError("invalid jpeg decoded buffer")));
            }
            if decode_invert {
                let inv: Vec<u8> = decoded.data[..px_count].iter().map(|&v| 255 - v).collect();
                gray_to_srgb(&inv, &mut out);
            } else {
                gray_to_srgb(&decoded.data[..px_count], &mut out);
            }
        }
        3 => {
            let needed = px_count.checked_mul(3)?;
            if decoded.data.len() < needed {
                return Some(Err(PdfError::FilterError("invalid jpeg decoded buffer")));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 3;
                let (r, g, b) = if decode_invert {
                    (
                        255 - decoded.data[off],
                        255 - decoded.data[off + 1],
                        255 - decoded.data[off + 2],
                    )
                } else {
                    (
                        decoded.data[off],
                        decoded.data[off + 1],
                        decoded.data[off + 2],
                    )
                };
                *dst = rgba8(r, g, b, 255);
            }
        }
        4 => {
            let needed = px_count.checked_mul(4)?;
            if decoded.data.len() < needed {
                return Some(Err(PdfError::FilterError("invalid jpeg decoded buffer")));
            }
            if decode_invert {
                let inv: Vec<u8> = decoded.data[..needed].iter().map(|&v| 255 - v).collect();
                cmyk_to_srgb(&inv, &mut out);
            } else {
                cmyk_to_srgb(&decoded.data[..needed], &mut out);
            }
        }
        _ => return Some(Err(PdfError::FilterError("invalid jpeg decoded buffer"))),
    }
    if let Some(mask) = color_key_mask {
        apply_color_key_mask_to_rgba(&mut out, mask);
    }
    Some(Ok((decoded.width, decoded.height, out)))
}

#[allow(clippy::too_many_arguments)]
fn convert_raw_image_to_rgba(
    raw: &[u8],
    width: u32,
    height: u32,
    bpc: u8,
    cs: ImageColorSpace,
    is_mask: bool,
    mask_color: u32,
    decode_invert: bool,
) -> Option<Vec<u32>> {
    let w = width as usize;
    let h = height as usize;
    let px_count = w.checked_mul(h)?;

    if bpc == 1 {
        let row_bytes = w.div_ceil(8);
        if raw.len() < row_bytes.checked_mul(h)? {
            return None;
        }
        let mut out = vec![0u32; px_count];
        for y in 0..h {
            let src_row = &raw[y * row_bytes..(y + 1) * row_bytes];
            let dst_row = &mut out[y * w..(y + 1) * w];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let raw_bit = (src_row[x >> 3] >> (7 - (x & 7))) & 1;
                if is_mask {
                    // ISO 32000-1 §8.9.6.2: default `/Decode [0 1]` paints sample `0` with `mask_color`.
                    let paint = if decode_invert {
                        raw_bit == 1
                    } else {
                        raw_bit == 0
                    };
                    *dst = if paint { mask_color } else { 0 };
                } else {
                    let bit = if decode_invert { raw_bit ^ 1 } else { raw_bit };
                    let v = if bit == 0 { 0u8 } else { 255u8 };
                    *dst = rgba8(v, v, v, 255);
                }
            }
        }
        return Some(out);
    }

    if bpc == 16 {
        let resolved_cs = match cs {
            ImageColorSpace::Unknown => {
                if raw.len() == px_count.checked_mul(2)? {
                    ImageColorSpace::DeviceGray
                } else if raw.len() == px_count.checked_mul(6)? {
                    ImageColorSpace::DeviceRgb
                } else if raw.len() == px_count.checked_mul(8)? {
                    ImageColorSpace::DeviceCmyk
                } else {
                    return None;
                }
            }
            other => other,
        };
        let mut out = vec![0u32; px_count];
        let map16 = |hi: u8, lo: u8| -> u8 {
            let v = u16::from_be_bytes([hi, lo]);
            let v = if decode_invert { u16::MAX - v } else { v };
            (v >> 8) as u8
        };
        match resolved_cs {
            ImageColorSpace::DeviceGray | ImageColorSpace::Indexed => {
                let needed = px_count.checked_mul(2)?;
                if raw.len() < needed {
                    return None;
                }
                let mut gbuf = vec![0u8; px_count];
                let (chunks, _) = raw[..needed].as_chunks::<2>();
                for (dst, ch) in gbuf.iter_mut().zip(chunks) {
                    *dst = map16(ch[0], ch[1]);
                }
                gray_to_srgb(&gbuf, &mut out);
            }
            ImageColorSpace::DeviceRgb => {
                let needed = px_count.checked_mul(6)?;
                if raw.len() < needed {
                    return None;
                }
                let (chunks, _) = raw[..needed].as_chunks::<6>();
                for (dst, ch) in out.iter_mut().zip(chunks) {
                    *dst = rgba8(
                        map16(ch[0], ch[1]),
                        map16(ch[2], ch[3]),
                        map16(ch[4], ch[5]),
                        255,
                    );
                }
            }
            ImageColorSpace::DeviceCmyk => {
                let needed = px_count.checked_mul(8)?;
                if raw.len() < needed {
                    return None;
                }
                let mut cbuf = vec![0u8; px_count.checked_mul(4)?];
                let (dst_chunks, _) = cbuf.as_chunks_mut::<4>();
                let (src_chunks, _) = raw[..needed].as_chunks::<8>();
                for (dst4, ch) in dst_chunks.iter_mut().zip(src_chunks) {
                    dst4[0] = map16(ch[0], ch[1]);
                    dst4[1] = map16(ch[2], ch[3]);
                    dst4[2] = map16(ch[4], ch[5]);
                    dst4[3] = map16(ch[6], ch[7]);
                }
                cmyk_to_srgb(&cbuf, &mut out);
            }
            ImageColorSpace::Unknown => return None,
        }
        return Some(out);
    }

    if bpc != 8 {
        return None;
    }

    let inverted;
    let data: &[u8] = if decode_invert {
        inverted = raw.iter().map(|&b| 255 - b).collect::<Vec<u8>>();
        &inverted
    } else {
        raw
    };

    let resolved_cs = match cs {
        ImageColorSpace::Unknown => {
            if data.len() == px_count {
                ImageColorSpace::DeviceGray
            } else if data.len() == px_count.checked_mul(3)? {
                ImageColorSpace::DeviceRgb
            } else if data.len() == px_count.checked_mul(4)? {
                ImageColorSpace::DeviceCmyk
            } else {
                return None;
            }
        }
        other => other,
    };

    let mut out = vec![0u32; px_count];
    match resolved_cs {
        ImageColorSpace::DeviceGray | ImageColorSpace::Indexed => {
            if data.len() < px_count {
                return None;
            }
            gray_to_srgb(&data[..px_count], &mut out);
        }
        ImageColorSpace::DeviceRgb => {
            let needed = px_count.checked_mul(3)?;
            if data.len() < needed {
                return None;
            }
            let (chunks, _) = data[..needed].as_chunks::<3>();
            for (dst, rgb) in out.iter_mut().zip(chunks) {
                *dst = rgba8(rgb[0], rgb[1], rgb[2], 255);
            }
        }
        ImageColorSpace::DeviceCmyk => {
            let needed = px_count.checked_mul(4)?;
            if data.len() < needed {
                return None;
            }
            cmyk_to_srgb(&data[..needed], &mut out);
        }
        ImageColorSpace::Unknown => return None,
    }
    Some(out)
}

fn image_views(owned: &[OwnedImage]) -> Vec<DecodedImage<'_>> {
    owned
        .iter()
        .map(|im| DecodedImage {
            obj_num: im.obj_num,
            width: im.width,
            height: im.height,
            pixels: &im.pixels,
        })
        .collect()
}

/// Built-in 5x7 ASCII bitmap font for printable characters `0x20..=0x7E` (665 bytes).
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06], // '.'
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00], // ':'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // '~'
];

struct HudBuf {
    buf: [u8; 160],
    len: usize,
}

impl HudBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; 160],
            len: 0,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        let avail = self.buf.len() - self.len;
        let take = avail.min(bytes.len());
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
    }

    fn push_str(&mut self, s: &str) {
        self.push_bytes(s.as_bytes());
    }

    fn push_u32(&mut self, mut v: u32) {
        let mut tmp = [0u8; 10];
        let mut i = tmp.len();
        if v == 0 {
            self.push_bytes(b"0");
            return;
        }
        while v > 0 {
            i -= 1;
            tmp[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        self.push_bytes(&tmp[i..]);
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn draw_text_2x(
    fb: &mut [u32],
    w: usize,
    h: usize,
    mut x: usize,
    y: usize,
    text: &[u8],
    color: u32,
) {
    for &b in text {
        if x + 10 > w {
            break;
        }
        let idx = if (0x20..=0x7E).contains(&b) {
            (b - 0x20) as usize
        } else {
            (b'?' - 0x20) as usize
        };
        let glyph = &FONT_5X7[idx];
        for (row, &bits) in glyph.iter().enumerate() {
            let py0 = y + row * 2;
            if py0 + 2 > h {
                break;
            }
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = x + col * 2;
                    let r0 = py0 * w + px;
                    let r1 = (py0 + 1) * w + px;
                    fb[r0] = color;
                    fb[r0 + 1] = color;
                    fb[r1] = color;
                    fb[r1 + 1] = color;
                }
            }
        }
        x += 12;
    }
}

// ---------------------------------------------------------------------------
// 1. AVX2 + Scalar RGBA8888 -> BGRA/XRGB8888 Swizzle Blitter
// ---------------------------------------------------------------------------

/// Scalar RGBA8888 -> BGRA/XRGB8888 pixel swizzler (`[r, g, b, a]` -> `[b, g, r, 0xFF]`).
#[inline]
pub fn blit_rgba_to_bgra_scalar(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        let [r, g, b, _a] = s.to_le_bytes();
        *d = u32::from_le_bytes([b, g, r, 0xFF]);
    }
}

/// AVX2 RGBA8888 -> BGRA/XRGB8888 pixel swizzler processing 32 pixels per unrolled iteration.
///
/// # Safety
///
/// Caller must ensure the executing CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn blit_rgba_to_bgra_avx2(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    // SAFETY: Caller guarantees the CPU supports AVX2. All pointer arithmetic below stays
    // strictly within `0..n <= dst.len().min(src.len())` with unaligned 256-bit loads/stores:
    // the 4x unrolled loop only executes when `i + 32 <= n` (accessing `[i..i + 32]`), and
    // the 8-pixel loop only executes when `i + 8 <= n` (accessing `[i..i + 8]`). Rust
    // aliasing rules ensure `dst` and `src` do not overlap.
    unsafe {
        let shuffle_mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8,
            11, 14, 13, 12, 15,
        );
        let alpha_ff = _mm256_set1_epi32(0xFF00_0000u32 as i32);
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        while i + 32 <= n {
            let v0 = _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src_ptr.add(i + 8).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(src_ptr.add(i + 16).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(src_ptr.add(i + 24).cast::<__m256i>());

            let b0 = _mm256_or_si256(_mm256_shuffle_epi8(v0, shuffle_mask), alpha_ff);
            let b1 = _mm256_or_si256(_mm256_shuffle_epi8(v1, shuffle_mask), alpha_ff);
            let b2 = _mm256_or_si256(_mm256_shuffle_epi8(v2, shuffle_mask), alpha_ff);
            let b3 = _mm256_or_si256(_mm256_shuffle_epi8(v3, shuffle_mask), alpha_ff);

            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), b0);
            _mm256_storeu_si256(dst_ptr.add(i + 8).cast::<__m256i>(), b1);
            _mm256_storeu_si256(dst_ptr.add(i + 16).cast::<__m256i>(), b2);
            _mm256_storeu_si256(dst_ptr.add(i + 24).cast::<__m256i>(), b3);
            i += 32;
        }

        while i + 8 <= n {
            let v = _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>());
            let bgra = _mm256_or_si256(_mm256_shuffle_epi8(v, shuffle_mask), alpha_ff);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), bgra);
            i += 8;
        }
    }

    if i < n {
        blit_rgba_to_bgra_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// ARM64 NEON RGBA8888 -> BGRA/XRGB8888 pixel swizzler processing 16 pixels per unrolled iter.
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn blit_rgba_to_bgra_neon(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    const SHUF: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    // SAFETY: `SHUF` is a static 16-byte array valid for NEON load.
    let shuf = unsafe { vld1q_u8(SHUF.as_ptr()) };
    let alpha_ff = vdupq_n_u32(0xFF00_0000);
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let src_ptr = src.as_ptr().cast::<u8>();

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= dst.len().min(src.len())`, so 64 bytes at `src_ptr`/`dst_ptr`
        // offset `i * 4` are in bounds and non-aliasing.
        unsafe {
            let v0 = vld1q_u8(src_ptr.add(i * 4));
            let v1 = vld1q_u8(src_ptr.add((i + 4) * 4));
            let v2 = vld1q_u8(src_ptr.add((i + 8) * 4));
            let v3 = vld1q_u8(src_ptr.add((i + 12) * 4));

            let b0 = vorrq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v0, shuf)), alpha_ff);
            let b1 = vorrq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v1, shuf)), alpha_ff);
            let b2 = vorrq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v2, shuf)), alpha_ff);
            let b3 = vorrq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v3, shuf)), alpha_ff);

            vst1q_u32(dst_ptr.add(i * 4).cast::<u32>(), b0);
            vst1q_u32(dst_ptr.add((i + 4) * 4).cast::<u32>(), b1);
            vst1q_u32(dst_ptr.add((i + 8) * 4).cast::<u32>(), b2);
            vst1q_u32(dst_ptr.add((i + 12) * 4).cast::<u32>(), b3);
        }
        i += 16;
    }

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, so 16 bytes at `src_ptr`/`dst_ptr` offset `i * 4` are valid.
        unsafe {
            let v = vld1q_u8(src_ptr.add(i * 4));
            let bgra = vorrq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v, shuf)), alpha_ff);
            vst1q_u32(dst_ptr.add(i * 4).cast::<u32>(), bgra);
        }
        i += 4;
    }

    if i < n {
        blit_rgba_to_bgra_scalar(&mut dst[i..n], &src[i..n]);
    }
}

/// Converts `src` (`RGBA8888`) into `dst` (`BGRA/XRGB8888`), dispatching to AVX2 (`x86_64`)
/// or NEON (`aarch64`).
#[inline]
pub fn blit_rgba_to_bgra(dst: &mut [u32], src: &[u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `avx2` is enabled at compile time via `target_feature`.
        unsafe {
            blit_rgba_to_bgra_avx2(dst, src);
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support on this CPU.
            unsafe {
                blit_rgba_to_bgra_avx2(dst, src);
            }
            return;
        }
        blit_rgba_to_bgra_scalar(dst, src);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        blit_rgba_to_bgra_neon(dst, src);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    blit_rgba_to_bgra_scalar(dst, src);
}

// ---------------------------------------------------------------------------
// 2. Lock-Free Prefetch Worker (SpscQueue + Arc<SharedPdf> + AtomicBool)
// ---------------------------------------------------------------------------

struct SharedPdf {
    file: MmapFile,
    xref: XRefTable,
}

#[derive(Debug, Clone, Copy)]
struct PrefetchJob {
    page: u32,
    tile_x: i32,
    tile_y: i32,
    zoom_q: u16,
}

struct PrefetchedTile {
    key: TileKey,
    pixels: Box<[u32; TILE_PIXELS]>,
}

#[inline]
fn quantize_zoom(zoom: f32) -> u16 {
    (zoom * 256.0).round().clamp(1.0, 65535.0) as u16
}

#[inline]
fn dequantize_zoom(zoom_q: u16) -> f32 {
    f32::from(zoom_q.max(1)) / 256.0
}

#[inline]
fn page_box_metrics(dl: &DisplayList) -> (f32, f32, f32, f32) {
    let mx0 = dl.media_box[0];
    let my0 = dl.media_box[1];
    let w_pt = (dl.media_box[2] - mx0).max(1.0);
    let h_pt = (dl.media_box[3] - my0).max(1.0);
    (mx0, my0, w_pt, h_pt)
}

fn alloc_tile_box() -> Box<[u32; TILE_PIXELS]> {
    vec![COLOR_WHITE; TILE_PIXELS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[inline(never)]
fn prefetch_worker_loop(
    shared: Arc<SharedPdf>,
    shutdown: Arc<AtomicBool>,
    mut job_rx: SpscConsumer<PrefetchJob, PREFETCH_QUEUE_CAP>,
    mut tile_tx: SpscProducer<PrefetchedTile, PREFETCH_QUEUE_CAP>,
) {
    let _ = pin_current_thread_to_core(1);

    let Ok(mut arena) = PageArena::new(ARENA_CAPACITY) else {
        return;
    };
    let mut dl = DisplayList::new();
    let mut compiler = ContentCompiler::new();
    let mut font_cache = DocumentFontCache::new(FONT_CACHE_CAP);
    let mut registry = FontRegistry::new();
    let mut atlas = GlyphAtlas::new(ATLAS_DIM, ATLAS_DIM);
    let mut raster_scratch = RasterScratch::new();
    let mut page_images: Vec<OwnedImage> = Vec::new();
    let mut loaded_page: Option<u32> = None;

    while !shutdown.load(Ordering::Acquire) {
        let Some(job) = job_rx.try_pop() else {
            sleep_ms(1);
            continue;
        };

        if loaded_page != Some(job.page) {
            arena.reset();
            dl.clear();
            atlas.clear();

            let doc = PdfDoc::new(shared.file.as_bytes(), &shared.xref);
            if compiler
                .compile_page_into(&doc, job.page, &arena, &mut dl)
                .is_ok()
            {
                font_cache.load_into_registry(&doc, &dl.fonts, &arena, &mut registry);
                decode_dl_images(&doc, &dl, &arena, &mut page_images);
                loaded_page = Some(job.page);
            } else {
                registry.clear();
                page_images.clear();
                loaded_page = None;
                continue;
            }
        }

        let (mx0, my0, _w_pt, h_pt) = page_box_metrics(&dl);
        let view = TileView {
            page_height: h_pt,
            media_x0: mx0,
            media_y0: my0,
            zoom: dequantize_zoom(job.zoom_q),
            tile_x: job.tile_x,
            tile_y: job.tile_y,
        };

        let views = image_views(&page_images);
        let mut pixels = alloc_tile_box();
        render_tile_with_scratch(
            &dl,
            view,
            &registry,
            &mut atlas,
            &views,
            &mut raster_scratch,
            &mut pixels,
        );

        let key = TileKey {
            page: job.page,
            tile_x: job.tile_x,
            tile_y: job.tile_y,
            zoom_q: job.zoom_q,
        };
        let _ = tile_tx.try_push(PrefetchedTile { key, pixels });
    }
}

// ---------------------------------------------------------------------------
// 3. InputMode, FrameStats, ViewerEngine
// ---------------------------------------------------------------------------

/// Active input dispatch mode for [`ViewerEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Normal,
    Search,
    PageJump,
}

/// Per-frame compositor timing, tile cache, and memory telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameStats {
    pub frame_us: u64,
    pub frame_cycles: u64,
    pub tiles_drawn: u32,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub rss_kb: u64,
}

/// Lock-free PDF viewer state machine, tile compositor, and search navigator.
pub struct ViewerEngine {
    shared: Arc<SharedPdf>,
    arena: PageArena,
    dl: DisplayList,
    compiler: ContentCompiler,
    font_cache: DocumentFontCache,
    registry: FontRegistry,
    atlas: GlyphAtlas,
    raster_scratch: RasterScratch,
    page_images: Vec<OwnedImage>,
    tile_cache: TileCache,
    loaded_page: Option<u32>,
    page_table: Option<Vec<PageSlot>>,
    current_page: u32,
    page_count: u32,
    zoom: f32,
    scroll_x: f32,
    scroll_y: f32,
    viewport_w: u32,
    viewport_h: u32,
    input_mode: InputMode,
    query_buf: [u8; 64],
    query_len: usize,
    jump_buf: [u8; 16],
    jump_len: usize,
    text_index: Option<DocumentTextIndex>,
    search_matches: Vec<SearchMatch>,
    active_match: Option<usize>,
    dragging: bool,
    last_mouse: (i32, i32),
    dirty: bool,
    last_prefetch: Option<(u32, u16, i32, i32, i32, i32)>,
    prefetch_tx: Option<SpscProducer<PrefetchJob, PREFETCH_QUEUE_CAP>>,
    prefetch_rx: Option<SpscConsumer<PrefetchedTile, PREFETCH_QUEUE_CAP>>,
    shutdown: Arc<AtomicBool>,
    worker: Option<RawThread>,
}

impl Drop for ViewerEngine {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            handle.join();
        }
    }
}

impl ViewerEngine {
    /// Opens `path` via zero-copy `mmap` and initializes a `ViewerEngine`.
    pub fn open(
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        enable_prefetch: bool,
    ) -> Result<Self, PdfError> {
        let file = MmapFile::open(path)?;
        Self::from_mmap(file, width, height, enable_prefetch)
    }

    /// Initializes a `ViewerEngine` from an already-mapped [`MmapFile`].
    #[inline(never)]
    pub fn from_mmap(
        file: MmapFile,
        width: u32,
        height: u32,
        enable_prefetch: bool,
    ) -> Result<Self, PdfError> {
        let _ = file.advise_random();
        let xref = XRefTable::parse_mmap(&file)?;
        let shared = Arc::new(SharedPdf { file, xref });
        let arena = PageArena::new(ARENA_CAPACITY)?;
        let doc = PdfDoc::new(shared.file.as_bytes(), &shared.xref);
        let page_count = doc.page_count(&arena)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let (prefetch_tx, prefetch_rx, worker) = if enable_prefetch {
            let (job_tx, job_rx) = spsc::channel::<PrefetchJob, PREFETCH_QUEUE_CAP>();
            let (tile_tx, tile_rx) = spsc::channel::<PrefetchedTile, PREFETCH_QUEUE_CAP>();
            let worker_shared = Arc::clone(&shared);
            let worker_shutdown = Arc::clone(&shutdown);
            let handle = RawThread::spawn(move || {
                prefetch_worker_loop(worker_shared, worker_shutdown, job_rx, tile_tx);
            })?;
            (Some(job_tx), Some(tile_rx), Some(handle))
        } else {
            (None, None, None)
        };

        Ok(Self {
            shared,
            arena,
            dl: DisplayList::new(),
            compiler: ContentCompiler::new(),
            font_cache: DocumentFontCache::new(FONT_CACHE_CAP),
            registry: FontRegistry::new(),
            atlas: GlyphAtlas::new(ATLAS_DIM, ATLAS_DIM),
            raster_scratch: RasterScratch::new(),
            page_images: Vec::new(),
            tile_cache: TileCache::new(TILE_CACHE_SLOTS),
            loaded_page: None,
            page_table: None,
            current_page: 0,
            page_count,
            zoom: 1.0,
            scroll_x: 0.0,
            scroll_y: 0.0,
            viewport_w: width.max(1),
            viewport_h: height.max(1),
            input_mode: InputMode::Normal,
            query_buf: [0u8; 64],
            query_len: 0,
            jump_buf: [0u8; 16],
            jump_len: 0,
            text_index: None,
            search_matches: Vec::new(),
            active_match: None,
            dragging: false,
            last_mouse: (0, 0),
            dirty: true,
            last_prefetch: None,
            prefetch_tx,
            prefetch_rx,
            shutdown,
            worker,
        })
    }

    /// Returns the 0-based active page index.
    #[inline]
    pub const fn current_page(&self) -> u32 {
        self.current_page
    }

    /// Returns total page count in the document.
    #[inline]
    pub const fn page_count(&self) -> u32 {
        self.page_count
    }

    /// Returns the active zoom scale factor.
    #[inline]
    pub const fn zoom(&self) -> f32 {
        self.zoom
    }

    /// Returns the current `(scroll_x, scroll_y)` viewport offset in page pixels.
    #[inline]
    pub const fn scroll(&self) -> (f32, f32) {
        (self.scroll_x, self.scroll_y)
    }

    /// Returns the active [`InputMode`].
    #[inline]
    pub const fn input_mode(&self) -> InputMode {
        self.input_mode
    }

    /// Returns all search matches from the most recent search.
    #[inline]
    pub fn search_matches(&self) -> &[SearchMatch] {
        &self.search_matches
    }

    /// Returns the index of the currently highlighted search match, if any.
    #[inline]
    pub const fn active_match_index(&self) -> Option<usize> {
        self.active_match
    }

    /// Returns `(hits, misses, cached_tiles)` from the bounded tile LRU cache.
    #[inline]
    pub fn tile_cache_stats(&self) -> (u64, u64, usize) {
        (
            self.tile_cache.hits(),
            self.tile_cache.misses(),
            self.tile_cache.len(),
        )
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline(never)]
    fn ensure_page_loaded(&mut self) -> bool {
        if self.page_count == 0 {
            return false;
        }
        let target = self.current_page.min(self.page_count - 1);
        self.current_page = target;
        if self.loaded_page == Some(target) {
            return true;
        }

        self.arena.reset();
        self.dl.clear();
        self.atlas.clear();

        let doc = PdfDoc::new(self.shared.file.as_bytes(), &self.shared.xref);
        if self.page_table.is_none() && target >= 64 {
            self.page_table = collect_page_table(&doc, &mut self.arena).ok();
            self.arena.reset();
        }
        let compiled = if let Some(slot) = self
            .page_table
            .as_ref()
            .and_then(|t| t.get(target as usize))
        {
            self.compiler
                .compile_page_from_slot(&doc, slot, &self.arena, &mut self.dl)
        } else {
            self.compiler
                .compile_page_into(&doc, target, &self.arena, &mut self.dl)
        };
        if compiled.is_ok() {
            self.font_cache.load_into_registry(
                &doc,
                &self.dl.fonts,
                &self.arena,
                &mut self.registry,
            );
            decode_dl_images(&doc, &self.dl, &self.arena, &mut self.page_images);
            self.loaded_page = Some(target);
            true
        } else {
            self.registry.clear();
            self.page_images.clear();
            self.loaded_page = None;
            false
        }
    }

    fn current_page_height_px(&mut self) -> f32 {
        if !self.ensure_page_loaded() {
            return 0.0;
        }
        let (_mx0, _my0, _w_pt, h_pt) = page_box_metrics(&self.dl);
        h_pt * dequantize_zoom(quantize_zoom(self.zoom))
    }

    fn scroll_vertical_by(&mut self, delta: f32) {
        if self.page_count == 0 {
            return;
        }
        let page_h_px = self.current_page_height_px();
        let max_scroll_y = (page_h_px - self.viewport_h as f32).max(0.0);
        let next_y = self.scroll_y + delta;

        if next_y > max_scroll_y {
            if self.current_page + 1 < self.page_count {
                self.current_page += 1;
                self.scroll_y = 0.0;
            } else {
                self.scroll_y = max_scroll_y;
            }
        } else if next_y < 0.0 {
            if self.current_page > 0 {
                self.current_page -= 1;
                let prev_h_px = self.current_page_height_px();
                self.scroll_y = (prev_h_px - self.viewport_h as f32).max(0.0);
            } else {
                self.scroll_y = 0.0;
            }
        } else {
            self.scroll_y = next_y;
        }
    }

    #[inline(never)]
    fn ensure_text_index(&mut self) {
        if self.text_index.is_some() {
            return;
        }
        let mut index = DocumentTextIndex::new();
        let doc = PdfDoc::new(self.shared.file.as_bytes(), &self.shared.xref);
        if self.page_table.is_none() {
            self.page_table = collect_page_table(&doc, &mut self.arena).ok();
        }
        let mut tmp_dl = DisplayList::new();
        let mut tu_cache = ToUnicodeCache::new();
        let mut page_slots = Vec::new();

        for page in 0..self.page_count {
            self.arena.reset();
            tmp_dl.clear();
            let compiled =
                if let Some(slot) = self.page_table.as_ref().and_then(|t| t.get(page as usize)) {
                    self.compiler
                        .compile_page_from_slot(&doc, slot, &self.arena, &mut tmp_dl)
                } else {
                    self.compiler
                        .compile_page_into(&doc, page, &self.arena, &mut tmp_dl)
                };
            if compiled.is_ok() {
                tu_cache.index_page_fonts(&doc, &tmp_dl.fonts, &self.arena, &mut page_slots);
                index.push_page_from_display_list(&tmp_dl, |font_id, glyph_id, out| {
                    if let Some(&Some(slot)) = page_slots.get(usize::from(font_id))
                        && let Some(tu) = tu_cache.get_by_slot(slot)
                    {
                        tu.push_mapped(glyph_id, out);
                        return;
                    }
                    if (1..=0xFF).contains(&glyph_id) {
                        let mut tmp = [0u8; 4];
                        let s = char::from(glyph_id as u8).encode_utf8(&mut tmp);
                        out.extend_from_slice(s.as_bytes());
                    }
                });
            } else {
                index.push_page_text("", &[]);
            }
        }
        self.text_index = Some(index);
    }

    fn jump_to_match(&mut self, idx: usize) {
        let Some(&m) = self.search_matches.get(idx) else {
            return;
        };
        if m.page < self.page_count {
            self.current_page = m.page;
        }
        if !self.ensure_page_loaded() {
            return;
        }

        let (mx0, my0, _w_pt, h_pt) = page_box_metrics(&self.dl);
        let q_zoom = dequantize_zoom(quantize_zoom(self.zoom));
        let px0 = (m.bbox[0] - mx0) * q_zoom;
        let px1 = (m.bbox[2] - mx0) * q_zoom;
        let py0 = (h_pt - (m.bbox[3] - my0)) * q_zoom;
        let py1 = (h_pt - (m.bbox[1] - my0)) * q_zoom;

        let vw = self.viewport_w as f32;
        let vh = self.viewport_h as f32;

        if px0 < self.scroll_x || px1 > self.scroll_x + vw {
            self.scroll_x = (px0 - 40.0).max(0.0);
        }
        if py0 < self.scroll_y || py1 > self.scroll_y + vh {
            let max_y = (h_pt * q_zoom - vh).max(0.0);
            self.scroll_y = (py0 - vh * 0.35).clamp(0.0, max_y);
        }
    }

    fn execute_search(&mut self) {
        let query_len = self.query_len.min(self.query_buf.len());
        if query_len == 0 {
            self.search_matches.clear();
            self.active_match = None;
            return;
        }
        self.ensure_text_index();
        let query = core::str::from_utf8(&self.query_buf[..query_len]).unwrap_or("");
        self.search_matches = match self.text_index.as_ref() {
            Some(index) => index.search(query),
            None => Vec::new(),
        };
        if self.search_matches.is_empty() {
            self.active_match = None;
        } else {
            self.active_match = Some(0);
            self.jump_to_match(0);
        }
    }

    fn execute_page_jump(&mut self) {
        if self.jump_len == 0 || self.page_count == 0 {
            return;
        }
        let mut num = 0u32;
        for &b in &self.jump_buf[..self.jump_len] {
            if b.is_ascii_digit() {
                num = num.saturating_mul(10).saturating_add(u32::from(b - b'0'));
            }
        }
        let target_1 = num.clamp(1, self.page_count);
        self.current_page = target_1 - 1;
        self.scroll_x = 0.0;
        self.scroll_y = 0.0;
    }

    /// Processes a single window/input event, returning `false` when the viewer should quit.
    #[inline(never)]
    pub fn handle_event(&mut self, ev: WindowEvent) -> bool {
        match ev {
            WindowEvent::Close => false,
            WindowEvent::Expose => {
                self.dirty = true;
                true
            }
            WindowEvent::Resize { width, height } => {
                self.viewport_w = width.max(1);
                self.viewport_h = height.max(1);
                self.dirty = true;
                true
            }
            WindowEvent::MouseDown { x, y, button: 1 } => {
                self.dragging = true;
                self.last_mouse = (x, y);
                true
            }
            WindowEvent::MouseUp { button: 1, .. } => {
                self.dragging = false;
                true
            }
            WindowEvent::MouseMove { x, y } => {
                if self.dragging {
                    let dx = (x - self.last_mouse.0) as f32;
                    let dy = (y - self.last_mouse.1) as f32;
                    self.scroll_x = (self.scroll_x - dx).max(0.0);
                    self.scroll_vertical_by(-dy);
                    self.last_mouse = (x, y);
                    self.dirty = true;
                }
                true
            }
            WindowEvent::Scroll { dx, dy, mods } => {
                if mods.ctrl {
                    if dy > 0.0 {
                        self.zoom = (self.zoom * 1.15).min(8.0);
                    } else if dy < 0.0 {
                        self.zoom = (self.zoom / 1.15).max(0.25);
                    }
                } else {
                    self.scroll_x = (self.scroll_x - dx * 24.0).max(0.0);
                    self.scroll_vertical_by(-dy * 48.0);
                }
                self.dirty = true;
                true
            }
            WindowEvent::KeyDown { key, mods } => self.handle_key(key, mods),
            WindowEvent::MouseDown { .. } | WindowEvent::MouseUp { .. } => true,
        }
    }

    fn handle_key(&mut self, key: Key, mods: crate::window::Modifiers) -> bool {
        match self.input_mode {
            InputMode::Normal => match key {
                Key::Char(b'q') if !mods.ctrl => return false,
                Key::Char(b'f' | b'F') if mods.ctrl => {
                    self.input_mode = InputMode::Search;
                    self.query_len = 0;
                    self.dirty = true;
                }
                Key::Char(b'g' | b':') => {
                    self.input_mode = InputMode::PageJump;
                    self.jump_len = 0;
                    self.dirty = true;
                }
                Key::Char(b'j') | Key::Down => {
                    self.scroll_vertical_by(48.0);
                    self.dirty = true;
                }
                Key::Char(b'k') | Key::Up => {
                    self.scroll_vertical_by(-48.0);
                    self.dirty = true;
                }
                Key::Char(b'h') | Key::Left => {
                    self.scroll_x = (self.scroll_x - 48.0).max(0.0);
                    self.dirty = true;
                }
                Key::Char(b'l') | Key::Right => {
                    self.scroll_x += 48.0;
                    self.dirty = true;
                }
                Key::Plus | Key::Char(b'+' | b'=') => {
                    self.zoom = (self.zoom * 1.15).min(8.0);
                    self.dirty = true;
                }
                Key::Minus | Key::Char(b'-') => {
                    self.zoom = (self.zoom / 1.15).max(0.25);
                    self.dirty = true;
                }
                Key::Char(b'0') => {
                    self.zoom = 1.0;
                    self.dirty = true;
                }
                Key::PageDown => {
                    if self.current_page + 1 < self.page_count {
                        self.current_page += 1;
                        self.scroll_y = 0.0;
                        self.dirty = true;
                    }
                }
                Key::PageUp => {
                    if self.current_page > 0 {
                        self.current_page -= 1;
                        self.scroll_y = 0.0;
                        self.dirty = true;
                    }
                }
                Key::Home => {
                    self.current_page = 0;
                    self.scroll_x = 0.0;
                    self.scroll_y = 0.0;
                    self.dirty = true;
                }
                Key::End => {
                    if self.page_count > 0 {
                        self.current_page = self.page_count - 1;
                    }
                    self.scroll_x = 0.0;
                    self.scroll_y = 0.0;
                    self.dirty = true;
                }
                Key::Char(b'N') => {
                    self.cycle_match(false);
                }
                Key::Char(b'n') => {
                    self.cycle_match(!mods.shift);
                }
                _ => {}
            },
            InputMode::Search => match key {
                Key::Escape => {
                    self.input_mode = InputMode::Normal;
                    self.dirty = true;
                }
                Key::Backspace => {
                    self.query_len = self.query_len.saturating_sub(1);
                }
                Key::Char(b) if (0x20..=0x7E).contains(&b) => {
                    if self.query_len < self.query_buf.len() {
                        self.query_buf[self.query_len] = b;
                        self.query_len += 1;
                    }
                }
                Key::Enter => {
                    self.execute_search();
                    self.input_mode = InputMode::Normal;
                    self.dirty = true;
                }
                _ => {}
            },
            InputMode::PageJump => match key {
                Key::Escape => {
                    self.input_mode = InputMode::Normal;
                    self.dirty = true;
                }
                Key::Backspace => {
                    self.jump_len = self.jump_len.saturating_sub(1);
                }
                Key::Char(b @ b'0'..=b'9') => {
                    if self.jump_len < self.jump_buf.len() {
                        self.jump_buf[self.jump_len] = b;
                        self.jump_len += 1;
                    }
                }
                Key::Enter => {
                    self.execute_page_jump();
                    self.input_mode = InputMode::Normal;
                    self.dirty = true;
                }
                _ => {}
            },
        }
        true
    }

    fn cycle_match(&mut self, forward: bool) {
        let len = self.search_matches.len();
        if len == 0 {
            return;
        }
        let next = match (self.active_match, forward) {
            (None, true) => 0,
            (None, false) => len - 1,
            (Some(i), true) => (i + 1) % len,
            (Some(i), false) => (i + len - 1) % len,
        };
        self.active_match = Some(next);
        self.jump_to_match(next);
        self.dirty = true;
    }

    /// Composites the active page viewport into `fb` (`width x height` `BGRA/XRGB8888`) and
    /// returns frame latency, cycle count, tile cache statistics, and current RSS.
    #[inline(never)]
    pub fn composite_frame(&mut self, fb: &mut [u32], width: u32, height: u32) -> FrameStats {
        let t0 = Instant::now();
        let tsc0 = rdtsc_start();

        self.viewport_w = width.max(1);
        self.viewport_h = height.max(1);

        let w = width as usize;
        let h = fb
            .len()
            .checked_div(w)
            .map_or(0, |rows| rows.min(height as usize));
        if w == 0 || h == 0 {
            self.dirty = false;
            return FrameStats {
                rss_kb: current_rss_kb().unwrap_or(0),
                ..FrameStats::default()
            };
        }

        // Drain completed background tiles into the bounded LRU cache.
        if let Some(rx) = self.prefetch_rx.as_mut() {
            while let Some(tile) = rx.try_pop() {
                if self.tile_cache.get(tile.key).is_none() {
                    let pixels = tile.pixels;
                    self.tile_cache.get_or_render(tile.key, |dst| {
                        dst.copy_from_slice(&pixels[..]);
                    });
                }
            }
        }

        fb[..w * h].fill(BACKDROP_BGRA);

        let mut tiles_drawn = 0u32;
        if self.ensure_page_loaded() {
            let zoom_q = quantize_zoom(self.zoom);
            let q_zoom = dequantize_zoom(zoom_q);
            let (mx0, my0, w_pt, h_pt) = page_box_metrics(&self.dl);
            let page_w_px = (w_pt * q_zoom).max(1.0);
            let page_h_px = (h_pt * q_zoom).max(1.0);
            let page_right = page_w_px.ceil() as i32;
            let page_bottom = page_h_px.ceil() as i32;

            let tile_sz = TILE_SIZE as i32;
            let num_tiles_x = ((page_right + tile_sz - 1) / tile_sz).max(1);
            let num_tiles_y = ((page_bottom + tile_sz - 1) / tile_sz).max(1);

            let sx_i = self.scroll_x.floor() as i32;
            let sy_i = self.scroll_y.floor() as i32;
            let vp_right = sx_i.saturating_add(w as i32);
            let vp_bottom = sy_i.saturating_add(h as i32);

            let vis_x0 = sx_i.max(0);
            let vis_y0 = sy_i.max(0);
            let vis_x1 = vp_right.min(page_right);
            let vis_y1 = vp_bottom.min(page_bottom);

            if vis_x0 < vis_x1 && vis_y0 < vis_y1 {
                let tx0 = (vis_x0 / tile_sz).clamp(0, num_tiles_x - 1);
                let ty0 = (vis_y0 / tile_sz).clamp(0, num_tiles_y - 1);
                let tx1 = ((vis_x1 - 1) / tile_sz).clamp(tx0, num_tiles_x - 1);
                let ty1 = ((vis_y1 - 1) / tile_sz).clamp(ty0, num_tiles_y - 1);

                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let key = TileKey {
                            page: self.current_page,
                            tile_x: tx,
                            tile_y: ty,
                            zoom_q,
                        };
                        let view = TileView {
                            page_height: h_pt,
                            media_x0: mx0,
                            media_y0: my0,
                            zoom: q_zoom,
                            tile_x: tx,
                            tile_y: ty,
                        };
                        let dl = &self.dl;
                        let registry = &self.registry;
                        let atlas = &mut self.atlas;
                        let raster_scratch = &mut self.raster_scratch;
                        let page_images = &self.page_images;
                        let tile_pixels = self.tile_cache.get_or_render(key, |dst| {
                            let dst_arr: &mut [u32; TILE_PIXELS] =
                                dst.try_into().expect("tile slice length is TILE_PIXELS");
                            let views = image_views(page_images);
                            render_tile_with_scratch(
                                dl,
                                view,
                                registry,
                                atlas,
                                &views,
                                raster_scratch,
                                dst_arr,
                            );
                        });

                        let px0 = (tx * tile_sz).max(vis_x0);
                        let py0 = (ty * tile_sz).max(vis_y0);
                        let px1 = ((tx + 1) * tile_sz).min(vis_x1);
                        let py1 = ((ty + 1) * tile_sz).min(vis_y1);

                        if px0 < px1 && py0 < py1 {
                            let row_len = (px1 - px0) as usize;
                            let tile_x_off = (px0 - tx * tile_sz) as usize;
                            let fb_x_off = (px0 - sx_i) as usize;
                            for py in py0..py1 {
                                let tile_y_off = (py - ty * tile_sz) as usize;
                                let fb_y_off = (py - sy_i) as usize;
                                let src_start = tile_y_off * TILE_SIZE + tile_x_off;
                                let dst_start = fb_y_off * w + fb_x_off;
                                blit_rgba_to_bgra(
                                    &mut fb[dst_start..dst_start + row_len],
                                    &tile_pixels[src_start..src_start + row_len],
                                );
                            }
                            tiles_drawn += 1;
                        }
                    }
                }

                self.enqueue_adjacent_prefetch(
                    zoom_q,
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    num_tiles_x,
                    num_tiles_y,
                );
            }

            self.draw_active_match_highlight(fb, w, h, mx0, my0, h_pt, q_zoom, sx_i, sy_i);
        }

        if w >= 120 && h >= 32 {
            self.draw_hud(fb, w, h);
        }

        self.dirty = false;
        let frame_us = t0.elapsed().as_micros() as u64;
        let frame_cycles = rdtsc_end().saturating_sub(tsc0);

        FrameStats {
            frame_us,
            frame_cycles,
            tiles_drawn,
            cache_hits: self.tile_cache.hits(),
            cache_misses: self.tile_cache.misses(),
            rss_kb: current_rss_kb().unwrap_or(0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_adjacent_prefetch(
        &mut self,
        zoom_q: u16,
        tx0: i32,
        ty0: i32,
        tx1: i32,
        ty1: i32,
        num_tiles_x: i32,
        num_tiles_y: i32,
    ) {
        let sig = (self.current_page, zoom_q, tx0, ty0, tx1, ty1);
        if self.last_prefetch == Some(sig) {
            return;
        }
        self.last_prefetch = Some(sig);

        let Some(tx) = self.prefetch_tx.as_mut() else {
            return;
        };
        let min_x = (tx0 - 1).max(0);
        let max_x = (tx1 + 1).min(num_tiles_x - 1);
        let min_y = (ty0 - 1).max(0);
        let max_y = (ty1 + 1).min(num_tiles_y - 1);

        for tile_y in min_y..=max_y {
            for tile_x in min_x..=max_x {
                if tile_x >= tx0 && tile_x <= tx1 && tile_y >= ty0 && tile_y <= ty1 {
                    continue;
                }
                let _ = tx.try_push(PrefetchJob {
                    page: self.current_page,
                    tile_x,
                    tile_y,
                    zoom_q,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_active_match_highlight(
        &self,
        fb: &mut [u32],
        w: usize,
        h: usize,
        mx0: f32,
        my0: f32,
        h_pt: f32,
        q_zoom: f32,
        sx_i: i32,
        sy_i: i32,
    ) {
        let Some(idx) = self.active_match else {
            return;
        };
        let Some(&m) = self.search_matches.get(idx) else {
            return;
        };
        if m.page != self.current_page {
            return;
        }

        let vx0 = (((m.bbox[0] - mx0) * q_zoom).floor() as i32).saturating_sub(sx_i);
        let vx1 = (((m.bbox[2] - mx0) * q_zoom).ceil() as i32).saturating_sub(sx_i);
        let vy0 = (((h_pt - (m.bbox[3] - my0)) * q_zoom).floor() as i32).saturating_sub(sy_i);
        let vy1 = (((h_pt - (m.bbox[1] - my0)) * q_zoom).ceil() as i32).saturating_sub(sy_i);

        let x0 = vx0.max(0).min(w as i32) as usize;
        let x1 = vx1.max(0).min(w as i32) as usize;
        let y0 = vy0.max(0).min(h as i32) as usize;
        let y1 = vy1.max(0).min(h as i32) as usize;
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        // Semi-transparent yellow tint (r=255, g=230, b=0, alpha=96) blended in BGRA/XRGB8888.
        const ALPHA: u32 = 96;
        const INV_ALPHA: u32 = 255 - ALPHA;
        for row in y0..y1 {
            let base = row * w;
            for px in &mut fb[base + x0..base + x1] {
                let [db, dg, dr, _] = px.to_le_bytes();
                let r = (((255 * ALPHA + u32::from(dr) * INV_ALPHA + 128) * 257) >> 16) as u8;
                let g = (((230 * ALPHA + u32::from(dg) * INV_ALPHA + 128) * 257) >> 16) as u8;
                let b = (((u32::from(db) * INV_ALPHA + 128) * 257) >> 16) as u8;
                *px = u32::from_le_bytes([b, g, r, 0xFF]);
            }
        }
    }

    fn draw_hud(&self, fb: &mut [u32], w: usize, h: usize) {
        let y0 = h - HUD_HEIGHT;
        let border_color = if self.input_mode == InputMode::Normal {
            HUD_BORDER_NORMAL
        } else {
            HUD_BORDER_ACTIVE
        };

        fb[y0 * w..y0 * w + w].fill(border_color);

        const ALPHA: u32 = 216;
        const INV_ALPHA: u32 = 255 - ALPHA;
        for row in (y0 + 1)..h {
            let base = row * w;
            for px in &mut fb[base..base + w] {
                let [db, dg, dr, _] = px.to_le_bytes();
                let r =
                    (((HUD_BG_RGB.0 * ALPHA + u32::from(dr) * INV_ALPHA + 128) * 257) >> 16) as u8;
                let g =
                    (((HUD_BG_RGB.1 * ALPHA + u32::from(dg) * INV_ALPHA + 128) * 257) >> 16) as u8;
                let b =
                    (((HUD_BG_RGB.2 * ALPHA + u32::from(db) * INV_ALPHA + 128) * 257) >> 16) as u8;
                *px = u32::from_le_bytes([b, g, r, 0xFF]);
            }
        }

        let text_y = y0 + (HUD_HEIGHT - 14) / 2;
        let mut left = HudBuf::new();
        let text_color = match self.input_mode {
            InputMode::Normal => {
                left.push_str("p. ");
                let cur = if self.page_count == 0 {
                    0
                } else {
                    self.current_page + 1
                };
                left.push_u32(cur);
                left.push_str("/");
                left.push_u32(self.page_count);
                left.push_str("  ");
                left.push_u32((self.zoom * 100.0).round().max(1.0) as u32);
                left.push_str("%");
                if !self.search_matches.is_empty() {
                    left.push_str("  [");
                    left.push_u32(self.active_match.map_or(0, |i| i as u32 + 1));
                    left.push_str("/");
                    left.push_u32(self.search_matches.len() as u32);
                    left.push_str("]");
                }
                HUD_TEXT_RGB
            }
            InputMode::Search => {
                left.push_str("Find: ");
                left.push_bytes(&self.query_buf[..self.query_len.min(self.query_buf.len())]);
                left.push_str("_");
                if !self.search_matches.is_empty() {
                    left.push_str("  (");
                    left.push_u32(self.search_matches.len() as u32);
                    left.push_str(" hits)");
                }
                HUD_ACCENT_RGB
            }
            InputMode::PageJump => {
                left.push_str("Go to page: ");
                left.push_bytes(&self.jump_buf[..self.jump_len.min(self.jump_buf.len())]);
                left.push_str("_  (1..");
                left.push_u32(self.page_count);
                left.push_str(")");
                HUD_ACCENT_RGB
            }
        };

        draw_text_2x(fb, w, h, 10, text_y, left.as_bytes(), text_color);

        if self.input_mode == InputMode::Normal && w >= 640 {
            const HINT: &[u8] = b"Ctrl+F find  g page  q quit";
            let hint_w = HINT.len() * 12;
            if w > hint_w + 16 {
                draw_text_2x(fb, w, h, w - hint_w - 10, text_y, HINT, HUD_HINT_RGB);
            }
        }
    }
}

/// Rendered RGB24 page output produced by [`ArenaRenderer`] for the PDF Arena protocol.
pub struct ArenaPageOutput {
    pub w_pt: f64,
    pub h_pt: f64,
    pub w_px: u32,
    pub h_px: u32,
    pub rgb24: Vec<u8>,
    /// Time spent compiling the content stream, loading fonts and decoding images.
    pub prep_us: u64,
    /// Time spent rasterizing tiles and packing them into `rgb24`.
    pub raster_us: u64,
}

/// Per-thread private rasterization state (no sharing → no locks in the hot path).
struct TileWorker {
    atlas: GlyphAtlas,
    scratch: RasterScratch,
    tile: Box<[u32; TILE_PIXELS]>,
}

impl TileWorker {
    fn new() -> Self {
        Self {
            atlas: GlyphAtlas::new(ATLAS_DIM, ATLAS_DIM),
            scratch: RasterScratch::new(),
            tile: alloc_tile_box(),
        }
    }
}

/// Raw output pointer shared by tile workers.
///
/// Every tile maps (through the page rotation, which is a bijection on pixel
/// coordinates) to a disjoint set of output pixels, so concurrent writes never alias.
#[derive(Clone, Copy)]
struct SharedRgbOut {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `SharedRgbOut` is only used inside `std::thread::scope` while the backing
// `Vec<u8>` is alive and not otherwise accessed; each worker writes a disjoint pixel set.
unsafe impl Send for SharedRgbOut {}
// SAFETY: see `Send` above — no two threads ever write the same byte.
unsafe impl Sync for SharedRgbOut {}

/// Immutable per-page geometry shared by all tile workers.
#[derive(Clone, Copy)]
struct PageGeom {
    raw_h_pt: f32,
    media_x0: f32,
    media_y0: f32,
    zoom: f32,
    rot: u16,
    unrot_w: usize,
    unrot_h: usize,
    w_out: usize,
    tiles_x: usize,
}

/// Rasterizes tile `idx` with worker-private state and packs it into the shared RGB24 output.
#[inline]
fn render_arena_tile(
    idx: usize,
    g: PageGeom,
    dl: &DisplayList,
    registry: &FontRegistry,
    views: &[DecodedImage<'_>],
    w: &mut TileWorker,
    out: SharedRgbOut,
) {
    let tx = idx % g.tiles_x;
    let ty = idx / g.tiles_x;
    let ux0 = tx * TILE_SIZE;
    let uy0 = ty * TILE_SIZE;
    let col_end = (ux0 + TILE_SIZE).min(g.unrot_w);
    let row_end = (uy0 + TILE_SIZE).min(g.unrot_h);
    let view = TileView {
        page_height: g.raw_h_pt,
        media_x0: g.media_x0,
        media_y0: g.media_y0,
        zoom: g.zoom,
        tile_x: tx as i32,
        tile_y: ty as i32,
    };
    render_tile_with_scratch(
        dl,
        view,
        registry,
        &mut w.atlas,
        views,
        &mut w.scratch,
        &mut w.tile,
    );

    let tile = &w.tile;
    if g.rot == 0 {
        let n = col_end - ux0;
        for uy in uy0..row_end {
            let src = &tile[(uy - uy0) * TILE_SIZE..(uy - uy0) * TILE_SIZE + n];
            let dst_off = (uy * g.w_out + ux0) * 3;
            debug_assert!(dst_off + n * 3 <= out.len);
            // SAFETY: `dst_off + 3n <= out.len` because `uy < unrot_h == h_px` and
            // `ux0 + n <= unrot_w == w_out`; the row span belongs exclusively to this tile.
            let dst = unsafe { core::slice::from_raw_parts_mut(out.ptr.add(dst_off), n * 3) };
            pack_rgba_row_to_rgb24(src, dst);
        }
        return;
    }
    for uy in uy0..row_end {
        let src_row = (uy - uy0) * TILE_SIZE;
        for ux in ux0..col_end {
            let [r, gg, b, _a] = tile[src_row + (ux - ux0)].to_le_bytes();
            let (ox, oy) = match g.rot {
                90 => (g.unrot_h - 1 - uy, ux),
                180 => (g.unrot_w - 1 - ux, g.unrot_h - 1 - uy),
                270 => (uy, g.unrot_w - 1 - ux),
                _ => (ux, uy),
            };
            let dst = (oy * g.w_out + ox) * 3;
            debug_assert!(dst + 3 <= out.len);
            // SAFETY: the rotation maps `(ux, uy)` bijectively into `[0,w_out)x[0,h_out)`,
            // so `dst + 3 <= out.len` and this pixel is written by exactly one tile.
            unsafe {
                *out.ptr.add(dst) = r;
                *out.ptr.add(dst + 1) = gg;
                *out.ptr.add(dst + 2) = b;
            }
        }
    }
}

/// Packs `RGBA8888` (little-endian `u32`) pixels into tightly packed `RGB24`.
#[inline]
fn pack_rgba_row_to_rgb24(src: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 3);
    crate::simd_asm::pack_rgba_to_rgb24(src, dst);
}

/// Default worker count: `ZPDF_THREADS` env override, else all hardware threads.
fn default_render_threads() -> usize {
    if let Some(v) = std::env::var_os("ZPDF_THREADS")
        && let Some(n) = v.to_str().and_then(|s| s.parse::<usize>().ok())
        && n > 0
    {
        return n.min(64);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 64)
}

/// Headless single-session renderer implementing the PDF Arena adapter protocol.
pub struct ArenaRenderer {
    shared: SharedPdf,
    arena: PageArena,
    dl: DisplayList,
    compiler: ContentCompiler,
    font_cache: DocumentFontCache,
    registry: FontRegistry,
    workers: Vec<TileWorker>,
    threads: usize,
    page_images: Vec<OwnedImage>,
    page_count: u32,
}

impl ArenaRenderer {
    /// Opens `path` once via `mmap` and reads only the XRef table and root `/Count`.
    pub fn open(path: impl AsRef<Path>) -> Result<(Self, u32), PdfError> {
        let file = MmapFile::open(path)?;
        let xref = XRefTable::parse_mmap(&file)?;
        let arena = PageArena::new(64 * 1024 * 1024)?;
        let doc = PdfDoc::new(file.as_bytes(), &xref);
        let page_count = doc.page_count(&arena)?;
        Ok((
            Self {
                shared: SharedPdf { file, xref },
                arena,
                dl: DisplayList::new(),
                compiler: ContentCompiler::new(),
                font_cache: DocumentFontCache::new(FONT_CACHE_CAP),
                registry: FontRegistry::new(),
                workers: vec![TileWorker::new()],
                threads: default_render_threads(),
                page_images: Vec::new(),
                page_count,
            },
            page_count,
        ))
    }

    /// Overrides the number of tile-rasterization threads (`1` = single-threaded).
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.clamp(1, 64);
    }

    /// Current number of tile-rasterization threads.
    pub fn threads(&self) -> usize {
        self.threads
    }

    fn mark_used_fonts(dl: &DisplayList, used: &mut [bool], depth: u8) {
        if depth >= 16 {
            used.fill(true);
            return;
        }
        for &fid in &dl.glyphs.font_id {
            if let Some(slot) = used.get_mut(fid as usize) {
                *slot = true;
            }
        }
        for pat in &dl.patterns {
            if let crate::display_list::CompiledPattern::Tiling { cell_dl, .. } = pat {
                if !cell_dl.fonts.is_empty() {
                    used.fill(true);
                    return;
                }
                Self::mark_used_fonts(cell_dl, used, depth + 1);
            }
        }
        for spec in &dl.soft_masks {
            if !spec.group_dl.fonts.is_empty() {
                used.fill(true);
                return;
            }
            Self::mark_used_fonts(&spec.group_dl, used, depth + 1);
        }
    }

    /// Renders 1-based `page_1based` fitted so its longest side equals `lado_px`.
    pub fn render_page_rgb24(
        &mut self,
        page_1based: u32,
        lado_px: u32,
    ) -> Result<ArenaPageOutput, PdfError> {
        const MAX_ARENA_PIXELS: usize = 64_000_000;

        if lado_px == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        if page_1based == 0 || page_1based > self.page_count {
            return Err(PdfError::PageOutOfRange);
        }

        let profile = std::env::var_os("ZPDF_PROFILE").is_some();
        let prep_t0 = Instant::now();
        self.arena.reset();
        self.dl.clear();

        let doc = PdfDoc::new(self.shared.file.as_bytes(), &self.shared.xref);
        self.compiler
            .compile_page_into(&doc, page_1based - 1, &self.arena, &mut self.dl)?;
        let compile_us = prep_t0.elapsed().as_micros() as u64;

        let fonts_t0 = Instant::now();
        let total_fonts = self.dl.fonts.len();
        let mut used_fonts = vec![false; total_fonts];
        Self::mark_used_fonts(&self.dl, &mut used_fonts, 0);
        let used_font_count = used_fonts.iter().filter(|&&u| u).count();
        let any_used_inline = self
            .dl
            .fonts
            .iter()
            .zip(&used_fonts)
            .any(|(entry, &used)| used && entry.obj_ref.is_none());
        if any_used_inline {
            self.font_cache.load_into_registry(
                &doc,
                &self.dl.fonts,
                &self.arena,
                &mut self.registry,
            );
        } else {
            self.registry.clear();
            for (idx, entry) in self.dl.fonts.iter().enumerate() {
                let Ok(font_id) = u16::try_from(idx) else {
                    break;
                };
                if !used_fonts[idx] {
                    continue;
                }
                if let Some(font_ref) = entry.obj_ref {
                    let arc = self.font_cache.get_or_load_arc(&doc, font_ref, &self.arena);
                    self.registry.register_arc(font_id, arc);
                }
            }
        }
        let fonts_us = fonts_t0.elapsed().as_micros() as u64;

        let images_t0 = Instant::now();
        decode_dl_images(&doc, &self.dl, &self.arena, &mut self.page_images);
        let images_us = images_t0.elapsed().as_micros() as u64;

        let cb = self.dl.crop_box;
        let mb = self.dl.media_box;
        let bx = if (cb[2] - cb[0]) > 0.0 && (cb[3] - cb[1]) > 0.0 {
            cb
        } else {
            mb
        };
        let raw_w_pt = ((bx[2] - bx[0]).max(1.0)) as f64;
        let raw_h_pt = ((bx[3] - bx[1]).max(1.0)) as f64;
        let rot = self.dl.rotation % 360;
        let (out_w_pt, out_h_pt) = if rot == 90 || rot == 270 {
            (raw_h_pt, raw_w_pt)
        } else {
            (raw_w_pt, raw_h_pt)
        };

        let (w_px, h_px) = if out_w_pt >= out_h_pt {
            (
                lado_px,
                ((lado_px as f64 * out_h_pt / out_w_pt) + 0.5).max(1.0) as u32,
            )
        } else {
            (
                ((lado_px as f64 * out_w_pt / out_h_pt) + 0.5).max(1.0) as u32,
                lado_px,
            )
        };

        let total_px = (w_px as usize)
            .checked_mul(h_px as usize)
            .ok_or(PdfError::OutputLimitExceeded)?;
        if total_px > MAX_ARENA_PIXELS {
            return Err(PdfError::OutputLimitExceeded);
        }
        let rgb_bytes = total_px
            .checked_mul(3)
            .ok_or(PdfError::OutputLimitExceeded)?;

        let (unrot_w, unrot_h) = if rot == 90 || rot == 270 {
            (h_px as usize, w_px as usize)
        } else {
            (w_px as usize, h_px as usize)
        };
        let zoom = (lado_px as f64 / out_w_pt.max(out_h_pt)) as f32;
        let w_out = w_px as usize;
        let prep_us = prep_t0.elapsed().as_micros() as u64;

        let alloc_t0 = Instant::now();
        let mut rgb24 = vec![0u8; rgb_bytes];
        let alloc_us = alloc_t0.elapsed().as_micros() as u64;

        let raster_t0 = Instant::now();
        let views = image_views(&self.page_images);

        let tiles_x = unrot_w.div_ceil(TILE_SIZE);
        let tiles_y = unrot_h.div_ceil(TILE_SIZE);
        let n_tiles = tiles_x * tiles_y;
        let geom = PageGeom {
            raw_h_pt: raw_h_pt as f32,
            media_x0: bx[0],
            media_y0: bx[1],
            zoom,
            rot,
            unrot_w,
            unrot_h,
            w_out,
            tiles_x,
        };
        let out = SharedRgbOut {
            ptr: rgb24.as_mut_ptr(),
            len: rgb24.len(),
        };

        let n_threads = if n_tiles <= 2 {
            1
        } else {
            self.threads.min(n_tiles).max(1)
        };
        while self.workers.len() < n_threads {
            self.workers.push(TileWorker::new());
        }
        for w in &mut self.workers[..n_threads] {
            w.atlas.clear();
        }

        let dl = &self.dl;
        let registry = &self.registry;
        let views = &views[..];
        if n_threads == 1 {
            let w = &mut self.workers[0];
            for idx in 0..n_tiles {
                render_arena_tile(idx, geom, dl, registry, views, w, out);
            }
        } else {
            // Center-first LPT tile dispatch: dense interior tiles start first so
            // sparse border tiles fill the tail instead of stalling the final thread.
            let mut tile_order: Vec<usize> = (0..n_tiles).collect();
            let cx2 = tiles_x as isize;
            let cy2 = tiles_y as isize;
            tile_order.sort_unstable_by_key(|&idx| {
                let tx = (idx % tiles_x) as isize;
                let ty = (idx / tiles_x) as isize;
                let dx = tx * 2 + 1 - cx2;
                let dy = ty * 2 + 1 - cy2;
                dx * dx + dy * dy
            });
            let tile_order = &tile_order[..];

            let next = core::sync::atomic::AtomicUsize::new(0);
            let next = &next;
            let (main_w, rest) = self.workers[..n_threads]
                .split_first_mut()
                .unwrap_or_else(|| unreachable!());
            std::thread::scope(|s| {
                for w in rest.iter_mut() {
                    s.spawn(move || {
                        loop {
                            let slot = next.fetch_add(1, Ordering::Relaxed);
                            if slot >= n_tiles {
                                break;
                            }
                            let idx = tile_order[slot];
                            render_arena_tile(idx, geom, dl, registry, views, w, out);
                        }
                    });
                }
                loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    if slot >= n_tiles {
                        break;
                    }
                    let idx = tile_order[slot];
                    render_arena_tile(idx, geom, dl, registry, views, main_w, out);
                }
            });
        }
        let raster_us = raster_t0.elapsed().as_micros() as u64;
        if profile {
            eprintln!(
                "[zpdf-profile] p={} {}x{} compile={:.2}ms fonts={:.2}ms images={:.2}ms alloc={:.2}ms raster={:.2}ms tiles={} threads={} used_fonts={}/{}",
                page_1based,
                w_px,
                h_px,
                compile_us as f64 / 1000.0,
                fonts_us as f64 / 1000.0,
                images_us as f64 / 1000.0,
                alloc_us as f64 / 1000.0,
                raster_us as f64 / 1000.0,
                n_tiles,
                n_threads,
                used_font_count,
                total_fonts,
            );
        }

        Ok(ArenaPageOutput {
            w_pt: out_w_pt * f64::from(self.dl.user_unit),
            h_pt: out_h_pt * f64::from(self.dl.user_unit),
            w_px,
            h_px,
            rgb24,
            prep_us,
            raster_us,
        })
    }
}

/// Opens `path` in a native Wayland/X11 window and runs the interactive viewer event loop.
#[inline(never)]
pub fn run_viewer(path: impl AsRef<Path>) -> Result<(), PdfError> {
    let mut engine = ViewerEngine::open(path, 1280, 720, true)?;
    let mut win = NativeWindow::open(1280, 720, "Jina")?;

    let (w, h) = win.size();
    let _ = engine.composite_frame(win.framebuffer_mut(), w, h);
    win.present_dirty(&[])?;

    let mut events = Vec::with_capacity(32);
    loop {
        events.clear();
        let timeout_ms = if engine.is_dirty() { 0 } else { 8 };
        win.poll_events(timeout_ms, &mut events)?;

        let mut running = true;
        for ev in events.drain(..) {
            if !engine.handle_event(ev) {
                running = false;
                break;
            }
        }
        if !running {
            break;
        }

        if engine.is_dirty() {
            let (w, h) = win.size();
            let _ = engine.composite_frame(win.framebuffer_mut(), w, h);
            win.present_dirty(&[])?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Modifiers;

    fn push_xref_entry(buf: &mut Vec<u8>, field1: u64, generation: u16, kind: char) {
        let row = format!("{field1:010} {generation:05} {kind} \n");
        debug_assert_eq!(row.len(), 20);
        buf.extend_from_slice(row.as_bytes());
    }

    fn build_traditional_pdf(objects: &[(u32, u16, &[u8])], root_num: u32) -> Vec<u8> {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");

        let max_num = objects.iter().map(|&(n, _, _)| n).max().unwrap_or(0);
        let mut offsets = vec![None; (max_num as usize) + 1];

        for &(num, generation, body) in objects {
            offsets[num as usize] = Some((pdf.len() as u64, generation));
            pdf.extend_from_slice(format!("{num} {generation} obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }

        let xref_off = pdf.len();
        let size = max_num + 1;
        pdf.extend_from_slice(format!("xref\n0 {size}\n").as_bytes());
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        for slot in &offsets[1..] {
            match *slot {
                Some((off, generation)) => push_xref_entry(&mut pdf, off, generation, 'n'),
                None => push_xref_entry(&mut pdf, 0, 0, 'f'),
            }
        }

        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {size} /Root {root_num} 0 R >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );
        pdf
    }

    fn make_three_page_pdf() -> Vec<u8> {
        let s1 = b"BT /F1 18 Tf 72 700 Td (PageOne Alpha Needle) Tj ET";
        let s2 = b"BT /F1 18 Tf 72 600 Td (PageTwo Beta) Tj ET";
        let s3 = b"BT /F1 18 Tf 72 500 Td (PageThree Needle Gamma) Tj ET";

        let obj4 = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            s1.len(),
            std::str::from_utf8(s1).unwrap()
        );
        let obj6 = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            s2.len(),
            std::str::from_utf8(s2).unwrap()
        );
        let obj8 = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            s3.len(),
            std::str::from_utf8(s3).unwrap()
        );

        build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (2, 0, b"<< /Type /Pages /Kids [3 0 R 5 0 R 7 0 R] /Count 3 >>"),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 9 0 R >> >> /Contents 4 0 R >>",
                ),
                (4, 0, obj4.as_bytes()),
                (
                    5,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 9 0 R >> >> /Contents 6 0 R >>",
                ),
                (6, 0, obj6.as_bytes()),
                (
                    7,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 9 0 R >> >> /Contents 8 0 R >>",
                ),
                (8, 0, obj8.as_bytes()),
                (9, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
            ],
            1,
        )
    }

    struct TempPdfFile {
        path: std::path::PathBuf,
    }

    impl TempPdfFile {
        fn new(name: &str, data: &[u8]) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!("zpdf_viewer_{}_{}.pdf", std::process::id(), name));
            std::fs::write(&path, data).expect("write temp pdf");
            Self { path }
        }
    }

    impl Drop for TempPdfFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn blit_rgba_to_bgra_avx2_matches_scalar_all_lengths() {
        for len in 0..=65 {
            let mut src = Vec::with_capacity(len);
            for i in 0..len {
                let r = ((i * 37 + 11) & 0xFF) as u8;
                let g = ((i * 73 + 29) & 0xFF) as u8;
                let b = ((i * 113 + 53) & 0xFF) as u8;
                let a = ((i * 19 + 7) & 0xFF) as u8;
                src.push(u32::from_le_bytes([r, g, b, a]));
            }

            let mut dst_scalar = vec![0xDEAD_BEEFu32; len];
            let mut dst_dispatch = vec![0xDEAD_BEEFu32; len];

            blit_rgba_to_bgra_scalar(&mut dst_scalar, &src);
            blit_rgba_to_bgra(&mut dst_dispatch, &src);
            assert_eq!(dst_dispatch, dst_scalar, "dispatch mismatch at len={len}");

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let mut dst_avx2 = vec![0xDEAD_BEEFu32; len];
                // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 support.
                unsafe {
                    blit_rgba_to_bgra_avx2(&mut dst_avx2, &src);
                }
                assert_eq!(dst_avx2, dst_scalar, "avx2 mismatch at len={len}");
            }
        }
    }

    #[test]
    fn headless_viewer_navigation_zoom_search_and_prefetch() {
        let pdf_bytes = make_three_page_pdf();
        let tmp = TempPdfFile::new("nav_search", &pdf_bytes);

        for &enable_prefetch in &[false, true] {
            let mut engine = ViewerEngine::open(&tmp.path, 1280, 720, enable_prefetch)
                .expect("ViewerEngine::open");
            assert_eq!(engine.page_count(), 3);
            assert_eq!(engine.current_page(), 0);
            assert_eq!(engine.input_mode(), InputMode::Normal);

            let mut fb = vec![0u32; 1280 * 720];
            let stats0 = engine.composite_frame(&mut fb, 1280, 720);
            assert!(stats0.tiles_drawn > 0);
            assert!(stats0.rss_kb > 0);

            // Second frame at identical viewport hits tile cache.
            let stats1 = engine.composite_frame(&mut fb, 1280, 720);
            assert!(stats1.cache_hits > stats0.cache_hits);

            // Scroll down (`j`) and back up (`k`).
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'j'),
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.scroll().1, 48.0);
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'k'),
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.scroll().1, 0.0);

            // Zoom `+`, `-`, `0`.
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Plus,
                mods: Modifiers::default(),
            }));
            assert!((engine.zoom() - 1.15).abs() < 1e-5);
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Minus,
                mods: Modifiers::default(),
            }));
            assert!((engine.zoom() - 1.0).abs() < 1e-5);
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'+'),
                mods: Modifiers::default(),
            }));
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'0'),
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.zoom(), 1.0);

            // Page jump `g` + "2" + Enter.
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'g'),
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.input_mode(), InputMode::PageJump);
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'2'),
                mods: Modifiers::default(),
            }));
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Enter,
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.input_mode(), InputMode::Normal);
            assert_eq!(engine.current_page(), 1);

            // Search Ctrl+F + "Needle" + Enter.
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'f'),
                mods: Modifiers {
                    ctrl: true,
                    shift: false,
                    alt: false,
                },
            }));
            assert_eq!(engine.input_mode(), InputMode::Search);
            for &ch in b"Needle" {
                assert!(engine.handle_event(WindowEvent::KeyDown {
                    key: Key::Char(ch),
                    mods: Modifiers::default(),
                }));
            }
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Enter,
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.input_mode(), InputMode::Normal);
            assert_eq!(engine.search_matches().len(), 2);
            assert_eq!(engine.active_match_index(), Some(0));
            assert_eq!(engine.current_page(), 0);

            // Render frame and verify yellow highlight tint is present inside match bbox.
            let _ = engine.composite_frame(&mut fb, 1280, 720);
            let m0 = engine.search_matches()[0];
            let qz = dequantize_zoom(quantize_zoom(engine.zoom()));
            let (mx0, my0, _w_pt, h_pt) = page_box_metrics(&engine.dl);
            let (sx, sy) = engine.scroll();
            let hx = (((m0.bbox[0] - mx0) * qz - sx) as usize).min(1279);
            let hy = (((h_pt - (m0.bbox[3] - my0)) * qz - sy) as usize).min(719);
            let hl_px = fb[hy * 1280 + hx];
            let [hb, hg, hr, ha] = hl_px.to_le_bytes();
            assert_eq!(ha, 0xFF);
            assert!(
                hr >= hg && hg > hb,
                "expected warm yellow tint, got B={hb} G={hg} R={hr}"
            );

            // Cycle forward `n` -> match 1 on page 2, then backward `N` -> match 0 on page 0.
            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'n'),
                mods: Modifiers::default(),
            }));
            assert_eq!(engine.active_match_index(), Some(1));
            assert_eq!(engine.current_page(), 2);

            assert!(engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'N'),
                mods: Modifiers {
                    ctrl: false,
                    shift: true,
                    alt: false,
                },
            }));
            assert_eq!(engine.active_match_index(), Some(0));
            assert_eq!(engine.current_page(), 0);

            // If prefetch is enabled, allow worker a brief moment and verify clean Drop.
            if enable_prefetch {
                sleep_ms(20);
                let _ = engine.composite_frame(&mut fb, 1280, 720);
                let (_hits, _misses, cached) = engine.tile_cache_stats();
                assert!(cached > 0);
            }

            assert!(!engine.handle_event(WindowEvent::KeyDown {
                key: Key::Char(b'q'),
                mods: Modifiers::default(),
            }));
            drop(engine);
        }
    }

    #[test]
    fn hud_overlay_paints_normal_search_and_page_jump() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 200 200] >>",
                ),
                (3, 0, b"<< /Type /Page /Parent 2 0 R >>"),
            ],
            1,
        );
        let tmp = TempPdfFile::new("hud_overlay", &pdf);
        let mut engine = ViewerEngine::open(&tmp.path, 800, 600, false).expect("engine");
        let mut fb = vec![0u32; 800 * 600];

        let _ = engine.composite_frame(&mut fb, 800, 600);
        let border_row = (600 - HUD_HEIGHT) * 800;
        assert_eq!(fb[border_row + 10], HUD_BORDER_NORMAL);
        assert!(fb[border_row + 800..].contains(&HUD_TEXT_RGB));

        assert!(engine.handle_event(WindowEvent::KeyDown {
            key: Key::Char(b'f'),
            mods: Modifiers {
                ctrl: true,
                shift: false,
                alt: false,
            },
        }));
        let _ = engine.composite_frame(&mut fb, 800, 600);
        assert_eq!(fb[border_row + 10], HUD_BORDER_ACTIVE);
        assert!(fb[border_row + 800..].contains(&HUD_ACCENT_RGB));

        assert!(engine.handle_event(WindowEvent::KeyDown {
            key: Key::Escape,
            mods: Modifiers::default(),
        }));
        assert!(engine.handle_event(WindowEvent::KeyDown {
            key: Key::Char(b'g'),
            mods: Modifiers::default(),
        }));
        let st = engine.composite_frame(&mut fb, 800, 600);
        assert_eq!(fb[border_row + 10], HUD_BORDER_ACTIVE);
        assert!(fb[border_row + 800..].contains(&HUD_ACCENT_RGB));
        assert!(st.frame_us < 5_500);
    }

    #[test]
    fn renders_dct_decode_jpeg_image_xobject_to_framebuffer() {
        // Minimal 8x8 baseline JPEG with DC=0, Cb=-1024, Cr=+1016 (bright red/orange).
        let mut jpeg_bytes = Vec::new();
        jpeg_bytes.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
        jpeg_bytes.extend_from_slice(&[1u8; 64]);
        jpeg_bytes.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 17, 8, 0, 8, 0, 8, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        jpeg_bytes.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 31, 0x00, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
            3, 4, 5, 6, 7, 8, 9, 10, 11,
        ]);
        jpeg_bytes.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        jpeg_bytes
            .extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);
        // Encode 3 DC values (per-component pred starts at 0):
        //   Y=0     (s=0  -> 0000, EOB=0)
        //   Cb=-1024 (s=11 -> 1011, 2047-1024=1023=01111111111, EOB=0)
        //   Cr=+1016 (s=10 -> 1010, 1111111000, EOB=0)
        let bit_str = "000001011011111111110101011111110000";
        let mut cur = 0u8;
        let mut nb = 0u8;
        for ch in bit_str.bytes() {
            cur = (cur << 1) | (ch - b'0');
            nb += 1;
            if nb == 8 {
                jpeg_bytes.push(cur);
                if cur == 0xFF {
                    jpeg_bytes.push(0x00);
                }
                cur = 0;
                nb = 0;
            }
        }
        if nb > 0 {
            let pad = 8 - nb;
            let b = (cur << pad) | ((1u8 << pad) - 1);
            jpeg_bytes.push(b);
            if b == 0xFF {
                jpeg_bytes.push(0x00);
            }
        }
        jpeg_bytes.extend_from_slice(&[0xFF, 0xD9]);

        let mut img_obj = format!(
            "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            jpeg_bytes.len()
        )
        .into_bytes();
        img_obj.extend_from_slice(&jpeg_bytes);
        img_obj.extend_from_slice(b"\nendstream");

        let content = b"q 100 0 0 100 10 10 cm /Im0 Do Q";
        let content_obj = format!("<< /Length {} >>\nstream\n", content.len())
            .into_bytes()
            .into_iter()
            .chain(content.iter().copied())
            .chain(b"\nendstream".iter().copied())
            .collect::<Vec<u8>>();

        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 200 200] >>",
                ),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
                ),
                (4, 0, &content_obj),
                (5, 0, &img_obj),
            ],
            1,
        );

        let tmp = TempPdfFile::new("dct_jpeg_xobj", &pdf);
        let mut engine = ViewerEngine::open(&tmp.path, 256, 256, false).expect("engine");
        let mut fb = vec![0u32; 256 * 256];
        let _ = engine.composite_frame(&mut fb, 256, 256);

        // Center of the 100x100 image drawn at x=[10,110], y=[90,190] in Y-down framebuffer coords.
        let px = fb[140 * 256 + 60];
        let [b, g, r, _a] = px.to_le_bytes();
        assert!(
            r > 230 && g < 100 && b < 25,
            "expected red-orange JPEG pixel, got rgb=({r},{g},{b})"
        );
    }

    #[test]
    fn dct_image_with_separation_colorspace_maps_tint() {
        // Minimal 8x8 1-component baseline JPEG with DC=0 (level-shifted to 128, tint ~= 0.5).
        let mut jpeg_bytes = Vec::new();
        jpeg_bytes.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00]);
        jpeg_bytes.extend_from_slice(&[1u8; 64]);
        jpeg_bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        jpeg_bytes.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        jpeg_bytes.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        jpeg_bytes.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        // DC=0 (symbol 0 -> bit 0), EOB (symbol 0 -> bit 0), padded with 1s.
        jpeg_bytes.push(0x3F);
        jpeg_bytes.extend_from_slice(&[0xFF, 0xD9]);

        // Separation tint transform: maps tint t in [0,1] to RGB (t, 0, 0) via Exponential (FunctionType 2).
        let img_obj = format!(
            "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace [/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 0 0] /N 1 >>] /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            jpeg_bytes.len()
        )
        .into_bytes()
        .into_iter()
        .chain(jpeg_bytes.iter().copied())
        .chain(b"\nendstream".iter().copied())
        .collect::<Vec<u8>>();

        let content = b"q 100 0 0 100 10 10 cm /Im0 Do Q";
        let content_obj = format!("<< /Length {} >>\nstream\n", content.len())
            .into_bytes()
            .into_iter()
            .chain(content.iter().copied())
            .chain(b"\nendstream".iter().copied())
            .collect::<Vec<u8>>();

        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 200 200] >>",
                ),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
                ),
                (4, 0, &content_obj),
                (5, 0, &img_obj),
            ],
            1,
        );

        let tmp = TempPdfFile::new("dct_jpeg_sep", &pdf);
        let mut engine = ViewerEngine::open(&tmp.path, 256, 256, false).expect("engine");
        let mut fb = vec![0u32; 256 * 256];
        let _ = engine.composite_frame(&mut fb, 256, 256);

        let px = fb[140 * 256 + 60];
        let [b, g, r, _a] = px.to_le_bytes();
        assert!(
            r > 100 && g < 10 && b < 10,
            "expected Separation red tint pixel, got rgb=({r},{g},{b})"
        );
    }

    #[test]
    fn arena_renderer_respects_rotation_and_dimensions() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 2 /Kids [3 0 R 4 0 R] /MediaBox [0 0 200 400] >>",
                ),
                (3, 0, b"<< /Type /Page /Parent 2 0 R >>"),
                (4, 0, b"<< /Type /Page /Parent 2 0 R /Rotate 90 >>"),
            ],
            1,
        );
        let tmp = TempPdfFile::new("arena_rot", &pdf);
        let (mut r, count) = ArenaRenderer::open(&tmp.path).expect("open");
        assert_eq!(count, 2);

        let p1 = r.render_page_rgb24(1, 200).expect("page 1");
        assert_eq!((p1.w_px, p1.h_px), (100, 200));
        assert_eq!(p1.rgb24.len(), 100 * 200 * 3);

        let p2 = r.render_page_rgb24(2, 200).expect("page 2 rotated 90");
        assert_eq!((p2.w_px, p2.h_px), (200, 100));
        assert_eq!(p2.rgb24.len(), 200 * 100 * 3);

        assert_eq!(
            r.render_page_rgb24(3, 200).err(),
            Some(PdfError::PageOutOfRange)
        );
    }

    #[test]
    fn compute_downsample_step_bounds_huge_image() {
        let step = compute_downsample_step(8100, 8100, MAX_SINGLE_IMAGE_BYTES);
        assert_eq!(step, 3);
        let dw = 8100u32.div_ceil(step) as usize;
        let dh = 8100u32.div_ceil(step) as usize;
        assert!(dw * dh * 4 <= MAX_SINGLE_IMAGE_BYTES);
        assert_eq!(compute_downsample_step(64, 64, MAX_SINGLE_IMAGE_BYTES), 1);
    }

    #[test]
    fn smask_overrides_color_key_mask() {
        // Minimal PDF with 1x1 red image having both `/Mask [255 255 0 0 0 0]` and an opaque `/SMask`.
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        let off1 = pdf.len();
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /Image /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask [255 255 0 0 0 0] /SMask 2 0 R /Length 3 >>\nstream\n\xFF\x00\x00\nendstream\nendobj\n",
        );
        let off2 = pdf.len();
        pdf.extend_from_slice(
            b"2 0 obj\n<< /Type /Image /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n\xFF\nendstream\nendobj\n",
        );
        let xref_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 3\n0000000000 65535 f \n{off1:010} 00000 n \n{off2:010} 00000 n \ntrailer\n<< /Size 3 >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );
        let xref = crate::pdf::XRefTable::parse(&pdf).expect("parse xref");
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).expect("arena");
        let mut dl = DisplayList::new();
        dl.images.push_ex(
            [0.0, 0.0, 1.0, 1.0],
            crate::display_list::StreamSpan {
                obj_num: 1,
                span: crate::Span::new(0, 0),
                width: 1,
                height: 1,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            0,
            crate::display_list::BlendMode::Normal,
            false,
            0xFF00_0000,
            false,
        );
        let mut imgs = Vec::new();
        decode_dl_images(&doc, &dl, &arena, &mut imgs);
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].pixels[0], rgba8(255, 0, 0, 255));
    }

    #[test]
    fn convert_cs_downsample_box_averages_block() {
        // 2x2 alternating black/white grayscale image with step=2 -> averages to mid-gray.
        let raw = [0u8, 255, 255, 0];
        let cs = crate::display_list::ResolvedCs::Gray;
        let px = convert_cs_image_to_rgba(&raw, 2, 2, 8, 2, &cs, None, None).expect("box avg");
        assert_eq!(px.len(), 1);
        let [r, g, b, a] = px[0].to_le_bytes();
        assert_eq!((r, g, b, a), (128, 128, 128, 255));
    }

    #[test]
    fn color_key_mask_zeros_matching_rgb_pixels() {
        let mut pixels = vec![rgba8(45, 213, 109, 255), rgba8(10, 20, 30, 255)];
        let mask = [(43, 47), (211, 215), (107, 111)];
        apply_color_key_mask_to_rgba(&mut pixels, &mask);
        assert_eq!(pixels[0].to_le_bytes()[3], 0);
        assert_eq!(pixels[1].to_le_bytes()[3], 255);
    }

    #[test]
    fn unmatte_rgba_recovers_original_color() {
        // Matte = 0.0 (black), original = 0.8 (204), alpha = 0.5 (128) -> premultiplied ~102.
        let (r, g, b) = unmatte_rgba_pixel(102, 51, 0, 128, &[0.0]);
        assert!((i32::from(r) - 203).abs() <= 2, "got r={r}");
        assert!((i32::from(g) - 102).abs() <= 2, "got g={g}");
        assert_eq!(b, 0);
        assert_eq!(unmatte_rgba_pixel(100, 100, 100, 0, &[0.0]), (0, 0, 0));
    }

    #[test]
    fn convert_raw_16bpc_rgb_and_invert() {
        let raw = [0x80u8, 0x00, 0xFF, 0xFF, 0x00, 0x00];
        let px =
            convert_raw_image_to_rgba(&raw, 1, 1, 16, ImageColorSpace::DeviceRgb, false, 0, false)
                .expect("16bpc rgb");
        assert_eq!(px, vec![rgba8(128, 255, 0, 255)]);

        let inv =
            convert_raw_image_to_rgba(&raw, 1, 1, 16, ImageColorSpace::DeviceRgb, false, 0, true)
                .expect("16bpc rgb inverted");
        assert_eq!(inv, vec![rgba8(127, 0, 255, 255)]);
    }

    #[test]
    fn convert_cs_4bpc_with_decode_and_color_key() {
        // 2x1 4-bpc RGB image: pixel0 = (15, 0, 15), pixel1 = (8, 8, 8) -> 3 bytes.
        let raw = [0xF0u8, 0xF8u8, 0x88u8];
        let cs = crate::display_list::ResolvedCs::Rgb;
        let mask = [(7, 9), (7, 9), (7, 9)];
        let px = convert_cs_image_to_rgba(
            &raw,
            2,
            1,
            4,
            1,
            &cs,
            Some(&[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]),
            Some(&mask),
        )
        .expect("4bpc cs");
        assert_eq!(px[0], rgba8(255, 0, 255, 255));
        assert_eq!(px[1].to_le_bytes()[3], 0);
    }
}
