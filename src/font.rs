//! Step 4: Zero-dependency TrueType/CFF font parser, ToUnicode CMap parser,
//! analytical 8-bit coverage glyph rasterizer, compact fallback vector font,
//! and bounded `GlyphAtlas`.

use std::sync::{Arc, OnceLock};

use crate::PdfError;
use crate::arena::PageArena;
use crate::display_list::FontEntry;
use crate::pdf::ObjRef;
use crate::pdf::object::{PdfDoc, ResolvedObj};
use crate::simd_lexer::{SimdLexer, Token};

// ---------------------------------------------------------------------------
// 1. Outline & Analytical 8-bit Coverage Rasterizer
// ---------------------------------------------------------------------------

/// Path segment describing a glyph outline in font design units (Y-up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutlineSeg {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// Reusable glyph outline container in font design units.
#[derive(Debug, Default, Clone)]
pub struct GlyphOutline {
    pub segs: Vec<OutlineSeg>,
    pub advance_units: f32,
    pub units_per_em: f32,
    pub bbox: [f32; 4],
}

/// Metrics for a rasterized 8-bit coverage glyph bitmap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterizedGlyph {
    pub width: u16,
    pub height: u16,
    pub bearing_x: i16,
    pub bearing_y: i16,
    pub advance_x: f32,
}

const MAX_RASTER_DIM: i32 = 256;
const MAX_FLATTEN_DEPTH: u8 = 8;
const FLATTEN_TOL_SQ: f32 = 0.25 * 0.25;
const CUBIC_TOL_SQ: f32 = (0.25 * 4.0 / 3.0) * (0.25 * 4.0 / 3.0);

#[inline]
fn push_edge(edges: &mut Vec<[f32; 4]>, x0: f32, y0: f32, x1: f32, y1: f32) {
    if (x0 - x1).abs() > 1e-6 || (y0 - y1).abs() > 1e-6 {
        edges.push([x0, y0, x1, y1]);
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_quad(
    edges: &mut Vec<[f32; 4]>,
    x0: f32,
    y0: f32,
    cx: f32,
    cy: f32,
    x1: f32,
    y1: f32,
    depth: u8,
) {
    let dx = cx - 0.5 * (x0 + x1);
    let dy = cy - 0.5 * (y0 + y1);
    if depth >= MAX_FLATTEN_DEPTH || dx * dx + dy * dy <= FLATTEN_TOL_SQ {
        push_edge(edges, x0, y0, x1, y1);
        return;
    }
    let m0x = 0.5 * (x0 + cx);
    let m0y = 0.5 * (y0 + cy);
    let m1x = 0.5 * (cx + x1);
    let m1y = 0.5 * (cy + y1);
    let mx = 0.5 * (m0x + m1x);
    let my = 0.5 * (m0y + m1y);
    flatten_quad(edges, x0, y0, m0x, m0y, mx, my, depth + 1);
    flatten_quad(edges, mx, my, m1x, m1y, x1, y1, depth + 1);
}

#[allow(clippy::too_many_arguments)]
fn flatten_cubic(
    edges: &mut Vec<[f32; 4]>,
    x0: f32,
    y0: f32,
    c1x: f32,
    c1y: f32,
    c2x: f32,
    c2y: f32,
    x1: f32,
    y1: f32,
    depth: u8,
) {
    let d1x = c1x - (x0 * (2.0 / 3.0) + x1 * (1.0 / 3.0));
    let d1y = c1y - (y0 * (2.0 / 3.0) + y1 * (1.0 / 3.0));
    let d2x = c2x - (x0 * (1.0 / 3.0) + x1 * (2.0 / 3.0));
    let d2y = c2y - (y0 * (1.0 / 3.0) + y1 * (2.0 / 3.0));
    let err_sq = (d1x * d1x + d1y * d1y).max(d2x * d2x + d2y * d2y);
    if depth >= MAX_FLATTEN_DEPTH || err_sq <= CUBIC_TOL_SQ {
        push_edge(edges, x0, y0, x1, y1);
        return;
    }
    let m01x = 0.5 * (x0 + c1x);
    let m01y = 0.5 * (y0 + c1y);
    let m12x = 0.5 * (c1x + c2x);
    let m12y = 0.5 * (c1y + c2y);
    let m23x = 0.5 * (c2x + x1);
    let m23y = 0.5 * (c2y + y1);
    let q0x = 0.5 * (m01x + m12x);
    let q0y = 0.5 * (m01y + m12y);
    let q1x = 0.5 * (m12x + m23x);
    let q1y = 0.5 * (m12y + m23y);
    let mx = 0.5 * (q0x + q1x);
    let my = 0.5 * (q0y + q1y);
    flatten_cubic(edges, x0, y0, m01x, m01y, q0x, q0y, mx, my, depth + 1);
    flatten_cubic(edges, mx, my, q1x, q1y, m23x, m23y, x1, y1, depth + 1);
}

/// Rasterizes `outline` at `scale_px` pixels per em into 8-bit alpha coverage (`out_alpha`).
///
/// Uses Y-down bitmap coordinates (`y_bmp = -y_font * scale`), adaptive curve flattening,
/// tight integer bounding box clamping (`<= 256x256`), and analytical signed vertical-area
/// accumulation under the non-zero winding rule.
pub fn rasterize_outline_to_alpha(
    outline: &GlyphOutline,
    scale_px: f32,
    out_alpha: &mut Vec<u8>,
) -> Option<RasterizedGlyph> {
    if !scale_px.is_finite() || scale_px <= 0.0 || outline.segs.is_empty() {
        return None;
    }

    let s = scale_px / outline.units_per_em.max(1.0);
    if !s.is_finite() || s <= 0.0 {
        return None;
    }

    let mut edges: Vec<[f32; 4]> = Vec::with_capacity(outline.segs.len().saturating_mul(2));
    let mut start_x = 0.0f32;
    let mut start_y = 0.0f32;
    let mut cur_x = 0.0f32;
    let mut cur_y = 0.0f32;
    let mut has_contour = false;

    for &seg in &outline.segs {
        match seg {
            OutlineSeg::MoveTo(x, y) => {
                if has_contour {
                    push_edge(&mut edges, cur_x, cur_y, start_x, start_y);
                }
                let bx = x * s;
                let by = -y * s;
                start_x = bx;
                start_y = by;
                cur_x = bx;
                cur_y = by;
                has_contour = true;
            }
            OutlineSeg::LineTo(x, y) => {
                let bx = x * s;
                let by = -y * s;
                if has_contour {
                    push_edge(&mut edges, cur_x, cur_y, bx, by);
                } else {
                    start_x = bx;
                    start_y = by;
                    has_contour = true;
                }
                cur_x = bx;
                cur_y = by;
            }
            OutlineSeg::QuadTo(cx, cy, x, y) => {
                let bcx = cx * s;
                let bcy = -cy * s;
                let bx = x * s;
                let by = -y * s;
                flatten_quad(&mut edges, cur_x, cur_y, bcx, bcy, bx, by, 0);
                cur_x = bx;
                cur_y = by;
                has_contour = true;
            }
            OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                let bc1x = c1x * s;
                let bc1y = -c1y * s;
                let bc2x = c2x * s;
                let bc2y = -c2y * s;
                let bx = x * s;
                let by = -y * s;
                flatten_cubic(&mut edges, cur_x, cur_y, bc1x, bc1y, bc2x, bc2y, bx, by, 0);
                cur_x = bx;
                cur_y = by;
                has_contour = true;
            }
            OutlineSeg::Close => {
                if has_contour {
                    push_edge(&mut edges, cur_x, cur_y, start_x, start_y);
                    cur_x = start_x;
                    cur_y = start_y;
                }
            }
        }
    }
    if has_contour {
        push_edge(&mut edges, cur_x, cur_y, start_x, start_y);
    }

    if edges.is_empty() {
        return None;
    }

    let mut min_xf = f32::INFINITY;
    let mut min_yf = f32::INFINITY;
    let mut max_xf = f32::NEG_INFINITY;
    let mut max_yf = f32::NEG_INFINITY;

    for e in &edges {
        if !e[0].is_finite() || !e[1].is_finite() || !e[2].is_finite() || !e[3].is_finite() {
            return None;
        }
        min_xf = min_xf.min(e[0]).min(e[2]);
        min_yf = min_yf.min(e[1]).min(e[3]);
        max_xf = max_xf.max(e[0]).max(e[2]);
        max_yf = max_yf.max(e[1]).max(e[3]);
    }

    // Reject outlines outside `i16` bearing bounds (also prevents `-i32::MIN` overflow & `f32` loss).
    if min_xf < f32::from(i16::MIN)
        || max_xf > f32::from(i16::MAX)
        || min_yf < f32::from(i16::MIN)
        || max_yf > f32::from(i16::MAX)
    {
        return None;
    }

    let min_x = min_xf.floor() as i32;
    let min_y = min_yf.floor() as i32;
    let max_x = max_xf.ceil() as i32;
    let max_y = max_yf.ceil() as i32;
    let width = max_x.saturating_sub(min_x);
    let height = max_y.saturating_sub(min_y);

    if width <= 0 || height <= 0 || width > MAX_RASTER_DIM || height > MAX_RASTER_DIM {
        return None;
    }
    let (Ok(_), Ok(_)) = (i16::try_from(min_x), i16::try_from(-min_y)) else {
        return None;
    };

    rasterize_edges_clean(
        &edges,
        min_x,
        min_y,
        width,
        height,
        outline.advance_units * s,
        out_alpha,
    )
}

fn rasterize_edges_clean(
    raw_edges: &[[f32; 4]],
    min_x: i32,
    min_y: i32,
    width: i32,
    height: i32,
    advance_x: f32,
    out_alpha: &mut Vec<u8>,
) -> Option<RasterizedGlyph> {
    let w = width as usize;
    let h = height as usize;
    let ox = min_x as f32;
    let oy = min_y as f32;

    let mut active: Vec<[f32; 5]> = Vec::with_capacity(raw_edges.len());
    for e in raw_edges {
        let mut x0 = e[0] - ox;
        let mut y0 = e[1] - oy;
        let mut x1 = e[2] - ox;
        let mut y1 = e[3] - oy;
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
        let inv_slope = (x1 - x0) / (y1 - y0);
        active.push([x0, y0, y1, inv_slope, dir]);
    }

    if active.is_empty() {
        return None;
    }

    out_alpha.clear();
    out_alpha.reserve(w * h);

    let mut area = [0.0f32; MAX_RASTER_DIM as usize];
    let mut cover = [0.0f32; MAX_RASTER_DIM as usize];

    for ry in 0..height {
        let winding_left = crate::rasterizer::accumulate_scanline_edges(
            &active,
            ry,
            width,
            &mut area[..w],
            &mut cover[..w],
        );

        let mut acc = winding_left;
        for x in 0..w {
            let val = (acc + area[x]).abs().min(1.0);
            acc += cover[x];
            out_alpha.push((val * 255.0 + 0.5) as u8);
        }
    }

    Some(RasterizedGlyph {
        width: w as u16,
        height: h as u16,
        bearing_x: min_x as i16,
        bearing_y: (-min_y) as i16,
        advance_x,
    })
}

// ---------------------------------------------------------------------------
// 2. Binary Readers & TrueType Parser
// ---------------------------------------------------------------------------

#[inline]
fn read_u16_be(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

#[inline]
fn read_i16_be(data: &[u8], off: usize) -> Option<i16> {
    read_u16_be(data, off).map(|v| v as i16)
}

#[inline]
fn read_u32_be(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn read_i32_be(data: &[u8], off: usize) -> Option<i32> {
    read_u32_be(data, off).map(|v| v as i32)
}

#[derive(Debug, Clone, Copy, Default)]
struct TableSpan {
    offset: u32,
    length: u32,
}

impl TableSpan {
    #[inline]
    fn slice(self, data: &[u8]) -> Option<&[u8]> {
        if self.length == 0 {
            return None;
        }
        let start = self.offset as usize;
        let end = start.checked_add(self.length as usize)?;
        data.get(start..end)
    }
}

/// Zero-dependency SFNT/TrueType font parser supporting simple & compound glyphs,
/// `cmap` formats 12, 4, and 0, `hmtx` horizontal metrics, and OpenType `OTTO` CFF tables.
#[derive(Debug, Clone)]
pub struct TrueTypeFont {
    data: Vec<u8>,
    #[allow(dead_code)]
    head: TableSpan,
    #[allow(dead_code)]
    maxp: TableSpan,
    loca: TableSpan,
    glyf: TableSpan,
    #[allow(dead_code)]
    hhea: TableSpan,
    hmtx: TableSpan,
    cmap: TableSpan,
    cff: Option<CffFont>,
    pub units_per_em: u16,
    pub index_to_loc_format: i16,
    pub num_glyphs: u16,
    pub num_h_metrics: u16,
}

const MAX_COMPOUND_DEPTH: u8 = 8;
const MAX_GLYPH_POINTS: usize = 32768;
const MAX_GLYPH_SEGMENTS: usize = 65536;
const MAX_COMPOUND_COMPONENTS: usize = 256;

impl TrueTypeFont {
    /// Parses an SFNT/TrueType (or `OTTO` OpenType CFF) font buffer with strict bounds checks.
    #[inline(never)]
    pub fn parse(bytes: &[u8]) -> Result<Self, PdfError> {
        if bytes.len() < 12 {
            return Err(PdfError::InvalidFont("sfnt header too short"));
        }
        let tag = &bytes[0..4];
        let is_sfnt = tag == [0x00, 0x01, 0x00, 0x00] || tag == b"true" || tag == b"OTTO";
        if !is_sfnt {
            return Err(PdfError::InvalidFont("unsupported sfnt signature"));
        }

        let num_tables = read_u16_be(bytes, 4).ok_or(PdfError::InvalidFont("missing numTables"))?;
        let dir_end = 12usize
            .checked_add(usize::from(num_tables) * 16)
            .ok_or(PdfError::InvalidFont("table directory overflow"))?;
        if dir_end > bytes.len() {
            return Err(PdfError::InvalidFont("truncated sfnt table directory"));
        }

        let mut head = TableSpan::default();
        let mut maxp = TableSpan::default();
        let mut loca = TableSpan::default();
        let mut glyf = TableSpan::default();
        let mut hhea = TableSpan::default();
        let mut hmtx = TableSpan::default();
        let mut cmap = TableSpan::default();
        let mut cff_span = TableSpan::default();

        for i in 0..usize::from(num_tables) {
            let rec = 12 + i * 16;
            let t_tag = &bytes[rec..rec + 4];
            let offset =
                read_u32_be(bytes, rec + 8).ok_or(PdfError::InvalidFont("table offset"))?;
            let length =
                read_u32_be(bytes, rec + 12).ok_or(PdfError::InvalidFont("table length"))?;
            let end = (offset as usize)
                .checked_add(length as usize)
                .ok_or(PdfError::InvalidFont("table range overflow"))?;
            if end > bytes.len() {
                return Err(PdfError::InvalidFont("table out of bounds"));
            }
            let span = TableSpan { offset, length };
            match t_tag {
                b"head" => head = span,
                b"maxp" => maxp = span,
                b"loca" => loca = span,
                b"glyf" => glyf = span,
                b"hhea" => hhea = span,
                b"hmtx" => hmtx = span,
                b"cmap" => cmap = span,
                b"CFF " => cff_span = span,
                _ => {}
            }
        }

        let head_bytes = head
            .slice(bytes)
            .ok_or(PdfError::InvalidFont("missing head table"))?;
        if head_bytes.len() < 54 {
            return Err(PdfError::InvalidFont("truncated head table"));
        }
        let units_per_em =
            read_u16_be(head_bytes, 18).ok_or(PdfError::InvalidFont("head unitsPerEm"))?;
        if units_per_em == 0 {
            return Err(PdfError::InvalidFont("zero unitsPerEm"));
        }
        let index_to_loc_format =
            read_i16_be(head_bytes, 50).ok_or(PdfError::InvalidFont("head indexToLocFormat"))?;

        let maxp_bytes = maxp
            .slice(bytes)
            .ok_or(PdfError::InvalidFont("missing maxp table"))?;
        let num_glyphs =
            read_u16_be(maxp_bytes, 4).ok_or(PdfError::InvalidFont("maxp numGlyphs"))?;

        let hhea_bytes = hhea
            .slice(bytes)
            .ok_or(PdfError::InvalidFont("missing hhea table"))?;
        if hhea_bytes.len() < 36 {
            return Err(PdfError::InvalidFont("truncated hhea table"));
        }
        let num_h_metrics =
            read_u16_be(hhea_bytes, 34).ok_or(PdfError::InvalidFont("hhea numberOfHMetrics"))?;

        let cff = if let Some(cff_bytes) = cff_span.slice(bytes) {
            Some(CffFont::parse(cff_bytes)?)
        } else {
            None
        };

        if cff.is_none() {
            if loca.length == 0 || glyf.length == 0 {
                return Err(PdfError::InvalidFont("missing loca/glyf tables"));
            }
            if index_to_loc_format != 0 && index_to_loc_format != 1 {
                return Err(PdfError::InvalidFont("invalid indexToLocFormat"));
            }
        }

        Ok(Self {
            data: bytes.to_vec(),
            head,
            maxp,
            loca,
            glyf,
            hhea,
            hmtx,
            cmap,
            cff,
            units_per_em,
            index_to_loc_format,
            num_glyphs,
            num_h_metrics,
        })
    }

    /// Maps a Unicode scalar code point to a TrueType glyph ID (`cmap` Format 12 > 4 > 0).
    pub fn map_char(&self, code: u32) -> Option<u16> {
        let cmap = self.cmap.slice(&self.data)?;
        let num_tables = read_u16_be(cmap, 2)?;
        let mut best_fmt12: Option<usize> = None;
        let mut best_fmt4: Option<usize> = None;
        let mut best_fmt0: Option<usize> = None;

        for i in 0..usize::from(num_tables) {
            let rec = 4 + i * 8;
            let (Some(plat), Some(enc), Some(sub_off_u32)) = (
                read_u16_be(cmap, rec),
                read_u16_be(cmap, rec + 2),
                read_u32_be(cmap, rec + 4),
            ) else {
                continue;
            };
            let sub_off = sub_off_u32 as usize;
            let Some(fmt) = read_u16_be(cmap, sub_off) else {
                continue;
            };
            let is_unicode = plat == 0 || (plat == 3 && (enc == 1 || enc == 10));
            match fmt {
                12 if is_unicode || best_fmt12.is_none() => best_fmt12 = Some(sub_off),
                4 if is_unicode || best_fmt4.is_none() => best_fmt4 = Some(sub_off),
                0 if best_fmt0.is_none() => best_fmt0 = Some(sub_off),
                _ => {}
            }
        }

        if let Some(off) = best_fmt12
            && let Some(gid) = Self::cmap_fmt12(cmap, off, code)
        {
            return Some(gid);
        }
        if let Some(off) = best_fmt4
            && let Some(gid) = Self::cmap_fmt4(cmap, off, code)
        {
            return Some(gid);
        }
        if let Some(off) = best_fmt0
            && code < 256
        {
            let gid = u16::from(*cmap.get(off.checked_add(6 + code as usize)?)?);
            return if gid == 0 { None } else { Some(gid) };
        }
        None
    }

    fn cmap_fmt12(cmap: &[u8], off: usize, code: u32) -> Option<u16> {
        let num_groups = read_u32_be(cmap, off.checked_add(12)?)? as usize;
        let groups_base = off.checked_add(16)?;
        let groups_end = groups_base.checked_add(num_groups.checked_mul(12)?)?;
        if groups_end > cmap.len() || num_groups == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = num_groups;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = groups_base + mid * 12;
            let start = read_u32_be(cmap, rec)?;
            let end = read_u32_be(cmap, rec + 4)?;
            if code < start {
                hi = mid;
            } else if code > end {
                lo = mid + 1;
            } else {
                let start_gid = read_u32_be(cmap, rec + 8)?;
                let gid = start_gid.checked_add(code - start)?;
                let gid16 = u16::try_from(gid).ok()?;
                return if gid16 == 0 { None } else { Some(gid16) };
            }
        }
        None
    }

    fn cmap_fmt4(cmap: &[u8], off: usize, code: u32) -> Option<u16> {
        let code16 = u16::try_from(code).ok()?;
        let seg_count_x2 = read_u16_be(cmap, off.checked_add(6)?)? as usize;
        let seg_count = seg_count_x2 / 2;
        if seg_count == 0 {
            return None;
        }
        let end_off = off.checked_add(14)?;
        let start_off = end_off.checked_add(seg_count * 2 + 2)?;
        let delta_off = start_off.checked_add(seg_count * 2)?;
        let range_off = delta_off.checked_add(seg_count * 2)?;
        if range_off.checked_add(seg_count * 2)? > cmap.len() {
            return None;
        }

        let mut lo = 0usize;
        let mut hi = seg_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let end_code = read_u16_be(cmap, end_off + mid * 2)?;
            if end_code < code16 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= seg_count {
            return None;
        }
        let start_code = read_u16_be(cmap, start_off + lo * 2)?;
        if code16 < start_code {
            return None;
        }
        let id_delta = read_i16_be(cmap, delta_off + lo * 2)?;
        let id_range_off = read_u16_be(cmap, range_off + lo * 2)?;
        let gid = if id_range_off == 0 {
            code16.wrapping_add(id_delta as u16)
        } else {
            let entry_pos = range_off + lo * 2;
            let glyph_idx_off = entry_pos
                .checked_add(usize::from(id_range_off))?
                .checked_add(usize::from(code16 - start_code) * 2)?;
            let raw_gid = read_u16_be(cmap, glyph_idx_off)?;
            if raw_gid == 0 {
                0
            } else {
                raw_gid.wrapping_add(id_delta as u16)
            }
        };
        if gid == 0 { None } else { Some(gid) }
    }

    /// Reads the horizontal advance width in font design units for `gid`.
    pub fn advance_units(&self, gid: u16) -> f32 {
        let Some(hmtx) = self.hmtx.slice(&self.data) else {
            return f32::from(self.units_per_em) * 0.5;
        };
        if self.num_h_metrics == 0 {
            return f32::from(self.units_per_em) * 0.5;
        }
        let idx = gid.min(self.num_h_metrics - 1) as usize;
        read_u16_be(hmtx, idx * 4)
            .map(f32::from)
            .unwrap_or_else(|| f32::from(self.units_per_em) * 0.5)
    }

    /// Extracts the outline for `gid` into `out` (clearing previous segments).
    pub fn glyph_outline(&self, gid: u16, out: &mut GlyphOutline) -> bool {
        out.segs.clear();
        out.units_per_em = f32::from(self.units_per_em);
        out.advance_units = self.advance_units(gid);
        out.bbox = [0.0; 4];

        if let Some(cff) = &self.cff {
            let adv = out.advance_units;
            let ok = cff.glyph_outline(gid, out);
            out.units_per_em = f32::from(self.units_per_em);
            if self.hmtx.length > 0 {
                out.advance_units = adv;
            }
            return ok;
        }

        if gid >= self.num_glyphs {
            return false;
        }

        let mut pts_buf = Vec::new();
        let mut flags_buf = Vec::new();
        self.decode_glyph_recursive(gid, out, &mut pts_buf, &mut flags_buf, 0, true)
    }

    fn glyph_byte_range(&self, gid: u16) -> Option<(usize, usize)> {
        let loca = self.loca.slice(&self.data)?;
        let idx = usize::from(gid);
        let (start, end) = if self.index_to_loc_format == 0 {
            let s = usize::from(read_u16_be(loca, idx * 2)?) * 2;
            let e = usize::from(read_u16_be(loca, idx * 2 + 2)?) * 2;
            (s, e)
        } else {
            let s = read_u32_be(loca, idx * 4)? as usize;
            let e = read_u32_be(loca, idx * 4 + 4)? as usize;
            (s, e)
        };
        if end < start {
            return None;
        }
        Some((start, end))
    }

    fn decode_glyph_recursive(
        &self,
        gid: u16,
        out: &mut GlyphOutline,
        pts: &mut Vec<(f32, f32)>,
        flags: &mut Vec<u8>,
        depth: u8,
        is_root: bool,
    ) -> bool {
        if depth > MAX_COMPOUND_DEPTH || gid >= self.num_glyphs {
            return false;
        }
        let Some((start, end)) = self.glyph_byte_range(gid) else {
            return false;
        };
        if start == end {
            return true;
        }
        let Some(glyf) = self.glyf.slice(&self.data) else {
            return false;
        };
        let Some(g) = glyf.get(start..end) else {
            return false;
        };
        if g.len() < 10 {
            return false;
        }

        let num_contours = read_i16_be(g, 0).unwrap_or(0);
        if is_root {
            let x_min = f32::from(read_i16_be(g, 2).unwrap_or(0));
            let y_min = f32::from(read_i16_be(g, 4).unwrap_or(0));
            let x_max = f32::from(read_i16_be(g, 6).unwrap_or(0));
            let y_max = f32::from(read_i16_be(g, 8).unwrap_or(0));
            out.bbox = [x_min, y_min, x_max, y_max];
        }

        if num_contours == 0 {
            return true;
        }
        if num_contours > 0 {
            return Self::decode_simple_glyph(g, num_contours as usize, out, pts, flags);
        }

        // Compound glyph
        let mut cur = 10usize;
        let mut comp_count = 0usize;
        loop {
            if comp_count >= MAX_COMPOUND_COMPONENTS || out.segs.len() >= MAX_GLYPH_SEGMENTS {
                return false;
            }
            comp_count += 1;
            let Some(c_flags) = read_u16_be(g, cur) else {
                return false;
            };
            let Some(comp_gid) = read_u16_be(g, cur + 2) else {
                return false;
            };
            cur += 4;

            let (arg1, arg2) = if (c_flags & 0x0001) != 0 {
                let Some(a1) = read_i16_be(g, cur) else {
                    return false;
                };
                let Some(a2) = read_i16_be(g, cur + 2) else {
                    return false;
                };
                cur += 4;
                (i32::from(a1), i32::from(a2))
            } else {
                let Some(&b1) = g.get(cur) else {
                    return false;
                };
                let Some(&b2) = g.get(cur + 1) else {
                    return false;
                };
                cur += 2;
                (i32::from(b1 as i8), i32::from(b2 as i8))
            };

            let (dx, dy) = if (c_flags & 0x0002) != 0 {
                (arg1 as f32, arg2 as f32)
            } else {
                (0.0, 0.0)
            };

            let (mut a, mut b, mut c, mut d) = (1.0f32, 0.0f32, 0.0f32, 1.0f32);
            if (c_flags & 0x0008) != 0 {
                let Some(s) = read_i16_be(g, cur) else {
                    return false;
                };
                cur += 2;
                let sf = f32::from(s) / 16384.0;
                a = sf;
                d = sf;
            } else if (c_flags & 0x0040) != 0 {
                let Some(sx) = read_i16_be(g, cur) else {
                    return false;
                };
                let Some(sy) = read_i16_be(g, cur + 2) else {
                    return false;
                };
                cur += 4;
                a = f32::from(sx) / 16384.0;
                d = f32::from(sy) / 16384.0;
            } else if (c_flags & 0x0080) != 0 {
                let Some(m0) = read_i16_be(g, cur) else {
                    return false;
                };
                let Some(m1) = read_i16_be(g, cur + 2) else {
                    return false;
                };
                let Some(m2) = read_i16_be(g, cur + 4) else {
                    return false;
                };
                let Some(m3) = read_i16_be(g, cur + 6) else {
                    return false;
                };
                cur += 8;
                a = f32::from(m0) / 16384.0;
                b = f32::from(m1) / 16384.0;
                c = f32::from(m2) / 16384.0;
                d = f32::from(m3) / 16384.0;
            }

            let seg_start = out.segs.len();
            if seg_start >= MAX_GLYPH_SEGMENTS
                || !self.decode_glyph_recursive(comp_gid, out, pts, flags, depth + 1, false)
                || out.segs.len() > MAX_GLYPH_SEGMENTS
            {
                return false;
            }
            for seg in &mut out.segs[seg_start..] {
                match seg {
                    OutlineSeg::MoveTo(x, y) | OutlineSeg::LineTo(x, y) => {
                        let (nx, ny) = (a * *x + c * *y + dx, b * *x + d * *y + dy);
                        *x = nx;
                        *y = ny;
                    }
                    OutlineSeg::QuadTo(cx, cy, x, y) => {
                        let (ncx, ncy) = (a * *cx + c * *cy + dx, b * *cx + d * *cy + dy);
                        let (nx, ny) = (a * *x + c * *y + dx, b * *x + d * *y + dy);
                        *cx = ncx;
                        *cy = ncy;
                        *x = nx;
                        *y = ny;
                    }
                    OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                        let (n1x, n1y) = (a * *c1x + c * *c1y + dx, b * *c1x + d * *c1y + dy);
                        let (n2x, n2y) = (a * *c2x + c * *c2y + dx, b * *c2x + d * *c2y + dy);
                        let (nx, ny) = (a * *x + c * *y + dx, b * *x + d * *y + dy);
                        *c1x = n1x;
                        *c1y = n1y;
                        *c2x = n2x;
                        *c2y = n2y;
                        *x = nx;
                        *y = ny;
                    }
                    OutlineSeg::Close => {}
                }
            }

            if (c_flags & 0x0020) == 0 {
                break;
            }
        }

        true
    }

    fn decode_simple_glyph(
        g: &[u8],
        n_contours: usize,
        out: &mut GlyphOutline,
        pts: &mut Vec<(f32, f32)>,
        flags: &mut Vec<u8>,
    ) -> bool {
        let end_pts_end = 10 + n_contours * 2;
        if end_pts_end + 2 > g.len() {
            return false;
        }
        let mut prev_end = 0u16;
        for i in 0..n_contours {
            let ep = read_u16_be(g, 10 + i * 2).unwrap_or(0);
            if i > 0 && ep < prev_end {
                return false;
            }
            prev_end = ep;
        }
        let n_points = usize::from(prev_end) + 1;
        if n_points > MAX_GLYPH_POINTS {
            return false;
        }

        let instr_len = usize::from(read_u16_be(g, end_pts_end).unwrap_or(0));
        let mut cur = match end_pts_end.checked_add(2 + instr_len) {
            Some(c) if c <= g.len() => c,
            _ => return false,
        };

        flags.clear();
        flags.reserve(n_points);
        while flags.len() < n_points {
            let Some(&f) = g.get(cur) else {
                return false;
            };
            cur += 1;
            flags.push(f);
            if (f & 0x08) != 0 {
                let Some(&rep) = g.get(cur) else {
                    return false;
                };
                cur += 1;
                let count = usize::from(rep);
                if flags.len() + count > n_points {
                    return false;
                }
                flags.resize(flags.len() + count, f);
            }
        }

        pts.clear();
        pts.resize(n_points, (0.0, 0.0));

        let mut x = 0i32;
        for (pt, &f) in pts.iter_mut().zip(flags.iter()) {
            let dx = if (f & 0x02) != 0 {
                let Some(&b) = g.get(cur) else {
                    return false;
                };
                cur += 1;
                if (f & 0x10) != 0 {
                    i32::from(b)
                } else {
                    -i32::from(b)
                }
            } else if (f & 0x10) == 0 {
                let Some(d) = read_i16_be(g, cur) else {
                    return false;
                };
                cur += 2;
                i32::from(d)
            } else {
                0
            };
            x += dx;
            pt.0 = x as f32;
        }

        let mut y = 0i32;
        for (pt, &f) in pts.iter_mut().zip(flags.iter()) {
            let dy = if (f & 0x04) != 0 {
                let Some(&b) = g.get(cur) else {
                    return false;
                };
                cur += 1;
                if (f & 0x20) != 0 {
                    i32::from(b)
                } else {
                    -i32::from(b)
                }
            } else if (f & 0x20) == 0 {
                let Some(d) = read_i16_be(g, cur) else {
                    return false;
                };
                cur += 2;
                i32::from(d)
            } else {
                0
            };
            y += dy;
            pt.1 = y as f32;
        }

        let mut contour_start = 0usize;
        for i in 0..n_contours {
            let contour_end = usize::from(read_u16_be(g, 10 + i * 2).unwrap_or(0));
            if contour_end < contour_start || contour_end >= n_points {
                return false;
            }
            Self::emit_contour(
                &pts[contour_start..=contour_end],
                &flags[contour_start..=contour_end],
                out,
            );
            contour_start = contour_end + 1;
        }

        true
    }

    fn emit_contour(cpts: &[(f32, f32)], cflags: &[u8], out: &mut GlyphOutline) {
        let len = cpts.len();
        if len == 0 {
            return;
        }
        let on = |idx: usize| (cflags[idx] & 0x01) != 0;
        let p = |idx: usize| cpts[idx];

        let (start, first_idx, mut pending_off): ((f32, f32), usize, Option<(f32, f32)>) = if on(0)
        {
            (p(0), 1, None)
        } else if on(len - 1) {
            (p(len - 1), 0, None)
        } else {
            let a = p(len - 1);
            let b = p(0);
            ((0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1)), 1, Some(b))
        };

        out.segs.push(OutlineSeg::MoveTo(start.0, start.1));

        let end_idx = if on(0) || !on(len - 1) { len } else { len - 1 };
        for idx in first_idx..end_idx {
            let cur = p(idx);
            if on(idx) {
                if let Some(ctrl) = pending_off.take() {
                    out.segs
                        .push(OutlineSeg::QuadTo(ctrl.0, ctrl.1, cur.0, cur.1));
                } else {
                    out.segs.push(OutlineSeg::LineTo(cur.0, cur.1));
                }
            } else if let Some(ctrl) = pending_off {
                let mx = 0.5 * (ctrl.0 + cur.0);
                let my = 0.5 * (ctrl.1 + cur.1);
                out.segs.push(OutlineSeg::QuadTo(ctrl.0, ctrl.1, mx, my));
                pending_off = Some(cur);
            } else {
                pending_off = Some(cur);
            }
        }

        if let Some(ctrl) = pending_off {
            out.segs
                .push(OutlineSeg::QuadTo(ctrl.0, ctrl.1, start.0, start.1));
        }
        out.segs.push(OutlineSeg::Close);
    }
}

// ---------------------------------------------------------------------------
// 3. CFF / Type 1C Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct CffIndex {
    data_start: u32,
    off_table_start: u32,
    count: u16,
    off_size: u8,
}

impl CffIndex {
    fn parse(data: &[u8], pos: usize) -> Result<(Self, usize), PdfError> {
        let count = read_u16_be(data, pos).ok_or(PdfError::InvalidFont("cff index count"))?;
        if count == 0 {
            return Ok((Self::default(), pos + 2));
        }
        let off_size = *data
            .get(pos + 2)
            .ok_or(PdfError::InvalidFont("cff index offSize"))?;
        if !(1..=4).contains(&off_size) {
            return Err(PdfError::InvalidFont("invalid cff offSize"));
        }
        let off_table_start = pos + 3;
        let num_offs = usize::from(count) + 1;
        let off_table_bytes = num_offs * usize::from(off_size);
        let data_base = off_table_start
            .checked_add(off_table_bytes)
            .ok_or(PdfError::InvalidFont("cff index overflow"))?;
        if data_base > data.len() {
            return Err(PdfError::InvalidFont("truncated cff index"));
        }

        let first_off = read_cff_off(data, off_table_start, off_size)?;
        let last_off = read_cff_off(
            data,
            off_table_start + usize::from(count) * usize::from(off_size),
            off_size,
        )?;
        if first_off != 1 || last_off < first_off {
            return Err(PdfError::InvalidFont("invalid cff index offsets"));
        }
        let end = data_base
            .checked_add(last_off - 1)
            .ok_or(PdfError::InvalidFont("cff index data overflow"))?;
        if end > data.len() {
            return Err(PdfError::InvalidFont("cff index data out of bounds"));
        }

        Ok((
            Self {
                data_start: data_base as u32,
                off_table_start: off_table_start as u32,
                count,
                off_size,
            },
            end,
        ))
    }

    fn get<'a>(&self, data: &'a [u8], idx: u16) -> Option<&'a [u8]> {
        if idx >= self.count {
            return None;
        }
        let step = usize::from(self.off_size);
        let o0 = read_cff_off(
            data,
            self.off_table_start as usize + usize::from(idx) * step,
            self.off_size,
        )
        .ok()?;
        let o1 = read_cff_off(
            data,
            self.off_table_start as usize + (usize::from(idx) + 1) * step,
            self.off_size,
        )
        .ok()?;
        if o1 < o0 || o0 == 0 {
            return None;
        }
        let base = self.data_start as usize;
        data.get(base + o0 - 1..base + o1 - 1)
    }
}

#[inline]
fn read_cff_off(data: &[u8], pos: usize, off_size: u8) -> Result<usize, PdfError> {
    let n = usize::from(off_size);
    let bytes = data
        .get(pos..pos + n)
        .ok_or(PdfError::InvalidFont("cff offset oob"))?;
    let mut v = 0usize;
    for &b in bytes {
        v = (v << 8) | usize::from(b);
    }
    Ok(v)
}

const MAX_CS_STACK: usize = 48;
const MAX_SUBR_DEPTH: usize = 10;

/// Zero-dependency CFF v1 / Type 2 CharString font parser.
#[derive(Debug, Clone)]
pub struct CffFont {
    data: Vec<u8>,
    charstrings: CffIndex,
    global_subrs: CffIndex,
    local_subrs: CffIndex,
    pub units_per_em: f32,
    pub default_width_x: f32,
    pub nominal_width_x: f32,
}

#[derive(Default)]
struct CffDictValues {
    charstrings_off: Option<usize>,
    private_range: Option<(usize, usize)>,
    units_per_em: Option<f32>,
    subrs_rel: Option<usize>,
    default_width_x: f32,
    nominal_width_x: f32,
}

impl CffFont {
    /// Parses a CFF v1 font stream (`/FontFile3` or SFNT `CFF ` table).
    #[inline(never)]
    pub fn parse(bytes: &[u8]) -> Result<Self, PdfError> {
        if bytes.len() < 4 {
            return Err(PdfError::InvalidFont("cff header too short"));
        }
        let major = bytes[0];
        let hdr_size = usize::from(bytes[2]);
        let off_size = bytes[3];
        if major != 1 || hdr_size < 4 || hdr_size > bytes.len() || !(1..=4).contains(&off_size) {
            return Err(PdfError::InvalidFont("invalid cff header"));
        }

        let (names, pos) = CffIndex::parse(bytes, hdr_size)?;
        if names.count == 0 {
            return Err(PdfError::InvalidFont("empty cff name index"));
        }
        let (top_dicts, pos) = CffIndex::parse(bytes, pos)?;
        let top_dict = top_dicts
            .get(bytes, 0)
            .ok_or(PdfError::InvalidFont("missing cff top dict"))?;
        let (_strings, pos) = CffIndex::parse(bytes, pos)?;
        let (global_subrs, _pos) = CffIndex::parse(bytes, pos)?;

        let top_vals = parse_cff_dict(top_dict, false)?;
        let units_per_em = top_vals.units_per_em.unwrap_or(1000.0);
        let cs_off = top_vals
            .charstrings_off
            .ok_or(PdfError::InvalidFont("cff missing CharStrings"))?;
        let (charstrings, _) = CffIndex::parse(bytes, cs_off)?;

        let mut local_subrs = CffIndex::default();
        let mut default_width_x = 0.0f32;
        let mut nominal_width_x = 0.0f32;

        if let Some((priv_size, priv_off)) = top_vals.private_range
            && priv_size > 0
        {
            let priv_end = priv_off
                .checked_add(priv_size)
                .ok_or(PdfError::InvalidFont("cff private dict overflow"))?;
            let priv_bytes = bytes
                .get(priv_off..priv_end)
                .ok_or(PdfError::InvalidFont("cff private dict oob"))?;
            let priv_vals = parse_cff_dict(priv_bytes, true)?;
            default_width_x = priv_vals.default_width_x;
            nominal_width_x = priv_vals.nominal_width_x;
            if let Some(rel) = priv_vals.subrs_rel {
                let abs_subrs = priv_off
                    .checked_add(rel)
                    .ok_or(PdfError::InvalidFont("cff subrs overflow"))?;
                let (subrs, _) = CffIndex::parse(bytes, abs_subrs)?;
                local_subrs = subrs;
            }
        }

        Ok(Self {
            data: bytes.to_vec(),
            charstrings,
            global_subrs,
            local_subrs,
            units_per_em,
            default_width_x,
            nominal_width_x,
        })
    }

    /// Returns the number of glyphs in the CFF CharStrings INDEX.
    #[inline]
    pub const fn num_glyphs(&self) -> u16 {
        self.charstrings.count
    }

    /// Executes the Type 2 CharString for `gid`, populating `out`.
    pub fn glyph_outline(&self, gid: u16, out: &mut GlyphOutline) -> bool {
        out.segs.clear();
        out.units_per_em = self.units_per_em;
        out.advance_units = self.default_width_x;
        out.bbox = [0.0; 4];

        let Some(cs) = self.charstrings.get(&self.data, gid) else {
            return false;
        };

        let mut vm = Type2Vm {
            cff: self,
            stack: [0.0; MAX_CS_STACK],
            sp: 0,
            x: 0.0,
            y: 0.0,
            stem_count: 0,
            has_width: false,
            width: self.default_width_x,
            in_subpath: false,
            finished: false,
        };
        if !vm.exec(cs, 0, out) {
            return false;
        }
        if vm.in_subpath {
            out.segs.push(OutlineSeg::Close);
        }
        out.advance_units = vm.width;
        true
    }
}

fn parse_cff_dict(dict: &[u8], is_private: bool) -> Result<CffDictValues, PdfError> {
    let mut out = CffDictValues::default();
    let mut stack = [0.0f64; MAX_CS_STACK];
    let mut sp = 0usize;
    let mut i = 0usize;

    while i < dict.len() {
        let b0 = dict[i];
        if b0 <= 21 {
            let op = if b0 == 12 {
                i += 1;
                let b1 = *dict.get(i).ok_or(PdfError::InvalidFont("cff dict esc"))?;
                i += 1;
                0x0C00 | u16::from(b1)
            } else {
                i += 1;
                u16::from(b0)
            };
            let args = &stack[..sp];
            if is_private {
                match op {
                    19 => {
                        if let Some(&v) = args.first()
                            && v >= 0.0
                        {
                            out.subrs_rel = Some(v as usize);
                        }
                    }
                    20 => {
                        if let Some(&v) = args.first() {
                            out.default_width_x = v as f32;
                        }
                    }
                    21 => {
                        if let Some(&v) = args.first() {
                            out.nominal_width_x = v as f32;
                        }
                    }
                    _ => {}
                }
            } else {
                match op {
                    17 => {
                        if let Some(&v) = args.first()
                            && v >= 0.0
                        {
                            out.charstrings_off = Some(v as usize);
                        }
                    }
                    18 => {
                        if args.len() >= 2 && args[0] >= 0.0 && args[1] >= 0.0 {
                            out.private_range = Some((args[0] as usize, args[1] as usize));
                        }
                    }
                    0x0C07 if !args.is_empty() && args[0].abs() > 1e-9 => {
                        let upm = (1.0 / args[0].abs()) as f32;
                        if upm.is_finite() && upm > 0.0 {
                            out.units_per_em = Some(upm);
                        }
                    }
                    _ => {}
                }
            }
            sp = 0;
        } else if b0 == 28 {
            let v = read_i16_be(dict, i + 1).ok_or(PdfError::InvalidFont("cff dict i16"))?;
            i += 3;
            if sp < MAX_CS_STACK {
                stack[sp] = f64::from(v);
                sp += 1;
            }
        } else if b0 == 29 {
            let v = read_i32_be(dict, i + 1).ok_or(PdfError::InvalidFont("cff dict i32"))?;
            i += 5;
            if sp < MAX_CS_STACK {
                stack[sp] = f64::from(v);
                sp += 1;
            }
        } else if b0 == 30 {
            i += 1;
            let (val, consumed) = parse_cff_bcd(&dict[i..])?;
            i += consumed;
            if sp < MAX_CS_STACK {
                stack[sp] = val;
                sp += 1;
            }
        } else if (32..=246).contains(&b0) {
            i += 1;
            if sp < MAX_CS_STACK {
                stack[sp] = f64::from(i32::from(b0) - 139);
                sp += 1;
            }
        } else if (247..=250).contains(&b0) {
            let b1 = *dict
                .get(i + 1)
                .ok_or(PdfError::InvalidFont("cff dict num"))?;
            i += 2;
            if sp < MAX_CS_STACK {
                stack[sp] = f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108);
                sp += 1;
            }
        } else if (251..=254).contains(&b0) {
            let b1 = *dict
                .get(i + 1)
                .ok_or(PdfError::InvalidFont("cff dict num"))?;
            i += 2;
            if sp < MAX_CS_STACK {
                stack[sp] = f64::from(-((i32::from(b0) - 251) * 256) - i32::from(b1) - 108);
                sp += 1;
            }
        } else {
            return Err(PdfError::InvalidFont("invalid cff dict byte"));
        }
    }
    Ok(out)
}

const CFF_POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

fn parse_cff_bcd(bytes: &[u8]) -> Result<(f64, usize), PdfError> {
    let mut neg = false;
    let mut mantissa: u64 = 0;
    let mut sig_digits: u32 = 0;
    let mut frac_digits: i32 = 0;
    let mut extra_int_digits: i32 = 0;
    let mut in_frac = false;
    let mut saw_digit = false;
    let mut in_exp = false;
    let mut exp_neg = false;
    let mut exp_val: i32 = 0;
    let mut saw_exp_digit = false;

    for (idx, &byte) in bytes.iter().enumerate() {
        for shift in [4u8, 0u8] {
            let nib = (byte >> shift) & 0x0F;
            match nib {
                0..=9 => {
                    if in_exp {
                        saw_exp_digit = true;
                        exp_val = exp_val.saturating_mul(10).saturating_add(i32::from(nib));
                    } else {
                        saw_digit = true;
                        if sig_digits < 19 {
                            if mantissa != 0 || nib != 0 {
                                mantissa = mantissa * 10 + u64::from(nib);
                                sig_digits += 1;
                            }
                            if in_frac {
                                frac_digits = frac_digits.saturating_add(1);
                            }
                        } else if !in_frac {
                            extra_int_digits = extra_int_digits.saturating_add(1);
                        }
                    }
                }
                0x0A => {
                    if in_frac || in_exp {
                        return Err(PdfError::InvalidFont("invalid cff bcd dot"));
                    }
                    in_frac = true;
                }
                0x0B | 0x0C => {
                    if in_exp || !saw_digit {
                        return Err(PdfError::InvalidFont("invalid cff bcd exponent"));
                    }
                    in_exp = true;
                    exp_neg = nib == 0x0C;
                }
                0x0D => return Err(PdfError::InvalidFont("reserved cff bcd nibble")),
                0x0E => {
                    if neg || saw_digit || in_frac || in_exp {
                        return Err(PdfError::InvalidFont("invalid cff bcd minus"));
                    }
                    neg = true;
                }
                0x0F => {
                    if !saw_digit || (in_exp && !saw_exp_digit) {
                        return Err(PdfError::InvalidFont("invalid cff bcd float"));
                    }
                    let sign_bit = u64::from(neg) << 63;
                    if mantissa == 0 {
                        return Ok((f64::from_bits(sign_bit), idx + 1));
                    }
                    let signed_exp = if exp_neg { -exp_val } else { exp_val };
                    let total_exp = extra_int_digits
                        .saturating_sub(frac_digits)
                        .saturating_add(signed_exp);
                    let val = if total_exp > 308 {
                        f64::INFINITY
                    } else if total_exp < -342 {
                        0.0
                    } else {
                        let mut v = mantissa as f64;
                        let mut exp = total_exp;
                        if exp > 0 {
                            while exp > 22 {
                                v *= CFF_POW10_F64[22];
                                exp -= 22;
                            }
                            v *= CFF_POW10_F64[exp as usize];
                        } else if exp < 0 {
                            while exp < -22 {
                                v /= CFF_POW10_F64[22];
                                exp += 22;
                            }
                            v /= CFF_POW10_F64[(-exp) as usize];
                        }
                        v
                    };
                    return Ok((f64::from_bits(val.to_bits() | sign_bit), idx + 1));
                }
                _ => unreachable!(),
            }
        }
    }
    Err(PdfError::InvalidFont("unterminated cff bcd float"))
}

#[inline]
const fn subr_bias(count: u16) -> i32 {
    if count < 1240 {
        107
    } else if count < 33900 {
        1131
    } else {
        32768
    }
}

struct Type2Vm<'a> {
    cff: &'a CffFont,
    stack: [f32; MAX_CS_STACK],
    sp: usize,
    x: f32,
    y: f32,
    stem_count: usize,
    has_width: bool,
    width: f32,
    in_subpath: bool,
    finished: bool,
}

impl Type2Vm<'_> {
    #[inline]
    fn push(&mut self, v: f32) -> bool {
        if self.sp >= MAX_CS_STACK {
            return false;
        }
        self.stack[self.sp] = v;
        self.sp += 1;
        true
    }

    #[inline]
    fn shift_width(&mut self) {
        self.width = self.cff.nominal_width_x + self.stack[0];
        self.stack.copy_within(1..self.sp, 0);
        self.sp -= 1;
    }

    #[inline]
    fn check_odd_width(&mut self) {
        if !self.has_width {
            if self.sp % 2 == 1 {
                self.shift_width();
            }
            self.has_width = true;
        }
    }

    #[inline]
    fn check_move_width(&mut self, expected: usize) {
        if !self.has_width {
            if self.sp > expected {
                self.shift_width();
            }
            self.has_width = true;
        }
    }

    #[inline]
    fn close_if_open(&mut self, out: &mut GlyphOutline) {
        if self.in_subpath {
            out.segs.push(OutlineSeg::Close);
            self.in_subpath = false;
        }
    }

    #[inline(never)]
    fn exec(&mut self, code: &[u8], depth: usize, out: &mut GlyphOutline) -> bool {
        let mut ip = 0usize;
        while ip < code.len() {
            let b0 = code[ip];
            if b0 >= 32 || b0 == 28 {
                let val = if b0 == 28 {
                    let Some(v) = read_i16_be(code, ip + 1) else {
                        return false;
                    };
                    ip += 3;
                    f32::from(v)
                } else if b0 <= 246 {
                    ip += 1;
                    (i32::from(b0) - 139) as f32
                } else if b0 <= 250 {
                    let Some(&b1) = code.get(ip + 1) else {
                        return false;
                    };
                    ip += 2;
                    ((i32::from(b0) - 247) * 256 + i32::from(b1) + 108) as f32
                } else if b0 <= 254 {
                    let Some(&b1) = code.get(ip + 1) else {
                        return false;
                    };
                    ip += 2;
                    (-((i32::from(b0) - 251) * 256) - i32::from(b1) - 108) as f32
                } else {
                    // b0 == 255: 16.16 fixed-point
                    let Some(v) = read_i32_be(code, ip + 1) else {
                        return false;
                    };
                    ip += 5;
                    (v as f32) / 65536.0
                };
                if !self.push(val) {
                    return false;
                }
                continue;
            }

            ip += 1;
            match b0 {
                1 | 3 | 18 | 23 => {
                    // hstem, vstem, hstemhm, vstemhm
                    self.check_odd_width();
                    self.stem_count += self.sp / 2;
                    self.sp = 0;
                }
                19 | 20 => {
                    // hintmask, cntrmask
                    self.check_odd_width();
                    self.stem_count += self.sp / 2;
                    self.sp = 0;
                    let mask_bytes = self.stem_count.div_ceil(8);
                    let Some(next_ip) = ip.checked_add(mask_bytes).filter(|&end| end <= code.len())
                    else {
                        return false;
                    };
                    ip = next_ip;
                }
                10 | 29 => {
                    // callsubr (10), callgsubr (29)
                    if self.sp == 0 || depth >= MAX_SUBR_DEPTH {
                        return false;
                    }
                    self.sp -= 1;
                    let raw_idx = self.stack[self.sp] as i32;
                    let index = if b0 == 10 {
                        &self.cff.local_subrs
                    } else {
                        &self.cff.global_subrs
                    };
                    let idx = raw_idx + subr_bias(index.count);
                    let Ok(uidx) = u16::try_from(idx) else {
                        return false;
                    };
                    let Some(subr) = index.get(&self.cff.data, uidx) else {
                        return false;
                    };
                    if !self.exec(subr, depth + 1, out) {
                        return false;
                    }
                    if self.finished {
                        return true;
                    }
                }
                11 => return true, // return
                14 => {
                    // endchar
                    if !self.has_width && self.sp == 1 {
                        self.shift_width();
                        self.has_width = true;
                    }
                    self.sp = 0;
                    self.finished = true;
                    return true;
                }
                21 => {
                    // rmoveto
                    self.check_move_width(2);
                    if self.sp < 2 {
                        return false;
                    }
                    self.close_if_open(out);
                    self.x += self.stack[0];
                    self.y += self.stack[1];
                    out.segs.push(OutlineSeg::MoveTo(self.x, self.y));
                    self.in_subpath = true;
                    self.sp = 0;
                }
                22 => {
                    // hmoveto
                    self.check_move_width(1);
                    if self.sp < 1 {
                        return false;
                    }
                    self.close_if_open(out);
                    self.x += self.stack[0];
                    out.segs.push(OutlineSeg::MoveTo(self.x, self.y));
                    self.in_subpath = true;
                    self.sp = 0;
                }
                4 => {
                    // vmoveto
                    self.check_move_width(1);
                    if self.sp < 1 {
                        return false;
                    }
                    self.close_if_open(out);
                    self.y += self.stack[0];
                    out.segs.push(OutlineSeg::MoveTo(self.x, self.y));
                    self.in_subpath = true;
                    self.sp = 0;
                }
                5 => {
                    // rlineto
                    self.emit_rlineto(0, self.sp, out);
                    self.sp = 0;
                }
                6 => {
                    // hlineto
                    self.emit_hvlineto(true, out);
                    self.sp = 0;
                }
                7 => {
                    // vlineto
                    self.emit_hvlineto(false, out);
                    self.sp = 0;
                }
                8 => {
                    // rrcurveto
                    self.emit_rrcurveto(0, self.sp, out);
                    self.sp = 0;
                }
                27 => {
                    // hhcurveto
                    let mut i = 0usize;
                    let mut dy1 = if self.sp % 4 == 1 {
                        i = 1;
                        self.stack[0]
                    } else {
                        0.0
                    };
                    while i + 4 <= self.sp {
                        let c1x = self.x + self.stack[i];
                        let c1y = self.y + dy1;
                        let c2x = c1x + self.stack[i + 1];
                        let c2y = c1y + self.stack[i + 2];
                        let px = c2x + self.stack[i + 3];
                        let py = c2y;
                        out.segs
                            .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
                        self.x = px;
                        self.y = py;
                        dy1 = 0.0;
                        i += 4;
                    }
                    self.sp = 0;
                }
                26 => {
                    // vvcurveto
                    let mut i = 0usize;
                    let mut dx1 = if self.sp % 4 == 1 {
                        i = 1;
                        self.stack[0]
                    } else {
                        0.0
                    };
                    while i + 4 <= self.sp {
                        let c1x = self.x + dx1;
                        let c1y = self.y + self.stack[i];
                        let c2x = c1x + self.stack[i + 1];
                        let c2y = c1y + self.stack[i + 2];
                        let px = c2x;
                        let py = c2y + self.stack[i + 3];
                        out.segs
                            .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
                        self.x = px;
                        self.y = py;
                        dx1 = 0.0;
                        i += 4;
                    }
                    self.sp = 0;
                }
                30 | 31 => {
                    // vhcurveto (30), hvcurveto (31)
                    self.emit_vh_hv_curveto(b0 == 31, out);
                    self.sp = 0;
                }
                24 => {
                    // rcurveline
                    if self.sp >= 2 {
                        let line_start = self.sp - 2;
                        self.emit_rrcurveto(0, line_start, out);
                        self.emit_rlineto(line_start, self.sp, out);
                    }
                    self.sp = 0;
                }
                25 => {
                    // rlinecurve
                    if self.sp >= 6 {
                        let curve_start = self.sp - 6;
                        self.emit_rlineto(0, curve_start, out);
                        self.emit_rrcurveto(curve_start, self.sp, out);
                    }
                    self.sp = 0;
                }
                12 => {
                    let Some(&b1) = code.get(ip) else {
                        return false;
                    };
                    ip += 1;
                    self.exec_esc(b1, out);
                    self.sp = 0;
                }
                _ => {
                    self.sp = 0;
                }
            }
        }
        true
    }

    fn emit_rlineto(&mut self, start: usize, end: usize, out: &mut GlyphOutline) {
        let mut i = start;
        while i + 2 <= end {
            self.x += self.stack[i];
            self.y += self.stack[i + 1];
            out.segs.push(OutlineSeg::LineTo(self.x, self.y));
            i += 2;
        }
    }

    fn emit_hvlineto(&mut self, mut horiz: bool, out: &mut GlyphOutline) {
        for i in 0..self.sp {
            if horiz {
                self.x += self.stack[i];
            } else {
                self.y += self.stack[i];
            }
            out.segs.push(OutlineSeg::LineTo(self.x, self.y));
            horiz = !horiz;
        }
    }

    fn emit_rrcurveto(&mut self, start: usize, end: usize, out: &mut GlyphOutline) {
        let mut i = start;
        while i + 6 <= end {
            let c1x = self.x + self.stack[i];
            let c1y = self.y + self.stack[i + 1];
            let c2x = c1x + self.stack[i + 2];
            let c2y = c1y + self.stack[i + 3];
            let px = c2x + self.stack[i + 4];
            let py = c2y + self.stack[i + 5];
            out.segs
                .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
            self.x = px;
            self.y = py;
            i += 6;
        }
    }

    fn emit_vh_hv_curveto(&mut self, mut horiz: bool, out: &mut GlyphOutline) {
        let mut i = 0usize;
        while i + 4 <= self.sp {
            let rem = self.sp - i;
            let extra = if rem == 5 { self.stack[i + 4] } else { 0.0 };
            let (c1x, c1y, c2x, c2y, px, py) = if horiz {
                let c1x = self.x + self.stack[i];
                let c1y = self.y;
                let c2x = c1x + self.stack[i + 1];
                let c2y = c1y + self.stack[i + 2];
                (c1x, c1y, c2x, c2y, c2x + extra, c2y + self.stack[i + 3])
            } else {
                let c1x = self.x;
                let c1y = self.y + self.stack[i];
                let c2x = c1x + self.stack[i + 1];
                let c2y = c1y + self.stack[i + 2];
                (c1x, c1y, c2x, c2y, c2x + self.stack[i + 3], c2y + extra)
            };
            out.segs
                .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
            self.x = px;
            self.y = py;
            horiz = !horiz;
            i += if rem == 5 { 5 } else { 4 };
        }
    }

    fn exec_esc(&mut self, b1: u8, out: &mut GlyphOutline) {
        match b1 {
            34 if self.sp >= 7 => {
                // hflex: dx1 dx2 dy2 dx3 dx4 dx5 dx6
                let s = &self.stack;
                let p1 = (self.x + s[0], self.y);
                let p2 = (p1.0 + s[1], p1.1 + s[2]);
                let p3 = (p2.0 + s[3], p2.1);
                let p4 = (p3.0 + s[4], p3.1);
                let p5 = (p4.0 + s[5], self.y);
                let p6 = (p5.0 + s[6], self.y);
                out.segs
                    .push(OutlineSeg::CubicTo(p1.0, p1.1, p2.0, p2.1, p3.0, p3.1));
                out.segs
                    .push(OutlineSeg::CubicTo(p4.0, p4.1, p5.0, p5.1, p6.0, p6.1));
                self.x = p6.0;
                self.y = p6.1;
            }
            35 if self.sp >= 12 => {
                // flex
                self.emit_rrcurveto(0, 12, out);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Compact Built-in Fallback Vector Outline Font (< 300 bytes in .rodata)
// ---------------------------------------------------------------------------

const FALLBACK_ADVANCE: f32 = 600.0;
const FALLBACK_UPE: f32 = 1000.0;
const FALLBACK_HALF_STROKE: f32 = 28.0;

/// 16 vector stroke segments `(x0, y0, x1, y1)` scaled by `10.0` (256 bytes? No, 64 bytes!).
static FALLBACK_SEGS: [[u8; 4]; 16] = [
    [10, 70, 50, 70], // 0: top horiz
    [10, 38, 50, 38], // 1: mid horiz
    [10, 6, 50, 6],   // 2: bot horiz
    [10, 70, 10, 38], // 3: top-left vert
    [10, 38, 10, 6],  // 4: bot-left vert
    [50, 70, 50, 38], // 5: top-right vert
    [50, 38, 50, 6],  // 6: bot-right vert
    [30, 70, 30, 38], // 7: mid-top vert
    [30, 38, 30, 6],  // 8: mid-bot vert
    [10, 70, 30, 38], // 9: diag TL-mid
    [50, 70, 30, 38], // 10: diag TR-mid
    [10, 6, 30, 38],  // 11: diag BL-mid
    [50, 6, 30, 38],  // 12: diag BR-mid
    [30, 38, 50, 38], // 13: mid-right horiz
    [30, 6, 30, 14],  // 14: bottom dot
    [30, 62, 30, 70], // 15: top dot
];

/// Segment bitmasks for ASCII `33..=126` (94 * 2 = 188 bytes).
static FALLBACK_MASKS: [u16; 94] = [
    0x4080, 0x0028, 0x01AA, 0x01CF, 0x0C69, 0x1659, 0x0080, 0x001D, // ! " # $ % & ' (
    0x0065, 0x1F82, 0x0182, 0x0800, 0x0002, 0x4000, 0x0C00, 0x0C7D, // ) * + , - . / 0
    0x0180, 0x0037, 0x0067, 0x006A, 0x004F, 0x005F, 0x0061, 0x007F, // 1 2 3 4 5 6 7 8
    0x006F, 0xC000, 0x8800, 0x1400, 0x0006, 0x0A00, 0x4121, 0x203F, // 9 : ; < = > ? @
    0x007B, 0x21E5, 0x001D, 0x01E5, 0x001F, 0x001B, 0x205D, 0x007A, // A B C D E F G H
    0x0185, 0x0074, 0x1418, 0x001C, 0x0678, 0x1278, 0x007D, 0x003B, // I J K L M N O P
    0x107D, 0x103B, 0x004F, 0x0181, 0x007C, 0x0C18, 0x1878, 0x1E00, // Q R S T U V W X
    0x0700, 0x0C05, 0x001D, 0x1200, 0x0065, 0x0600, 0x0004, 0x0200, // Y Z [ \ ] ^ _ `
    0x007B, 0x21E5, 0x001D, 0x01E5, 0x001F, 0x001B, 0x205D, 0x007A, // a b c d e f g h
    0x0185, 0x0074, 0x1418, 0x001C, 0x0678, 0x1278, 0x007D, 0x003B, // i j k l m n o p
    0x107D, 0x103B, 0x004F, 0x0181, 0x007C, 0x0C18, 0x1878, 0x1E00, // q r s t u v w x
    0x0700, 0x0C05, 0x001D, 0x0180, 0x0065, 0x0002, // y z { | } ~
];

fn emit_thick_seg(out: &mut GlyphOutline, x0: f32, y0: f32, x1: f32, y1: f32) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = (dx * dx + dy * dy).sqrt();
    let r = FALLBACK_HALF_STROKE;
    if len < 1.0 {
        out.segs.push(OutlineSeg::MoveTo(x0 - r, y0 + r));
        out.segs.push(OutlineSeg::LineTo(x0 - r, y0 - r));
        out.segs.push(OutlineSeg::LineTo(x0 + r, y0 - r));
        out.segs.push(OutlineSeg::LineTo(x0 + r, y0 + r));
        out.segs.push(OutlineSeg::Close);
        return;
    }
    let ux = dx / len * r;
    let uy = dy / len * r;
    let nx = -uy;
    let ny = ux;
    out.segs
        .push(OutlineSeg::MoveTo(x0 - ux + nx, y0 - uy + ny));
    out.segs
        .push(OutlineSeg::LineTo(x0 - ux - nx, y0 - uy - ny));
    out.segs
        .push(OutlineSeg::LineTo(x1 + ux - nx, y1 + uy - ny));
    out.segs
        .push(OutlineSeg::LineTo(x1 + ux + nx, y1 + uy + ny));
    out.segs.push(OutlineSeg::Close);
}

/// Generates a compact stroked-rectangle vector outline for `code` in `out`.
pub fn builtin_glyph_outline(code: u32, out: &mut GlyphOutline) -> bool {
    out.segs.clear();
    out.advance_units = FALLBACK_ADVANCE;
    out.units_per_em = FALLBACK_UPE;
    out.bbox = [72.0, 32.0, 528.0, 728.0];

    if code == 32 {
        out.bbox = [0.0; 4];
        return true;
    }

    let mask = if (33..=126).contains(&code) {
        FALLBACK_MASKS[(code - 33) as usize]
    } else {
        0x007D // hollow box for unmapped glyphs
    };

    for (bit, seg) in FALLBACK_SEGS.iter().enumerate() {
        if (mask & (1u16 << bit)) != 0 {
            emit_thick_seg(
                out,
                f32::from(seg[0]) * 10.0,
                f32::from(seg[1]) * 10.0,
                f32::from(seg[2]) * 10.0,
                f32::from(seg[3]) * 10.0,
            );
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 5. ToUnicode CMap Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct CMapEntry {
    code: u32,
    utf8_off: u32,
    utf8_len: u8,
}

/// Compact sorted `ToUnicode` CMap mapping PDF character codes to UTF-8 strings.
///
/// Uses zero `HashMap`s and zero per-entry `String` allocations.
#[derive(Debug, Default, Clone)]
pub struct ToUnicodeCMap {
    entries: Vec<CMapEntry>,
    utf8: Vec<u8>,
}

const MAX_CMAP_RANGE_LEN: u32 = 65536;
const MAX_CMAP_ENTRIES: usize = 262_144;

fn sort_cmap_entries(entries: &mut [CMapEntry]) {
    let n = entries.len();
    if n <= 1 || entries.windows(2).all(|w| w[0].code <= w[1].code) {
        return;
    }
    let mut scratch = Vec::with_capacity(n);
    scratch.extend_from_slice(entries);
    let mut src_in_entries = true;
    let mut width = 1usize;

    while width < n {
        let (src, dst) = if src_in_entries {
            (&*entries, scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), &mut *entries)
        };
        let mut start = 0usize;
        while start < n {
            let mid = (start + width).min(n);
            let end = (mid + width).min(n);
            let mut i = start;
            let mut j = mid;
            let mut k = start;
            while i < mid && j < end {
                if src[i].code <= src[j].code {
                    dst[k] = src[i];
                    i += 1;
                } else {
                    dst[k] = src[j];
                    j += 1;
                }
                k += 1;
            }
            if i < mid {
                let rem = mid - i;
                dst[k..k + rem].copy_from_slice(&src[i..mid]);
            } else if j < end {
                let rem = end - j;
                dst[k..k + rem].copy_from_slice(&src[j..end]);
            }
            start = end;
        }
        src_in_entries = !src_in_entries;
        width <<= 1;
    }

    if !src_in_entries {
        entries.copy_from_slice(&scratch);
    }
}

impl ToUnicodeCMap {
    /// Parses a `ToUnicode` CMap stream (`beginbfchar` / `beginbfrange`).
    #[inline(never)]
    pub fn parse(bytes: &[u8]) -> Result<Self, PdfError> {
        let mut cmap = Self::default();
        let mut lexer = SimdLexer::new(bytes);

        while let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? {
            let Token::Keyword(kw) = tok else {
                continue;
            };
            let kw_bytes = kw.as_bytes(bytes).unwrap_or(&[]);
            if kw_bytes == b"beginbfchar" {
                cmap.parse_bfchar(&mut lexer, bytes)?;
            } else if kw_bytes == b"beginbfrange" {
                cmap.parse_bfrange(&mut lexer, bytes)?;
            }
        }

        sort_cmap_entries(&mut cmap.entries);
        cmap.entries.dedup_by_key(|e| e.code);
        Ok(cmap)
    }

    fn parse_bfchar(&mut self, lexer: &mut SimdLexer<'_>, bytes: &[u8]) -> Result<(), PdfError> {
        loop {
            let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                return Err(PdfError::InvalidCMap);
            };
            match tok {
                Token::Keyword(kw) if kw.as_bytes(bytes) == Some(b"endbfchar") => return Ok(()),
                Token::HexString(src_span) => {
                    let Some(Token::HexString(dst_span)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let src = src_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?;
                    let dst = dst_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?;
                    let code = hex_to_u32(src)?;
                    let mut raw_dst = [0u8; 64];
                    let raw_len = hex_to_bytes(dst, &mut raw_dst)?;
                    self.push_utf16be_entry(code, &raw_dst[..raw_len])?;
                }
                _ => return Err(PdfError::InvalidCMap),
            }
        }
    }

    fn parse_bfrange(&mut self, lexer: &mut SimdLexer<'_>, bytes: &[u8]) -> Result<(), PdfError> {
        loop {
            let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                return Err(PdfError::InvalidCMap);
            };
            match tok {
                Token::Keyword(kw) if kw.as_bytes(bytes) == Some(b"endbfrange") => return Ok(()),
                Token::HexString(start_span) => {
                    let Some(Token::HexString(end_span)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let start =
                        hex_to_u32(start_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?)?;
                    let end = hex_to_u32(end_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?)?;
                    if end < start || (end - start) >= MAX_CMAP_RANGE_LEN {
                        return Err(PdfError::InvalidCMap);
                    }

                    let Some(next) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                        return Err(PdfError::InvalidCMap);
                    };
                    match next {
                        Token::HexString(dst_span) => {
                            let dst = dst_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?;
                            let mut raw_dst = [0u8; 64];
                            let raw_len = hex_to_bytes(dst, &mut raw_dst)?;
                            if raw_len == 0 {
                                return Err(PdfError::InvalidCMap);
                            }
                            for offset in 0..=(end - start) {
                                self.push_utf16be_entry(start + offset, &raw_dst[..raw_len])?;
                                increment_be_bytes(&mut raw_dst[..raw_len]);
                            }
                        }
                        Token::ArrayStart => {
                            let mut cur = start;
                            loop {
                                let Some(elem) =
                                    lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                                else {
                                    return Err(PdfError::InvalidCMap);
                                };
                                match elem {
                                    Token::ArrayEnd => break,
                                    Token::HexString(dst_span) => {
                                        if cur <= end {
                                            let dst = dst_span
                                                .as_bytes(bytes)
                                                .ok_or(PdfError::InvalidCMap)?;
                                            let mut raw_dst = [0u8; 64];
                                            let raw_len = hex_to_bytes(dst, &mut raw_dst)?;
                                            self.push_utf16be_entry(cur, &raw_dst[..raw_len])?;
                                            cur = cur.saturating_add(1);
                                        }
                                    }
                                    _ => return Err(PdfError::InvalidCMap),
                                }
                            }
                        }
                        _ => return Err(PdfError::InvalidCMap),
                    }
                }
                _ => return Err(PdfError::InvalidCMap),
            }
        }
    }

    fn push_utf16be_entry(&mut self, code: u32, utf16_be: &[u8]) -> Result<(), PdfError> {
        if self.entries.len() >= MAX_CMAP_ENTRIES {
            return Err(PdfError::InvalidCMap);
        }
        let start = self.utf8.len();
        if utf16_be.len() == 1 {
            if let Some(ch) = char::from_u32(u32::from(utf16_be[0])) {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                self.utf8.extend_from_slice(s.as_bytes());
            }
        } else {
            let mut i = 0usize;
            while i + 1 < utf16_be.len() {
                let w = u16::from_be_bytes([utf16_be[i], utf16_be[i + 1]]);
                i += 2;
                let scalar = if (0xD800..=0xDBFF).contains(&w) && i + 1 < utf16_be.len() {
                    let lo = u16::from_be_bytes([utf16_be[i], utf16_be[i + 1]]);
                    if (0xDC00..=0xDFFF).contains(&lo) {
                        i += 2;
                        0x10000 + (((u32::from(w) - 0xD800) << 10) | (u32::from(lo) - 0xDC00))
                    } else {
                        0xFFFD
                    }
                } else if (0xD800..=0xDFFF).contains(&w) {
                    0xFFFD
                } else {
                    u32::from(w)
                };
                if let Some(ch) = char::from_u32(scalar) {
                    let mut tmp = [0u8; 4];
                    let s = ch.encode_utf8(&mut tmp);
                    self.utf8.extend_from_slice(s.as_bytes());
                }
            }
        }

        let len = self.utf8.len() - start;
        if let (Ok(off32), Ok(len8)) = (u32::try_from(start), u8::try_from(len)) {
            self.entries.push(CMapEntry {
                code,
                utf8_off: off32,
                utf8_len: len8,
            });
        }
        Ok(())
    }

    /// Looks up `code` via `O(log N)` binary search, returning its mapped UTF-8 slice.
    #[inline]
    pub fn map_code(&self, code: u32) -> Option<&str> {
        let idx = self.entries.binary_search_by_key(&code, |e| e.code).ok()?;
        let e = self.entries[idx];
        let start = e.utf8_off as usize;
        let end = start + usize::from(e.utf8_len);
        let bytes = self.utf8.get(start..end)?;
        core::str::from_utf8(bytes).ok()
    }

    /// Appends the mapped UTF-8 string for `code` into `out`, falling back to Latin-1 if unmapped.
    #[inline]
    pub fn push_mapped(&self, code: u32, out: &mut Vec<u8>) {
        if let Some(s) = self.map_code(code) {
            out.extend_from_slice(s.as_bytes());
            return;
        }
        let fallback = if code <= 0xFF {
            char::from(code as u8)
        } else {
            char::from_u32(code).unwrap_or('\u{FFFD}')
        };
        let mut tmp = [0u8; 4];
        out.extend_from_slice(fallback.encode_utf8(&mut tmp).as_bytes());
    }
}

#[inline]
fn hex_nibble(b: u8) -> Result<u8, PdfError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(PdfError::InvalidCMap),
    }
}

fn hex_to_bytes(hex: &[u8], out: &mut [u8]) -> Result<usize, PdfError> {
    let mut count = 0usize;
    let mut hi: Option<u8> = None;
    for &b in hex {
        if crate::simd_lexer::is_pdf_ws(b) {
            continue;
        }
        let nib = hex_nibble(b)?;
        if let Some(h) = hi.take() {
            if count >= out.len() {
                return Err(PdfError::InvalidCMap);
            }
            out[count] = (h << 4) | nib;
            count += 1;
        } else {
            hi = Some(nib);
        }
    }
    if let Some(h) = hi {
        if count >= out.len() {
            return Err(PdfError::InvalidCMap);
        }
        out[count] = h << 4;
        count += 1;
    }
    Ok(count)
}

fn hex_to_u32(hex: &[u8]) -> Result<u32, PdfError> {
    let mut buf = [0u8; 8];
    let len = hex_to_bytes(hex, &mut buf)?;
    if len == 0 || len > 4 {
        return Err(PdfError::InvalidCMap);
    }
    let mut v = 0u32;
    for &b in &buf[..len] {
        v = (v << 8) | u32::from(b);
    }
    Ok(v)
}

#[inline]
fn increment_be_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut().rev() {
        let (next, overflow) = b.overflowing_add(1);
        *b = next;
        if !overflow {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. FontFace, FontRegistry, GlyphAtlas
// ---------------------------------------------------------------------------

/// Windows-1252 / WinAnsi code-to-Unicode mapping (`0x80..=0x9F` remapped; identity elsewhere).
#[inline]
pub fn winansi_to_unicode(code: u32) -> u32 {
    const WIN1252_80_9F: [u32; 32] = [
        0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
        0x2039, 0x0152, 0x008D, 0x017D, 0x008F, 0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
        0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
    ];
    if (0x80..=0x9F).contains(&code) {
        WIN1252_80_9F[(code - 0x80) as usize]
    } else {
        code
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SysFamily {
    Sans,
    Serif,
    Mono,
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn classify_base_font(name: &[u8]) -> (SysFamily, bool, bool) {
    let stripped =
        if name.len() > 7 && name[6] == b'+' && name[..6].iter().all(u8::is_ascii_uppercase) {
            &name[7..]
        } else {
            name
        };
    let family = if contains_ascii_ci(stripped, b"courier")
        || contains_ascii_ci(stripped, b"mono")
        || contains_ascii_ci(stripped, b"consolas")
        || contains_ascii_ci(stripped, b"cmtt")
    {
        SysFamily::Mono
    } else if contains_ascii_ci(stripped, b"times")
        || contains_ascii_ci(stripped, b"serif")
        || contains_ascii_ci(stripped, b"georgia")
        || contains_ascii_ci(stripped, b"palatino")
        || contains_ascii_ci(stripped, b"caladea")
        || contains_ascii_ci(stripped, b"cmr")
    {
        SysFamily::Serif
    } else {
        SysFamily::Sans
    };
    let bold = contains_ascii_ci(stripped, b"bold")
        || contains_ascii_ci(stripped, b"black")
        || contains_ascii_ci(stripped, b"heavy")
        || contains_ascii_ci(stripped, b"demi");
    let italic = contains_ascii_ci(stripped, b"italic")
        || contains_ascii_ci(stripped, b"oblique")
        || contains_ascii_ci(stripped, b"slant");
    (family, bold, italic)
}

#[inline]
const fn sys_slot_index(family: SysFamily, bold: bool, italic: bool) -> usize {
    let fam_idx = match family {
        SysFamily::Sans => 0,
        SysFamily::Serif => 1,
        SysFamily::Mono => 2,
    };
    fam_idx * 4 + (bold as usize) * 2 + (italic as usize)
}

fn sys_font_candidates(slot: usize) -> &'static [&'static str] {
    match slot {
        // Sans Regular
        0 => &[
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
            "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
            "/usr/share/fonts/gnu-free/FreeSans.ttf",
        ],
        // Sans Italic
        1 => &[
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            "/usr/share/fonts/google-carlito-fonts/Carlito-Italic.ttf",
            "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Italic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/gnu-free/FreeSansOblique.ttf",
        ],
        // Sans Bold
        2 => &[
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
            "/usr/share/fonts/gnu-free/FreeSansBold.ttf",
        ],
        // Sans BoldItalic
        3 => &[
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/google-carlito-fonts/Carlito-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-BoldOblique.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
            "/usr/share/fonts/gnu-free/FreeSansBoldOblique.ttf",
        ],
        // Serif Regular
        4 => &[
            "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/google-crosextra-caladea-fonts/Caladea-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf",
            "/usr/share/fonts/TTF/DejaVuSerif.ttf",
            "/usr/share/fonts/gnu-free/FreeSerif.ttf",
        ],
        // Serif Italic
        5 => &[
            "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
            "/usr/share/fonts/google-crosextra-caladea-fonts/Caladea-Italic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
            "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif-Italic.ttf",
            "/usr/share/fonts/TTF/DejaVuSerif-Italic.ttf",
            "/usr/share/fonts/gnu-free/FreeSerifItalic.ttf",
        ],
        // Serif Bold
        6 => &[
            "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/google-crosextra-caladea-fonts/Caladea-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/gnu-free/FreeSerifBold.ttf",
        ],
        // Serif BoldItalic
        7 => &[
            "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
            "/usr/share/fonts/google-crosextra-caladea-fonts/Caladea-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
            "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif-BoldItalic.ttf",
            "/usr/share/fonts/TTF/DejaVuSerif-BoldItalic.ttf",
            "/usr/share/fonts/gnu-free/FreeSerifBoldItalic.ttf",
        ],
        // Mono Regular
        8 => &[
            "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/gnu-free/FreeMono.ttf",
        ],
        // Mono Italic
        9 => &[
            "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationMono-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Italic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Oblique.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Oblique.ttf",
            "/usr/share/fonts/gnu-free/FreeMonoOblique.ttf",
        ],
        // Mono Bold
        10 => &[
            "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/gnu-free/FreeMonoBold.ttf",
        ],
        // Mono BoldItalic
        _ => &[
            "/usr/share/fonts/liberation-mono-fonts/LiberationMono-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationMono-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
            "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-BoldOblique.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-BoldOblique.ttf",
            "/usr/share/fonts/gnu-free/FreeMonoBoldOblique.ttf",
        ],
    }
}

fn load_sys_font_slot(slot: usize) -> Option<Arc<TrueTypeFont>> {
    static SLOTS: [OnceLock<Option<Arc<TrueTypeFont>>>; 12] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let cell = SLOTS.get(slot)?;
    cell.get_or_init(|| {
        for path in sys_font_candidates(slot) {
            if let Ok(bytes) = std::fs::read(path)
                && let Ok(tt) = TrueTypeFont::parse(&bytes)
            {
                return Some(Arc::new(tt));
            }
        }
        None
    })
    .clone()
}

fn load_system_fallback_font(base_name: &[u8]) -> Option<Arc<TrueTypeFont>> {
    let (family, bold, italic) = classify_base_font(base_name);
    let requested = sys_slot_index(family, bold, italic);
    if let Some(tt) = load_sys_font_slot(requested) {
        return Some(tt);
    }
    let regular = sys_slot_index(family, false, false);
    if regular != requested
        && let Some(tt) = load_sys_font_slot(regular)
    {
        return Some(tt);
    }
    if family != SysFamily::Sans {
        return load_sys_font_slot(0);
    }
    None
}

/// Loaded font face backing outline extraction.
#[derive(Debug, Clone)]
pub enum FontFace {
    TrueType(TrueTypeFont),
    SystemTrueType(Arc<TrueTypeFont>),
    Cff(CffFont),
    BuiltinFallback,
}

impl FontFace {
    /// Extracts the outline for a Unicode codepoint (used for `SystemTrueType` fonts).
    #[inline]
    pub fn glyph_outline_unicode(&self, cp: u32, out: &mut GlyphOutline) -> bool {
        match self {
            Self::SystemTrueType(tt) => {
                if cp <= 0x20 {
                    out.segs.clear();
                    return false;
                }
                if let Some(gid) = tt.map_char(cp)
                    && tt.glyph_outline(gid, out)
                {
                    return true;
                }
                builtin_glyph_outline(cp, out)
            }
            _ => self.glyph_outline(cp, out),
        }
    }

    /// Extracts the outline for `glyph_id` into `out`.
    #[inline]
    pub fn glyph_outline(&self, glyph_id: u32, out: &mut GlyphOutline) -> bool {
        match self {
            Self::TrueType(tt) => u16::try_from(glyph_id)
                .map(|gid| tt.glyph_outline(gid, out))
                .unwrap_or(false),
            Self::SystemTrueType(_) => {
                self.glyph_outline_unicode(winansi_to_unicode(glyph_id), out)
            }
            Self::Cff(cff) => u16::try_from(glyph_id)
                .map(|gid| cff.glyph_outline(gid, out))
                .unwrap_or(false),
            Self::BuiltinFallback => builtin_glyph_outline(glyph_id, out),
        }
    }

    /// Maps a Unicode or character code to a face-specific glyph ID.
    #[inline]
    pub fn map_char(&self, code: u32) -> u32 {
        match self {
            Self::TrueType(tt) => tt.map_char(code).map(u32::from).unwrap_or(0),
            Self::SystemTrueType(tt) => tt
                .map_char(winansi_to_unicode(code))
                .map(u32::from)
                .unwrap_or(0),
            Self::Cff(_) | Self::BuiltinFallback => code,
        }
    }
}

/// Registered font pairing its parsed outline face with an optional `ToUnicode` CMap.
#[derive(Debug, Clone)]
pub struct RegisteredFont {
    pub face: FontFace,
    pub to_unicode: Option<ToUnicodeCMap>,
}

/// Per-page font table indexed by `font_id` (`u16`).
#[derive(Debug, Default, Clone)]
pub struct FontRegistry {
    fonts: Vec<Option<Arc<RegisteredFont>>>,
}

const MAX_FONT_STREAM_BYTES: usize = 32 * 1024 * 1024;
const MAX_CMAP_STREAM_BYTES: usize = 4 * 1024 * 1024;

impl FontRegistry {
    /// Creates an empty `FontRegistry`.
    #[inline]
    pub fn new() -> Self {
        Self { fonts: Vec::new() }
    }

    /// Registers `face` and optional `to_unicode` CMap at `font_id`.
    pub fn register(&mut self, font_id: u16, face: FontFace, to_unicode: Option<ToUnicodeCMap>) {
        self.register_arc(font_id, Arc::new(RegisteredFont { face, to_unicode }));
    }

    /// Registers a shared `Arc<RegisteredFont>` at `font_id` with zero byte copying.
    pub fn register_arc(&mut self, font_id: u16, font: Arc<RegisteredFont>) {
        let idx = usize::from(font_id);
        if idx >= self.fonts.len() {
            self.fonts.resize_with(idx + 1, || None);
        }
        self.fonts[idx] = Some(font);
    }

    /// Clears all font slots while retaining the backing vector allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.fonts.clear();
    }

    /// Returns the registered font at `font_id`, if present.
    #[inline]
    pub fn get(&self, font_id: u16) -> Option<&RegisteredFont> {
        self.fonts
            .get(usize::from(font_id))
            .and_then(Option::as_deref)
    }

    /// Resolves `/ToUnicode` and `/FontDescriptor -> /FontFile2 | /FontFile3` for each `FontEntry`.
    ///
    /// Unembedded or unsupported fonts gracefully fall back to [`FontFace::BuiltinFallback`].
    #[inline(never)]
    pub fn load_from_pdf<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        fonts: &[FontEntry],
        arena: &PageArena,
    ) -> Result<(), PdfError> {
        for (idx, entry) in fonts.iter().enumerate() {
            let Ok(font_id) = u16::try_from(idx) else {
                break;
            };
            let loaded = match entry.obj_ref {
                Some(font_ref) => load_single_font(doc, font_ref, arena),
                None => RegisteredFont {
                    face: FontFace::BuiltinFallback,
                    to_unicode: None,
                },
            };
            self.register_arc(font_id, Arc::new(loaded));
        }
        Ok(())
    }
}

#[inline(never)]
fn load_single_font<'d>(doc: &PdfDoc<'d>, font_ref: ObjRef, arena: &PageArena) -> RegisteredFont {
    let mut face = FontFace::BuiltinFallback;
    let mut to_unicode = None;

    if let Ok(font_res) = doc.resolve_ref(font_ref, arena) {
        if let Some(tu_obj) = font_res.obj.dict_get(font_res.backing, b"ToUnicode")
            && let Ok(tu_res) = doc.resolve_obj(tu_obj, font_res.backing, arena)
            && let Some(tu_stm) = tu_res.obj.as_stream()
            && let Ok(decoded) =
                doc.decode_stream(tu_stm, tu_res.backing, arena, MAX_CMAP_STREAM_BYTES)
            && let Ok(parsed_cmap) = ToUnicodeCMap::parse(&decoded)
        {
            to_unicode = Some(parsed_cmap);
        }

        if let Some(desc_res) = resolve_font_descriptor(doc, font_res, arena) {
            if let Some(ff2) = desc_res.obj.dict_get(desc_res.backing, b"FontFile2")
                && let Ok(stm_res) = doc.resolve_obj(ff2, desc_res.backing, arena)
                && let Some(stm) = stm_res.obj.as_stream()
                && let Ok(bytes) =
                    doc.decode_stream(stm, stm_res.backing, arena, MAX_FONT_STREAM_BYTES)
                && let Ok(tt) = TrueTypeFont::parse(&bytes)
            {
                face = FontFace::TrueType(tt);
            } else if let Some(ff3) = desc_res.obj.dict_get(desc_res.backing, b"FontFile3")
                && let Ok(stm_res) = doc.resolve_obj(ff3, desc_res.backing, arena)
                && let Some(stm) = stm_res.obj.as_stream()
                && let Ok(bytes) =
                    doc.decode_stream(stm, stm_res.backing, arena, MAX_FONT_STREAM_BYTES)
            {
                if let Ok(tt) = TrueTypeFont::parse(&bytes) {
                    face = FontFace::TrueType(tt);
                } else if let Ok(cff) = CffFont::parse(&bytes) {
                    face = FontFace::Cff(cff);
                }
            }
        }
        if matches!(face, FontFace::BuiltinFallback)
            && let Some(bf_obj) = font_res.obj.dict_get(font_res.backing, b"BaseFont")
            && let Ok(bf_res) = doc.resolve_obj(bf_obj, font_res.backing, arena)
            && let Some(base_name) = bf_res.obj.as_name(bf_res.backing)
            && let Some(sys_tt) = load_system_fallback_font(base_name)
        {
            face = FontFace::SystemTrueType(sys_tt);
        }
    }

    RegisteredFont { face, to_unicode }
}

#[inline(never)]
fn load_tounicode_only<'d>(
    doc: &PdfDoc<'d>,
    font_ref: ObjRef,
    arena: &PageArena,
) -> Option<ToUnicodeCMap> {
    let font_res = doc.resolve_ref(font_ref, arena).ok()?;
    let tu_obj = font_res.obj.dict_get(font_res.backing, b"ToUnicode")?;
    let tu_res = doc.resolve_obj(tu_obj, font_res.backing, arena).ok()?;
    let tu_stm = tu_res.obj.as_stream()?;
    let decoded = doc
        .decode_stream(tu_stm, tu_res.backing, arena, MAX_CMAP_STREAM_BYTES)
        .ok()?;
    ToUnicodeCMap::parse(&decoded).ok()
}

/// Document-level sorted cache of parsed `ToUnicode` CMaps keyed by font `ObjRef`.
///
/// Never decompresses embedded font programs (`/FontFile2` / `/FontFile3`), keeping
/// full-document text indexing fast and compact (zero `HashMap`).
#[derive(Debug, Default)]
pub struct ToUnicodeCache {
    entries: Vec<(ObjRef, Option<ToUnicodeCMap>)>,
}

impl ToUnicodeCache {
    /// Creates an empty `ToUnicodeCache`.
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Ensures `obj_ref` is cached, parsing its `/ToUnicode` stream at most once per document.
    #[inline(never)]
    pub fn get_or_load<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        obj_ref: ObjRef,
        arena: &PageArena,
    ) -> Option<&ToUnicodeCMap> {
        let idx = self.ensure_slot(doc, obj_ref, arena);
        self.entries[idx].1.as_ref()
    }

    fn ensure_slot<'d>(&mut self, doc: &PdfDoc<'d>, obj_ref: ObjRef, arena: &PageArena) -> usize {
        let key = (obj_ref.num, obj_ref.generation);
        match self
            .entries
            .binary_search_by_key(&key, |(r, _)| (r.num, r.generation))
        {
            Ok(idx) => idx,
            Err(idx) => {
                let cmap = load_tounicode_only(doc, obj_ref, arena);
                self.entries.insert(idx, (obj_ref, cmap));
                idx
            }
        }
    }

    /// Resolves all font references for a page into stable `O(1)` slot indices in `out_slots`.
    #[inline(never)]
    pub fn index_page_fonts<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        fonts: &[FontEntry],
        arena: &PageArena,
        out_slots: &mut Vec<Option<usize>>,
    ) {
        // First pass: insert any unseen fonts so sorted indices stabilize before recording slots.
        for entry in fonts {
            if let Some(font_ref) = entry.obj_ref {
                let _ = self.ensure_slot(doc, font_ref, arena);
            }
        }
        out_slots.clear();
        out_slots.reserve(fonts.len());
        for entry in fonts {
            let slot = entry.obj_ref.and_then(|r| {
                let key = (r.num, r.generation);
                self.entries
                    .binary_search_by_key(&key, |(e, _)| (e.num, e.generation))
                    .ok()
            });
            out_slots.push(slot);
        }
    }

    /// Returns the cached `ToUnicodeCMap` for a slot returned by [`Self::index_page_fonts`].
    #[inline]
    pub fn get_by_slot(&self, slot: usize) -> Option<&ToUnicodeCMap> {
        self.entries.get(slot).and_then(|(_, cm)| cm.as_ref())
    }
}

/// Bounded document-level cache of parsed [`RegisteredFont`] faces shared via `Arc`.
#[derive(Debug)]
pub struct DocumentFontCache {
    entries: Vec<(ObjRef, Arc<RegisteredFont>)>,
    max_entries: usize,
}

impl DocumentFontCache {
    /// Creates a bounded `DocumentFontCache` holding at most `max_entries.max(1)` fonts.
    #[inline]
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.max(1),
        }
    }

    /// Populates `out` for a page's `fonts`, reusing cached `Arc<RegisteredFont>` handles.
    #[inline(never)]
    pub fn load_into_registry<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        fonts: &[FontEntry],
        arena: &PageArena,
        out: &mut FontRegistry,
    ) {
        out.clear();
        for (idx, entry) in fonts.iter().enumerate() {
            let Ok(font_id) = u16::try_from(idx) else {
                break;
            };
            let Some(font_ref) = entry.obj_ref else {
                out.register(font_id, FontFace::BuiltinFallback, None);
                continue;
            };
            let key = (font_ref.num, font_ref.generation);
            let arc = match self
                .entries
                .binary_search_by_key(&key, |(r, _)| (r.num, r.generation))
            {
                Ok(pos) => Arc::clone(&self.entries[pos].1),
                Err(insert_pos) => {
                    let loaded = Arc::new(load_single_font(doc, font_ref, arena));
                    if self.entries.len() >= self.max_entries {
                        self.entries.clear();
                        self.entries.push((font_ref, Arc::clone(&loaded)));
                    } else {
                        self.entries
                            .insert(insert_pos, (font_ref, Arc::clone(&loaded)));
                    }
                    loaded
                }
            };
            out.register_arc(font_id, arc);
        }
    }
}

fn resolve_font_descriptor<'d, 'a>(
    doc: &PdfDoc<'d>,
    font_res: ResolvedObj<'a>,
    arena: &'a PageArena,
) -> Option<ResolvedObj<'a>>
where
    'd: 'a,
{
    if let Some(fd) = font_res.obj.dict_get(font_res.backing, b"FontDescriptor") {
        return doc.resolve_obj(fd, font_res.backing, arena).ok();
    }
    // Check Type 0 /DescendantFonts [CIDFontRef]
    let desc_raw = font_res
        .obj
        .dict_get(font_res.backing, b"DescendantFonts")?;
    let desc_res = doc.resolve_obj(desc_raw, font_res.backing, arena).ok()?;
    let first_cid = *desc_res.obj.as_array()?.first()?;
    let cid_res = doc.resolve_obj(first_cid, desc_res.backing, arena).ok()?;
    let fd = cid_res.obj.dict_get(cid_res.backing, b"FontDescriptor")?;
    doc.resolve_obj(fd, cid_res.backing, arena).ok()
}

/// Default width and height in pixels for [`GlyphAtlas`].
pub const DEFAULT_ATLAS_SIZE: u16 = 512;

/// Cache key identifying a rasterized glyph at a quantized pixel size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct GlyphKey {
    pub font_id: u16,
    pub glyph_id: u32,
    pub quantized_size: u16,
}

impl GlyphKey {
    /// Quantizes `scale_px` to quarter-pixel units (`0.25` px step), clamped to `[1, 256]`.
    #[inline]
    pub fn quantize_size(scale_px: f32) -> u16 {
        if !scale_px.is_finite() || scale_px <= 0.0 {
            return 0;
        }
        (scale_px.clamp(0.25, 256.0) * 4.0 + 0.5) as u16
    }

    /// Converts `quantized_size` back into pixels per em.
    #[inline]
    pub fn dequantize_size(self) -> f32 {
        f32::from(self.quantized_size) * 0.25
    }
}

/// Atlas placement and glyph metrics returned by [`GlyphAtlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasGlyph {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub bearing_x: i16,
    pub bearing_y: i16,
    pub advance_x_q4: i16,
}

/// Bounded 8-bit shelf-packed glyph alpha atlas with automatic reset when full.
#[derive(Debug)]
pub struct GlyphAtlas {
    width: u16,
    height: u16,
    pixels: Vec<u8>,
    cursor_x: u16,
    cursor_y: u16,
    row_height: u16,
    entries: Vec<(GlyphKey, AtlasGlyph)>,
    resets: u32,
    outline_scratch: GlyphOutline,
    alpha_scratch: Vec<u8>,
}

impl Default for GlyphAtlas {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_ATLAS_SIZE, DEFAULT_ATLAS_SIZE)
    }
}

impl GlyphAtlas {
    /// Allocates a bounded `width x height` 8-bit glyph atlas.
    pub fn new(width: u16, height: u16) -> Self {
        let len = usize::from(width) * usize::from(height);
        Self {
            width,
            height,
            pixels: vec![0u8; len],
            cursor_x: 0,
            cursor_y: 0,
            row_height: 0,
            entries: Vec::new(),
            resets: 0,
            outline_scratch: GlyphOutline::default(),
            alpha_scratch: Vec::new(),
        }
    }

    /// Returns a cached glyph or rasterizes and shelf-packs it into the atlas.
    ///
    /// When the atlas is full, clears existing entries and increments `resets()` so
    /// heap usage remains strictly bounded.
    pub fn get_or_rasterize(
        &mut self,
        key: GlyphKey,
        registry: &FontRegistry,
    ) -> Option<AtlasGlyph> {
        if let Ok(idx) = self.entries.binary_search_by_key(&key, |e| e.0) {
            return Some(self.entries[idx].1);
        }

        let font = registry.get(key.font_id)?;
        let has_outline = if matches!(font.face, FontFace::SystemTrueType(_)) {
            let cp = font
                .to_unicode
                .as_ref()
                .and_then(|tu| tu.map_code(key.glyph_id))
                .and_then(|s| s.chars().next())
                .map(u32::from)
                .unwrap_or_else(|| winansi_to_unicode(key.glyph_id));
            font.face
                .glyph_outline_unicode(cp, &mut self.outline_scratch)
        } else {
            font.face
                .glyph_outline(key.glyph_id, &mut self.outline_scratch)
        };
        if !has_outline {
            return None;
        }
        let scale_px = key.dequantize_size();
        let rg =
            rasterize_outline_to_alpha(&self.outline_scratch, scale_px, &mut self.alpha_scratch)?;

        if rg.width == 0 || rg.height == 0 || rg.width > self.width || rg.height > self.height {
            return None;
        }

        if self.cursor_x.saturating_add(rg.width) > self.width {
            self.cursor_x = 0;
            self.cursor_y = self.cursor_y.saturating_add(self.row_height);
            self.row_height = 0;
        }
        if self.cursor_y.saturating_add(rg.height) > self.height {
            self.clear();
            self.resets = self.resets.saturating_add(1);
        }

        let gx = self.cursor_x;
        let gy = self.cursor_y;
        let gw = usize::from(rg.width);
        let stride = usize::from(self.width);

        for (row, src_row) in self.alpha_scratch.chunks_exact(gw).enumerate() {
            let dst_start = (usize::from(gy) + row) * stride + usize::from(gx);
            self.pixels[dst_start..dst_start + gw].copy_from_slice(src_row);
        }

        self.cursor_x = gx + rg.width;
        self.row_height = self.row_height.max(rg.height);

        let ag = AtlasGlyph {
            x: gx,
            y: gy,
            width: rg.width,
            height: rg.height,
            bearing_x: rg.bearing_x,
            bearing_y: rg.bearing_y,
            advance_x_q4: (rg.advance_x * 16.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
        };

        let insert_idx = self
            .entries
            .binary_search_by_key(&key, |e| e.0)
            .unwrap_or_else(|i| i);
        self.entries.insert(insert_idx, (key, ag));
        Some(ag)
    }

    /// Returns the 8-bit alpha slice for `row` (`0..g.height`) of glyph `g`.
    #[inline]
    pub fn alpha_row(&self, g: AtlasGlyph, row: usize) -> &[u8] {
        if row >= usize::from(g.height) {
            return &[];
        }
        let stride = usize::from(self.width);
        let start = (usize::from(g.y) + row) * stride + usize::from(g.x);
        let end = start + usize::from(g.width);
        self.pixels.get(start..end).unwrap_or(&[])
    }

    /// Clears all packed glyphs without freeing the backing pixel buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.row_height = 0;
        self.entries.clear();
    }

    /// Returns the number of cached glyphs currently in the atlas.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the atlas holds zero glyphs.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of times the atlas has reset due to becoming full.
    #[inline]
    pub const fn resets(&self) -> u32 {
        self.resets
    }
}

// ---------------------------------------------------------------------------
// 7. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn push_i16(out: &mut Vec<u8>, v: i16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn build_synthetic_ttf() -> Vec<u8> {
        // Tables: head (54), maxp (6), hhea (36), hmtx (12), cmap (fmt4), loca (8), glyf
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
        head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat = 0

        let mut maxp = vec![0u8; 6];
        maxp[4..6].copy_from_slice(&3u16.to_be_bytes()); // numGlyphs = 3 (0: .notdef, 1: tri, 2: compound)

        let mut hhea = vec![0u8; 36];
        hhea[34..36].copy_from_slice(&3u16.to_be_bytes()); // numOfHMetrics = 3

        let mut hmtx = Vec::new();
        push_u16(&mut hmtx, 500);
        push_i16(&mut hmtx, 0);
        push_u16(&mut hmtx, 700);
        push_i16(&mut hmtx, 50);
        push_u16(&mut hmtx, 750);
        push_i16(&mut hmtx, 50);

        // cmap format 4 mapping 'A' (65) -> gid 1, 'B' (66) -> gid 2 via idRangeOffset
        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0); // version
        push_u16(&mut cmap, 1); // numTables
        push_u16(&mut cmap, 3); // platformID (Windows)
        push_u16(&mut cmap, 1); // encodingID (Unicode BMP)
        push_u32(&mut cmap, 12); // offset
        // fmt 4 at offset 12: 2 segments (65..=66, 0xFFFF..=0xFFFF)
        push_u16(&mut cmap, 4); // format
        push_u16(&mut cmap, 36); // length
        push_u16(&mut cmap, 0); // language
        push_u16(&mut cmap, 4); // segCountX2 = 2*2
        push_u16(&mut cmap, 4); // searchRange
        push_u16(&mut cmap, 1); // entrySelector
        push_u16(&mut cmap, 0); // rangeShift
        push_u16(&mut cmap, 66); // endCode[0]
        push_u16(&mut cmap, 0xFFFF); // endCode[1]
        push_u16(&mut cmap, 0); // reservedPad
        push_u16(&mut cmap, 65); // startCode[0]
        push_u16(&mut cmap, 0xFFFF); // startCode[1]
        push_i16(&mut cmap, 0); // idDelta[0]
        push_i16(&mut cmap, 1); // idDelta[1]
        push_u16(&mut cmap, 4); // idRangeOffset[0] -> +4 bytes from here = glyphIdArray[0]
        push_u16(&mut cmap, 0); // idRangeOffset[1]
        push_u16(&mut cmap, 1); // glyphIdArray[0]: 'A' -> 1
        push_u16(&mut cmap, 2); // glyphIdArray[1]: 'B' -> 2

        // glyf:
        // gid 0: empty
        // gid 1: simple triangle (100,0) -> (700,0) -> (400,700)
        let mut g1 = Vec::new();
        push_i16(&mut g1, 1); // numContours
        push_i16(&mut g1, 100);
        push_i16(&mut g1, 0);
        push_i16(&mut g1, 700);
        push_i16(&mut g1, 700);
        push_u16(&mut g1, 2); // endPts[0]
        push_u16(&mut g1, 0); // instructionLength
        // flags: 3 points on-curve, x/y 2-byte signed (0x01 only)
        g1.extend_from_slice(&[0x01, 0x01, 0x01]);
        push_i16(&mut g1, 100);
        push_i16(&mut g1, 600);
        push_i16(&mut g1, -300);
        push_i16(&mut g1, 0);
        push_i16(&mut g1, 0);
        push_i16(&mut g1, 700);
        if !g1.len().is_multiple_of(2) {
            g1.push(0);
        }

        // gid 2: compound referencing gid 1 shifted by (+50, +100)
        let mut g2 = Vec::new();
        push_i16(&mut g2, -1); // compound
        push_i16(&mut g2, 150);
        push_i16(&mut g2, 100);
        push_i16(&mut g2, 750);
        push_i16(&mut g2, 800);
        push_u16(&mut g2, 0x0003); // ARG_1_AND_2_ARE_WORDS | ARGS_ARE_XY_VALUES
        push_u16(&mut g2, 1); // comp_gid = 1
        push_i16(&mut g2, 50);
        push_i16(&mut g2, 100);

        let mut glyf = Vec::new();
        let o0 = 0u16;
        let o1 = 0u16;
        glyf.extend_from_slice(&g1);
        let o2 = (glyf.len() / 2) as u16;
        glyf.extend_from_slice(&g2);
        let o3 = (glyf.len() / 2) as u16;

        let mut loca = Vec::new();
        push_u16(&mut loca, o0);
        push_u16(&mut loca, o1);
        push_u16(&mut loca, o2);
        push_u16(&mut loca, o3);

        let tables: [(&[u8; 4], Vec<u8>); 7] = [
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];

        let mut sfnt = Vec::new();
        push_u32(&mut sfnt, 0x0001_0000);
        push_u16(&mut sfnt, tables.len() as u16);
        push_u16(&mut sfnt, 64);
        push_u16(&mut sfnt, 2);
        push_u16(&mut sfnt, 48);

        let mut offset = 12 + tables.len() * 16;
        for (tag, data) in &tables {
            sfnt.extend_from_slice(*tag);
            push_u32(&mut sfnt, 0);
            push_u32(&mut sfnt, offset as u32);
            push_u32(&mut sfnt, data.len() as u32);
            offset += data.len();
        }
        for (_, data) in tables {
            sfnt.extend_from_slice(&data);
        }
        sfnt
    }

    fn build_cff_index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        push_u16(&mut out, items.len() as u16);
        if items.is_empty() {
            return out;
        }
        out.push(2); // off_size = 2
        let mut off = 1u16;
        push_u16(&mut out, off);
        for item in items {
            off += item.len() as u16;
            push_u16(&mut out, off);
        }
        for item in items {
            out.extend_from_slice(item);
        }
        out
    }

    fn encode_cff_int(v: i32, out: &mut Vec<u8>) {
        if (-107..=107).contains(&v) {
            out.push((v + 139) as u8);
        } else {
            out.push(28);
            push_i16(out, v as i16);
        }
    }

    fn build_synthetic_cff() -> Vec<u8> {
        // CharString 0: .notdef (endchar)
        let cs0 = [14u8];
        // CharString 1: square/curve glyph: rmoveto(100,0), rlineto(600,0), rrcurveto(0,300, -150,400, -300,0), endchar
        let mut cs1 = Vec::new();
        encode_cff_int(100, &mut cs1);
        encode_cff_int(0, &mut cs1);
        cs1.push(21); // rmoveto
        encode_cff_int(600, &mut cs1);
        encode_cff_int(0, &mut cs1);
        cs1.push(5); // rlineto
        for d in [0, 300, -150, 400, -300, 0] {
            encode_cff_int(d, &mut cs1);
        }
        cs1.push(8); // rrcurveto
        cs1.push(14); // endchar

        let cs_index = build_cff_index(&[&cs0, &cs1]);

        let mut priv_dict = Vec::new();
        encode_cff_int(650, &mut priv_dict);
        priv_dict.push(20); // defaultWidthX

        let name_idx = build_cff_index(&[b"TestCFF"]);
        let string_idx = build_cff_index(&[]);
        let gsubr_idx = build_cff_index(&[]);

        // Top DICT size pass: encode offsets with fixed 2-byte ints (tag 28)
        let make_top = |cs_off: i32, priv_off: i32| -> Vec<u8> {
            let mut d = Vec::new();
            d.push(28);
            push_i16(&mut d, cs_off as i16);
            d.push(17); // CharStrings
            d.push(28);
            push_i16(&mut d, priv_dict.len() as i16);
            d.push(28);
            push_i16(&mut d, priv_off as i16);
            d.push(18); // Private
            d
        };

        let dummy_top = build_cff_index(&[&make_top(0, 0)]);
        let cs_off = 4 + name_idx.len() + dummy_top.len() + string_idx.len() + gsubr_idx.len();
        let priv_off = cs_off + cs_index.len();
        let top_idx = build_cff_index(&[&make_top(cs_off as i32, priv_off as i32)]);

        let mut cff = vec![1, 0, 4, 1];
        cff.extend_from_slice(&name_idx);
        cff.extend_from_slice(&top_idx);
        cff.extend_from_slice(&string_idx);
        cff.extend_from_slice(&gsubr_idx);
        cff.extend_from_slice(&cs_index);
        cff.extend_from_slice(&priv_dict);
        cff
    }

    #[test]
    fn truetype_parse_and_rasterize_in_atlas() {
        let ttf_bytes = build_synthetic_ttf();
        let tt = TrueTypeFont::parse(&ttf_bytes).expect("valid synthetic ttf");
        assert_eq!(tt.units_per_em, 1000);
        assert_eq!(tt.map_char('A' as u32), Some(1));
        assert_eq!(tt.map_char('B' as u32), Some(2));
        assert_eq!(tt.advance_units(1), 700.0);

        let mut reg = FontRegistry::new();
        reg.register(0, FontFace::TrueType(tt), None);

        let mut atlas = GlyphAtlas::new(128, 128);
        let key = GlyphKey {
            font_id: 0,
            glyph_id: 1,
            quantized_size: GlyphKey::quantize_size(32.0),
        };
        let ag = atlas
            .get_or_rasterize(key, &reg)
            .expect("rasterized triangle");
        assert!(ag.width > 10 && ag.height > 10);

        let mut has_interior = false;
        let mut has_aa = false;
        for row in 0..usize::from(ag.height) {
            for &a in atlas.alpha_row(ag, row) {
                if a == 255 {
                    has_interior = true;
                } else if a > 0 && a < 255 {
                    has_aa = true;
                }
            }
        }
        assert!(has_interior, "expected solid interior alpha");
        assert!(has_aa, "expected antialiased edge alpha");

        // Compound glyph 'B' -> gid 2
        let key2 = GlyphKey {
            font_id: 0,
            glyph_id: 2,
            quantized_size: GlyphKey::quantize_size(32.0),
        };
        let ag2 = atlas
            .get_or_rasterize(key2, &reg)
            .expect("rasterized compound");
        // Shifting by (+50, +100) font units (+1.6px, +3.2px) shifts bearings and may span
        // one extra pixel column/row at fractional subpixel alignment.
        assert!(ag2.width.abs_diff(ag.width) <= 1);
        assert!(ag2.height.abs_diff(ag.height) <= 1);
        assert!(ag2.bearing_x > ag.bearing_x);
        assert!(ag2.bearing_y > ag.bearing_y);
    }

    #[test]
    fn cff_parse_and_rasterize() {
        let cff_bytes = build_synthetic_cff();
        let cff = CffFont::parse(&cff_bytes).expect("valid synthetic cff");
        assert_eq!(cff.units_per_em, 1000.0);
        assert_eq!(cff.default_width_x, 650.0);

        let mut outline = GlyphOutline::default();
        assert!(cff.glyph_outline(1, &mut outline));
        assert_eq!(outline.advance_units, 650.0);
        assert!(!outline.segs.is_empty());

        let mut alpha = Vec::new();
        let rg = rasterize_outline_to_alpha(&outline, 32.0, &mut alpha).expect("cff rasterized");
        assert!(rg.width > 0 && rg.height > 0);
        assert!(alpha.iter().any(|&a| a > 200));
    }

    #[test]
    fn to_unicode_cmap_parsing_and_surrogates() {
        let cmap_src = b"
/CIDInit /ProcSet findresource begin
begincmap
1 beginbfchar
<0041> <0041>
endbfchar
2 beginbfrange
<0061> <0063> <0061>
<0070> <0071> [<0078> <D83DDE00>]
endbfrange
endcmap
";
        let cmap = ToUnicodeCMap::parse(cmap_src).expect("valid cmap");
        assert_eq!(cmap.map_code(0x41), Some("A"));
        assert_eq!(cmap.map_code(0x61), Some("a"));
        assert_eq!(cmap.map_code(0x62), Some("b"));
        assert_eq!(cmap.map_code(0x63), Some("c"));
        assert_eq!(cmap.map_code(0x70), Some("x"));
        assert_eq!(cmap.map_code(0x71), Some("\u{1F600}"));

        let mut out = Vec::new();
        cmap.push_mapped(0x71, &mut out);
        cmap.push_mapped(0x21, &mut out); // unmapped ASCII fallback
        assert_eq!(out, "\u{1F600}!".as_bytes());
    }

    #[test]
    fn glyph_atlas_cache_shelf_and_reset() {
        let mut reg = FontRegistry::new();
        reg.register(0, FontFace::BuiltinFallback, None);

        let mut atlas = GlyphAtlas::new(48, 48);
        let k1 = GlyphKey {
            font_id: 0,
            glyph_id: b'A' as u32,
            quantized_size: GlyphKey::quantize_size(24.0),
        };
        let g1 = atlas.get_or_rasterize(k1, &reg).expect("first glyph");
        let g1_hit = atlas.get_or_rasterize(k1, &reg).expect("cache hit");
        assert_eq!(g1, g1_hit);
        assert_eq!(atlas.len(), 1);
        assert_eq!(atlas.resets(), 0);

        // Fill until bounded reset triggers
        for ch in b'B'..=b'Z' {
            let k = GlyphKey {
                font_id: 0,
                glyph_id: u32::from(ch),
                quantized_size: GlyphKey::quantize_size(24.0),
            };
            assert!(atlas.get_or_rasterize(k, &reg).is_some());
        }
        assert!(atlas.resets() >= 1);
        assert!(!atlas.is_empty());
    }

    #[test]
    fn cff_bcd_float_parsing() {
        assert_eq!(parse_cff_bcd(&[0x0F]).unwrap(), (0.0, 1));
        assert_eq!(parse_cff_bcd(&[0xE2, 0xA2, 0x5F]).unwrap(), (-2.25, 3));
        assert_eq!(parse_cff_bcd(&[0x0A, 0x00, 0x1F]).unwrap(), (0.001, 3));
        assert_eq!(
            parse_cff_bcd(&[0x0A, 0x00, 0x00, 0x1F]).unwrap(),
            (0.00001, 4)
        );
        assert_eq!(parse_cff_bcd(&[0x1A, 0x5C, 0x3F]).unwrap(), (1.5e-3, 3));
        assert_eq!(parse_cff_bcd(&[0x2A, 0x5B, 0x4F]).unwrap(), (2.5e4, 3));

        let (neg_zero, consumed) = parse_cff_bcd(&[0xE0, 0xFF]).unwrap();
        assert_eq!(consumed, 2);
        assert_eq!(neg_zero, 0.0);
        assert!(neg_zero.is_sign_negative());

        assert!(parse_cff_bcd(&[0xFF]).is_err());
        assert!(parse_cff_bcd(&[0x1A, 0x2A, 0x3F]).is_err());
        assert!(parse_cff_bcd(&[0x1B, 0xFF]).is_err());
        assert!(parse_cff_bcd(&[0x1D, 0xFF]).is_err());
        assert!(parse_cff_bcd(&[0x1E, 0x2F]).is_err());
        assert!(parse_cff_bcd(&[]).is_err());

        assert_eq!(
            parse_cff_bcd(&[0x1B, 0x40, 0x0F]).unwrap(),
            (f64::INFINITY, 3)
        );
        assert_eq!(parse_cff_bcd(&[0x1C, 0x40, 0x0F]).unwrap(), (0.0, 3));
    }

    #[test]
    fn sort_cmap_entries_stable() {
        let mut entries = [
            CMapEntry {
                code: 30,
                utf8_off: 0,
                utf8_len: 1,
            },
            CMapEntry {
                code: 10,
                utf8_off: 1,
                utf8_len: 1,
            },
            CMapEntry {
                code: 20,
                utf8_off: 2,
                utf8_len: 1,
            },
            CMapEntry {
                code: 10,
                utf8_off: 3,
                utf8_len: 1,
            },
            CMapEntry {
                code: 5,
                utf8_off: 4,
                utf8_len: 1,
            },
            CMapEntry {
                code: 20,
                utf8_off: 5,
                utf8_len: 1,
            },
        ];
        sort_cmap_entries(&mut entries);
        let pairs: Vec<(u32, u32)> = entries.iter().map(|e| (e.code, e.utf8_off)).collect();
        assert_eq!(
            pairs,
            vec![(5, 4), (10, 1), (10, 3), (20, 2), (20, 5), (30, 0)]
        );
    }

    #[test]
    fn winansi_and_base_font_classification() {
        assert_eq!(winansi_to_unicode(b'A' as u32), b'A' as u32);
        assert_eq!(winansi_to_unicode(0x80), 0x20AC); // Euro sign
        assert_eq!(winansi_to_unicode(0x93), 0x201C); // Left double quote
        assert_eq!(winansi_to_unicode(0x94), 0x201D); // Right double quote
        assert_eq!(winansi_to_unicode(0x96), 0x2013); // En dash
        assert_eq!(winansi_to_unicode(0x97), 0x2014); // Em dash
        assert_eq!(winansi_to_unicode(0x99), 0x2122); // Trademark

        assert_eq!(
            classify_base_font(b"Helvetica"),
            (SysFamily::Sans, false, false)
        );
        assert_eq!(
            classify_base_font(b"ABCDEF+Helvetica-BoldOblique"),
            (SysFamily::Sans, true, true)
        );
        assert_eq!(
            classify_base_font(b"Times-BoldItalic"),
            (SysFamily::Serif, true, true)
        );
        assert_eq!(
            classify_base_font(b"Courier-Bold"),
            (SysFamily::Mono, true, false)
        );
        assert_eq!(
            classify_base_font(b"CMTT10"),
            (SysFamily::Mono, false, false)
        );
    }

    #[test]
    fn system_truetype_fallback_rasterizes_when_installed() {
        let Some(tt) = load_system_fallback_font(b"Times-Roman") else {
            return;
        };
        let face = FontFace::SystemTrueType(tt);
        let mut outline = GlyphOutline::default();
        assert!(!face.glyph_outline(b' ' as u32, &mut outline));
        assert!(face.glyph_outline(b'A' as u32, &mut outline));
        let mut alpha = Vec::new();
        let rg = rasterize_outline_to_alpha(&outline, 18.0, &mut alpha).expect("rasterized A");
        assert!(rg.width > 0 && rg.height > 0);
        assert!(alpha.iter().any(|&a| a > 128));
    }
}
