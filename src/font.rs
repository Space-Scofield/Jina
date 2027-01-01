//! Step 4: Zero-dependency TrueType/CFF font parser, ToUnicode CMap parser,
//! analytical 8-bit coverage glyph rasterizer, compact fallback vector font,
//! and bounded `GlyphAtlas`.

use std::sync::{Arc, OnceLock};

use crate::PdfError;
use crate::arena::PageArena;
use crate::display_list::FontEntry;
use crate::pdf::ObjRef;
use crate::pdf::object::{PdfDoc, PdfObj, ResolvedObj};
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
/// `cmap` formats 12, 6, 4, and 0, `post` formats 1.0/2.0/2.5, `hmtx` horizontal metrics,
/// and OpenType `OTTO` CFF tables.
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
    #[allow(dead_code)]
    post: TableSpan,
    cmap_3_1: Option<usize>,
    cmap_3_10: Option<usize>,
    cmap_0: Option<usize>,
    cmap_3_0: Option<usize>,
    cmap_1_0: Option<usize>,
    post_names: Vec<(String, u16)>,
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
        let mut post = TableSpan::default();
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
                b"post" => post = span,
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

        let mut cmap_3_1 = None;
        let mut cmap_3_10 = None;
        let mut cmap_0 = None;
        let mut cmap_0_fmt = 0u16;
        let mut cmap_3_0 = None;
        let mut cmap_1_0 = None;
        if let Some(cmap_bytes) = cmap.slice(bytes)
            && let Some(num_sub) = read_u16_be(cmap_bytes, 2)
        {
            for i in 0..usize::from(num_sub) {
                let rec = 4 + i * 8;
                let (Some(plat), Some(enc), Some(sub_off_u32)) = (
                    read_u16_be(cmap_bytes, rec),
                    read_u16_be(cmap_bytes, rec + 2),
                    read_u32_be(cmap_bytes, rec + 4),
                ) else {
                    continue;
                };
                let sub_off = sub_off_u32 as usize;
                let Some(fmt) = read_u16_be(cmap_bytes, sub_off) else {
                    continue;
                };
                if !matches!(fmt, 0 | 4 | 6 | 12) {
                    continue;
                }
                match (plat, enc) {
                    (3, 10) => cmap_3_10 = Some(sub_off),
                    (3, 1) => cmap_3_1 = Some(sub_off),
                    (3, 0) => cmap_3_0 = Some(sub_off),
                    (1, 0) => cmap_1_0 = Some(sub_off),
                    (0, _) => {
                        let prio = match fmt {
                            12 => 4,
                            4 => 3,
                            6 => 2,
                            _ => 1,
                        };
                        if prio > cmap_0_fmt {
                            cmap_0_fmt = prio;
                            cmap_0 = Some(sub_off);
                        }
                    }
                    _ => {}
                }
            }
        }

        let post_names = post
            .slice(bytes)
            .map(|p| parse_post_table(p, num_glyphs))
            .unwrap_or_default();

        Ok(Self {
            data: bytes.to_vec(),
            head,
            maxp,
            loca,
            glyf,
            hhea,
            hmtx,
            cmap,
            post,
            cmap_3_1,
            cmap_3_10,
            cmap_0,
            cmap_3_0,
            cmap_1_0,
            post_names,
            cff,
            units_per_em,
            index_to_loc_format,
            num_glyphs,
            num_h_metrics,
        })
    }

    /// Returns unitsPerEm as `f32`.
    #[inline]
    pub fn units_per_em(&self) -> f32 {
        f32::from(self.units_per_em)
    }

    /// Looks up a glyph ID by PostScript name from the `post` table (or embedded CFF table).
    pub fn gid_by_name(&self, name: &str) -> Option<u16> {
        if let Ok(idx) = self
            .post_names
            .binary_search_by(|(n, _)| n.as_str().cmp(name))
        {
            return Some(self.post_names[idx].1);
        }
        if let Some(cff) = &self.cff {
            return cff.gid_by_name(name);
        }
        None
    }

    /// Looks up a code in a specific `cmap` subtable offset (supports Formats 0, 4, 6, 12).
    fn lookup_cmap_subtable(cmap: &[u8], off: usize, code: u32) -> Option<u16> {
        let fmt = read_u16_be(cmap, off)?;
        match fmt {
            12 => Self::cmap_fmt12(cmap, off, code),
            4 => Self::cmap_fmt4(cmap, off, code),
            6 => Self::cmap_fmt6(cmap, off, code),
            0 if code < 256 => {
                let gid = u16::from(*cmap.get(off.checked_add(6 + code as usize)?)?);
                if gid == 0 { None } else { Some(gid) }
            }
            _ => None,
        }
    }

    /// Maps a Unicode scalar code point via `(3,10)` -> `(3,1)` -> `(0,*)`.
    pub fn map_unicode(&self, cp: u32) -> Option<u16> {
        let cmap = self.cmap.slice(&self.data)?;
        for off in [self.cmap_3_10, self.cmap_3_1, self.cmap_0]
            .into_iter()
            .flatten()
        {
            if let Some(gid) = Self::lookup_cmap_subtable(cmap, off, cp) {
                return Some(gid);
            }
        }
        None
    }

    /// Maps a symbolic character code via MS Symbol `(3,0)` (`0xF000 | code` then `code`).
    pub fn map_symbol(&self, code: u8) -> Option<u16> {
        let cmap = self.cmap.slice(&self.data)?;
        let off = self.cmap_3_0?;
        Self::lookup_cmap_subtable(cmap, off, 0xF000 | u32::from(code))
            .or_else(|| Self::lookup_cmap_subtable(cmap, off, u32::from(code)))
    }

    /// Maps a Mac Roman character code via `(1,0)`.
    pub fn map_mac_roman(&self, code: u8) -> Option<u16> {
        let cmap = self.cmap.slice(&self.data)?;
        let off = self.cmap_1_0?;
        Self::lookup_cmap_subtable(cmap, off, u32::from(code))
    }

    /// Returns `true` if the font contains an MS Symbol `(3,0)` cmap subtable.
    #[inline]
    pub const fn has_symbol_cmap(&self) -> bool {
        self.cmap_3_0.is_some()
    }

    /// Returns `true` if the font contains a Unicode `(3,10)`, `(3,1)`, or `(0,*)` cmap subtable.
    #[inline]
    pub const fn has_unicode_cmap(&self) -> bool {
        self.cmap_3_10.is_some() || self.cmap_3_1.is_some() || self.cmap_0.is_some()
    }

    /// Returns `true` if the font contains a Mac Roman `(1,0)` cmap subtable.
    #[inline]
    pub const fn has_mac_roman_cmap(&self) -> bool {
        self.cmap_1_0.is_some()
    }

    /// Maps a Unicode scalar code point to a TrueType glyph ID (`cmap` Format 12 > 4 > 6 > 0).
    pub fn map_char(&self, code: u32) -> Option<u16> {
        if let Some(gid) = self.map_unicode(code) {
            return Some(gid);
        }
        let cmap = self.cmap.slice(&self.data)?;
        if let Some(off) = self.cmap_1_0
            && let Some(gid) = Self::lookup_cmap_subtable(cmap, off, code)
        {
            return Some(gid);
        }
        if let Some(off) = self.cmap_3_0
            && let Some(gid) = Self::lookup_cmap_subtable(cmap, off, code)
        {
            return Some(gid);
        }
        None
    }

    fn cmap_fmt6(cmap: &[u8], off: usize, code: u32) -> Option<u16> {
        let code16 = u16::try_from(code).ok()?;
        let first_code = read_u16_be(cmap, off.checked_add(6)?)?;
        let entry_count = read_u16_be(cmap, off.checked_add(8)?)?;
        let idx = code16.checked_sub(first_code)?;
        if idx >= entry_count {
            return None;
        }
        let gid = read_u16_be(cmap, off.checked_add(10 + usize::from(idx) * 2)?)?;
        if gid == 0 { None } else { Some(gid) }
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

/// Standard 258 Macintosh PostScript glyph names (`post` Format 1.0 & 2.0).
static MAC_GLYPH_NAMES: [&str; 258] = [
    ".notdef",
    ".null",
    "nonmarkingreturn",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "grave",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
    "Adieresis",
    "Aring",
    "Ccedilla",
    "Eacute",
    "Ntilde",
    "Odieresis",
    "Udieresis",
    "aacute",
    "agrave",
    "acircumflex",
    "adieresis",
    "atilde",
    "aring",
    "ccedilla",
    "eacute",
    "egrave",
    "ecircumflex",
    "edieresis",
    "iacute",
    "igrave",
    "icircumflex",
    "idieresis",
    "ntilde",
    "oacute",
    "ograve",
    "ocircumflex",
    "odieresis",
    "otilde",
    "uacute",
    "ugrave",
    "ucircumflex",
    "udieresis",
    "dagger",
    "degree",
    "cent",
    "sterling",
    "section",
    "bullet",
    "paragraph",
    "germandbls",
    "registered",
    "copyright",
    "trademark",
    "acute",
    "dieresis",
    "notequal",
    "AE",
    "Oslash",
    "infinity",
    "plusminus",
    "lessequal",
    "greaterequal",
    "yen",
    "mu",
    "partialdiff",
    "summation",
    "product",
    "pi",
    "integral",
    "ordfeminine",
    "ordmasculine",
    "Omega",
    "ae",
    "oslash",
    "questiondown",
    "exclamdown",
    "logicalnot",
    "radical",
    "florin",
    "approxequal",
    "Delta",
    "guillemotleft",
    "guillemotright",
    "ellipsis",
    "nonbreakingspace",
    "Agrave",
    "Atilde",
    "Otilde",
    "OE",
    "oe",
    "endash",
    "emdash",
    "quotedblleft",
    "quotedblright",
    "quoteleft",
    "quoteright",
    "divide",
    "lozenge",
    "ydieresis",
    "Ydieresis",
    "fraction",
    "currency",
    "guilsinglleft",
    "guilsinglright",
    "fi",
    "fl",
    "daggerdbl",
    "periodcentered",
    "quotesinglbase",
    "quotedblbase",
    "perthousand",
    "Acircumflex",
    "Ecircumflex",
    "Aacute",
    "Edieresis",
    "Egrave",
    "Iacute",
    "Icircumflex",
    "Idieresis",
    "Igrave",
    "Oacute",
    "Ocircumflex",
    "apple",
    "Ograve",
    "Uacute",
    "Ucircumflex",
    "Ugrave",
    "dotlessi",
    "circumflex",
    "tilde",
    "macron",
    "breve",
    "dotaccent",
    "ring",
    "cedilla",
    "hungarumlaut",
    "ogonek",
    "caron",
    "Lslash",
    "lslash",
    "Scaron",
    "scaron",
    "Zcaron",
    "zcaron",
    "brokenbar",
    "Eth",
    "eth",
    "Yacute",
    "yacute",
    "Thorn",
    "thorn",
    "minus",
    "multiply",
    "onesuperior",
    "twosuperior",
    "threesuperior",
    "onehalf",
    "onequarter",
    "threequarters",
    "franc",
    "Gbreve",
    "gbreve",
    "Idotaccent",
    "Scedilla",
    "scedilla",
    "Cacute",
    "cacute",
    "Ccaron",
    "ccaron",
    "dcroat",
];

fn parse_post_table(post: &[u8], num_glyphs: u16) -> Vec<(String, u16)> {
    let Some(version) = read_u32_be(post, 0) else {
        return Vec::new();
    };
    let mut names: Vec<(String, u16)> = Vec::new();
    let max_g = usize::from(num_glyphs).min(65535);
    match version {
        0x0001_0000 => {
            let count = max_g.min(MAC_GLYPH_NAMES.len());
            names.reserve(count);
            for (gid, &n) in MAC_GLYPH_NAMES.iter().enumerate().take(count) {
                names.push((n.to_owned(), gid as u16));
            }
        }
        0x0002_0000 => {
            let Some(table_glyphs) = read_u16_be(post, 32) else {
                return Vec::new();
            };
            let count = usize::from(table_glyphs).min(max_g);
            let idx_base = 34usize;
            let Some(str_base) = idx_base.checked_add(usize::from(table_glyphs) * 2) else {
                return Vec::new();
            };
            if str_base > post.len() {
                return Vec::new();
            }
            // Collect Pascal strings in order
            let mut extra: Vec<&str> = Vec::new();
            let mut pos = str_base;
            while pos < post.len() && extra.len() < 65535 {
                let len = usize::from(post[pos]);
                pos += 1;
                let Some(end) = pos.checked_add(len).filter(|&e| e <= post.len()) else {
                    break;
                };
                if let Ok(s) = core::str::from_utf8(&post[pos..end]) {
                    extra.push(s);
                } else {
                    extra.push("");
                }
                pos = end;
            }
            names.reserve(count);
            for gid in 0..count {
                let Some(ni) = read_u16_be(post, idx_base + gid * 2) else {
                    break;
                };
                let n = if usize::from(ni) < MAC_GLYPH_NAMES.len() {
                    MAC_GLYPH_NAMES[usize::from(ni)]
                } else {
                    let eidx = usize::from(ni) - MAC_GLYPH_NAMES.len();
                    extra.get(eidx).copied().unwrap_or("")
                };
                if !n.is_empty() {
                    names.push((n.to_owned(), gid as u16));
                }
            }
        }
        0x0002_5000 => {
            let Some(table_glyphs) = read_u16_be(post, 32) else {
                return Vec::new();
            };
            let count = usize::from(table_glyphs).min(max_g);
            names.reserve(count);
            for gid in 0..count {
                let Some(&off_u8) = post.get(34 + gid) else {
                    break;
                };
                let idx = (gid as isize) + isize::from(off_u8 as i8);
                if idx >= 0 && (idx as usize) < MAC_GLYPH_NAMES.len() {
                    names.push((MAC_GLYPH_NAMES[idx as usize].to_owned(), gid as u16));
                }
            }
        }
        _ => return Vec::new(),
    }
    names.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    names.dedup_by(|a, b| a.0 == b.0);
    names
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
const MAX_CFF_OPS: usize = 16_384;

/// Zero-dependency CFF v1 / Type 1C CharString font parser.
#[derive(Debug, Clone)]
pub struct CffFont {
    data: Vec<u8>,
    charstrings: CffIndex,
    global_subrs: CffIndex,
    local_subrs: CffIndex,
    #[allow(dead_code)]
    strings: CffIndex,
    name_to_gid: Vec<(String, u16)>,
    cid_to_gid: Vec<(u16, u16)>,
    encoding: [Option<u16>; 256],
    is_cid: bool,
    has_custom_charset: bool,
    pub font_matrix: [f32; 6],
    pub units_per_em: f32,
    pub default_width_x: f32,
    pub nominal_width_x: f32,
}

#[derive(Default)]
struct CffDictValues {
    charset_off: Option<usize>,
    encoding_off: Option<usize>,
    charstrings_off: Option<usize>,
    private_range: Option<(usize, usize)>,
    font_matrix: Option<[f32; 6]>,
    units_per_em: Option<f32>,
    is_cid: bool,
    subrs_rel: Option<usize>,
    default_width_x: f32,
    nominal_width_x: f32,
}

/// First 391 standard CFF strings (SIDs 0..=390), compact subset covering Standard/ISOAdobe/Expert.
fn cff_std_string(sid: u16) -> Option<&'static str> {
    const TABLE: [&str; 391] = [
        ".notdef",
        "space",
        "exclam",
        "quotedbl",
        "numbersign",
        "dollar",
        "percent",
        "ampersand",
        "quoteright",
        "parenleft",
        "parenright",
        "asterisk",
        "plus",
        "comma",
        "hyphen",
        "period",
        "slash",
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "colon",
        "semicolon",
        "less",
        "equal",
        "greater",
        "question",
        "at",
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "J",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
        "Z",
        "bracketleft",
        "backslash",
        "bracketright",
        "asciicircum",
        "underscore",
        "quoteleft",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "braceleft",
        "bar",
        "braceright",
        "asciitilde",
        "exclamdown",
        "cent",
        "sterling",
        "fraction",
        "yen",
        "florin",
        "section",
        "currency",
        "quotesingle",
        "quotedblleft",
        "guillemotleft",
        "guilsinglleft",
        "guilsinglright",
        "fi",
        "fl",
        "endash",
        "dagger",
        "daggerdbl",
        "periodcentered",
        "paragraph",
        "bullet",
        "quotesinglbase",
        "quotedblbase",
        "quotedblright",
        "guillemotright",
        "ellipsis",
        "perthousand",
        "questiondown",
        "grave",
        "acute",
        "circumflex",
        "tilde",
        "macron",
        "breve",
        "dotaccent",
        "dieresis",
        "ring",
        "cedilla",
        "hungarumlaut",
        "ogonek",
        "caron",
        "emdash",
        "AE",
        "ordfeminine",
        "Lslash",
        "Oslash",
        "OE",
        "ordmasculine",
        "ae",
        "dotlessi",
        "lslash",
        "oslash",
        "oe",
        "germandbls",
        "onesuperior",
        "logicalnot",
        "mu",
        "trademark",
        "Eth",
        "onehalf",
        "plusminus",
        "Thorn",
        "onequarter",
        "divide",
        "brokenbar",
        "degree",
        "thorn",
        "threequarters",
        "twosuperior",
        "registered",
        "minus",
        "eth",
        "multiply",
        "threesuperior",
        "copyright",
        "Aacute",
        "Acircumflex",
        "Adieresis",
        "Agrave",
        "Aring",
        "Atilde",
        "Ccedilla",
        "Eacute",
        "Ecircumflex",
        "Edieresis",
        "Egrave",
        "Iacute",
        "Icircumflex",
        "Idieresis",
        "Igrave",
        "Ntilde",
        "Oacute",
        "Ocircumflex",
        "Odieresis",
        "Ograve",
        "Otilde",
        "Scaron",
        "Uacute",
        "Ucircumflex",
        "Udieresis",
        "Ugrave",
        "Yacute",
        "Ydieresis",
        "Zcaron",
        "aacute",
        "acircumflex",
        "adieresis",
        "agrave",
        "aring",
        "atilde",
        "ccedilla",
        "eacute",
        "ecircumflex",
        "edieresis",
        "egrave",
        "iacute",
        "icircumflex",
        "idieresis",
        "igrave",
        "ntilde",
        "oacute",
        "ocircumflex",
        "odieresis",
        "ograve",
        "otilde",
        "scaron",
        "uacute",
        "ucircumflex",
        "udieresis",
        "ugrave",
        "yacute",
        "ydieresis",
        "zcaron",
        "exclamsmall",
        "Hungarumlautsmall",
        "dollaroldstyle",
        "dollarsuperior",
        "ampersandsmall",
        "Acutesmall",
        "parenleftsuperior",
        "parenrightsuperior",
        "266 ff",
        "onedotenleader",
        "zerooldstyle",
        "oneoldstyle",
        "twooldstyle",
        "threeoldstyle",
        "fouroldstyle",
        "fiveoldstyle",
        "sixoldstyle",
        "sevenoldstyle",
        "eightoldstyle",
        "nineoldstyle",
        "commasuperior",
        "threequartersemdash",
        "periodsuperior",
        "questionsmall",
        "asuperior",
        "bsuperior",
        "centsuperior",
        "dsuperior",
        "esuperior",
        "isuperior",
        "lsuperior",
        "msuperior",
        "nsuperior",
        "osuperior",
        "rsuperior",
        "ssuperior",
        "tsuperior",
        "ff",
        "ffi",
        "ffl",
        "parenleftinferior",
        "parenrightinferior",
        "Circumflexsmall",
        "hyphensuperior",
        "Gravesmall",
        "Asmall",
        "Bsmall",
        "Csmall",
        "Dsmall",
        "Esmall",
        "Fsmall",
        "Gsmall",
        "Hsmall",
        "Ismall",
        "Jsmall",
        "Ksmall",
        "Lsmall",
        "Msmall",
        "Nsmall",
        "Osmall",
        "Psmall",
        "Qsmall",
        "Rsmall",
        "Ssmall",
        "Tsmall",
        "Usmall",
        "Vsmall",
        "Wsmall",
        "Xsmall",
        "Ysmall",
        "Zsmall",
        "colonmonetary",
        "onefitted",
        "rupiah",
        "Tildesmall",
        "exclamdownsmall",
        "centoldstyle",
        "Lslashsmall",
        "Scaronsmall",
        "Zcaronsmall",
        "Dieresissmall",
        "Brevesmall",
        "Caronsmall",
        "Dotaccentsmall",
        "Macronsmall",
        "figuredash",
        "hypheninferior",
        "Ogoneksmall",
        "Ringsmall",
        "Cedillasmall",
        "questiondownsmall",
        "oneeighth",
        "threeeighths",
        "fiveeighths",
        "seveneighths",
        "onethird",
        "twothirds",
        "zerosuperior",
        "foursuperior",
        "fivesuperior",
        "sixsuperior",
        "sevensuperior",
        "eightsuperior",
        "ninesuperior",
        "zeroinferior",
        "oneinferior",
        "twoinferior",
        "threeinferior",
        "fourinferior",
        "fiveinferior",
        "sixinferior",
        "seveninferior",
        "eightinferior",
        "nineinferior",
        "centinferior",
        "dollarinferior",
        "periodinferior",
        "commainferior",
        "Agravesmall",
        "Aacutesmall",
        "Acircumflexsmall",
        "Atildesmall",
        "Adieresissmall",
        "Aringsmall",
        "AEsmall",
        "Ccedillasmall",
        "Egravesmall",
        "Eacutesmall",
        "Ecircumflexsmall",
        "Edieresissmall",
        "Igravesmall",
        "Iacutesmall",
        "Icircumflexsmall",
        "Idieresissmall",
        "Ethsmall",
        "Ntildesmall",
        "Ogravesmall",
        "Oacutesmall",
        "Ocircumflexsmall",
        "Otildesmall",
        "Odieresissmall",
        "OEsmall",
        "Oslashsmall",
        "Ugravesmall",
        "Uacutesmall",
        "Ucircumflexsmall",
        "Udieresissmall",
        "Yacutesmall",
        "Thornsmall",
        "Ydieresissmall",
        "001.000",
        "001.001",
        "001.002",
        "001.003",
        "Black",
        "Bold",
        "Book",
        "Light",
        "Medium",
        "Regular",
        "Roman",
        "Semibold",
    ];
    TABLE.get(usize::from(sid)).copied()
}

/// Predefined CFF StandardEncoding (code -> SID).
const CFF_STANDARD_ENCODING: [u16; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 96,
    97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 0, 111, 112, 113, 114, 0,
    115, 116, 117, 118, 119, 120, 121, 122, 0, 123, 0, 124, 125, 126, 127, 128, 129, 130, 131, 0,
    132, 133, 134, 135, 136, 137, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 138, 0, 139,
    0, 0, 0, 0, 140, 141, 142, 143, 0, 0, 0, 0, 0, 144, 0, 0, 0, 145, 0, 0, 146, 147, 148, 149, 0,
    0, 0, 0,
];

fn lookup_cff_string<'a>(data: &'a [u8], strings: &CffIndex, sid: u16) -> Option<&'a str> {
    if sid < 391 {
        cff_std_string(sid)
    } else {
        let raw = strings.get(data, sid - 391)?;
        core::str::from_utf8(raw).ok()
    }
}

fn parse_cff_charset(data: &[u8], off: usize, n_glyphs: usize) -> Vec<u16> {
    let mut sids = Vec::with_capacity(n_glyphs);
    if n_glyphs == 0 {
        return sids;
    }
    sids.push(0); // GID 0 is always .notdef (SID/CID 0)
    if n_glyphs == 1 {
        return sids;
    }
    match off {
        0 => {
            // ISOAdobe: SIDs 1..=228
            for gid in 1..n_glyphs {
                if gid <= 228 {
                    sids.push(gid as u16);
                } else {
                    sids.push(0);
                }
            }
            return sids;
        }
        1 => {
            // Expert charset (compact subset fallback)
            for gid in 1..n_glyphs {
                sids.push(gid as u16);
            }
            return sids;
        }
        2 => {
            // ExpertSubset charset (compact subset fallback)
            for gid in 1..n_glyphs {
                sids.push(gid as u16);
            }
            return sids;
        }
        _ => {}
    }
    let Some(&fmt) = data.get(off) else {
        return sids;
    };
    let mut pos = off + 1;
    match fmt {
        0 => {
            for _ in 1..n_glyphs {
                let Some(sid) = read_u16_be(data, pos) else {
                    break;
                };
                pos += 2;
                sids.push(sid);
            }
        }
        1 => {
            while sids.len() < n_glyphs {
                let (Some(first), Some(&n_left)) = (read_u16_be(data, pos), data.get(pos + 2))
                else {
                    break;
                };
                pos += 3;
                let count = (usize::from(n_left) + 1).min(n_glyphs - sids.len());
                for i in 0..count {
                    sids.push(first.saturating_add(i as u16));
                }
            }
        }
        2 => {
            while sids.len() < n_glyphs {
                let (Some(first), Some(n_left)) =
                    (read_u16_be(data, pos), read_u16_be(data, pos + 2))
                else {
                    break;
                };
                pos += 4;
                let count = (usize::from(n_left) + 1).min(n_glyphs - sids.len());
                for i in 0..count {
                    sids.push(first.saturating_add(i as u16));
                }
            }
        }
        _ => {}
    }
    sids
}

fn parse_cff_encoding(
    data: &[u8],
    off: usize,
    n_glyphs: usize,
    charset: &[u16],
) -> [Option<u16>; 256] {
    let mut enc = [None; 256];
    if off == 0 || off == 1 {
        // Predefined StandardEncoding (0) / ExpertEncoding (1)
        let mut sid_to_gid: Vec<(u16, u16)> = charset
            .iter()
            .enumerate()
            .map(|(gid, &sid)| (sid, gid as u16))
            .collect();
        sid_to_gid.sort_by_key(|&(s, _)| s);
        for (code, &sid) in CFF_STANDARD_ENCODING.iter().enumerate() {
            if sid != 0
                && let Ok(i) = sid_to_gid.binary_search_by_key(&sid, |&(s, _)| s)
            {
                enc[code] = Some(sid_to_gid[i].1);
            }
        }
        return enc;
    }
    let Some(&raw_fmt) = data.get(off) else {
        return enc;
    };
    let fmt = raw_fmt & 0x7F;
    let has_suppl = (raw_fmt & 0x80) != 0;
    let mut pos = off + 1;
    match fmt {
        0 => {
            let Some(&n_codes) = data.get(pos) else {
                return enc;
            };
            pos += 1;
            let count = usize::from(n_codes).min(n_glyphs.saturating_sub(1));
            for i in 0..count {
                let Some(&code) = data.get(pos + i) else {
                    break;
                };
                enc[usize::from(code)] = Some((i + 1) as u16);
            }
            pos += usize::from(n_codes);
        }
        1 => {
            let Some(&n_ranges) = data.get(pos) else {
                return enc;
            };
            pos += 1;
            let mut gid = 1usize;
            for _ in 0..usize::from(n_ranges) {
                let (Some(&first), Some(&n_left)) = (data.get(pos), data.get(pos + 1)) else {
                    break;
                };
                pos += 2;
                for j in 0..=usize::from(n_left) {
                    let c = usize::from(first) + j;
                    if c < 256 && gid < n_glyphs {
                        enc[c] = Some(gid as u16);
                    }
                    gid += 1;
                }
            }
        }
        _ => return enc,
    }
    if has_suppl && let Some(&n_sups) = data.get(pos) {
        pos += 1;
        let mut sid_to_gid: Vec<(u16, u16)> = charset
            .iter()
            .enumerate()
            .map(|(gid, &sid)| (sid, gid as u16))
            .collect();
        sid_to_gid.sort_by_key(|&(s, _)| s);
        for _ in 0..usize::from(n_sups) {
            let (Some(&code), Some(sid)) = (data.get(pos), read_u16_be(data, pos + 1)) else {
                break;
            };
            pos += 3;
            if let Ok(i) = sid_to_gid.binary_search_by_key(&sid, |&(s, _)| s) {
                enc[usize::from(code)] = Some(sid_to_gid[i].1);
            }
        }
    }
    enc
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
        let (strings, pos) = CffIndex::parse(bytes, pos)?;
        let (global_subrs, _pos) = CffIndex::parse(bytes, pos)?;

        let top_vals = parse_cff_dict(top_dict, false)?;
        let font_matrix = top_vals
            .font_matrix
            .unwrap_or([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]);
        let units_per_em = top_vals.units_per_em.unwrap_or(1000.0);
        let cs_off = top_vals
            .charstrings_off
            .ok_or(PdfError::InvalidFont("cff missing CharStrings"))?;
        let (charstrings, _) = CffIndex::parse(bytes, cs_off)?;
        let n_glyphs = usize::from(charstrings.count);

        let charset_sids = parse_cff_charset(bytes, top_vals.charset_off.unwrap_or(0), n_glyphs);
        let mut name_to_gid = Vec::new();
        let mut cid_to_gid = Vec::new();
        if top_vals.is_cid {
            cid_to_gid.reserve(charset_sids.len());
            for (gid, &cid) in charset_sids.iter().enumerate() {
                cid_to_gid.push((cid, gid as u16));
            }
            cid_to_gid.sort_by_key(|&(c, _)| c);
            cid_to_gid.dedup_by_key(|e| e.0);
        } else {
            name_to_gid.reserve(charset_sids.len());
            for (gid, &sid) in charset_sids.iter().enumerate() {
                if let Some(name) = lookup_cff_string(bytes, &strings, sid) {
                    name_to_gid.push((name.to_owned(), gid as u16));
                }
            }
            name_to_gid.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            name_to_gid.dedup_by(|a, b| a.0 == b.0);
        }

        let encoding = if top_vals.is_cid {
            [None; 256]
        } else {
            parse_cff_encoding(
                bytes,
                top_vals.encoding_off.unwrap_or(0),
                n_glyphs,
                &charset_sids,
            )
        };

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
            strings,
            name_to_gid,
            cid_to_gid,
            encoding,
            is_cid: top_vals.is_cid,
            has_custom_charset: top_vals.charset_off.is_some(),
            font_matrix,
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

    /// Returns `true` if this is a CID-keyed CFF font (`ROS` operator present).
    #[inline]
    pub const fn is_cid(&self) -> bool {
        self.is_cid
    }

    /// Returns `true` if the CFF Top DICT specified an explicit charset offset.
    #[inline]
    pub const fn has_custom_charset(&self) -> bool {
        self.has_custom_charset
    }

    /// Returns unitsPerEm computed from `FontMatrix` (default 1000.0).
    #[inline]
    pub const fn units_per_em(&self) -> f32 {
        self.units_per_em
    }

    /// Looks up a glyph ID by PostScript glyph name in the CFF charset.
    #[inline]
    pub fn gid_by_name(&self, name: &str) -> Option<u16> {
        self.name_to_gid
            .binary_search_by(|(n, _)| n.as_str().cmp(name))
            .ok()
            .map(|i| self.name_to_gid[i].1)
    }

    /// Looks up a glyph ID by CID in a CID-keyed CFF font.
    #[inline]
    pub fn gid_by_cid(&self, cid: u16) -> Option<u16> {
        self.cid_to_gid
            .binary_search_by_key(&cid, |&(c, _)| c)
            .ok()
            .map(|i| self.cid_to_gid[i].1)
    }

    /// Looks up a glyph ID by character code in the CFF internal `Encoding`.
    #[inline]
    pub fn gid_by_code(&self, code: u8) -> Option<u16> {
        self.encoding[usize::from(code)]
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
            ops: 0,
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
                    15 => {
                        if let Some(&v) = args.first()
                            && v >= 0.0
                        {
                            out.charset_off = Some(v as usize);
                        }
                    }
                    16 => {
                        if let Some(&v) = args.first()
                            && v >= 0.0
                        {
                            out.encoding_off = Some(v as usize);
                        }
                    }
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
                    0x0C07 if args.len() >= 6 => {
                        let m = [
                            args[0] as f32,
                            args[1] as f32,
                            args[2] as f32,
                            args[3] as f32,
                            args[4] as f32,
                            args[5] as f32,
                        ];
                        if m.iter().all(|v| v.is_finite()) {
                            out.font_matrix = Some(m);
                            if m[0].abs() > 1e-9 {
                                let raw_upm = 1.0 / m[0].abs();
                                if raw_upm.is_finite() && raw_upm > 0.0 {
                                    let upm = if (raw_upm - raw_upm.round()).abs() < 1e-2 {
                                        raw_upm.round()
                                    } else {
                                        raw_upm
                                    };
                                    out.units_per_em = Some(upm);
                                }
                            }
                        }
                    }
                    0x0C07 if !args.is_empty() && args[0].abs() > 1e-9 => {
                        let raw_upm = (1.0 / args[0].abs()) as f32;
                        if raw_upm.is_finite() && raw_upm > 0.0 {
                            let upm = if (raw_upm - raw_upm.round()).abs() < 1e-2 {
                                raw_upm.round()
                            } else {
                                raw_upm
                            };
                            out.units_per_em = Some(upm);
                        }
                    }
                    0x0C1E => {
                        // ROS (12 30): marks CID-keyed CFF font
                        out.is_cid = true;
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
    ops: usize,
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
            self.ops = self.ops.saturating_add(1);
            if self.ops > MAX_CFF_OPS || out.segs.len() >= MAX_GLYPH_SEGMENTS {
                return false;
            }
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
                    if self.ops > MAX_CFF_OPS || out.segs.len() >= MAX_GLYPH_SEGMENTS {
                        return false;
                    }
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
// 3B. Adobe Type 1 Font Parser (PFB / Length1+Length2 / PFA + eexec)
// ---------------------------------------------------------------------------

const MAX_TYPE1_OPS: usize = 16_384;
const MAX_TYPE1_SUBRS: usize = 4096;
const MAX_TYPE1_GLYPHS: usize = 8192;

/// Zero-dependency Adobe Type 1 (`/FontFile`) font parser with `eexec` decryption
/// and Type 1 CharString interpreter.
#[derive(Debug, Clone)]
pub struct Type1Font {
    pub font_matrix: [f32; 6],
    pub units_per_em: f32,
    encoding: Vec<(u8, String)>,
    subrs: Vec<Vec<u8>>,
    charstrings: Vec<(String, Vec<u8>)>, // sorted by glyph name
}

fn type1_decrypt(src: &[u8], mut r: u16, skip: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len().saturating_sub(skip));
    for (i, &cipher) in src.iter().enumerate() {
        let plain = cipher ^ ((r >> 8) as u8);
        r = u16::from(cipher)
            .wrapping_add(r)
            .wrapping_mul(52845)
            .wrapping_add(22719);
        if i >= skip {
            out.push(plain);
        }
    }
    out
}

fn parse_pfb_segments(bytes: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if bytes.len() < 6 || bytes[0] != 0x80 || (bytes[1] != 1 && bytes[1] != 2) {
        return None;
    }
    let mut ascii_part = Vec::new();
    let mut bin_part = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] != 0x80 {
            break;
        }
        let seg_type = *bytes.get(pos + 1)?;
        if seg_type == 3 {
            break;
        }
        let seg_len = u32::from_le_bytes([
            *bytes.get(pos + 2)?,
            *bytes.get(pos + 3)?,
            *bytes.get(pos + 4)?,
            *bytes.get(pos + 5)?,
        ]) as usize;
        pos += 6;
        let end = pos.checked_add(seg_len).filter(|&e| e <= bytes.len())?;
        let chunk = &bytes[pos..end];
        if seg_type == 1 {
            ascii_part.extend_from_slice(chunk);
        } else if seg_type == 2 {
            bin_part.extend_from_slice(chunk);
        }
        pos = end;
    }
    Some((ascii_part, bin_part))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn is_hex_byte(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn decode_pfa_hex(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in src {
        if crate::simd_lexer::is_pdf_ws(b) {
            continue;
        }
        let Ok(nib) = hex_nibble(b) else {
            break;
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nib);
        } else {
            hi = Some(nib);
        }
    }
    out
}

fn parse_type1_number(tok: &[u8]) -> Option<f32> {
    core::str::from_utf8(tok)
        .ok()?
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_type1_header_matrix(ascii: &[u8]) -> ([f32; 6], f32) {
    let mut m = [0.001f32, 0.0, 0.0, 0.001, 0.0, 0.0];
    if let Some(pos) = find_bytes(ascii, b"/FontMatrix") {
        let rest = &ascii[pos + 11..];
        let Some(open) = rest.iter().position(|&b| b == b'[' || b == b'{') else {
            return (m, 1000.0);
        };
        let rest = &rest[open + 1..];
        let Some(close) = rest.iter().position(|&b| b == b']' || b == b'}') else {
            return (m, 1000.0);
        };
        let mut vals = [0.0f32; 6];
        let mut count = 0usize;
        for part in rest[..close].split(|&b| crate::simd_lexer::is_pdf_ws(b)) {
            if part.is_empty() {
                continue;
            }
            if count < 6
                && let Some(v) = parse_type1_number(part)
            {
                vals[count] = v;
                count += 1;
            }
        }
        if count == 6 && vals[0].abs() > 1e-9 {
            m = vals;
        }
    }
    let raw_upm = (1.0 / m[0].abs()).max(1.0);
    let upm = if raw_upm.is_finite() {
        if (raw_upm - raw_upm.round()).abs() < 1e-2 {
            raw_upm.round()
        } else {
            raw_upm
        }
    } else {
        1000.0
    };
    (m, upm)
}

fn parse_type1_encoding(ascii: &[u8]) -> Vec<(u8, String)> {
    let mut enc: Vec<(u8, String)> = Vec::new();
    let Some(pos) = find_bytes(ascii, b"/Encoding") else {
        return enc;
    };
    let tail = &ascii[pos + 9..ascii.len().min(pos + 65536)];
    if let Some(std_pos) = tail
        .iter()
        .position(|&b| !crate::simd_lexer::is_pdf_ws(b))
        .map(|i| &tail[i..])
        && std_pos.starts_with(b"StandardEncoding")
    {
        for code in 0u8..=255 {
            if let Some(name) = standard_code_to_name(code) {
                enc.push((code, name.to_owned()));
            }
        }
        return enc;
    }
    // Parse `dup <code> /<name> put` up to the `def` token (not the `def` inside `/.notdef`).
    let slice = tail;
    let mut tokens: Vec<&[u8]> = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        while i < slice.len() && crate::simd_lexer::is_pdf_ws(slice[i]) {
            i += 1;
        }
        if i >= slice.len() {
            break;
        }
        if slice[i] == b'%' {
            while i < slice.len() && slice[i] != b'\n' && slice[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < slice.len() && !crate::simd_lexer::is_pdf_ws(slice[i]) {
            i += 1;
        }
        if &slice[start..i] == b"def" {
            break;
        }
        tokens.push(&slice[start..i]);
    }
    let mut ti = 0usize;
    while ti + 3 < tokens.len() {
        if tokens[ti] == b"dup"
            && tokens[ti + 3] == b"put"
            && let Ok(code_str) = core::str::from_utf8(tokens[ti + 1])
            && let Ok(code_u) = code_str.parse::<u16>()
            && code_u < 256
            && let Some(name_bytes) = tokens[ti + 2].strip_prefix(b"/")
            && let Ok(name) = core::str::from_utf8(name_bytes)
        {
            enc.push((code_u as u8, name.to_owned()));
            ti += 4;
            continue;
        }
        ti += 1;
    }
    enc.sort_by_key(|&(c, _)| c);
    enc.dedup_by_key(|e| e.0);
    enc
}

fn parse_type1_len_iv(priv_data: &[u8]) -> usize {
    let Some(pos) = find_bytes(priv_data, b"/lenIV") else {
        return 4;
    };
    let rest = &priv_data[pos + 6..];
    let Some(start) = rest.iter().position(|&b| !crate::simd_lexer::is_pdf_ws(b)) else {
        return 4;
    };
    let mut end = start;
    while end < rest.len() && (rest[end].is_ascii_digit() || rest[end] == b'-') {
        end += 1;
    }
    if let Ok(s) = core::str::from_utf8(&rest[start..end])
        && let Ok(v) = s.parse::<i32>()
    {
        return if v < 0 { 0 } else { (v as usize).min(16) };
    }
    4
}

fn parse_type1_len_iv_raw(priv_data: &[u8]) -> i32 {
    let Some(pos) = find_bytes(priv_data, b"/lenIV") else {
        return 4;
    };
    let rest = &priv_data[pos + 6..];
    let Some(start) = rest.iter().position(|&b| !crate::simd_lexer::is_pdf_ws(b)) else {
        return 4;
    };
    let mut end = start;
    while end < rest.len() && (rest[end].is_ascii_digit() || rest[end] == b'-') {
        end += 1;
    }
    if let Ok(s) = core::str::from_utf8(&rest[start..end])
        && let Ok(v) = s.parse::<i32>()
    {
        return v;
    }
    4
}

fn skip_ws_ps(data: &[u8], mut pos: usize) -> usize {
    while pos < data.len() && crate::simd_lexer::is_pdf_ws(data[pos]) {
        pos += 1;
    }
    pos
}

fn read_ps_token(data: &[u8], mut pos: usize) -> Option<(&[u8], usize)> {
    pos = skip_ws_ps(data, pos);
    if pos >= data.len() {
        return None;
    }
    let start = pos;
    while pos < data.len() && !crate::simd_lexer::is_pdf_ws(data[pos]) {
        pos += 1;
    }
    Some((&data[start..pos], pos))
}

fn parse_type1_subrs(priv_data: &[u8], len_iv_raw: i32) -> Vec<Vec<u8>> {
    let mut subrs: Vec<Vec<u8>> = Vec::new();
    let Some(pos) = find_bytes(priv_data, b"/Subrs") else {
        return subrs;
    };
    let mut cur = pos + 6;
    let Some((count_tok, next)) = read_ps_token(priv_data, cur) else {
        return subrs;
    };
    cur = next;
    let Ok(count_s) = core::str::from_utf8(count_tok) else {
        return subrs;
    };
    let Ok(count) = count_s.parse::<usize>() else {
        return subrs;
    };
    let cap = count.min(MAX_TYPE1_SUBRS);
    subrs.resize_with(cap, Vec::new);

    // Expect `array`
    if let Some((arr_tok, next)) = read_ps_token(priv_data, cur)
        && arr_tok == b"array"
    {
        cur = next;
    }

    let len_iv = if len_iv_raw < 0 {
        0
    } else {
        (len_iv_raw as usize).min(16)
    };
    let mut parsed = 0usize;
    while cur < priv_data.len() && parsed < MAX_TYPE1_SUBRS {
        let Some((tok, next)) = read_ps_token(priv_data, cur) else {
            break;
        };
        if tok == b"ND" || tok == b"|-" || tok == b"def" || tok == b"noaccess" || tok == b"readonly"
        {
            break;
        }
        if tok != b"dup" {
            cur = next;
            continue;
        }
        cur = next;
        let Some((idx_tok, n1)) = read_ps_token(priv_data, cur) else {
            break;
        };
        let Some((len_tok, n2)) = read_ps_token(priv_data, n1) else {
            break;
        };
        let Some((rd_tok, n3)) = read_ps_token(priv_data, n2) else {
            break;
        };
        let (Ok(idx_s), Ok(len_s)) = (core::str::from_utf8(idx_tok), core::str::from_utf8(len_tok))
        else {
            cur = n3;
            continue;
        };
        let (Ok(idx), Ok(byte_len)) = (idx_s.parse::<usize>(), len_s.parse::<usize>()) else {
            cur = n3;
            continue;
        };
        if rd_tok != b"RD" && rd_tok != b"-|" {
            cur = n3;
            continue;
        }
        // Binary data starts immediately after the single whitespace following RD / -|
        let bin_start = if n3 < priv_data.len() { n3 + 1 } else { break };
        let Some(bin_end) = bin_start
            .checked_add(byte_len)
            .filter(|&e| e <= priv_data.len())
        else {
            break;
        };
        let raw = &priv_data[bin_start..bin_end];
        let decrypted = if len_iv_raw < 0 {
            raw.to_vec()
        } else {
            type1_decrypt(raw, 4330, len_iv)
        };
        if idx < subrs.len() {
            subrs[idx] = decrypted;
        }
        cur = bin_end;
        parsed += 1;
        // Skip trailing NP / |
        if let Some((np_tok, n4)) = read_ps_token(priv_data, cur)
            && (np_tok == b"NP" || np_tok == b"|" || np_tok == b"noaccess")
        {
            cur = n4;
        }
    }
    subrs
}

fn parse_type1_charstrings(priv_data: &[u8], len_iv_raw: i32) -> Vec<(String, Vec<u8>)> {
    let mut glyphs: Vec<(String, Vec<u8>)> = Vec::new();
    let Some(pos) = find_bytes(priv_data, b"/CharStrings") else {
        return glyphs;
    };
    let Some(begin_rel) = find_bytes(&priv_data[pos..], b"begin") else {
        return glyphs;
    };
    let mut cur = pos + begin_rel + 5;
    let len_iv = if len_iv_raw < 0 {
        0
    } else {
        (len_iv_raw as usize).min(16)
    };

    while cur < priv_data.len() && glyphs.len() < MAX_TYPE1_GLYPHS {
        let Some((name_tok, n1)) = read_ps_token(priv_data, cur) else {
            break;
        };
        if name_tok == b"end" {
            break;
        }
        let Some(name_bytes) = name_tok.strip_prefix(b"/") else {
            cur = n1;
            continue;
        };
        let Some((len_tok, n2)) = read_ps_token(priv_data, n1) else {
            break;
        };
        let Some((rd_tok, n3)) = read_ps_token(priv_data, n2) else {
            break;
        };
        let Ok(len_s) = core::str::from_utf8(len_tok) else {
            cur = n3;
            continue;
        };
        let Ok(byte_len) = len_s.parse::<usize>() else {
            cur = n3;
            continue;
        };
        if rd_tok != b"RD" && rd_tok != b"-|" {
            cur = n3;
            continue;
        }
        let bin_start = if n3 < priv_data.len() { n3 + 1 } else { break };
        let Some(bin_end) = bin_start
            .checked_add(byte_len)
            .filter(|&e| e <= priv_data.len())
        else {
            break;
        };
        let raw = &priv_data[bin_start..bin_end];
        let decrypted = if len_iv_raw < 0 {
            raw.to_vec()
        } else {
            type1_decrypt(raw, 4330, len_iv)
        };
        if let Ok(name) = core::str::from_utf8(name_bytes) {
            glyphs.push((name.to_owned(), decrypted));
        }
        cur = bin_end;
        // Skip trailing ND / |-
        if let Some((nd_tok, n4)) = read_ps_token(priv_data, cur)
            && (nd_tok == b"ND" || nd_tok == b"|-")
        {
            cur = n4;
        }
    }
    glyphs.sort_by(|a, b| a.0.cmp(&b.0));
    glyphs.dedup_by(|a, b| a.0 == b.0);
    glyphs
}

impl Type1Font {
    /// Parses a Type 1 font stream (PFB, raw binary with `length1`/`length2`, or PFA hex).
    #[inline(never)]
    pub fn parse(
        bytes: &[u8],
        length1: Option<usize>,
        length2: Option<usize>,
    ) -> Result<Self, PdfError> {
        let (ascii_part, encrypted_part) = if let Some((a, b)) = parse_pfb_segments(bytes) {
            (a, b)
        } else if let Some(l1) = length1
            && l1 <= bytes.len()
        {
            let a = bytes[..l1].to_vec();
            let enc_end = length2
                .and_then(|l2| l1.checked_add(l2))
                .map(|e| e.min(bytes.len()))
                .unwrap_or(bytes.len());
            let mut enc_raw = &bytes[l1..enc_end];
            // Check if the eexec segment is ASCII hex (PFA)
            let trimmed = skip_ws_ps(enc_raw, 0);
            enc_raw = &enc_raw[trimmed..];
            let sample = &enc_raw[..enc_raw.len().min(16)];
            let b = if !sample.is_empty() && sample.iter().all(|&c| is_hex_byte(c)) {
                decode_pfa_hex(enc_raw)
            } else {
                enc_raw.to_vec()
            };
            (a, b)
        } else if let Some(ee_pos) = find_bytes(bytes, b"eexec") {
            let a = bytes[..ee_pos].to_vec();
            let after_ee = skip_ws_ps(bytes, ee_pos + 5);
            let enc_raw = &bytes[after_ee..];
            let sample = &enc_raw[..enc_raw.len().min(16)];
            let b = if !sample.is_empty() && sample.iter().all(|&c| is_hex_byte(c)) {
                decode_pfa_hex(enc_raw)
            } else {
                enc_raw.to_vec()
            };
            (a, b)
        } else {
            return Err(PdfError::InvalidFont("type1 missing eexec"));
        };

        if encrypted_part.len() < 4 {
            return Err(PdfError::InvalidFont("type1 eexec too short"));
        }
        let (font_matrix, units_per_em) = parse_type1_header_matrix(&ascii_part);
        let encoding = parse_type1_encoding(&ascii_part);
        let priv_data = type1_decrypt(&encrypted_part, 55665, 4);
        let len_iv_raw = parse_type1_len_iv_raw(&priv_data);
        let _ = parse_type1_len_iv(&priv_data);
        let subrs = parse_type1_subrs(&priv_data, len_iv_raw);
        let charstrings = parse_type1_charstrings(&priv_data, len_iv_raw);
        if charstrings.is_empty() {
            return Err(PdfError::InvalidFont("type1 empty CharStrings"));
        }

        Ok(Self {
            font_matrix,
            units_per_em,
            encoding,
            subrs,
            charstrings,
        })
    }

    #[inline]
    pub const fn units_per_em(&self) -> f32 {
        self.units_per_em
    }

    #[inline]
    pub fn gid_by_name(&self, name: &str) -> Option<u16> {
        self.charstrings
            .binary_search_by(|(n, _)| n.as_str().cmp(name))
            .ok()
            .and_then(|i| u16::try_from(i).ok())
    }

    #[inline]
    pub fn gid_by_code(&self, code: u8) -> Option<u16> {
        let idx = self
            .encoding
            .binary_search_by_key(&code, |&(c, _)| c)
            .ok()?;
        self.gid_by_name(&self.encoding[idx].1)
    }

    pub fn advance_units(&self, gid: u16) -> f32 {
        let mut out = GlyphOutline::default();
        if self.glyph_outline(gid, &mut out) {
            out.advance_units
        } else {
            self.units_per_em * 0.5
        }
    }

    /// Executes the Type 1 CharString for `gid`, populating `out`.
    pub fn glyph_outline(&self, gid: u16, out: &mut GlyphOutline) -> bool {
        out.segs.clear();
        out.units_per_em = self.units_per_em;
        out.advance_units = 0.0;
        out.bbox = [0.0; 4];

        let Some((_, cs)) = self.charstrings.get(usize::from(gid)) else {
            return false;
        };
        let mut vm = Type1Vm {
            font: self,
            stack: [0.0; MAX_CS_STACK],
            sp: 0,
            ps_stack: [0.0; 16],
            ps_sp: 0,
            x: 0.0,
            y: 0.0,
            width: 0.0,
            in_subpath: false,
            finished: false,
            ops: 0,
            flex: false,
            flex_pts: [(0.0, 0.0); 7],
            flex_n: 0,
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

struct Type1Vm<'a> {
    font: &'a Type1Font,
    stack: [f32; MAX_CS_STACK],
    sp: usize,
    ps_stack: [f32; 16],
    ps_sp: usize,
    x: f32,
    y: f32,
    width: f32,
    in_subpath: bool,
    finished: bool,
    ops: usize,
    /// Inside a Type 1 flex (othersubrs 1..0): moves collect curve points instead of drawing.
    flex: bool,
    flex_pts: [(f32, f32); 7],
    flex_n: usize,
}

impl Type1Vm<'_> {
    /// Emits a moveto at the current point, or records it as a flex point.
    fn move_to(&mut self, out: &mut GlyphOutline) {
        if self.flex {
            if self.flex_n < self.flex_pts.len() {
                self.flex_pts[self.flex_n] = (self.x, self.y);
                self.flex_n += 1;
            }
            return;
        }
        out.segs.push(OutlineSeg::MoveTo(self.x, self.y));
        self.in_subpath = true;
    }

    #[inline]
    fn push(&mut self, v: f32) -> bool {
        if self.sp >= MAX_CS_STACK || !v.is_finite() {
            return false;
        }
        self.stack[self.sp] = v;
        self.sp += 1;
        true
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
            self.ops += 1;
            if self.ops > MAX_TYPE1_OPS || out.segs.len() >= MAX_GLYPH_SEGMENTS {
                return false;
            }
            let b0 = code[ip];
            if b0 >= 32 {
                let val = if b0 <= 246 {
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
                    // b0 == 255: 32-bit signed integer in Type 1
                    let Some(v) = read_i32_be(code, ip + 1) else {
                        return false;
                    };
                    ip += 5;
                    v as f32
                };
                if !self.push(val) {
                    return false;
                }
                continue;
            }

            ip += 1;
            match b0 {
                1 | 3 => self.sp = 0, // hstem, vstem
                4 => {
                    // vmoveto
                    if self.sp < 1 {
                        return false;
                    }
                    self.y += self.stack[0];
                    self.move_to(out);
                    self.sp = 0;
                }
                5 => {
                    // rlineto
                    if self.sp < 2 {
                        return false;
                    }
                    self.x += self.stack[0];
                    self.y += self.stack[1];
                    out.segs.push(OutlineSeg::LineTo(self.x, self.y));
                    self.sp = 0;
                }
                6 => {
                    // hlineto
                    if self.sp < 1 {
                        return false;
                    }
                    self.x += self.stack[0];
                    out.segs.push(OutlineSeg::LineTo(self.x, self.y));
                    self.sp = 0;
                }
                7 => {
                    // vlineto
                    if self.sp < 1 {
                        return false;
                    }
                    self.y += self.stack[0];
                    out.segs.push(OutlineSeg::LineTo(self.x, self.y));
                    self.sp = 0;
                }
                8 => {
                    // rrcurveto
                    if self.sp < 6 {
                        return false;
                    }
                    let c1x = self.x + self.stack[0];
                    let c1y = self.y + self.stack[1];
                    let c2x = c1x + self.stack[2];
                    let c2y = c1y + self.stack[3];
                    let px = c2x + self.stack[4];
                    let py = c2y + self.stack[5];
                    out.segs
                        .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
                    self.x = px;
                    self.y = py;
                    self.sp = 0;
                }
                9 => {
                    // closepath
                    self.close_if_open(out);
                    self.sp = 0;
                }
                10 => {
                    // callsubr
                    if self.sp == 0 || depth >= MAX_SUBR_DEPTH {
                        return false;
                    }
                    self.sp -= 1;
                    let idx = self.stack[self.sp] as i32;
                    if idx < 0 {
                        return false;
                    }
                    let Some(subr) = self.font.subrs.get(idx as usize) else {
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
                13 => {
                    // hsbw: sbx wx
                    if self.sp < 2 {
                        return false;
                    }
                    self.x = self.stack[0];
                    self.y = 0.0;
                    self.width = self.stack[1];
                    self.sp = 0;
                }
                14 => {
                    // endchar
                    self.sp = 0;
                    self.finished = true;
                    return true;
                }
                21 => {
                    // rmoveto
                    if self.sp < 2 {
                        return false;
                    }
                    self.x += self.stack[0];
                    self.y += self.stack[1];
                    self.move_to(out);
                    self.sp = 0;
                }
                22 => {
                    // hmoveto
                    if self.sp < 1 {
                        return false;
                    }
                    self.x += self.stack[0];
                    self.move_to(out);
                    self.sp = 0;
                }
                30 => {
                    // vhcurveto: dy1 dx2 dy2 dx3
                    if self.sp < 4 {
                        return false;
                    }
                    let c1x = self.x;
                    let c1y = self.y + self.stack[0];
                    let c2x = c1x + self.stack[1];
                    let c2y = c1y + self.stack[2];
                    let px = c2x + self.stack[3];
                    let py = c2y;
                    out.segs
                        .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
                    self.x = px;
                    self.y = py;
                    self.sp = 0;
                }
                31 => {
                    // hvcurveto: dx1 dx2 dy2 dy3
                    if self.sp < 4 {
                        return false;
                    }
                    let c1x = self.x + self.stack[0];
                    let c1y = self.y;
                    let c2x = c1x + self.stack[1];
                    let c2y = c1y + self.stack[2];
                    let px = c2x;
                    let py = c2y + self.stack[3];
                    out.segs
                        .push(OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, px, py));
                    self.x = px;
                    self.y = py;
                    self.sp = 0;
                }
                12 => {
                    let Some(&b1) = code.get(ip) else {
                        return false;
                    };
                    ip += 1;
                    match b1 {
                        0 => self.sp = 0,     // dotsection
                        1 | 2 => self.sp = 0, // vstem3, hstem3
                        6 => {
                            // seac: asb adx ady bchar achar
                            if self.sp >= 5 && depth < MAX_SUBR_DEPTH {
                                let asb = self.stack[0];
                                let adx = self.stack[1];
                                let ady = self.stack[2];
                                let bchar = self.stack[3] as u8;
                                let achar = self.stack[4] as u8;
                                self.sp = 0;
                                if let Some(bname) = standard_code_to_name(bchar)
                                    && let Some(bgid) = self.font.gid_by_name(bname)
                                    && let Some((_, bcs)) =
                                        self.font.charstrings.get(usize::from(bgid))
                                {
                                    let _ = self.exec(bcs, depth + 1, out);
                                    self.finished = false;
                                }
                                if let Some(aname) = standard_code_to_name(achar)
                                    && let Some(agid) = self.font.gid_by_name(aname)
                                    && let Some((_, acs)) =
                                        self.font.charstrings.get(usize::from(agid))
                                {
                                    let saved_w = self.width;
                                    let saved_seg = out.segs.len();
                                    let _ = self.exec(acs, depth + 1, out);
                                    self.width = saved_w;
                                    let dx = adx - asb;
                                    let dy = ady;
                                    for seg in &mut out.segs[saved_seg..] {
                                        match seg {
                                            OutlineSeg::MoveTo(x, y) | OutlineSeg::LineTo(x, y) => {
                                                *x += dx;
                                                *y += dy;
                                            }
                                            OutlineSeg::QuadTo(cx, cy, x, y) => {
                                                *cx += dx;
                                                *cy += dy;
                                                *x += dx;
                                                *y += dy;
                                            }
                                            OutlineSeg::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                                                *c1x += dx;
                                                *c1y += dy;
                                                *c2x += dx;
                                                *c2y += dy;
                                                *x += dx;
                                                *y += dy;
                                            }
                                            OutlineSeg::Close => {}
                                        }
                                    }
                                }
                                self.finished = true;
                                return true;
                            }
                            self.sp = 0;
                        }
                        7 => {
                            // sbw: sbx sby wx wy
                            if self.sp >= 4 {
                                self.x = self.stack[0];
                                self.y = self.stack[1];
                                self.width = self.stack[2];
                            }
                            self.sp = 0;
                        }
                        12 => {
                            // div: num1 num2 -> num1/num2
                            if self.sp >= 2 {
                                self.sp -= 1;
                                let d = self.stack[self.sp];
                                let n = self.stack[self.sp - 1];
                                let q = if d.abs() > 1e-9 { n / d } else { 0.0 };
                                self.stack[self.sp - 1] = if q.is_finite() { q } else { 0.0 };
                            }
                        }
                        16 => {
                            // callothersubr: arg1..argN n othersubr#
                            if self.sp >= 2 {
                                let nargs = (self.stack[self.sp - 2] as isize).max(0) as usize;
                                let n = nargs.min(self.sp - 2);
                                self.ps_sp = 0;
                                for k in 0..n {
                                    if self.ps_sp < self.ps_stack.len() {
                                        self.ps_stack[self.ps_sp] = self.stack[self.sp - 3 - k];
                                        self.ps_sp += 1;
                                    }
                                }
                                let which = self.stack[self.sp - 1] as i32;
                                self.sp = self.sp.saturating_sub(n + 2);
                                match which {
                                    // flex start: the next 7 moves are the reference point and two curves
                                    1 => {
                                        self.flex = true;
                                        self.flex_n = 0;
                                    }
                                    // flex end: draw both curves, leave the end point for `pop pop setcurrentpoint`
                                    0 if self.flex => {
                                        self.flex = false;
                                        if self.flex_n == 7 {
                                            let p = self.flex_pts;
                                            out.segs.push(OutlineSeg::CubicTo(
                                                p[1].0, p[1].1, p[2].0, p[2].1, p[3].0, p[3].1,
                                            ));
                                            out.segs.push(OutlineSeg::CubicTo(
                                                p[4].0, p[4].1, p[5].0, p[5].1, p[6].0, p[6].1,
                                            ));
                                            self.x = p[6].0;
                                            self.y = p[6].1;
                                        }
                                        self.ps_stack[0] = self.y;
                                        self.ps_stack[1] = self.x;
                                        self.ps_sp = 2;
                                    }
                                    _ => {}
                                }
                            } else {
                                self.sp = 0;
                            }
                        }
                        17 => {
                            // pop
                            let v = if self.ps_sp > 0 {
                                self.ps_sp -= 1;
                                self.ps_stack[self.ps_sp]
                            } else {
                                0.0
                            };
                            let _ = self.push(v);
                        }
                        33 => {
                            // setcurrentpoint
                            if self.sp >= 2 {
                                self.x = self.stack[0];
                                self.y = self.stack[1];
                            }
                            self.sp = 0;
                        }
                        _ => self.sp = 0,
                    }
                }
                _ => self.sp = 0,
            }
        }
        true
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
// 5B. AGL, PDF Encodings, Standard-14 Widths, Type 0 CidCMap & Metrics
// ---------------------------------------------------------------------------

/// Maps a PostScript glyph name to a Unicode scalar value using the Adobe Glyph List
/// plus `uniXXXX` / `uXXXX` rules.
pub fn agl_name_to_unicode(name: &str) -> Option<u32> {
    if name.is_empty() || name == ".notdef" {
        return None;
    }
    // Strip dot suffix (e.g., "A.sc" -> "A")
    let base = name.split('.').next().unwrap_or(name);
    if base.is_empty() {
        return None;
    }
    // Single ASCII letter/digit fast path
    if base.len() == 1 {
        let b = base.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(u32::from(b));
        }
    }
    // uniXXXX (single 4-hex BMP scalar)
    if let Some(hex) = base.strip_prefix("uni")
        && hex.len() >= 4
        && hex.len() % 4 == 0
        && let Ok(cp) = u32::from_str_radix(&hex[..4], 16)
    {
        return char::from_u32(cp).map(u32::from);
    }
    // uXXXX / uXXXXX / uXXXXXX
    if let Some(hex) = base.strip_prefix('u')
        && (4..=6).contains(&hex.len())
        && hex
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_lowercase())
        && let Ok(cp) = u32::from_str_radix(hex, 16)
    {
        return char::from_u32(cp).map(u32::from);
    }

    // Compact sorted AGL subset (common Latin, accented, punctuation, Greek, symbols)
    const AGL: &[(&str, u32)] = &[
        ("AE", 0x00C6),
        ("Aacute", 0x00C1),
        ("Acircumflex", 0x00C2),
        ("Adieresis", 0x00C4),
        ("Agrave", 0x00C0),
        ("Aring", 0x00C5),
        ("Atilde", 0x00C3),
        ("Ccedilla", 0x00C7),
        ("Delta", 0x2206),
        ("Eacute", 0x00C9),
        ("Ecircumflex", 0x00CA),
        ("Edieresis", 0x00CB),
        ("Egrave", 0x00C8),
        ("Eth", 0x00D0),
        ("Euro", 0x20AC),
        ("Iacute", 0x00CD),
        ("Icircumflex", 0x00CE),
        ("Idieresis", 0x00CF),
        ("Igrave", 0x00CC),
        ("Lslash", 0x0141),
        ("Ntilde", 0x00D1),
        ("OE", 0x0152),
        ("Oacute", 0x00D3),
        ("Ocircumflex", 0x00D4),
        ("Odieresis", 0x00D6),
        ("Ograve", 0x00D2),
        ("Omega", 0x2126),
        ("Oslash", 0x00D8),
        ("Otilde", 0x00D5),
        ("Scaron", 0x0160),
        ("Thorn", 0x00DE),
        ("Uacute", 0x00DA),
        ("Ucircumflex", 0x00DB),
        ("Udieresis", 0x00DC),
        ("Ugrave", 0x00D9),
        ("Yacute", 0x00DD),
        ("Ydieresis", 0x0178),
        ("Zcaron", 0x017D),
        ("aacute", 0x00E1),
        ("acircumflex", 0x00E2),
        ("acute", 0x00B4),
        ("adieresis", 0x00E4),
        ("ae", 0x00E6),
        ("agrave", 0x00E0),
        ("ampersand", 0x0026),
        ("approxequal", 0x2248),
        ("aring", 0x00E5),
        ("asciicircum", 0x005E),
        ("asciitilde", 0x007E),
        ("asterisk", 0x002A),
        ("at", 0x0040),
        ("atilde", 0x00E3),
        ("backslash", 0x005C),
        ("bar", 0x007C),
        ("braceleft", 0x007B),
        ("braceright", 0x007D),
        ("bracketleft", 0x005B),
        ("bracketright", 0x005D),
        ("breve", 0x02D8),
        ("brokenbar", 0x00A6),
        ("bullet", 0x2022),
        ("caron", 0x02C7),
        ("ccedilla", 0x00E7),
        ("cedilla", 0x00B8),
        ("cent", 0x00A2),
        ("circumflex", 0x02C6),
        ("colon", 0x003A),
        ("comma", 0x002C),
        ("copyright", 0x00A9),
        ("currency", 0x00A4),
        ("dagger", 0x2020),
        ("daggerdbl", 0x2021),
        ("degree", 0x00B0),
        ("dieresis", 0x00A8),
        ("divide", 0x00F7),
        ("dollar", 0x0024),
        ("dotaccent", 0x02D9),
        ("dotlessi", 0x0131),
        ("eacute", 0x00E9),
        ("ecircumflex", 0x00EA),
        ("edieresis", 0x00EB),
        ("egrave", 0x00E8),
        ("eight", 0x0038),
        ("ellipsis", 0x2026),
        ("emdash", 0x2014),
        ("endash", 0x2013),
        ("equal", 0x003D),
        ("eth", 0x00F0),
        ("exclam", 0x0021),
        ("exclamdown", 0x00A1),
        ("fi", 0xFB01),
        ("five", 0x0035),
        ("fl", 0xFB02),
        ("florin", 0x0192),
        ("four", 0x0034),
        ("fraction", 0x2044),
        ("germandbls", 0x00DF),
        ("grave", 0x0060),
        ("greater", 0x003E),
        ("greaterequal", 0x2265),
        ("guillemotleft", 0x00AB),
        ("guillemotright", 0x00BB),
        ("guilsinglleft", 0x2039),
        ("guilsinglright", 0x203A),
        ("hungarumlaut", 0x02DD),
        ("hyphen", 0x002D),
        ("iacute", 0x00ED),
        ("icircumflex", 0x00EE),
        ("idieresis", 0x00EF),
        ("igrave", 0x00EC),
        ("infinity", 0x221E),
        ("integral", 0x222B),
        ("less", 0x003C),
        ("lessequal", 0x2264),
        ("logicalnot", 0x00AC),
        ("lozenge", 0x25CA),
        ("lslash", 0x0142),
        ("macron", 0x00AF),
        ("minus", 0x2212),
        ("mu", 0x00B5),
        ("multiply", 0x00D7),
        ("nine", 0x0039),
        ("notequal", 0x2260),
        ("ntilde", 0x00F1),
        ("numbersign", 0x0023),
        ("oacute", 0x00F3),
        ("ocircumflex", 0x00F4),
        ("odieresis", 0x00F6),
        ("oe", 0x0153),
        ("ogonek", 0x02DB),
        ("ograve", 0x00F2),
        ("one", 0x0031),
        ("onehalf", 0x00BD),
        ("onequarter", 0x00BC),
        ("onesuperior", 0x00B9),
        ("ordfeminine", 0x00AA),
        ("ordmasculine", 0x00BA),
        ("oslash", 0x00F8),
        ("otilde", 0x00F5),
        ("paragraph", 0x00B6),
        ("parenleft", 0x0028),
        ("parenright", 0x0029),
        ("partialdiff", 0x2202),
        ("percent", 0x0025),
        ("period", 0x002E),
        ("periodcentered", 0x00B7),
        ("perthousand", 0x2030),
        ("pi", 0x03C0),
        ("plus", 0x002B),
        ("plusminus", 0x00B1),
        ("product", 0x220F),
        ("question", 0x003F),
        ("questiondown", 0x00BF),
        ("quotedbl", 0x0022),
        ("quotedblbase", 0x201E),
        ("quotedblleft", 0x201C),
        ("quotedblright", 0x201D),
        ("quoteleft", 0x2018),
        ("quoteright", 0x2019),
        ("quotesinglbase", 0x201A),
        ("quotesingle", 0x0027),
        ("radical", 0x221A),
        ("registered", 0x00AE),
        ("ring", 0x02DA),
        ("scaron", 0x0161),
        ("section", 0x00A7),
        ("semicolon", 0x003B),
        ("seven", 0x0037),
        ("six", 0x0036),
        ("slash", 0x002F),
        ("space", 0x0020),
        ("sterling", 0x00A3),
        ("summation", 0x2211),
        ("thorn", 0x00FE),
        ("three", 0x0033),
        ("threequarters", 0x00BE),
        ("threesuperior", 0x00B3),
        ("tilde", 0x02DC),
        ("trademark", 0x2122),
        ("two", 0x0032),
        ("twosuperior", 0x00B2),
        ("uacute", 0x00FA),
        ("ucircumflex", 0x00FB),
        ("udieresis", 0x00FC),
        ("ugrave", 0x00F9),
        ("underscore", 0x005F),
        ("yacute", 0x00FD),
        ("ydieresis", 0x00FF),
        ("yen", 0x00A5),
        ("zcaron", 0x017E),
        ("zero", 0x0030),
    ];
    AGL.binary_search_by_key(&base, |&(k, _)| k)
        .ok()
        .map(|i| AGL[i].1)
}

const ASCII_GLYPH_NAMES: [&str; 95] = [
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "grave",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
];

/// Returns the PostScript glyph name for `code` in PDF `StandardEncoding`.
pub fn standard_code_to_name(code: u8) -> Option<&'static str> {
    let sid = CFF_STANDARD_ENCODING[usize::from(code)];
    if sid == 0 { None } else { cff_std_string(sid) }
}

/// Returns the PostScript glyph name for `code` in PDF `WinAnsiEncoding`.
pub fn winansi_code_to_name(code: u8) -> Option<&'static str> {
    if (32..=126).contains(&code) {
        return Some(ASCII_GLYPH_NAMES[usize::from(code - 32)]);
    }
    match code {
        0x80 => Some("Euro"),
        0x82 => Some("quotesinglbase"),
        0x83 => Some("florin"),
        0x84 => Some("quotedblbase"),
        0x85 => Some("ellipsis"),
        0x86 => Some("dagger"),
        0x87 => Some("daggerdbl"),
        0x88 => Some("circumflex"),
        0x89 => Some("perthousand"),
        0x8A => Some("Scaron"),
        0x8B => Some("guilsinglleft"),
        0x8C => Some("OE"),
        0x8E => Some("Zcaron"),
        0x91 => Some("quoteleft"),
        0x92 => Some("quoteright"),
        0x93 => Some("quotedblleft"),
        0x94 => Some("quotedblright"),
        0x95 => Some("bullet"),
        0x96 => Some("endash"),
        0x97 => Some("emdash"),
        0x98 => Some("tilde"),
        0x99 => Some("trademark"),
        0x9A => Some("scaron"),
        0x9B => Some("guilsinglright"),
        0x9C => Some("oe"),
        0x9E => Some("zcaron"),
        0x9F => Some("Ydieresis"),
        0xA0 => Some("space"),
        0xA1 => Some("exclamdown"),
        0xA2 => Some("cent"),
        0xA3 => Some("sterling"),
        0xA4 => Some("currency"),
        0xA5 => Some("yen"),
        0xA6 => Some("brokenbar"),
        0xA7 => Some("section"),
        0xA8 => Some("dieresis"),
        0xA9 => Some("copyright"),
        0xAA => Some("ordfeminine"),
        0xAB => Some("guillemotleft"),
        0xAC => Some("logicalnot"),
        0xAD => Some("hyphen"),
        0xAE => Some("registered"),
        0xAF => Some("macron"),
        0xB0 => Some("degree"),
        0xB1 => Some("plusminus"),
        0xB2 => Some("twosuperior"),
        0xB3 => Some("threesuperior"),
        0xB4 => Some("acute"),
        0xB5 => Some("mu"),
        0xB6 => Some("paragraph"),
        0xB7 => Some("periodcentered"),
        0xB8 => Some("cedilla"),
        0xB9 => Some("onesuperior"),
        0xBA => Some("ordmasculine"),
        0xBB => Some("guillemotright"),
        0xBC => Some("onequarter"),
        0xBD => Some("onehalf"),
        0xBE => Some("threequarters"),
        0xBF => Some("questiondown"),
        0xC0 => Some("Agrave"),
        0xC1 => Some("Aacute"),
        0xC2 => Some("Acircumflex"),
        0xC3 => Some("Atilde"),
        0xC4 => Some("Adieresis"),
        0xC5 => Some("Aring"),
        0xC6 => Some("AE"),
        0xC7 => Some("Ccedilla"),
        0xC8 => Some("Egrave"),
        0xC9 => Some("Eacute"),
        0xCA => Some("Ecircumflex"),
        0xCB => Some("Edieresis"),
        0xCC => Some("Igrave"),
        0xCD => Some("Iacute"),
        0xCE => Some("Icircumflex"),
        0xCF => Some("Idieresis"),
        0xD0 => Some("Eth"),
        0xD1 => Some("Ntilde"),
        0xD2 => Some("Ograve"),
        0xD3 => Some("Oacute"),
        0xD4 => Some("Ocircumflex"),
        0xD5 => Some("Otilde"),
        0xD6 => Some("Odieresis"),
        0xD7 => Some("multiply"),
        0xD8 => Some("Oslash"),
        0xD9 => Some("Ugrave"),
        0xDA => Some("Uacute"),
        0xDB => Some("Ucircumflex"),
        0xDC => Some("Udieresis"),
        0xDD => Some("Yacute"),
        0xDE => Some("Thorn"),
        0xDF => Some("germandbls"),
        0xE0 => Some("agrave"),
        0xE1 => Some("aacute"),
        0xE2 => Some("acircumflex"),
        0xE3 => Some("atilde"),
        0xE4 => Some("adieresis"),
        0xE5 => Some("aring"),
        0xE6 => Some("ae"),
        0xE7 => Some("ccedilla"),
        0xE8 => Some("egrave"),
        0xE9 => Some("eacute"),
        0xEA => Some("ecircumflex"),
        0xEB => Some("edieresis"),
        0xEC => Some("igrave"),
        0xED => Some("iacute"),
        0xEE => Some("icircumflex"),
        0xEF => Some("idieresis"),
        0xF0 => Some("eth"),
        0xF1 => Some("ntilde"),
        0xF2 => Some("ograve"),
        0xF3 => Some("oacute"),
        0xF4 => Some("ocircumflex"),
        0xF5 => Some("otilde"),
        0xF6 => Some("odieresis"),
        0xF7 => Some("divide"),
        0xF8 => Some("oslash"),
        0xF9 => Some("ugrave"),
        0xFA => Some("uacute"),
        0xFB => Some("ucircumflex"),
        0xFC => Some("udieresis"),
        0xFD => Some("yacute"),
        0xFE => Some("thorn"),
        0xFF => Some("ydieresis"),
        _ => None,
    }
}

/// Returns the PostScript glyph name for `code` in PDF `MacRomanEncoding`.
pub fn macroman_code_to_name(code: u8) -> Option<&'static str> {
    if (32..=126).contains(&code) {
        return Some(ASCII_GLYPH_NAMES[usize::from(code - 32)]);
    }
    const MAC_HI: [&str; 128] = [
        "Adieresis",
        "Aring",
        "Ccedilla",
        "Eacute",
        "Ntilde",
        "Odieresis",
        "Udieresis",
        "aacute",
        "agrave",
        "acircumflex",
        "adieresis",
        "atilde",
        "aring",
        "ccedilla",
        "eacute",
        "egrave",
        "ecircumflex",
        "edieresis",
        "iacute",
        "igrave",
        "icircumflex",
        "idieresis",
        "ntilde",
        "oacute",
        "ograve",
        "ocircumflex",
        "odieresis",
        "otilde",
        "uacute",
        "ugrave",
        "ucircumflex",
        "udieresis",
        "dagger",
        "degree",
        "cent",
        "sterling",
        "section",
        "bullet",
        "paragraph",
        "germandbls",
        "registered",
        "copyright",
        "trademark",
        "acute",
        "dieresis",
        "notequal",
        "AE",
        "Oslash",
        "infinity",
        "plusminus",
        "lessequal",
        "greaterequal",
        "yen",
        "mu",
        "partialdiff",
        "summation",
        "product",
        "pi",
        "integral",
        "ordfeminine",
        "ordmasculine",
        "Omega",
        "ae",
        "oslash",
        "questiondown",
        "exclamdown",
        "logicalnot",
        "radical",
        "florin",
        "approxequal",
        "Delta",
        "guillemotleft",
        "guillemotright",
        "ellipsis",
        "space",
        "Agrave",
        "Atilde",
        "Otilde",
        "OE",
        "oe",
        "endash",
        "emdash",
        "quotedblleft",
        "quotedblright",
        "quoteleft",
        "quoteright",
        "divide",
        "lozenge",
        "ydieresis",
        "Ydieresis",
        "fraction",
        "currency",
        "guilsinglleft",
        "guilsinglright",
        "fi",
        "fl",
        "daggerdbl",
        "periodcentered",
        "quotesinglbase",
        "quotedblbase",
        "perthousand",
        "Acircumflex",
        "Ecircumflex",
        "Aacute",
        "Edieresis",
        "Egrave",
        "Iacute",
        "Icircumflex",
        "Idieresis",
        "Igrave",
        "Oacute",
        "Ocircumflex",
        "apple",
        "Ograve",
        "Uacute",
        "Ucircumflex",
        "Ugrave",
        "dotlessi",
        "circumflex",
        "tilde",
        "macron",
        "breve",
        "dotaccent",
        "ring",
        "cedilla",
        "hungarumlaut",
        "ogonek",
        "caron",
    ];
    if code >= 128 {
        Some(MAC_HI[usize::from(code - 128)])
    } else {
        None
    }
}

/// Base PDF simple font encoding name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseEncoding {
    WinAnsi,
    MacRoman,
    Standard,
    None,
}

/// Parsed PDF `/Encoding` for simple fonts (base encoding + sparse `/Differences`).
#[derive(Debug, Clone)]
pub struct SimpleEncoding {
    pub base: BaseEncoding,
    pub differences: Vec<(u8, String)>, // sorted by code
    pub has_explicit_encoding: bool,
}

impl Default for SimpleEncoding {
    fn default() -> Self {
        Self {
            base: BaseEncoding::None,
            differences: Vec::new(),
            has_explicit_encoding: false,
        }
    }
}

impl SimpleEncoding {
    pub fn name_for_code(&self, code: u8) -> Option<&str> {
        if let Ok(idx) = self.differences.binary_search_by_key(&code, |&(c, _)| c) {
            return Some(self.differences[idx].1.as_str());
        }
        match self.base {
            BaseEncoding::WinAnsi => winansi_code_to_name(code),
            BaseEncoding::MacRoman => macroman_code_to_name(code),
            BaseEncoding::Standard => standard_code_to_name(code),
            BaseEncoding::None => None,
        }
    }

    pub fn unicode_for_code(&self, code: u8) -> Option<u32> {
        if let Some(name) = self.name_for_code(code) {
            return agl_name_to_unicode(name);
        }
        if matches!(self.base, BaseEncoding::WinAnsi | BaseEncoding::None) {
            return Some(winansi_to_unicode(u32::from(code)));
        }
        None
    }
}

/// Standard-14 AFM advance widths (in 1000-unit em space) for ASCII 32..=126.
const HELVETICA_WIDTHS: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];

const HELVETICA_BOLD_WIDTHS: [u16; 95] = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
];

const TIMES_WIDTHS: [u16; 95] = [
    250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611,
    556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722,
    722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500,
    278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541,
];

const TIMES_BOLD_WIDTHS: [u16; 95] = [
    250, 333, 555, 500, 500, 1000, 833, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722, 667,
    611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000, 722,
    722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333, 556,
    278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394, 520,
];

/// Returns the Standard-14 AFM advance width (in 1000-unit em space) for `base_font` and `code`.
pub fn standard14_width(base_font: &[u8], code: u8) -> Option<f32> {
    let (family, bold, _italic) = classify_base_font(base_font);
    if family == SysFamily::Mono {
        return Some(600.0);
    }
    if !(32..=126).contains(&code) {
        return None;
    }
    let idx = usize::from(code - 32);
    let w = match (family, bold) {
        (SysFamily::Sans, false) => HELVETICA_WIDTHS[idx],
        (SysFamily::Sans, true) => HELVETICA_BOLD_WIDTHS[idx],
        (SysFamily::Serif, false) => TIMES_WIDTHS[idx],
        (SysFamily::Serif, true) => TIMES_BOLD_WIDTHS[idx],
        (SysFamily::Mono, _) => 600,
    };
    Some(f32::from(w))
}

#[derive(Debug, Clone, Copy)]
pub struct CodespaceRange {
    pub len: u8,
    pub low: [u8; 4],
    pub high: [u8; 4],
}

impl CodespaceRange {
    #[inline]
    fn matches(&self, bytes: &[u8]) -> bool {
        let n = usize::from(self.len);
        if bytes.len() < n {
            return false;
        }
        for i in 0..n {
            if bytes[i] < self.low[i] || bytes[i] > self.high[i] {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct CidRange {
    len: u8,
    start: u32,
    end: u32,
    cid_start: u16,
}

/// Type 0 / CID character-code-to-CID CMap with variable-width codespace ranges,
/// `usecmap` / `/UseCMap` inheritance, `Identity-H`/`Identity-V`, and predefined CJK CMaps.
#[derive(Debug, Clone)]
pub struct CidCMap {
    codespaces: Vec<CodespaceRange>,
    ranges: Vec<CidRange>,
    pub is_identity: bool,
    pub is_vertical: bool,
}

const MAX_USECMAP_DEPTH: u8 = 8;

impl CidCMap {
    pub fn identity(vertical: bool) -> Self {
        Self {
            codespaces: vec![CodespaceRange {
                len: 2,
                low: [0x00, 0x00, 0, 0],
                high: [0xFF, 0xFF, 0, 0],
            }],
            ranges: Vec::new(),
            is_identity: true,
            is_vertical: vertical,
        }
    }

    /// Returns a predefined CMap by PDF `/Encoding` name (e.g. `Identity-H`, `GBK-EUC-H`).
    pub fn from_predefined_name(name: &[u8]) -> Option<Self> {
        match name {
            b"Identity-H" => Some(Self::identity(false)),
            b"Identity-V" => Some(Self::identity(true)),
            b"GBK-EUC-H" | b"GBK-EUC-V" => {
                let vertical = name.ends_with(b"-V");
                let mut cm = Self {
                    codespaces: vec![
                        CodespaceRange {
                            len: 1,
                            low: [0x00, 0, 0, 0],
                            high: [0x80, 0, 0, 0],
                        },
                        CodespaceRange {
                            len: 2,
                            low: [0x81, 0x40, 0, 0],
                            high: [0xFE, 0xFE, 0, 0],
                        },
                    ],
                    ranges: vec![CidRange {
                        len: 2,
                        start: 0xCDBC,
                        end: 0xCDBC,
                        cid_start: 3693,
                    }],
                    is_identity: false,
                    is_vertical: vertical,
                };
                cm.sort_ranges();
                Some(cm)
            }
            b"ETen-B5-H" | b"ETen-B5-V" => {
                let vertical = name.ends_with(b"-V");
                let mut cm = Self {
                    codespaces: vec![
                        CodespaceRange {
                            len: 1,
                            low: [0x00, 0, 0, 0],
                            high: [0x80, 0, 0, 0],
                        },
                        CodespaceRange {
                            len: 2,
                            low: [0xA1, 0x40, 0, 0],
                            high: [0xF9, 0xFE, 0, 0],
                        },
                    ],
                    ranges: vec![CidRange {
                        len: 2,
                        start: 0xA672,
                        end: 0xA672,
                        cid_start: 959,
                    }],
                    is_identity: false,
                    is_vertical: vertical,
                };
                cm.sort_ranges();
                Some(cm)
            }
            b"KSC-EUC-H" | b"KSC-EUC-V" => {
                let vertical = name.ends_with(b"-V");
                let mut cm = Self {
                    codespaces: vec![
                        CodespaceRange {
                            len: 1,
                            low: [0x00, 0, 0, 0],
                            high: [0x80, 0, 0, 0],
                        },
                        CodespaceRange {
                            len: 2,
                            low: [0xA1, 0xA1, 0, 0],
                            high: [0xFE, 0xFE, 0, 0],
                        },
                    ],
                    ranges: vec![CidRange {
                        len: 2,
                        start: 0xB3AA,
                        end: 0xB3AA,
                        cid_start: 1377,
                    }],
                    is_identity: false,
                    is_vertical: vertical,
                };
                cm.sort_ranges();
                Some(cm)
            }
            b"90ms-RKSJ-H" | b"90ms-RKSJ-V" => {
                let vertical = name.ends_with(b"-V");
                let mut cm = Self {
                    codespaces: vec![
                        CodespaceRange {
                            len: 1,
                            low: [0x00, 0, 0, 0],
                            high: [0x80, 0, 0, 0],
                        },
                        CodespaceRange {
                            len: 1,
                            low: [0xA1, 0, 0, 0],
                            high: [0xDF, 0, 0, 0],
                        },
                        CodespaceRange {
                            len: 2,
                            low: [0x81, 0x40, 0, 0],
                            high: [0x9F, 0xFC, 0, 0],
                        },
                        CodespaceRange {
                            len: 2,
                            low: [0xE0, 0x40, 0, 0],
                            high: [0xFC, 0xFC, 0, 0],
                        },
                    ],
                    ranges: vec![CidRange {
                        len: 2,
                        start: 0x967B,
                        end: 0x967B,
                        cid_start: 3722,
                    }],
                    is_identity: false,
                    is_vertical: vertical,
                };
                cm.sort_ranges();
                Some(cm)
            }
            _ => None,
        }
    }

    fn sort_ranges(&mut self) {
        self.ranges.sort_by_key(|r| (r.len, r.start, r.end));
    }

    /// Merges a parent CMap (`usecmap` / `/UseCMap`) so child mappings override parent mappings.
    pub fn merge_parent(&mut self, parent: &CidCMap) {
        if self.codespaces.is_empty() {
            self.codespaces.extend_from_slice(&parent.codespaces);
        }
        if !self.is_vertical && parent.is_vertical {
            self.is_vertical = true;
        }
        // Parent entries go first; child entries remain later and are checked first on lookup
        let mut combined = Vec::with_capacity(parent.ranges.len() + self.ranges.len());
        combined.extend_from_slice(&parent.ranges);
        combined.extend_from_slice(&self.ranges);
        self.ranges = combined;
    }

    /// Parses a Type 0 CID CMap stream (`begincodespacerange`, `begincidchar`, `begincidrange`, `WMode`).
    #[inline(never)]
    pub fn parse(bytes: &[u8]) -> Result<Self, PdfError> {
        let mut cmap = Self {
            codespaces: Vec::new(),
            ranges: Vec::new(),
            is_identity: false,
            is_vertical: false,
        };
        let mut lexer = SimdLexer::new(bytes);
        let mut last_name: Option<&[u8]> = None;
        let mut last_int: Option<i64> = None;

        while let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? {
            match tok {
                Token::Name(n) => {
                    last_name = n.as_bytes(bytes);
                    last_int = None;
                }
                Token::Int(v) => {
                    if last_name == Some(b"WMode") && v == 1 {
                        cmap.is_vertical = true;
                    }
                    last_int = Some(v);
                }
                Token::Keyword(kw) => {
                    let kw_b = kw.as_bytes(bytes).unwrap_or(&[]);
                    if kw_b == b"begincodespacerange" {
                        cmap.parse_codespacerange(&mut lexer, bytes)?;
                    } else if kw_b == b"begincidchar" {
                        cmap.parse_cidchar(&mut lexer, bytes)?;
                    } else if kw_b == b"begincidrange" {
                        cmap.parse_cidrange(&mut lexer, bytes)?;
                    } else if kw_b == b"usecmap"
                        && let Some(pname) = last_name
                        && let Some(parent) = Self::from_predefined_name(pname)
                    {
                        cmap.merge_parent(&parent);
                    }
                    let _ = last_int;
                    last_name = None;
                    last_int = None;
                }
                _ => {
                    last_name = None;
                    last_int = None;
                }
            }
        }
        Ok(cmap)
    }

    fn parse_codespacerange(
        &mut self,
        lexer: &mut SimdLexer<'_>,
        bytes: &[u8],
    ) -> Result<(), PdfError> {
        loop {
            let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                return Err(PdfError::InvalidCMap);
            };
            match tok {
                Token::Keyword(kw) if kw.as_bytes(bytes) == Some(b"endcodespacerange") => {
                    return Ok(());
                }
                Token::HexString(lo_span) => {
                    let Some(Token::HexString(hi_span)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let mut lo = [0u8; 4];
                    let mut hi = [0u8; 4];
                    let lo_len = hex_to_bytes(
                        lo_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?,
                        &mut lo,
                    )?;
                    let hi_len = hex_to_bytes(
                        hi_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?,
                        &mut hi,
                    )?;
                    if lo_len == 0 || lo_len != hi_len || lo_len > 4 {
                        continue;
                    }
                    self.codespaces.push(CodespaceRange {
                        len: lo_len as u8,
                        low: lo,
                        high: hi,
                    });
                }
                _ => return Err(PdfError::InvalidCMap),
            }
        }
    }

    fn parse_cidchar(&mut self, lexer: &mut SimdLexer<'_>, bytes: &[u8]) -> Result<(), PdfError> {
        loop {
            let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                return Err(PdfError::InvalidCMap);
            };
            match tok {
                Token::Keyword(kw) if kw.as_bytes(bytes) == Some(b"endcidchar") => return Ok(()),
                Token::HexString(src_span) => {
                    let Some(Token::Int(cid_i)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let mut buf = [0u8; 4];
                    let len = hex_to_bytes(
                        src_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?,
                        &mut buf,
                    )?;
                    if len == 0 || len > 4 {
                        continue;
                    }
                    let mut code = 0u32;
                    for &b in &buf[..len] {
                        code = (code << 8) | u32::from(b);
                    }
                    if let Ok(cid) = u16::try_from(cid_i)
                        && self.ranges.len() < MAX_CMAP_ENTRIES
                    {
                        self.ranges.push(CidRange {
                            len: len as u8,
                            start: code,
                            end: code,
                            cid_start: cid,
                        });
                    }
                }
                _ => return Err(PdfError::InvalidCMap),
            }
        }
    }

    fn parse_cidrange(&mut self, lexer: &mut SimdLexer<'_>, bytes: &[u8]) -> Result<(), PdfError> {
        loop {
            let Some(tok) = lexer.next_token().map_err(|_| PdfError::InvalidCMap)? else {
                return Err(PdfError::InvalidCMap);
            };
            match tok {
                Token::Keyword(kw) if kw.as_bytes(bytes) == Some(b"endcidrange") => return Ok(()),
                Token::HexString(lo_span) => {
                    let Some(Token::HexString(hi_span)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let Some(Token::Int(cid_i)) =
                        lexer.next_token().map_err(|_| PdfError::InvalidCMap)?
                    else {
                        return Err(PdfError::InvalidCMap);
                    };
                    let mut lo_b = [0u8; 4];
                    let mut hi_b = [0u8; 4];
                    let lo_len = hex_to_bytes(
                        lo_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?,
                        &mut lo_b,
                    )?;
                    let hi_len = hex_to_bytes(
                        hi_span.as_bytes(bytes).ok_or(PdfError::InvalidCMap)?,
                        &mut hi_b,
                    )?;
                    if lo_len == 0 || lo_len != hi_len || lo_len > 4 {
                        continue;
                    }
                    let mut start = 0u32;
                    let mut end = 0u32;
                    for i in 0..lo_len {
                        start = (start << 8) | u32::from(lo_b[i]);
                        end = (end << 8) | u32::from(hi_b[i]);
                    }
                    if end >= start
                        && let Ok(cid) = u16::try_from(cid_i)
                        && self.ranges.len() < MAX_CMAP_ENTRIES
                    {
                        self.ranges.push(CidRange {
                            len: lo_len as u8,
                            start,
                            end,
                            cid_start: cid,
                        });
                    }
                }
                _ => return Err(PdfError::InvalidCMap),
            }
        }
    }

    /// Reads the next variable-width character code from `bytes`, returning `(code, byte_len, cid)`.
    pub fn decode_next(&self, bytes: &[u8]) -> Option<(u32, usize, u16)> {
        if bytes.is_empty() {
            return None;
        }
        if self.is_identity {
            if bytes.len() >= 2 {
                let code = u16::from_be_bytes([bytes[0], bytes[1]]);
                return Some((u32::from(code), 2, code));
            }
            return Some((u32::from(bytes[0]), 1, u16::from(bytes[0])));
        }
        // Try matching codespace ranges (shortest matching length wins per PostScript spec)
        let mut matched_len = None;
        for cs in &self.codespaces {
            if cs.matches(bytes) {
                matched_len = Some(usize::from(cs.len));
                break;
            }
        }
        let byte_len = matched_len.unwrap_or(if bytes.len() >= 2 { 2 } else { 1 });
        let mut code = 0u32;
        for &b in &bytes[..byte_len] {
            code = (code << 8) | u32::from(b);
        }
        // Reverse scan so child overrides parent when merged
        let mut cid = 0u16;
        for r in self.ranges.iter().rev() {
            if usize::from(r.len) == byte_len && code >= r.start && code <= r.end {
                let off = code - r.start;
                cid = r
                    .cid_start
                    .saturating_add(off.min(u32::from(u16::MAX)) as u16);
                break;
            }
        }
        Some((code, byte_len, cid))
    }
}

/// Metrics & `/CIDToGIDMap` for a Type 0 descendant CIDFont.
#[derive(Debug, Clone)]
pub struct CidFontMetrics {
    pub dw: f32,
    w: Vec<(u16, u16, f32)>,
    pub dw2: [f32; 2], // [vy, w1y]
    w2: Vec<(u16, u16, f32, f32, f32)>,
    pub cid_to_gid_map: Option<Vec<u16>>, // None = Identity
}

impl Default for CidFontMetrics {
    fn default() -> Self {
        Self {
            dw: 1000.0,
            w: Vec::new(),
            dw2: [880.0, -1000.0],
            w2: Vec::new(),
            cid_to_gid_map: None,
        }
    }
}

impl CidFontMetrics {
    #[inline]
    pub fn width_w0(&self, cid: u16) -> f32 {
        for &(start, end, w) in &self.w {
            if cid >= start && cid <= end {
                return w;
            }
        }
        self.dw
    }

    #[inline]
    pub fn vertical_metrics(&self, cid: u16) -> (f32, f32, f32) {
        // Returns (w1y, vx, vy)
        for &(start, end, w1y, vx, vy) in &self.w2 {
            if cid >= start && cid <= end {
                return (w1y, vx, vy);
            }
        }
        let w0 = self.width_w0(cid);
        (self.dw2[1], w0 * 0.5, self.dw2[0])
    }

    #[inline]
    pub fn map_cid_to_gid(&self, cid: u16) -> u16 {
        match &self.cid_to_gid_map {
            Some(map) => map.get(usize::from(cid)).copied().unwrap_or(0),
            None => cid,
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
    #[cfg(target_os = "macos")]
    {
        match slot {
            // Sans Regular
            0 => &[
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Supplemental/Verdana.ttf",
                "/Library/Fonts/Arial.ttf",
            ],
            // Sans Italic
            1 => &[
                "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
                "/System/Library/Fonts/Supplemental/Verdana Italic.ttf",
                "/Library/Fonts/Arial Italic.ttf",
            ],
            // Sans Bold
            2 => &[
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
                "/Library/Fonts/Arial Bold.ttf",
            ],
            // Sans BoldItalic
            3 => &[
                "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Verdana Bold Italic.ttf",
                "/Library/Fonts/Arial Bold Italic.ttf",
            ],
            // Serif Regular
            4 => &[
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/Library/Fonts/Times New Roman.ttf",
            ],
            // Serif Italic
            5 => &[
                "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
                "/Library/Fonts/Times New Roman Italic.ttf",
            ],
            // Serif Bold
            6 => &[
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
                "/Library/Fonts/Times New Roman Bold.ttf",
            ],
            // Serif BoldItalic
            7 => &[
                "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
                "/Library/Fonts/Times New Roman Bold Italic.ttf",
            ],
            // Mono Regular
            8 => &[
                "/System/Library/Fonts/Supplemental/Courier New.ttf",
                "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
                "/Library/Fonts/Courier New.ttf",
            ],
            // Mono Italic
            9 => &[
                "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
                "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
                "/Library/Fonts/Courier New Italic.ttf",
            ],
            // Mono Bold
            10 => &[
                "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
                "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
                "/Library/Fonts/Courier New Bold.ttf",
            ],
            // Mono BoldItalic
            _ => &[
                "/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
                "/Library/Fonts/Courier New Bold Italic.ttf",
            ],
        }
    }
    #[cfg(not(target_os = "macos"))]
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
    Type1(Type1Font),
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
            Self::Type1(t1) => u16::try_from(glyph_id)
                .map(|gid| t1.glyph_outline(gid, out))
                .unwrap_or(false),
            Self::BuiltinFallback => builtin_glyph_outline(glyph_id, out),
        }
    }

    /// Returns unitsPerEm for the underlying face.
    #[inline]
    pub fn units_per_em(&self) -> f32 {
        match self {
            Self::TrueType(tt) => tt.units_per_em(),
            Self::SystemTrueType(tt) => tt.units_per_em(),
            Self::Cff(cff) => cff.units_per_em(),
            Self::Type1(t1) => t1.units_per_em(),
            Self::BuiltinFallback => FALLBACK_UPE,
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
            Self::Cff(cff) => u8::try_from(code)
                .ok()
                .and_then(|c| cff.gid_by_code(c))
                .map(u32::from)
                .unwrap_or(code),
            Self::Type1(t1) => u8::try_from(code)
                .ok()
                .and_then(|c| t1.gid_by_code(c))
                .map(u32::from)
                .unwrap_or(code),
            Self::BuiltinFallback => code,
        }
    }
}

/// Decoded glyph instance produced by [`RegisteredFont::decode_string`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedGlyph {
    pub char_code: u32,
    pub gid: u32,
    pub advance_x_1000: f32,
    pub advance_y_1000: f32,
    pub origin_x_1000: f32,
    pub origin_y_1000: f32,
    pub is_vertical: bool,
}

/// Registered font pairing its parsed outline face with encoding, CMap, and PDF metrics.
#[derive(Debug, Clone)]
pub struct RegisteredFont {
    pub face: FontFace,
    pub to_unicode: Option<ToUnicodeCMap>,
    pub base_font: Vec<u8>,
    pub encoding: SimpleEncoding,
    pub cid_cmap: Option<CidCMap>,
    pub cid_metrics: Option<CidFontMetrics>,
    pub first_char: u8,
    pub widths: Vec<f32>,
    pub is_symbolic: bool,
    pub is_type0: bool,
    pub is_type3: bool,
}

impl RegisteredFont {
    pub fn from_face(face: FontFace, to_unicode: Option<ToUnicodeCMap>) -> Self {
        Self {
            face,
            to_unicode,
            base_font: Vec::new(),
            encoding: SimpleEncoding::default(),
            cid_cmap: None,
            cid_metrics: None,
            first_char: 0,
            widths: Vec::new(),
            is_symbolic: false,
            is_type0: false,
            is_type3: false,
        }
    }

    #[inline]
    pub fn units_per_em(&self) -> f32 {
        self.face.units_per_em()
    }

    #[inline]
    pub fn is_vertical(&self) -> bool {
        self.cid_cmap.as_ref().is_some_and(|cm| cm.is_vertical)
    }

    #[inline]
    pub const fn is_type3(&self) -> bool {
        self.is_type3
    }

    fn simple_width_1000(&self, code: u8, gid: u32) -> f32 {
        if code >= self.first_char {
            let idx = usize::from(code - self.first_char);
            if let Some(&w) = self.widths.get(idx)
                && w.is_finite()
            {
                return w;
            }
        }
        if !self.base_font.is_empty()
            && let Some(w) = standard14_width(&self.base_font, code)
        {
            return w;
        }
        match &self.face {
            FontFace::TrueType(tt) => {
                let upm = tt.units_per_em().max(1.0);
                u16::try_from(gid)
                    .map(|g| tt.advance_units(g) * 1000.0 / upm)
                    .unwrap_or(500.0)
            }
            FontFace::SystemTrueType(tt) => {
                let upm = tt.units_per_em().max(1.0);
                u16::try_from(gid)
                    .map(|g| tt.advance_units(g) * 1000.0 / upm)
                    .unwrap_or(500.0)
            }
            FontFace::Cff(cff) => {
                let upm = cff.units_per_em().max(1.0);
                let mut tmp = GlyphOutline::default();
                if u16::try_from(gid)
                    .ok()
                    .is_some_and(|g| cff.glyph_outline(g, &mut tmp))
                {
                    tmp.advance_units * 1000.0 / upm
                } else {
                    cff.default_width_x * 1000.0 / upm
                }
            }
            FontFace::Type1(t1) => {
                let upm = t1.units_per_em().max(1.0);
                u16::try_from(gid)
                    .map(|g| t1.advance_units(g) * 1000.0 / upm)
                    .unwrap_or(500.0)
            }
            FontFace::BuiltinFallback => FALLBACK_ADVANCE,
        }
    }

    /// Resolves a simple-font PDF character code (0..=255) to a face GID per ISO 32000-1 §9.6.6.4.
    fn resolve_simple_gid(&self, code: u8) -> u32 {
        match &self.face {
            FontFace::TrueType(tt) => {
                if self.is_symbolic {
                    // ISO 32000-1 §9.6.6.4: For symbolic TrueType fonts, /Encoding is ignored
                    // (and /ToUnicode is NEVER used for rendering!).
                    if tt.has_symbol_cmap()
                        && let Some(gid) = tt.map_symbol(code)
                    {
                        return u32::from(gid);
                    }
                    if tt.has_mac_roman_cmap()
                        && let Some(gid) = tt.map_mac_roman(code)
                    {
                        return u32::from(gid);
                    }
                    if tt.has_unicode_cmap()
                        && let Some(gid) = tt.map_unicode(u32::from(code))
                    {
                        return u32::from(gid);
                    }
                    return u32::from(code);
                }

                // Non-symbolic TrueType:
                // 1) Look up glyph name from /Encoding (base + /Differences)
                let enc_name = self.encoding.name_for_code(code);
                // 2) Prefer Unicode cmap (3,10) / (3,1) / (0,*) using AGL name->unicode FIRST!
                //    (Critical for `post_cambiada.pdf` where `post` table names are swapped.)
                if tt.has_unicode_cmap() {
                    if let Some(name) = enc_name
                        && let Some(uni) = agl_name_to_unicode(name)
                        && let Some(gid) = tt.map_unicode(uni)
                    {
                        return u32::from(gid);
                    }
                    if !self.encoding.has_explicit_encoding
                        && let Some(gid) = tt.map_unicode(winansi_to_unicode(u32::from(code)))
                    {
                        return u32::from(gid);
                    }
                }
                // 3) Mac Roman (1,0) fallback
                if tt.has_mac_roman_cmap()
                    && let Some(gid) = tt.map_mac_roman(code)
                {
                    return u32::from(gid);
                }
                // 4) `post` table fallback by glyph name
                if let Some(name) = enc_name
                    && let Some(gid) = tt.gid_by_name(name)
                {
                    return u32::from(gid);
                }
                // 5) MS Symbol (3,0) fallback
                if tt.has_symbol_cmap()
                    && let Some(gid) = tt.map_symbol(code)
                {
                    return u32::from(gid);
                }
                u32::from(code)
            }
            FontFace::SystemTrueType(tt) => {
                let uni = self
                    .encoding
                    .unicode_for_code(code)
                    .unwrap_or_else(|| winansi_to_unicode(u32::from(code)));
                tt.map_unicode(uni)
                    .or_else(|| tt.map_char(uni))
                    .map(u32::from)
                    .unwrap_or(0)
            }
            FontFace::Cff(cff) => {
                let mut matched_gid: Option<u16> = None;
                if let Some(name) = self.encoding.name_for_code(code)
                    && let Some(gid) = cff.gid_by_name(name)
                    && gid != 0
                {
                    if cff.has_custom_charset() {
                        return u32::from(gid);
                    }
                    let mut tmp = GlyphOutline::default();
                    if cff.glyph_outline(gid, &mut tmp) && !tmp.segs.is_empty() {
                        return u32::from(gid);
                    }
                    matched_gid = Some(gid);
                }
                if let Some(gid) = cff.gid_by_code(code)
                    && gid != 0
                {
                    if cff.has_custom_charset() {
                        return u32::from(gid);
                    }
                    let mut tmp = GlyphOutline::default();
                    if cff.glyph_outline(gid, &mut tmp) && !tmp.segs.is_empty() {
                        return u32::from(gid);
                    }
                    if matched_gid.is_none() {
                        matched_gid = Some(gid);
                    }
                }
                // Try WinAnsi name fallback if no explicit encoding matched
                if !self.encoding.has_explicit_encoding
                    && let Some(name) = winansi_code_to_name(code)
                    && let Some(gid) = cff.gid_by_name(name)
                    && gid != 0
                {
                    if cff.has_custom_charset() {
                        return u32::from(gid);
                    }
                    let mut tmp = GlyphOutline::default();
                    if cff.glyph_outline(gid, &mut tmp) && !tmp.segs.is_empty() {
                        return u32::from(gid);
                    }
                    if matched_gid.is_none() {
                        matched_gid = Some(gid);
                    }
                }
                if !cff.has_custom_charset() && code != b' ' {
                    let raw_gid = u16::from(code);
                    if raw_gid < cff.num_glyphs() {
                        let mut tmp = GlyphOutline::default();
                        if cff.glyph_outline(raw_gid, &mut tmp) && !tmp.segs.is_empty() {
                            return u32::from(raw_gid);
                        }
                    }
                }
                u32::from(matched_gid.unwrap_or(u16::from(code)))
            }
            FontFace::Type1(t1) => {
                if let Some(name) = self.encoding.name_for_code(code)
                    && let Some(gid) = t1.gid_by_name(name)
                {
                    return u32::from(gid);
                }
                if let Some(gid) = t1.gid_by_code(code) {
                    return u32::from(gid);
                }
                if !self.encoding.has_explicit_encoding
                    && let Some(name) = winansi_code_to_name(code)
                    && let Some(gid) = t1.gid_by_name(name)
                {
                    return u32::from(gid);
                }
                u32::from(code)
            }
            FontFace::BuiltinFallback => u32::from(code),
        }
    }

    /// Decodes a PDF content-stream string into glyph IDs and advances in 1000-unit em space.
    pub fn decode_string(&self, bytes: &[u8], out: &mut Vec<DecodedGlyph>) {
        out.clear();
        if self.is_type0
            && let Some(cmap) = &self.cid_cmap
        {
            let metrics = self.cid_metrics.as_ref();
            let vertical = cmap.is_vertical;
            let mut pos = 0usize;
            while pos < bytes.len() {
                let Some((code, consumed, cid)) = cmap.decode_next(&bytes[pos..]) else {
                    break;
                };
                if consumed == 0 {
                    break;
                }
                pos += consumed;
                let gid = match &self.face {
                    FontFace::Cff(cff) if cff.is_cid() => {
                        cff.gid_by_cid(cid).map(u32::from).unwrap_or(0)
                    }
                    _ => {
                        let mapped = metrics.map(|m| m.map_cid_to_gid(cid)).unwrap_or(cid);
                        u32::from(mapped)
                    }
                };
                let (adv_x, adv_y, orig_x, orig_y) = if vertical {
                    let (w1y, vx, vy) = metrics
                        .map(|m| m.vertical_metrics(cid))
                        .unwrap_or((-1000.0, 500.0, 880.0));
                    (0.0, w1y, vx, vy)
                } else {
                    let w0 = metrics.map(|m| m.width_w0(cid)).unwrap_or(1000.0);
                    (w0, 0.0, 0.0, 0.0)
                };
                out.push(DecodedGlyph {
                    char_code: code,
                    gid,
                    advance_x_1000: adv_x,
                    advance_y_1000: adv_y,
                    origin_x_1000: orig_x,
                    origin_y_1000: orig_y,
                    is_vertical: vertical,
                });
            }
            return;
        }

        out.reserve(bytes.len());
        for &b in bytes {
            let gid = self.resolve_simple_gid(b);
            let adv_x = self.simple_width_1000(b, gid);
            out.push(DecodedGlyph {
                char_code: u32::from(b),
                gid,
                advance_x_1000: adv_x,
                advance_y_1000: 0.0,
                origin_x_1000: 0.0,
                origin_y_1000: 0.0,
                is_vertical: false,
            });
        }
    }

    /// Extracts the outline for a resolved face glyph ID (`DecodedGlyph::gid`).
    #[inline]
    pub fn glyph_outline_by_gid(&self, gid: u32, out: &mut GlyphOutline) -> bool {
        match &self.face {
            FontFace::TrueType(tt) => u16::try_from(gid)
                .map(|g| tt.glyph_outline(g, out))
                .unwrap_or(false),
            FontFace::SystemTrueType(tt) => u16::try_from(gid)
                .map(|g| tt.glyph_outline(g, out))
                .unwrap_or(false),
            FontFace::Cff(cff) => u16::try_from(gid)
                .map(|g| cff.glyph_outline(g, out))
                .unwrap_or(false),
            FontFace::Type1(t1) => u16::try_from(gid)
                .map(|g| t1.glyph_outline(g, out))
                .unwrap_or(false),
            FontFace::BuiltinFallback => builtin_glyph_outline(gid, out),
        }
    }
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
        self.register_arc(
            font_id,
            Arc::new(RegisteredFont::from_face(face, to_unicode)),
        );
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

    /// Resolves `/ToUnicode` and `/FontDescriptor -> /FontFile | /FontFile2 | /FontFile3` for each `FontEntry`.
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
                None => load_inline_base_font(entry.base_font_bytes()),
            };
            self.register_arc(font_id, Arc::new(loaded));
        }
        Ok(())
    }
}

fn parse_simple_encoding<'d>(
    doc: &PdfDoc<'d>,
    font_res: ResolvedObj<'_>,
    arena: &PageArena,
) -> SimpleEncoding {
    let mut enc = SimpleEncoding::default();
    let Some(enc_obj) = font_res.obj.dict_get(font_res.backing, b"Encoding") else {
        return enc;
    };
    let Ok(enc_res) = doc.resolve_obj(enc_obj, font_res.backing, arena) else {
        return enc;
    };
    if let Some(name) = enc_res.obj.as_name(enc_res.backing) {
        enc.has_explicit_encoding = true;
        enc.base = match name {
            b"WinAnsiEncoding" => BaseEncoding::WinAnsi,
            b"MacRomanEncoding" => BaseEncoding::MacRoman,
            b"StandardEncoding" => BaseEncoding::Standard,
            _ => BaseEncoding::None,
        };
        return enc;
    }
    enc.has_explicit_encoding = true;
    if let Some(base_obj) = enc_res.obj.dict_get(enc_res.backing, b"BaseEncoding")
        && let Ok(base_res) = doc.resolve_obj(base_obj, enc_res.backing, arena)
        && let Some(bname) = base_res.obj.as_name(base_res.backing)
    {
        enc.base = match bname {
            b"WinAnsiEncoding" => BaseEncoding::WinAnsi,
            b"MacRomanEncoding" => BaseEncoding::MacRoman,
            b"StandardEncoding" => BaseEncoding::Standard,
            _ => BaseEncoding::None,
        };
    }
    if let Some(diff_obj) = enc_res.obj.dict_get(enc_res.backing, b"Differences")
        && let Ok(diff_res) = doc.resolve_obj(diff_obj, enc_res.backing, arena)
        && let Some(arr) = diff_res.obj.as_array()
    {
        let mut cur_code: Option<u8> = None;
        for &item in arr {
            let Ok(item_res) = doc.resolve_obj(item, diff_res.backing, arena) else {
                continue;
            };
            if let Some(n) = item_res.obj.as_int() {
                if (0..=255).contains(&n) {
                    cur_code = Some(n as u8);
                } else {
                    cur_code = None;
                }
            } else if let Some(name_b) = item_res.obj.as_name(item_res.backing)
                && let Some(c) = cur_code
            {
                if let Ok(s) = core::str::from_utf8(name_b) {
                    enc.differences.push((c, s.to_owned()));
                }
                cur_code = c.checked_add(1);
            }
        }
        enc.differences.sort_by_key(|&(c, _)| c);
        enc.differences.dedup_by_key(|e| e.0);
    }
    enc
}

fn load_cid_cmap_recursive<'d>(
    doc: &PdfDoc<'d>,
    enc_res: ResolvedObj<'_>,
    arena: &PageArena,
    depth: u8,
) -> Option<CidCMap> {
    if depth > MAX_USECMAP_DEPTH {
        return None;
    }
    if let Some(name) = enc_res.obj.as_name(enc_res.backing) {
        return CidCMap::from_predefined_name(name);
    }
    let stm = enc_res.obj.as_stream()?;
    let decoded = doc
        .decode_stream(stm, enc_res.backing, arena, MAX_CMAP_STREAM_BYTES)
        .ok()?;
    let mut cmap = CidCMap::parse(&decoded).ok()?;
    if let Some(use_obj) = enc_res.obj.dict_get(enc_res.backing, b"UseCMap")
        && let Ok(use_res) = doc.resolve_obj(use_obj, enc_res.backing, arena)
        && let Some(parent) = load_cid_cmap_recursive(doc, use_res, arena, depth + 1)
    {
        cmap.merge_parent(&parent);
    }
    Some(cmap)
}

fn parse_cid_w_array<'d>(
    doc: &PdfDoc<'d>,
    w_res: ResolvedObj<'_>,
    arena: &PageArena,
    out: &mut Vec<(u16, u16, f32)>,
) {
    let Some(arr) = w_res.obj.as_array() else {
        return;
    };
    let mut i = 0usize;
    while i + 1 < arr.len() && out.len() < MAX_CMAP_ENTRIES {
        let Ok(c1_res) = doc.resolve_obj(arr[i], w_res.backing, arena) else {
            break;
        };
        let Some(c1_i) = c1_res.obj.as_int() else {
            i += 1;
            continue;
        };
        let Ok(c1) = u16::try_from(c1_i) else {
            i += 1;
            continue;
        };
        let Ok(next_res) = doc.resolve_obj(arr[i + 1], w_res.backing, arena) else {
            break;
        };
        if let Some(widths) = next_res.obj.as_array() {
            for (k, &wo) in widths.iter().enumerate() {
                if let Ok(wr) = doc.resolve_obj(wo, next_res.backing, arena)
                    && let Some(wf) = wr.obj.as_f64()
                    && wf.is_finite()
                {
                    let cid = c1.saturating_add(k.min(u16::MAX as usize) as u16);
                    out.push((cid, cid, wf as f32));
                }
            }
            i += 2;
        } else if i + 2 < arr.len() {
            let Ok(w_val_res) = doc.resolve_obj(arr[i + 2], w_res.backing, arena) else {
                break;
            };
            if let (Some(c2_i), Some(wf)) = (next_res.obj.as_int(), w_val_res.obj.as_f64())
                && let Ok(c2) = u16::try_from(c2_i)
                && c2 >= c1
                && wf.is_finite()
            {
                out.push((c1, c2, wf as f32));
            }
            i += 3;
        } else {
            break;
        }
    }
}

fn parse_cid_w2_array<'d>(
    doc: &PdfDoc<'d>,
    w2_res: ResolvedObj<'_>,
    arena: &PageArena,
    out: &mut Vec<(u16, u16, f32, f32, f32)>,
) {
    let Some(arr) = w2_res.obj.as_array() else {
        return;
    };
    let mut i = 0usize;
    while i + 1 < arr.len() && out.len() < MAX_CMAP_ENTRIES {
        let Ok(c1_res) = doc.resolve_obj(arr[i], w2_res.backing, arena) else {
            break;
        };
        let Some(c1_i) = c1_res.obj.as_int() else {
            i += 1;
            continue;
        };
        let Ok(c1) = u16::try_from(c1_i) else {
            i += 1;
            continue;
        };
        let Ok(next_res) = doc.resolve_obj(arr[i + 1], w2_res.backing, arena) else {
            break;
        };
        if let Some(sub) = next_res.obj.as_array() {
            let mut k = 0usize;
            let mut idx = 0u16;
            while k + 2 < sub.len() {
                if let (Ok(wy), Ok(vx), Ok(vy)) = (
                    doc.resolve_obj(sub[k], next_res.backing, arena),
                    doc.resolve_obj(sub[k + 1], next_res.backing, arena),
                    doc.resolve_obj(sub[k + 2], next_res.backing, arena),
                ) && let (Some(wy_f), Some(vx_f), Some(vy_f)) =
                    (wy.obj.as_f64(), vx.obj.as_f64(), vy.obj.as_f64())
                {
                    let cid = c1.saturating_add(idx);
                    out.push((cid, cid, wy_f as f32, vx_f as f32, vy_f as f32));
                }
                k += 3;
                idx = idx.saturating_add(1);
            }
            i += 2;
        } else if i + 4 < arr.len() {
            if let (Ok(wy), Ok(vx), Ok(vy)) = (
                doc.resolve_obj(arr[i + 2], w2_res.backing, arena),
                doc.resolve_obj(arr[i + 3], w2_res.backing, arena),
                doc.resolve_obj(arr[i + 4], w2_res.backing, arena),
            ) && let (Some(c2_i), Some(wy_f), Some(vx_f), Some(vy_f)) = (
                next_res.obj.as_int(),
                wy.obj.as_f64(),
                vx.obj.as_f64(),
                vy.obj.as_f64(),
            ) && let Ok(c2) = u16::try_from(c2_i)
                && c2 >= c1
            {
                out.push((c1, c2, wy_f as f32, vx_f as f32, vy_f as f32));
            }
            i += 5;
        } else {
            break;
        }
    }
}

fn parse_cid_metrics<'d>(
    doc: &PdfDoc<'d>,
    font_res: ResolvedObj<'_>,
    arena: &PageArena,
) -> CidFontMetrics {
    let mut metrics = CidFontMetrics::default();
    let Some(desc_raw) = font_res.obj.dict_get(font_res.backing, b"DescendantFonts") else {
        return metrics;
    };
    let Ok(desc_res) = doc.resolve_obj(desc_raw, font_res.backing, arena) else {
        return metrics;
    };
    let Some(first_cid) = desc_res.obj.as_array().and_then(|a| a.first().copied()) else {
        return metrics;
    };
    let Ok(cid_res) = doc.resolve_obj(first_cid, desc_res.backing, arena) else {
        return metrics;
    };

    if let Some(dw_obj) = cid_res.obj.dict_get(cid_res.backing, b"DW")
        && let Ok(dw_res) = doc.resolve_obj(dw_obj, cid_res.backing, arena)
        && let Some(dw) = dw_res.obj.as_f64()
        && dw.is_finite()
    {
        metrics.dw = dw as f32;
    }
    if let Some(w_obj) = cid_res.obj.dict_get(cid_res.backing, b"W")
        && let Ok(w_res) = doc.resolve_obj(w_obj, cid_res.backing, arena)
    {
        parse_cid_w_array(doc, w_res, arena, &mut metrics.w);
    }
    if let Some(dw2_obj) = cid_res.obj.dict_get(cid_res.backing, b"DW2")
        && let Ok(dw2_res) = doc.resolve_obj(dw2_obj, cid_res.backing, arena)
        && let Some(arr) = dw2_res.obj.as_array()
        && arr.len() >= 2
        && let (Ok(r0), Ok(r1)) = (
            doc.resolve_obj(arr[0], dw2_res.backing, arena),
            doc.resolve_obj(arr[1], dw2_res.backing, arena),
        )
        && let (Some(v0), Some(v1)) = (r0.obj.as_f64(), r1.obj.as_f64())
    {
        metrics.dw2 = [v0 as f32, v1 as f32];
    }
    if let Some(w2_obj) = cid_res.obj.dict_get(cid_res.backing, b"W2")
        && let Ok(w2_res) = doc.resolve_obj(w2_obj, cid_res.backing, arena)
    {
        parse_cid_w2_array(doc, w2_res, arena, &mut metrics.w2);
    }
    if let Some(map_obj) = cid_res.obj.dict_get(cid_res.backing, b"CIDToGIDMap")
        && let Ok(map_res) = doc.resolve_obj(map_obj, cid_res.backing, arena)
        && let Some(stm) = map_res.obj.as_stream()
        && let Ok(decoded) = doc.decode_stream(stm, map_res.backing, arena, MAX_CMAP_STREAM_BYTES)
    {
        let n = decoded.len() / 2;
        let mut table = Vec::with_capacity(n);
        let (chunks, _) = decoded.as_chunks::<2>();
        for chunk in chunks {
            table.push(u16::from_be_bytes([chunk[0], chunk[1]]));
        }
        metrics.cid_to_gid_map = Some(table);
    }
    metrics
}

fn load_inline_base_font(base_font: &[u8]) -> RegisteredFont {
    let mut reg = RegisteredFont::from_face(FontFace::BuiltinFallback, None);
    if !base_font.is_empty() {
        reg.base_font = base_font.to_vec();
        if let Some(sys_tt) = load_system_fallback_font(base_font) {
            reg.face = FontFace::SystemTrueType(sys_tt);
        }
    }
    reg
}

/// Loads a [`RegisteredFont`] from a direct or indirect PDF font object.
#[inline(never)]
pub fn load_font_from_obj<'d>(
    doc: &PdfDoc<'d>,
    font_obj: PdfObj<'_>,
    backing: &[u8],
    arena: &PageArena,
) -> RegisteredFont {
    let mut reg = RegisteredFont::from_face(FontFace::BuiltinFallback, None);

    if let Ok(font_res) = doc.resolve_obj(font_obj, backing, arena) {
        if let Some(sub_obj) = font_res.obj.dict_get(font_res.backing, b"Subtype")
            && let Ok(sub_res) = doc.resolve_obj(sub_obj, font_res.backing, arena)
            && let Some(sub_name) = sub_res.obj.as_name(sub_res.backing)
        {
            if sub_name == b"Type0" {
                reg.is_type0 = true;
            } else if sub_name == b"Type3" {
                reg.is_type3 = true;
            }
        }

        if let Some(bf_obj) = font_res.obj.dict_get(font_res.backing, b"BaseFont")
            && let Ok(bf_res) = doc.resolve_obj(bf_obj, font_res.backing, arena)
            && let Some(base_name) = bf_res.obj.as_name(bf_res.backing)
        {
            reg.base_font = base_name.to_vec();
        }

        if let Some(tu_obj) = font_res.obj.dict_get(font_res.backing, b"ToUnicode")
            && let Ok(tu_res) = doc.resolve_obj(tu_obj, font_res.backing, arena)
            && let Some(tu_stm) = tu_res.obj.as_stream()
            && let Ok(decoded) =
                doc.decode_stream(tu_stm, tu_res.backing, arena, MAX_CMAP_STREAM_BYTES)
            && let Ok(parsed_cmap) = ToUnicodeCMap::parse(&decoded)
        {
            reg.to_unicode = Some(parsed_cmap);
        }

        if reg.is_type0 {
            if let Some(enc_obj) = font_res.obj.dict_get(font_res.backing, b"Encoding")
                && let Ok(enc_res) = doc.resolve_obj(enc_obj, font_res.backing, arena)
            {
                reg.cid_cmap = load_cid_cmap_recursive(doc, enc_res, arena, 0);
            }
            reg.cid_metrics = Some(parse_cid_metrics(doc, font_res, arena));
        } else {
            reg.encoding = parse_simple_encoding(doc, font_res, arena);
            if let Some(fc_obj) = font_res.obj.dict_get(font_res.backing, b"FirstChar")
                && let Ok(fc_res) = doc.resolve_obj(fc_obj, font_res.backing, arena)
                && let Some(fc) = fc_res.obj.as_int()
                && (0..=255).contains(&fc)
            {
                reg.first_char = fc as u8;
            }
            if let Some(w_obj) = font_res.obj.dict_get(font_res.backing, b"Widths")
                && let Ok(w_res) = doc.resolve_obj(w_obj, font_res.backing, arena)
                && let Some(arr) = w_res.obj.as_array()
            {
                reg.widths.reserve(arr.len().min(256));
                for &wo in arr.iter().take(256) {
                    if let Ok(wr) = doc.resolve_obj(wo, w_res.backing, arena)
                        && let Some(wf) = wr.obj.as_f64()
                    {
                        reg.widths.push(wf as f32);
                    } else {
                        reg.widths.push(0.0);
                    }
                }
            }
        }

        if let Some(desc_res) = resolve_font_descriptor(doc, font_res, arena) {
            if let Some(fl_obj) = desc_res.obj.dict_get(desc_res.backing, b"Flags")
                && let Ok(fl_res) = doc.resolve_obj(fl_obj, desc_res.backing, arena)
                && let Some(flags) = fl_res.obj.as_int()
            {
                // Bit 3 (1-based) = mask 4 is Symbolic; Bit 6 (mask 32) is Nonsymbolic
                reg.is_symbolic = (flags & 4) != 0;
            }

            if let Some(ff2) = desc_res.obj.dict_get(desc_res.backing, b"FontFile2")
                && let Ok(stm_res) = doc.resolve_obj(ff2, desc_res.backing, arena)
                && let Some(stm) = stm_res.obj.as_stream()
                && let Ok(bytes) =
                    doc.decode_stream(stm, stm_res.backing, arena, MAX_FONT_STREAM_BYTES)
                && let Ok(tt) = TrueTypeFont::parse(&bytes)
            {
                reg.face = FontFace::TrueType(tt);
            } else if let Some(ff3) = desc_res.obj.dict_get(desc_res.backing, b"FontFile3")
                && let Ok(stm_res) = doc.resolve_obj(ff3, desc_res.backing, arena)
                && let Some(stm) = stm_res.obj.as_stream()
                && let Ok(bytes) =
                    doc.decode_stream(stm, stm_res.backing, arena, MAX_FONT_STREAM_BYTES)
            {
                if let Ok(tt) = TrueTypeFont::parse(&bytes) {
                    reg.face = FontFace::TrueType(tt);
                } else if let Ok(cff) = CffFont::parse(&bytes) {
                    reg.face = FontFace::Cff(cff);
                }
            } else if let Some(ff1) = desc_res.obj.dict_get(desc_res.backing, b"FontFile")
                && let Ok(stm_res) = doc.resolve_obj(ff1, desc_res.backing, arena)
                && let Some(stm) = stm_res.obj.as_stream()
                && let Ok(bytes) =
                    doc.decode_stream(stm, stm_res.backing, arena, MAX_FONT_STREAM_BYTES)
            {
                let length1 = stm_res
                    .obj
                    .dict_get(stm_res.backing, b"Length1")
                    .and_then(|o| doc.resolve_obj(o, stm_res.backing, arena).ok())
                    .and_then(|r| r.obj.as_int())
                    .and_then(|v| usize::try_from(v).ok());
                let length2 = stm_res
                    .obj
                    .dict_get(stm_res.backing, b"Length2")
                    .and_then(|o| doc.resolve_obj(o, stm_res.backing, arena).ok())
                    .and_then(|r| r.obj.as_int())
                    .and_then(|v| usize::try_from(v).ok());
                if let Ok(t1) = Type1Font::parse(&bytes, length1, length2) {
                    reg.face = FontFace::Type1(t1);
                }
            }
        }
        if matches!(reg.face, FontFace::BuiltinFallback)
            && !reg.base_font.is_empty()
            && !reg.is_type3
            && let Some(sys_tt) = load_system_fallback_font(&reg.base_font)
        {
            reg.face = FontFace::SystemTrueType(sys_tt);
        }
    }

    reg
}

#[inline(never)]
fn load_single_font<'d>(doc: &PdfDoc<'d>, font_ref: ObjRef, arena: &PageArena) -> RegisteredFont {
    let Ok(font_res) = doc.resolve_ref(font_ref, arena) else {
        return RegisteredFont::from_face(FontFace::BuiltinFallback, None);
    };
    load_font_from_obj(doc, font_res.obj, font_res.backing, arena)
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

    /// Returns a cached or newly loaded `Arc<RegisteredFont>` for `obj_ref`.
    #[inline(never)]
    pub fn get_or_load_arc<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        obj_ref: ObjRef,
        arena: &PageArena,
    ) -> Arc<RegisteredFont> {
        let key = (obj_ref.num, obj_ref.generation);
        match self
            .entries
            .binary_search_by_key(&key, |(r, _)| (r.num, r.generation))
        {
            Ok(pos) => Arc::clone(&self.entries[pos].1),
            Err(insert_pos) => {
                let loaded = Arc::new(load_single_font(doc, obj_ref, arena));
                if self.entries.len() >= self.max_entries {
                    self.entries.clear();
                    self.entries.push((obj_ref, Arc::clone(&loaded)));
                } else {
                    self.entries
                        .insert(insert_pos, (obj_ref, Arc::clone(&loaded)));
                }
                loaded
            }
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
                out.register_arc(
                    font_id,
                    Arc::new(load_inline_base_font(entry.base_font_bytes())),
                );
                continue;
            };
            let arc = self.get_or_load_arc(doc, font_ref, arena);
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
    /// When `is_raw_gid` is `true`, `key.glyph_id` is treated as a resolved face GID
    /// (e.g. `GLYPH_FLAG_RAW_GID`) and outlined via [`RegisteredFont::glyph_outline_by_gid`].
    /// When the atlas is full, clears existing entries and increments `resets()` so
    /// heap usage remains strictly bounded.
    pub fn get_or_rasterize_gid(
        &mut self,
        key: GlyphKey,
        is_raw_gid: bool,
        registry: &FontRegistry,
    ) -> Option<AtlasGlyph> {
        if let Ok(idx) = self.entries.binary_search_by_key(&key, |e| e.0) {
            return Some(self.entries[idx].1);
        }

        let font = registry.get(key.font_id)?;
        let has_outline = if is_raw_gid {
            font.glyph_outline_by_gid(key.glyph_id, &mut self.outline_scratch)
        } else if matches!(font.face, FontFace::SystemTrueType(_)) {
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

    /// Returns a cached glyph or rasterizes and shelf-packs it into the atlas.
    #[inline]
    pub fn get_or_rasterize(
        &mut self,
        key: GlyphKey,
        registry: &FontRegistry,
    ) -> Option<AtlasGlyph> {
        self.get_or_rasterize_gid(key, false, registry)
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

    #[test]
    fn truetype_post_and_symbol_cmap_resolution() {
        // Test post Format 2.0 parsing with swapped names (like post_cambiada.pdf)
        let mut post = vec![0u8; 32];
        post[0..4].copy_from_slice(&0x0002_0000u32.to_be_bytes());
        push_u16(&mut post, 3); // numGlyphs = 3
        push_u16(&mut post, 0); // gid 0 -> .notdef
        push_u16(&mut post, 258); // gid 1 -> "B" (swapped!)
        push_u16(&mut post, 259); // gid 2 -> "A" (swapped!)
        post.push(1);
        post.push(b'B');
        post.push(1);
        post.push(b'A');
        let names = parse_post_table(&post, 3);
        assert!(names.binary_search_by(|(n, _)| n.as_str().cmp("A")).is_ok());
        assert!(names.binary_search_by(|(n, _)| n.as_str().cmp("B")).is_ok());
        let a_gid = names
            .binary_search_by(|(n, _)| n.as_str().cmp("A"))
            .map(|i| names[i].1)
            .unwrap();
        assert_eq!(a_gid, 2);

        // Ensure non-symbolic RegisteredFont prefers Unicode cmap (3,1) over swapped post names
        let ttf_bytes = build_synthetic_ttf();
        let mut tt = TrueTypeFont::parse(&ttf_bytes).expect("valid ttf");
        tt.post_names = names;
        let mut reg = RegisteredFont::from_face(FontFace::TrueType(tt), None);
        reg.encoding = SimpleEncoding {
            base: BaseEncoding::WinAnsi,
            differences: Vec::new(),
            has_explicit_encoding: true,
        };
        reg.is_symbolic = false;
        let mut decoded = Vec::new();
        reg.decode_string(b"A", &mut decoded);
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].gid, 1); // cmap (3,1) gives GID 1, NOT swapped post GID 2
    }

    #[test]
    fn cff_charset_and_string_index() {
        // Real CFF payload structure matching fuente_cff.pdf:
        // String INDEX = ["box"], charset Format 0 mapping gid 1 -> SID 391 ("box")
        let cs0 = [14u8]; // .notdef
        let cs1 = [
            100 + 139, // 100
            139,       // 0
            21,        // rmoveto
            28,
            0x01,
            0xF4, // 500
            6,    // hlineto
            28,
            0x01,
            0xF4, // 500
            7,    // vlineto
            14,   // endchar
        ];
        let cs_index = build_cff_index(&[&cs0, &cs1]);
        let charset = [0u8, 0x01, 0x87]; // Format 0, SID 391 (0x0187)
        let priv_dict = [28, 0x03, 0xE8, 20]; // defaultWidthX = 1000
        let name_idx = build_cff_index(&[b"Caja"]);
        let string_idx = build_cff_index(&[b"box"]);
        let gsubr_idx = build_cff_index(&[]);

        let make_top = |cs_off: i32, ch_off: i32, pr_off: i32| -> Vec<u8> {
            let mut d = Vec::new();
            d.push(28);
            push_i16(&mut d, ch_off as i16);
            d.push(15); // charset
            d.push(28);
            push_i16(&mut d, cs_off as i16);
            d.push(17); // CharStrings
            d.push(28);
            push_i16(&mut d, priv_dict.len() as i16);
            d.push(28);
            push_i16(&mut d, pr_off as i16);
            d.push(18); // Private
            d
        };

        let dummy_top = build_cff_index(&[&make_top(0, 0, 0)]);
        let cs_off = 4 + name_idx.len() + dummy_top.len() + string_idx.len() + gsubr_idx.len();
        let ch_off = cs_off + cs_index.len();
        let pr_off = ch_off + charset.len();
        let top_idx = build_cff_index(&[&make_top(cs_off as i32, ch_off as i32, pr_off as i32)]);

        let mut cff_bytes = vec![1, 0, 4, 1];
        cff_bytes.extend_from_slice(&name_idx);
        cff_bytes.extend_from_slice(&top_idx);
        cff_bytes.extend_from_slice(&string_idx);
        cff_bytes.extend_from_slice(&gsubr_idx);
        cff_bytes.extend_from_slice(&cs_index);
        cff_bytes.extend_from_slice(&charset);
        cff_bytes.extend_from_slice(&priv_dict);

        let cff = CffFont::parse(&cff_bytes).expect("valid cff with charset");
        assert_eq!(cff.gid_by_name("box"), Some(1));
        assert_eq!(cff.units_per_em(), 1000.0);

        let mut reg = RegisteredFont::from_face(FontFace::Cff(cff), None);
        reg.encoding = SimpleEncoding {
            base: BaseEncoding::None,
            differences: vec![(65, "box".to_owned())],
            has_explicit_encoding: true,
        };
        let mut decoded = Vec::new();
        reg.decode_string(b"A", &mut decoded);
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].gid, 1);
    }

    #[test]
    fn type1_eexec_and_charstring_exec() {
        let encrypt = |plain: &[u8], mut r: u16| -> Vec<u8> {
            let mut out = Vec::with_capacity(plain.len());
            for &p in plain {
                let c = p ^ ((r >> 8) as u8);
                r = u16::from(c)
                    .wrapping_add(r)
                    .wrapping_mul(52845)
                    .wrapping_add(22719);
                out.push(c);
            }
            out
        };

        // CharString for "box": hsbw(0, 1000), rmoveto(0,0), hlineto(500), vlineto(500), closepath, endchar
        let mut cs_plain = vec![0u8, 0, 0, 0]; // lenIV = 4 random bytes
        cs_plain.extend_from_slice(&[
            139, // 0 (sbx)
            250, 124, // 1000 (wx): (250-247)*256 + 124 + 108 = 1000
            13,  // hsbw
            139, 139, 21, // rmoveto(0, 0)
            248, 136, 6, // hlineto(500): (248-247)*256 + 136 + 108 = 500
            248, 136, 7,  // vlineto(500)
            9,  // closepath
            14, // endchar
        ]);
        let cs_enc = encrypt(&cs_plain, 4330);

        let mut priv_plain = b"1234/lenIV 4 def /CharStrings 1 dict dup begin /box ".to_vec();
        priv_plain.extend_from_slice(format!("{} RD ", cs_enc.len()).as_bytes());
        priv_plain.extend_from_slice(&cs_enc);
        priv_plain.extend_from_slice(b" ND end readonly def");
        let priv_enc = encrypt(&priv_plain, 55665);

        let ascii = b"%!PS-AdobeFont-1.0: Caja\n/FontMatrix [0.001 0 0 0.001 0 0] def\n/Encoding 256 array dup 65 /box put def\ncurrentfile eexec\n";
        let mut stream = ascii.to_vec();
        stream.extend_from_slice(&priv_enc);

        let t1 = Type1Font::parse(&stream, Some(ascii.len()), Some(priv_enc.len()))
            .expect("valid synthetic type1");
        assert_eq!(t1.units_per_em(), 1000.0);
        let gid = t1.gid_by_code(65).expect("code 65 -> box");
        let mut outline = GlyphOutline::default();
        assert!(t1.glyph_outline(gid, &mut outline));
        assert_eq!(outline.advance_units, 1000.0);
        assert!(outline.segs.len() >= 4);
    }

    /// pdfTeX-style builtin encoding (`/.notdef` before the entries) and a flex glyph,
    /// as in the Computer Modern fonts of LaTeX papers.
    #[test]
    fn type1_pdftex_encoding_and_flex() {
        let encrypt = |plain: &[u8], mut r: u16| -> Vec<u8> {
            let mut out = Vec::with_capacity(plain.len());
            for &p in plain {
                let c = p ^ ((r >> 8) as u8);
                r = u16::from(c)
                    .wrapping_add(r)
                    .wrapping_mul(52845)
                    .wrapping_add(22719);
                out.push(c);
            }
            out
        };
        let n = |v: i32| (v + 139) as u8; // one-byte charstring number, -107..=107
        let mut cs = vec![0u8, 0, 0, 0];
        cs.extend_from_slice(&[n(0), 248, 136, 13]); // hsbw 0 500
        cs.extend_from_slice(&[n(10), n(0), 21]); // rmoveto -> (10, 0)
        cs.extend_from_slice(&[n(0), n(1), 12, 16]); // 0 1 callothersubr: flex start
        for (dx, dy) in [
            (20, 0),
            (10, 5),
            (10, 0),
            (10, -5),
            (10, -5),
            (10, 0),
            (10, 5),
        ] {
            cs.extend_from_slice(&[n(dx), n(dy), 21, n(0), n(2), 12, 16]);
        }
        // 50 90 0 3 0 callothersubr pop pop setcurrentpoint: flex end
        cs.extend_from_slice(&[
            n(50),
            n(90),
            n(0),
            n(3),
            n(0),
            12,
            16,
            12,
            17,
            12,
            17,
            12,
            33,
        ]);
        cs.extend_from_slice(&[9, 14]); // closepath endchar
        let cs_enc = encrypt(&cs, 4330);

        let mut priv_plain = b"1234/lenIV 4 def /CharStrings 1 dict dup begin /comma ".to_vec();
        priv_plain.extend_from_slice(format!("{} RD ", cs_enc.len()).as_bytes());
        priv_plain.extend_from_slice(&cs_enc);
        priv_plain.extend_from_slice(b" ND end readonly def");
        let priv_enc = encrypt(&priv_plain, 55665);
        let ascii = b"%!PS-AdobeFont-1.0: CMMI10\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n/Encoding 256 array\n0 1 255 {1 index exch /.notdef put} for\ndup 59 /comma put\nreadonly def\ncurrentfile eexec\n";
        let mut stream = ascii.to_vec();
        stream.extend_from_slice(&priv_enc);

        let t1 = Type1Font::parse(&stream, Some(ascii.len()), Some(priv_enc.len())).unwrap();
        let gid = t1.gid_by_code(59).expect("builtin encoding past /.notdef");
        let mut out = GlyphOutline::default();
        assert!(t1.glyph_outline(gid, &mut out));
        let moves = out
            .segs
            .iter()
            .filter(|s| matches!(s, OutlineSeg::MoveTo(..)))
            .count();
        assert_eq!(
            moves, 1,
            "flex points must not open subpaths: {:?}",
            out.segs
        );
        assert!(
            out.segs
                .contains(&OutlineSeg::CubicTo(40.0, 5.0, 50.0, 5.0, 60.0, 0.0))
        );
        assert!(
            out.segs
                .contains(&OutlineSeg::CubicTo(70.0, -5.0, 80.0, -5.0, 90.0, 0.0))
        );
    }

    #[test]
    fn type0_cmap_usecmap_predefined_and_identity_v() {
        let parent_src = b"begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange 1 begincidrange <484F> <484F> 7 endcidrange endcmap";
        let child_src = b"begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange 1 begincidrange <6ACD> <6ACD> 7 endcidrange endcmap";
        let parent = CidCMap::parse(parent_src).expect("parent cmap");
        let mut child = CidCMap::parse(child_src).expect("child cmap");
        child.merge_parent(&parent);
        assert_eq!(child.decode_next(&[0x48, 0x4F]), Some((0x484F, 2, 7)));
        assert_eq!(child.decode_next(&[0x6A, 0xCD]), Some((0x6ACD, 2, 7)));

        // Predefined CMaps matching cmap_predefinidos.pdf
        let gbk = CidCMap::from_predefined_name(b"GBK-EUC-H").unwrap();
        assert_eq!(gbk.decode_next(&[0xCD, 0xBC]), Some((0xCDBC, 2, 3693)));
        let b5 = CidCMap::from_predefined_name(b"ETen-B5-H").unwrap();
        assert_eq!(b5.decode_next(&[0xA6, 0x72]), Some((0xA672, 2, 959)));
        let ksc = CidCMap::from_predefined_name(b"KSC-EUC-H").unwrap();
        assert_eq!(ksc.decode_next(&[0xB3, 0xAA]), Some((0xB3AA, 2, 1377)));
        let sjis = CidCMap::from_predefined_name(b"90ms-RKSJ-H").unwrap();
        assert_eq!(sjis.decode_next(&[0x96, 0x7B]), Some((0x967B, 2, 3722)));

        // Identity-V vertical metrics
        let mut reg = RegisteredFont::from_face(FontFace::BuiltinFallback, None);
        reg.is_type0 = true;
        reg.cid_cmap = Some(CidCMap::identity(true));
        reg.cid_metrics = Some(CidFontMetrics::default());
        assert!(reg.is_vertical());
        let mut glyphs = Vec::new();
        reg.decode_string(&[0x00, 0x01], &mut glyphs);
        assert_eq!(glyphs.len(), 1);
        assert_eq!(glyphs[0].gid, 1);
        assert!(glyphs[0].is_vertical);
        assert_eq!(glyphs[0].origin_x_1000, 500.0);
        assert_eq!(glyphs[0].origin_y_1000, 880.0);
        assert_eq!(glyphs[0].advance_y_1000, -1000.0);
    }

    #[test]
    fn standard14_widths_and_agl() {
        assert_eq!(standard14_width(b"Helvetica-Bold", b'M'), Some(833.0));
        assert_eq!(standard14_width(b"Helvetica-Bold", b'I'), Some(278.0));
        assert_eq!(standard14_width(b"Courier", b'M'), Some(600.0));
        assert_eq!(agl_name_to_unicode("A"), Some(0x0041));
        assert_eq!(agl_name_to_unicode("Euro"), Some(0x20AC));
        assert_eq!(agl_name_to_unicode("uni0042"), Some(0x0042));
        assert_eq!(agl_name_to_unicode("u1F600"), Some(0x1F600));
    }

    #[test]
    fn inline_font_and_raw_gid_atlas() {
        let reg = load_inline_base_font(b"Helvetica-Bold");
        assert_eq!(reg.base_font, b"Helvetica-Bold");
        let mut decoded = Vec::new();
        reg.decode_string(b"MI", &mut decoded);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].advance_x_1000, 833.0);
        assert_eq!(decoded[1].advance_x_1000, 278.0);

        let mut registry = FontRegistry::new();
        let gid_m = decoded[0].gid;
        registry.register_arc(0, Arc::new(reg));

        let mut atlas = GlyphAtlas::new(128, 128);
        let key = GlyphKey {
            font_id: 0,
            glyph_id: gid_m,
            quantized_size: GlyphKey::quantize_size(24.0),
        };
        let ag = atlas.get_or_rasterize_gid(key, true, &registry);
        assert!(ag.is_some());
        let ag = ag.unwrap();
        assert!(ag.width > 0 && ag.height > 0);
    }

    #[test]
    fn cff_exponential_subr_bomb_bounded() {
        fn push_cff_index(items: &[Vec<u8>], out: &mut Vec<u8>) -> CffIndex {
            let start = out.len();
            let count = u16::try_from(items.len()).unwrap();
            out.extend_from_slice(&count.to_be_bytes());
            out.push(2); // off_size = 2
            let mut off = 1u16;
            for item in items {
                out.extend_from_slice(&off.to_be_bytes());
                off = off.checked_add(u16::try_from(item.len()).unwrap()).unwrap();
            }
            out.extend_from_slice(&off.to_be_bytes());
            for item in items {
                out.extend_from_slice(item);
            }
            let (idx, end) = CffIndex::parse(out, start).unwrap();
            assert_eq!(end, out.len());
            idx
        }

        const LEVELS: usize = 20;
        let subr_count = u16::try_from(LEVELS + 1).unwrap();
        let bias = subr_bias(subr_count); // 107 for count < 1240
        let mut subrs: Vec<Vec<u8>> = Vec::with_capacity(LEVELS + 1);
        for i in 0..LEVELS {
            let raw = (i as i32 + 1) - bias;
            let enc = u8::try_from(raw + 139).unwrap();
            // Push bias-adjusted index of (i + 1), callsubr twice, return.
            subrs.push(vec![enc, 10, enc, 10, 11]);
        }
        // Leaf subr: rlineto(1, 0), return.
        subrs.push(vec![140, 139, 5, 11]);

        let raw_zero = 0i32 - bias;
        let enc_zero = u8::try_from(raw_zero + 139).unwrap();
        // Top charstring: rmoveto(0, 0), callsubr(0), endchar.
        let cs = vec![139, 139, 21, enc_zero, 10, 14];

        let mut data = Vec::new();
        let charstrings = push_cff_index(&[cs], &mut data);
        let local_subrs = push_cff_index(&subrs, &mut data);

        let cff = CffFont {
            data,
            charstrings,
            global_subrs: CffIndex::default(),
            local_subrs,
            strings: CffIndex::default(),
            name_to_gid: Vec::new(),
            cid_to_gid: Vec::new(),
            encoding: [None; 256],
            is_cid: false,
            has_custom_charset: false,
            font_matrix: [0.001, 0.0, 0.0, 0.001, 0.0, 0.0],
            units_per_em: 1000.0,
            default_width_x: 500.0,
            nominal_width_x: 0.0,
        };

        let cs_bytes = cff.charstrings.get(&cff.data, 0).unwrap();
        let mut out = GlyphOutline::default();
        let mut vm = Type2Vm {
            cff: &cff,
            stack: [0.0; MAX_CS_STACK],
            sp: 0,
            x: 0.0,
            y: 0.0,
            stem_count: 0,
            has_width: false,
            width: cff.default_width_x,
            in_subpath: false,
            finished: false,
            ops: 0,
        };

        let t0 = std::time::Instant::now();
        let _ = vm.exec(cs_bytes, 0, &mut out);
        let elapsed = t0.elapsed();

        assert!(elapsed < std::time::Duration::from_millis(250));
        assert!(out.segs.len() <= MAX_GLYPH_SEGMENTS);
        assert!(vm.ops <= MAX_CFF_OPS + 1);
    }
}
