//! Step 3: PDF Content Stream Compiler into contiguous SoA Display Lists.
//!
//! Zero-allocation-churn interpreter translating ISO 32000-1 content stream
//! operators (`q`/`Q`, `cm`, paths, colors, text, `Do` Image/Form XObjects, and
//! inline images) into [`DisplayList`] painter's-order batches.

use std::sync::Arc;

use crate::PdfError;
use crate::Span;
use crate::arena::PageArena;
use crate::display_list::{
    BlendMode, COLOR_BLACK, CompiledPattern, DashSpec, DisplayList, DrawKind, FillRule, FontEntry,
    GLYPH_FLAG_DIRECT_VECTOR, GLYPH_FLAG_RAW_GID, GroupSpec, INLINE_IMAGE_OBJ_FLAG,
    ImageColorSpace, InlineImageData, Matrix2D, MeshDraw, MeshSoA, MeshTri, PaintMode, PathStyle,
    ResolvedCs, ShadingDraw, ShadingFuncEntry, ShadingKind, SoftMaskSpec, StreamSpan, VERB_CLOSE,
    VERB_CUBIC, VERB_LINE, VERB_MOVE, rgba_from_cmyk_f32, rgba_from_gray_f32, rgba_from_rgb_f32,
    rgba8,
};
use crate::font::{DecodedGlyph, DocumentFontCache, GlyphOutline, OutlineSeg, RegisteredFont};
use crate::inflate::{CcittParams, LzwParams, PredictorParams};
use crate::pdf::ObjRef;
use crate::pdf::function::{PdfFunction, parse_pdf_function};
use crate::pdf::object::{DictEntry, PdfDoc, PdfObj, PdfStream};
use crate::pdf::page::{
    MAX_PAGE_CONTENT_BYTES, PageInfo, PageResources, PageSlot, for_each_page_content, resolve_page,
    resolve_page_slot,
};
use crate::simd_lexer::{SimdLexer, Token, is_pdf_ws, is_ws_or_delim};

const MAX_GSTATE_DEPTH: usize = 131_072;
const MAX_OPERANDS: usize = 64;
const MAX_FORM_DEPTH: usize = 512;
const MAX_FORM_INVOCATIONS: u32 = 250_000;
const MAX_PAGE_OPS: u32 = 8_000_000;
const MAX_PAGE_VERBS: usize = 4_000_000;
const MAX_ARRAY_DEPTH: u32 = 16;
const MAX_DASH_ELEMS: usize = 256;
const MAX_DASH_POOL_LEN: usize = 1_000_000;
const MAX_FORM_CACHE_ENTRIES: usize = 512;
const MAX_FORM_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_GS_CACHE_ENTRIES: usize = 256;
const MAX_CS_CACHE_ENTRIES: usize = 128;
const MAX_FONT_CACHE_ENTRIES: usize = 128;
const MAX_ANNOTATIONS: usize = 50_000;
const MAX_INLINE_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_SINGLE_INLINE_IMAGE_RGBA: usize = 16 * 1024 * 1024;
const MAX_INLINE_IMAGE_RAW_BYTES: usize = 64 * 1024 * 1024;
const MAX_PATTERN_DEPTH: u32 = 64;
const MAX_PATTERNS_PER_PAGE: usize = 4_096;
const MAX_SOFT_MASKS_PER_PAGE: usize = 256;
const MAX_OC_VE_DEPTH: u32 = 16;
const MAX_TYPE3_DEPTH: u32 = 8;
const MAX_FONT_HOIST_DEPTH: u32 = 64;
const MAX_MESH_STREAM_BYTES: usize = 32 * 1024 * 1024;
const MAX_MESH_TRIANGLES: usize = 1_000_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorSpaceKind {
    Gray,
    Rgb,
    Cmyk,
    Named,
    Pattern,
    None,
}

#[derive(Clone, Copy)]
struct GraphicsState {
    ctm: Matrix2D,
    fill_color: u32,
    stroke_color: u32,
    fill_alpha: f32,
    stroke_alpha: f32,
    line_width: f32,
    miter_limit: f32,
    line_cap: u8,
    line_join: u8,
    blend_mode: BlendMode,
    dash: DashSpec,
    fill_cs: ColorSpaceKind,
    stroke_cs: ColorSpaceKind,
    fill_cs_name: [u8; 32],
    fill_cs_len: u8,
    stroke_cs_name: [u8; 32],
    stroke_cs_len: u8,
    fill_pattern_id: u32,
    stroke_pattern_id: u32,
    fill_pattern_base_cs: ColorSpaceKind,
    stroke_pattern_base_cs: ColorSpaceKind,
    fill_pattern_base_name: [u8; 32],
    fill_pattern_base_len: u8,
    stroke_pattern_base_name: [u8; 32],
    stroke_pattern_base_len: u8,
    smask_id: u32,
    font_id: u16,
    font_size: f32,
    char_space: f32,
    word_space: f32,
    h_scale: f32,
    leading: f32,
    text_rise: f32,
    render_mode: u8,
    clip_id: u32,
}

impl Default for GraphicsState {
    #[inline]
    fn default() -> Self {
        Self {
            ctm: Matrix2D::IDENTITY,
            fill_color: COLOR_BLACK,
            stroke_color: COLOR_BLACK,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            line_width: 1.0,
            miter_limit: 10.0,
            line_cap: 0,
            line_join: 0,
            blend_mode: BlendMode::Normal,
            dash: DashSpec::default(),
            fill_cs: ColorSpaceKind::Gray,
            stroke_cs: ColorSpaceKind::Gray,
            fill_cs_name: [0; 32],
            fill_cs_len: 0,
            stroke_cs_name: [0; 32],
            stroke_cs_len: 0,
            fill_pattern_id: 0,
            stroke_pattern_id: 0,
            fill_pattern_base_cs: ColorSpaceKind::None,
            stroke_pattern_base_cs: ColorSpaceKind::None,
            fill_pattern_base_name: [0; 32],
            fill_pattern_base_len: 0,
            stroke_pattern_base_name: [0; 32],
            stroke_pattern_base_len: 0,
            smask_id: 0,
            font_id: 0,
            font_size: 12.0,
            char_space: 0.0,
            word_space: 0.0,
            h_scale: 1.0,
            leading: 0.0,
            text_rise: 0.0,
            render_mode: 0,
            clip_id: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum Operand {
    Num(f64),
    Name(Span),
    LitString(Span),
    HexString(Span),
    InlineDict(Span),
    Array { start: u32, len: u32 },
    Other,
}

impl Operand {
    #[inline]
    const fn default_placeholder() -> Self {
        Self::Other
    }
}

struct PageCtx<'d, 'a> {
    doc: &'d PdfDoc<'d>,
    resources: PageResources<'a>,
    arena: &'a PageArena,
    form_stack: [u32; MAX_FORM_DEPTH],
    form_depth: usize,
    form_invocations: u32,
    ops_executed: u32,
    ocg_states: &'a [(u32, bool)],
    pattern_depth: u32,
    type3_depth: u32,
    /// Parent CTM defining pattern space for nested tiling/shading patterns.
    pattern_space_ctm: Matrix2D,
    /// Cycle guards for self-referencing patterns, soft masks, and Type 3 fonts.
    active_patterns: Vec<ObjRef>,
    active_smasks: Vec<ObjRef>,
    active_type3: Vec<ObjRef>,
}

struct CachedForm {
    obj_num: u32,
    matrix: Option<Matrix2D>,
    bbox: Option<[f32; 4]>,
    has_resources: bool,
    empty_resources: bool,
    has_group: bool,
    has_oc: bool,
    decoded: Vec<u8>,
}

#[derive(Clone, Copy)]
struct CachedExtGState {
    res_ptr: usize,
    name: [u8; 32],
    name_len: u8,
    fill_alpha: Option<f32>,
    stroke_alpha: Option<f32>,
    line_width: Option<f32>,
    line_cap: Option<u8>,
    line_join: Option<u8>,
    miter_limit: Option<f32>,
    blend_mode: Option<BlendMode>,
    dash: Option<DashSpec>,
    has_smask: bool,
    smask_id: u32,
}

struct CachedCs {
    res_ptr: usize,
    name: [u8; 32],
    name_len: u8,
    cs: Option<ResolvedCs>,
}

#[derive(Clone, Copy)]
struct CachedSmask {
    g_obj_num: u32,
    g_gen: u16,
    luminosity: bool,
    bc_bits: [u32; 4],
    tr_num: u32,
    ctm_bits: [u32; 6],
    smask_id: u32,
}

struct Interpreter {
    state: GraphicsState,
    gstack: Vec<GraphicsState>,
    /// Minimum stack index `Q` may pop to (isolates caller frames from Form XObjects).
    gstack_floor: usize,

    text_matrix: Matrix2D,
    text_line_matrix: Matrix2D,
    text_clip_verbs: Vec<u8>,
    text_clip_coords: Vec<f32>,

    operands: [Operand; MAX_OPERANDS],
    op_len: usize,
    array_scratch: Vec<Operand>,
    array_tmp: Vec<Operand>,

    path_verbs: Vec<u8>,
    path_coords: Vec<f32>,
    cur_pt: (f32, f32),
    subpath_start: (f32, f32),
    has_cur_pt: bool,
    pending_clip: Option<FillRule>,
    bx_depth: u32,

    mc_stack: Vec<bool>,
    oc_hidden_depth: u32,

    /// Inside a Type 3 `/CharProcs` execution: `Some(true)` = d0 colored, `Some(false)` = d1 uncolored.
    type3_d0_colored: Option<bool>,
    type3_char_advance: Option<(f32, f32)>,
    in_type3_charproc: bool,
    active_font: Option<Arc<RegisteredFont>>,
    active_font_ref: Option<ObjRef>,

    dash_pool: Vec<f32>,
    dash_scale_buf: Vec<f32>,
    form_cache: Vec<CachedForm>,
    form_cache_bytes: usize,
    gs_cache: Vec<CachedExtGState>,
    cs_cache: Vec<CachedCs>,
    smask_cache: Vec<CachedSmask>,
    font_cache: DocumentFontCache,
    decoded_glyphs: Vec<DecodedGlyph>,
    glyph_outline: GlyphOutline,
    inline_image_bytes: usize,

    text_scratch: Vec<u8>,
}

impl Interpreter {
    fn new() -> Self {
        Self {
            state: GraphicsState::default(),
            gstack: Vec::new(),
            gstack_floor: 0,
            text_matrix: Matrix2D::IDENTITY,
            text_line_matrix: Matrix2D::IDENTITY,
            text_clip_verbs: Vec::new(),
            text_clip_coords: Vec::new(),
            operands: [Operand::default_placeholder(); MAX_OPERANDS],
            op_len: 0,
            array_scratch: Vec::new(),
            array_tmp: Vec::new(),
            path_verbs: Vec::new(),
            path_coords: Vec::new(),
            cur_pt: (0.0, 0.0),
            subpath_start: (0.0, 0.0),
            has_cur_pt: false,
            pending_clip: None,
            bx_depth: 0,
            mc_stack: Vec::new(),
            oc_hidden_depth: 0,
            type3_d0_colored: None,
            type3_char_advance: None,
            in_type3_charproc: false,
            active_font: None,
            active_font_ref: None,
            dash_pool: Vec::new(),
            dash_scale_buf: Vec::new(),
            form_cache: Vec::new(),
            form_cache_bytes: 0,
            gs_cache: Vec::new(),
            cs_cache: Vec::new(),
            smask_cache: Vec::new(),
            font_cache: DocumentFontCache::new(MAX_FONT_CACHE_ENTRIES),
            decoded_glyphs: Vec::new(),
            glyph_outline: GlyphOutline::default(),
            inline_image_bytes: 0,
            text_scratch: Vec::new(),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.state = GraphicsState::default();
        self.gstack.clear();
        self.gstack_floor = 0;
        self.text_matrix = Matrix2D::IDENTITY;
        self.text_line_matrix = Matrix2D::IDENTITY;
        self.text_clip_verbs.clear();
        self.text_clip_coords.clear();
        self.op_len = 0;
        self.array_scratch.clear();
        self.array_tmp.clear();
        self.path_verbs.clear();
        self.path_coords.clear();
        self.cur_pt = (0.0, 0.0);
        self.subpath_start = (0.0, 0.0);
        self.has_cur_pt = false;
        self.pending_clip = None;
        self.bx_depth = 0;
        self.mc_stack.clear();
        self.oc_hidden_depth = 0;
        self.type3_d0_colored = None;
        self.type3_char_advance = None;
        self.in_type3_charproc = false;
        self.active_font = None;
        self.active_font_ref = None;
        self.dash_pool.clear();
        self.dash_scale_buf.clear();
        self.form_cache.clear();
        self.form_cache_bytes = 0;
        self.gs_cache.clear();
        self.cs_cache.clear();
        self.smask_cache.clear();
        self.decoded_glyphs.clear();
        self.inline_image_bytes = 0;
        self.text_scratch.clear();
    }

    #[inline]
    fn push_operand(&mut self, op: Operand) -> Result<(), PdfError> {
        if self.op_len >= MAX_OPERANDS {
            if self.bx_depth > 0 {
                return Ok(());
            }
            return Err(PdfError::InvalidContentStream);
        }
        self.operands[self.op_len] = op;
        self.op_len += 1;
        Ok(())
    }

    #[inline]
    fn clear_operands(&mut self) {
        self.op_len = 0;
        self.array_scratch.clear();
        self.array_tmp.clear();
    }

    #[inline]
    fn last_num(&self) -> Option<f32> {
        if self.op_len == 0 {
            return None;
        }
        match self.operands[self.op_len - 1] {
            Operand::Num(v) => Some(v as f32),
            _ => None,
        }
    }

    #[inline]
    fn last_nums<const N: usize>(&self) -> Option<[f32; N]> {
        if self.op_len < N {
            return None;
        }
        let mut out = [0.0f32; N];
        let base = self.op_len - N;
        for (dst, &op) in out.iter_mut().zip(&self.operands[base..self.op_len]) {
            match op {
                Operand::Num(v) => *dst = v as f32,
                _ => return None,
            }
        }
        Some(out)
    }

    #[inline]
    fn last_name<'c>(&self, content: &'c [u8]) -> Option<&'c [u8]> {
        if self.op_len == 0 {
            return None;
        }
        match self.operands[self.op_len - 1] {
            Operand::Name(sp) => sp.as_bytes(content),
            _ => None,
        }
    }

    #[inline(never)]
    fn execute_stream<'d, 'a>(
        &mut self,
        content: &[u8],
        mut ctx: Option<&mut PageCtx<'d, 'a>>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        let mut lexer = SimdLexer::new(content);
        while let Some(tok) = lexer.next_token()? {
            match tok {
                Token::Int(n) => self.push_operand(Operand::Num(n as f64))?,
                Token::Real(v) => self.push_operand(Operand::Num(v))?,
                Token::Name(sp) => self.push_operand(Operand::Name(sp))?,
                Token::LitString(sp) => self.push_operand(Operand::LitString(sp))?,
                Token::HexString(sp) => self.push_operand(Operand::HexString(sp))?,
                Token::Bool(_) | Token::Null => self.push_operand(Operand::Other)?,
                Token::ArrayStart => {
                    let arr = self.parse_array(&mut lexer, 0)?;
                    self.push_operand(arr)?;
                }
                Token::DictStart => {
                    let start = lexer.pos().saturating_sub(2);
                    self.skip_inline_dict(&mut lexer, 0)?;
                    let end = lexer.pos();
                    let span = Span::from_range(start, end).unwrap_or(Span::new(0, 0));
                    self.push_operand(Operand::InlineDict(span))?;
                }
                Token::ArrayEnd | Token::DictEnd => {
                    if self.bx_depth == 0 {
                        return Err(PdfError::InvalidContentStream);
                    }
                }
                Token::Keyword(kw_span) => {
                    let kw = kw_span
                        .as_bytes(content)
                        .ok_or(PdfError::InvalidContentStream)?;
                    if kw == b"BI" {
                        self.clear_operands();
                        self.parse_and_emit_inline_image(&mut lexer, ctx.as_deref_mut(), out)?;
                    } else {
                        if let Some(c) = ctx.as_deref_mut() {
                            c.ops_executed = c.ops_executed.saturating_add(1);
                            if c.ops_executed > MAX_PAGE_OPS {
                                return Ok(());
                            }
                        }
                        let res = self.dispatch_op(kw, content, ctx.as_deref_mut(), out);
                        self.clear_operands();
                        res?;
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_array(&mut self, lexer: &mut SimdLexer<'_>, depth: u32) -> Result<Operand, PdfError> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }
        let tmp_start = self.array_tmp.len();
        loop {
            match lexer.next_token()? {
                Some(Token::ArrayEnd) => break,
                Some(Token::Int(n)) => self.array_tmp.push(Operand::Num(n as f64)),
                Some(Token::Real(v)) => self.array_tmp.push(Operand::Num(v)),
                Some(Token::Name(sp)) => self.array_tmp.push(Operand::Name(sp)),
                Some(Token::LitString(sp)) => self.array_tmp.push(Operand::LitString(sp)),
                Some(Token::HexString(sp)) => self.array_tmp.push(Operand::HexString(sp)),
                Some(Token::Bool(_) | Token::Null) => self.array_tmp.push(Operand::Other),
                Some(Token::ArrayStart) => {
                    let nested = self.parse_array(lexer, depth + 1)?;
                    self.array_tmp.push(nested);
                }
                Some(Token::DictStart) => {
                    self.skip_inline_dict(lexer, depth + 1)?;
                    self.array_tmp.push(Operand::Other);
                }
                Some(Token::DictEnd | Token::Keyword(_)) => {
                    return Err(PdfError::InvalidContentStream);
                }
                None => return Err(PdfError::UnexpectedEof),
            }
        }

        let start =
            u32::try_from(self.array_scratch.len()).map_err(|_| PdfError::InvalidContentStream)?;
        let len = u32::try_from(self.array_tmp.len() - tmp_start)
            .map_err(|_| PdfError::InvalidContentStream)?;
        self.array_scratch
            .extend_from_slice(&self.array_tmp[tmp_start..]);
        self.array_tmp.truncate(tmp_start);
        Ok(Operand::Array { start, len })
    }

    fn skip_inline_dict(&self, lexer: &mut SimdLexer<'_>, depth: u32) -> Result<(), PdfError> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }
        loop {
            match lexer.next_token()? {
                Some(Token::DictEnd) => return Ok(()),
                Some(Token::DictStart) => self.skip_inline_dict(lexer, depth + 1)?,
                Some(_) => {}
                None => return Err(PdfError::UnexpectedEof),
            }
        }
    }

    fn dispatch_op<'d, 'a>(
        &mut self,
        kw: &[u8],
        content: &[u8],
        ctx: Option<&mut PageCtx<'d, 'a>>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        match kw {
            // Graphics state
            b"q" => {
                if self.gstack.len() >= MAX_GSTATE_DEPTH {
                    return Err(PdfError::GraphicsStateOverflow);
                }
                self.gstack.push(self.state);
            }
            b"Q" => {
                if self.gstack.len() > self.gstack_floor
                    && let Some(prev) = self.gstack.pop()
                {
                    self.state = prev;
                }
            }
            b"cm" => {
                if let Some([a, b, c, d, e, f]) = self.last_nums::<6>() {
                    self.state.ctm = Matrix2D::new(a, b, c, d, e, f).concat(self.state.ctm);
                }
            }
            b"w" => {
                if let Some(w) = self.last_num() {
                    self.state.line_width = w.max(0.0);
                }
            }
            b"J" => {
                if let Some(cap) = self.last_num() {
                    self.state.line_cap = (cap as i32).clamp(0, 2) as u8;
                }
            }
            b"j" => {
                if let Some(join) = self.last_num() {
                    self.state.line_join = (join as i32).clamp(0, 2) as u8;
                }
            }
            b"M" => {
                if let Some(m) = self.last_num() {
                    self.state.miter_limit = m;
                }
            }
            b"d" => {
                if self.op_len >= 2
                    && let Operand::Array { start, len } = self.operands[self.op_len - 2]
                    && let Operand::Num(phase) = self.operands[self.op_len - 1]
                {
                    let s = start as usize;
                    let e = s.saturating_add(len as usize).min(self.array_scratch.len());
                    let offset = self.dash_pool.len();
                    if offset < MAX_DASH_POOL_LEN {
                        let mut dl = 0usize;
                        for &elem in &self.array_scratch[s..e] {
                            if let Operand::Num(v) = elem {
                                if dl >= MAX_DASH_ELEMS {
                                    break;
                                }
                                self.dash_pool.push((v as f32).max(0.0));
                                dl += 1;
                            }
                        }
                        self.state.dash = if dl == 0 {
                            DashSpec::default()
                        } else {
                            DashSpec {
                                offset: offset as u32,
                                len: dl as u16,
                                phase: phase as f32,
                            }
                        };
                    } else {
                        self.state.dash = DashSpec::default();
                    }
                }
            }
            b"gs" => {
                if let Some(page_ctx) = ctx
                    && let Some(name) = self.last_name(content)
                {
                    self.apply_ext_gstate(name, page_ctx, out);
                }
            }
            b"sh" => {
                if let Some(page_ctx) = ctx
                    && let Some(name) = self.last_name(content)
                {
                    let _ = self.exec_sh(name, page_ctx, out);
                }
            }
            b"ri" | b"i" => {}

            // Color operators (honoring /DefaultGray, /DefaultRGB, /DefaultCMYK)
            b"g" => {
                if !self.is_type3_uncolored()
                    && let Some(gray) = self.last_num()
                {
                    self.set_device_color(true, ColorSpaceKind::Gray, &[gray], ctx);
                }
            }
            b"G" => {
                if !self.is_type3_uncolored()
                    && let Some(gray) = self.last_num()
                {
                    self.set_device_color(false, ColorSpaceKind::Gray, &[gray], ctx);
                }
            }
            b"rg" => {
                if !self.is_type3_uncolored()
                    && let Some([r, g, b]) = self.last_nums::<3>()
                {
                    self.set_device_color(true, ColorSpaceKind::Rgb, &[r, g, b], ctx);
                }
            }
            b"RG" => {
                if !self.is_type3_uncolored()
                    && let Some([r, g, b]) = self.last_nums::<3>()
                {
                    self.set_device_color(false, ColorSpaceKind::Rgb, &[r, g, b], ctx);
                }
            }
            b"k" => {
                if !self.is_type3_uncolored()
                    && let Some([c, m, y, k]) = self.last_nums::<4>()
                {
                    self.set_device_color(true, ColorSpaceKind::Cmyk, &[c, m, y, k], ctx);
                }
            }
            b"K" => {
                if !self.is_type3_uncolored()
                    && let Some([c, m, y, k]) = self.last_nums::<4>()
                {
                    self.set_device_color(false, ColorSpaceKind::Cmyk, &[c, m, y, k], ctx);
                }
            }
            b"cs" => {
                if !self.is_type3_uncolored()
                    && let Some(name) = self.last_name(content)
                {
                    self.apply_cs(true, name, ctx);
                }
            }
            b"CS" => {
                if !self.is_type3_uncolored()
                    && let Some(name) = self.last_name(content)
                {
                    self.apply_cs(false, name, ctx);
                }
            }
            b"sc" | b"scn" => {
                if !self.is_type3_uncolored() {
                    self.apply_sc(true, content, ctx, out);
                }
            }
            b"SC" | b"SCN" => {
                if !self.is_type3_uncolored() {
                    self.apply_sc(false, content, ctx, out);
                }
            }

            // Path construction
            b"m" => {
                if let Some([x, y]) = self.last_nums::<2>() {
                    let (tx, ty) = self.state.ctm.transform_point(x, y);
                    self.path_verbs.push(VERB_MOVE);
                    self.path_coords.extend_from_slice(&[tx, ty]);
                    self.cur_pt = (tx, ty);
                    self.subpath_start = (tx, ty);
                    self.has_cur_pt = true;
                }
            }
            b"l" => {
                if self.has_cur_pt
                    && let Some([x, y]) = self.last_nums::<2>()
                {
                    let (tx, ty) = self.state.ctm.transform_point(x, y);
                    self.path_verbs.push(VERB_LINE);
                    self.path_coords.extend_from_slice(&[tx, ty]);
                    self.cur_pt = (tx, ty);
                }
            }
            b"c" => {
                if self.has_cur_pt
                    && let Some([x1, y1, x2, y2, x3, y3]) = self.last_nums::<6>()
                {
                    let (tx1, ty1) = self.state.ctm.transform_point(x1, y1);
                    let (tx2, ty2) = self.state.ctm.transform_point(x2, y2);
                    let (tx3, ty3) = self.state.ctm.transform_point(x3, y3);
                    self.path_verbs.push(VERB_CUBIC);
                    self.path_coords
                        .extend_from_slice(&[tx1, ty1, tx2, ty2, tx3, ty3]);
                    self.cur_pt = (tx3, ty3);
                }
            }
            b"v" => {
                if self.has_cur_pt
                    && let Some([x2, y2, x3, y3]) = self.last_nums::<4>()
                {
                    let (tx1, ty1) = self.cur_pt;
                    let (tx2, ty2) = self.state.ctm.transform_point(x2, y2);
                    let (tx3, ty3) = self.state.ctm.transform_point(x3, y3);
                    self.path_verbs.push(VERB_CUBIC);
                    self.path_coords
                        .extend_from_slice(&[tx1, ty1, tx2, ty2, tx3, ty3]);
                    self.cur_pt = (tx3, ty3);
                }
            }
            b"y" => {
                if self.has_cur_pt
                    && let Some([x1, y1, x3, y3]) = self.last_nums::<4>()
                {
                    let (tx1, ty1) = self.state.ctm.transform_point(x1, y1);
                    let (tx3, ty3) = self.state.ctm.transform_point(x3, y3);
                    self.path_verbs.push(VERB_CUBIC);
                    self.path_coords
                        .extend_from_slice(&[tx1, ty1, tx3, ty3, tx3, ty3]);
                    self.cur_pt = (tx3, ty3);
                }
            }
            b"h" => {
                if self.has_cur_pt {
                    self.path_verbs.push(VERB_CLOSE);
                    self.cur_pt = self.subpath_start;
                }
            }
            b"re" => {
                if let Some([x, y, w, h]) = self.last_nums::<4>() {
                    let (x0, y0) = self.state.ctm.transform_point(x, y);
                    let (x1, y1) = self.state.ctm.transform_point(x + w, y);
                    let (x2, y2) = self.state.ctm.transform_point(x + w, y + h);
                    let (x3, y3) = self.state.ctm.transform_point(x, y + h);
                    self.path_verbs.extend_from_slice(&[
                        VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE,
                    ]);
                    self.path_coords
                        .extend_from_slice(&[x0, y0, x1, y1, x2, y2, x3, y3]);
                    self.subpath_start = (x0, y0);
                    self.cur_pt = (x0, y0);
                    self.has_cur_pt = true;
                }
            }

            // Clipping & Path painting
            b"W" => self.pending_clip = Some(FillRule::NonZero),
            b"W*" => self.pending_clip = Some(FillRule::EvenOdd),
            b"S" => self.commit_path(out, PaintMode::Stroke, FillRule::NonZero, false)?,
            b"s" => self.commit_path(out, PaintMode::Stroke, FillRule::NonZero, true)?,
            b"f" | b"F" => self.commit_path(out, PaintMode::Fill, FillRule::NonZero, false)?,
            b"f*" => self.commit_path(out, PaintMode::Fill, FillRule::EvenOdd, false)?,
            b"B" => self.commit_path(out, PaintMode::FillStroke, FillRule::NonZero, false)?,
            b"B*" => self.commit_path(out, PaintMode::FillStroke, FillRule::EvenOdd, false)?,
            b"b" => self.commit_path(out, PaintMode::FillStroke, FillRule::NonZero, true)?,
            b"b*" => self.commit_path(out, PaintMode::FillStroke, FillRule::EvenOdd, true)?,
            b"n" => {
                self.apply_pending_clip(out);
                self.path_verbs.clear();
                self.path_coords.clear();
                self.has_cur_pt = false;
            }

            // Text state & positioning
            b"BT" => {
                self.text_matrix = Matrix2D::IDENTITY;
                self.text_line_matrix = Matrix2D::IDENTITY;
                self.text_clip_verbs.clear();
                self.text_clip_coords.clear();
            }
            b"ET" => {
                if !self.text_clip_verbs.is_empty() {
                    if self.oc_hidden_depth == 0 {
                        self.state.clip_id = out.clips.push_clip(
                            self.state.clip_id,
                            &self.text_clip_verbs,
                            &self.text_clip_coords,
                            FillRule::NonZero,
                        );
                    }
                    self.text_clip_verbs.clear();
                    self.text_clip_coords.clear();
                }
            }
            b"Tc" => {
                if let Some(v) = self.last_num() {
                    self.state.char_space = v;
                }
            }
            b"Tw" => {
                if let Some(v) = self.last_num() {
                    self.state.word_space = v;
                }
            }
            b"Tz" => {
                if let Some(v) = self.last_num() {
                    self.state.h_scale = v / 100.0;
                }
            }
            b"TL" => {
                if let Some(v) = self.last_num() {
                    self.state.leading = v;
                }
            }
            b"Tr" => {
                if let Some(v) = self.last_num() {
                    self.state.render_mode = (v as i32).clamp(0, 7) as u8;
                }
            }
            b"Ts" => {
                if let Some(v) = self.last_num() {
                    self.state.text_rise = v;
                }
            }
            b"Tf" => {
                if self.op_len >= 2
                    && let Operand::Name(name_span) = self.operands[self.op_len - 2]
                    && let Operand::Num(size) = self.operands[self.op_len - 1]
                    && let Some(name_bytes) = name_span.as_bytes(content)
                {
                    self.state.font_size = size as f32;
                    if let Some(page_ctx) = ctx {
                        match page_ctx.resources.lookup_font_obj(name_bytes) {
                            Some((PdfObj::Ref(r), _)) => {
                                self.state.font_id = out.intern_font(name_bytes, Some(r));
                                self.active_font_ref = Some(r);
                                self.active_font = Some(self.font_cache.get_or_load_arc(
                                    page_ctx.doc,
                                    r,
                                    page_ctx.arena,
                                ));
                            }
                            Some((font_obj, font_back)) => {
                                let base_font_bytes = font_obj
                                    .as_dict()
                                    .and_then(|d| PdfObj::dict_get_raw(d, font_back, b"BaseFont"))
                                    .and_then(|bf_raw| {
                                        page_ctx
                                            .doc
                                            .resolve_obj(bf_raw, font_back, page_ctx.arena)
                                            .ok()
                                    })
                                    .and_then(|r| r.obj.as_name(r.backing))
                                    .unwrap_or(&[]);
                                self.state.font_id =
                                    out.intern_font_with_base(name_bytes, None, base_font_bytes);
                                self.active_font_ref = None;
                                self.active_font = Some(Arc::new(crate::font::load_font_from_obj(
                                    page_ctx.doc,
                                    font_obj,
                                    font_back,
                                    page_ctx.arena,
                                )));
                            }
                            None => {
                                self.state.font_id = out.intern_font(name_bytes, None);
                                self.active_font_ref = None;
                                self.active_font = None;
                            }
                        }
                    } else {
                        self.state.font_id = out.intern_font(name_bytes, None);
                        self.active_font_ref = None;
                        self.active_font = None;
                    }
                }
            }
            b"Td" => {
                if let Some([tx, ty]) = self.last_nums::<2>() {
                    self.text_line_matrix =
                        Matrix2D::translate(tx, ty).concat(self.text_line_matrix);
                    self.text_matrix = self.text_line_matrix;
                }
            }
            b"TD" => {
                if let Some([tx, ty]) = self.last_nums::<2>() {
                    self.state.leading = -ty;
                    self.text_line_matrix =
                        Matrix2D::translate(tx, ty).concat(self.text_line_matrix);
                    self.text_matrix = self.text_line_matrix;
                }
            }
            b"Tm" => {
                if let Some([a, b, c, d, e, f]) = self.last_nums::<6>() {
                    self.text_matrix = Matrix2D::new(a, b, c, d, e, f);
                    self.text_line_matrix = self.text_matrix;
                }
            }
            b"T*" => {
                let ty = -self.state.leading;
                self.text_line_matrix = Matrix2D::translate(0.0, ty).concat(self.text_line_matrix);
                self.text_matrix = self.text_line_matrix;
            }

            // Text showing
            b"Tj" => {
                if self.op_len >= 1 {
                    let op = self.operands[self.op_len - 1];
                    self.emit_string_op(op, content, ctx, out)?;
                }
            }
            b"TJ" => {
                if self.op_len >= 1
                    && let Operand::Array { start, len } = self.operands[self.op_len - 1]
                {
                    let s = start as usize;
                    let e = s.saturating_add(len as usize).min(self.array_scratch.len());
                    let is_vert = self
                        .active_font
                        .as_deref()
                        .is_some_and(RegisteredFont::is_vertical);
                    let mut ctx_opt = ctx;
                    for idx in s..e {
                        let elem = self.array_scratch[idx];
                        match elem {
                            Operand::Num(adj) => {
                                if is_vert {
                                    let ty = ((-adj as f32) / 1000.0) * self.state.font_size;
                                    self.text_matrix =
                                        Matrix2D::translate(0.0, ty).concat(self.text_matrix);
                                } else {
                                    let tx = ((-adj as f32) / 1000.0)
                                        * self.state.font_size
                                        * self.state.h_scale;
                                    self.text_matrix =
                                        Matrix2D::translate(tx, 0.0).concat(self.text_matrix);
                                }
                            }
                            Operand::LitString(_) | Operand::HexString(_) => {
                                self.emit_string_op(elem, content, ctx_opt.as_deref_mut(), out)?;
                            }
                            _ => {}
                        }
                    }
                }
            }
            b"'" => {
                let ty = -self.state.leading;
                self.text_line_matrix = Matrix2D::translate(0.0, ty).concat(self.text_line_matrix);
                self.text_matrix = self.text_line_matrix;
                if self.op_len >= 1 {
                    let op = self.operands[self.op_len - 1];
                    self.emit_string_op(op, content, ctx, out)?;
                }
            }
            b"\"" => {
                if self.op_len >= 3
                    && let Operand::Num(aw) = self.operands[self.op_len - 3]
                    && let Operand::Num(ac) = self.operands[self.op_len - 2]
                {
                    self.state.word_space = aw as f32;
                    self.state.char_space = ac as f32;
                    let ty = -self.state.leading;
                    self.text_line_matrix =
                        Matrix2D::translate(0.0, ty).concat(self.text_line_matrix);
                    self.text_matrix = self.text_line_matrix;
                    let op = self.operands[self.op_len - 1];
                    self.emit_string_op(op, content, ctx, out)?;
                }
            }

            // Type 3 glyph metrics operators
            b"d0" => {
                if self.in_type3_charproc {
                    self.type3_d0_colored = Some(true);
                    if let Some([wx, wy]) = self.last_nums::<2>() {
                        self.type3_char_advance = Some((wx, wy));
                    }
                }
            }
            b"d1" => {
                if self.in_type3_charproc {
                    self.type3_d0_colored = Some(false);
                    if self.op_len >= 6
                        && let Operand::Num(wx) = self.operands[self.op_len - 6]
                        && let Operand::Num(wy) = self.operands[self.op_len - 5]
                    {
                        self.type3_char_advance = Some((wx as f32, wy as f32));
                    }
                }
            }

            // XObject invocation
            b"Do" => {
                if let Some(page_ctx) = ctx
                    && let Some(name_bytes) = self.last_name(content)
                {
                    self.exec_do(name_bytes, page_ctx, out)?;
                }
            }

            // Marked content and compatibility
            b"BX" => self.bx_depth = self.bx_depth.saturating_add(1),
            b"EX" => self.bx_depth = self.bx_depth.saturating_sub(1),
            b"BMC" => {
                self.mc_stack.push(false);
            }
            b"BDC" => {
                let mut hide = false;
                if self.op_len >= 2
                    && let Operand::Name(tag_sp) = self.operands[self.op_len - 2]
                    && tag_sp.as_bytes(content) == Some(b"OC")
                    && let Some(page_ctx) = ctx
                {
                    match self.operands[self.op_len - 1] {
                        Operand::Name(prop_sp) => {
                            if let Some(prop_name) = prop_sp.as_bytes(content)
                                && let Some((oc_obj, oc_back)) =
                                    page_ctx.resources.lookup_properties_obj(prop_name)
                            {
                                hide = !eval_oc_visible(
                                    page_ctx.doc,
                                    oc_obj,
                                    oc_back,
                                    page_ctx.arena,
                                    page_ctx.ocg_states,
                                    0,
                                );
                            }
                        }
                        Operand::InlineDict(dict_sp) => {
                            if let Some(dict_bytes) = dict_sp.as_bytes(content) {
                                hide = !eval_inline_oc_visible(
                                    page_ctx.doc,
                                    dict_bytes,
                                    page_ctx.arena,
                                    page_ctx.ocg_states,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                self.mc_stack.push(hide);
                if hide {
                    self.oc_hidden_depth = self.oc_hidden_depth.saturating_add(1);
                }
            }
            b"EMC" => {
                if let Some(was_hidden) = self.mc_stack.pop()
                    && was_hidden
                {
                    self.oc_hidden_depth = self.oc_hidden_depth.saturating_sub(1);
                }
            }
            b"MP" | b"DP" => {}
            // Unsupported/unknown operators
            _ => {}
        }

        Ok(())
    }

    fn lookup_cached_cs<'d, 'a>(&mut self, name: &[u8], ctx: &PageCtx<'d, 'a>) -> Option<usize>
    where
        'd: 'a,
    {
        let (cs_entries, _) = ctx.resources.color_spaces?;
        let res_ptr = cs_entries.as_ptr() as usize;
        let ln = name.len().min(32);
        let key = &name[..ln];
        if let Some(pos) = self
            .cs_cache
            .iter()
            .position(|e| e.res_ptr == res_ptr && &e.name[..e.name_len as usize] == key)
        {
            return Some(pos);
        }
        let (cs_obj, cs_back) = ctx.resources.lookup_color_space_obj(name)?;
        let parsed = parse_pdf_colorspace(ctx.doc, cs_obj, cs_back, ctx.arena, 0);
        if self.cs_cache.len() >= MAX_CS_CACHE_ENTRIES {
            return None;
        }
        let mut buf = [0u8; 32];
        buf[..ln].copy_from_slice(key);
        let idx = self.cs_cache.len();
        self.cs_cache.push(CachedCs {
            res_ptr,
            name: buf,
            name_len: ln as u8,
            cs: parsed,
        });
        Some(idx)
    }

    #[inline]
    fn is_type3_uncolored(&self) -> bool {
        self.in_type3_charproc && self.type3_d0_colored == Some(false)
    }

    fn set_device_color<'d, 'a>(
        &mut self,
        is_fill: bool,
        kind: ColorSpaceKind,
        comps: &[f32],
        ctx: Option<&mut PageCtx<'d, 'a>>,
    ) where
        'd: 'a,
    {
        let alpha = if is_fill {
            self.state.fill_alpha
        } else {
            self.state.stroke_alpha
        };
        let default_name: &[u8] = match kind {
            ColorSpaceKind::Gray => b"DefaultGray",
            ColorSpaceKind::Rgb => b"DefaultRGB",
            ColorSpaceKind::Cmyk => b"DefaultCMYK",
            _ => &[],
        };
        let mut out_kind = kind;
        let rgba = if let Some(page_ctx) = ctx
            && !default_name.is_empty()
            && let Some(idx) = self.lookup_cached_cs(default_name, page_ctx)
            && let Some(cs) = self.cs_cache[idx].cs.as_ref()
        {
            match cs.eval_to_rgb(comps) {
                Some([r, g, b]) => {
                    let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgba8(r, g, b, a)
                }
                None => {
                    out_kind = ColorSpaceKind::None;
                    0
                }
            }
        } else {
            match kind {
                ColorSpaceKind::Gray => rgba_from_gray_f32(comps[0], alpha),
                ColorSpaceKind::Rgb => rgba_from_rgb_f32(comps[0], comps[1], comps[2], alpha),
                ColorSpaceKind::Cmyk => {
                    rgba_from_cmyk_f32(comps[0], comps[1], comps[2], comps[3], alpha)
                }
                _ => return,
            }
        };
        if is_fill {
            self.state.fill_cs = out_kind;
            self.state.fill_cs_len = 0;
            self.state.fill_pattern_id = 0;
            self.state.fill_color = rgba;
        } else {
            self.state.stroke_cs = out_kind;
            self.state.stroke_cs_len = 0;
            self.state.stroke_pattern_id = 0;
            self.state.stroke_color = rgba;
        }
    }

    fn apply_cached_ext_gstate(&mut self, gs: CachedExtGState) {
        if let Some(a) = gs.fill_alpha {
            self.state.fill_alpha = a;
            if self.state.fill_cs != ColorSpaceKind::None {
                self.state.fill_color =
                    set_color_alpha(self.state.fill_color, self.state.fill_alpha);
            }
        }
        if let Some(a) = gs.stroke_alpha {
            self.state.stroke_alpha = a;
            if self.state.stroke_cs != ColorSpaceKind::None {
                self.state.stroke_color =
                    set_color_alpha(self.state.stroke_color, self.state.stroke_alpha);
            }
        }
        if let Some(w) = gs.line_width {
            self.state.line_width = w;
        }
        if let Some(c) = gs.line_cap {
            self.state.line_cap = c;
        }
        if let Some(j) = gs.line_join {
            self.state.line_join = j;
        }
        if let Some(m) = gs.miter_limit {
            self.state.miter_limit = m;
        }
        if let Some(bm) = gs.blend_mode {
            self.state.blend_mode = bm;
        }
        if let Some(d) = gs.dash {
            self.state.dash = d;
        }
        if gs.has_smask {
            self.state.smask_id = gs.smask_id;
        }
    }

    fn apply_ext_gstate<'d, 'a>(
        &mut self,
        name: &[u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) where
        'd: 'a,
    {
        let Some((gs_entries, _)) = ctx.resources.ext_gstates else {
            return;
        };
        let res_ptr = gs_entries.as_ptr() as usize;
        let ln = name.len().min(32);
        let key = &name[..ln];
        if let Some(cached) = self
            .gs_cache
            .iter()
            .find(|e| e.res_ptr == res_ptr && &e.name[..e.name_len as usize] == key)
            .copied()
        {
            self.apply_cached_ext_gstate(cached);
            return;
        }

        let Some((gs_obj, gs_back)) = ctx.resources.lookup_ext_gstate_obj(name) else {
            return;
        };
        let Ok(res) = ctx.doc.resolve_obj(gs_obj, gs_back, ctx.arena) else {
            return;
        };
        let Some(entries) = res.obj.as_dict() else {
            return;
        };
        let b = res.backing;

        let mut name_buf = [0u8; 32];
        name_buf[..ln].copy_from_slice(key);
        let mut parsed = CachedExtGState {
            res_ptr,
            name: name_buf,
            name_len: ln as u8,
            fill_alpha: None,
            stroke_alpha: None,
            line_width: None,
            line_cap: None,
            line_join: None,
            miter_limit: None,
            blend_mode: None,
            dash: None,
            has_smask: false,
            smask_id: 0,
        };

        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"ca")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(a) = r.obj.as_f64()
        {
            parsed.fill_alpha = Some((a as f32).clamp(0.0, 1.0));
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"CA")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(a) = r.obj.as_f64()
        {
            parsed.stroke_alpha = Some((a as f32).clamp(0.0, 1.0));
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"LW")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(w) = r.obj.as_f64()
        {
            parsed.line_width = Some((w as f32).max(0.0));
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"LC")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(c) = r.obj.as_int()
        {
            parsed.line_cap = Some(c.clamp(0, 2) as u8);
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"LJ")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(j) = r.obj.as_int()
        {
            parsed.line_join = Some(j.clamp(0, 2) as u8);
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"ML")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(m) = r.obj.as_f64()
        {
            parsed.miter_limit = Some(m as f32);
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"BM")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
        {
            match r.obj {
                PdfObj::Name(sp) => {
                    if let Some(bm_name) = sp.as_bytes(r.backing)
                        && let Some(bm) = BlendMode::from_pdf_name(bm_name)
                    {
                        parsed.blend_mode = Some(bm);
                    }
                }
                PdfObj::Array(arr) => {
                    for &elem in arr {
                        if let Ok(er) = ctx.doc.resolve_obj(elem, r.backing, ctx.arena)
                            && let Some(bm_name) = er.obj.as_name(er.backing)
                            && let Some(bm) = BlendMode::from_pdf_name(bm_name)
                        {
                            parsed.blend_mode = Some(bm);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(v) = PdfObj::dict_get_raw(entries, b, b"D")
            && let Ok(r) = ctx.doc.resolve_obj(v, b, ctx.arena)
            && let Some(arr) = r.obj.as_array()
            && arr.len() >= 2
            && let Ok(pat_r) = ctx.doc.resolve_obj(arr[0], r.backing, ctx.arena)
            && let Ok(ph_r) = ctx.doc.resolve_obj(arr[1], r.backing, ctx.arena)
            && let Some(pat_arr) = pat_r.obj.as_array()
            && let Some(phase) = ph_r.obj.as_f64()
        {
            let offset = self.dash_pool.len();
            if offset < MAX_DASH_POOL_LEN {
                let mut dl = 0usize;
                for &elem in pat_arr.iter().take(MAX_DASH_ELEMS) {
                    if let Ok(er) = ctx.doc.resolve_obj(elem, pat_r.backing, ctx.arena)
                        && let Some(num) = er.obj.as_f64()
                    {
                        self.dash_pool.push((num as f32).max(0.0));
                        dl += 1;
                    }
                }
                parsed.dash = Some(if dl == 0 {
                    DashSpec::default()
                } else {
                    DashSpec {
                        offset: offset as u32,
                        len: dl as u16,
                        phase: phase as f32,
                    }
                });
            }
        }

        let mut smask_cacheable = true;
        if let Some(sm_raw) = PdfObj::dict_get_raw(entries, b, b"SMask")
            && let Ok(sm_res) = ctx.doc.resolve_obj(sm_raw, b, ctx.arena)
        {
            match sm_res.obj {
                PdfObj::Name(sp) if sp.as_bytes(sm_res.backing) == Some(b"None") => {
                    parsed.has_smask = true;
                    parsed.smask_id = 0;
                }
                PdfObj::Dict(sm_dict) => {
                    smask_cacheable = false;
                    parsed.has_smask = true;
                    parsed.smask_id = self.compile_smask(sm_dict, sm_res.backing, ctx, out);
                }
                _ => {}
            }
        }

        if smask_cacheable && self.gs_cache.len() < MAX_GS_CACHE_ENTRIES {
            self.gs_cache.push(parsed);
        }
        self.apply_cached_ext_gstate(parsed);
    }

    fn apply_cs<'d, 'a>(&mut self, is_fill: bool, name: &[u8], ctx: Option<&mut PageCtx<'d, 'a>>)
    where
        'd: 'a,
    {
        let alpha = if is_fill {
            self.state.fill_alpha
        } else {
            self.state.stroke_alpha
        };

        // Always look up `/Resources /ColorSpace` FIRST (fixes `nombre_abreviado.pdf` where
        // `/RGB`, `/G`, `/CMYK` are custom resource names shadowing abbreviations).
        if let Some(page_ctx) = ctx
            && let Some((cs_obj, cs_back)) = page_ctx.resources.lookup_color_space_obj(name)
        {
            if let Ok(resolved) = page_ctx.doc.resolve_obj(cs_obj, cs_back, page_ctx.arena) {
                match resolved.obj {
                    PdfObj::Name(sp) if sp.as_bytes(resolved.backing) == Some(b"Pattern") => {
                        self.set_pattern_cs(is_fill, ColorSpaceKind::None, &[0u8; 0]);
                        return;
                    }
                    PdfObj::Array(arr)
                        if !arr.is_empty()
                            && page_ctx
                                .doc
                                .resolve_obj(arr[0], resolved.backing, page_ctx.arena)
                                .ok()
                                .and_then(|r| r.obj.as_name(r.backing))
                                == Some(b"Pattern") =>
                    {
                        let (base_kind, base_name) = if arr.len() >= 2 {
                            self.classify_pattern_base_cs(arr[1], resolved.backing, page_ctx)
                        } else {
                            (ColorSpaceKind::None, &[][..])
                        };
                        self.set_pattern_cs(is_fill, base_kind, base_name);
                        return;
                    }
                    _ => {}
                }
            }

            let mut buf = [0u8; 32];
            let ln = name.len().min(32);
            buf[..ln].copy_from_slice(&name[..ln]);
            let mut init_color = rgba_from_gray_f32(0.0, alpha);
            let mut kind = ColorSpaceKind::Named;
            if let Some(idx) = self.lookup_cached_cs(name, page_ctx)
                && let Some(cs) = self.cs_cache[idx].cs.as_ref()
            {
                let mut init_comps = [0.0f32; 8];
                let n = initial_cs_comps(cs, &mut init_comps);
                match cs.eval_to_rgb(&init_comps[..n]) {
                    Some([r, g, b]) => {
                        let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        init_color = rgba8(r, g, b, a);
                    }
                    None => {
                        kind = ColorSpaceKind::None;
                        init_color = 0;
                    }
                }
            }
            if is_fill {
                self.state.fill_cs = kind;
                self.state.fill_cs_name = buf;
                self.state.fill_cs_len = ln as u8;
                self.state.fill_pattern_id = 0;
                self.state.fill_color = init_color;
            } else {
                self.state.stroke_cs = kind;
                self.state.stroke_cs_name = buf;
                self.state.stroke_cs_len = ln as u8;
                self.state.stroke_pattern_id = 0;
                self.state.stroke_color = init_color;
            }
            return;
        }

        if name == b"Pattern" {
            self.set_pattern_cs(is_fill, ColorSpaceKind::None, &[]);
            return;
        }

        if let Some(kind) = parse_colorspace_name(name) {
            let color = rgba_from_gray_f32(0.0, alpha);
            if is_fill {
                self.state.fill_cs = kind;
                self.state.fill_cs_len = 0;
                self.state.fill_pattern_id = 0;
                self.state.fill_color = color;
            } else {
                self.state.stroke_cs = kind;
                self.state.stroke_cs_len = 0;
                self.state.stroke_pattern_id = 0;
                self.state.stroke_color = color;
            }
            return;
        }

        let mut buf = [0u8; 32];
        let ln = name.len().min(32);
        buf[..ln].copy_from_slice(&name[..ln]);
        let init_color = rgba_from_gray_f32(0.0, alpha);
        if is_fill {
            self.state.fill_cs = ColorSpaceKind::Named;
            self.state.fill_cs_name = buf;
            self.state.fill_cs_len = ln as u8;
            self.state.fill_pattern_id = 0;
            self.state.fill_color = init_color;
        } else {
            self.state.stroke_cs = ColorSpaceKind::Named;
            self.state.stroke_cs_name = buf;
            self.state.stroke_cs_len = ln as u8;
            self.state.stroke_pattern_id = 0;
            self.state.stroke_color = init_color;
        }
    }

    fn set_pattern_cs(&mut self, is_fill: bool, base_kind: ColorSpaceKind, base_name: &[u8]) {
        let mut buf = [0u8; 32];
        let ln = base_name.len().min(32);
        buf[..ln].copy_from_slice(&base_name[..ln]);
        if is_fill {
            self.state.fill_cs = ColorSpaceKind::Pattern;
            self.state.fill_pattern_base_cs = base_kind;
            self.state.fill_pattern_base_name = buf;
            self.state.fill_pattern_base_len = ln as u8;
        } else {
            self.state.stroke_cs = ColorSpaceKind::Pattern;
            self.state.stroke_pattern_base_cs = base_kind;
            self.state.stroke_pattern_base_name = buf;
            self.state.stroke_pattern_base_len = ln as u8;
        }
    }

    fn classify_pattern_base_cs<'d, 'a>(
        &self,
        obj: PdfObj<'a>,
        backing: &'a [u8],
        ctx: &PageCtx<'d, 'a>,
    ) -> (ColorSpaceKind, &'a [u8])
    where
        'd: 'a,
    {
        if let Ok(r) = ctx.doc.resolve_obj(obj, backing, ctx.arena)
            && let PdfObj::Name(sp) = r.obj
            && let Some(nm) = sp.as_bytes(r.backing)
        {
            if let Some(k) = parse_colorspace_name(nm) {
                return (k, &[]);
            }
            return (ColorSpaceKind::Named, nm);
        }
        (ColorSpaceKind::Rgb, &[])
    }

    fn apply_sc<'d, 'a>(
        &mut self,
        is_fill: bool,
        content: &[u8],
        ctx: Option<&mut PageCtx<'d, 'a>>,
        out: &mut DisplayList,
    ) where
        'd: 'a,
    {
        let mut nums = [0.0f32; 8];
        let mut count = 0usize;
        let mut pat_name: Option<&[u8]> = None;
        for &op in &self.operands[..self.op_len] {
            match op {
                Operand::Num(v) if count < 8 => {
                    nums[count] = v as f32;
                    count += 1;
                }
                Operand::Name(sp) => {
                    pat_name = sp.as_bytes(content);
                }
                _ => {}
            }
        }

        let (cs_kind, alpha, cs_name_buf, cs_name_len) = if is_fill {
            (
                self.state.fill_cs,
                self.state.fill_alpha,
                self.state.fill_cs_name,
                self.state.fill_cs_len as usize,
            )
        } else {
            (
                self.state.stroke_cs,
                self.state.stroke_alpha,
                self.state.stroke_cs_name,
                self.state.stroke_cs_len as usize,
            )
        };

        if cs_kind == ColorSpaceKind::Pattern {
            if count > 0 {
                let (base_kind, base_name_buf, base_name_len) = if is_fill {
                    (
                        self.state.fill_pattern_base_cs,
                        self.state.fill_pattern_base_name,
                        self.state.fill_pattern_base_len as usize,
                    )
                } else {
                    (
                        self.state.stroke_pattern_base_cs,
                        self.state.stroke_pattern_base_name,
                        self.state.stroke_pattern_base_len as usize,
                    )
                };
                if base_kind == ColorSpaceKind::Named
                    && base_name_len > 0
                    && let Some(page_ctx) = ctx.as_ref()
                    && let Some(idx) =
                        self.lookup_cached_cs(&base_name_buf[..base_name_len], page_ctx)
                    && let Some(cs) = self.cs_cache[idx].cs.as_ref()
                {
                    let rgba = match cs.eval_to_rgb(&nums[..count]) {
                        Some([r, g, b]) => {
                            let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            rgba8(r, g, b, a)
                        }
                        None => 0,
                    };
                    if is_fill {
                        self.state.fill_color = rgba;
                    } else {
                        self.state.stroke_color = rgba;
                    }
                } else {
                    let rgba = match count {
                        1 => rgba_from_gray_f32(nums[0], alpha),
                        3 => rgba_from_rgb_f32(nums[0], nums[1], nums[2], alpha),
                        4 => rgba_from_cmyk_f32(nums[0], nums[1], nums[2], nums[3], alpha),
                        _ => self.state.fill_color,
                    };
                    if is_fill {
                        self.state.fill_color = rgba;
                    } else {
                        self.state.stroke_color = rgba;
                    }
                }
            }
            if let (Some(pname), Some(page_ctx)) = (pat_name, ctx) {
                let pat_id = self.compile_pattern(pname, page_ctx, out);
                if is_fill {
                    self.state.fill_pattern_id = pat_id;
                } else {
                    self.state.stroke_pattern_id = pat_id;
                }
            }
            return;
        }

        if count == 0 {
            return;
        }

        if cs_kind == ColorSpaceKind::None {
            if is_fill {
                self.state.fill_color = 0;
            } else {
                self.state.stroke_color = 0;
            }
            return;
        }

        if cs_kind == ColorSpaceKind::Named
            && cs_name_len > 0
            && let Some(page_ctx) = ctx
            && let Some(idx) = self.lookup_cached_cs(&cs_name_buf[..cs_name_len], page_ctx)
            && let Some(cs) = self.cs_cache[idx].cs.as_ref()
        {
            let rgba = match cs.eval_to_rgb(&nums[..count]) {
                Some([r, g, b]) => {
                    let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgba8(r, g, b, a)
                }
                None => 0,
            };
            if is_fill {
                self.state.fill_color = rgba;
                self.state.fill_pattern_id = 0;
            } else {
                self.state.stroke_color = rgba;
                self.state.stroke_pattern_id = 0;
            }
            return;
        }

        let rgba = match count {
            1 => rgba_from_gray_f32(nums[0], alpha),
            3 => rgba_from_rgb_f32(nums[0], nums[1], nums[2], alpha),
            4 => rgba_from_cmyk_f32(nums[0], nums[1], nums[2], nums[3], alpha),
            _ => match cs_kind {
                ColorSpaceKind::Gray => rgba_from_gray_f32(nums[0], alpha),
                _ => return,
            },
        };

        if is_fill {
            self.state.fill_color = rgba;
            self.state.fill_pattern_id = 0;
        } else {
            self.state.stroke_color = rgba;
            self.state.stroke_pattern_id = 0;
        }
    }

    fn exec_sh<'d, 'a>(
        &mut self,
        name: &[u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        if self.oc_hidden_depth > 0 {
            return Ok(());
        }
        let Some((sh_obj, sh_back)) = ctx.resources.lookup_shading_obj(name) else {
            return Ok(());
        };
        let res = ctx.doc.resolve_obj(sh_obj, sh_back, ctx.arena)?;
        let (dict, maybe_stm) = match res.obj {
            PdfObj::Dict(d) => (d, None),
            PdfObj::Stream(s) => (s.dict, Some(s)),
            _ => return Ok(()),
        };
        let alpha = (self.state.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let Some((mut draw, lut, func_entry)) = parse_shading_draw(
            dict,
            maybe_stm,
            res.backing,
            self.state.ctm,
            self.state.clip_id,
            self.state.blend_mode,
            alpha,
            self.state.smask_id,
            false,
            ctx,
            &mut out.meshes,
        ) else {
            return Ok(());
        };
        if let Some(fe) = func_entry
            && let ShadingKind::FunctionBased {
                ref mut func_idx, ..
            } = draw.kind
        {
            let Ok(idx) = u32::try_from(out.shading_funcs.len()) else {
                return Ok(());
            };
            out.shading_funcs.push(fe);
            *func_idx = idx;
        }
        if let Some(idx) = out.shadings.push(draw, lut) {
            out.push_batch(DrawKind::Shading, idx, 1);
        }
        Ok(())
    }

    #[inline]
    fn apply_pending_clip(&mut self, out: &mut DisplayList) {
        if let Some(rule) = self.pending_clip.take()
            && !self.path_verbs.is_empty()
        {
            self.state.clip_id = out.clips.push_clip(
                self.state.clip_id,
                &self.path_verbs,
                &self.path_coords,
                rule,
            );
        }
    }

    fn commit_path(
        &mut self,
        out: &mut DisplayList,
        paint_mode: PaintMode,
        fill_rule: FillRule,
        close_first: bool,
    ) -> Result<(), PdfError> {
        if close_first && self.has_cur_pt {
            self.path_verbs.push(VERB_CLOSE);
            self.cur_pt = self.subpath_start;
        }

        if !self.path_verbs.is_empty() && self.oc_hidden_depth == 0 {
            if out.paths.verbs.len().saturating_add(self.path_verbs.len()) > MAX_PAGE_VERBS {
                return Err(PdfError::OutputLimitExceeded);
            }
            let path_idx = u32::try_from(out.paths.styles.len())
                .map_err(|_| PdfError::InvalidContentStream)?;
            let verb_start =
                u32::try_from(out.paths.verbs.len()).map_err(|_| PdfError::InvalidContentStream)?;
            let verb_count =
                u32::try_from(self.path_verbs.len()).map_err(|_| PdfError::InvalidContentStream)?;
            let coord_start = u32::try_from(out.paths.coords.len())
                .map_err(|_| PdfError::InvalidContentStream)?;

            let ctm_scale = self.state.ctm.scale_factor();
            let scaled_lw = self.state.line_width * ctm_scale;
            let scaled_dash = if self.state.dash.len > 0 {
                let s = self.state.dash.offset as usize;
                let e = s
                    .saturating_add(self.state.dash.len as usize)
                    .min(self.dash_pool.len());
                self.dash_scale_buf.clear();
                self.dash_scale_buf
                    .extend(self.dash_pool[s..e].iter().map(|&v| v * ctm_scale));
                out.paths
                    .push_dash(&self.dash_scale_buf, self.state.dash.phase * ctm_scale)
            } else {
                DashSpec::default()
            };

            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let (pairs, _) = self.path_coords.as_chunks::<2>();
            for &[px, py] in pairs {
                if px.is_finite() && py.is_finite() {
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                }
            }
            let bbox = if min_x <= max_x {
                [min_x, min_y, max_x, max_y]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };

            out.paths.verbs.extend_from_slice(&self.path_verbs);
            out.paths.coords.extend_from_slice(&self.path_coords);
            out.paths.push_style_full(
                PathStyle {
                    verb_start,
                    verb_count,
                    coord_start,
                    fill_color: self.state.fill_color,
                    stroke_color: self.state.stroke_color,
                    line_width: scaled_lw,
                    miter_limit: self.state.miter_limit,
                    line_cap: self.state.line_cap,
                    line_join: self.state.line_join,
                    paint_mode,
                    fill_rule,
                    clip_id: self.state.clip_id,
                },
                self.state.blend_mode,
                scaled_dash,
                bbox,
                self.state.fill_pattern_id,
                self.state.stroke_pattern_id,
                self.state.smask_id,
            );
            out.push_batch(DrawKind::Path, path_idx, 1);
        }

        self.apply_pending_clip(out);
        self.path_verbs.clear();
        self.path_coords.clear();
        self.has_cur_pt = false;
        Ok(())
    }

    fn emit_string_op<'d, 'a>(
        &mut self,
        op: Operand,
        content: &[u8],
        ctx: Option<&mut PageCtx<'d, 'a>>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        match op {
            Operand::LitString(sp) => {
                let raw = sp.as_bytes(content).ok_or(PdfError::InvalidContentStream)?;
                decode_lit_string(raw, &mut self.text_scratch);
            }
            Operand::HexString(sp) => {
                let raw = sp.as_bytes(content).ok_or(PdfError::InvalidContentStream)?;
                decode_hex_string(raw, &mut self.text_scratch);
            }
            _ => return Ok(()),
        }

        if self.text_scratch.is_empty() {
            return Ok(());
        }

        // Type 3 font: execute `/CharProcs` stream for each character code.
        if let (Some(font_arc), Some(font_ref), Some(page_ctx)) =
            (self.active_font.clone(), self.active_font_ref, ctx)
            && font_arc.is_type3()
        {
            let bytes = core::mem::take(&mut self.text_scratch);
            let res = self.emit_type3_string(&bytes, &font_arc, font_ref, page_ctx, out);
            self.text_scratch = bytes;
            return res;
        }

        let font_base = Matrix2D::new(
            self.state.font_size * self.state.h_scale,
            0.0,
            0.0,
            self.state.font_size,
            0.0,
            self.state.text_rise,
        );

        if let Some(font_arc) = self.active_font.clone() {
            let mut decoded = core::mem::take(&mut self.decoded_glyphs);
            font_arc.decode_string(&self.text_scratch, &mut decoded);
            let start =
                u32::try_from(out.glyphs.len()).map_err(|_| PdfError::InvalidContentStream)?;
            let mut emitted = 0u32;
            let render_mode = self.state.render_mode;
            let emit_visible = self.oc_hidden_depth == 0 && render_mode != 3 && render_mode != 7;
            let want_clip = self.oc_hidden_depth == 0 && render_mode >= 4;
            let ctm_scale = self.state.ctm.scale_factor();
            let scaled_lw = self.state.line_width * ctm_scale;
            let glyph_dash = if emit_visible && self.state.dash.len > 0 {
                let s = self.state.dash.offset as usize;
                let e = s
                    .saturating_add(self.state.dash.len as usize)
                    .min(self.dash_pool.len());
                self.dash_scale_buf.clear();
                self.dash_scale_buf
                    .extend(self.dash_pool[s..e].iter().map(|&v| v * ctm_scale));
                out.glyphs
                    .push_dash(&self.dash_scale_buf, self.state.dash.phase * ctm_scale)
            } else {
                DashSpec::default()
            };
            let glyph_flags =
                if render_mode == 1 || render_mode == 2 || render_mode == 5 || render_mode == 6 {
                    GLYPH_FLAG_RAW_GID | GLYPH_FLAG_DIRECT_VECTOR
                } else {
                    GLYPH_FLAG_RAW_GID
                };

            let upem = font_arc.units_per_em().max(1.0);
            let inv_upem = 1.0 / upem;

            for g in &decoded {
                let trm = if g.is_vertical {
                    let ox = (g.origin_x_1000 / 1000.0) * self.state.font_size;
                    let oy = (g.origin_y_1000 / 1000.0) * self.state.font_size;
                    font_base
                        .concat(Matrix2D::translate(-ox, -oy))
                        .concat(self.text_matrix)
                        .concat(self.state.ctm)
                } else {
                    font_base.concat(self.text_matrix).concat(self.state.ctm)
                };

                if emit_visible {
                    let scale = trm.scale_factor();
                    out.glyphs.push_full(
                        trm.e,
                        trm.f,
                        g.gid,
                        g.char_code,
                        self.state.font_id,
                        self.state.fill_color,
                        scale,
                        self.state.clip_id,
                        trm.to_array(),
                        render_mode,
                        self.state.stroke_color,
                        scaled_lw,
                        glyph_dash,
                        self.state.blend_mode,
                        self.state.smask_id,
                        self.state.fill_pattern_id,
                        self.state.stroke_pattern_id,
                        glyph_flags,
                    );
                    emitted += 1;
                }

                if want_clip {
                    self.glyph_outline.segs.clear();
                    if font_arc.glyph_outline_by_gid(g.gid, &mut self.glyph_outline) {
                        append_outline_to_path(
                            &self.glyph_outline.segs,
                            inv_upem,
                            trm,
                            &mut self.text_clip_verbs,
                            &mut self.text_clip_coords,
                        );
                    }
                }

                // Always advance text_matrix even when hidden or Tr == 3/7.
                let word_gap = if g.char_code == 0x20 {
                    self.state.word_space
                } else {
                    0.0
                };
                if g.is_vertical {
                    let ty = (g.advance_y_1000 / 1000.0) * self.state.font_size
                        + self.state.char_space
                        + word_gap;
                    self.text_matrix = Matrix2D::translate(0.0, ty).concat(self.text_matrix);
                } else {
                    let tx = ((g.advance_x_1000 / 1000.0) * self.state.font_size
                        + self.state.char_space
                        + word_gap)
                        * self.state.h_scale;
                    self.text_matrix = Matrix2D::translate(tx, 0.0).concat(self.text_matrix);
                }
            }
            self.decoded_glyphs = decoded;
            if emitted > 0 {
                out.push_batch(DrawKind::GlyphRun, start, emitted);
            }
            return Ok(());
        }

        // Fallback when no resolved RegisteredFont is active (e.g. standalone content stream tests).
        let start = u32::try_from(out.glyphs.len()).map_err(|_| PdfError::InvalidContentStream)?;
        let render_mode = self.state.render_mode;
        let emit_visible = self.oc_hidden_depth == 0 && render_mode != 3 && render_mode != 7;
        let mut emitted = 0u32;

        for idx in 0..self.text_scratch.len() {
            let ch = self.text_scratch[idx];
            if emit_visible {
                let trm = font_base.concat(self.text_matrix).concat(self.state.ctm);
                let (gx, gy) = (trm.e, trm.f);
                let scale = trm.scale_factor();
                out.glyphs.push_full(
                    gx,
                    gy,
                    u32::from(ch),
                    u32::from(ch),
                    self.state.font_id,
                    self.state.fill_color,
                    scale,
                    self.state.clip_id,
                    trm.to_array(),
                    render_mode,
                    self.state.stroke_color,
                    self.state.line_width * self.state.ctm.scale_factor(),
                    DashSpec::default(),
                    self.state.blend_mode,
                    self.state.smask_id,
                    self.state.fill_pattern_id,
                    self.state.stroke_pattern_id,
                    0,
                );
                emitted += 1;
            }

            let word_gap = if ch == b' ' {
                self.state.word_space
            } else {
                0.0
            };
            let tx = (0.5 * self.state.font_size + self.state.char_space + word_gap)
                * self.state.h_scale;
            self.text_matrix = Matrix2D::translate(tx, 0.0).concat(self.text_matrix);
        }

        if emitted > 0 {
            out.push_batch(DrawKind::GlyphRun, start, emitted);
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_do<'d, 'a>(
        &mut self,
        name: &[u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        let Some((raw_obj, raw_backing)) = ctx.resources.lookup_xobject_obj(name) else {
            return Ok(());
        };
        let obj_num = raw_obj.as_ref().map_or(0, |r| r.num);

        // Fast path: cached Form XObject with no resources, no transparency group, and no /OC.
        if obj_num != 0
            && let Some(cache_idx) = self.form_cache.iter().position(|f| f.obj_num == obj_num)
            && (!self.form_cache[cache_idx].has_resources
                || self.form_cache[cache_idx].empty_resources)
            && !self.form_cache[cache_idx].has_group
            && !self.form_cache[cache_idx].has_oc
        {
            return self.exec_cached_form(cache_idx, obj_num, None, ctx, out);
        }

        let resolved = ctx.doc.resolve_obj(raw_obj, raw_backing, ctx.arena)?;
        let stm = match resolved.obj {
            PdfObj::Null => return Ok(()),
            PdfObj::Stream(s) => s,
            _ => return Err(PdfError::InvalidContentStream),
        };
        let stm_backing = resolved.backing;

        // Check /OC visibility on XObject (Image or Form).
        let has_oc = PdfObj::dict_get_raw(stm.dict, stm_backing, b"OC").is_some();
        if let Some(oc_raw) = PdfObj::dict_get_raw(stm.dict, stm_backing, b"OC")
            && !eval_oc_visible(ctx.doc, oc_raw, stm_backing, ctx.arena, ctx.ocg_states, 0)
        {
            return Ok(());
        }

        let subtype_raw = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Subtype")
            .ok_or(PdfError::InvalidContentStream)?;
        let subtype_res = ctx.doc.resolve_obj(subtype_raw, stm_backing, ctx.arena)?;
        let subtype = subtype_res
            .obj
            .as_name(subtype_res.backing)
            .ok_or(PdfError::InvalidContentStream)?;

        match subtype {
            b"Image" => {
                if self.oc_hidden_depth > 0 {
                    return Ok(());
                }
                let width = read_required_u32(ctx.doc, stm.dict, stm_backing, b"Width", ctx.arena)?;
                let height =
                    read_required_u32(ctx.doc, stm.dict, stm_backing, b"Height", ctx.arena)?;
                let bits_per_component =
                    match PdfObj::dict_get_raw(stm.dict, stm_backing, b"BitsPerComponent") {
                        Some(bpc_raw) => {
                            let r = ctx.doc.resolve_obj(bpc_raw, stm_backing, ctx.arena)?;
                            r.obj
                                .as_int()
                                .and_then(|v| u8::try_from(v).ok())
                                .unwrap_or(8)
                        }
                        None => 8,
                    };
                let color_space = match PdfObj::dict_get_raw(stm.dict, stm_backing, b"ColorSpace") {
                    Some(cs_raw) => {
                        let r = ctx.doc.resolve_obj(cs_raw, stm_backing, ctx.arena)?;
                        classify_image_colorspace(ctx.doc, r.obj, r.backing, ctx.arena)?
                    }
                    None => ImageColorSpace::Unknown,
                };

                let image_mask = PdfObj::dict_get_raw(stm.dict, stm_backing, b"ImageMask")
                    .and_then(|o| ctx.doc.resolve_obj(o, stm_backing, ctx.arena).ok())
                    .and_then(|r| r.obj.as_bool())
                    .unwrap_or(false);
                let decode_invert = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Decode")
                    .and_then(|o| ctx.doc.resolve_obj(o, stm_backing, ctx.arena).ok())
                    .and_then(|r| {
                        let arr = r.obj.as_array()?;
                        if arr.len() < 2 {
                            return None;
                        }
                        let d0 = ctx
                            .doc
                            .resolve_obj(arr[0], r.backing, ctx.arena)
                            .ok()?
                            .obj
                            .as_f64()?;
                        let d1 = ctx
                            .doc
                            .resolve_obj(arr[1], r.backing, ctx.arena)
                            .ok()?
                            .obj
                            .as_f64()?;
                        Some(d0 > d1)
                    })
                    .unwrap_or(false);

                let dst_rect = self.state.ctm.transform_unit_square_bbox();
                let src_ref = StreamSpan {
                    obj_num,
                    span: stm.data,
                    width,
                    height,
                    bits_per_component,
                    color_space,
                };
                let idx =
                    u32::try_from(out.images.len()).map_err(|_| PdfError::InvalidContentStream)?;
                out.images.push_ex_masked(
                    dst_rect,
                    src_ref,
                    self.state.ctm.to_array(),
                    self.state.clip_id,
                    self.state.blend_mode,
                    image_mask,
                    self.state.fill_color,
                    decode_invert,
                    self.state.smask_id,
                );
                out.push_batch(DrawKind::Image, idx, 1);
            }
            b"Form" => {
                if self.oc_hidden_depth > 0 {
                    return Ok(());
                }
                let group_params = parse_form_group(stm.dict, stm_backing, ctx);
                let has_group = group_params.is_some();

                if !has_group
                    && obj_num != 0
                    && let Some(cache_idx) =
                        self.form_cache.iter().position(|f| f.obj_num == obj_num)
                {
                    let res_pair = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Resources")
                        .map(|r| (r, stm_backing));
                    return self.exec_cached_form(cache_idx, obj_num, res_pair, ctx, out);
                }

                let matrix =
                    if let Some(mat_raw) = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Matrix") {
                        let mat_res = ctx.doc.resolve_obj(mat_raw, stm_backing, ctx.arena)?;
                        if let Some(arr) = mat_res.obj.as_array()
                            && arr.len() == 6
                        {
                            let mut m = [0.0f32; 6];
                            for (dst, &elem) in m.iter_mut().zip(arr.iter()) {
                                let er = ctx.doc.resolve_obj(elem, mat_res.backing, ctx.arena)?;
                                let val = er.obj.as_f64().ok_or(PdfError::InvalidContentStream)?;
                                let f = val as f32;
                                if !f.is_finite() {
                                    return Err(PdfError::InvalidContentStream);
                                }
                                *dst = f;
                            }
                            Some(Matrix2D::from_array(m))
                        } else if matches!(mat_res.obj, PdfObj::Null) {
                            None
                        } else {
                            return Err(PdfError::InvalidContentStream);
                        }
                    } else {
                        None
                    };

                let bbox = PdfObj::dict_get_raw(stm.dict, stm_backing, b"BBox").and_then(|bb| {
                    let vals = read_f32_vec(ctx.doc, bb, stm_backing, ctx.arena).ok()?;
                    if vals.len() == 4 {
                        Some([vals[0], vals[1], vals[2], vals[3]])
                    } else {
                        None
                    }
                });

                let res_raw = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Resources");
                let has_resources = res_raw.is_some();
                let empty_resources = match res_raw {
                    None => true,
                    Some(rr) => ctx
                        .doc
                        .resolve_obj(rr, stm_backing, ctx.arena)
                        .ok()
                        .is_some_and(|r| match r.obj {
                            PdfObj::Null => true,
                            PdfObj::Dict(d) => d.is_empty(),
                            _ => false,
                        }),
                };

                let form_bytes =
                    ctx.doc
                        .decode_stream(stm, stm_backing, ctx.arena, MAX_PAGE_CONTENT_BYTES)?;

                if !has_group
                    && !has_oc
                    && obj_num != 0
                    && self.form_cache.len() < MAX_FORM_CACHE_ENTRIES
                    && self.form_cache_bytes.saturating_add(form_bytes.len())
                        <= MAX_FORM_CACHE_BYTES
                {
                    let cache_idx = self.form_cache.len();
                    self.form_cache_bytes += form_bytes.len();
                    self.form_cache.push(CachedForm {
                        obj_num,
                        matrix,
                        bbox,
                        has_resources,
                        empty_resources,
                        has_group,
                        has_oc,
                        decoded: form_bytes,
                    });
                    let res_pair = res_raw.map(|r| (r, stm_backing));
                    return self.exec_cached_form(cache_idx, obj_num, res_pair, ctx, out);
                }

                let res_pair = res_raw.map(|r| (r, stm_backing));
                self.run_form_body_ex(
                    obj_num,
                    matrix,
                    bbox,
                    &form_bytes,
                    res_pair,
                    group_params,
                    ctx,
                    out,
                )?;
            }
            _ => {}
        }

        Ok(())
    }

    fn exec_cached_form<'d, 'a>(
        &mut self,
        cache_idx: usize,
        obj_num: u32,
        res_pair: Option<(PdfObj<'a>, &'a [u8])>,
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        if self.oc_hidden_depth > 0 {
            return Ok(());
        }
        let matrix = self.form_cache[cache_idx].matrix;
        let bbox = self.form_cache[cache_idx].bbox;
        let form_bytes = core::mem::take(&mut self.form_cache[cache_idx].decoded);
        let res =
            self.run_form_body_ex(obj_num, matrix, bbox, &form_bytes, res_pair, None, ctx, out);
        self.form_cache[cache_idx].decoded = form_bytes;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_form_body_ex<'d, 'a>(
        &mut self,
        obj_num: u32,
        matrix: Option<Matrix2D>,
        bbox: Option<[f32; 4]>,
        form_bytes: &[u8],
        res_pair: Option<(PdfObj<'a>, &'a [u8])>,
        group_params: Option<(bool, bool, bool)>,
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        if ctx.form_depth >= MAX_FORM_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }
        if ctx.form_invocations >= MAX_FORM_INVOCATIONS {
            return Err(PdfError::RecursionLimitExceeded);
        }
        if obj_num != 0 && ctx.form_stack[..ctx.form_depth].contains(&obj_num) {
            return Err(PdfError::RecursionLimitExceeded);
        }
        ctx.form_invocations += 1;

        let saved_state = self.state;
        let saved_gstack_len = self.gstack.len();
        let saved_gstack_floor = self.gstack_floor;
        self.gstack_floor = self.gstack.len();

        let saved_resources = ctx.resources;
        let saved_path_verbs = core::mem::take(&mut self.path_verbs);
        let saved_path_coords = core::mem::take(&mut self.path_coords);
        let saved_cur_pt = self.cur_pt;
        let saved_subpath_start = self.subpath_start;
        let saved_has_cur_pt = self.has_cur_pt;
        let saved_pending_clip = self.pending_clip.take();
        let saved_mc_len = self.mc_stack.len();
        let saved_oc_hidden = self.oc_hidden_depth;

        self.has_cur_pt = false;
        ctx.form_stack[ctx.form_depth] = obj_num;
        ctx.form_depth += 1;

        let mut emitted_group = false;
        let res = (|| -> Result<(), PdfError> {
            let group_bbox = if let Some(form_m) = matrix {
                let m = form_m.concat(self.state.ctm);
                self.state.ctm = m;
                bbox.map(|vals| {
                    let (x0, y0) = m.transform_point(vals[0], vals[1]);
                    let (x1, y1) = m.transform_point(vals[2], vals[1]);
                    let (x2, y2) = m.transform_point(vals[2], vals[3]);
                    let (x3, y3) = m.transform_point(vals[0], vals[3]);
                    [
                        x0.min(x1).min(x2).min(x3),
                        y0.min(y1).min(y2).min(y3),
                        x0.max(x1).max(x2).max(x3),
                        y0.max(y1).max(y2).max(y3),
                    ]
                })
            } else {
                bbox.map(|vals| {
                    let m = self.state.ctm;
                    let (x0, y0) = m.transform_point(vals[0], vals[1]);
                    let (x1, y1) = m.transform_point(vals[2], vals[1]);
                    let (x2, y2) = m.transform_point(vals[2], vals[3]);
                    let (x3, y3) = m.transform_point(vals[0], vals[3]);
                    [
                        x0.min(x1).min(x2).min(x3),
                        y0.min(y1).min(y2).min(y3),
                        x0.max(x1).max(x2).max(x3),
                        y0.max(y1).max(y2).max(y3),
                    ]
                })
            };

            if let Some(vals) = bbox {
                let (x0, y0) = self.state.ctm.transform_point(vals[0], vals[1]);
                let (x1, y1) = self.state.ctm.transform_point(vals[2], vals[1]);
                let (x2, y2) = self.state.ctm.transform_point(vals[2], vals[3]);
                let (x3, y3) = self.state.ctm.transform_point(vals[0], vals[3]);
                let min_x = x0.min(x1).min(x2).min(x3);
                let min_y = y0.min(y1).min(y2).min(y3);
                let max_x = x0.max(x1).max(x2).max(x3);
                let max_y = y0.max(y1).max(y2).max(y3);
                let covers_media = self.state.clip_id == 0
                    && min_x <= out.media_box[0] + 1e-4
                    && min_y <= out.media_box[1] + 1e-4
                    && max_x >= out.media_box[2] - 1e-4
                    && max_y >= out.media_box[3] - 1e-4;
                if !covers_media {
                    let ctm = self.state.ctm;
                    let axis_aligned = (ctm.b.abs() <= 1e-6 && ctm.c.abs() <= 1e-6)
                        || (ctm.a.abs() <= 1e-6 && ctm.d.abs() <= 1e-6);
                    if axis_aligned {
                        self.state.clip_id = out
                            .clips
                            .push_rect_clip(self.state.clip_id, [min_x, min_y, max_x, max_y]);
                    } else {
                        let verbs = [VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE];
                        let coords = [x0, y0, x1, y1, x2, y2, x3, y3];
                        self.state.clip_id = out.clips.push_clip(
                            self.state.clip_id,
                            &verbs,
                            &coords,
                            FillRule::NonZero,
                        );
                    }
                }
            }

            if let Some((isolated, knockout, is_cmyk)) = group_params
                && let Ok(group_idx) = u32::try_from(out.groups.len())
            {
                let alpha = (saved_state.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                out.groups.push(GroupSpec {
                    isolated,
                    knockout,
                    is_cmyk,
                    alpha,
                    blend_mode: saved_state.blend_mode,
                    clip_id: self.state.clip_id,
                    smask_id: saved_state.smask_id,
                    bbox: group_bbox,
                });
                out.push_batch(DrawKind::BeginGroup, group_idx, 1);
                emitted_group = true;
                // Inside transparency group: reset group-applied attributes (ISO 32000-1 §11.4.7).
                self.state.fill_alpha = 1.0;
                self.state.stroke_alpha = 1.0;
                if self.state.fill_cs != ColorSpaceKind::None {
                    self.state.fill_color = set_color_alpha(self.state.fill_color, 1.0);
                }
                if self.state.stroke_cs != ColorSpaceKind::None {
                    self.state.stroke_color = set_color_alpha(self.state.stroke_color, 1.0);
                }
                self.state.blend_mode = BlendMode::Normal;
                self.state.smask_id = 0;
            }

            if let Some((res_raw, res_backing)) = res_pair {
                let resolved_res = ctx.doc.resolve_obj(res_raw, res_backing, ctx.arena)?;
                if !matches!(resolved_res.obj, PdfObj::Null) {
                    ctx.resources = PageResources::from_dict(
                        ctx.doc,
                        resolved_res.obj,
                        resolved_res.backing,
                        ctx.arena,
                    )?;
                }
            }

            self.clear_operands();
            self.execute_stream(form_bytes, Some(ctx), out)
        })();

        if emitted_group {
            out.push_batch(DrawKind::EndGroup, 0, 1);
        }

        ctx.form_depth -= 1;
        ctx.resources = saved_resources;
        self.gstack.truncate(saved_gstack_len);
        self.gstack_floor = saved_gstack_floor;
        self.state = saved_state;
        self.path_verbs = saved_path_verbs;
        self.path_coords = saved_path_coords;
        self.cur_pt = saved_cur_pt;
        self.subpath_start = saved_subpath_start;
        self.has_cur_pt = saved_has_cur_pt;
        self.pending_clip = saved_pending_clip;
        self.mc_stack.truncate(saved_mc_len);
        self.oc_hidden_depth = saved_oc_hidden;

        res
    }

    fn compile_smask<'d, 'a>(
        &mut self,
        sm_dict: &[DictEntry<'a>],
        sm_backing: &'a [u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> u32
    where
        'd: 'a,
    {
        if out.soft_masks.len() >= MAX_SOFT_MASKS_PER_PAGE || ctx.form_depth >= MAX_FORM_DEPTH {
            return 0;
        }
        let luminosity = PdfObj::dict_get_raw(sm_dict, sm_backing, b"S")
            .and_then(|o| ctx.doc.resolve_obj(o, sm_backing, ctx.arena).ok())
            .and_then(|r| r.obj.as_name(r.backing))
            .is_none_or(|s| s == b"Luminosity");

        let Some(g_raw) = PdfObj::dict_get_raw(sm_dict, sm_backing, b"G") else {
            return 0;
        };
        let g_ref = g_raw.as_ref();
        let (g_obj_num, g_gen) = g_ref.map_or((0, 0), |r| (r.num, r.generation));
        if let Some(r) = g_ref
            && ctx.active_smasks.contains(&r)
        {
            return 0;
        }

        let Ok(g_res) = ctx.doc.resolve_obj(g_raw, sm_backing, ctx.arena) else {
            return 0;
        };
        let Some(g_stm) = g_res.obj.as_stream() else {
            return 0;
        };
        let g_back = g_res.backing;

        // Check group /CS for CMYK vs Gray vs RGB.
        let (group_is_cmyk, group_is_gray) = if let Some(grp_raw) =
            PdfObj::dict_get_raw(g_stm.dict, g_back, b"Group")
            && let Ok(grp_res) = ctx.doc.resolve_obj(grp_raw, g_back, ctx.arena)
            && let Some(grp_dict) = grp_res.obj.as_dict()
            && let Some(cs_raw) = PdfObj::dict_get_raw(grp_dict, grp_res.backing, b"CS")
            && let Ok(cs_res) = ctx.doc.resolve_obj(cs_raw, grp_res.backing, ctx.arena)
        {
            match cs_res.obj.as_name(cs_res.backing) {
                Some(b"DeviceCMYK") => (true, false),
                Some(b"DeviceGray") => (false, true),
                _ => (false, false),
            }
        } else {
            (false, false)
        };

        let mut bc_bits = [0u32; 4];
        let backdrop = if let Some(bc_raw) = PdfObj::dict_get_raw(sm_dict, sm_backing, b"BC")
            && let Ok(vals) = read_f32_vec(ctx.doc, bc_raw, sm_backing, ctx.arena)
            && !vals.is_empty()
        {
            for (i, &v) in vals.iter().take(4).enumerate() {
                bc_bits[i] = v.to_bits();
            }
            if vals.len() >= 4 || (group_is_cmyk && vals.len() == 4) {
                let c = vals[0].clamp(0.0, 1.0);
                let m = vals[1].clamp(0.0, 1.0);
                let y = vals[2].clamp(0.0, 1.0);
                let k = vals[3].clamp(0.0, 1.0);
                let inv_k = 1.0 - k;
                [(1.0 - c) * inv_k, (1.0 - m) * inv_k, (1.0 - y) * inv_k]
            } else if vals.len() == 1 || group_is_gray {
                let g = vals[0].clamp(0.0, 1.0);
                [g, g, g]
            } else if vals.len() >= 3 {
                [
                    vals[0].clamp(0.0, 1.0),
                    vals[1].clamp(0.0, 1.0),
                    vals[2].clamp(0.0, 1.0),
                ]
            } else {
                [0.0, 0.0, 0.0]
            }
        } else {
            [0.0, 0.0, 0.0]
        };

        let (tr_num, transfer_fn) =
            if let Some(tr_raw) = PdfObj::dict_get_raw(sm_dict, sm_backing, b"TR") {
                let tnum = tr_raw.as_ref().map_or(0, |r| r.num);
                if let Ok(tr_res) = ctx.doc.resolve_obj(tr_raw, sm_backing, ctx.arena) {
                    if tr_res.obj.as_name(tr_res.backing) == Some(b"Identity") {
                        (0, None)
                    } else {
                        match parse_pdf_function(ctx.doc, tr_res.obj, tr_res.backing, ctx.arena) {
                            Ok(f) => (tnum, Some(f)),
                            Err(_) => (0, None),
                        }
                    }
                } else {
                    (0, None)
                }
            } else {
                (0, None)
            };

        let ctm_arr = self.state.ctm.to_array();
        let ctm_bits = [
            ctm_arr[0].to_bits(),
            ctm_arr[1].to_bits(),
            ctm_arr[2].to_bits(),
            ctm_arr[3].to_bits(),
            ctm_arr[4].to_bits(),
            ctm_arr[5].to_bits(),
        ];

        // Deduplicate repeated identical soft masks (e.g. `mascara_misma`, `mascara_cinco_mil`).
        if g_obj_num != 0
            && let Some(cached) = self.smask_cache.iter().find(|c| {
                c.g_obj_num == g_obj_num
                    && c.g_gen == g_gen
                    && c.luminosity == luminosity
                    && c.bc_bits == bc_bits
                    && c.tr_num == tr_num
                    && c.ctm_bits == ctm_bits
            })
        {
            return cached.smask_id;
        }

        let bbox = PdfObj::dict_get_raw(g_stm.dict, g_back, b"BBox").and_then(|bb| {
            let vals = read_f32_vec(ctx.doc, bb, g_back, ctx.arena).ok()?;
            if vals.len() == 4 {
                Some([vals[0], vals[1], vals[2], vals[3]])
            } else {
                None
            }
        });

        let form_matrix = PdfObj::dict_get_raw(g_stm.dict, g_back, b"Matrix")
            .and_then(|mr| read_f32_vec(ctx.doc, mr, g_back, ctx.arena).ok())
            .filter(|v| v.len() == 6)
            .map(|v| Matrix2D::new(v[0], v[1], v[2], v[3], v[4], v[5]));

        let Ok(form_bytes) =
            ctx.doc
                .decode_stream(g_stm, g_back, ctx.arena, MAX_PAGE_CONTENT_BYTES)
        else {
            return 0;
        };

        let mut group_dl = Box::new(DisplayList::new());
        group_dl.media_box = out.media_box;
        group_dl.crop_box = out.crop_box;
        group_dl.rotation = out.rotation;
        group_dl.user_unit = out.user_unit;

        let saved_state = self.state;
        let saved_gstack_len = self.gstack.len();
        let saved_gstack_floor = self.gstack_floor;
        let saved_resources = ctx.resources;
        let saved_path_verbs = core::mem::take(&mut self.path_verbs);
        let saved_path_coords = core::mem::take(&mut self.path_coords);
        let saved_cur_pt = self.cur_pt;
        let saved_subpath_start = self.subpath_start;
        let saved_has_cur_pt = self.has_cur_pt;
        let saved_pending_clip = self.pending_clip.take();
        let saved_mc_len = self.mc_stack.len();
        let saved_oc_hidden = self.oc_hidden_depth;

        self.gstack_floor = self.gstack.len();
        // Reset state for soft-mask group, preserving active CTM at `gs` time (ISO 32000-1 §11.6.5.2).
        let active_ctm = saved_state.ctm;
        self.state = GraphicsState {
            ctm: match form_matrix {
                Some(fm) => fm.concat(active_ctm),
                None => active_ctm,
            },
            ..GraphicsState::default()
        };
        self.has_cur_pt = false;
        self.oc_hidden_depth = 0;

        let world_bbox = bbox.map(|vals| {
            let m = self.state.ctm;
            let (x0, y0) = m.transform_point(vals[0], vals[1]);
            let (x1, y1) = m.transform_point(vals[2], vals[1]);
            let (x2, y2) = m.transform_point(vals[2], vals[3]);
            let (x3, y3) = m.transform_point(vals[0], vals[3]);
            [
                x0.min(x1).min(x2).min(x3),
                y0.min(y1).min(y2).min(y3),
                x0.max(x1).max(x2).max(x3),
                y0.max(y1).max(y2).max(y3),
            ]
        });

        ctx.form_stack[ctx.form_depth] = g_obj_num;
        ctx.form_depth += 1;

        if let Some(res_raw) = PdfObj::dict_get_raw(g_stm.dict, g_back, b"Resources")
            && let Ok(rr) = ctx.doc.resolve_obj(res_raw, g_back, ctx.arena)
            && !matches!(rr.obj, PdfObj::Null)
            && let Ok(pr) = PageResources::from_dict(ctx.doc, rr.obj, rr.backing, ctx.arena)
        {
            ctx.resources = pr;
        }

        self.clear_operands();
        if let Some(r) = g_ref {
            ctx.active_smasks.push(r);
        }
        let _ = self.execute_stream(&form_bytes, Some(ctx), &mut group_dl);
        if g_ref.is_some() {
            ctx.active_smasks.pop();
        }

        ctx.form_depth -= 1;
        ctx.resources = saved_resources;
        self.gstack.truncate(saved_gstack_len);
        self.gstack_floor = saved_gstack_floor;
        self.state = saved_state;
        self.path_verbs = saved_path_verbs;
        self.path_coords = saved_path_coords;
        self.cur_pt = saved_cur_pt;
        self.subpath_start = saved_subpath_start;
        self.has_cur_pt = saved_has_cur_pt;
        self.pending_clip = saved_pending_clip;
        self.mc_stack.truncate(saved_mc_len);
        self.oc_hidden_depth = saved_oc_hidden;

        hoist_child_fonts(&mut group_dl, &mut out.fonts, 0);
        out.soft_masks.push(SoftMaskSpec {
            luminosity,
            is_cmyk: group_is_cmyk,
            backdrop,
            transfer_fn,
            group_dl,
            bbox: world_bbox,
        });
        let smask_id = out.soft_masks.len() as u32;
        if g_obj_num != 0 && self.smask_cache.len() < 256 {
            self.smask_cache.push(CachedSmask {
                g_obj_num,
                g_gen,
                luminosity,
                bc_bits,
                tr_num,
                ctm_bits,
                smask_id,
            });
        }
        smask_id
    }

    fn compile_pattern<'d, 'a>(
        &mut self,
        pat_name: &[u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> u32
    where
        'd: 'a,
    {
        if ctx.pattern_depth >= MAX_PATTERN_DEPTH || out.patterns.len() >= MAX_PATTERNS_PER_PAGE {
            return 0;
        }
        let Some((pat_obj, pat_back)) = ctx.resources.lookup_pattern_obj(pat_name) else {
            return 0;
        };
        let pat_ref = pat_obj.as_ref();
        let pushed_pat = if let Some(r) = pat_ref {
            if ctx.active_patterns.contains(&r) {
                return 0;
            }
            ctx.active_patterns.push(r);
            true
        } else {
            false
        };
        let result = (|| -> u32 {
            let Ok(pat_res) = ctx.doc.resolve_obj(pat_obj, pat_back, ctx.arena) else {
                return 0;
            };
            let (dict, maybe_stm) = match pat_res.obj {
                PdfObj::Dict(d) => (d, None),
                PdfObj::Stream(s) => (s.dict, Some(s)),
                _ => return 0,
            };
            let b = pat_res.backing;

            let pat_type = PdfObj::dict_get_raw(dict, b, b"PatternType")
                .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
                .and_then(|r| r.obj.as_int())
                .unwrap_or(0);

            let local_mat = PdfObj::dict_get_raw(dict, b, b"Matrix")
                .and_then(|mr| read_f32_vec(ctx.doc, mr, b, ctx.arena).ok())
                .filter(|v| v.len() == 6)
                .map_or(Matrix2D::IDENTITY, |v| {
                    Matrix2D::new(v[0], v[1], v[2], v[3], v[4], v[5])
                });
            let matrix = local_mat.concat(ctx.pattern_space_ctm);

            match pat_type {
                1 => {
                    // Tiling Pattern
                    let Some(stm) = maybe_stm else {
                        return 0;
                    };
                    let paint_type = PdfObj::dict_get_raw(dict, b, b"PaintType")
                        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
                        .and_then(|r| r.obj.as_int())
                        .unwrap_or(1)
                        .clamp(1, 2) as u8;
                    let tiling_type = PdfObj::dict_get_raw(dict, b, b"TilingType")
                        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
                        .and_then(|r| r.obj.as_int())
                        .unwrap_or(1)
                        .clamp(1, 3) as u8;
                    let Some(bbox_vec) = PdfObj::dict_get_raw(dict, b, b"BBox")
                        .and_then(|o| read_f32_vec(ctx.doc, o, b, ctx.arena).ok())
                        .filter(|v| v.len() == 4)
                    else {
                        return 0;
                    };
                    let bbox = [
                        bbox_vec[0].min(bbox_vec[2]),
                        bbox_vec[1].min(bbox_vec[3]),
                        bbox_vec[0].max(bbox_vec[2]),
                        bbox_vec[1].max(bbox_vec[3]),
                    ];
                    let x_step = PdfObj::dict_get_raw(dict, b, b"XStep")
                        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
                        .and_then(|r| r.obj.as_f64())
                        .unwrap_or(0.0) as f32;
                    let y_step = PdfObj::dict_get_raw(dict, b, b"YStep")
                        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
                        .and_then(|r| r.obj.as_f64())
                        .unwrap_or(0.0) as f32;
                    if x_step.abs() < 1e-6
                        || y_step.abs() < 1e-6
                        || !x_step.is_finite()
                        || !y_step.is_finite()
                    {
                        return 0;
                    }
                    let Ok(stm_bytes) =
                        ctx.doc
                            .decode_stream(stm, b, ctx.arena, MAX_PAGE_CONTENT_BYTES)
                    else {
                        return 0;
                    };

                    let mut cell_dl = Box::new(DisplayList::new());
                    cell_dl.media_box = bbox;
                    cell_dl.crop_box = bbox;
                    cell_dl.rotation = 0;
                    cell_dl.user_unit = 1.0;

                    let pat_resources = match PdfObj::dict_get_raw(dict, b, b"Resources") {
                        Some(rr) => ctx
                            .doc
                            .resolve_obj(rr, b, ctx.arena)
                            .ok()
                            .and_then(|r| {
                                if matches!(r.obj, PdfObj::Null) {
                                    Some(PageResources::default())
                                } else {
                                    PageResources::from_dict(ctx.doc, r.obj, r.backing, ctx.arena)
                                        .ok()
                                }
                            })
                            .unwrap_or_default(),
                        None => PageResources::default(),
                    };

                    let mut nested = Interpreter::new();
                    let mut nested_ctx = PageCtx {
                        doc: ctx.doc,
                        resources: pat_resources,
                        arena: ctx.arena,
                        form_stack: ctx.form_stack,
                        form_depth: ctx.form_depth,
                        form_invocations: ctx.form_invocations,
                        ops_executed: ctx.ops_executed,
                        ocg_states: ctx.ocg_states,
                        pattern_depth: ctx.pattern_depth + 1,
                        type3_depth: ctx.type3_depth,
                        pattern_space_ctm: Matrix2D::IDENTITY,
                        active_patterns: core::mem::take(&mut ctx.active_patterns),
                        active_smasks: core::mem::take(&mut ctx.active_smasks),
                        active_type3: core::mem::take(&mut ctx.active_type3),
                    };
                    // Share font cache by swapping temporarily.
                    core::mem::swap(&mut self.font_cache, &mut nested.font_cache);
                    let _ = nested.execute_stream(&stm_bytes, Some(&mut nested_ctx), &mut cell_dl);
                    core::mem::swap(&mut self.font_cache, &mut nested.font_cache);
                    ctx.active_patterns = nested_ctx.active_patterns;
                    ctx.active_smasks = nested_ctx.active_smasks;
                    ctx.active_type3 = nested_ctx.active_type3;
                    ctx.form_invocations = nested_ctx.form_invocations;
                    ctx.ops_executed = nested_ctx.ops_executed;

                    hoist_child_fonts(&mut cell_dl, &mut out.fonts, 0);
                    out.patterns.push(CompiledPattern::Tiling {
                        bbox,
                        x_step,
                        y_step,
                        matrix,
                        paint_type,
                        tiling_type,
                        cell_dl,
                    });
                    out.patterns.len() as u32
                }
                2 => {
                    // Shading Pattern
                    let Some(sh_raw) = PdfObj::dict_get_raw(dict, b, b"Shading") else {
                        return 0;
                    };
                    let Ok(sh_res) = ctx.doc.resolve_obj(sh_raw, b, ctx.arena) else {
                        return 0;
                    };
                    let (sh_dict, sh_stm) = match sh_res.obj {
                        PdfObj::Dict(d) => (d, None),
                        PdfObj::Stream(s) => (s.dict, Some(s)),
                        _ => return 0,
                    };
                    let Some((draw, lut, func_entry)) = parse_shading_draw(
                        sh_dict,
                        sh_stm,
                        sh_res.backing,
                        matrix,
                        0,
                        BlendMode::Normal,
                        255,
                        0,
                        true,
                        ctx,
                        &mut out.meshes,
                    ) else {
                        return 0;
                    };
                    out.patterns.push(CompiledPattern::Shading {
                        matrix,
                        draw,
                        lut,
                        func_entry,
                    });
                    out.patterns.len() as u32
                }
                _ => 0,
            }
        })();
        if pushed_pat {
            ctx.active_patterns.pop();
        }
        result
    }

    fn emit_type3_string<'d, 'a>(
        &mut self,
        bytes: &[u8],
        _font_arc: &Arc<RegisteredFont>,
        font_ref: ObjRef,
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        if ctx.type3_depth >= MAX_TYPE3_DEPTH || ctx.active_type3.contains(&font_ref) {
            return Ok(());
        }
        let Ok(font_res) = ctx.doc.resolve_ref(font_ref, ctx.arena) else {
            return Ok(());
        };
        let Some(font_dict) = font_res.obj.as_dict() else {
            return Ok(());
        };
        let fb = font_res.backing;

        let font_matrix = PdfObj::dict_get_raw(font_dict, fb, b"FontMatrix")
            .and_then(|o| read_f32_vec(ctx.doc, o, fb, ctx.arena).ok())
            .filter(|v| v.len() == 6)
            .map_or(Matrix2D::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0), |v| {
                Matrix2D::new(v[0], v[1], v[2], v[3], v[4], v[5])
            });

        let first_char = PdfObj::dict_get_raw(font_dict, fb, b"FirstChar")
            .and_then(|o| ctx.doc.resolve_obj(o, fb, ctx.arena).ok())
            .and_then(|r| r.obj.as_int())
            .unwrap_or(0)
            .clamp(0, 255) as u8;
        let widths = PdfObj::dict_get_raw(font_dict, fb, b"Widths")
            .and_then(|o| read_f32_vec(ctx.doc, o, fb, ctx.arena).ok())
            .unwrap_or_default();

        let char_procs = PdfObj::dict_get_raw(font_dict, fb, b"CharProcs")
            .and_then(|o| ctx.doc.resolve_obj(o, fb, ctx.arena).ok())
            .and_then(|r| r.obj.as_dict().map(|d| (d, r.backing)));
        let Some((cp_dict, cp_back)) = char_procs else {
            return Ok(());
        };

        // Parse /Encoding -> /Differences mapping code -> glyph name.
        let mut code_names: [Option<&[u8]>; 256] = [None; 256];
        if let Some(enc_raw) = PdfObj::dict_get_raw(font_dict, fb, b"Encoding")
            && let Ok(enc_res) = ctx.doc.resolve_obj(enc_raw, fb, ctx.arena)
            && let Some(enc_dict) = enc_res.obj.as_dict()
            && let Some(diff_raw) = PdfObj::dict_get_raw(enc_dict, enc_res.backing, b"Differences")
            && let Ok(diff_res) = ctx.doc.resolve_obj(diff_raw, enc_res.backing, ctx.arena)
            && let Some(diff_arr) = diff_res.obj.as_array()
        {
            let mut cur_code = 0i32;
            for &elem in diff_arr {
                if let Ok(er) = ctx.doc.resolve_obj(elem, diff_res.backing, ctx.arena) {
                    if let Some(n) = er.obj.as_int() {
                        cur_code = n as i32;
                    } else if let Some(nm) = er.obj.as_name(er.backing) {
                        if (0..=255).contains(&cur_code) {
                            code_names[cur_code as usize] = Some(nm);
                        }
                        cur_code = cur_code.saturating_add(1);
                    }
                }
            }
        }

        let font_resources = match PdfObj::dict_get_raw(font_dict, fb, b"Resources") {
            Some(rr) => ctx
                .doc
                .resolve_obj(rr, fb, ctx.arena)
                .ok()
                .and_then(|r| {
                    if matches!(r.obj, PdfObj::Null) {
                        Some(ctx.resources)
                    } else {
                        PageResources::from_dict(ctx.doc, r.obj, r.backing, ctx.arena).ok()
                    }
                })
                .unwrap_or(ctx.resources),
            None => ctx.resources,
        };

        let font_base = Matrix2D::new(
            self.state.font_size * self.state.h_scale,
            0.0,
            0.0,
            self.state.font_size,
            0.0,
            self.state.text_rise,
        );

        let saved_resources = ctx.resources;
        ctx.type3_depth += 1;
        ctx.active_type3.push(font_ref);
        let saved_text_matrix = self.text_matrix;
        let saved_text_line_matrix = self.text_line_matrix;
        let mut cur_tm = saved_text_matrix;

        for &ch in bytes {
            let mut adv_x_1000 = if ch >= first_char {
                widths
                    .get(usize::from(ch - first_char))
                    .copied()
                    .unwrap_or(1000.0)
            } else {
                1000.0
            };

            // ISO 32000-1 §9.3.6: Type 3 fonts always execute `/CharProcs` even when
            // `render_mode == 3` (`3 Tr`); suppress only when OC-hidden.
            if self.oc_hidden_depth == 0
                && let Some(gname) = code_names[usize::from(ch)]
                && let Some(cp_raw) = PdfObj::dict_get_raw(cp_dict, cp_back, gname)
                && let Ok(cp_res) = ctx.doc.resolve_obj(cp_raw, cp_back, ctx.arena)
                && let Some(cp_stm) = cp_res.obj.as_stream()
                && let Ok(cp_bytes) =
                    ctx.doc
                        .decode_stream(cp_stm, cp_res.backing, ctx.arena, MAX_PAGE_CONTENT_BYTES)
            {
                let trm = font_base.concat(cur_tm).concat(self.state.ctm);
                let char_ctm = font_matrix.concat(trm);

                let saved_state = self.state;
                let saved_gstack_len = self.gstack.len();
                let saved_gstack_floor = self.gstack_floor;
                let saved_path_verbs = core::mem::take(&mut self.path_verbs);
                let saved_path_coords = core::mem::take(&mut self.path_coords);
                let saved_cur_pt = self.cur_pt;
                let saved_subpath_start = self.subpath_start;
                let saved_has_cur_pt = self.has_cur_pt;
                let saved_pending_clip = self.pending_clip.take();
                let saved_in_t3 = self.in_type3_charproc;
                let saved_d0 = self.type3_d0_colored;
                let saved_adv = self.type3_char_advance;

                self.gstack_floor = self.gstack.len();
                self.state.ctm = char_ctm;
                self.has_cur_pt = false;
                self.in_type3_charproc = true;
                self.type3_d0_colored = None;
                self.type3_char_advance = None;
                ctx.resources = font_resources;

                self.clear_operands();
                let _ = self.execute_stream(&cp_bytes, Some(ctx), out);

                if let Some((wx, _wy)) = self.type3_char_advance
                    && wx.is_finite()
                {
                    // wx is in glyph space; convert via font_matrix.a to 1000-unit em space if needed.
                    if widths.is_empty() || ch < first_char {
                        adv_x_1000 = wx * font_matrix.a * 1000.0;
                    }
                }

                self.gstack.truncate(saved_gstack_len);
                self.gstack_floor = saved_gstack_floor;
                self.state = saved_state;
                self.path_verbs = saved_path_verbs;
                self.path_coords = saved_path_coords;
                self.cur_pt = saved_cur_pt;
                self.subpath_start = saved_subpath_start;
                self.has_cur_pt = saved_has_cur_pt;
                self.pending_clip = saved_pending_clip;
                self.in_type3_charproc = saved_in_t3;
                self.type3_d0_colored = saved_d0;
                self.type3_char_advance = saved_adv;
                ctx.resources = saved_resources;
            }

            let word_gap = if ch == b' ' {
                self.state.word_space
            } else {
                0.0
            };
            let tx =
                ((adv_x_1000 / 1000.0) * self.state.font_size + self.state.char_space + word_gap)
                    * self.state.h_scale;
            cur_tm = Matrix2D::translate(tx, 0.0).concat(cur_tm);
        }

        ctx.active_type3.pop();
        ctx.type3_depth -= 1;
        ctx.resources = saved_resources;
        self.text_matrix = cur_tm;
        self.text_line_matrix = saved_text_line_matrix;
        Ok(())
    }

    fn parse_and_emit_inline_image<'d, 'a>(
        &mut self,
        lexer: &mut SimdLexer<'_>,
        ctx: Option<&mut PageCtx<'d, 'a>>,
        out: &mut DisplayList,
    ) -> Result<(), PdfError>
    where
        'd: 'a,
    {
        let data = lexer.data();
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut bpc: u8 = 8;
        let mut image_mask = false;
        let mut decode_vals: Vec<f32> = Vec::new();
        let mut filters: Vec<&[u8]> = Vec::new();
        let mut cs_inline: Option<ResolvedCs> = None;
        let mut cs_name_ref: Option<&[u8]> = None;
        let mut ccitt_params = CcittParams::default();
        let mut has_ccitt_rows = false;
        let mut lzw_params = LzwParams::default();
        let mut predictor: Option<PredictorParams> = None;

        // Parse inline dictionary key/value pairs up to `ID`.
        loop {
            let Some(tok) = lexer.next_token()? else {
                return Err(PdfError::InvalidContentStream);
            };
            let key = match tok {
                Token::Keyword(kw) if kw.as_bytes(data) == Some(b"ID") => break,
                Token::Name(sp) => sp.as_bytes(data).unwrap_or(&[]),
                _ => continue,
            };
            match key {
                b"W" | b"Width" => {
                    if let Some(Token::Int(n)) = lexer.next_token()? {
                        width = u32::try_from(n).unwrap_or(0);
                    }
                }
                b"H" | b"Height" => {
                    if let Some(Token::Int(n)) = lexer.next_token()? {
                        height = u32::try_from(n).unwrap_or(0);
                    }
                }
                b"BPC" | b"BitsPerComponent" => {
                    if let Some(Token::Int(n)) = lexer.next_token()? {
                        bpc = n.clamp(1, 16) as u8;
                    }
                }
                b"IM" | b"ImageMask" => {
                    if let Some(Token::Bool(b)) = lexer.next_token()? {
                        image_mask = b;
                    }
                }
                b"D" | b"Decode" => {
                    if let Some(Token::ArrayStart) = lexer.next_token()? {
                        loop {
                            match lexer.next_token()? {
                                Some(Token::ArrayEnd) | None => break,
                                Some(Token::Int(n)) => decode_vals.push(n as f32),
                                Some(Token::Real(v)) => decode_vals.push(v as f32),
                                _ => {}
                            }
                        }
                    }
                }
                b"F" | b"Filter" => match lexer.next_token()? {
                    Some(Token::Name(sp)) => {
                        if let Some(f) = sp.as_bytes(data) {
                            filters.push(f);
                        }
                    }
                    Some(Token::ArrayStart) => loop {
                        match lexer.next_token()? {
                            Some(Token::ArrayEnd) | None => break,
                            Some(Token::Name(sp)) => {
                                if let Some(f) = sp.as_bytes(data) {
                                    filters.push(f);
                                }
                            }
                            _ => {}
                        }
                    },
                    _ => {}
                },
                b"CS" | b"ColorSpace" => match lexer.next_token()? {
                    Some(Token::Name(sp)) => {
                        let nm = sp.as_bytes(data).unwrap_or(&[]);
                        match nm {
                            b"G" | b"DeviceGray" => cs_inline = Some(ResolvedCs::Gray),
                            b"RGB" | b"DeviceRGB" => cs_inline = Some(ResolvedCs::Rgb),
                            b"CMYK" | b"DeviceCMYK" => cs_inline = Some(ResolvedCs::Cmyk),
                            other => cs_name_ref = Some(other),
                        }
                    }
                    Some(Token::ArrayStart) => {
                        // Typically [/I /RGB hival <palette>] or [/Indexed base hival (palette)]
                        let mut tag: &[u8] = &[];
                        let mut base_name: &[u8] = &[];
                        let mut hival: i64 = 0;
                        let mut palette: Vec<u8> = Vec::new();
                        let mut idx = 0usize;
                        let mut arr_depth = 1u32;
                        while arr_depth > 0 {
                            match lexer.next_token()? {
                                Some(Token::ArrayStart) => arr_depth += 1,
                                Some(Token::ArrayEnd) => arr_depth -= 1,
                                Some(Token::Name(sp)) => {
                                    let nm = sp.as_bytes(data).unwrap_or(&[]);
                                    if idx == 0 {
                                        tag = nm;
                                    } else if idx == 1 {
                                        base_name = nm;
                                    }
                                    idx += 1;
                                }
                                Some(Token::Int(n)) => {
                                    if idx == 2 {
                                        hival = n;
                                    }
                                    idx += 1;
                                }
                                Some(Token::HexString(sp)) => {
                                    if let Some(raw) = sp.as_bytes(data) {
                                        decode_hex_string(raw, &mut palette);
                                    }
                                    idx += 1;
                                }
                                Some(Token::LitString(sp)) => {
                                    if let Some(raw) = sp.as_bytes(data) {
                                        decode_lit_string(raw, &mut palette);
                                    }
                                    idx += 1;
                                }
                                None => break,
                                _ => idx += 1,
                            }
                        }
                        if matches!(tag, b"I" | b"Indexed") {
                            let base = match base_name {
                                b"G" | b"DeviceGray" => ResolvedCs::Gray,
                                b"CMYK" | b"DeviceCMYK" => ResolvedCs::Cmyk,
                                _ => ResolvedCs::Rgb,
                            };
                            cs_inline = Some(ResolvedCs::Indexed {
                                base: Box::new(base),
                                hival: hival.clamp(0, 255) as u8,
                                palette,
                            });
                        }
                    }
                    _ => {}
                },
                b"DP" | b"DecodeParms" => {
                    if let Some(Token::DictStart) = lexer.next_token()? {
                        let mut pred = PredictorParams::default();
                        let mut has_pred = false;
                        loop {
                            match lexer.next_token()? {
                                Some(Token::DictEnd) | None => break,
                                Some(Token::DictStart) => {
                                    self.skip_inline_dict(lexer, 1)?;
                                }
                                Some(Token::Name(kp)) => {
                                    let pk = kp.as_bytes(data).unwrap_or(&[]);
                                    match pk {
                                        b"K" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                ccitt_params.k = n as i32;
                                            }
                                        }
                                        b"Columns" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                let c = (n.max(0)) as usize;
                                                ccitt_params.columns = c;
                                                pred.columns = c;
                                            }
                                        }
                                        b"Rows" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                ccitt_params.rows = (n.max(0)) as usize;
                                                has_ccitt_rows = true;
                                            }
                                        }
                                        b"EndOfLine" => {
                                            if let Some(Token::Bool(b)) = lexer.next_token()? {
                                                ccitt_params.end_of_line = b;
                                            }
                                        }
                                        b"EncodedByteAlign" => {
                                            if let Some(Token::Bool(b)) = lexer.next_token()? {
                                                ccitt_params.encoded_byte_align = b;
                                            }
                                        }
                                        b"EndOfBlock" => {
                                            if let Some(Token::Bool(b)) = lexer.next_token()? {
                                                ccitt_params.end_of_block = b;
                                            }
                                        }
                                        b"BlackIs1" => {
                                            if let Some(Token::Bool(b)) = lexer.next_token()? {
                                                ccitt_params.black_is_1 = b;
                                            }
                                        }
                                        b"Predictor" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                pred.predictor = n.clamp(1, 15) as u16;
                                                has_pred = true;
                                            }
                                        }
                                        b"Colors" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                pred.colors = n.clamp(1, 16) as usize;
                                            }
                                        }
                                        b"BitsPerComponent" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                pred.bits_per_component = n.clamp(1, 16) as usize;
                                            }
                                        }
                                        b"EarlyChange" => {
                                            if let Some(Token::Int(n)) = lexer.next_token()? {
                                                lzw_params.early_change =
                                                    if n == 0 { 0 } else { 1 };
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                _ => {}
                            }
                        }
                        if has_pred && pred.predictor > 1 {
                            predictor = Some(pred);
                            lzw_params.predictor = Some(pred);
                        }
                    } else if let Some(Token::ArrayStart) = lexer.next_token()? {
                        let _ = self.parse_array(lexer, 1);
                    }
                }
                _ => {
                    // Skip unknown key's value operand.
                    match lexer.next_token()? {
                        Some(Token::ArrayStart) => {
                            let _ = self.parse_array(lexer, 1);
                        }
                        Some(Token::DictStart) => {
                            let _ = self.skip_inline_dict(lexer, 1);
                        }
                        Some(Token::Keyword(kw)) if kw.as_bytes(data) == Some(b"ID") => break,
                        _ => {}
                    }
                }
            }
        }

        // Resolve named colorspace from page resources if needed.
        if cs_inline.is_none()
            && let Some(cs_name) = cs_name_ref
            && let Some(page_ctx) = ctx.as_ref()
            && let Some((cs_obj, cs_back)) = page_ctx.resources.lookup_color_space_obj(cs_name)
        {
            cs_inline = parse_pdf_colorspace(page_ctx.doc, cs_obj, cs_back, page_ctx.arena, 0);
        }

        let cs = if image_mask {
            ResolvedCs::Gray
        } else {
            cs_inline.unwrap_or(ResolvedCs::Gray)
        };
        let n_comps = if image_mask { 1 } else { cs.components() };
        let row_bytes = (width as usize)
            .saturating_mul(n_comps)
            .saturating_mul(bpc as usize)
            .div_ceil(8);
        let expected_raw_len = row_bytes.saturating_mul(height as usize);

        // Single whitespace byte separates `ID` from binary image data (ISO 32000-1 §8.9.7).
        let mut pos = lexer.pos();
        if pos < data.len() && is_pdf_ws(data[pos]) {
            pos += 1;
        }
        let data_start = pos;

        // Locate exact end of inline image payload and decode if within budget.
        let mut decoded_bytes: Option<Vec<u8>> = None;
        let mut jpeg_decoded: Option<(u32, u32, Vec<u32>)> = None;
        let mut scan_from = data_start;

        let first_filter = filters.first().copied();
        if let Some(f) = first_filter {
            match f {
                b"Fl" | b"FlateDecode" if filters.len() == 1 => {
                    if let Ok(consumed) = crate::inflate::zlib_consumed_len(
                        &data[data_start..],
                        MAX_INLINE_IMAGE_RAW_BYTES,
                    ) {
                        scan_from = data_start.saturating_add(consumed);
                        if self.oc_hidden_depth == 0
                            && expected_raw_len <= MAX_INLINE_IMAGE_RAW_BYTES
                            && let Ok(raw) = crate::inflate::decode_flate_stream(
                                &data[data_start..scan_from],
                                predictor,
                                MAX_INLINE_IMAGE_RAW_BYTES,
                            )
                        {
                            decoded_bytes = Some(raw);
                        }
                    }
                }
                b"CCF" | b"CCITTFaxDecode" if filters.len() == 1 => {
                    if ccitt_params.columns == 0 || ccitt_params.columns == 1728 && width != 1728 {
                        ccitt_params.columns = width as usize;
                    }
                    if !has_ccitt_rows {
                        ccitt_params.rows = height as usize;
                    }
                    let max_out = expected_raw_len.max(row_bytes).min(64 * 1024 * 1024);
                    if let Ok((raw, consumed)) = crate::inflate::decode_ccitt_with_consumed(
                        &data[data_start..],
                        ccitt_params,
                        max_out,
                    ) {
                        scan_from = data_start.saturating_add(consumed);
                        decoded_bytes = Some(raw);
                    }
                }
                b"DCT" | b"DCTDecode" if filters.len() == 1 => {
                    if let Some(end) = find_jpeg_end(&data[data_start..]) {
                        scan_from = data_start.saturating_add(end);
                        let decode_invert =
                            decode_vals.len() >= 2 && decode_vals[0] > decode_vals[1];
                        if self.oc_hidden_depth == 0
                            && (width as usize).saturating_mul(height as usize)
                                <= MAX_INLINE_IMAGE_BYTES / 4
                            && let Ok(img) = crate::jpeg::decode_jpeg_to_rgba_with_options(
                                &data[data_start..scan_from],
                                MAX_INLINE_IMAGE_BYTES / 4,
                                decode_invert,
                                None,
                            )
                        {
                            jpeg_decoded = Some(img);
                        }
                    }
                }
                b"AHx" | b"ASCIIHexDecode" => {
                    if let Some(rel) = data[data_start..].iter().position(|&b| b == b'>') {
                        scan_from = data_start + rel + 1;
                        if let Ok(mut buf) = crate::inflate::decode_ascii_hex(
                            &data[data_start..scan_from],
                            64 * 1024 * 1024,
                        ) {
                            for &next_f in &filters[1..] {
                                buf = decode_inline_filter(
                                    next_f,
                                    &buf,
                                    predictor,
                                    lzw_params,
                                    ccitt_params,
                                    expected_raw_len,
                                )
                                .unwrap_or_default();
                            }
                            decoded_bytes = Some(buf);
                        }
                    }
                }
                b"A85" | b"ASCII85Decode" => {
                    if let Some(rel) = data[data_start..].windows(2).position(|w| w == b"~>") {
                        scan_from = data_start + rel + 2;
                        if let Ok(mut buf) = crate::inflate::decode_ascii85(
                            &data[data_start..scan_from],
                            64 * 1024 * 1024,
                        ) {
                            for &next_f in &filters[1..] {
                                buf = decode_inline_filter(
                                    next_f,
                                    &buf,
                                    predictor,
                                    lzw_params,
                                    ccitt_params,
                                    expected_raw_len,
                                )
                                .unwrap_or_default();
                            }
                            decoded_bytes = Some(buf);
                        }
                    }
                }
                b"RL" | b"RunLengthDecode" if filters.len() == 1 => {
                    if let Some(consumed) = run_length_consumed_len(&data[data_start..]) {
                        scan_from = data_start.saturating_add(consumed);
                        if let Ok(raw) = crate::inflate::decode_run_length(
                            &data[data_start..scan_from],
                            MAX_INLINE_IMAGE_RAW_BYTES,
                        ) {
                            decoded_bytes = Some(raw);
                        }
                    }
                }
                b"LZW" | b"LZWDecode" if filters.len() == 1 => {
                    // Scan to EI boundary then decode LZW.
                    if let Some(ei_pos) = find_ei_marker(data, data_start) {
                        scan_from = ei_pos;
                        if let Ok(raw) = crate::inflate::decode_lzw(
                            &data[data_start..ei_pos],
                            lzw_params.early_change,
                            lzw_params.predictor,
                            64 * 1024 * 1024,
                        ) {
                            decoded_bytes = Some(raw);
                        }
                    }
                }
                _ => {}
            }
        } else if expected_raw_len > 0 && data_start.saturating_add(expected_raw_len) <= data.len()
        {
            let candidate_end = data_start + expected_raw_len;
            let mut q = candidate_end;
            while q < data.len() && is_pdf_ws(data[q]) {
                q += 1;
            }
            if q + 2 <= data.len()
                && data[q] == b'E'
                && data[q + 1] == b'I'
                && (q + 2 == data.len() || is_ws_or_delim(data[q + 2]))
            {
                scan_from = candidate_end;
                if self.oc_hidden_depth == 0 && expected_raw_len <= MAX_INLINE_IMAGE_RAW_BYTES {
                    decoded_bytes = Some(data[data_start..candidate_end].to_vec());
                }
            }
        }

        // Advance past whitespace + `EI` + delimiter/EOF.
        let mut ei_found = false;
        let mut q = scan_from;
        while q < data.len() && is_pdf_ws(data[q]) {
            q += 1;
        }
        if q + 2 <= data.len()
            && data[q] == b'E'
            && data[q + 1] == b'I'
            && (q + 2 == data.len() || is_ws_or_delim(data[q + 2]))
        {
            lexer.set_pos(q + 2);
            ei_found = true;
        } else if let Some(ei_pos) = find_ei_marker(data, scan_from) {
            lexer.set_pos(ei_pos + 2);
            ei_found = true;
        }
        if !ei_found {
            return Err(PdfError::InvalidContentStream);
        }

        if self.oc_hidden_depth > 0 || width == 0 || height == 0 {
            return Ok(());
        }

        let pixel_count = (width as usize).saturating_mul(height as usize);
        let pixel_bytes = pixel_count.saturating_mul(4);
        let mut step = 1u32;
        let (mut out_w, mut out_h, mut out_bytes) = (width, height, pixel_bytes);
        if jpeg_decoded.is_none() && out_bytes > MAX_SINGLE_INLINE_IMAGE_RGBA {
            while out_bytes > MAX_SINGLE_INLINE_IMAGE_RGBA {
                let Some(next_step) = step.checked_add(1) else {
                    return Ok(());
                };
                step = next_step;
                out_w = width.div_ceil(step);
                out_h = height.div_ceil(step);
                out_bytes = (out_w as usize)
                    .saturating_mul(out_h as usize)
                    .saturating_mul(4);
            }
        }
        if out_bytes > MAX_INLINE_IMAGE_BYTES
            || self.inline_image_bytes.saturating_add(out_bytes) > MAX_INLINE_IMAGE_BYTES
        {
            return Ok(());
        }

        let rgba_pixels = if let Some((jw, jh, px)) = jpeg_decoded {
            width = jw;
            height = jh;
            px
        } else if let Some(raw) = decoded_bytes {
            if step == 1 {
                decode_inline_pixels(
                    &raw,
                    width,
                    height,
                    bpc,
                    &cs,
                    image_mask,
                    self.state.fill_color,
                    &decode_vals,
                )
            } else {
                let (src_w, src_h) = (width, height);
                width = out_w;
                height = out_h;
                decode_inline_pixels_downsampled(
                    &raw,
                    src_w,
                    src_h,
                    step,
                    bpc,
                    &cs,
                    image_mask,
                    self.state.fill_color,
                    &decode_vals,
                )
            }
        } else {
            return Ok(());
        };

        let inline_idx = out.inline_images.len();
        let Ok(inline_id) = u32::try_from(inline_idx) else {
            return Ok(());
        };
        let actual_bytes = rgba_pixels.len().saturating_mul(4);
        self.inline_image_bytes = self.inline_image_bytes.saturating_add(actual_bytes);
        out.inline_images.push(InlineImageData {
            width,
            height,
            pixels: rgba_pixels,
        });

        let dst_rect = self.state.ctm.transform_unit_square_bbox();
        let src_ref = StreamSpan {
            obj_num: INLINE_IMAGE_OBJ_FLAG | inline_id,
            span: Span::new(0, 0),
            width,
            height,
            bits_per_component: 8,
            color_space: ImageColorSpace::DeviceRgb,
        };
        let idx = u32::try_from(out.images.len()).map_err(|_| PdfError::InvalidContentStream)?;
        out.images.push_ex_masked(
            dst_rect,
            src_ref,
            self.state.ctm.to_array(),
            self.state.clip_id,
            self.state.blend_mode,
            false,
            self.state.fill_color,
            false,
            self.state.smask_id,
        );
        out.push_batch(DrawKind::Image, idx, 1);
        Ok(())
    }

    fn compile_annotations<'d, 'a>(
        &mut self,
        annots_raw: PdfObj<'a>,
        annots_backing: &'a [u8],
        ctx: &mut PageCtx<'d, 'a>,
        out: &mut DisplayList,
    ) where
        'd: 'a,
    {
        let Ok(arr_res) = ctx.doc.resolve_obj(annots_raw, annots_backing, ctx.arena) else {
            return;
        };
        let Some(annot_arr) = arr_res.obj.as_array() else {
            return;
        };

        for &elem in annot_arr.iter().take(MAX_ANNOTATIONS) {
            let Ok(annot_res) = ctx.doc.resolve_obj(elem, arr_res.backing, ctx.arena) else {
                continue;
            };
            let Some(annot_dict) = annot_res.obj.as_dict() else {
                continue;
            };
            let ab = annot_res.backing;

            // Check /F flags: Hidden (bit 1 = 2) or NoView (bit 5 = 32).
            let flags = PdfObj::dict_get_raw(annot_dict, ab, b"F")
                .and_then(|o| ctx.doc.resolve_obj(o, ab, ctx.arena).ok())
                .and_then(|r| r.obj.as_int())
                .unwrap_or(0);
            if (flags & (2 | 32)) != 0 {
                continue;
            }

            // Check /OC visibility on annotation.
            if let Some(oc_raw) = PdfObj::dict_get_raw(annot_dict, ab, b"OC")
                && !eval_oc_visible(ctx.doc, oc_raw, ab, ctx.arena, ctx.ocg_states, 0)
            {
                continue;
            }

            // Read & normalize /Rect.
            let Some(rect_raw) = PdfObj::dict_get_raw(annot_dict, ab, b"Rect") else {
                continue;
            };
            let Ok(rv) = read_f32_vec(ctx.doc, rect_raw, ab, ctx.arena) else {
                continue;
            };
            if rv.len() != 4 {
                continue;
            }
            let rx0 = rv[0].min(rv[2]);
            let ry0 = rv[1].min(rv[3]);
            let rx1 = rv[0].max(rv[2]);
            let ry1 = rv[1].max(rv[3]);
            if (rx1 - rx0).abs() < 1e-6 || (ry1 - ry0).abs() < 1e-6 {
                continue;
            }

            // Resolve /AP -> /N (either a Form stream directly or a dict keyed by /AS).
            let Some(ap_raw) = PdfObj::dict_get_raw(annot_dict, ab, b"AP") else {
                continue;
            };
            let Ok(ap_res) = ctx.doc.resolve_obj(ap_raw, ab, ctx.arena) else {
                continue;
            };
            let Some(ap_dict) = ap_res.obj.as_dict() else {
                continue;
            };
            let Some(n_raw) = PdfObj::dict_get_raw(ap_dict, ap_res.backing, b"N") else {
                continue;
            };
            let Ok(n_res) = ctx.doc.resolve_obj(n_raw, ap_res.backing, ctx.arena) else {
                continue;
            };
            let (form_stm, form_back, form_num) = match n_res.obj {
                PdfObj::Stream(s) => (s, n_res.backing, n_raw.as_ref().map_or(0, |r| r.num)),
                PdfObj::Dict(sub_dict) => {
                    let Some(as_name) = PdfObj::dict_get_raw(annot_dict, ab, b"AS")
                        .and_then(|o| ctx.doc.resolve_obj(o, ab, ctx.arena).ok())
                        .and_then(|r| r.obj.as_name(r.backing))
                    else {
                        continue;
                    };
                    let Some(st_raw) = PdfObj::dict_get_raw(sub_dict, n_res.backing, as_name)
                    else {
                        continue;
                    };
                    let Ok(st_res) = ctx.doc.resolve_obj(st_raw, n_res.backing, ctx.arena) else {
                        continue;
                    };
                    let Some(s) = st_res.obj.as_stream() else {
                        continue;
                    };
                    (s, st_res.backing, st_raw.as_ref().map_or(0, |r| r.num))
                }
                _ => continue,
            };

            // Check /OC visibility on the /AP /N Form XObject dict as well.
            if let Some(oc_raw) = PdfObj::dict_get_raw(form_stm.dict, form_back, b"OC")
                && !eval_oc_visible(ctx.doc, oc_raw, form_back, ctx.arena, ctx.ocg_states, 0)
            {
                continue;
            }

            let bbox = PdfObj::dict_get_raw(form_stm.dict, form_back, b"BBox")
                .and_then(|bb| read_f32_vec(ctx.doc, bb, form_back, ctx.arena).ok())
                .filter(|v| v.len() == 4)
                .map_or([0.0, 0.0, rx1 - rx0, ry1 - ry0], |v| {
                    [v[0], v[1], v[2], v[3]]
                });

            let form_matrix = PdfObj::dict_get_raw(form_stm.dict, form_back, b"Matrix")
                .and_then(|mr| read_f32_vec(ctx.doc, mr, form_back, ctx.arena).ok())
                .filter(|v| v.len() == 6)
                .map_or(Matrix2D::IDENTITY, |v| {
                    Matrix2D::new(v[0], v[1], v[2], v[3], v[4], v[5])
                });

            // Transform 4 corners of /BBox through /Matrix.
            let (p0x, p0y) = form_matrix.transform_point(bbox[0], bbox[1]);
            let (p1x, p1y) = form_matrix.transform_point(bbox[2], bbox[1]);
            let (p2x, p2y) = form_matrix.transform_point(bbox[2], bbox[3]);
            let (p3x, p3y) = form_matrix.transform_point(bbox[0], bbox[3]);
            let tx0 = p0x.min(p1x).min(p2x).min(p3x);
            let ty0 = p0y.min(p1y).min(p2y).min(p3y);
            let tx1 = p0x.max(p1x).max(p2x).max(p3x);
            let ty1 = p0y.max(p1y).max(p2y).max(p3y);
            let tw = tx1 - tx0;
            let th = ty1 - ty0;
            if tw.abs() < 1e-6 || th.abs() < 1e-6 || !tw.is_finite() || !th.is_finite() {
                continue;
            }

            let sx = (rx1 - rx0) / tw;
            let sy = (ry1 - ry0) / th;
            let annot_mat = Matrix2D::new(sx, 0.0, 0.0, sy, rx0 - tx0 * sx, ry0 - ty0 * sy);
            let combined_mat = form_matrix.concat(annot_mat);

            let Ok(form_bytes) =
                ctx.doc
                    .decode_stream(form_stm, form_back, ctx.arena, MAX_PAGE_CONTENT_BYTES)
            else {
                continue;
            };
            let group_params = parse_form_group(form_stm.dict, form_back, ctx);
            let res_pair = PdfObj::dict_get_raw(form_stm.dict, form_back, b"Resources")
                .map(|r| (r, form_back));

            let saved_state = self.state;
            self.state = GraphicsState {
                clip_id: out.clips.push_rect_clip(0, [rx0, ry0, rx1, ry1]),
                ..GraphicsState::default()
            };
            let _ = self.run_form_body_ex(
                form_num,
                Some(combined_mat),
                Some(bbox),
                &form_bytes,
                res_pair,
                group_params,
                ctx,
                out,
            );
            self.state = saved_state;
        }
    }
}

fn parse_form_group<'d, 'a>(
    dict: &[DictEntry<'a>],
    backing: &'a [u8],
    ctx: &PageCtx<'d, 'a>,
) -> Option<(bool, bool, bool)>
where
    'd: 'a,
{
    let grp_raw = PdfObj::dict_get_raw(dict, backing, b"Group")?;
    let grp_res = ctx.doc.resolve_obj(grp_raw, backing, ctx.arena).ok()?;
    let grp_dict = grp_res.obj.as_dict()?;
    let gb = grp_res.backing;
    let is_trans = PdfObj::dict_get_raw(grp_dict, gb, b"S")
        .and_then(|o| ctx.doc.resolve_obj(o, gb, ctx.arena).ok())
        .and_then(|r| r.obj.as_name(r.backing))
        == Some(b"Transparency");
    let has_props = PdfObj::dict_get_raw(grp_dict, gb, b"I").is_some()
        || PdfObj::dict_get_raw(grp_dict, gb, b"K").is_some()
        || PdfObj::dict_get_raw(grp_dict, gb, b"CS").is_some();
    if !is_trans && !has_props {
        return None;
    }
    let isolated = PdfObj::dict_get_raw(grp_dict, gb, b"I")
        .and_then(|o| ctx.doc.resolve_obj(o, gb, ctx.arena).ok())
        .and_then(|r| r.obj.as_bool())
        .unwrap_or(false);
    let knockout = PdfObj::dict_get_raw(grp_dict, gb, b"K")
        .and_then(|o| ctx.doc.resolve_obj(o, gb, ctx.arena).ok())
        .and_then(|r| r.obj.as_bool())
        .unwrap_or(false);
    let is_cmyk = PdfObj::dict_get_raw(grp_dict, gb, b"CS")
        .and_then(|o| ctx.doc.resolve_obj(o, gb, ctx.arena).ok())
        .and_then(|r| r.obj.as_name(r.backing))
        == Some(b"DeviceCMYK");
    Some((isolated, knockout, is_cmyk))
}

#[allow(clippy::too_many_arguments)]
fn parse_shading_draw<'d, 'a>(
    dict: &[DictEntry<'a>],
    maybe_stm: Option<PdfStream<'a>>,
    b: &'a [u8],
    ctm: Matrix2D,
    clip_id: u32,
    blend_mode: BlendMode,
    alpha: u8,
    smask_id: u32,
    is_pattern: bool,
    ctx: &PageCtx<'d, 'a>,
    meshes: &mut MeshSoA,
) -> Option<(ShadingDraw, [u32; 256], Option<ShadingFuncEntry>)>
where
    'd: 'a,
{
    let st_raw = PdfObj::dict_get_raw(dict, b, b"ShadingType")?;
    let st = ctx
        .doc
        .resolve_obj(st_raw, b, ctx.arena)
        .ok()?
        .obj
        .as_int()
        .unwrap_or(0);
    if !(1..=7).contains(&st) {
        return None;
    }

    let cs_raw = PdfObj::dict_get_raw(dict, b, b"ColorSpace")?;
    let cs = parse_pdf_colorspace(ctx.doc, cs_raw, b, ctx.arena, 0)?;

    // Parse optional /Background color (used by PatternType 2 shading patterns).
    let background = if is_pattern
        && let Some(bg_raw) = PdfObj::dict_get_raw(dict, b, b"Background")
        && let Ok(bg_vals) = read_f32_vec(ctx.doc, bg_raw, b, ctx.arena)
        && !bg_vals.is_empty()
    {
        cs.eval_to_rgb(&bg_vals)
            .map(|[r, g, bl]| rgba8(r, g, bl, 255))
    } else {
        None
    };

    let domain = match PdfObj::dict_get_raw(dict, b, b"Domain") {
        Some(dr) => read_f32_vec(ctx.doc, dr, b, ctx.arena).unwrap_or_default(),
        None => Vec::new(),
    };
    let bbox = match PdfObj::dict_get_raw(dict, b, b"BBox") {
        Some(br) => {
            let vals = read_f32_vec(ctx.doc, br, b, ctx.arena).unwrap_or_default();
            if vals.len() == 4 {
                let (p0x, p0y) = ctm.transform_point(vals[0], vals[1]);
                let (p1x, p1y) = ctm.transform_point(vals[2], vals[1]);
                let (p2x, p2y) = ctm.transform_point(vals[2], vals[3]);
                let (p3x, p3y) = ctm.transform_point(vals[0], vals[3]);
                Some([
                    p0x.min(p1x).min(p2x).min(p3x),
                    p0y.min(p1y).min(p2y).min(p3y),
                    p0x.max(p1x).max(p2x).max(p3x),
                    p0y.max(p1y).max(p2y).max(p3y),
                ])
            } else {
                None
            }
        }
        None => None,
    };

    if st >= 4 {
        let stm = maybe_stm?;
        return parse_mesh_shading_draw(
            st, dict, stm, b, &cs, bbox, background, ctm, clip_id, blend_mode, alpha, smask_id,
            ctx, meshes,
        );
    }

    let fn_raw = PdfObj::dict_get_raw(dict, b, b"Function")?;
    let fn_res = ctx.doc.resolve_obj(fn_raw, b, ctx.arena).ok()?;
    let funcs: Vec<PdfFunction> = match fn_res.obj {
        PdfObj::Array(arr) => {
            let mut list = Vec::with_capacity(arr.len());
            for &elem in arr {
                list.push(parse_pdf_function(ctx.doc, elem, fn_res.backing, ctx.arena).ok()?);
            }
            list
        }
        _ => vec![parse_pdf_function(ctx.doc, fn_res.obj, fn_res.backing, ctx.arena).ok()?],
    };
    if funcs.is_empty() {
        return None;
    }

    if st == 1 {
        let sh_mat = match PdfObj::dict_get_raw(dict, b, b"Matrix") {
            Some(mr) => {
                let vals = read_f32_vec(ctx.doc, mr, b, ctx.arena).unwrap_or_default();
                if vals.len() == 6 {
                    Matrix2D::new(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
                } else {
                    Matrix2D::IDENTITY
                }
            }
            None => Matrix2D::IDENTITY,
        };
        let inv_matrix = sh_mat.concat(ctm).invert()?;
        let dom = if domain.len() >= 4 {
            [domain[0], domain[1], domain[2], domain[3]]
        } else {
            [0.0, 1.0, 0.0, 1.0]
        };
        let draw = ShadingDraw {
            kind: ShadingKind::FunctionBased {
                inv_matrix,
                domain: dom,
                func_idx: 0,
                bbox,
            },
            clip_id,
            blend_mode,
            alpha,
            bbox,
            background,
            smask_id,
            lut_idx: 0,
        };
        return Some((draw, [0u32; 256], Some(ShadingFuncEntry { funcs, cs })));
    }

    let coords_raw = PdfObj::dict_get_raw(dict, b, b"Coords")?;
    let coords_arr = read_f32_vec(ctx.doc, coords_raw, b, ctx.arena).ok()?;
    let (t0, t1) = if domain.len() >= 2 {
        (domain[0], domain[1])
    } else {
        (0.0, 1.0)
    };
    let (extend0, extend1) = match PdfObj::dict_get_raw(dict, b, b"Extend") {
        Some(er) => {
            let er_res = ctx.doc.resolve_obj(er, b, ctx.arena).ok()?;
            if let Some(arr) = er_res.obj.as_array()
                && arr.len() >= 2
            {
                let e0 = ctx
                    .doc
                    .resolve_obj(arr[0], er_res.backing, ctx.arena)
                    .ok()?
                    .obj
                    .as_bool()
                    .unwrap_or(false);
                let e1 = ctx
                    .doc
                    .resolve_obj(arr[1], er_res.backing, ctx.arena)
                    .ok()?
                    .obj
                    .as_bool()
                    .unwrap_or(false);
                (e0, e1)
            } else {
                (false, false)
            }
        }
        None => (false, false),
    };

    let mut lut = [0u32; 256];
    let mut comp_buf = [0.0f32; 16];
    for (i, slot) in lut.iter_mut().enumerate() {
        let t = t0 + (t1 - t0) * (i as f32 / 255.0);
        let mut ncomp = 0usize;
        if funcs.len() == 1 {
            ncomp = funcs[0].eval(&[t], &mut comp_buf);
        } else {
            for f in &funcs {
                if ncomp >= comp_buf.len() {
                    break;
                }
                let mut tmp = [0.0f32; 4];
                let got = f.eval(&[t], &mut tmp);
                if got > 0 {
                    comp_buf[ncomp] = tmp[0];
                    ncomp += 1;
                }
            }
        }
        *slot = match cs.eval_to_rgb(&comp_buf[..ncomp]) {
            Some([r, g, bl]) => rgba8(r, g, bl, 255),
            None => 0,
        };
    }

    let kind = if st == 2 && coords_arr.len() >= 4 {
        let (x0, y0) = ctm.transform_point(coords_arr[0], coords_arr[1]);
        let (x1, y1) = ctm.transform_point(coords_arr[2], coords_arr[3]);
        // Fix `axial_nulo`: degenerate zero-length axial shading.
        if (x0 - x1).abs() < 1e-6 && (y0 - y1).abs() < 1e-6 && (!is_pattern || background.is_none())
        {
            return None;
        }
        ShadingKind::Axial {
            x0,
            y0,
            x1,
            y1,
            t0,
            t1,
            extend0,
            extend1,
        }
    } else if st == 3 && coords_arr.len() >= 6 {
        let (x0, y0) = ctm.transform_point(coords_arr[0], coords_arr[1]);
        let (x1, y1) = ctm.transform_point(coords_arr[3], coords_arr[4]);
        let s = ctm.scale_factor();
        ShadingKind::Radial {
            x0,
            y0,
            r0: (coords_arr[2] * s).max(0.0),
            x1,
            y1,
            r1: (coords_arr[5] * s).max(0.0),
            t0,
            t1,
            extend0,
            extend1,
        }
    } else {
        return None;
    };

    let draw = ShadingDraw {
        kind,
        clip_id,
        blend_mode,
        alpha,
        bbox,
        background,
        smask_id,
        lut_idx: 0,
    };
    Some((draw, lut, None))
}

/// MSB-first bit reader for ISO 32000-1 mesh shading streams (Types 4–7).
struct MeshBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> MeshBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 || n > 32 {
            return None;
        }
        while self.bits < n {
            let byte = *self.data.get(self.pos)?;
            self.pos += 1;
            self.acc = (self.acc << 8) | u64::from(byte);
            self.bits += 8;
        }
        let shift = self.bits - n;
        let mask = if n == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << n) - 1
        };
        let val = ((self.acc >> shift) & mask) as u32;
        self.bits = shift;
        let rem_mask = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
        self.acc &= rem_mask;
        Some(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bits & 7;
        if rem != 0 {
            self.bits -= rem;
            let rem_mask = if self.bits == 0 {
                0
            } else {
                (1u64 << self.bits) - 1
            };
            self.acc &= rem_mask;
        }
    }
}

#[inline]
fn decode_mesh_value(raw: u32, bits: u32, dmin: f64, dmax: f64) -> f64 {
    let max_val = if bits == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << bits) - 1
    };
    if max_val == 0 {
        return dmin;
    }
    dmin + (f64::from(raw) * (dmax - dmin)) / (max_val as f64)
}

fn eval_mesh_funcs(funcs: &[PdfFunction], t: f32, out: &mut [f32; 16]) -> usize {
    if funcs.len() == 1 {
        return funcs[0].eval(&[t], out);
    }
    let mut ncomp = 0usize;
    for f in funcs {
        if ncomp >= out.len() {
            break;
        }
        let mut tmp = [0.0f32; 4];
        let got = f.eval(&[t], &mut tmp);
        if got > 0 {
            out[ncomp] = tmp[0];
            ncomp += 1;
        }
    }
    ncomp
}

#[inline]
fn param_to_q16(t: f64, dmin: f64, dmax: f64) -> u32 {
    let u_norm = if dmax != dmin && t.is_finite() {
        ((t - dmin) / (dmax - dmin)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((u_norm * 255.0 * 65536.0 + 0.5).clamp(0.0, f64::from(255u32 << 16))) as i32 as u32
}

#[inline]
fn comps_to_mesh_c(
    comps: &[f64; 16],
    n_stream_comps: usize,
    use_lut: bool,
    cmin0: f64,
    cmax0: f64,
    cs: &ResolvedCs,
) -> u32 {
    if use_lut {
        param_to_q16(comps[0], cmin0, cmax0)
    } else {
        let mut fbuf = [0.0f32; 16];
        for (dst, &src) in fbuf[..n_stream_comps]
            .iter_mut()
            .zip(comps[..n_stream_comps].iter())
        {
            *dst = src as f32;
        }
        match cs.eval_to_rgb(&fbuf[..n_stream_comps]) {
            Some([r, g, bl]) => rgba8(r, g, bl, 255),
            None => rgba8(0, 0, 0, 255),
        }
    }
}

#[derive(Clone, Copy)]
struct MeshVertex {
    x: f32,
    y: f32,
    c: u32,
}

#[derive(Clone, Copy, Default)]
struct PatchPt {
    x: f32,
    y: f32,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn coons_pt(
    p00: PatchPt,
    p01: PatchPt,
    p10: PatchPt,
    p03: PatchPt,
    p30: PatchPt,
    p31: PatchPt,
    p13: PatchPt,
    p33: PatchPt,
) -> PatchPt {
    let inv9 = 1.0f32 / 9.0;
    PatchPt {
        x: (-4.0 * p00.x + 6.0 * (p01.x + p10.x) - 2.0 * (p03.x + p30.x) + 3.0 * (p31.x + p13.x)
            - p33.x)
            * inv9,
        y: (-4.0 * p00.y + 6.0 * (p01.y + p10.y) - 2.0 * (p03.y + p30.y) + 3.0 * (p31.y + p13.y)
            - p33.y)
            * inv9,
    }
}

#[inline]
fn bernstein_cubic(t: f32) -> [f32; 4] {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    [mt2 * mt, 3.0 * mt2 * t, 3.0 * mt * t2, t2 * t]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_mesh_tri(
    tris: &mut Vec<MeshTri>,
    bounds: &mut [f32; 4],
    tri_count: &mut usize,
    x0: f32,
    y0: f32,
    c0: u32,
    x1: f32,
    y1: f32,
    c1: u32,
    x2: f32,
    y2: f32,
    c2: u32,
) -> bool {
    if *tri_count >= MAX_MESH_TRIANGLES {
        return false;
    }
    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
    {
        return true;
    }
    bounds[0] = bounds[0].min(x0).min(x1).min(x2);
    bounds[1] = bounds[1].min(y0).min(y1).min(y2);
    bounds[2] = bounds[2].max(x0).max(x1).max(x2);
    bounds[3] = bounds[3].max(y0).max(y1).max(y2);
    tris.push(MeshTri {
        x: [x0, x1, x2],
        y: [y0, y1, y2],
        c: [c0, c1, c2],
    });
    *tri_count += 1;
    true
}

#[allow(clippy::too_many_arguments)]
fn tessellate_patch(
    tp: &[[PatchPt; 4]; 4],
    corners_c: &[[f64; 16]; 4],
    n_stream_comps: usize,
    use_lut: bool,
    cmin0: f64,
    cmax0: f64,
    cs: &ResolvedCs,
    tris: &mut Vec<MeshTri>,
    bounds: &mut [f32; 4],
    tri_count: &mut usize,
) -> bool {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for row in tp {
        for pt in row {
            if !pt.x.is_finite() || !pt.y.is_finite() {
                return true;
            }
            min_x = min_x.min(pt.x);
            min_y = min_y.min(pt.y);
            max_x = max_x.max(pt.x);
            max_y = max_y.max(pt.y);
        }
    }
    if (max_x - min_x).max(max_y - min_y) < 1e-4 {
        return true;
    }

    let c00 = tp[0][0];
    let c10 = tp[3][0];
    let c11 = tp[3][3];
    let c01 = tp[0][3];

    let mut max_dev = 0.0f32;
    for (v, row) in tp.iter().enumerate() {
        let fv = v as f32 / 3.0;
        let omv = 1.0 - fv;
        for (u, pt) in row.iter().enumerate() {
            if (v == 0 || v == 3) && (u == 0 || u == 3) {
                continue;
            }
            let fu = u as f32 / 3.0;
            let omu = 1.0 - fu;
            let bx = omv * (omu * c00.x + fu * c01.x) + fv * (omu * c10.x + fu * c11.x);
            let by = omv * (omu * c00.y + fu * c01.y) + fv * (omu * c10.y + fu * c11.y);
            let dx = pt.x - bx;
            let dy = pt.y - by;
            let dev = (dx * dx + dy * dy).sqrt();
            if dev > max_dev {
                max_dev = dev;
            }
        }
    }

    if max_dev < 0.05 {
        let col0 = comps_to_mesh_c(&corners_c[0], n_stream_comps, use_lut, cmin0, cmax0, cs);
        let col1 = comps_to_mesh_c(&corners_c[1], n_stream_comps, use_lut, cmin0, cmax0, cs);
        let col2 = comps_to_mesh_c(&corners_c[2], n_stream_comps, use_lut, cmin0, cmax0, cs);
        let col3 = comps_to_mesh_c(&corners_c[3], n_stream_comps, use_lut, cmin0, cmax0, cs);
        if !push_mesh_tri(
            tris, bounds, tri_count, c00.x, c00.y, col0, c10.x, c10.y, col1, c11.x, c11.y, col2,
        ) {
            return false;
        }
        return push_mesh_tri(
            tris, bounds, tri_count, c00.x, c00.y, col0, c11.x, c11.y, col2, c01.x, c01.y, col3,
        );
    }

    let steps = ((max_dev / 0.15).sqrt().ceil() as usize).clamp(4, 16);
    let inv_steps = 1.0f32 / steps as f32;
    let mut basis = [[0.0f32; 4]; 17];
    for (i, slot) in basis.iter_mut().enumerate().take(steps + 1) {
        *slot = bernstein_cubic(i as f32 * inv_steps);
    }

    let mut prev_row = [(0.0f32, 0.0f32, 0u32); 17];
    let mut curr_row = [(0.0f32, 0.0f32, 0u32); 17];
    let mut interp = [0.0f64; 16];

    for (iv, bv) in basis.iter().enumerate().take(steps + 1) {
        let fv = iv as f64 / steps as f64;
        let omv = 1.0 - fv;
        let mut row_cp = [PatchPt::default(); 4];
        for (u, cp) in row_cp.iter_mut().enumerate() {
            cp.x =
                bv[0] * tp[0][u].x + bv[1] * tp[1][u].x + bv[2] * tp[2][u].x + bv[3] * tp[3][u].x;
            cp.y =
                bv[0] * tp[0][u].y + bv[1] * tp[1][u].y + bv[2] * tp[2][u].y + bv[3] * tp[3][u].y;
        }

        for (iu, bu) in basis.iter().enumerate().take(steps + 1) {
            let x = bu[0] * row_cp[0].x
                + bu[1] * row_cp[1].x
                + bu[2] * row_cp[2].x
                + bu[3] * row_cp[3].x;
            let y = bu[0] * row_cp[0].y
                + bu[1] * row_cp[1].y
                + bu[2] * row_cp[2].y
                + bu[3] * row_cp[3].y;

            let fu = iu as f64 / steps as f64;
            let omu = 1.0 - fu;
            let w00 = omv * omu;
            let w10 = fv * omu;
            let w11 = fv * fu;
            let w01 = omv * fu;

            let col = if use_lut {
                let t = w00 * corners_c[0][0]
                    + w10 * corners_c[1][0]
                    + w11 * corners_c[2][0]
                    + w01 * corners_c[3][0];
                param_to_q16(t, cmin0, cmax0)
            } else {
                for (k, slot) in interp[..n_stream_comps].iter_mut().enumerate() {
                    *slot = w00 * corners_c[0][k]
                        + w10 * corners_c[1][k]
                        + w11 * corners_c[2][k]
                        + w01 * corners_c[3][k];
                }
                comps_to_mesh_c(&interp, n_stream_comps, false, cmin0, cmax0, cs)
            };
            curr_row[iu] = (x, y, col);
        }

        if iv > 0 {
            for iu in 1..=steps {
                let p0 = prev_row[iu - 1];
                let p1 = curr_row[iu - 1];
                let p2 = curr_row[iu];
                let p3 = prev_row[iu];
                if !push_mesh_tri(
                    tris, bounds, tri_count, p0.0, p0.1, p0.2, p1.0, p1.1, p1.2, p2.0, p2.1, p2.2,
                ) {
                    return false;
                }
                if !push_mesh_tri(
                    tris, bounds, tri_count, p0.0, p0.1, p0.2, p2.0, p2.1, p2.2, p3.0, p3.1, p3.2,
                ) {
                    return false;
                }
            }
        }
        prev_row[..=steps].copy_from_slice(&curr_row[..=steps]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn parse_mesh_shading_draw<'d, 'a>(
    st: i64,
    dict: &[DictEntry<'a>],
    stm: PdfStream<'a>,
    b: &'a [u8],
    cs: &ResolvedCs,
    mesh_bbox: Option<[f32; 4]>,
    background: Option<u32>,
    ctm: Matrix2D,
    clip_id: u32,
    blend_mode: BlendMode,
    alpha: u8,
    smask_id: u32,
    ctx: &PageCtx<'d, 'a>,
    meshes: &mut MeshSoA,
) -> Option<(ShadingDraw, [u32; 256], Option<ShadingFuncEntry>)>
where
    'd: 'a,
{
    let bpc = PdfObj::dict_get_raw(dict, b, b"BitsPerCoordinate")
        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
        .and_then(|r| r.obj.as_int())
        .unwrap_or(0) as u32;
    if !matches!(bpc, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
        return None;
    }

    let bpp = PdfObj::dict_get_raw(dict, b, b"BitsPerComponent")
        .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
        .and_then(|r| r.obj.as_int())
        .unwrap_or(0) as u32;
    if !matches!(bpp, 1 | 2 | 4 | 8 | 12 | 16) {
        return None;
    }

    let bpf = if st == 5 {
        0
    } else {
        let v = PdfObj::dict_get_raw(dict, b, b"BitsPerFlag")
            .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
            .and_then(|r| r.obj.as_int())
            .unwrap_or(0) as u32;
        if !(1..=8).contains(&v) {
            return None;
        }
        v
    };

    let vpr = if st == 5 {
        let v = PdfObj::dict_get_raw(dict, b, b"VerticesPerRow")
            .and_then(|o| ctx.doc.resolve_obj(o, b, ctx.arena).ok())
            .and_then(|r| r.obj.as_int())
            .unwrap_or(0);
        if !(2..=65_536).contains(&v) {
            return None;
        }
        v as usize
    } else {
        0
    };

    // Optional /Function (single function or array of functions for per-channel evaluation).
    let funcs: Vec<PdfFunction> = if let Some(fn_raw) = PdfObj::dict_get_raw(dict, b, b"Function") {
        let fn_res = ctx.doc.resolve_obj(fn_raw, b, ctx.arena).ok()?;
        match fn_res.obj {
            PdfObj::Array(arr) => {
                let mut list = Vec::with_capacity(arr.len());
                for &elem in arr {
                    list.push(parse_pdf_function(ctx.doc, elem, fn_res.backing, ctx.arena).ok()?);
                }
                list
            }
            _ => vec![parse_pdf_function(ctx.doc, fn_res.obj, fn_res.backing, ctx.arena).ok()?],
        }
    } else {
        Vec::new()
    };
    let has_funcs = !funcs.is_empty();
    let n_stream_comps = if has_funcs {
        1
    } else {
        cs.components().clamp(1, 16)
    };

    let decode_raw = PdfObj::dict_get_raw(dict, b, b"Decode")?;
    let decode_vals = read_f32_vec(ctx.doc, decode_raw, b, ctx.arena).ok()?;
    let need_decode = 4 + 2 * n_stream_comps;
    if decode_vals.len() < need_decode {
        return None;
    }
    let xmin = f64::from(decode_vals[0]);
    let xmax = f64::from(decode_vals[1]);
    let ymin = f64::from(decode_vals[2]);
    let ymax = f64::from(decode_vals[3]);
    if !xmin.is_finite() || !xmax.is_finite() || !ymin.is_finite() || !ymax.is_finite() {
        return None;
    }

    let mut cmin = [0.0f64; 16];
    let mut cmax = [1.0f64; 16];
    for k in 0..n_stream_comps {
        let lo = f64::from(decode_vals[4 + 2 * k]);
        let hi = f64::from(decode_vals[5 + 2 * k]);
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        cmin[k] = lo;
        cmax[k] = hi;
    }

    let use_lut = has_funcs || n_stream_comps == 1;
    let mut lut = [0u32; 256];
    let lut_idx = if use_lut {
        let mut comp_buf = [0.0f32; 16];
        for (i, slot) in lut.iter_mut().enumerate() {
            let t = (cmin[0] + (i as f64 / 255.0) * (cmax[0] - cmin[0])) as f32;
            let rgb = if has_funcs {
                let ncomp = eval_mesh_funcs(&funcs, t, &mut comp_buf);
                cs.eval_to_rgb(&comp_buf[..ncomp])
            } else {
                cs.eval_to_rgb(&[t])
            };
            *slot = match rgb {
                Some([r, g, bl]) => rgba8(r, g, bl, 255),
                None => rgba8(0, 0, 0, 255),
            };
        }
        let idx = u32::try_from(meshes.luts.len()).ok()?;
        meshes.luts.push(lut);
        idx
    } else {
        0
    };

    let data = ctx
        .doc
        .decode_stream(stm, b, ctx.arena, MAX_MESH_STREAM_BYTES)
        .ok()?;
    let mut br = MeshBitReader::new(&data);

    let tri_start = u32::try_from(meshes.tris.len()).ok()?;
    let mut tri_count = 0usize;
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];

    let read_pt = |br: &mut MeshBitReader<'_>| -> Option<PatchPt> {
        let rx = br.read_bits(bpc)?;
        let ry = br.read_bits(bpc)?;
        let x = decode_mesh_value(rx, bpc, xmin, xmax) as f32;
        let y = decode_mesh_value(ry, bpc, ymin, ymax) as f32;
        let (tx, ty) = ctm.transform_point(x, y);
        if !tx.is_finite() || !ty.is_finite() {
            return None;
        }
        Some(PatchPt { x: tx, y: ty })
    };

    let read_comps = |br: &mut MeshBitReader<'_>, dst: &mut [f64; 16]| -> Option<()> {
        for k in 0..n_stream_comps {
            let rc = br.read_bits(bpp)?;
            dst[k] = decode_mesh_value(rc, bpp, cmin[k], cmax[k]);
        }
        Some(())
    };

    let read_vertex = |br: &mut MeshBitReader<'_>| -> Option<MeshVertex> {
        let pt = read_pt(br)?;
        let mut comps = [0.0f64; 16];
        read_comps(br, &mut comps)?;
        br.align_byte();
        let c = comps_to_mesh_c(&comps, n_stream_comps, use_lut, cmin[0], cmax[0], cs);
        Some(MeshVertex {
            x: pt.x,
            y: pt.y,
            c,
        })
    };

    match st {
        4 => {
            // Free-form Gouraud-shaded triangle mesh (ISO 32000-1 §8.7.4.5.5).
            let mut prev = [MeshVertex {
                x: 0.0,
                y: 0.0,
                c: 0,
            }; 3];
            let mut has_prev = false;
            while tri_count < MAX_MESH_TRIANGLES {
                let Some(flag) = br.read_bits(bpf) else {
                    break;
                };
                match flag {
                    0 => {
                        let Some(v0) = read_vertex(&mut br) else {
                            break;
                        };
                        let Some(_f1) = br.read_bits(bpf) else {
                            break;
                        };
                        let Some(v1) = read_vertex(&mut br) else {
                            break;
                        };
                        let Some(_f2) = br.read_bits(bpf) else {
                            break;
                        };
                        let Some(v2) = read_vertex(&mut br) else {
                            break;
                        };
                        if !push_mesh_tri(
                            &mut meshes.tris,
                            &mut bounds,
                            &mut tri_count,
                            v0.x,
                            v0.y,
                            v0.c,
                            v1.x,
                            v1.y,
                            v1.c,
                            v2.x,
                            v2.y,
                            v2.c,
                        ) {
                            break;
                        }
                        prev = [v0, v1, v2];
                        has_prev = true;
                    }
                    1 => {
                        if !has_prev {
                            break;
                        }
                        let Some(v) = read_vertex(&mut br) else {
                            break;
                        };
                        let (a, b_v) = (prev[1], prev[2]);
                        if !push_mesh_tri(
                            &mut meshes.tris,
                            &mut bounds,
                            &mut tri_count,
                            a.x,
                            a.y,
                            a.c,
                            b_v.x,
                            b_v.y,
                            b_v.c,
                            v.x,
                            v.y,
                            v.c,
                        ) {
                            break;
                        }
                        prev = [a, b_v, v];
                    }
                    2 => {
                        if !has_prev {
                            break;
                        }
                        let Some(v) = read_vertex(&mut br) else {
                            break;
                        };
                        let (a, b_v) = (prev[0], prev[2]);
                        if !push_mesh_tri(
                            &mut meshes.tris,
                            &mut bounds,
                            &mut tri_count,
                            a.x,
                            a.y,
                            a.c,
                            b_v.x,
                            b_v.y,
                            b_v.c,
                            v.x,
                            v.y,
                            v.c,
                        ) {
                            break;
                        }
                        prev = [a, b_v, v];
                    }
                    _ => break,
                }
            }
        }
        5 => {
            // Lattice-form Gouraud-shaded triangle mesh (ISO 32000-1 §8.7.4.5.6).
            let mut prev_row = Vec::with_capacity(vpr);
            let mut curr_row = Vec::with_capacity(vpr);
            for _ in 0..vpr {
                let Some(v) = read_vertex(&mut br) else {
                    break;
                };
                prev_row.push(v);
            }
            if prev_row.len() == vpr {
                'rows: while tri_count < MAX_MESH_TRIANGLES {
                    curr_row.clear();
                    for _ in 0..vpr {
                        let Some(v) = read_vertex(&mut br) else {
                            break 'rows;
                        };
                        curr_row.push(v);
                    }
                    for j in 0..(vpr - 1) {
                        let a = prev_row[j];
                        let b_v = prev_row[j + 1];
                        let c_v = curr_row[j];
                        let d_v = curr_row[j + 1];
                        if !push_mesh_tri(
                            &mut meshes.tris,
                            &mut bounds,
                            &mut tri_count,
                            a.x,
                            a.y,
                            a.c,
                            b_v.x,
                            b_v.y,
                            b_v.c,
                            c_v.x,
                            c_v.y,
                            c_v.c,
                        ) {
                            break 'rows;
                        }
                        if !push_mesh_tri(
                            &mut meshes.tris,
                            &mut bounds,
                            &mut tri_count,
                            b_v.x,
                            b_v.y,
                            b_v.c,
                            d_v.x,
                            d_v.y,
                            d_v.c,
                            c_v.x,
                            c_v.y,
                            c_v.c,
                        ) {
                            break 'rows;
                        }
                    }
                    core::mem::swap(&mut prev_row, &mut curr_row);
                }
            }
        }
        6 | 7 => {
            // Coons (Type 6) / Tensor-Product (Type 7) Patch Mesh (ISO 32000-1 §8.7.4.5.7–8).
            let total_pts = if st == 6 { 12usize } else { 16usize };
            let mut prev_p = [PatchPt::default(); 16];
            let mut prev_c = [[0.0f64; 16]; 4];
            let mut has_prev = false;

            while tri_count < MAX_MESH_TRIANGLES {
                let Some(flag) = br.read_bits(bpf) else {
                    break;
                };
                let mut p = [PatchPt::default(); 16];
                let mut c = [[0.0f64; 16]; 4];

                let ok = match flag {
                    0 => {
                        let mut valid = true;
                        for slot in p.iter_mut().take(total_pts) {
                            match read_pt(&mut br) {
                                Some(pt) => *slot = pt,
                                None => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        if valid {
                            for col in &mut c {
                                if read_comps(&mut br, col).is_none() {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        valid
                    }
                    1..=3 if has_prev => {
                        match flag {
                            1 => {
                                p[0] = prev_p[3];
                                p[1] = prev_p[4];
                                p[2] = prev_p[5];
                                p[3] = prev_p[6];
                                c[0] = prev_c[1];
                                c[1] = prev_c[2];
                            }
                            2 => {
                                p[0] = prev_p[6];
                                p[1] = prev_p[7];
                                p[2] = prev_p[8];
                                p[3] = prev_p[9];
                                c[0] = prev_c[2];
                                c[1] = prev_c[3];
                            }
                            _ => {
                                p[0] = prev_p[9];
                                p[1] = prev_p[10];
                                p[2] = prev_p[11];
                                p[3] = prev_p[0];
                                c[0] = prev_c[3];
                                c[1] = prev_c[0];
                            }
                        }
                        let mut valid = true;
                        for slot in p.iter_mut().take(total_pts).skip(4) {
                            match read_pt(&mut br) {
                                Some(pt) => *slot = pt,
                                None => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        if valid {
                            for col in c.iter_mut().skip(2) {
                                if read_comps(&mut br, col).is_none() {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        valid
                    }
                    _ => false,
                };
                if !ok {
                    break;
                }
                br.align_byte();

                prev_p = p;
                prev_c = c;
                has_prev = true;

                let mut tp = [[PatchPt::default(); 4]; 4];
                // Shared boundary mapping (ISO 32000-1 Fig. 74 & Fig. 76).
                tp[0][0] = p[0];
                tp[1][0] = p[1];
                tp[2][0] = p[2];
                tp[3][0] = p[3];
                tp[3][1] = p[4];
                tp[3][2] = p[5];
                tp[3][3] = p[6];
                tp[2][3] = p[7];
                tp[1][3] = p[8];
                tp[0][3] = p[9];
                tp[0][2] = p[10];
                tp[0][1] = p[11];

                if st == 6 {
                    tp[1][1] = coons_pt(
                        tp[0][0], tp[0][1], tp[1][0], tp[0][3], tp[3][0], tp[3][1], tp[1][3],
                        tp[3][3],
                    );
                    tp[1][2] = coons_pt(
                        tp[0][3], tp[0][2], tp[1][3], tp[0][0], tp[3][3], tp[3][2], tp[1][0],
                        tp[3][0],
                    );
                    tp[2][1] = coons_pt(
                        tp[3][0], tp[3][1], tp[2][0], tp[3][3], tp[0][0], tp[0][1], tp[2][3],
                        tp[0][3],
                    );
                    tp[2][2] = coons_pt(
                        tp[3][3], tp[3][2], tp[2][3], tp[3][0], tp[0][3], tp[0][2], tp[2][0],
                        tp[0][0],
                    );
                } else {
                    tp[1][1] = p[12];
                    tp[2][1] = p[13];
                    tp[2][2] = p[14];
                    tp[1][2] = p[15];
                }

                if !tessellate_patch(
                    &tp,
                    &c,
                    n_stream_comps,
                    use_lut,
                    cmin[0],
                    cmax[0],
                    cs,
                    &mut meshes.tris,
                    &mut bounds,
                    &mut tri_count,
                ) {
                    break;
                }
            }
        }
        _ => return None,
    }

    if tri_count == 0
        || !bounds[0].is_finite()
        || !bounds[1].is_finite()
        || !bounds[2].is_finite()
        || !bounds[3].is_finite()
    {
        return None;
    }

    let mesh_draw = MeshDraw {
        tri_start,
        tri_count: u32::try_from(tri_count).ok()?,
        lut_idx,
        use_lut,
        clip_id,
        smask_id,
        blend_mode,
        alpha: alpha as f32 / 255.0,
        bbox: bounds,
        background,
        mesh_bbox,
    };
    let mesh_idx = meshes.push_draw(mesh_draw);
    let draw = ShadingDraw {
        kind: ShadingKind::Mesh { mesh_idx },
        clip_id,
        blend_mode,
        alpha,
        bbox: Some(bounds),
        background,
        smask_id,
        lut_idx: 0,
    };
    Some((draw, lut, None))
}

fn append_outline_to_path(
    segs: &[OutlineSeg],
    inv_upem: f32,
    trm: Matrix2D,
    verbs: &mut Vec<u8>,
    coords: &mut Vec<f32>,
) {
    let mut cur = (0.0f32, 0.0f32);
    for &seg in segs {
        match seg {
            OutlineSeg::MoveTo(x, y) => {
                let (tx, ty) = trm.transform_point(x * inv_upem, y * inv_upem);
                verbs.push(VERB_MOVE);
                coords.extend_from_slice(&[tx, ty]);
                cur = (tx, ty);
            }
            OutlineSeg::LineTo(x, y) => {
                let (tx, ty) = trm.transform_point(x * inv_upem, y * inv_upem);
                verbs.push(VERB_LINE);
                coords.extend_from_slice(&[tx, ty]);
                cur = (tx, ty);
            }
            OutlineSeg::QuadTo(cx, cy, x, y) => {
                let (qx, qy) = trm.transform_point(cx * inv_upem, cy * inv_upem);
                let (tx, ty) = trm.transform_point(x * inv_upem, y * inv_upem);
                let c1x = cur.0 + (2.0 / 3.0) * (qx - cur.0);
                let c1y = cur.1 + (2.0 / 3.0) * (qy - cur.1);
                let c2x = tx + (2.0 / 3.0) * (qx - tx);
                let c2y = ty + (2.0 / 3.0) * (qy - ty);
                verbs.push(VERB_CUBIC);
                coords.extend_from_slice(&[c1x, c1y, c2x, c2y, tx, ty]);
                cur = (tx, ty);
            }
            OutlineSeg::CubicTo(x1, y1, x2, y2, x3, y3) => {
                let (t1x, t1y) = trm.transform_point(x1 * inv_upem, y1 * inv_upem);
                let (t2x, t2y) = trm.transform_point(x2 * inv_upem, y2 * inv_upem);
                let (t3x, t3y) = trm.transform_point(x3 * inv_upem, y3 * inv_upem);
                verbs.push(VERB_CUBIC);
                coords.extend_from_slice(&[t1x, t1y, t2x, t2y, t3x, t3y]);
                cur = (t3x, t3y);
            }
            OutlineSeg::Close => {
                verbs.push(VERB_CLOSE);
            }
        }
    }
}

fn parse_catalog_ocg_states<'d>(doc: &PdfDoc<'d>, arena: &PageArena) -> Vec<(u32, bool)> {
    let Ok(cat) = doc.catalog(arena) else {
        return Vec::new();
    };
    let Some(cat_dict) = cat.obj.as_dict() else {
        return Vec::new();
    };
    let Some(oc_raw) = PdfObj::dict_get_raw(cat_dict, cat.backing, b"OCProperties") else {
        return Vec::new();
    };
    let Ok(oc_res) = doc.resolve_obj(oc_raw, cat.backing, arena) else {
        return Vec::new();
    };
    let Some(oc_dict) = oc_res.obj.as_dict() else {
        return Vec::new();
    };
    let ob = oc_res.backing;

    let mut states: Vec<(u32, bool)> = Vec::new();
    if let Some(arr_raw) = PdfObj::dict_get_raw(oc_dict, ob, b"OCGs")
        && let Ok(arr_res) = doc.resolve_obj(arr_raw, ob, arena)
        && let Some(arr) = arr_res.obj.as_array()
    {
        for &elem in arr {
            if let Some(r) = elem.as_ref() {
                states.push((r.num, true));
            }
        }
    }
    states.sort_unstable_by_key(|&(n, _)| n);
    states.dedup_by_key(|e| e.0);

    let set_state = |states: &mut Vec<(u32, bool)>, num: u32, vis: bool| match states
        .binary_search_by_key(&num, |&(n, _)| n)
    {
        Ok(i) => states[i].1 = vis,
        Err(i) => states.insert(i, (num, vis)),
    };

    if let Some(d_raw) = PdfObj::dict_get_raw(oc_dict, ob, b"D")
        && let Ok(d_res) = doc.resolve_obj(d_raw, ob, arena)
        && let Some(d_dict) = d_res.obj.as_dict()
    {
        let db = d_res.backing;
        let base_on = PdfObj::dict_get_raw(d_dict, db, b"BaseState")
            .and_then(|o| doc.resolve_obj(o, db, arena).ok())
            .and_then(|r| r.obj.as_name(r.backing))
            != Some(b"OFF");
        for slot in &mut states {
            slot.1 = base_on;
        }
        if let Some(on_raw) = PdfObj::dict_get_raw(d_dict, db, b"ON")
            && let Ok(on_res) = doc.resolve_obj(on_raw, db, arena)
            && let Some(arr) = on_res.obj.as_array()
        {
            for &elem in arr {
                if let Some(r) = elem.as_ref() {
                    set_state(&mut states, r.num, true);
                }
            }
        }
        if let Some(off_raw) = PdfObj::dict_get_raw(d_dict, db, b"OFF")
            && let Ok(off_res) = doc.resolve_obj(off_raw, db, arena)
            && let Some(arr) = off_res.obj.as_array()
        {
            for &elem in arr {
                if let Some(r) = elem.as_ref() {
                    set_state(&mut states, r.num, false);
                }
            }
        }
    }

    states
}

#[inline]
fn lookup_ocg_state(ocg_states: &[(u32, bool)], obj_num: u32) -> bool {
    match ocg_states.binary_search_by_key(&obj_num, |&(n, _)| n) {
        Ok(i) => ocg_states[i].1,
        Err(_) => true,
    }
}

fn eval_oc_visible<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
    ocg_states: &[(u32, bool)],
    depth: u32,
) -> bool
where
    'd: 'a,
{
    if depth > MAX_OC_VE_DEPTH {
        return true;
    }
    let orig_ref = obj.as_ref();
    let Ok(res) = doc.resolve_obj(obj, backing, arena) else {
        return orig_ref.is_none_or(|r| lookup_ocg_state(ocg_states, r.num));
    };
    let Some(dict) = res.obj.as_dict() else {
        return orig_ref.is_none_or(|r| lookup_ocg_state(ocg_states, r.num));
    };
    let b = res.backing;
    let ty = PdfObj::dict_get_raw(dict, b, b"Type")
        .and_then(|o| doc.resolve_obj(o, b, arena).ok())
        .and_then(|r| r.obj.as_name(r.backing));

    let is_ocmd = ty == Some(b"OCMD")
        || PdfObj::dict_get_raw(dict, b, b"VE").is_some()
        || PdfObj::dict_get_raw(dict, b, b"OCGs").is_some()
        || PdfObj::dict_get_raw(dict, b, b"P").is_some();

    if !is_ocmd {
        return orig_ref.is_none_or(|r| lookup_ocg_state(ocg_states, r.num));
    }

    if let Some(ve_raw) = PdfObj::dict_get_raw(dict, b, b"VE")
        && let Ok(ve_res) = doc.resolve_obj(ve_raw, b, arena)
        && let Some(ve_arr) = ve_res.obj.as_array()
    {
        return eval_oc_ve(doc, ve_arr, ve_res.backing, arena, ocg_states, depth + 1);
    }

    let mut vals = Vec::new();
    if let Some(ocgs_raw) = PdfObj::dict_get_raw(dict, b, b"OCGs") {
        if let Some(r) = ocgs_raw.as_ref() {
            vals.push(lookup_ocg_state(ocg_states, r.num));
        } else if let Ok(ocgs_res) = doc.resolve_obj(ocgs_raw, b, arena) {
            if let Some(arr) = ocgs_res.obj.as_array() {
                for &elem in arr {
                    if let Some(r) = elem.as_ref() {
                        vals.push(lookup_ocg_state(ocg_states, r.num));
                    } else if matches!(elem, PdfObj::Dict(_)) {
                        vals.push(eval_oc_visible(
                            doc,
                            elem,
                            ocgs_res.backing,
                            arena,
                            ocg_states,
                            depth + 1,
                        ));
                    }
                }
            } else if matches!(ocgs_res.obj, PdfObj::Dict(_)) {
                vals.push(eval_oc_visible(
                    doc,
                    ocgs_res.obj,
                    ocgs_res.backing,
                    arena,
                    ocg_states,
                    depth + 1,
                ));
            }
        }
    }
    if vals.is_empty() {
        return true;
    }

    let policy = PdfObj::dict_get_raw(dict, b, b"P")
        .and_then(|o| doc.resolve_obj(o, b, arena).ok())
        .and_then(|r| r.obj.as_name(r.backing))
        .unwrap_or(b"AnyOn");
    match policy {
        b"AllOn" => vals.iter().all(|&v| v),
        b"AnyOn" => vals.iter().any(|&v| v),
        b"AnyOff" => vals.iter().any(|&v| !v),
        b"AllOff" => vals.iter().all(|&v| !v),
        _ => vals.iter().any(|&v| v),
    }
}

fn eval_oc_ve<'d, 'a>(
    doc: &PdfDoc<'d>,
    arr: &[PdfObj<'a>],
    backing: &'a [u8],
    arena: &'a PageArena,
    ocg_states: &[(u32, bool)],
    depth: u32,
) -> bool
where
    'd: 'a,
{
    if depth > MAX_OC_VE_DEPTH || arr.is_empty() {
        return true;
    }
    let Ok(op_res) = doc.resolve_obj(arr[0], backing, arena) else {
        return true;
    };
    let Some(op) = op_res.obj.as_name(op_res.backing) else {
        return true;
    };
    let eval_item = |item: PdfObj<'a>| -> bool {
        if let Some(sub_arr) = item.as_array() {
            eval_oc_ve(doc, sub_arr, backing, arena, ocg_states, depth + 1)
        } else if let Ok(r) = doc.resolve_obj(item, backing, arena) {
            if let Some(sub_arr) = r.obj.as_array() {
                eval_oc_ve(doc, sub_arr, r.backing, arena, ocg_states, depth + 1)
            } else {
                eval_oc_visible(doc, item, backing, arena, ocg_states, depth + 1)
            }
        } else {
            true
        }
    };
    match op {
        b"Not" => arr.get(1).is_none_or(|&it| !eval_item(it)),
        b"And" => arr[1..].iter().all(|&it| eval_item(it)),
        b"Or" => arr[1..].iter().any(|&it| eval_item(it)),
        _ => true,
    }
}

fn eval_inline_oc_visible<'d>(
    _doc: &PdfDoc<'d>,
    dict_bytes: &[u8],
    _arena: &PageArena,
    ocg_states: &[(u32, bool)],
) -> bool {
    // Minimal inline OCMD policy parser for `/OC << /Type /OCMD /OCGs [...] /P /... >> BDC`.
    let mut lexer = SimdLexer::new(dict_bytes);
    let mut policy: &[u8] = b"AnyOn";
    let mut ocg_vals: Vec<bool> = Vec::new();
    let mut cur_key: &[u8] = &[];
    let mut in_dict = false;
    while let Ok(Some(tok)) = lexer.next_token() {
        match tok {
            Token::DictStart => in_dict = true,
            Token::DictEnd => break,
            Token::Name(sp) if in_dict => {
                let nm = sp.as_bytes(dict_bytes).unwrap_or(&[]);
                if cur_key.is_empty() {
                    cur_key = nm;
                } else {
                    if cur_key == b"P" {
                        policy = nm;
                    }
                    cur_key = &[];
                }
            }
            Token::Int(n) if cur_key == b"OCGs" => {
                if n > 0 {
                    ocg_vals.push(lookup_ocg_state(ocg_states, n as u32));
                }
            }
            Token::Keyword(kw) if kw.as_bytes(dict_bytes) == Some(b"R") => {}
            Token::ArrayEnd => cur_key = &[],
            _ => {}
        }
    }
    if ocg_vals.is_empty() {
        return true;
    }
    match policy {
        b"AllOn" => ocg_vals.iter().all(|&v| v),
        b"AnyOn" => ocg_vals.iter().any(|&v| v),
        b"AnyOff" => ocg_vals.iter().any(|&v| !v),
        b"AllOff" => ocg_vals.iter().all(|&v| !v),
        _ => ocg_vals.iter().any(|&v| v),
    }
}

fn find_jpeg_end(data: &[u8]) -> Option<usize> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 1 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            return None;
        }
        let marker = data[i];
        i += 1;
        match marker {
            0xD9 => return Some(i), // EOI
            0x00 | 0x01 | 0xD0..=0xD7 => continue,
            0xDA => {
                // Start of Scan: skip header then scan entropy data until unstuffed 0xFF != RSTm.
                if i + 2 > data.len() {
                    return None;
                }
                let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                i = i.checked_add(seg_len)?;
                while i + 1 < data.len() {
                    if data[i] == 0xFF {
                        let next = data[i + 1];
                        if next == 0x00 || (0xD0..=0xD7).contains(&next) || next == 0xFF {
                            i += if next == 0xFF { 1 } else { 2 };
                            continue;
                        }
                        if next == 0xD9 {
                            return Some(i + 2);
                        }
                        break;
                    }
                    i += 1;
                }
            }
            _ => {
                if i + 2 > data.len() {
                    return None;
                }
                let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                if seg_len < 2 {
                    return None;
                }
                i = i.checked_add(seg_len)?;
            }
        }
    }
    None
}

fn run_length_consumed_len(data: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < data.len() {
        let b = data[i];
        i += 1;
        if b == 128 {
            return Some(i);
        } else if b < 128 {
            i = i.checked_add(usize::from(b) + 1)?;
        } else {
            i = i.checked_add(1)?;
        }
    }
    None
}

fn intern_font_entry_in(root_fonts: &mut Vec<FontEntry>, entry: &FontEntry) -> u16 {
    let name = entry.name_bytes();
    let obj_ref = entry.obj_ref;
    let bf = entry.base_font_bytes();
    for (idx, existing) in root_fonts.iter().enumerate() {
        if existing.name_bytes() == name
            && (existing.obj_ref == obj_ref || (obj_ref.is_none() && bf.is_empty()))
            && (bf.is_empty() || existing.base_font_bytes() == bf)
        {
            return u16::try_from(idx).unwrap_or(u16::MAX);
        }
    }
    if let Ok(id) = u16::try_from(root_fonts.len()) {
        root_fonts.push(*entry);
        id
    } else {
        u16::MAX
    }
}

fn hoist_child_fonts(child_dl: &mut DisplayList, root_fonts: &mut Vec<FontEntry>, depth: u32) {
    if depth >= MAX_FONT_HOIST_DEPTH {
        return;
    }
    if !child_dl.fonts.is_empty() {
        let mut remap = vec![u16::MAX; child_dl.fonts.len()];
        for (old_id, entry) in child_dl.fonts.iter().enumerate() {
            remap[old_id] = intern_font_entry_in(root_fonts, entry);
        }
        for fid in &mut child_dl.glyphs.font_id {
            if let Some(&new_id) = remap.get(usize::from(*fid)) {
                *fid = new_id;
            }
        }
        child_dl.fonts.clear();
    }
    for pat in &mut child_dl.patterns {
        if let CompiledPattern::Tiling { cell_dl, .. } = pat {
            hoist_child_fonts(cell_dl, root_fonts, depth + 1);
        }
    }
    for sm in &mut child_dl.soft_masks {
        hoist_child_fonts(&mut sm.group_dl, root_fonts, depth + 1);
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_inline_pixels_downsampled(
    raw: &[u8],
    src_w: u32,
    src_h: u32,
    step: u32,
    bpc: u8,
    cs: &ResolvedCs,
    image_mask: bool,
    mask_color: u32,
    decode: &[f32],
) -> Vec<u32> {
    let w = src_w as usize;
    let h = src_h as usize;
    let step_u = step.max(1) as usize;
    let dw = src_w.div_ceil(step.max(1)) as usize;
    let dh = src_h.div_ceil(step.max(1)) as usize;
    let mut pixels = vec![0u32; dw.saturating_mul(dh)];
    let mut row_acc = vec![[0u32; 5]; dw];
    let n_comps = if image_mask { 1 } else { cs.components() };
    let bpc_usize = bpc as usize;
    let row_bytes = w
        .saturating_mul(n_comps)
        .saturating_mul(bpc_usize)
        .div_ceil(8);
    let max_val = ((1u32 << bpc_usize.min(16)) - 1) as f32;
    let [mr, mg, mb, ma] = mask_color.to_le_bytes();
    let mask_invert = decode.len() >= 2 && decode[0] > decode[1];
    let mut comp_buf = [0.0f32; 8];

    for dy in 0..dh {
        row_acc.fill([0; 5]);
        let y0 = dy * step_u;
        let y1 = (y0 + step_u).min(h);
        for y in y0..y1 {
            let row_start = y.saturating_mul(row_bytes);
            if row_start >= raw.len() {
                break;
            }
            let row = &raw[row_start..(row_start + row_bytes).min(raw.len())];
            let mut bit_pos = 0usize;
            for x in 0..w {
                let dx = x / step_u;
                let (r, g, b, a) = if image_mask {
                    let byte_idx = bit_pos / 8;
                    let shift = 7 - (bit_pos % 8);
                    let bit = row.get(byte_idx).map_or(0, |&bv| (bv >> shift) & 1);
                    bit_pos += 1;
                    let paint = if mask_invert { bit == 1 } else { bit == 0 };
                    if paint {
                        (mr as u32, mg as u32, mb as u32, ma as u32)
                    } else {
                        (0, 0, 0, 0)
                    }
                } else {
                    for (c, slot) in comp_buf.iter_mut().enumerate().take(n_comps.min(8)) {
                        let sample = read_bits_be(row, bit_pos, bpc_usize) as f32;
                        bit_pos += bpc_usize;
                        let t = if max_val > 0.0 { sample / max_val } else { 0.0 };
                        let d_idx = c * 2;
                        if d_idx + 1 < decode.len() {
                            *slot = decode[d_idx] + t * (decode[d_idx + 1] - decode[d_idx]);
                        } else if matches!(cs, ResolvedCs::Indexed { .. }) {
                            *slot = sample;
                        } else {
                            *slot = t;
                        }
                    }
                    match cs.eval_to_rgb(&comp_buf[..n_comps.min(8)]) {
                        Some([rv, gv, bv]) => (rv as u32, gv as u32, bv as u32, 255),
                        None => (0, 0, 0, 0),
                    }
                };
                row_acc[dx][0] = row_acc[dx][0].saturating_add(r);
                row_acc[dx][1] = row_acc[dx][1].saturating_add(g);
                row_acc[dx][2] = row_acc[dx][2].saturating_add(b);
                row_acc[dx][3] = row_acc[dx][3].saturating_add(a);
                row_acc[dx][4] = row_acc[dx][4].saturating_add(1);
            }
        }
        let dst_row = dy * dw;
        for (dx, acc) in row_acc.iter().enumerate() {
            let cnt = acc[4];
            if let (Some(r), Some(g), Some(b), Some(a)) = (
                acc[0].checked_div(cnt),
                acc[1].checked_div(cnt),
                acc[2].checked_div(cnt),
                acc[3].checked_div(cnt),
            ) {
                pixels[dst_row + dx] = rgba8(r as u8, g as u8, b as u8, a as u8);
            }
        }
    }
    pixels
}

fn find_ei_marker(data: &[u8], start: usize) -> Option<usize> {
    let mut p = start;
    while p + 2 <= data.len() {
        if data[p] == b'E'
            && data[p + 1] == b'I'
            && (p == 0 || is_pdf_ws(data[p - 1]))
            && (p + 2 == data.len() || is_ws_or_delim(data[p + 2]))
        {
            return Some(p);
        }
        p += 1;
    }
    None
}

fn decode_inline_filter(
    name: &[u8],
    input: &[u8],
    predictor: Option<PredictorParams>,
    lzw_params: LzwParams,
    ccitt_params: CcittParams,
    expected_len: usize,
) -> Result<Vec<u8>, PdfError> {
    match name {
        b"Fl" | b"FlateDecode" => {
            crate::inflate::decode_flate_stream(input, predictor, 64 * 1024 * 1024)
        }
        b"AHx" | b"ASCIIHexDecode" => crate::inflate::decode_ascii_hex(input, 64 * 1024 * 1024),
        b"A85" | b"ASCII85Decode" => crate::inflate::decode_ascii85(input, 64 * 1024 * 1024),
        b"RL" | b"RunLengthDecode" => crate::inflate::decode_run_length(input, 64 * 1024 * 1024),
        b"LZW" | b"LZWDecode" => crate::inflate::decode_lzw(
            input,
            lzw_params.early_change,
            lzw_params.predictor,
            64 * 1024 * 1024,
        ),
        b"CCF" | b"CCITTFaxDecode" => {
            let max_out = expected_len.clamp(1, 64 * 1024 * 1024);
            crate::inflate::decode_ccitt_fax(input, ccitt_params, max_out)
        }
        _ => Err(PdfError::UnsupportedFilter),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_inline_pixels(
    raw: &[u8],
    width: u32,
    height: u32,
    bpc: u8,
    cs: &ResolvedCs,
    image_mask: bool,
    mask_color: u32,
    decode: &[f32],
) -> Vec<u32> {
    let w = width as usize;
    let h = height as usize;
    let mut pixels = vec![0u32; w.saturating_mul(h)];
    let n_comps = if image_mask { 1 } else { cs.components() };
    let bpc_usize = bpc as usize;
    let row_bytes = w
        .saturating_mul(n_comps)
        .saturating_mul(bpc_usize)
        .div_ceil(8);
    let max_val = ((1u32 << bpc_usize.min(16)) - 1) as f32;
    let [mr, mg, mb, ma] = mask_color.to_le_bytes();
    let mask_rgba = rgba8(mr, mg, mb, ma);
    let mask_invert = decode.len() >= 2 && decode[0] > decode[1];

    let mut comp_buf = [0.0f32; 8];
    for y in 0..h {
        let row_start = y.saturating_mul(row_bytes);
        if row_start >= raw.len() {
            break;
        }
        let row = &raw[row_start..(row_start + row_bytes).min(raw.len())];
        let mut bit_pos = 0usize;
        for x in 0..w {
            if image_mask {
                let byte_idx = bit_pos / 8;
                let shift = 7 - (bit_pos % 8);
                let bit = row.get(byte_idx).map_or(0, |&b| (b >> shift) & 1);
                bit_pos += 1;
                let paint = if mask_invert { bit == 1 } else { bit == 0 };
                pixels[y * w + x] = if paint { mask_rgba } else { 0 };
                continue;
            }
            for (c, slot) in comp_buf.iter_mut().enumerate().take(n_comps.min(8)) {
                let sample = read_bits_be(row, bit_pos, bpc_usize) as f32;
                bit_pos += bpc_usize;
                let t = if max_val > 0.0 { sample / max_val } else { 0.0 };
                let d_idx = c * 2;
                if d_idx + 1 < decode.len() {
                    *slot = decode[d_idx] + t * (decode[d_idx + 1] - decode[d_idx]);
                } else if matches!(cs, ResolvedCs::Indexed { .. }) {
                    *slot = sample;
                } else {
                    *slot = t;
                }
            }
            pixels[y * w + x] = match cs.eval_to_rgb(&comp_buf[..n_comps.min(8)]) {
                Some([r, g, b]) => rgba8(r, g, b, 255),
                None => 0,
            };
        }
    }
    pixels
}

#[inline]
fn read_bits_be(row: &[u8], bit_pos: usize, bits: usize) -> u32 {
    let mut val = 0u32;
    for i in 0..bits {
        let bp = bit_pos + i;
        let b = row.get(bp / 8).copied().unwrap_or(0);
        let bit = (b >> (7 - (bp % 8))) & 1;
        val = (val << 1) | u32::from(bit);
    }
    val
}

#[inline]
fn set_color_alpha(color: u32, alpha: f32) -> u32 {
    let [r, g, b, _] = color.to_le_bytes();
    let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    rgba8(r, g, b, a)
}

#[inline]
fn parse_colorspace_name(name: &[u8]) -> Option<ColorSpaceKind> {
    match name {
        b"DeviceGray" => Some(ColorSpaceKind::Gray),
        b"DeviceRGB" => Some(ColorSpaceKind::Rgb),
        b"DeviceCMYK" => Some(ColorSpaceKind::Cmyk),
        _ => None,
    }
}

fn read_f32_vec<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
) -> Result<Vec<f32>, PdfError>
where
    'd: 'a,
{
    let res = doc.resolve_obj(obj, backing, arena)?;
    let arr = res.obj.as_array().ok_or(PdfError::InvalidContentStream)?;
    let mut out = Vec::with_capacity(arr.len());
    for &elem in arr {
        let er = doc.resolve_obj(elem, res.backing, arena)?;
        let v = er.obj.as_f64().ok_or(PdfError::InvalidContentStream)? as f32;
        if !v.is_finite() {
            return Err(PdfError::InvalidContentStream);
        }
        out.push(v);
    }
    Ok(out)
}

fn initial_cs_comps(cs: &ResolvedCs, out: &mut [f32]) -> usize {
    match cs {
        ResolvedCs::Separation { .. } => {
            out[0] = 1.0;
            1
        }
        ResolvedCs::DeviceN { func, .. } => {
            let n = func.input_count().clamp(1, out.len());
            for slot in &mut out[..n] {
                *slot = 1.0;
            }
            n
        }
        _ => {
            let n = cs.components().min(out.len());
            out[..n].fill(0.0);
            n
        }
    }
}

pub(crate) fn parse_pdf_colorspace<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
    depth: u32,
) -> Option<ResolvedCs>
where
    'd: 'a,
{
    if depth > 8 {
        return None;
    }
    let res = doc.resolve_obj(obj, backing, arena).ok()?;
    match res.obj {
        PdfObj::Name(sp) => match sp.as_bytes(res.backing)? {
            b"DeviceGray" | b"G" | b"CalGray" => Some(ResolvedCs::Gray),
            b"DeviceRGB" | b"RGB" | b"CalRGB" => Some(ResolvedCs::Rgb),
            b"DeviceCMYK" | b"CMYK" => Some(ResolvedCs::Cmyk),
            _ => None,
        },
        PdfObj::Array(arr) if !arr.is_empty() => {
            let tag_r = doc.resolve_obj(arr[0], res.backing, arena).ok()?;
            let tag = tag_r.obj.as_name(tag_r.backing)?;
            match tag {
                b"CalGray" => Some(ResolvedCs::Gray),
                b"CalRGB" => Some(ResolvedCs::Rgb),
                b"ICCBased" if arr.len() >= 2 => {
                    let sr = doc.resolve_obj(arr[1], res.backing, arena).ok()?;
                    let stm = sr.obj.as_stream()?;
                    let n = PdfObj::dict_get_raw(stm.dict, sr.backing, b"N")
                        .and_then(|o| doc.resolve_obj(o, sr.backing, arena).ok())
                        .and_then(|r| r.obj.as_int())
                        .unwrap_or(3);
                    match n {
                        1 => Some(ResolvedCs::Gray),
                        4 => Some(ResolvedCs::Cmyk),
                        _ => Some(ResolvedCs::Rgb),
                    }
                }
                b"Lab" if arr.len() >= 2 => {
                    let dr = doc.resolve_obj(arr[1], res.backing, arena).ok()?;
                    let dict = dr.obj.as_dict()?;
                    let mut wp = [0.9505f32, 1.0, 1.0890];
                    if let Some(wpr) = PdfObj::dict_get_raw(dict, dr.backing, b"WhitePoint")
                        && let Ok(v) = read_f32_vec(doc, wpr, dr.backing, arena)
                        && v.len() == 3
                    {
                        wp = [v[0], v[1], v[2]];
                    }
                    let mut range = [-100.0f32, 100.0, -100.0, 100.0];
                    if let Some(rr) = PdfObj::dict_get_raw(dict, dr.backing, b"Range")
                        && let Ok(v) = read_f32_vec(doc, rr, dr.backing, arena)
                        && v.len() == 4
                    {
                        range = [v[0], v[1], v[2], v[3]];
                    }
                    Some(ResolvedCs::Lab { wp, range })
                }
                b"Indexed" | b"I" if arr.len() >= 4 => {
                    let base = Box::new(parse_pdf_colorspace(
                        doc,
                        arr[1],
                        res.backing,
                        arena,
                        depth + 1,
                    )?);
                    let hival = doc
                        .resolve_obj(arr[2], res.backing, arena)
                        .ok()?
                        .obj
                        .as_int()?
                        .clamp(0, 255) as u8;
                    let lookup_r = doc.resolve_obj(arr[3], res.backing, arena).ok()?;
                    let palette = match lookup_r.obj {
                        PdfObj::Stream(stm) => doc
                            .decode_stream(stm, lookup_r.backing, arena, 64 * 1024)
                            .ok()?,
                        PdfObj::LitString(sp) => {
                            let mut v = Vec::new();
                            decode_lit_string(sp.as_bytes(lookup_r.backing)?, &mut v);
                            v
                        }
                        PdfObj::HexString(sp) => {
                            let mut v = Vec::new();
                            decode_hex_string(sp.as_bytes(lookup_r.backing)?, &mut v);
                            v
                        }
                        PdfObj::DecryptedBytes(bytes) => bytes.to_vec(),
                        _ => return None,
                    };
                    Some(ResolvedCs::Indexed {
                        base,
                        hival,
                        palette,
                    })
                }
                b"Separation" if arr.len() >= 4 => {
                    let name_r = doc.resolve_obj(arr[1], res.backing, arena).ok()?;
                    let is_none = name_r.obj.as_name(name_r.backing) == Some(b"None");
                    let alt = Box::new(parse_pdf_colorspace(
                        doc,
                        arr[2],
                        res.backing,
                        arena,
                        depth + 1,
                    )?);
                    let func = Box::new(parse_pdf_function(doc, arr[3], res.backing, arena).ok()?);
                    Some(ResolvedCs::Separation { alt, func, is_none })
                }
                b"DeviceN" if arr.len() >= 4 => {
                    let names_r = doc.resolve_obj(arr[1], res.backing, arena).ok()?;
                    let names_arr = names_r.obj.as_array()?;
                    let mut all_none = !names_arr.is_empty();
                    for &n_obj in names_arr {
                        if let Ok(nr) = doc.resolve_obj(n_obj, names_r.backing, arena)
                            && nr.obj.as_name(nr.backing) != Some(b"None")
                        {
                            all_none = false;
                            break;
                        }
                    }
                    let alt = Box::new(parse_pdf_colorspace(
                        doc,
                        arr[2],
                        res.backing,
                        arena,
                        depth + 1,
                    )?);
                    let func = Box::new(parse_pdf_function(doc, arr[3], res.backing, arena).ok()?);
                    Some(ResolvedCs::DeviceN {
                        alt,
                        func,
                        is_none: all_none,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn read_required_u32<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &[crate::pdf::object::DictEntry<'a>],
    backing: &'a [u8],
    key: &[u8],
    arena: &'a PageArena,
) -> Result<u32, PdfError>
where
    'd: 'a,
{
    let raw = PdfObj::dict_get_raw(entries, backing, key).ok_or(PdfError::InvalidContentStream)?;
    let res = doc.resolve_obj(raw, backing, arena)?;
    let val = res.obj.as_int().ok_or(PdfError::InvalidContentStream)?;
    u32::try_from(val).map_err(|_| PdfError::InvalidContentStream)
}

fn classify_image_colorspace<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
) -> Result<ImageColorSpace, PdfError>
where
    'd: 'a,
{
    let name_bytes = match obj {
        PdfObj::Name(sp) => sp.as_bytes(backing),
        PdfObj::Array(arr) if !arr.is_empty() => {
            let first = doc.resolve_obj(arr[0], backing, arena)?;
            first.obj.as_name(first.backing)
        }
        _ => None,
    };

    Ok(match name_bytes {
        Some(b"DeviceGray" | b"G") => ImageColorSpace::DeviceGray,
        Some(b"DeviceRGB" | b"RGB") => ImageColorSpace::DeviceRgb,
        Some(b"DeviceCMYK" | b"CMYK") => ImageColorSpace::DeviceCmyk,
        Some(b"Indexed" | b"I") => ImageColorSpace::Indexed,
        _ => ImageColorSpace::Unknown,
    })
}

fn decode_lit_string(raw: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        if b == b'\r' {
            // ISO 32000-1 §7.3.4.2: unescaped CR or CRLF in literal strings normalizes to LF.
            out.push(b'\n');
            if raw.get(i + 1) == Some(&b'\n') {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        i += 1;
        if i >= raw.len() {
            break;
        }
        match raw[i] {
            b'n' => {
                out.push(b'\n');
                i += 1;
            }
            b'r' => {
                out.push(b'\r');
                i += 1;
            }
            b't' => {
                out.push(b'\t');
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b'f' => {
                out.push(0x0C);
                i += 1;
            }
            b'(' => {
                out.push(b'(');
                i += 1;
            }
            b')' => {
                out.push(b')');
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'\r' => {
                if raw.get(i + 1) == Some(&b'\n') {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            b'\n' => {
                i += 1;
            }
            d @ b'0'..=b'7' => {
                let mut val = d - b'0';
                i += 1;
                for _ in 0..2 {
                    if i < raw.len() && (b'0'..=b'7').contains(&raw[i]) {
                        val = val.wrapping_mul(8).wrapping_add(raw[i] - b'0');
                        i += 1;
                    } else {
                        break;
                    }
                }
                out.push(val);
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
}

fn decode_hex_string(raw: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut hi: Option<u8> = None;
    for &b in raw {
        if is_pdf_ws(b) {
            continue;
        }
        let nibble = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => continue,
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nibble);
        } else {
            hi = Some(nibble);
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
}

/// Compiles a standalone PDF content stream buffer into `out` without changing page boxes or clearing `out`.
pub fn compile_content_stream(content: &[u8], out: &mut DisplayList) -> Result<(), PdfError> {
    let mut interp = Interpreter::new();
    interp.execute_stream(content, None, out)
}

/// Compiles page `page_index` from `doc` into a newly allocated [`DisplayList`].
pub fn compile_page<'d>(
    doc: &PdfDoc<'d>,
    page_index: u32,
    arena: &PageArena,
) -> Result<DisplayList, PdfError> {
    let mut dl = DisplayList::new();
    compile_page_into(doc, page_index, arena, &mut dl)?;
    Ok(dl)
}

/// Reusable PDF content-stream compiler that preserves internal scratch buffers across pages.
pub struct ContentCompiler {
    interp: Interpreter,
}

impl Default for ContentCompiler {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ContentCompiler {
    /// Creates a new `ContentCompiler`.
    #[inline]
    pub fn new() -> Self {
        Self {
            interp: Interpreter::new(),
        }
    }

    /// Clears `out` and compiles page `page_index` from `doc`, reusing scratch buffers.
    pub fn compile_page_into<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        page_index: u32,
        arena: &PageArena,
        out: &mut DisplayList,
    ) -> Result<(), PdfError> {
        out.clear();
        let page = resolve_page(doc, page_index, arena)?;
        compile_resolved_page_with(&mut self.interp, doc, page, arena, out)
    }

    /// Clears `out` and compiles a pre-indexed [`PageSlot`] in `O(1)` page-tree lookups.
    pub fn compile_page_from_slot<'d>(
        &mut self,
        doc: &PdfDoc<'d>,
        slot: &PageSlot,
        arena: &PageArena,
        out: &mut DisplayList,
    ) -> Result<(), PdfError> {
        out.clear();
        let page = resolve_page_slot(doc, slot, arena)?;
        compile_resolved_page_with(&mut self.interp, doc, page, arena, out)
    }
}

fn compile_resolved_page_with<'d, 'a>(
    interp: &mut Interpreter,
    doc: &'d PdfDoc<'d>,
    page: PageInfo<'a>,
    arena: &'a PageArena,
    out: &mut DisplayList,
) -> Result<(), PdfError>
where
    'd: 'a,
{
    out.media_box = page.media_box;
    out.crop_box = page.crop_box;
    out.rotation = page.rotation;
    out.user_unit = page.user_unit;

    let ocg_states = parse_catalog_ocg_states(doc, arena);
    let mut ctx = PageCtx {
        doc,
        resources: page.resources,
        arena,
        form_stack: [0; MAX_FORM_DEPTH],
        form_depth: 0,
        form_invocations: 0,
        ops_executed: 0,
        ocg_states: &ocg_states,
        pattern_depth: 0,
        type3_depth: 0,
        pattern_space_ctm: Matrix2D::IDENTITY,
        active_patterns: Vec::new(),
        active_smasks: Vec::new(),
        active_type3: Vec::new(),
    };
    interp.reset();
    for_each_page_content(doc, &page, arena, |chunk| {
        interp.execute_stream(chunk, Some(&mut ctx), out)
    })?;

    if let Some((annots_raw, annots_back)) = page.annots {
        interp.compile_annotations(annots_raw, annots_back, &mut ctx, out);
    }

    Ok(())
}

fn compile_resolved_page<'d, 'a>(
    doc: &'d PdfDoc<'d>,
    page: PageInfo<'a>,
    arena: &'a PageArena,
    out: &mut DisplayList,
) -> Result<(), PdfError>
where
    'd: 'a,
{
    let mut interp = Interpreter::new();
    compile_resolved_page_with(&mut interp, doc, page, arena, out)
}

/// Clears `out` and compiles page `page_index` from `doc` into `out` while reusing allocations.
#[inline(never)]
pub fn compile_page_into<'d>(
    doc: &PdfDoc<'d>,
    page_index: u32,
    arena: &PageArena,
    out: &mut DisplayList,
) -> Result<(), PdfError> {
    out.clear();
    let page = resolve_page(doc, page_index, arena)?;
    compile_resolved_page(doc, page, arena, out)
}

/// Clears `out` and compiles a pre-indexed [`PageSlot`] in `O(1)` page-tree lookups.
pub fn compile_page_from_slot<'d>(
    doc: &PdfDoc<'d>,
    slot: &PageSlot,
    arena: &PageArena,
    out: &mut DisplayList,
) -> Result<(), PdfError> {
    out.clear();
    let page = resolve_page_slot(doc, slot, arena)?;
    compile_resolved_page(doc, page, arena, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_list::{AVX2_ALIGN, COLOR_WHITE, rgba8};
    use crate::pdf::XRefTable;

    fn assert_f32_eq(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );
    }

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

    fn make_raw_stream(dict_extra: &str, raw: &[u8]) -> Vec<u8> {
        let mut out = format!("<< /Length {} {dict_extra} >>\nstream\n", raw.len()).into_bytes();
        out.extend_from_slice(raw);
        out.extend_from_slice(b"\nendstream");
        out
    }

    #[test]
    fn gstate_stack_cm_overflow_and_underflow() {
        // Nested q/Q and cm transforms + stray Q resilience.
        let stream = b"Q 2 0 0 2 10 20 cm q 1 0 0 1 5 5 cm 0 0 m 1 0 l S Q 0 0 m 1 0 l S";
        let mut dl = DisplayList::new();
        compile_content_stream(stream, &mut dl).unwrap();

        assert_eq!(dl.paths.len(), 2);
        // Path 0: inner CTM = translate(5,5) * scale(2,2) + translate(10,20) => (2*x + 20, 2*y + 30)
        assert_f32_eq(dl.paths.coords[0], 20.0);
        assert_f32_eq(dl.paths.coords[1], 30.0);
        assert_f32_eq(dl.paths.coords[2], 22.0);
        assert_f32_eq(dl.paths.coords[3], 30.0);
        // Path 1: outer CTM restored => (2*x + 10, 2*y + 20)
        assert_f32_eq(dl.paths.coords[4], 10.0);
        assert_f32_eq(dl.paths.coords[5], 20.0);
        assert_f32_eq(dl.paths.coords[6], 12.0);
        assert_f32_eq(dl.paths.coords[7], 20.0);

        // `MAX_GSTATE_DEPTH` nested q's succeed; `MAX_GSTATE_DEPTH + 1` fails with GraphicsStateOverflow.
        let ok_max = "q ".repeat(MAX_GSTATE_DEPTH);
        let mut dl_ok = DisplayList::new();
        assert_eq!(
            compile_content_stream(ok_max.as_bytes(), &mut dl_ok),
            Ok(())
        );

        let overflow = "q ".repeat(MAX_GSTATE_DEPTH + 1);
        let mut dl_ov = DisplayList::new();
        assert_eq!(
            compile_content_stream(overflow.as_bytes(), &mut dl_ov),
            Err(PdfError::GraphicsStateOverflow)
        );
    }

    #[test]
    fn paths_colors_styles_and_clipping() {
        let stream = b"\
            1 0 0 1 10 20 cm \
            0.5 g 1 0 0 RG 2.5 w 1 J 2 j 5 M \
            0 0 m 10 0 l 10 10 20 10 20 20 c 30 20 30 30 v 40 30 40 40 y h B \
            1 2 3 4 re f* \
            0 0 1 0 k /DeviceRGB CS 0 1 0 SC 0 0 m 5 5 l s \
            0 0 10 10 re W n \
            0 0 m 1 1 l B* \
            0 0 m 2 2 l b \
            0 0 m 3 3 l b* \
            0 0 m 4 4 l S";
        let mut dl = DisplayList::new();
        compile_content_stream(stream, &mut dl).unwrap();

        assert_eq!((dl.paths.coords.as_ptr() as usize) % AVX2_ALIGN, 0);
        assert_eq!(dl.paths.len(), 7);

        // Path 0: m, l, c, v, y, h with translate(10, 20)
        let s0 = dl.paths.styles[0];
        assert_eq!(s0.verb_start, 0);
        assert_eq!(s0.verb_count, 6);
        assert_eq!(s0.coord_start, 0);
        assert_eq!(
            &dl.paths.verbs[0..6],
            &[
                VERB_MOVE, VERB_LINE, VERB_CUBIC, VERB_CUBIC, VERB_CUBIC, VERB_CLOSE
            ]
        );
        assert_eq!(s0.paint_mode, PaintMode::FillStroke);
        assert_eq!(s0.fill_rule, FillRule::NonZero);
        assert_eq!(s0.fill_color, rgba8(128, 128, 128, 255));
        assert_eq!(s0.stroke_color, rgba8(255, 0, 0, 255));
        assert_f32_eq(s0.line_width, 2.5);
        assert_eq!(s0.line_cap, 1);
        assert_eq!(s0.line_join, 2);
        assert_f32_eq(s0.miter_limit, 5.0);
        assert_eq!(s0.clip_id, 0);

        // Verify v used cur_pt (30, 40) as CP1, and y used CP3 (50, 60) as CP2.
        let c0 = &dl.paths.coords[s0.coord_start as usize..];
        assert_f32_eq(c0[0], 10.0); // m (0,0) -> (10,20)
        assert_f32_eq(c0[1], 20.0);
        assert_f32_eq(c0[2], 20.0); // l (10,0) -> (20,20)
        assert_f32_eq(c0[3], 20.0);
        assert_f32_eq(c0[8], 30.0); // c endpoint (20,20) -> (30,40)
        assert_f32_eq(c0[9], 40.0);
        assert_f32_eq(c0[10], 30.0); // v cp1 = cur_pt (30,40)
        assert_f32_eq(c0[11], 40.0);
        assert_f32_eq(c0[14], 40.0); // v end (30,30) -> (40,50)
        assert_f32_eq(c0[15], 50.0);
        assert_f32_eq(c0[18], 50.0); // y cp2 = cp3 (40,40) -> (50,60)
        assert_f32_eq(c0[19], 60.0);
        assert_f32_eq(c0[20], 50.0); // y end (50,60)
        assert_f32_eq(c0[21], 60.0);

        // Path 1: re f*
        let s1 = dl.paths.styles[1];
        assert_eq!(s1.paint_mode, PaintMode::Fill);
        assert_eq!(s1.fill_rule, FillRule::EvenOdd);
        assert_eq!(
            &dl.paths.verbs[s1.verb_start as usize..(s1.verb_start + s1.verb_count) as usize],
            &[VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
        );
        let c1 = &dl.paths.coords[s1.coord_start as usize..];
        assert_f32_eq(c1[0], 11.0); // (1+10, 2+20)
        assert_f32_eq(c1[1], 22.0);
        assert_f32_eq(c1[2], 14.0); // (1+3+10, 2+20)
        assert_f32_eq(c1[3], 22.0);
        assert_f32_eq(c1[4], 14.0); // (1+3+10, 2+4+20)
        assert_f32_eq(c1[5], 26.0);
        assert_f32_eq(c1[6], 11.0);
        assert_f32_eq(c1[7], 26.0);

        // Path 2: CMYK fill + DeviceRGB SC stroke + s (closed stroke)
        let s2 = dl.paths.styles[2];
        assert_eq!(s2.paint_mode, PaintMode::Stroke);
        assert_eq!(s2.fill_color, rgba8(255, 255, 0, 255));
        assert_eq!(s2.stroke_color, rgba8(0, 255, 0, 255));
        assert_eq!(
            &dl.paths.verbs[s2.verb_start as usize..(s2.verb_start + s2.verb_count) as usize],
            &[VERB_MOVE, VERB_LINE, VERB_CLOSE]
        );

        // Paths 3..=6: clip_id updated after `W n`
        assert_eq!(dl.paths.styles[3].clip_id, 1);
        assert_eq!(dl.paths.styles[3].paint_mode, PaintMode::FillStroke);
        assert_eq!(dl.paths.styles[3].fill_rule, FillRule::EvenOdd);
        assert_eq!(dl.paths.styles[4].paint_mode, PaintMode::FillStroke);
        assert_eq!(dl.paths.styles[4].fill_rule, FillRule::NonZero);
        assert_eq!(dl.paths.styles[5].paint_mode, PaintMode::FillStroke);
        assert_eq!(dl.paths.styles[5].fill_rule, FillRule::EvenOdd);
        assert_eq!(dl.paths.styles[6].paint_mode, PaintMode::Stroke);

        // Also verify `1 g` white, `cs`/`sc`, and `W*` even-odd clip.
        let mut dl_w = DisplayList::new();
        compile_content_stream(
            b"1 g 0 0 m 1 0 l f /DeviceRGB cs 0 0 1 sc 0 0 m 1 0 l W* n 0 0 m 1 0 l f",
            &mut dl_w,
        )
        .unwrap();
        assert_eq!(dl_w.paths.styles[0].fill_color, COLOR_WHITE);
        assert_eq!(dl_w.paths.styles[0].paint_mode, PaintMode::Fill);
        assert_eq!(dl_w.paths.styles[0].fill_rule, FillRule::NonZero);
        assert_eq!(dl_w.paths.styles[1].fill_color, rgba8(0, 0, 255, 255));
        assert_eq!(dl_w.paths.styles[1].clip_id, 1);
    }

    #[test]
    fn text_operators_escapes_hex_kerning_and_coalescing() {
        let stream = b"\
            BT \
            /F1 10 Tf \
            100 200 Td \
            (A\\101\\n\\(\\\\\\\nB) Tj \
            [<4869> -500 (Z)] TJ \
            12 TL \
            (') ' \
            1 2 (\") \" \
            0 -10 TD \
            T* \
            <4> Tj \
            1 0 0 1 50 60 Tm \
            /F2 20 Tf \
            (X) Tj \
            ET";
        let mut dl = DisplayList::new();
        compile_content_stream(stream, &mut dl).unwrap();

        assert_eq!(dl.fonts.len(), 2);
        assert_eq!(dl.fonts[0].name_bytes(), b"F1");
        assert_eq!(dl.fonts[1].name_bytes(), b"F2");

        // Decoded glyph bytes:
        // Tj: b"AA\n(\\B" -> 6 bytes
        // TJ: b"Hi" (2) + b"Z" (1) -> 3 bytes
        // ': b"'" -> 1 byte
        // ": b"\"" -> 1 byte
        // Tj (<4>): b"@" (0x40) -> 1 byte
        // Tj: b"X" -> 1 byte
        // Total = 13 glyphs, all coalesced into a single GlyphRun batch!
        assert_eq!(dl.glyphs.len(), 13);
        assert_eq!(dl.batches.len(), 1);
        assert_eq!(dl.batches[0].kind, DrawKind::GlyphRun);
        assert_eq!(dl.batches[0].start, 0);
        assert_eq!(dl.batches[0].count, 13);

        let expected_ids = b"AA\n(\\BHiZ'\"@X";
        for (i, &ch) in expected_ids.iter().enumerate() {
            assert_eq!(dl.glyphs.glyph_id[i], u32::from(ch));
        }

        // First glyph at (100, 200), scale 10
        assert_f32_eq(dl.glyphs.x[0], 100.0);
        assert_f32_eq(dl.glyphs.y[0], 200.0);
        assert_f32_eq(dl.glyphs.scale[0], 10.0);
        assert_eq!(dl.glyphs.font_id[0], 0);

        // After 6 glyphs (each 0.5*10 = 5), x = 130; then 'H' (130), 'i' (135), kerning -500 => +5 -> 'Z' at 145
        assert_f32_eq(dl.glyphs.x[6], 130.0);
        assert_f32_eq(dl.glyphs.x[7], 135.0);
        assert_f32_eq(dl.glyphs.x[8], 145.0);

        // `'` moves by (0, -12) from line matrix (100, 200) -> (100, 188)
        assert_f32_eq(dl.glyphs.x[9], 100.0);
        assert_f32_eq(dl.glyphs.y[9], 188.0);
        // `"` moves by (0, -12) again -> (100, 176)
        assert_f32_eq(dl.glyphs.x[10], 100.0);
        assert_f32_eq(dl.glyphs.y[10], 176.0);

        // `0 -10 TD` sets leading = 10 and moves to (100, 166); `T*` moves to (100, 156)
        assert_f32_eq(dl.glyphs.x[11], 100.0);
        assert_f32_eq(dl.glyphs.y[11], 156.0);

        // `Tm` places 'X' at (50, 60) with font /F2 size 20
        assert_f32_eq(dl.glyphs.x[12], 50.0);
        assert_f32_eq(dl.glyphs.y[12], 60.0);
        assert_f32_eq(dl.glyphs.scale[12], 20.0);
        assert_eq!(dl.glyphs.font_id[12], 1);
    }

    #[test]
    fn do_image_form_zorder_and_inline_image() {
        let page_content = b"\
            0 0 10 10 re f \
            BT /F1 12 Tf (Hi) Tj ET \
            q 100 0 0 50 10 20 cm /Im1 Do Q \
            /Fm1 Do \
            BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\xff\xff\x00 EI \
            1 1 m 2 2 l S";
        let form_content = b"0 0 5 5 re f BT /F2 8 Tf (Yo) Tj ET";
        let img_bytes = b"\xAA\xBB\xCC";

        let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 4 0 R /Contents 5 0 R >>";
        let page_res = b"<< /Font << /F1 6 0 R >> /XObject << /Im1 7 0 R /Fm1 8 0 R >> >>";
        let page_stm = make_raw_stream("", page_content);
        let font1 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
        let image_stm = make_raw_stream(
            "/Type /XObject /Subtype /Image /Width 100 /Height 50 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
            img_bytes,
        );
        let form_res = b"<< /Font << /F2 9 0 R >> >>";
        let form_stm = make_raw_stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Matrix [2 0 0 2 30 40] /Resources 10 0 R",
            form_content,
        );
        let font2 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>";

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, page_res),
                (5, 0, &page_stm),
                (6, 0, font1),
                (7, 0, &image_stm),
                (8, 0, &form_stm),
                (9, 0, font2),
                (10, 0, form_res),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(1024 * 1024).unwrap();
        let dl = compile_page(&doc, 0, &arena).unwrap();

        // Expected Z-order batches:
        // 0: Path (page rect, idx 0)
        // 1: GlyphRun ("Hi", 0..2)
        // 2: Image (/Im1, idx 0)
        // 3: Path (form rect, idx 1)
        // 4: GlyphRun ("Yo", 2..4)
        // 5: Image (inline BI..ID..EI, idx 1)
        // 6: Path (after inline image, idx 2)
        assert_eq!(dl.batches.len(), 7);
        assert_eq!(dl.batches[0].kind, DrawKind::Path);
        assert_eq!(dl.batches[1].kind, DrawKind::GlyphRun);
        assert_eq!(dl.batches[2].kind, DrawKind::Image);
        assert_eq!(dl.batches[3].kind, DrawKind::Path);
        assert_eq!(dl.batches[4].kind, DrawKind::GlyphRun);
        assert_eq!(dl.batches[5].kind, DrawKind::Image);
        assert_eq!(dl.batches[6].kind, DrawKind::Path);

        assert_eq!(dl.images.len(), 2);
        assert_eq!(dl.inline_images.len(), 1);
        assert_eq!(dl.inline_images[0].width, 2);
        assert_eq!(dl.inline_images[0].height, 2);
        assert_eq!(
            dl.inline_images[0].pixels,
            vec![
                rgba8(0, 0, 0, 255),
                rgba8(255, 255, 255, 255),
                rgba8(255, 255, 255, 255),
                rgba8(0, 0, 0, 255),
            ]
        );
        assert_eq!(dl.images.src_refs[1].obj_num, INLINE_IMAGE_OBJ_FLAG);
        assert_eq!(dl.images.dst_rects[0], [10.0, 20.0, 110.0, 70.0]);
        assert_eq!(dl.images.src_refs[0].obj_num, 7);
        assert_eq!(dl.images.src_refs[0].width, 100);
        assert_eq!(dl.images.src_refs[0].height, 50);
        assert_eq!(dl.images.src_refs[0].bits_per_component, 8);
        assert_eq!(
            dl.images.src_refs[0].color_space,
            ImageColorSpace::DeviceRgb
        );
        assert_eq!(
            dl.images.src_refs[0].span.as_bytes(&pdf),
            Some(img_bytes.as_slice())
        );

        // Form path transformed by Matrix [2 0 0 2 30 40]: (0,0)->(30,40), (5,5)->(40,50)
        let f_style = dl.paths.styles[1];
        let f_coords = &dl.paths.coords[f_style.coord_start as usize..];
        assert_f32_eq(f_coords[0], 30.0);
        assert_f32_eq(f_coords[1], 40.0);
        assert_f32_eq(f_coords[4], 40.0);
        assert_f32_eq(f_coords[5], 50.0);

        // Form text "Yo" transformed by Matrix [2 0 0 2 30 40]: origin (30,40), scale 8*2 = 16
        assert_f32_eq(dl.glyphs.x[2], 30.0);
        assert_f32_eq(dl.glyphs.y[2], 40.0);
        assert_f32_eq(dl.glyphs.scale[2], 16.0);

        // Font interning includes ObjRefs
        assert_eq!(dl.fonts[0].obj_ref.map(|r| r.num), Some(6));
        assert_eq!(dl.fonts[1].obj_ref.map(|r| r.num), Some(9));
    }

    #[test]
    fn form_self_cycle_returns_recursion_limit_exceeded() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 4 0 R /Contents 5 0 R >>";
        let res = b"<< /XObject << /Self 6 0 R >> >>";
        let page_stm = make_raw_stream("", b"/Self Do");
        let form_stm = make_raw_stream(
            "/Type /XObject /Subtype /Form /Resources 4 0 R",
            b"/Self Do",
        );

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, res),
                (5, 0, &page_stm),
                (6, 0, &form_stm),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(1024 * 1024).unwrap();
        let err = compile_page(&doc, 0, &arena).unwrap_err();
        assert_eq!(err, PdfError::RecursionLimitExceeded);
    }

    #[test]
    fn form_unmatched_q_and_path_isolation() {
        let form_stream = b"Q 5 0 0 5 0 0 cm q 0 0 1 1 re f";
        let page_content = b"q 2 0 0 2 10 20 cm 0 0 m /Fm1 Do 10 0 l S Q";
        let form_obj = format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n{}\nendstream",
            form_stream.len(),
            core::str::from_utf8(form_stream).unwrap()
        );
        let content_obj = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            page_content.len(),
            core::str::from_utf8(page_content).unwrap()
        );
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /Fm1 5 0 R >> >> /Contents 4 0 R >>",
                ),
                (4, 0, content_obj.as_bytes()),
                (5, 0, form_obj.as_bytes()),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let dl = compile_page(&doc, 0, &arena).unwrap();

        assert_eq!(dl.paths.len(), 2);
        // Outer path must retain its original (10,20) move and (30,20) line after Form's unmatched Q.
        let p1 = dl.paths.styles[1];
        assert_eq!(p1.verb_count, 2);
        let c = p1.coord_start as usize;
        assert_f32_eq(dl.paths.coords[c], 10.0);
        assert_f32_eq(dl.paths.coords[c + 1], 20.0);
        assert_f32_eq(dl.paths.coords[c + 2], 30.0);
        assert_f32_eq(dl.paths.coords[c + 3], 20.0);

        // Empty inline image `BI /W 0 /H 0 ID EI` followed by a valid path must succeed.
        let mut dl2 = DisplayList::new();
        compile_content_stream(b"BI /W 0 /H 0 ID EI 1 2 3 4 re f", &mut dl2).unwrap();
        assert_eq!(dl2.paths.len(), 1);
    }

    #[test]
    fn ocg_hidden_layer_preserves_text_matrix_advancement() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Properties << /Hid 6 0 R >> >> /Contents 4 0 R >>";
        let content = b"BT /F1 10 Tf 0 0 Td /OC /Hid BDC (AB) Tj 0 0 1 1 re f EMC (C) Tj ET";
        let stm = make_raw_stream("", content);
        let ocg = b"<< /Type /OCG /Name (Off) >>";

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &stm),
                (6, 0, ocg),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();
        let dl = compile_page(&doc, 0, &arena).unwrap();

        // Hidden rect suppressed, hidden "AB" glyphs suppressed, visible "C" emitted at advanced x = 10.
        assert_eq!(dl.paths.len(), 0);
        assert_eq!(dl.glyphs.len(), 1);
        assert_eq!(dl.glyphs.glyph_id[0], u32::from(b'C'));
        assert_f32_eq(dl.glyphs.x[0], 10.0);
    }

    #[test]
    fn resource_colorspace_shadows_abbreviation_and_degenerate_axial_skipped() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ColorSpace << /RGB [/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0 0.5 1] /N 1 >>] >> /Shading << /Zero 5 0 R >> >> /Contents 4 0 R >>";
        let content = b"/RGB cs 1 scn 0 0 10 10 re f /Zero sh";
        let stm = make_raw_stream("", content);
        let sh = b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [50 50 50 50] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 1 0] /N 1 >> >>";

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &stm),
                (5, 0, sh),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();
        let dl = compile_page(&doc, 0, &arena).unwrap();

        assert_eq!(dl.paths.len(), 1);
        // Spot color at tint=1.0 => [0, 128, 255, 255]
        assert_eq!(dl.paths.styles[0].fill_color, rgba8(0, 128, 255, 255));
        // Degenerate zero-length axial shading skipped.
        assert!(dl.shadings.draws.is_empty());
    }

    #[test]
    fn annotation_ap_and_transparency_group_compiled() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /Grp 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R 7 0 R] >>";
        let page_stm = make_raw_stream("", b"/Grp Do");
        let grp_stm = make_raw_stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /K true >>",
            b"0 0 50 50 re f",
        );
        let annot_vis =
            b"<< /Type /Annot /Subtype /Stamp /F 4 /Rect [10 20 110 70] /AP << /N 8 0 R >> >>";
        let annot_hid =
            b"<< /Type /Annot /Subtype /Stamp /F 2 /Rect [0 0 50 50] /AP << /N 8 0 R >> >>";
        let ap_stm = make_raw_stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 10 10]",
            b"1 0 0 rg 0 0 10 10 re f",
        );

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &page_stm),
                (5, 0, &grp_stm),
                (6, 0, annot_vis),
                (7, 0, annot_hid),
                (8, 0, &ap_stm),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();
        let dl = compile_page(&doc, 0, &arena).unwrap();

        assert_eq!(dl.groups.len(), 1);
        assert!(dl.groups[0].isolated);
        assert!(dl.groups[0].knockout);
        assert_eq!(dl.batches[0].kind, DrawKind::BeginGroup);
        assert_eq!(dl.batches[2].kind, DrawKind::EndGroup);
        // Visible annotation emitted 1 red path mapped to [10, 20, 110, 70]; hidden annotation skipped.
        assert_eq!(dl.paths.len(), 2);
        assert_eq!(dl.paths.styles[1].fill_color, rgba8(255, 0, 0, 255));
        assert_eq!(dl.paths.bboxes[1], [10.0, 20.0, 110.0, 70.0]);
    }

    #[test]
    fn annotation_ap_n_oc_hidden_skipped() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [7 0 R] /D << /Order [7 0 R] /OFF [7 0 R] >> >> >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << >> /Contents 4 0 R /Annots [5 0 R] >>";
        let page_stm = make_raw_stream("", b"0 1 0 rg 0 0 200 200 re f");
        let annot =
            b"<< /Type /Annot /Subtype /Stamp /F 4 /Rect [0 0 200 200] /AP << /N 6 0 R >> >>";
        let ap_stm = make_raw_stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Resources << >> /OC 7 0 R",
            b"1 0 0 rg 0 0 200 200 re f",
        );
        let ocg = b"<< /Type /OCG /Name (Off) >>";

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &page_stm),
                (5, 0, annot),
                (6, 0, &ap_stm),
                (7, 0, ocg),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();
        let dl = compile_page(&doc, 0, &arena).unwrap();

        assert_eq!(dl.paths.len(), 1);
        assert_eq!(dl.paths.styles[0].fill_color, rgba8(0, 255, 0, 255));
    }

    #[test]
    fn run_length_consumed_skips_embedded_eod_and_ei() {
        // Literal run of 4 bytes containing 0x80, 'E', 'I', 0x42, then EOD (0x80), then "\nEI Q".
        let data = [
            3u8, 0x80, b'E', b'I', 0x42, 0x80, b'\n', b'E', b'I', b' ', b'Q',
        ];
        assert_eq!(run_length_consumed_len(&data), Some(6));
        assert_eq!(&data[6..], b"\nEI Q");
    }

    #[test]
    fn hoist_child_fonts_merges_and_remaps() {
        let mut root_fonts = vec![FontEntry::new_with_base(b"F1", None, b"Helvetica")];
        let mut child = DisplayList::new();
        let f_child = child.intern_font_with_base(b"F2", None, b"Helvetica-Bold");
        child.glyphs.push_full(
            0.0,
            0.0,
            1,
            b'A' as u32,
            f_child,
            rgba8(0, 0, 0, 255),
            12.0,
            0,
            [12.0, 0.0, 0.0, 12.0, 0.0, 0.0],
            0,
            0,
            0.0,
            DashSpec::default(),
            BlendMode::Normal,
            0,
            0,
            0,
            0,
        );
        hoist_child_fonts(&mut child, &mut root_fonts, 0);
        assert!(child.fonts.is_empty());
        assert_eq!(root_fonts.len(), 2);
        assert_eq!(root_fonts[1].base_font_bytes(), b"Helvetica-Bold");
        assert_eq!(child.glyphs.font_id[0], 1);
    }

    #[test]
    fn decode_inline_pixels_downsampled_2x2_averages() {
        // 4x2 grayscale: top-left 2x2 = [0, 100, 100, 200] -> avg 100; right 2x2 = [255, 255, 255, 255] -> 255.
        let raw = [0u8, 100, 255, 255, 100, 200, 255, 255];
        let px =
            decode_inline_pixels_downsampled(&raw, 4, 2, 2, 8, &ResolvedCs::Gray, false, 0, &[]);
        assert_eq!(px.len(), 2);
        assert_eq!(px[0], rgba8(100, 100, 100, 255));
        assert_eq!(px[1], rgba8(255, 255, 255, 255));
    }

    #[test]
    fn self_referencing_pattern_cycle_terminates_fast() {
        let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Pattern << /P1 5 0 R >> >> /Contents 4 0 R >>";
        let page_stm = make_raw_stream("", b"/Pattern cs /P1 scn 0 0 100 100 re f");
        // Pattern 5 references itself inside its own /Resources and content stream.
        let pat_stm = make_raw_stream(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << /Pattern << /P1 5 0 R >> >>",
            b"/Pattern cs /P1 scn 0 0 10 10 re f",
        );

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &page_stm),
                (5, 0, &pat_stm),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();

        let start = std::time::Instant::now();
        let dl = compile_page(&doc, 0, &arena).unwrap();
        let elapsed = start.elapsed();

        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "self-referencing pattern took {elapsed:?}"
        );
        assert_eq!(dl.patterns.len(), 1);
    }

    #[test]
    fn mesh_bit_reader_reads_varied_and_unaligned_widths() {
        // 0xAB 0xCD 0xEF 0x12 0x34 0x56 0x78 0x9A 0xBC 0xDE 0xF0 0x11 0x22
        let data = [
            0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11, 0x22,
        ];
        let mut br = MeshBitReader::new(&data);

        // 12-bit + 12-bit = 24 bits (0xABC, 0xDEF)
        assert_eq!(br.read_bits(12), Some(0xABC));
        assert_eq!(br.read_bits(12), Some(0xDEF));
        // 16-bit aligned (0x1234)
        assert_eq!(br.read_bits(16), Some(0x1234));
        // 4-bit unalign + 24-bit across byte boundaries (0x5, 0x6789AB)
        assert_eq!(br.read_bits(4), Some(0x5));
        assert_eq!(br.read_bits(24), Some(0x6789AB));
        // 32-bit unaligned (0xCDEF0112)
        assert_eq!(br.read_bits(32), Some(0xCDEF0112));
        // Remaining 4 bits = 0x2
        assert_eq!(br.read_bits(4), Some(0x2));
        // EOF
        assert_eq!(br.read_bits(1), None);
    }

    #[test]
    fn mesh_type4_bits_per_flag_2_byte_aligns_each_vertex() {
        let pack_vertex = |flag: u8, x: u16, y: u16, r: u8, g: u8, b: u8| -> [u8; 8] {
            let val = (u64::from(flag) << 56)
                | (u64::from(x) << 40)
                | (u64::from(y) << 24)
                | (u64::from(r) << 16)
                | (u64::from(g) << 8)
                | u64::from(b);
            (val << 6).to_be_bytes()
        };

        let mut raw_mesh = Vec::with_capacity(24);
        raw_mesh.extend_from_slice(&pack_vertex(0, 0, 0, 255, 0, 0));
        raw_mesh.extend_from_slice(&pack_vertex(0, 65535, 0, 0, 255, 0));
        raw_mesh.extend_from_slice(&pack_vertex(0, 0, 65535, 0, 0, 255));

        let catalog: &[u8] = b"<< /Type /Catalog /Pages 2 0 R >>";
        let pages: &[u8] = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let page: &[u8] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /Shading << /S1 5 0 R >> >> >>";
        let make_stream = |dict_extra: &[u8], data: &[u8]| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(format!("<< /Length {}", data.len()).as_bytes());
            if !dict_extra.is_empty() {
                v.push(b' ');
                v.extend_from_slice(dict_extra);
            }
            v.extend_from_slice(b" >>\nstream\n");
            v.extend_from_slice(data);
            v.extend_from_slice(b"\nendstream");
            v
        };
        let page_stm = make_stream(b"", b"/S1 sh");
        let sh_stm = make_stream(
            b"/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerFlag 2 /BitsPerCoordinate 16 /BitsPerComponent 8 /Decode [0 100 0 100 0 1 0 1 0 1]",
            &raw_mesh,
        );

        let pdf = build_traditional_pdf(
            &[
                (1, 0, catalog),
                (2, 0, pages),
                (3, 0, page),
                (4, 0, &page_stm),
                (5, 0, &sh_stm),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);
        let arena = PageArena::new(64 * 1024).unwrap();

        let dl = compile_page(&doc, 0, &arena).unwrap();
        assert_eq!(dl.meshes.tris.len(), 1);
        let tri = dl.meshes.tris[0];
        assert!((tri.x[0] - 0.0).abs() < 1e-3 && (tri.y[0] - 0.0).abs() < 1e-3);
        assert!((tri.x[1] - 100.0).abs() < 1e-3 && (tri.y[1] - 0.0).abs() < 1e-3);
        assert!((tri.x[2] - 0.0).abs() < 1e-3 && (tri.y[2] - 100.0).abs() < 1e-3);
        assert_eq!(tri.c[0], rgba8(255, 0, 0, 255));
        assert_eq!(tri.c[1], rgba8(0, 255, 0, 255));
        assert_eq!(tri.c[2], rgba8(0, 0, 255, 255));
    }
}
