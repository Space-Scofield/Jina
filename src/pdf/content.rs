//! Step 3: PDF Content Stream Compiler into contiguous SoA Display Lists.
//!
//! Zero-allocation-churn interpreter translating ISO 32000-1 content stream
//! operators (`q`/`Q`, `cm`, paths, colors, text, `Do` Image/Form XObjects, and
//! inline images) into [`DisplayList`] painter's-order batches.

use crate::PdfError;
use crate::Span;
use crate::arena::PageArena;
use crate::display_list::{
    BlendMode, COLOR_BLACK, DashSpec, DisplayList, DrawKind, FillRule, ImageColorSpace, Matrix2D,
    PaintMode, PathStyle, ResolvedCs, ShadingDraw, ShadingFuncEntry, ShadingKind, StreamSpan,
    VERB_CLOSE, VERB_CUBIC, VERB_LINE, VERB_MOVE, rgba_from_cmyk_f32, rgba_from_gray_f32,
    rgba_from_rgb_f32, rgba8,
};
use crate::pdf::function::{PdfFunction, parse_pdf_function};
use crate::pdf::object::{PdfDoc, PdfObj};
use crate::pdf::page::{
    MAX_PAGE_CONTENT_BYTES, PageInfo, PageResources, PageSlot, for_each_page_content, resolve_page,
    resolve_page_slot,
};
use crate::simd_lexer::{SimdLexer, Token, is_pdf_ws, is_ws_or_delim};

const MAX_GSTATE_DEPTH: usize = 131_072;
const MAX_OPERANDS: usize = 64;
const MAX_FORM_DEPTH: usize = 512;
const MAX_FORM_INVOCATIONS: u32 = 250_000;
const MAX_PAGE_OPS: u32 = 4_000_000;
const MAX_PAGE_VERBS: usize = 2_000_000;
const MAX_ARRAY_DEPTH: u32 = 16;
const MAX_DASH_ELEMS: usize = 256;
const MAX_DASH_POOL_LEN: usize = 1_000_000;
const MAX_FORM_CACHE_ENTRIES: usize = 512;
const MAX_FORM_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_GS_CACHE_ENTRIES: usize = 256;
const MAX_CS_CACHE_ENTRIES: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorSpaceKind {
    Gray,
    Rgb,
    Cmyk,
    Named,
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
}

struct CachedForm {
    obj_num: u32,
    matrix: Option<Matrix2D>,
    bbox: Option<[f32; 4]>,
    has_resources: bool,
    empty_resources: bool,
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
}

struct CachedCs {
    res_ptr: usize,
    name: [u8; 32],
    name_len: u8,
    cs: Option<ResolvedCs>,
}

struct Interpreter {
    state: GraphicsState,
    gstack: Vec<GraphicsState>,
    /// Minimum stack index `Q` may pop to (isolates caller frames from Form XObjects).
    gstack_floor: usize,

    text_matrix: Matrix2D,
    text_line_matrix: Matrix2D,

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

    dash_pool: Vec<f32>,
    dash_scale_buf: Vec<f32>,
    form_cache: Vec<CachedForm>,
    form_cache_bytes: usize,
    gs_cache: Vec<CachedExtGState>,
    cs_cache: Vec<CachedCs>,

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
            dash_pool: Vec::new(),
            dash_scale_buf: Vec::new(),
            form_cache: Vec::new(),
            form_cache_bytes: 0,
            gs_cache: Vec::new(),
            cs_cache: Vec::new(),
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
        self.dash_pool.clear();
        self.dash_scale_buf.clear();
        self.form_cache.clear();
        self.form_cache_bytes = 0;
        self.gs_cache.clear();
        self.cs_cache.clear();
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
                    self.skip_inline_dict(&mut lexer, 0)?;
                    self.push_operand(Operand::Other)?;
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
                        skip_inline_image(&mut lexer)?;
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
                    self.apply_ext_gstate(name, page_ctx);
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
                if let Some(gray) = self.last_num() {
                    self.set_device_color(true, ColorSpaceKind::Gray, &[gray], ctx);
                }
            }
            b"G" => {
                if let Some(gray) = self.last_num() {
                    self.set_device_color(false, ColorSpaceKind::Gray, &[gray], ctx);
                }
            }
            b"rg" => {
                if let Some([r, g, b]) = self.last_nums::<3>() {
                    self.set_device_color(true, ColorSpaceKind::Rgb, &[r, g, b], ctx);
                }
            }
            b"RG" => {
                if let Some([r, g, b]) = self.last_nums::<3>() {
                    self.set_device_color(false, ColorSpaceKind::Rgb, &[r, g, b], ctx);
                }
            }
            b"k" => {
                if let Some([c, m, y, k]) = self.last_nums::<4>() {
                    self.set_device_color(true, ColorSpaceKind::Cmyk, &[c, m, y, k], ctx);
                }
            }
            b"K" => {
                if let Some([c, m, y, k]) = self.last_nums::<4>() {
                    self.set_device_color(false, ColorSpaceKind::Cmyk, &[c, m, y, k], ctx);
                }
            }
            b"cs" => {
                if let Some(name) = self.last_name(content) {
                    self.apply_cs(true, name, ctx);
                }
            }
            b"CS" => {
                if let Some(name) = self.last_name(content) {
                    self.apply_cs(false, name, ctx);
                }
            }
            b"sc" | b"scn" => self.apply_sc(true, ctx),
            b"SC" | b"SCN" => self.apply_sc(false, ctx),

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
            }
            b"ET" => {}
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
                    let obj_ref = ctx.and_then(|c| c.resources.lookup_font(name_bytes));
                    self.state.font_id = out.intern_font(name_bytes, obj_ref);
                    self.state.font_size = size as f32;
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
                    self.emit_string_op(op, content, out)?;
                }
            }
            b"TJ" => {
                if self.op_len >= 1
                    && let Operand::Array { start, len } = self.operands[self.op_len - 1]
                {
                    let s = start as usize;
                    let e = s.saturating_add(len as usize).min(self.array_scratch.len());
                    for idx in s..e {
                        let elem = self.array_scratch[idx];
                        match elem {
                            Operand::Num(adj) => {
                                let tx = ((-adj as f32) / 1000.0)
                                    * self.state.font_size
                                    * self.state.h_scale;
                                self.text_matrix =
                                    Matrix2D::translate(tx, 0.0).concat(self.text_matrix);
                            }
                            Operand::LitString(_) | Operand::HexString(_) => {
                                self.emit_string_op(elem, content, out)?;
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
                    self.emit_string_op(op, content, out)?;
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
                    self.emit_string_op(op, content, out)?;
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
            b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {}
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
            self.state.fill_color = rgba;
        } else {
            self.state.stroke_cs = out_kind;
            self.state.stroke_cs_len = 0;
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
    }

    fn apply_ext_gstate<'d, 'a>(&mut self, name: &[u8], ctx: &mut PageCtx<'d, 'a>)
    where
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

        if self.gs_cache.len() < MAX_GS_CACHE_ENTRIES {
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
        if let Some(kind) = parse_colorspace_name(name) {
            let color = rgba_from_gray_f32(0.0, alpha);
            if is_fill {
                self.state.fill_cs = kind;
                self.state.fill_cs_len = 0;
                self.state.fill_color = color;
            } else {
                self.state.stroke_cs = kind;
                self.state.stroke_cs_len = 0;
                self.state.stroke_color = color;
            }
            return;
        }
        let mut buf = [0u8; 32];
        let ln = name.len().min(32);
        buf[..ln].copy_from_slice(&name[..ln]);

        let mut init_color = rgba_from_gray_f32(0.0, alpha);
        let mut kind = ColorSpaceKind::Named;
        if let Some(page_ctx) = ctx
            && let Some(idx) = self.lookup_cached_cs(name, page_ctx)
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
            self.state.fill_color = init_color;
        } else {
            self.state.stroke_cs = kind;
            self.state.stroke_cs_name = buf;
            self.state.stroke_cs_len = ln as u8;
            self.state.stroke_color = init_color;
        }
    }

    fn apply_sc<'d, 'a>(&mut self, is_fill: bool, ctx: Option<&mut PageCtx<'d, 'a>>)
    where
        'd: 'a,
    {
        let mut nums = [0.0f32; 8];
        let mut count = 0usize;
        for &op in &self.operands[..self.op_len] {
            if let Operand::Num(v) = op
                && count < 8
            {
                nums[count] = v as f32;
                count += 1;
            }
        }
        if count == 0 {
            return;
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
            } else {
                self.state.stroke_color = rgba;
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
        } else {
            self.state.stroke_color = rgba;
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
        let Some((sh_obj, sh_back)) = ctx.resources.lookup_shading_obj(name) else {
            return Ok(());
        };
        let res = ctx.doc.resolve_obj(sh_obj, sh_back, ctx.arena)?;
        let dict = match res.obj {
            PdfObj::Dict(d) => d,
            PdfObj::Stream(s) => s.dict,
            _ => return Ok(()),
        };
        let b = res.backing;

        let Some(st_raw) = PdfObj::dict_get_raw(dict, b, b"ShadingType") else {
            return Ok(());
        };
        let st = ctx
            .doc
            .resolve_obj(st_raw, b, ctx.arena)?
            .obj
            .as_int()
            .unwrap_or(0);
        if st != 1 && st != 2 && st != 3 {
            return Ok(());
        }

        let Some(cs_raw) = PdfObj::dict_get_raw(dict, b, b"ColorSpace") else {
            return Ok(());
        };
        let Some(cs) = parse_pdf_colorspace(ctx.doc, cs_raw, b, ctx.arena, 0) else {
            return Ok(());
        };

        let domain = match PdfObj::dict_get_raw(dict, b, b"Domain") {
            Some(dr) => read_f32_vec(ctx.doc, dr, b, ctx.arena).unwrap_or_default(),
            None => Vec::new(),
        };
        let bbox = match PdfObj::dict_get_raw(dict, b, b"BBox") {
            Some(br) => {
                let vals = read_f32_vec(ctx.doc, br, b, ctx.arena).unwrap_or_default();
                if vals.len() == 4 {
                    let (p0x, p0y) = self.state.ctm.transform_point(vals[0], vals[1]);
                    let (p1x, p1y) = self.state.ctm.transform_point(vals[2], vals[1]);
                    let (p2x, p2y) = self.state.ctm.transform_point(vals[2], vals[3]);
                    let (p3x, p3y) = self.state.ctm.transform_point(vals[0], vals[3]);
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

        let Some(fn_raw) = PdfObj::dict_get_raw(dict, b, b"Function") else {
            return Ok(());
        };
        let fn_res = ctx.doc.resolve_obj(fn_raw, b, ctx.arena)?;
        let funcs: Vec<PdfFunction> = match fn_res.obj {
            PdfObj::Array(arr) => {
                let mut list = Vec::with_capacity(arr.len());
                for &elem in arr {
                    list.push(parse_pdf_function(
                        ctx.doc,
                        elem,
                        fn_res.backing,
                        ctx.arena,
                    )?);
                }
                list
            }
            _ => vec![parse_pdf_function(
                ctx.doc,
                fn_res.obj,
                fn_res.backing,
                ctx.arena,
            )?],
        };
        if funcs.is_empty() {
            return Ok(());
        }

        let alpha = (self.state.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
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
            let Some(inv_matrix) = sh_mat.concat(self.state.ctm).invert() else {
                return Ok(());
            };
            let dom = if domain.len() >= 4 {
                [domain[0], domain[1], domain[2], domain[3]]
            } else {
                [0.0, 1.0, 0.0, 1.0]
            };
            let Ok(func_idx) = u32::try_from(out.shading_funcs.len()) else {
                return Ok(());
            };
            out.shading_funcs.push(ShadingFuncEntry { funcs, cs });
            let draw = ShadingDraw {
                kind: ShadingKind::FunctionBased {
                    inv_matrix,
                    domain: dom,
                    func_idx,
                    bbox,
                },
                clip_id: self.state.clip_id,
                blend_mode: self.state.blend_mode,
                alpha,
                bbox,
                lut_idx: 0,
            };
            if let Some(idx) = out.shadings.push(draw, [0u32; 256]) {
                out.push_batch(DrawKind::Shading, idx, 1);
            }
            return Ok(());
        }

        let Some(coords_raw) = PdfObj::dict_get_raw(dict, b, b"Coords") else {
            return Ok(());
        };
        let coords_arr = read_f32_vec(ctx.doc, coords_raw, b, ctx.arena)?;
        let (t0, t1) = if domain.len() >= 2 {
            (domain[0], domain[1])
        } else {
            (0.0, 1.0)
        };
        let (extend0, extend1) = match PdfObj::dict_get_raw(dict, b, b"Extend") {
            Some(er) => {
                let er_res = ctx.doc.resolve_obj(er, b, ctx.arena)?;
                if let Some(arr) = er_res.obj.as_array()
                    && arr.len() >= 2
                {
                    let e0 = ctx
                        .doc
                        .resolve_obj(arr[0], er_res.backing, ctx.arena)?
                        .obj
                        .as_bool()
                        .unwrap_or(false);
                    let e1 = ctx
                        .doc
                        .resolve_obj(arr[1], er_res.backing, ctx.arena)?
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
            let (x0, y0) = self.state.ctm.transform_point(coords_arr[0], coords_arr[1]);
            let (x1, y1) = self.state.ctm.transform_point(coords_arr[2], coords_arr[3]);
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
            let (x0, y0) = self.state.ctm.transform_point(coords_arr[0], coords_arr[1]);
            let (x1, y1) = self.state.ctm.transform_point(coords_arr[3], coords_arr[4]);
            let s = self.state.ctm.scale_factor();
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
            return Ok(());
        };

        let draw = ShadingDraw {
            kind,
            clip_id: self.state.clip_id,
            blend_mode: self.state.blend_mode,
            alpha,
            bbox,
            lut_idx: 0,
        };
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

        if !self.path_verbs.is_empty() {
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
            out.paths.push_style_ex(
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
            );
            out.push_batch(DrawKind::Path, path_idx, 1);
        }

        self.apply_pending_clip(out);
        self.path_verbs.clear();
        self.path_coords.clear();
        self.has_cur_pt = false;
        Ok(())
    }

    fn emit_string_op(
        &mut self,
        op: Operand,
        content: &[u8],
        out: &mut DisplayList,
    ) -> Result<(), PdfError> {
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

        let start = u32::try_from(out.glyphs.len()).map_err(|_| PdfError::InvalidContentStream)?;
        let count =
            u32::try_from(self.text_scratch.len()).map_err(|_| PdfError::InvalidContentStream)?;

        let font_base = Matrix2D::new(
            self.state.font_size * self.state.h_scale,
            0.0,
            0.0,
            self.state.font_size,
            0.0,
            self.state.text_rise,
        );

        for idx in 0..self.text_scratch.len() {
            let ch = self.text_scratch[idx];
            let trm = font_base.concat(self.text_matrix).concat(self.state.ctm);
            let (gx, gy) = (trm.e, trm.f);
            let scale = trm.scale_factor();
            out.glyphs.push_clipped(
                gx,
                gy,
                u32::from(ch),
                self.state.font_id,
                self.state.fill_color,
                scale,
                self.state.clip_id,
            );

            let word_gap = if ch == b' ' {
                self.state.word_space
            } else {
                0.0
            };
            let tx = (0.5 * self.state.font_size + self.state.char_space + word_gap)
                * self.state.h_scale;
            self.text_matrix = Matrix2D::translate(tx, 0.0).concat(self.text_matrix);
        }

        out.push_batch(DrawKind::GlyphRun, start, count);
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

        // Fast path: cached Form XObject with no resources (zero arena allocations / decodes).
        if obj_num != 0
            && let Some(cache_idx) = self.form_cache.iter().position(|f| f.obj_num == obj_num)
            && (!self.form_cache[cache_idx].has_resources
                || self.form_cache[cache_idx].empty_resources)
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

        let subtype_raw = PdfObj::dict_get_raw(stm.dict, stm_backing, b"Subtype")
            .ok_or(PdfError::InvalidContentStream)?;
        let subtype_res = ctx.doc.resolve_obj(subtype_raw, stm_backing, ctx.arena)?;
        let subtype = subtype_res
            .obj
            .as_name(subtype_res.backing)
            .ok_or(PdfError::InvalidContentStream)?;

        match subtype {
            b"Image" => {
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
                out.images.push_ex(
                    dst_rect,
                    src_ref,
                    self.state.ctm.to_array(),
                    self.state.clip_id,
                    self.state.blend_mode,
                    image_mask,
                    self.state.fill_color,
                    decode_invert,
                );
                out.push_batch(DrawKind::Image, idx, 1);
            }
            b"Form" => {
                if obj_num != 0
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

                if obj_num != 0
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
                        decoded: form_bytes,
                    });
                    let res_pair = res_raw.map(|r| (r, stm_backing));
                    return self.exec_cached_form(cache_idx, obj_num, res_pair, ctx, out);
                }

                let res_pair = res_raw.map(|r| (r, stm_backing));
                self.run_form_body(obj_num, matrix, bbox, &form_bytes, res_pair, ctx, out)?;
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
        let matrix = self.form_cache[cache_idx].matrix;
        let bbox = self.form_cache[cache_idx].bbox;
        let form_bytes = core::mem::take(&mut self.form_cache[cache_idx].decoded);
        let res = self.run_form_body(obj_num, matrix, bbox, &form_bytes, res_pair, ctx, out);
        self.form_cache[cache_idx].decoded = form_bytes;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_form_body<'d, 'a>(
        &mut self,
        obj_num: u32,
        matrix: Option<Matrix2D>,
        bbox: Option<[f32; 4]>,
        form_bytes: &[u8],
        res_pair: Option<(PdfObj<'a>, &'a [u8])>,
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

        self.has_cur_pt = false;
        ctx.form_stack[ctx.form_depth] = obj_num;
        ctx.form_depth += 1;

        let res = (|| -> Result<(), PdfError> {
            if let Some(form_m) = matrix {
                self.state.ctm = form_m.concat(self.state.ctm);
            }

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

        res
    }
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
        b"DeviceGray" | b"G" => Some(ColorSpaceKind::Gray),
        b"DeviceRGB" | b"RGB" => Some(ColorSpaceKind::Rgb),
        b"DeviceCMYK" | b"CMYK" => Some(ColorSpaceKind::Cmyk),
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

fn skip_inline_image(lexer: &mut SimdLexer<'_>) -> Result<(), PdfError> {
    let data = lexer.data();
    let mut is_flate = false;
    let mut expect_filter = false;
    loop {
        match lexer.next_token()? {
            Some(Token::Keyword(kw)) if kw.as_bytes(data) == Some(b"ID") => break,
            Some(Token::Name(sp)) => {
                let n = sp.as_bytes(data).unwrap_or(&[]);
                if expect_filter && (n == b"Fl" || n == b"FlateDecode") {
                    is_flate = true;
                }
                expect_filter = n == b"F" || n == b"Filter";
            }
            Some(_) => {
                if expect_filter {
                    expect_filter = false;
                }
            }
            None => return Err(PdfError::InvalidContentStream),
        }
    }

    let mut pos = lexer.pos();
    let skipped_ws = pos < data.len() && is_pdf_ws(data[pos]);
    if skipped_ws {
        pos += 1;
    }

    let start = pos;
    let mut scan_from = start;
    if is_flate
        && let Ok(consumed) = crate::inflate::zlib_consumed_len(&data[start..], 64 * 1024 * 1024)
    {
        let mut q = start.saturating_add(consumed);
        while q < data.len() && is_pdf_ws(data[q]) {
            q += 1;
        }
        if q + 2 <= data.len()
            && data[q] == b'E'
            && data[q + 1] == b'I'
            && (q + 2 == data.len() || is_ws_or_delim(data[q + 2]))
        {
            lexer.set_pos(q + 2);
            return Ok(());
        }
        scan_from = start.saturating_add(consumed);
    }

    let mut p = scan_from;
    while p + 2 <= data.len() {
        if data[p] == b'E'
            && data[p + 1] == b'I'
            && p > 0
            && is_pdf_ws(data[p - 1])
            && (p + 2 == data.len() || is_ws_or_delim(data[p + 2]))
        {
            lexer.set_pos(p + 2);
            return Ok(());
        }
        p += 1;
    }

    Err(PdfError::InvalidContentStream)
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

    let mut ctx = PageCtx {
        doc,
        resources: page.resources,
        arena,
        form_stack: [0; MAX_FORM_DEPTH],
        form_depth: 0,
        form_invocations: 0,
        ops_executed: 0,
    };
    interp.reset();
    for_each_page_content(doc, &page, arena, |chunk| {
        interp.execute_stream(chunk, Some(&mut ctx), out)
    })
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
        // 5: Path (after inline image, idx 2)
        assert_eq!(dl.batches.len(), 6);
        assert_eq!(dl.batches[0].kind, DrawKind::Path);
        assert_eq!(dl.batches[1].kind, DrawKind::GlyphRun);
        assert_eq!(dl.batches[2].kind, DrawKind::Image);
        assert_eq!(dl.batches[3].kind, DrawKind::Path);
        assert_eq!(dl.batches[4].kind, DrawKind::GlyphRun);
        assert_eq!(dl.batches[5].kind, DrawKind::Path);

        assert_eq!(dl.images.len(), 1);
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
}
