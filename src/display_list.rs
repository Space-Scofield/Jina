//! Structure-of-Arrays (SoA) Display List and 32-byte-aligned vector storage.
//!
//! Designed for cache-friendly, zero-dependency, AVX2-ready rasterization and
//! painter's-order Z-batching.

use core::fmt;
use core::mem::size_of;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error, realloc};

use crate::Span;
use crate::pdf::ObjRef;

/// Required byte alignment for AVX2 `_mm256_load_ps` operations.
pub const AVX2_ALIGN: usize = 32;

const EMPTY_F32_SENTINEL: NonNull<f32> =
    NonNull::new(core::ptr::without_provenance_mut::<f32>(AVX2_ALIGN)).expect("non-zero");

/// Computes a 32-byte-aligned [`Layout`] for `cap` `f32` elements, panicking on overflow.
#[inline]
fn layout_for(cap: usize) -> Layout {
    let bytes = cap
        .checked_mul(size_of::<f32>())
        .expect("AlignedF32Vec capacity byte size overflow");
    Layout::from_size_align(bytes, AVX2_ALIGN).expect("AlignedF32Vec layout exceeds isize::MAX")
}

/// Contiguous `f32` vector whose backing buffer is always 32-byte aligned for AVX2 loads.
pub struct AlignedF32Vec {
    ptr: NonNull<f32>,
    len: usize,
    cap: usize,
}

// SAFETY: AlignedF32Vec owns its heap allocation exclusively with no interior
// mutability or thread-local state, and `f32` is `Send`.
unsafe impl Send for AlignedF32Vec {}

// SAFETY: AlignedF32Vec only grants shared `&[f32]` access through `&self`
// (`f32` is `Sync`) and requires `&mut self` for any mutation.
unsafe impl Sync for AlignedF32Vec {}

impl AlignedF32Vec {
    /// Creates an empty `AlignedF32Vec` with a 32-byte-aligned sentinel pointer and zero capacity.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ptr: EMPTY_F32_SENTINEL,
            len: 0,
            cap: 0,
        }
    }

    /// Creates an empty `AlignedF32Vec` preallocated for at least `cap` elements.
    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let layout = layout_for(cap);
        // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<f32>() == 4`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<f32>()) else {
            handle_alloc_error(layout);
        };
        Self { ptr, len: 0, cap }
    }

    /// Returns the number of elements stored in the vector.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the number of elements the vector can hold without reallocating.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns `true` if the vector contains zero elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears all elements without releasing the underlying 32-byte-aligned buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns a 32-byte-aligned pointer to the start of the buffer.
    #[inline]
    pub const fn as_ptr(&self) -> *const f32 {
        self.ptr.as_ptr()
    }

    /// Returns a 32-byte-aligned mutable pointer to the start of the buffer.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr.as_ptr()
    }

    /// Returns a shared slice of the initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: When `cap == 0`, `len == 0` and `ptr` is the non-null aligned
        // sentinel (32), valid for a zero-length slice. When `cap > 0`, `ptr`
        // points to a live allocation initialized for `len` elements.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice of the initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: Same invariants as `as_slice`, with exclusive `&mut self` borrow.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Ensures capacity for at least `additional` more elements beyond `self.len()`.
    pub fn reserve(&mut self, additional: usize) {
        let needed = self
            .len
            .checked_add(additional)
            .expect("AlignedF32Vec capacity overflow");
        if needed <= self.cap {
            return;
        }
        let new_cap = self.cap.saturating_mul(2).max(needed).max(8);
        let new_layout = layout_for(new_cap);

        if self.cap == 0 {
            // SAFETY: `new_layout.size() > 0` because `new_cap >= 8`.
            let raw = unsafe { alloc(new_layout) };
            let Some(ptr) = NonNull::new(raw.cast::<f32>()) else {
                handle_alloc_error(new_layout);
            };
            self.ptr = ptr;
            self.cap = new_cap;
        } else {
            let old_layout = layout_for(self.cap);
            // SAFETY: `self.ptr` was allocated by the global allocator with
            // `old_layout`, `new_layout.size() > 0`, and `old_layout.align() == new_layout.align()`.
            let raw = unsafe {
                realloc(
                    self.ptr.as_ptr().cast::<u8>(),
                    old_layout,
                    new_layout.size(),
                )
            };
            let Some(ptr) = NonNull::new(raw.cast::<f32>()) else {
                handle_alloc_error(new_layout);
            };
            self.ptr = ptr;
            self.cap = new_cap;
        }
    }

    /// Appends a single `f32` value to the end of the vector.
    #[inline]
    pub fn push(&mut self, val: f32) {
        if self.len == self.cap {
            self.reserve(1);
        }
        // SAFETY: `self.len < self.cap` is guaranteed above, so `ptr.add(len)` is
        // within the allocated buffer and 4-byte aligned for `f32`.
        unsafe {
            self.ptr.as_ptr().add(self.len).write(val);
        }
        self.len += 1;
    }

    /// Appends all elements from `slice` to the vector.
    pub fn extend_from_slice(&mut self, slice: &[f32]) {
        if slice.is_empty() {
            return;
        }
        self.reserve(slice.len());
        // SAFETY: `reserve(slice.len())` guarantees capacity for `slice.len()`
        // elements at `ptr.add(len)`. Source and destination cannot overlap due
        // to `&mut self` exclusivity, and both are aligned for `f32`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                slice.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                slice.len(),
            );
        }
        self.len += slice.len();
    }
}

impl Drop for AlignedF32Vec {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = layout_for(self.cap);
            // SAFETY: `self.cap > 0` implies `self.ptr` was allocated via the
            // global allocator with `layout_for(self.cap)` and has not been freed.
            unsafe {
                dealloc(self.ptr.as_ptr().cast::<u8>(), layout);
            }
        }
    }
}

impl Clone for AlignedF32Vec {
    fn clone(&self) -> Self {
        if self.len == 0 {
            return Self::new();
        }
        let mut out = Self::with_capacity(self.len);
        out.extend_from_slice(self.as_slice());
        out
    }
}

impl Default for AlignedF32Vec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for AlignedF32Vec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl Deref for AlignedF32Vec {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedF32Vec {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl PartialEq for AlignedF32Vec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// ISO 32000-1 §8.3.3 row-vector 2D affine transformation matrix `[a, b, c, d, e, f]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Matrix2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub e: f32,
    pub f: f32,
}

impl Matrix2D {
    /// Identity transformation matrix.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    /// Constructs a `Matrix2D` from its six components `[a, b, c, d, e, f]`.
    #[inline]
    pub const fn new(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Self {
        Self { a, b, c, d, e, f }
    }

    /// Constructs a pure translation matrix.
    #[inline]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self::new(1.0, 0.0, 0.0, 1.0, tx, ty)
    }

    /// Constructs a pure scaling matrix.
    #[inline]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self::new(sx, 0.0, 0.0, sy, 0.0, 0.0)
    }

    /// Returns the components as a flat `[a, b, c, d, e, f]` array.
    #[inline]
    pub const fn to_array(self) -> [f32; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }

    /// Constructs a `Matrix2D` from a `[a, b, c, d, e, f]` array.
    #[inline]
    pub const fn from_array(m: [f32; 6]) -> Self {
        Self::new(m[0], m[1], m[2], m[3], m[4], m[5])
    }

    /// Row-vector concatenation `self * rhs` (applies `self` first, then `rhs`).
    #[inline]
    pub fn concat(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.b * rhs.c,
            b: self.a * rhs.b + self.b * rhs.d,
            c: self.c * rhs.a + self.d * rhs.c,
            d: self.c * rhs.b + self.d * rhs.d,
            e: self.e * rhs.a + self.f * rhs.c + rhs.e,
            f: self.e * rhs.b + self.f * rhs.d + rhs.f,
        }
    }

    /// Transforms a 2D point `(x, y)` using row-vector multiplication.
    #[inline]
    pub fn transform_point(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    /// Transforms the unit square `[0, 1] x [0, 1]` and returns `[min_x, min_y, max_x, max_y]`.
    #[inline]
    pub fn transform_unit_square_bbox(self) -> [f32; 4] {
        let (x0, y0) = self.transform_point(0.0, 0.0);
        let (x1, y1) = self.transform_point(1.0, 0.0);
        let (x2, y2) = self.transform_point(0.0, 1.0);
        let (x3, y3) = self.transform_point(1.0, 1.0);

        let min_x = x0.min(x1).min(x2).min(x3);
        let min_y = y0.min(y1).min(y2).min(y3);
        let max_x = x0.max(x1).max(x2).max(x3);
        let max_y = y0.max(y1).max(y2).max(y3);
        [min_x, min_y, max_x, max_y]
    }

    /// Returns the maximum axis scale magnitude of this matrix.
    #[inline]
    pub fn scale_factor(self) -> f32 {
        (self.a * self.a + self.b * self.b)
            .sqrt()
            .max((self.c * self.c + self.d * self.d).sqrt())
    }

    /// Computes the inverse matrix, returning `None` if singular or non-finite.
    #[inline]
    pub fn invert(self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let inv = Self {
            a: self.d * inv_det,
            b: -self.b * inv_det,
            c: -self.c * inv_det,
            d: self.a * inv_det,
            e: (self.c * self.f - self.d * self.e) * inv_det,
            f: (self.b * self.e - self.a * self.f) * inv_det,
        };
        if inv.a.is_finite()
            && inv.b.is_finite()
            && inv.c.is_finite()
            && inv.d.is_finite()
            && inv.e.is_finite()
            && inv.f.is_finite()
        {
            Some(inv)
        } else {
            None
        }
    }
}

impl Default for Matrix2D {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Opaque black in packed RGBA8888 format.
pub const COLOR_BLACK: u32 = rgba8(0, 0, 0, 255);

/// Opaque white in packed RGBA8888 format.
pub const COLOR_WHITE: u32 = rgba8(255, 255, 255, 255);

/// Packs 8-bit `(r, g, b, a)` channels into little-endian RGBA8888 `u32`.
#[inline]
pub const fn rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

#[inline]
fn unit_to_u8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// Converts normalized `DeviceRGB` floats `[0.0, 1.0]` + `alpha` into packed RGBA8888.
#[inline]
pub fn rgba_from_rgb_f32(r: f32, g: f32, b: f32, alpha: f32) -> u32 {
    rgba8(
        unit_to_u8(r),
        unit_to_u8(g),
        unit_to_u8(b),
        unit_to_u8(alpha),
    )
}

/// Converts a normalized `DeviceGray` float `[0.0, 1.0]` + `alpha` into packed RGBA8888.
#[inline]
pub fn rgba_from_gray_f32(g: f32, alpha: f32) -> u32 {
    let gray = unit_to_u8(g);
    rgba8(gray, gray, gray, unit_to_u8(alpha))
}

/// Converts normalized `DeviceCMYK` floats `[0.0, 1.0]` + `alpha` into packed RGBA8888.
#[inline]
pub fn rgba_from_cmyk_f32(c: f32, m: f32, y: f32, k: f32, alpha: f32) -> u32 {
    let c = clamp_unit(c);
    let m = clamp_unit(m);
    let y = clamp_unit(y);
    let k = clamp_unit(k);
    let inv_k = 1.0 - k;
    let r = (1.0 - c) * inv_k;
    let g = (1.0 - m) * inv_k;
    let b = (1.0 - y) * inv_k;
    rgba8(
        unit_to_u8(r),
        unit_to_u8(g),
        unit_to_u8(b),
        unit_to_u8(alpha),
    )
}

/// Glyph flag: `glyph_id` is a raw TrueType/CFF/Type1 GID rather than a Unicode codepoint or CID.
pub const GLYPH_FLAG_RAW_GID: u8 = 1;

/// Glyph flag: glyph should be stroked/filled/clipped via direct vector outline path.
pub const GLYPH_FLAG_DIRECT_VECTOR: u8 = 2;

/// Structure-of-Arrays storage for positioned glyph draws.
#[derive(Debug, Clone, Default)]
pub struct GlyphRunSoA {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub glyph_id: Vec<u32>,
    pub char_codes: Vec<u32>,
    pub font_id: Vec<u16>,
    pub color: Vec<u32>,
    pub scale: Vec<f32>,
    pub clip_id: Vec<u32>,
    pub matrices: Vec<[f32; 6]>,
    pub render_modes: Vec<u8>,
    pub stroke_colors: Vec<u32>,
    pub line_widths: Vec<f32>,
    pub dashes: Vec<DashSpec>,
    pub dash_values: Vec<f32>,
    pub blend_modes: Vec<BlendMode>,
    pub smask_ids: Vec<u32>,
    pub fill_patterns: Vec<u32>,
    pub stroke_patterns: Vec<u32>,
    pub flags: Vec<u8>,
}

impl GlyphRunSoA {
    /// Creates an empty `GlyphRunSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a single positioned glyph across all parallel arrays (`clip_id = 0`).
    #[inline]
    pub fn push(&mut self, x: f32, y: f32, glyph_id: u32, font_id: u16, color: u32, scale: f32) {
        self.push_clipped(x, y, glyph_id, font_id, color, scale, 0);
    }

    /// Appends a single positioned glyph with an explicit clip-node ID.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_clipped(
        &mut self,
        x: f32,
        y: f32,
        glyph_id: u32,
        font_id: u16,
        color: u32,
        scale: f32,
        clip_id: u32,
    ) {
        self.push_full(
            x,
            y,
            glyph_id,
            glyph_id,
            font_id,
            color,
            scale,
            clip_id,
            [scale, 0.0, 0.0, scale, x, y],
            0,
            0,
            1.0,
            DashSpec::default(),
            BlendMode::Normal,
            0,
            0,
            0,
            0,
        );
    }

    /// Appends a single positioned glyph with full text rendering matrix, stroke/dash, blend, mask, pattern, and flags.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_full(
        &mut self,
        x: f32,
        y: f32,
        glyph_id: u32,
        char_code: u32,
        font_id: u16,
        color: u32,
        scale: f32,
        clip_id: u32,
        matrix: [f32; 6],
        render_mode: u8,
        stroke_color: u32,
        line_width: f32,
        dash: DashSpec,
        blend_mode: BlendMode,
        smask_id: u32,
        fill_pattern: u32,
        stroke_pattern: u32,
        flags: u8,
    ) {
        self.x.push(x);
        self.y.push(y);
        self.glyph_id.push(glyph_id);
        self.char_codes.push(char_code);
        self.font_id.push(font_id);
        self.color.push(color);
        self.scale.push(scale);
        self.clip_id.push(clip_id);
        self.matrices.push(matrix);
        self.render_modes.push(render_mode);
        self.stroke_colors.push(stroke_color);
        self.line_widths.push(line_width);
        self.dashes.push(dash);
        self.blend_modes.push(blend_mode);
        self.smask_ids.push(smask_id);
        self.fill_patterns.push(fill_pattern);
        self.stroke_patterns.push(stroke_pattern);
        self.flags.push(flags);
    }

    /// Appends dash lengths into `dash_values` and returns the corresponding [`DashSpec`].
    #[inline]
    pub fn push_dash(&mut self, values: &[f32], phase: f32) -> DashSpec {
        if values.is_empty() {
            return DashSpec::default();
        }
        let Ok(offset) = u32::try_from(self.dash_values.len()) else {
            return DashSpec::default();
        };
        let len = values.len().min(u16::MAX as usize);
        self.dash_values.extend_from_slice(&values[..len]);
        DashSpec {
            offset,
            len: len as u16,
            phase,
        }
    }

    /// Returns the dash array slice for glyph `idx`.
    #[inline]
    pub fn dash_slice(&self, idx: usize) -> &[f32] {
        let Some(&d) = self.dashes.get(idx) else {
            return &[];
        };
        if d.len == 0 {
            return &[];
        }
        let s = d.offset as usize;
        let e = s.saturating_add(d.len as usize);
        self.dash_values.get(s..e).unwrap_or(&[])
    }

    /// Returns the number of stored glyphs.
    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns `true` if no glyphs are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Clears all glyph arrays while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.glyph_id.clear();
        self.char_codes.clear();
        self.font_id.clear();
        self.color.clear();
        self.scale.clear();
        self.clip_id.clear();
        self.matrices.clear();
        self.render_modes.clear();
        self.stroke_colors.clear();
        self.line_widths.clear();
        self.dashes.clear();
        self.dash_values.clear();
        self.blend_modes.clear();
        self.smask_ids.clear();
        self.fill_patterns.clear();
        self.stroke_patterns.clear();
        self.flags.clear();
    }

    /// Reserves capacity for at least `additional` more glyphs in all arrays.
    pub fn reserve(&mut self, additional: usize) {
        self.x.reserve(additional);
        self.y.reserve(additional);
        self.glyph_id.reserve(additional);
        self.char_codes.reserve(additional);
        self.font_id.reserve(additional);
        self.color.reserve(additional);
        self.scale.reserve(additional);
        self.clip_id.reserve(additional);
        self.matrices.reserve(additional);
        self.render_modes.reserve(additional);
        self.stroke_colors.reserve(additional);
        self.line_widths.reserve(additional);
        self.dashes.reserve(additional);
        self.blend_modes.reserve(additional);
        self.smask_ids.reserve(additional);
        self.fill_patterns.reserve(additional);
        self.stroke_patterns.reserve(additional);
        self.flags.reserve(additional);
    }
}

/// Path verb: `moveTo` (consumes 2 coords: `x, y`).
pub const VERB_MOVE: u8 = 0;

/// Path verb: `lineTo` (consumes 2 coords: `x, y`).
pub const VERB_LINE: u8 = 1;

/// Path verb: `curveTo` cubic Bézier (consumes 6 coords: `x1, y1, x2, y2, x3, y3`).
pub const VERB_CUBIC: u8 = 2;

/// Path verb: `closePath` (consumes 0 coords).
pub const VERB_CLOSE: u8 = 3;

/// Winding rule for path filling.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero = 0,
    EvenOdd = 1,
}

/// Path painting mode corresponding to PDF path-painting operators.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintMode {
    Fill = 1,
    Stroke = 2,
    FillStroke = 3,
}

/// Per-path style and index range into `PathSoA::verbs` and `PathSoA::coords`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathStyle {
    pub verb_start: u32,
    pub verb_count: u32,
    pub coord_start: u32,
    pub fill_color: u32,
    pub stroke_color: u32,
    pub line_width: f32,
    pub miter_limit: f32,
    pub line_cap: u8,
    pub line_join: u8,
    pub paint_mode: PaintMode,
    pub fill_rule: FillRule,
    pub clip_id: u32,
}

/// PDF separable and non-separable blend modes supported by the compositor (ISO 32000-1 §11.3.5).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal = 0,
    Multiply = 1,
    Screen = 2,
    Overlay = 3,
    Darken = 4,
    Lighten = 5,
    ColorDodge = 6,
    ColorBurn = 7,
    HardLight = 8,
    SoftLight = 9,
    Difference = 10,
    Exclusion = 11,
    Hue = 12,
    Saturation = 13,
    Color = 14,
    Luminosity = 15,
}

impl BlendMode {
    /// Parses a PDF `/BM` name without leading `/`.
    #[inline]
    pub fn from_pdf_name(name: &[u8]) -> Option<Self> {
        match name {
            b"Normal" | b"Compatible" => Some(Self::Normal),
            b"Multiply" => Some(Self::Multiply),
            b"Screen" => Some(Self::Screen),
            b"Overlay" => Some(Self::Overlay),
            b"Darken" => Some(Self::Darken),
            b"Lighten" => Some(Self::Lighten),
            b"ColorDodge" => Some(Self::ColorDodge),
            b"ColorBurn" => Some(Self::ColorBurn),
            b"HardLight" => Some(Self::HardLight),
            b"SoftLight" => Some(Self::SoftLight),
            b"Difference" => Some(Self::Difference),
            b"Exclusion" => Some(Self::Exclusion),
            b"Hue" => Some(Self::Hue),
            b"Saturation" => Some(Self::Saturation),
            b"Color" => Some(Self::Color),
            b"Luminosity" => Some(Self::Luminosity),
            _ => None,
        }
    }
}

/// Compact dash descriptor referencing a slice in a flat `f32` pool.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DashSpec {
    pub offset: u32,
    pub len: u16,
    pub phase: f32,
}

/// Structure-of-Arrays storage for vector paths with 32-byte-aligned coordinates.
#[derive(Debug, Clone, Default)]
pub struct PathSoA {
    pub verbs: Vec<u8>,
    pub coords: AlignedF32Vec,
    pub styles: Vec<PathStyle>,
    pub blend_modes: Vec<BlendMode>,
    pub dashes: Vec<DashSpec>,
    pub dash_values: Vec<f32>,
    pub bboxes: Vec<[f32; 4]>,
    pub fill_patterns: Vec<u32>,
    pub stroke_patterns: Vec<u32>,
    pub smask_ids: Vec<u32>,
}

impl PathSoA {
    /// Creates an empty `PathSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a path style along with parallel blend mode, dash specification, and user-space bbox.
    #[inline]
    pub fn push_style_ex(
        &mut self,
        style: PathStyle,
        blend_mode: BlendMode,
        dash: DashSpec,
        bbox: [f32; 4],
    ) {
        self.push_style_full(style, blend_mode, dash, bbox, 0, 0, 0);
    }

    /// Appends a path style with blend mode, dash, bbox, fill/stroke pattern IDs, and soft-mask ID.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_style_full(
        &mut self,
        style: PathStyle,
        blend_mode: BlendMode,
        dash: DashSpec,
        bbox: [f32; 4],
        fill_pattern: u32,
        stroke_pattern: u32,
        smask_id: u32,
    ) {
        self.styles.push(style);
        self.blend_modes.push(blend_mode);
        self.dashes.push(dash);
        self.bboxes.push(bbox);
        self.fill_patterns.push(fill_pattern);
        self.stroke_patterns.push(stroke_pattern);
        self.smask_ids.push(smask_id);
    }

    /// Appends dash lengths into `dash_values` and returns the corresponding [`DashSpec`].
    #[inline]
    pub fn push_dash(&mut self, values: &[f32], phase: f32) -> DashSpec {
        if values.is_empty() {
            return DashSpec::default();
        }
        let Ok(offset) = u32::try_from(self.dash_values.len()) else {
            return DashSpec::default();
        };
        let len = values.len().min(u16::MAX as usize);
        self.dash_values.extend_from_slice(&values[..len]);
        DashSpec {
            offset,
            len: len as u16,
            phase,
        }
    }

    /// Returns the dash array slice for path `idx`.
    #[inline]
    pub fn dash_slice(&self, idx: usize) -> &[f32] {
        let Some(&d) = self.dashes.get(idx) else {
            return &[];
        };
        if d.len == 0 {
            return &[];
        }
        let s = d.offset as usize;
        let e = s.saturating_add(d.len as usize);
        self.dash_values.get(s..e).unwrap_or(&[])
    }

    /// Returns the blend mode for path `idx`, defaulting to [`BlendMode::Normal`].
    #[inline]
    pub fn blend_mode(&self, idx: usize) -> BlendMode {
        self.blend_modes
            .get(idx)
            .copied()
            .unwrap_or(BlendMode::Normal)
    }

    /// Returns the dash specification for path `idx`, defaulting to solid.
    #[inline]
    pub fn dash(&self, idx: usize) -> DashSpec {
        self.dashes.get(idx).copied().unwrap_or_default()
    }

    /// Returns the precomputed user-space bounding box `[min_x, min_y, max_x, max_y]`.
    #[inline]
    pub fn bbox(&self, idx: usize) -> Option<[f32; 4]> {
        self.bboxes.get(idx).copied()
    }

    /// Returns the 1-based fill pattern index for path `idx` (`0` = solid color).
    #[inline]
    pub fn fill_pattern(&self, idx: usize) -> u32 {
        self.fill_patterns.get(idx).copied().unwrap_or(0)
    }

    /// Returns the 1-based stroke pattern index for path `idx` (`0` = solid color).
    #[inline]
    pub fn stroke_pattern(&self, idx: usize) -> u32 {
        self.stroke_patterns.get(idx).copied().unwrap_or(0)
    }

    /// Returns the 1-based soft-mask index for path `idx` (`0` = none).
    #[inline]
    pub fn smask_id(&self, idx: usize) -> u32 {
        self.smask_ids.get(idx).copied().unwrap_or(0)
    }

    /// Returns the number of styled paths.
    #[inline]
    pub fn len(&self) -> usize {
        self.styles.len()
    }

    /// Returns the total number of path verbs across all paths.
    #[inline]
    pub fn verb_count(&self) -> usize {
        self.verbs.len()
    }

    /// Returns the total number of `f32` coordinates across all paths.
    #[inline]
    pub fn coord_count(&self) -> usize {
        self.coords.len()
    }

    /// Returns `true` if no paths are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.styles.is_empty()
    }

    /// Clears all verbs, coordinates, styles, blend modes, dashes, bboxes, patterns, and masks while retaining capacity.
    pub fn clear(&mut self) {
        self.verbs.clear();
        self.coords.clear();
        self.styles.clear();
        self.blend_modes.clear();
        self.dashes.clear();
        self.dash_values.clear();
        self.bboxes.clear();
        self.fill_patterns.clear();
        self.stroke_patterns.clear();
        self.smask_ids.clear();
    }
}

/// Color space classification for raster image XObjects.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageColorSpace {
    DeviceGray = 0,
    DeviceRgb = 1,
    DeviceCmyk = 2,
    Indexed = 3,
    Unknown = 4,
}

/// Zero-copy reference to an encoded image stream in the PDF buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSpan {
    pub obj_num: u32,
    pub span: Span,
    pub width: u32,
    pub height: u32,
    pub bits_per_component: u8,
    pub color_space: ImageColorSpace,
}

/// Structure-of-Arrays storage for raster image blits.
#[derive(Debug, Clone, Default)]
pub struct ImageBlitSoA {
    pub dst_rects: Vec<[f32; 4]>,
    pub src_refs: Vec<StreamSpan>,
    pub matrices: Vec<[f32; 6]>,
    pub clip_ids: Vec<u32>,
    pub blend_modes: Vec<BlendMode>,
    pub image_masks: Vec<u8>,
    pub mask_colors: Vec<u32>,
    pub decode_inverts: Vec<u8>,
    pub smask_ids: Vec<u32>,
}

impl ImageBlitSoA {
    /// Creates an empty `ImageBlitSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a raster image blit record with default clip/mask/decode metadata.
    #[inline]
    pub fn push(&mut self, dst_rect: [f32; 4], src_ref: StreamSpan, matrix: [f32; 6]) {
        self.push_ex_masked(
            dst_rect,
            src_ref,
            matrix,
            0,
            BlendMode::Normal,
            false,
            0,
            false,
            0,
        );
    }

    /// Appends a raster image blit record with explicit clip, blend mode, mask, and decode flags.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_ex(
        &mut self,
        dst_rect: [f32; 4],
        src_ref: StreamSpan,
        matrix: [f32; 6],
        clip_id: u32,
        blend_mode: BlendMode,
        image_mask: bool,
        mask_color: u32,
        decode_invert: bool,
    ) {
        self.push_ex_masked(
            dst_rect,
            src_ref,
            matrix,
            clip_id,
            blend_mode,
            image_mask,
            mask_color,
            decode_invert,
            0,
        );
    }

    /// Appends a raster image blit record with explicit clip, blend mode, mask, decode flags, and soft-mask ID.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_ex_masked(
        &mut self,
        dst_rect: [f32; 4],
        src_ref: StreamSpan,
        matrix: [f32; 6],
        clip_id: u32,
        blend_mode: BlendMode,
        image_mask: bool,
        mask_color: u32,
        decode_invert: bool,
        smask_id: u32,
    ) {
        self.dst_rects.push(dst_rect);
        self.src_refs.push(src_ref);
        self.matrices.push(matrix);
        self.clip_ids.push(clip_id);
        self.blend_modes.push(blend_mode);
        self.image_masks.push(u8::from(image_mask));
        self.mask_colors.push(mask_color);
        self.decode_inverts.push(u8::from(decode_invert));
        self.smask_ids.push(smask_id);
    }

    /// Returns the 1-based soft-mask index for image `idx` (`0` = none).
    #[inline]
    pub fn smask_id(&self, idx: usize) -> u32 {
        self.smask_ids.get(idx).copied().unwrap_or(0)
    }

    /// Returns the number of stored image blits.
    #[inline]
    pub fn len(&self) -> usize {
        self.dst_rects.len()
    }

    /// Returns `true` if no image blits are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dst_rects.is_empty()
    }

    /// Clears all image blit arrays while retaining capacity.
    pub fn clear(&mut self) {
        self.dst_rects.clear();
        self.src_refs.clear();
        self.matrices.clear();
        self.clip_ids.clear();
        self.blend_modes.clear();
        self.image_masks.clear();
        self.mask_colors.clear();
        self.decode_inverts.clear();
        self.smask_ids.clear();
    }
}

/// Hierarchical clipping path node referencing its parent clip (`0` = unclipped root).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipNode {
    pub parent_clip_id: u32,
    pub verb_start: u32,
    pub verb_count: u32,
    pub coord_start: u32,
    pub fill_rule: FillRule,
    pub is_rect: bool,
    pub rect: [f32; 4],
}

/// Structure-of-Arrays storage for hierarchical clipping paths.
#[derive(Debug, Clone, Default)]
pub struct ClipSoA {
    pub verbs: Vec<u8>,
    pub coords: AlignedF32Vec,
    pub nodes: Vec<ClipNode>,
}

#[inline]
fn rect_approx_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() <= 1e-4
        && (a[1] - b[1]).abs() <= 1e-4
        && (a[2] - b[2]).abs() <= 1e-4
        && (a[3] - b[3]).abs() <= 1e-4
}

impl ClipSoA {
    /// Creates an empty `ClipSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an axis-aligned rectangular clip, flattening nested rect clips and deduplicating.
    pub fn push_rect_clip(&mut self, parent_clip_id: u32, rect: [f32; 4]) -> u32 {
        let mut r = [
            rect[0].min(rect[2]),
            rect[1].min(rect[3]),
            rect[0].max(rect[2]),
            rect[1].max(rect[3]),
        ];
        if !r[0].is_finite() || !r[1].is_finite() || !r[2].is_finite() || !r[3].is_finite() {
            return parent_clip_id;
        }
        let mut eff_parent = parent_clip_id;
        if parent_clip_id != 0
            && let Some(parent) = self.nodes.get((parent_clip_id - 1) as usize).copied()
            && parent.is_rect
        {
            r = [
                r[0].max(parent.rect[0]),
                r[1].max(parent.rect[1]),
                r[2].min(parent.rect[2]),
                r[3].min(parent.rect[3]),
            ];
            if rect_approx_eq(r, parent.rect) {
                return parent_clip_id;
            }
            eff_parent = parent.parent_clip_id;
        }
        if let Some(last) = self.nodes.last()
            && last.is_rect
            && last.parent_clip_id == eff_parent
            && rect_approx_eq(last.rect, r)
        {
            return self.nodes.len() as u32;
        }
        let Ok(new_id) = u32::try_from(self.nodes.len() + 1) else {
            return parent_clip_id;
        };
        self.nodes.push(ClipNode {
            parent_clip_id: eff_parent,
            verb_start: 0,
            verb_count: 0,
            coord_start: 0,
            fill_rule: FillRule::NonZero,
            is_rect: true,
            rect: r,
        });
        new_id
    }

    /// Appends a clipping path node and returns its 1-based `clip_id`.
    pub fn push_clip(
        &mut self,
        parent_clip_id: u32,
        verbs: &[u8],
        coords: &[f32],
        fill_rule: FillRule,
    ) -> u32 {
        // Detect axis-aligned rectangle paths and route them to the fast rect-clip path.
        if verbs == [VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
            && coords.len() >= 8
            && coords[..8].iter().all(|v| v.is_finite())
        {
            let [x0, y0, x1, y1, x2, y2, x3, y3] = [
                coords[0], coords[1], coords[2], coords[3], coords[4], coords[5], coords[6],
                coords[7],
            ];
            let horiz_first = (y0 - y1).abs() <= 1e-4
                && (x1 - x2).abs() <= 1e-4
                && (y2 - y3).abs() <= 1e-4
                && (x3 - x0).abs() <= 1e-4;
            let vert_first = (x0 - x1).abs() <= 1e-4
                && (y1 - y2).abs() <= 1e-4
                && (x2 - x3).abs() <= 1e-4
                && (y3 - y0).abs() <= 1e-4;
            if horiz_first || vert_first {
                return self.push_rect_clip(parent_clip_id, [x0, y0, x2, y2]);
            }
        }

        // Deduplicate verbatim repeated clip paths against parent or most recent clip node.
        if parent_clip_id != 0
            && let Some(parent) = self.nodes.get((parent_clip_id - 1) as usize)
            && !parent.is_rect
            && parent.fill_rule == fill_rule
        {
            let vs = parent.verb_start as usize;
            let ve = vs.saturating_add(parent.verb_count as usize);
            let cs = parent.coord_start as usize;
            let ce = cs.saturating_add(coords.len());
            if self.verbs.get(vs..ve) == Some(verbs)
                && self.coords.as_slice().get(cs..ce) == Some(coords)
            {
                return parent_clip_id;
            }
        }
        if let Some(last) = self.nodes.last()
            && !last.is_rect
            && last.parent_clip_id == parent_clip_id
            && last.fill_rule == fill_rule
        {
            let vs = last.verb_start as usize;
            let ve = vs.saturating_add(last.verb_count as usize);
            let cs = last.coord_start as usize;
            let ce = cs.saturating_add(coords.len());
            if self.verbs.get(vs..ve) == Some(verbs)
                && self.coords.as_slice().get(cs..ce) == Some(coords)
            {
                return self.nodes.len() as u32;
            }
        }

        let Ok(verb_start) = u32::try_from(self.verbs.len()) else {
            return parent_clip_id;
        };
        let Ok(verb_count) = u32::try_from(verbs.len()) else {
            return parent_clip_id;
        };
        let Ok(coord_start) = u32::try_from(self.coords.len()) else {
            return parent_clip_id;
        };
        let Ok(new_id) = u32::try_from(self.nodes.len() + 1) else {
            return parent_clip_id;
        };
        self.verbs.extend_from_slice(verbs);
        self.coords.extend_from_slice(coords);
        self.nodes.push(ClipNode {
            parent_clip_id,
            verb_start,
            verb_count,
            coord_start,
            fill_rule,
            is_rect: false,
            rect: [0.0; 4],
        });
        new_id
    }

    /// Clears all clipping geometry and nodes while retaining capacity.
    pub fn clear(&mut self) {
        self.verbs.clear();
        self.coords.clear();
        self.nodes.clear();
    }
}

/// Owned PDF color space evaluator shared between the compiler and Type 1 shading rasterizer.
#[derive(Debug, Clone)]
pub enum ResolvedCs {
    Gray,
    Rgb,
    Cmyk,
    Indexed {
        base: Box<ResolvedCs>,
        hival: u8,
        palette: Vec<u8>,
    },
    Separation {
        alt: Box<ResolvedCs>,
        func: Box<crate::pdf::function::PdfFunction>,
        is_none: bool,
    },
    DeviceN {
        alt: Box<ResolvedCs>,
        func: Box<crate::pdf::function::PdfFunction>,
        is_none: bool,
    },
    Lab {
        wp: [f32; 3],
        range: [f32; 4],
    },
}

impl ResolvedCs {
    /// Number of color components expected by this color space.
    pub fn components(&self) -> usize {
        match self {
            Self::Gray | Self::Indexed { .. } | Self::Separation { .. } => 1,
            Self::Rgb | Self::Lab { .. } => 3,
            Self::Cmyk => 4,
            Self::DeviceN { func, .. } => func.input_count().max(1),
        }
    }

    /// Evaluates color components in this color space to sRGB bytes (`None` for `/None` spot inks).
    pub fn eval_to_rgb(&self, comps: &[f32]) -> Option<[u8; 3]> {
        match self {
            Self::Gray => {
                let g = (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                Some([g, g, g])
            }
            Self::Rgb => {
                let r = (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let g = (comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let b = (comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                Some([r, g, b])
            }
            Self::Cmyk => {
                let c = comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let m = comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let y = comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let k = comps.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let [r, g, b, _] = rgba_from_cmyk_f32(c, m, y, k, 1.0).to_le_bytes();
                Some([r, g, b])
            }
            Self::Indexed {
                base,
                hival,
                palette,
            } => {
                let idx = (comps.first().copied().unwrap_or(0.0).round() as i32)
                    .clamp(0, i32::from(*hival)) as usize;
                let n = base.components();
                let start = idx.checked_mul(n)?;
                let slice = palette.get(start..start + n)?;
                let mut fbuf = [0.0f32; 8];
                for (i, &b) in slice.iter().enumerate().take(8) {
                    fbuf[i] = f32::from(b) / 255.0;
                }
                base.eval_to_rgb(&fbuf[..n])
            }
            Self::Separation { alt, func, is_none } | Self::DeviceN { alt, func, is_none } => {
                if *is_none {
                    return None;
                }
                let mut out = [0.0f32; 16];
                let got = func.eval(comps, &mut out);
                alt.eval_to_rgb(&out[..got])
            }
            Self::Lab { wp, range } => {
                let l = comps.first().copied().unwrap_or(0.0).clamp(0.0, 100.0);
                let a = comps
                    .get(1)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(range[0], range[1]);
                let b = comps
                    .get(2)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(range[2], range[3]);
                let m = (l + 16.0) / 116.0;
                let g_fn = |x: f32| {
                    if x >= 6.0 / 29.0 {
                        x * x * x
                    } else {
                        (108.0 / 841.0) * (x - 4.0 / 29.0)
                    }
                };
                let x = wp[0] * g_fn(m + a / 500.0);
                let y = wp[1] * g_fn(m);
                let z = wp[2] * g_fn(m - b / 200.0);
                let rl = 3.2406 * x - 1.5372 * y - 0.4986 * z;
                let gl = -0.9689 * x + 1.8758 * y + 0.0415 * z;
                let bl = 0.0557 * x - 0.2040 * y + 1.0570 * z;
                let to_srgb = |c: f32| {
                    let c = c.clamp(0.0, 1.0);
                    let s = if c <= 0.003_130_8 {
                        12.92 * c
                    } else {
                        1.055 * c.powf(1.0 / 2.4) - 0.055
                    };
                    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                };
                Some([to_srgb(rl), to_srgb(gl), to_srgb(bl)])
            }
        }
    }
}

/// Function + color space payload for a Type 1 (Function-based) shading draw.
#[derive(Debug, Clone)]
pub struct ShadingFuncEntry {
    pub funcs: Vec<crate::pdf::function::PdfFunction>,
    pub cs: ResolvedCs,
}

/// Single triangle for Type 4/5/6/7 Gouraud/Coons/Tensor-product mesh shadings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshTri {
    pub x: [f32; 3],
    pub y: [f32; 3],
    /// Packed color matching `DisplayList` RGBA8888 convention when `MeshDraw::use_lut` is `false`,
    /// or Q16.16 LUT parameter `t` in `[0, 255 << 16]` (stored as `i32 as u32`) when `use_lut` is `true`.
    pub c: [u32; 3],
}

/// Draw record referencing a contiguous slice of triangles in [`MeshSoA::tris`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshDraw {
    pub tri_start: u32,
    pub tri_count: u32,
    pub lut_idx: u32,
    pub use_lut: bool,
    pub clip_id: u32,
    pub smask_id: u32,
    pub blend_mode: BlendMode,
    pub alpha: f32,
    pub bbox: [f32; 4],
    pub background: Option<u32>,
    pub mesh_bbox: Option<[f32; 4]>,
}

/// Structure-of-Arrays storage for triangulated mesh shadings (Types 4–7).
#[derive(Clone, Debug, Default)]
pub struct MeshSoA {
    pub tris: Vec<MeshTri>,
    pub draws: Vec<MeshDraw>,
    pub luts: Vec<[u32; 256]>,
}

impl MeshSoA {
    /// Creates an empty `MeshSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a mesh draw record and returns its draw index.
    #[inline]
    pub fn push_draw(&mut self, draw: MeshDraw) -> u32 {
        let idx = u32::try_from(self.draws.len()).expect("MeshSoA draw count exceeds u32::MAX");
        self.draws.push(draw);
        idx
    }

    /// Clears all triangles, draws, and LUTs while retaining capacity.
    pub fn clear(&mut self) {
        self.tris.clear();
        self.draws.clear();
        self.luts.clear();
    }

    /// Returns `true` if no mesh draws are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

/// Geometry descriptor for Function-based (Type 1), Axial (Type 2), Radial (Type 3),
/// or triangulated Mesh (Types 4–7) shading draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShadingKind {
    FunctionBased {
        inv_matrix: Matrix2D,
        domain: [f32; 4],
        func_idx: u32,
        bbox: Option<[f32; 4]>,
    },
    Axial {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        t0: f32,
        t1: f32,
        extend0: bool,
        extend1: bool,
    },
    Radial {
        x0: f32,
        y0: f32,
        r0: f32,
        x1: f32,
        y1: f32,
        r1: f32,
        t0: f32,
        t1: f32,
        extend0: bool,
        extend1: bool,
    },
    Mesh {
        mesh_idx: u32,
    },
}

/// Single painter's-order shading draw referencing a pre-baked 256-entry RGBA8888 LUT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadingDraw {
    pub kind: ShadingKind,
    pub clip_id: u32,
    pub blend_mode: BlendMode,
    pub alpha: u8,
    pub bbox: Option<[f32; 4]>,
    pub lut_idx: u32,
    pub background: Option<u32>,
    pub smask_id: u32,
}

/// Structure-of-Arrays storage for compiled shadings and their 256-entry RGBA8888 LUTs.
#[derive(Debug, Clone, Default)]
pub struct ShadingSoA {
    pub draws: Vec<ShadingDraw>,
    pub luts: Vec<[u32; 256]>,
}

impl ShadingSoA {
    /// Creates an empty `ShadingSoA`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a shading draw and its pre-baked 256-entry LUT, returning the draw index.
    pub fn push(&mut self, mut draw: ShadingDraw, lut: [u32; 256]) -> Option<u32> {
        let lut_idx = u32::try_from(self.luts.len()).ok()?;
        let draw_idx = u32::try_from(self.draws.len()).ok()?;
        draw.lut_idx = lut_idx;
        self.luts.push(lut);
        self.draws.push(draw);
        Some(draw_idx)
    }

    /// Clears all shadings and LUTs while retaining capacity.
    pub fn clear(&mut self) {
        self.draws.clear();
        self.luts.clear();
    }
}

/// Bit flag set on `StreamSpan::obj_num` when the image lives in `DisplayList::inline_images`.
pub const INLINE_IMAGE_OBJ_FLAG: u32 = 0x8000_0000;

/// Pre-decoded RGBA8888 pixel buffer for PDF inline images (`BI` ... `ID` ... `EI`).
#[derive(Debug, Clone)]
pub struct InlineImageData {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

/// Compiled PDF tiling or shading pattern referenced by 1-based index from `PathSoA` / `GlyphRunSoA`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum CompiledPattern {
    Tiling {
        bbox: [f32; 4],
        x_step: f32,
        y_step: f32,
        matrix: Matrix2D,
        paint_type: u8,
        tiling_type: u8,
        cell_dl: Box<DisplayList>,
    },
    Shading {
        matrix: Matrix2D,
        draw: ShadingDraw,
        lut: [u32; 256],
        func_entry: Option<ShadingFuncEntry>,
    },
}

/// Transparency group parameters for `DrawKind::BeginGroup` / `DrawKind::EndGroup`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupSpec {
    pub isolated: bool,
    pub knockout: bool,
    pub is_cmyk: bool,
    pub alpha: u8,
    pub blend_mode: BlendMode,
    pub clip_id: u32,
    pub smask_id: u32,
    pub bbox: Option<[f32; 4]>,
}

/// Soft-mask specification referencing a pre-compiled group display list.
#[derive(Debug, Clone)]
pub struct SoftMaskSpec {
    pub luminosity: bool,
    pub is_cmyk: bool,
    pub backdrop: [f32; 3],
    pub transfer_fn: Option<crate::pdf::function::PdfFunction>,
    pub group_dl: Box<DisplayList>,
    pub bbox: Option<[f32; 4]>,
}

/// Primitive category for a painter's-order [`DrawBatch`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawKind {
    Path = 0,
    GlyphRun = 1,
    Image = 2,
    Shading = 3,
    BeginGroup = 4,
    EndGroup = 5,
}

/// Contiguous range `[start, start + count)` of primitives in painter's order.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawBatch {
    pub kind: DrawKind,
    pub start: u32,
    pub count: u32,
}

/// Maximum number of bytes stored inline in [`FontEntry::name`].
pub const MAX_FONT_NAME_LEN: usize = 32;

/// Self-contained font dictionary entry with inline name storage (no dangling arena spans).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FontEntry {
    pub name: [u8; MAX_FONT_NAME_LEN],
    pub name_len: u8,
    pub obj_ref: Option<ObjRef>,
    pub base_font: [u8; MAX_FONT_NAME_LEN],
    pub base_font_len: u8,
}

impl FontEntry {
    /// Creates a `FontEntry`, truncating `name` to [`MAX_FONT_NAME_LEN`] bytes if longer.
    pub fn new(name: &[u8], obj_ref: Option<ObjRef>) -> Self {
        Self::new_with_base(name, obj_ref, &[])
    }

    /// Creates a `FontEntry` with an optional inline `/BaseFont` name for fallback lookup.
    pub fn new_with_base(name: &[u8], obj_ref: Option<ObjRef>, base_font: &[u8]) -> Self {
        let copy_len = name.len().min(MAX_FONT_NAME_LEN);
        let mut buf = [0u8; MAX_FONT_NAME_LEN];
        buf[..copy_len].copy_from_slice(&name[..copy_len]);
        let bf_len = base_font.len().min(MAX_FONT_NAME_LEN);
        let mut bf_buf = [0u8; MAX_FONT_NAME_LEN];
        bf_buf[..bf_len].copy_from_slice(&base_font[..bf_len]);
        Self {
            name: buf,
            name_len: copy_len as u8,
            obj_ref,
            base_font: bf_buf,
            base_font_len: bf_len as u8,
        }
    }

    /// Returns the valid prefix of the inline font name buffer.
    #[inline]
    pub fn name_bytes(&self) -> &[u8] {
        let len = usize::from(self.name_len).min(MAX_FONT_NAME_LEN);
        &self.name[..len]
    }

    /// Returns the valid prefix of the inline `/BaseFont` name buffer (empty if unset).
    #[inline]
    pub fn base_font_bytes(&self) -> &[u8] {
        let len = usize::from(self.base_font_len).min(MAX_FONT_NAME_LEN);
        &self.base_font[..len]
    }
}

const DEFAULT_PAGE_BOX: [f32; 4] = [0.0, 0.0, 612.0, 792.0];

/// Compiled page display list holding SoA geometry, text, images, and Z-order batches.
#[derive(Debug, Clone)]
pub struct DisplayList {
    pub media_box: [f32; 4],
    pub crop_box: [f32; 4],
    pub rotation: u16,
    pub user_unit: f32,
    pub glyphs: GlyphRunSoA,
    pub paths: PathSoA,
    pub images: ImageBlitSoA,
    pub clips: ClipSoA,
    pub shadings: ShadingSoA,
    pub meshes: MeshSoA,
    pub shading_funcs: Vec<ShadingFuncEntry>,
    pub patterns: Vec<CompiledPattern>,
    pub groups: Vec<GroupSpec>,
    pub soft_masks: Vec<SoftMaskSpec>,
    pub inline_images: Vec<InlineImageData>,
    pub batches: Vec<DrawBatch>,
    pub fonts: Vec<FontEntry>,
}

impl DisplayList {
    /// Creates an empty `DisplayList` with US Letter default page boxes (`[0, 0, 612, 792]`).
    pub fn new() -> Self {
        Self {
            media_box: DEFAULT_PAGE_BOX,
            crop_box: DEFAULT_PAGE_BOX,
            rotation: 0,
            user_unit: 1.0,
            glyphs: GlyphRunSoA::new(),
            paths: PathSoA::new(),
            images: ImageBlitSoA::new(),
            clips: ClipSoA::new(),
            shadings: ShadingSoA::new(),
            meshes: MeshSoA::new(),
            shading_funcs: Vec::new(),
            patterns: Vec::new(),
            groups: Vec::new(),
            soft_masks: Vec::new(),
            inline_images: Vec::new(),
            batches: Vec::new(),
            fonts: Vec::new(),
        }
    }

    /// Resets page boxes and rotation to defaults and clears all arrays while retaining capacity.
    pub fn clear(&mut self) {
        self.media_box = DEFAULT_PAGE_BOX;
        self.crop_box = DEFAULT_PAGE_BOX;
        self.rotation = 0;
        self.user_unit = 1.0;
        self.glyphs.clear();
        self.paths.clear();
        self.images.clear();
        self.clips.clear();
        self.shadings.clear();
        self.meshes.clear();
        self.shading_funcs.clear();
        self.patterns.clear();
        self.groups.clear();
        self.soft_masks.clear();
        self.inline_images.clear();
        self.batches.clear();
        self.fonts.clear();
    }

    /// Records a painter's-order draw batch, coalescing adjacent contiguous batches of the same kind.
    pub fn push_batch(&mut self, kind: DrawKind, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        if let Some(last) = self.batches.last_mut()
            && last.kind == kind
            && last.start.checked_add(last.count) == Some(start)
            && let Some(new_count) = last.count.checked_add(count)
        {
            last.count = new_count;
            return;
        }
        self.batches.push(DrawBatch { kind, start, count });
    }

    /// Interns a font entry by truncated name and optional indirect reference, returning its `u16` ID.
    pub fn intern_font(&mut self, name: &[u8], obj_ref: Option<ObjRef>) -> u16 {
        self.intern_font_with_base(name, obj_ref, &[])
    }

    /// Interns a font entry with optional inline `/BaseFont` name, returning its `u16` ID.
    pub fn intern_font_with_base(
        &mut self,
        name: &[u8],
        obj_ref: Option<ObjRef>,
        base_font: &[u8],
    ) -> u16 {
        let truncated_len = name.len().min(MAX_FONT_NAME_LEN);
        let truncated = &name[..truncated_len];
        let bf_len = base_font.len().min(MAX_FONT_NAME_LEN);
        let bf = &base_font[..bf_len];

        for (idx, entry) in self.fonts.iter().enumerate() {
            if entry.name_bytes() == truncated
                && (entry.obj_ref == obj_ref || (obj_ref.is_none() && bf.is_empty()))
                && (bf.is_empty() || entry.base_font_bytes() == bf)
            {
                return u16::try_from(idx).unwrap_or(u16::MAX);
            }
        }

        if let Ok(id) = u16::try_from(self.fonts.len()) {
            self.fonts
                .push(FontEntry::new_with_base(truncated, obj_ref, bf));
            id
        } else {
            u16::MAX
        }
    }
}

impl Default for DisplayList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_eq(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn aligned_f32_vec_alignment_and_growth() {
        let mut v = AlignedF32Vec::new();
        assert!(v.is_empty());
        assert_eq!(v.len(), 0);
        assert_eq!(v.capacity(), 0);
        assert_eq!((v.as_ptr() as usize) % AVX2_ALIGN, 0);
        assert_eq!(v.as_slice().len(), 0);

        let v0 = AlignedF32Vec::with_capacity(0);
        assert_eq!(v0.capacity(), 0);
        assert_eq!((v0.as_ptr() as usize) % AVX2_ALIGN, 0);

        let v1 = AlignedF32Vec::with_capacity(1);
        assert_eq!(v1.capacity(), 1);
        assert_eq!((v1.as_ptr() as usize) % AVX2_ALIGN, 0);

        // Growth 0 -> 1 -> 1000 checking 32-byte alignment at every step.
        v.push(42.5);
        assert_eq!(v.len(), 1);
        assert_eq!((v.as_ptr() as usize) % AVX2_ALIGN, 0);
        let mut prev_cap = v.capacity();
        assert!(prev_cap >= 1);

        for i in 1..1000 {
            v.push(i as f32);
            if v.capacity() != prev_cap {
                assert_eq!((v.as_ptr() as usize) % AVX2_ALIGN, 0);
                prev_cap = v.capacity();
            }
        }
        assert_eq!(v.len(), 1000);
        assert_eq!((v.as_ptr() as usize) % AVX2_ALIGN, 0);
        assert_f32_eq(v[0], 42.5);
        assert_f32_eq(v[999], 999.0);

        // Clear retains capacity and keeps alignment.
        let cap_before_clear = v.capacity();
        v.clear();
        assert!(v.is_empty());
        assert_eq!(v.capacity(), cap_before_clear);
        assert_eq!((v.as_ptr() as usize) % AVX2_ALIGN, 0);

        // extend_from_slice + DerefMut + PartialEq.
        v.extend_from_slice(&[1.0, 2.0, 3.0]);
        v.extend_from_slice(&[]);
        assert_eq!(v.len(), 3);
        v[1] = 20.0;

        let mut other = AlignedF32Vec::new();
        other.extend_from_slice(&[1.0, 20.0, 3.0]);
        assert_eq!(v, other);
    }

    #[test]
    fn matrix2d_operations() {
        assert_eq!(
            Matrix2D::IDENTITY.to_array(),
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        );
        let (ix, iy) = Matrix2D::IDENTITY.transform_point(3.5, -7.25);
        assert_f32_eq(ix, 3.5);
        assert_f32_eq(iy, -7.25);

        // Row-vector concat order: self first, then rhs.
        let t = Matrix2D::translate(10.0, 20.0);
        let s = Matrix2D::scale(2.0, 3.0);

        // Translate first, then scale: (x + 10)*2, (y + 20)*3
        let ts = t.concat(s);
        let (x1, y1) = ts.transform_point(1.0, 2.0);
        assert_f32_eq(x1, 22.0);
        assert_f32_eq(y1, 66.0);

        // Scale first, then translate: 2*x + 10, 3*y + 20
        let st = s.concat(t);
        let (x2, y2) = st.transform_point(1.0, 2.0);
        assert_f32_eq(x2, 12.0);
        assert_f32_eq(y2, 26.0);

        // Rotation (90 deg) + negative scale on unit square.
        let m = Matrix2D::new(0.0, 2.0, -3.0, 0.0, 5.0, 1.0);
        let bbox = m.transform_unit_square_bbox();
        // Corners: (5,1), (5,3), (2,1), (2,3) -> [2, 1, 5, 3]
        assert_f32_eq(bbox[0], 2.0);
        assert_f32_eq(bbox[1], 1.0);
        assert_f32_eq(bbox[2], 5.0);
        assert_f32_eq(bbox[3], 3.0);

        assert_f32_eq(m.scale_factor(), 3.0);
        let m_arr = Matrix2D::from_array(m.to_array());
        assert_eq!(m_arr, m);
    }

    #[test]
    fn color_packing_and_clamping() {
        assert_eq!(COLOR_BLACK, rgba8(0, 0, 0, 255));
        assert_eq!(COLOR_WHITE, rgba8(255, 255, 255, 255));

        assert_eq!(
            rgba_from_rgb_f32(1.0, 0.5, 0.0, 0.5),
            rgba8(255, 128, 0, 128)
        );
        assert_eq!(rgba_from_gray_f32(0.0, 1.0), COLOR_BLACK);
        assert_eq!(rgba_from_gray_f32(1.0, 1.0), COLOR_WHITE);

        // CMYK: pure cyan (1,0,0,0) -> (0, 255, 255); black (0,0,0,1) -> (0, 0, 0)
        assert_eq!(
            rgba_from_cmyk_f32(1.0, 0.0, 0.0, 0.0, 1.0),
            rgba8(0, 255, 255, 255)
        );
        assert_eq!(rgba_from_cmyk_f32(0.0, 0.0, 0.0, 1.0, 1.0), COLOR_BLACK);

        // NaN and out-of-range clamping.
        assert_eq!(
            rgba_from_rgb_f32(f32::NAN, -0.5, 2.0, f32::INFINITY),
            rgba8(0, 0, 255, 255)
        );
        assert_eq!(
            rgba_from_cmyk_f32(f32::NAN, 1.5, -1.0, f32::NAN, -0.2),
            rgba8(255, 0, 255, 0)
        );
    }

    #[test]
    fn display_list_batches_fonts_and_clear() {
        let mut dl = DisplayList::new();
        assert_eq!(dl.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(dl.crop_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(dl.rotation, 0);

        // Z-order batch coalescing: Path -> GlyphRun -> GlyphRun (coalesced) -> Image -> Path.
        dl.push_batch(DrawKind::Path, 0, 0); // skipped
        dl.push_batch(DrawKind::Path, 0, 2);
        dl.push_batch(DrawKind::GlyphRun, 0, 5);
        dl.push_batch(DrawKind::GlyphRun, 5, 3);
        dl.push_batch(DrawKind::Image, 0, 1);
        dl.push_batch(DrawKind::Path, 2, 4);

        assert_eq!(
            dl.batches,
            &[
                DrawBatch {
                    kind: DrawKind::Path,
                    start: 0,
                    count: 2,
                },
                DrawBatch {
                    kind: DrawKind::GlyphRun,
                    start: 0,
                    count: 8,
                },
                DrawBatch {
                    kind: DrawKind::Image,
                    start: 0,
                    count: 1,
                },
                DrawBatch {
                    kind: DrawKind::Path,
                    start: 2,
                    count: 4,
                },
            ]
        );

        // Font interning: deduplication, obj_ref=None fallback, and 32-byte truncation.
        let r1 = Some(ObjRef {
            num: 10,
            generation: 0,
        });
        let r2 = Some(ObjRef {
            num: 11,
            generation: 0,
        });
        let f0 = dl.intern_font(b"F1", r1);
        let f0_dup = dl.intern_font(b"F1", r1);
        let f0_none = dl.intern_font(b"F1", None);
        let f1 = dl.intern_font(b"F1", r2);
        assert_eq!(f0, 0);
        assert_eq!(f0_dup, 0);
        assert_eq!(f0_none, 0);
        assert_eq!(f1, 1);

        let long_name = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_EXTRA";
        let f2 = dl.intern_font(long_name, None);
        assert_eq!(f2, 2);
        assert_eq!(dl.fonts[2].name_bytes().len(), MAX_FONT_NAME_LEN);
        assert_eq!(dl.fonts[2].name_bytes(), &long_name[..MAX_FONT_NAME_LEN]);
        assert_eq!(dl.intern_font(&long_name[..MAX_FONT_NAME_LEN], None), f2);

        // Populate SoA vectors, then verify clear() resets boxes/rotation and retains capacity.
        dl.media_box = [0.0, 0.0, 500.0, 700.0];
        dl.crop_box = [10.0, 10.0, 490.0, 690.0];
        dl.rotation = 90;
        dl.glyphs.push(1.0, 2.0, 65, f0, COLOR_BLACK, 12.0);
        dl.paths.verbs.push(VERB_MOVE);
        dl.paths.coords.extend_from_slice(&[1.0, 2.0]);
        dl.images.push(
            [0.0, 0.0, 10.0, 10.0],
            StreamSpan {
                obj_num: 1,
                span: Span::new(0, 4),
                width: 1,
                height: 1,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            Matrix2D::IDENTITY.to_array(),
        );

        let glyph_cap = dl.glyphs.x.capacity();
        let coord_cap = dl.paths.coords.capacity();
        let batch_cap = dl.batches.capacity();
        let font_cap = dl.fonts.capacity();

        dl.clear();

        assert_eq!(dl.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(dl.crop_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(dl.rotation, 0);
        assert!(dl.glyphs.is_empty());
        assert!(dl.paths.is_empty());
        assert_eq!(dl.paths.verb_count(), 0);
        assert_eq!(dl.paths.coord_count(), 0);
        assert!(dl.images.is_empty());
        assert!(dl.batches.is_empty());
        assert!(dl.fonts.is_empty());

        assert_eq!(dl.glyphs.x.capacity(), glyph_cap);
        assert_eq!(dl.paths.coords.capacity(), coord_cap);
        assert_eq!(dl.batches.capacity(), batch_cap);
        assert_eq!(dl.fonts.capacity(), font_cap);
    }

    #[test]
    fn non_separable_blend_modes_and_stage1_soa_extensions() {
        assert_eq!(BlendMode::from_pdf_name(b"Hue"), Some(BlendMode::Hue));
        assert_eq!(
            BlendMode::from_pdf_name(b"Saturation"),
            Some(BlendMode::Saturation)
        );
        assert_eq!(BlendMode::from_pdf_name(b"Color"), Some(BlendMode::Color));
        assert_eq!(
            BlendMode::from_pdf_name(b"Luminosity"),
            Some(BlendMode::Luminosity)
        );
        assert_eq!(BlendMode::Hue as u8, 12);
        assert_eq!(BlendMode::Saturation as u8, 13);
        assert_eq!(BlendMode::Color as u8, 14);
        assert_eq!(BlendMode::Luminosity as u8, 15);

        let mut v = AlignedF32Vec::new();
        v.extend_from_slice(&[1.0, 2.0, 3.0]);
        let vc = v.clone();
        assert_eq!(v, vc);
        assert_eq!((vc.as_ptr() as usize) % AVX2_ALIGN, 0);

        let mut dl = DisplayList::new();
        let style = PathStyle {
            verb_start: 0,
            verb_count: 0,
            coord_start: 0,
            fill_color: COLOR_BLACK,
            stroke_color: COLOR_WHITE,
            line_width: 1.0,
            miter_limit: 10.0,
            line_cap: 0,
            line_join: 0,
            paint_mode: PaintMode::Fill,
            fill_rule: FillRule::NonZero,
            clip_id: 0,
        };
        dl.paths
            .push_style_ex(style, BlendMode::Normal, DashSpec::default(), [0.0; 4]);
        dl.paths.push_style_full(
            style,
            BlendMode::Luminosity,
            DashSpec::default(),
            [0.0, 0.0, 10.0, 10.0],
            2,
            3,
            4,
        );
        assert_eq!(dl.paths.fill_pattern(0), 0);
        assert_eq!(dl.paths.stroke_pattern(0), 0);
        assert_eq!(dl.paths.smask_id(0), 0);
        assert_eq!(dl.paths.fill_pattern(1), 2);
        assert_eq!(dl.paths.stroke_pattern(1), 3);
        assert_eq!(dl.paths.smask_id(1), 4);

        let gd = dl.glyphs.push_dash(&[4.0, 2.0], 1.0);
        dl.glyphs.push_full(
            10.0,
            20.0,
            7,
            b'A' as u32,
            0,
            COLOR_BLACK,
            12.0,
            0,
            [12.0, 0.0, 0.0, 12.0, 10.0, 20.0],
            2,
            COLOR_WHITE,
            0.5,
            gd,
            BlendMode::Color,
            5,
            1,
            2,
            GLYPH_FLAG_RAW_GID | GLYPH_FLAG_DIRECT_VECTOR,
        );
        assert_eq!(dl.glyphs.dash_slice(0), &[4.0, 2.0]);
        assert_eq!(dl.glyphs.render_modes[0], 2);
        assert_eq!(dl.glyphs.flags[0], 3);

        dl.images.push_ex_masked(
            [0.0, 0.0, 4.0, 4.0],
            StreamSpan {
                obj_num: INLINE_IMAGE_OBJ_FLAG,
                span: Span::new(0, 0),
                width: 1,
                height: 1,
                bits_per_component: 8,
                color_space: ImageColorSpace::DeviceRgb,
            },
            Matrix2D::IDENTITY.to_array(),
            0,
            BlendMode::Normal,
            false,
            0,
            false,
            6,
        );
        assert_eq!(dl.images.smask_id(0), 6);

        dl.patterns.push(CompiledPattern::Tiling {
            bbox: [0.0, 0.0, 10.0, 10.0],
            x_step: 10.0,
            y_step: 10.0,
            matrix: Matrix2D::IDENTITY,
            paint_type: 1,
            tiling_type: 1,
            cell_dl: Box::new(DisplayList::new()),
        });
        dl.groups.push(GroupSpec {
            isolated: true,
            knockout: false,
            is_cmyk: false,
            alpha: 255,
            blend_mode: BlendMode::Normal,
            clip_id: 0,
            smask_id: 0,
            bbox: None,
        });
        dl.soft_masks.push(SoftMaskSpec {
            luminosity: true,
            is_cmyk: false,
            backdrop: [0.0; 3],
            transfer_fn: None,
            group_dl: Box::new(DisplayList::new()),
            bbox: None,
        });
        dl.inline_images.push(InlineImageData {
            width: 1,
            height: 1,
            pixels: vec![COLOR_BLACK],
        });
        dl.push_batch(DrawKind::BeginGroup, 0, 1);
        dl.push_batch(DrawKind::EndGroup, 0, 1);

        let dl_clone = dl.clone();
        assert_eq!(dl_clone.patterns.len(), 1);
        assert_eq!(dl_clone.groups.len(), 1);
        assert_eq!(dl_clone.soft_masks.len(), 1);
        assert_eq!(dl_clone.inline_images.len(), 1);

        dl.clear();
        assert!(dl.patterns.is_empty());
        assert!(dl.groups.is_empty());
        assert!(dl.soft_masks.is_empty());
        assert!(dl.inline_images.is_empty());
        assert!(dl.paths.fill_patterns.is_empty());
        assert!(dl.paths.stroke_patterns.is_empty());
        assert!(dl.paths.smask_ids.is_empty());
        assert!(dl.images.smask_ids.is_empty());
        assert!(dl.glyphs.matrices.is_empty());
        assert!(dl.glyphs.dash_values.is_empty());
    }

    #[test]
    fn mesh_soa_push_clear_and_shading_kind() {
        let mut meshes = MeshSoA::new();
        assert!(meshes.is_empty());
        assert!(meshes.tris.is_empty());
        assert!(meshes.luts.is_empty());

        meshes.tris.push(MeshTri {
            x: [0.0, 10.0, 0.0],
            y: [0.0, 0.0, 10.0],
            c: [
                rgba8(255, 0, 0, 255),
                rgba8(0, 255, 0, 255),
                rgba8(0, 0, 255, 255),
            ],
        });
        meshes.luts.push([COLOR_BLACK; 256]);
        let draw = MeshDraw {
            tri_start: 0,
            tri_count: 1,
            lut_idx: 0,
            use_lut: false,
            clip_id: 2,
            smask_id: 3,
            blend_mode: BlendMode::Multiply,
            alpha: 0.75,
            bbox: [0.0, 0.0, 10.0, 10.0],
            background: Some(COLOR_WHITE),
            mesh_bbox: Some([0.0, 0.0, 10.0, 10.0]),
        };
        let idx = meshes.push_draw(draw);
        assert_eq!(idx, 0);
        assert!(!meshes.is_empty());
        assert_eq!(meshes.draws[0], draw);
        assert_eq!(meshes.tris.len(), 1);
        assert_eq!(meshes.luts.len(), 1);

        let kind = ShadingKind::Mesh { mesh_idx: idx };
        assert_eq!(kind, ShadingKind::Mesh { mesh_idx: 0 });

        let mut dl = DisplayList::new();
        assert!(dl.meshes.is_empty());
        dl.meshes = meshes;
        assert!(!dl.meshes.is_empty());

        let tris_cap = dl.meshes.tris.capacity();
        let draws_cap = dl.meshes.draws.capacity();
        let luts_cap = dl.meshes.luts.capacity();

        dl.clear();
        assert!(dl.meshes.is_empty());
        assert!(dl.meshes.tris.is_empty());
        assert!(dl.meshes.draws.is_empty());
        assert!(dl.meshes.luts.is_empty());
        assert_eq!(dl.meshes.tris.capacity(), tris_cap);
        assert_eq!(dl.meshes.draws.capacity(), draws_cap);
        assert_eq!(dl.meshes.luts.capacity(), luts_cap);
    }
}
