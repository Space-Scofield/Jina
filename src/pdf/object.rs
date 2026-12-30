//! Step 2: Arena-backed PDF indirect object parser, Type 2 `/ObjStm` resolver,
//! and stream filter decoder.

use crate::arena::PageArena;
use crate::inflate::{self, CcittParams, FilterDecodeParms, PredictorParams, StreamFilter};
use crate::pdf::{ObjKind, ObjRef, XRefTable};
use crate::simd_lexer::{SimdLexer, Token};
use crate::{PdfError, Span};

const MAX_OBJ_DEPTH: u32 = 64;
const MAX_OBJ_STM_BYTES: usize = 32 * 1024 * 1024;
const MAX_FILTER_CHAIN: usize = 16;

/// Key-value pair in an arena-allocated PDF dictionary slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DictEntry<'a> {
    pub key: Span,
    pub val: PdfObj<'a>,
}

/// PDF stream object pairing its dictionary slice with the raw encoded byte span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdfStream<'a> {
    pub dict: &'a [DictEntry<'a>],
    pub data: Span,
}

/// Arena-allocated PDF object value (`Copy` and zero-copy for strings/names/streams).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PdfObj<'a> {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Name(Span),
    LitString(Span),
    HexString(Span),
    Ref(ObjRef),
    Array(&'a [PdfObj<'a>]),
    Dict(&'a [DictEntry<'a>]),
    Stream(PdfStream<'a>),
}

/// Resolved PDF object paired with the backing byte buffer that its [`Span`]s index into.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedObj<'a> {
    pub obj: PdfObj<'a>,
    pub backing: &'a [u8],
}

/// Read-only PDF document handle pairing the source byte buffer with its parsed XRef table.
#[derive(Debug, Clone, Copy)]
pub struct PdfDoc<'d> {
    data: &'d [u8],
    xref: &'d XRefTable,
}

impl<'a> PdfObj<'a> {
    /// Extracts a `bool` value if this object is `PdfObj::Bool`.
    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts an `i64` integer if this object is `PdfObj::Int`.
    #[inline]
    pub const fn as_int(self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts an `f64` number from `PdfObj::Real`, coercing `PdfObj::Int` to `f64`.
    #[inline]
    pub const fn as_f64(self) -> Option<f64> {
        match self {
            Self::Real(v) => Some(v),
            Self::Int(v) => Some(v as f64),
            _ => None,
        }
    }

    /// Returns the raw name bytes (without leading `/`) if this object is `PdfObj::Name`.
    #[inline]
    pub fn as_name(self, backing: &[u8]) -> Option<&[u8]> {
        match self {
            Self::Name(span) => span.as_bytes(backing),
            _ => None,
        }
    }

    /// Extracts an indirect object reference if this object is `PdfObj::Ref`.
    #[inline]
    pub const fn as_ref(self) -> Option<ObjRef> {
        match self {
            Self::Ref(r) => Some(r),
            _ => None,
        }
    }

    /// Extracts the element slice if this object is `PdfObj::Array`.
    #[inline]
    pub const fn as_array(self) -> Option<&'a [PdfObj<'a>]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    /// Extracts the entry slice if this object is `PdfObj::Dict`.
    #[inline]
    pub const fn as_dict(self) -> Option<&'a [DictEntry<'a>]> {
        match self {
            Self::Dict(entries) => Some(entries),
            _ => None,
        }
    }

    /// Extracts the stream descriptor if this object is `PdfObj::Stream`.
    #[inline]
    pub const fn as_stream(self) -> Option<PdfStream<'a>> {
        match self {
            Self::Stream(stm) => Some(stm),
            _ => None,
        }
    }

    /// Looks up `key` (without leading `/`) in a `Dict` or `Stream` dictionary.
    pub fn dict_get(self, backing: &[u8], key: &[u8]) -> Option<PdfObj<'a>> {
        let entries = match self {
            Self::Dict(entries) => entries,
            Self::Stream(stm) => stm.dict,
            _ => return None,
        };
        Self::dict_get_raw(entries, backing, key)
    }

    /// Looks up `key` (without leading `/`) in a raw dictionary entry slice.
    #[inline]
    pub fn dict_get_raw<'b>(
        entries: &[DictEntry<'a>],
        backing: &'b [u8],
        key: &[u8],
    ) -> Option<PdfObj<'a>> {
        entries
            .iter()
            .find(|entry| entry.key.as_bytes(backing) == Some(key))
            .map(|entry| entry.val)
    }
}

/// Reusable per-object parse buffers avoiding per-node heap allocations during nested parsing.
struct ParseScratch<'a> {
    objs: Vec<PdfObj<'a>>,
    dicts: Vec<DictEntry<'a>>,
}

impl<'a> ParseScratch<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            objs: Vec::new(),
            dicts: Vec::new(),
        }
    }
}

fn parse_value<'a>(
    lexer: &mut SimdLexer<'_>,
    arena: &'a PageArena,
    scratch: &mut ParseScratch<'a>,
    depth: u32,
) -> Result<PdfObj<'a>, PdfError> {
    if depth > MAX_OBJ_DEPTH {
        return Err(PdfError::RecursionLimitExceeded);
    }

    let tok = lexer.next_token()?.ok_or(PdfError::UnexpectedEof)?;
    match tok {
        Token::Null => Ok(PdfObj::Null),
        Token::Bool(v) => Ok(PdfObj::Bool(v)),
        Token::Real(v) => Ok(PdfObj::Real(v)),
        Token::Name(span) => Ok(PdfObj::Name(span)),
        Token::LitString(span) => Ok(PdfObj::LitString(span)),
        Token::HexString(span) => Ok(PdfObj::HexString(span)),
        Token::Int(num) => {
            if let Ok(obj_num) = u32::try_from(num) {
                let after_num = lexer.pos();
                if let Ok(Some(Token::Int(g))) = lexer.next_token()
                    && let Ok(generation) = u16::try_from(g)
                    && let Ok(Some(Token::Keyword(kw))) = lexer.next_token()
                    && kw.as_bytes(lexer.data()) == Some(b"R")
                {
                    return Ok(PdfObj::Ref(ObjRef {
                        num: obj_num,
                        generation,
                    }));
                }
                lexer.set_pos(after_num);
            }
            Ok(PdfObj::Int(num))
        }
        Token::ArrayStart => {
            if depth >= MAX_OBJ_DEPTH {
                return Err(PdfError::RecursionLimitExceeded);
            }
            let start = scratch.objs.len();
            loop {
                match lexer.peek_token()? {
                    Some(Token::ArrayEnd) => {
                        let _ = lexer.next_token()?;
                        break;
                    }
                    Some(_) => {
                        let elem = parse_value(lexer, arena, scratch, depth + 1)?;
                        scratch.objs.push(elem);
                    }
                    None => return Err(PdfError::UnexpectedEof),
                }
            }
            let slice = arena
                .alloc_slice_copy(&scratch.objs[start..])
                .ok_or(PdfError::ArenaExhausted)?;
            scratch.objs.truncate(start);
            Ok(PdfObj::Array(slice))
        }
        Token::DictStart => {
            if depth >= MAX_OBJ_DEPTH {
                return Err(PdfError::RecursionLimitExceeded);
            }
            let start = scratch.dicts.len();
            loop {
                match lexer.next_token()? {
                    Some(Token::DictEnd) => break,
                    Some(Token::Name(key)) => {
                        let val = parse_value(lexer, arena, scratch, depth + 1)?;
                        scratch.dicts.push(DictEntry { key, val });
                    }
                    Some(_) => return Err(PdfError::InvalidObject),
                    None => return Err(PdfError::UnexpectedEof),
                }
            }
            let slice = arena
                .alloc_slice_copy(&scratch.dicts[start..])
                .ok_or(PdfError::ArenaExhausted)?;
            scratch.dicts.truncate(start);
            Ok(PdfObj::Dict(slice))
        }
        Token::ArrayEnd | Token::DictEnd | Token::Keyword(_) => Err(PdfError::InvalidObject),
    }
}

#[inline]
fn parse_filter_name(name: &[u8]) -> Result<StreamFilter, PdfError> {
    match name {
        b"FlateDecode" | b"Fl" => Ok(StreamFilter::FlateDecode),
        b"LZWDecode" | b"LZW" => Ok(StreamFilter::LzwDecode),
        b"ASCIIHexDecode" | b"AHx" => Ok(StreamFilter::AsciiHexDecode),
        b"ASCII85Decode" | b"A85" => Ok(StreamFilter::Ascii85Decode),
        b"RunLengthDecode" | b"RL" => Ok(StreamFilter::RunLengthDecode),
        b"CCITTFaxDecode" | b"CCF" => Ok(StreamFilter::CcittFaxDecode),
        b"DCTDecode" | b"DCT" => Ok(StreamFilter::DctDecode),
        _ => Err(PdfError::UnsupportedFilter),
    }
}

impl<'d> PdfDoc<'d> {
    /// Creates a new document handle from a PDF byte buffer and parsed XRef table.
    #[inline]
    pub const fn new(data: &'d [u8], xref: &'d XRefTable) -> Self {
        Self { data, xref }
    }

    /// Returns the underlying PDF byte buffer.
    #[inline]
    pub const fn data(&self) -> &'d [u8] {
        self.data
    }

    /// Returns the parsed XRef table.
    #[inline]
    pub const fn xref(&self) -> &'d XRefTable {
        self.xref
    }

    /// Resolves an indirect object reference, returning `PdfObj::Null` for free,
    /// missing, or generation-mismatched references per ISO 32000-1 §7.3.10 & §7.5.7.
    pub fn resolve_ref<'a>(
        &self,
        obj_ref: ObjRef,
        arena: &'a PageArena,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        self.resolve_ref_inner(obj_ref, arena, 0)
    }

    /// Resolves an indirect object directly by object number using its active XRef entry.
    pub fn resolve_object_num<'a>(
        &self,
        num: u32,
        arena: &'a PageArena,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        self.resolve_object_num_inner(num, arena, 0)
    }

    /// Follows indirect object references from `obj` up to `MAX_OBJ_DEPTH` hops.
    #[inline]
    pub fn resolve_obj<'a>(
        &self,
        obj: PdfObj<'a>,
        backing: &'a [u8],
        arena: &'a PageArena,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        self.follow_refs(obj, backing, arena, 0)
    }

    fn resolve_ref_inner<'a>(
        &self,
        obj_ref: ObjRef,
        arena: &'a PageArena,
        depth: u32,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        let Some(entry) = self.xref.get(obj_ref.num) else {
            return Ok(ResolvedObj {
                obj: PdfObj::Null,
                backing: self.data,
            });
        };

        if entry.is_free()
            || (entry.is_in_use() && entry.generation() != obj_ref.generation)
            || (entry.is_compressed() && obj_ref.generation != 0)
        {
            return Ok(ResolvedObj {
                obj: PdfObj::Null,
                backing: self.data,
            });
        }

        self.resolve_object_num_inner(obj_ref.num, arena, depth)
    }

    #[inline(never)]
    fn resolve_object_num_inner<'a>(
        &self,
        num: u32,
        arena: &'a PageArena,
        depth: u32,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        if depth > MAX_OBJ_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }

        let Some(entry) = self.xref.get(num) else {
            return Ok(ResolvedObj {
                obj: PdfObj::Null,
                backing: self.data,
            });
        };

        match entry.kind() {
            ObjKind::Free => Ok(ResolvedObj {
                obj: PdfObj::Null,
                backing: self.data,
            }),
            ObjKind::InUse => {
                let raw_offset = entry.offset().ok_or(PdfError::InvalidXrefOffset)?;
                let offset =
                    usize::try_from(raw_offset).map_err(|_| PdfError::InvalidXrefOffset)?;
                if offset >= self.data.len() {
                    return Err(PdfError::InvalidXrefOffset);
                }

                let mut lexer = SimdLexer::new_at(self.data, offset);
                match lexer.next_token()? {
                    Some(Token::Int(n)) if n == i64::from(num) => {}
                    _ => return Err(PdfError::InvalidObject),
                }
                match lexer.next_token()? {
                    Some(Token::Int(g)) if g == i64::from(entry.generation()) => {}
                    _ => return Err(PdfError::InvalidObject),
                }
                match lexer.next_token()? {
                    Some(Token::Keyword(kw)) if kw.as_bytes(self.data) == Some(b"obj") => {}
                    _ => return Err(PdfError::InvalidObject),
                }

                let mut scratch = ParseScratch::new();
                let val = parse_value(&mut lexer, arena, &mut scratch, 0)?;

                match lexer.next_token()? {
                    Some(Token::Keyword(kw)) if kw.as_bytes(self.data) == Some(b"endobj") => {
                        Ok(ResolvedObj {
                            obj: val,
                            backing: self.data,
                        })
                    }
                    Some(Token::Keyword(kw)) if kw.as_bytes(self.data) == Some(b"stream") => {
                        let PdfObj::Dict(dict_entries) = val else {
                            return Err(PdfError::InvalidObject);
                        };
                        let after_kw = lexer.pos();
                        let rest = self.data.get(after_kw..).ok_or(PdfError::UnexpectedEof)?;
                        let stream_start = if rest.starts_with(b"\r\n") {
                            after_kw + 2
                        } else if rest.starts_with(b"\n") {
                            after_kw + 1
                        } else {
                            return Err(PdfError::InvalidObject);
                        };

                        let len_raw = PdfObj::dict_get_raw(dict_entries, self.data, b"Length")
                            .ok_or(PdfError::InvalidObject)?;
                        let len_i64 = self.resolve_to_i64(len_raw, self.data, arena, depth)?;
                        let length =
                            usize::try_from(len_i64).map_err(|_| PdfError::InvalidObject)?;
                        let stream_end = stream_start
                            .checked_add(length)
                            .ok_or(PdfError::UnexpectedEof)?;
                        if stream_end > self.data.len() {
                            return Err(PdfError::UnexpectedEof);
                        }

                        lexer.set_pos(stream_end);
                        match lexer.next_token()? {
                            Some(Token::Keyword(kw))
                                if kw.as_bytes(self.data) == Some(b"endstream") => {}
                            Some(_) => return Err(PdfError::InvalidObject),
                            None => return Err(PdfError::UnexpectedEof),
                        }
                        match lexer.next_token()? {
                            Some(Token::Keyword(kw))
                                if kw.as_bytes(self.data) == Some(b"endobj") => {}
                            Some(_) => return Err(PdfError::InvalidObject),
                            None => return Err(PdfError::UnexpectedEof),
                        }

                        let data_span = Span::from_range(stream_start, stream_end)
                            .ok_or(PdfError::InvalidObject)?;
                        Ok(ResolvedObj {
                            obj: PdfObj::Stream(PdfStream {
                                dict: dict_entries,
                                data: data_span,
                            }),
                            backing: self.data,
                        })
                    }
                    Some(_) => Err(PdfError::InvalidObject),
                    None => Err(PdfError::UnexpectedEof),
                }
            }
            ObjKind::Compressed => {
                let (obj_stm_num, index) = entry
                    .compressed_location()
                    .ok_or(PdfError::InvalidObjectStream)?;
                let doc_ptr = self.data.as_ptr() as usize;
                let doc_len = self.data.len();

                let (first, backing): (usize, &'a [u8]) = if let Some((n, first, view)) =
                    arena.objstm_arena_view(doc_ptr, doc_len, obj_stm_num)
                {
                    if (index as usize) >= n || first > view.len() {
                        return Err(PdfError::InvalidObjectStream);
                    }
                    (first, view)
                } else if let Some(cached) = arena.objstm_cached_copy(doc_ptr, doc_len, obj_stm_num)
                {
                    let (n, first, view) = cached?;
                    if (index as usize) >= n || first > view.len() {
                        return Err(PdfError::InvalidObjectStream);
                    }
                    (first, view)
                } else {
                    let stm_entry = self
                        .xref
                        .get(obj_stm_num)
                        .ok_or(PdfError::InvalidObjectStream)?;
                    if !stm_entry.is_in_use() {
                        return Err(PdfError::InvalidObjectStream);
                    }

                    let stm_res = self.resolve_object_num_inner(obj_stm_num, arena, depth + 1)?;
                    let PdfObj::Stream(stm) = stm_res.obj else {
                        return Err(PdfError::InvalidObjectStream);
                    };

                    let stm_type = stm_res
                        .obj
                        .dict_get(stm_res.backing, b"Type")
                        .and_then(|v| v.as_name(stm_res.backing));
                    if stm_type != Some(b"ObjStm") {
                        return Err(PdfError::InvalidObjectStream);
                    }

                    let n_raw = stm_res
                        .obj
                        .dict_get(stm_res.backing, b"N")
                        .ok_or(PdfError::InvalidObjectStream)?;
                    let n_val = self.resolve_to_i64(n_raw, stm_res.backing, arena, depth + 1)?;
                    let n = usize::try_from(n_val).map_err(|_| PdfError::InvalidObjectStream)?;

                    let first_raw = stm_res
                        .obj
                        .dict_get(stm_res.backing, b"First")
                        .ok_or(PdfError::InvalidObjectStream)?;
                    let first_val =
                        self.resolve_to_i64(first_raw, stm_res.backing, arena, depth + 1)?;
                    let first =
                        usize::try_from(first_val).map_err(|_| PdfError::InvalidObjectStream)?;

                    if (index as usize) >= n {
                        return Err(PdfError::InvalidObjectStream);
                    }

                    let decoded = self.decode_stream_inner(
                        stm,
                        stm_res.backing,
                        arena,
                        MAX_OBJ_STM_BYTES,
                        depth + 1,
                    )?;
                    if first > decoded.len() {
                        return Err(PdfError::InvalidObjectStream);
                    }

                    let view =
                        arena.objstm_store(doc_ptr, doc_len, obj_stm_num, n, first, decoded)?;
                    (first, view)
                };

                let mut header_lexer = SimdLexer::new(&backing[..first]);
                let mut target_rel = None;
                for i in 0..=index {
                    let obj_num_tok = header_lexer
                        .next_token()
                        .map_err(|_| PdfError::InvalidObjectStream)?;
                    let rel_off_tok = header_lexer
                        .next_token()
                        .map_err(|_| PdfError::InvalidObjectStream)?;
                    let (Some(Token::Int(entry_num)), Some(Token::Int(rel_off))) =
                        (obj_num_tok, rel_off_tok)
                    else {
                        return Err(PdfError::InvalidObjectStream);
                    };
                    if i == index {
                        if entry_num != i64::from(num) {
                            return Err(PdfError::InvalidObjectStream);
                        }
                        let rel =
                            usize::try_from(rel_off).map_err(|_| PdfError::InvalidObjectStream)?;
                        target_rel = Some(rel);
                    }
                }

                let rel = target_rel.ok_or(PdfError::InvalidObjectStream)?;
                let abs_off = first
                    .checked_add(rel)
                    .ok_or(PdfError::InvalidObjectStream)?;
                if abs_off >= backing.len() {
                    return Err(PdfError::InvalidObjectStream);
                }

                let mut obj_lexer = SimdLexer::new_at(backing, abs_off);
                let mut scratch = ParseScratch::new();
                let obj = parse_value(&mut obj_lexer, arena, &mut scratch, 0)?;

                if let Ok(Some(Token::Keyword(kw))) = obj_lexer.peek_token()
                    && kw.as_bytes(backing) == Some(b"stream")
                {
                    return Err(PdfError::InvalidObjectStream);
                }

                Ok(ResolvedObj { obj, backing })
            }
        }
    }

    fn follow_refs<'a>(
        &self,
        mut obj: PdfObj<'a>,
        mut backing: &'a [u8],
        arena: &'a PageArena,
        mut depth: u32,
    ) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        while let PdfObj::Ref(r) = obj {
            depth += 1;
            if depth > MAX_OBJ_DEPTH {
                return Err(PdfError::RecursionLimitExceeded);
            }
            let res = self.resolve_ref_inner(r, arena, depth)?;
            obj = res.obj;
            backing = res.backing;
        }
        Ok(ResolvedObj { obj, backing })
    }

    fn resolve_to_i64<'a>(
        &self,
        obj: PdfObj<'a>,
        backing: &'a [u8],
        arena: &'a PageArena,
        depth: u32,
    ) -> Result<i64, PdfError>
    where
        'd: 'a,
    {
        let resolved = self.follow_refs(obj, backing, arena, depth)?;
        resolved.obj.as_int().ok_or(PdfError::InvalidObject)
    }

    fn resolve_to_bool<'a>(
        &self,
        obj: PdfObj<'a>,
        backing: &'a [u8],
        arena: &'a PageArena,
        depth: u32,
    ) -> Result<bool, PdfError>
    where
        'd: 'a,
    {
        let resolved = self.follow_refs(obj, backing, arena, depth)?;
        resolved.obj.as_bool().ok_or(PdfError::InvalidObject)
    }

    /// Decodes a PDF stream's `/Filter` and `/DecodeParms` pipeline up to `max_output` bytes.
    pub fn decode_stream(
        &self,
        stream: PdfStream<'_>,
        backing: &[u8],
        arena: &PageArena,
        max_output: usize,
    ) -> Result<Vec<u8>, PdfError> {
        self.decode_stream_inner(stream, backing, arena, max_output, 0)
    }

    #[inline(never)]
    fn decode_stream_inner(
        &self,
        stream: PdfStream<'_>,
        backing: &[u8],
        arena: &PageArena,
        max_output: usize,
        depth: u32,
    ) -> Result<Vec<u8>, PdfError> {
        if depth > MAX_OBJ_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }

        let raw = stream
            .data
            .as_bytes(backing)
            .ok_or(PdfError::InvalidObject)?;

        let Some(filter_raw) = PdfObj::dict_get_raw(stream.dict, backing, b"Filter") else {
            if raw.len() > max_output {
                return Err(PdfError::OutputLimitExceeded);
            }
            return Ok(raw.to_vec());
        };

        let filter_res = self.follow_refs(filter_raw, backing, arena, depth)?;
        let mut chain = [(StreamFilter::FlateDecode, FilterDecodeParms::None); MAX_FILTER_CHAIN];
        let chain_len: usize;
        let is_array_filter: bool;

        match filter_res.obj {
            PdfObj::Null => {
                if raw.len() > max_output {
                    return Err(PdfError::OutputLimitExceeded);
                }
                return Ok(raw.to_vec());
            }
            PdfObj::Name(sp) => {
                let name = sp
                    .as_bytes(filter_res.backing)
                    .ok_or(PdfError::InvalidObject)?;
                chain[0].0 = parse_filter_name(name)?;
                chain_len = 1;
                is_array_filter = false;
            }
            PdfObj::Array(arr) => {
                if arr.is_empty() {
                    if raw.len() > max_output {
                        return Err(PdfError::OutputLimitExceeded);
                    }
                    return Ok(raw.to_vec());
                }
                if arr.len() > MAX_FILTER_CHAIN {
                    return Err(PdfError::FilterError("filter chain exceeds maximum length"));
                }
                for (i, &elem) in arr.iter().enumerate() {
                    let elem_res = self.follow_refs(elem, filter_res.backing, arena, depth)?;
                    let name = elem_res
                        .obj
                        .as_name(elem_res.backing)
                        .ok_or(PdfError::InvalidObject)?;
                    chain[i].0 = parse_filter_name(name)?;
                }
                chain_len = arr.len();
                is_array_filter = true;
            }
            _ => return Err(PdfError::InvalidObject),
        }

        if let Some(dp_raw) = PdfObj::dict_get_raw(stream.dict, backing, b"DecodeParms") {
            let dp_res = self.follow_refs(dp_raw, backing, arena, depth)?;
            match dp_res.obj {
                PdfObj::Null => {}
                PdfObj::Dict(entries) => {
                    if is_array_filter && chain_len != 1 {
                        return Err(PdfError::InvalidObject);
                    }
                    chain[0].1 =
                        self.parse_decode_parms(chain[0].0, entries, dp_res.backing, arena, depth)?;
                }
                PdfObj::Array(arr) => {
                    if !is_array_filter {
                        return Err(PdfError::InvalidObject);
                    }
                    for (i, &elem) in arr.iter().take(chain_len).enumerate() {
                        let elem_res = self.follow_refs(elem, dp_res.backing, arena, depth)?;
                        match elem_res.obj {
                            PdfObj::Null => {}
                            PdfObj::Dict(entries) => {
                                chain[i].1 = self.parse_decode_parms(
                                    chain[i].0,
                                    entries,
                                    elem_res.backing,
                                    arena,
                                    depth,
                                )?;
                            }
                            _ => return Err(PdfError::InvalidObject),
                        }
                    }
                }
                _ => return Err(PdfError::InvalidObject),
            }
        }

        inflate::decode_filter_chain(&chain[..chain_len], raw, max_output)
    }

    #[inline(never)]
    fn parse_decode_parms<'a>(
        &self,
        filter: StreamFilter,
        entries: &[DictEntry<'a>],
        backing: &'a [u8],
        arena: &'a PageArena,
        depth: u32,
    ) -> Result<FilterDecodeParms, PdfError>
    where
        'd: 'a,
    {
        match filter {
            StreamFilter::FlateDecode => {
                let mut params = PredictorParams::default();
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Predictor") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.predictor = u16::try_from(n)
                        .ok()
                        .filter(|&p| p >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Columns") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.columns = usize::try_from(n)
                        .ok()
                        .filter(|&c| c >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Colors") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.colors = usize::try_from(n)
                        .ok()
                        .filter(|&c| c >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"BitsPerComponent") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.bits_per_component = usize::try_from(n)
                        .ok()
                        .filter(|&b| b >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                Ok(FilterDecodeParms::Predictor(params))
            }
            StreamFilter::LzwDecode => {
                let mut lzw = crate::inflate::LzwParams::default();
                let mut pred = PredictorParams::default();
                let mut has_pred = false;
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"EarlyChange") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    lzw.early_change = if n == 0 { 0 } else { 1 };
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Predictor") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    pred.predictor = u16::try_from(n)
                        .ok()
                        .filter(|&p| p >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                    has_pred = true;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Columns") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    pred.columns = usize::try_from(n)
                        .ok()
                        .filter(|&c| c >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Colors") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    pred.colors = usize::try_from(n)
                        .ok()
                        .filter(|&c| c >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"BitsPerComponent") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    pred.bits_per_component = usize::try_from(n)
                        .ok()
                        .filter(|&b| b >= 1)
                        .ok_or(PdfError::UnsupportedPredictor)?;
                }
                if has_pred {
                    lzw.predictor = Some(pred);
                }
                Ok(FilterDecodeParms::Lzw(lzw))
            }
            StreamFilter::CcittFaxDecode => {
                let mut params = CcittParams::default();
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"K") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.k = i32::try_from(n).map_err(|_| PdfError::InvalidObject)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"EndOfLine") {
                    params.end_of_line = self.resolve_to_bool(v, backing, arena, depth)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"EncodedByteAlign") {
                    params.encoded_byte_align = self.resolve_to_bool(v, backing, arena, depth)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Columns") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.columns = usize::try_from(n).map_err(|_| PdfError::InvalidObject)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"Rows") {
                    let n = self.resolve_to_i64(v, backing, arena, depth)?;
                    params.rows = usize::try_from(n).map_err(|_| PdfError::InvalidObject)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"EndOfBlock") {
                    params.end_of_block = self.resolve_to_bool(v, backing, arena, depth)?;
                }
                if let Some(v) = PdfObj::dict_get_raw(entries, backing, b"BlackIs1") {
                    params.black_is_1 = self.resolve_to_bool(v, backing, arena, depth)?;
                }
                Ok(FilterDecodeParms::Ccitt(params))
            }
            StreamFilter::AsciiHexDecode
            | StreamFilter::Ascii85Decode
            | StreamFilter::RunLengthDecode
            | StreamFilter::DctDecode => Ok(FilterDecodeParms::None),
        }
    }

    /// Resolves the document catalog (`/Root`) object from the trailer.
    pub fn catalog<'a>(&self, arena: &'a PageArena) -> Result<ResolvedObj<'a>, PdfError>
    where
        'd: 'a,
    {
        let root_ref = self.xref.trailer.root.ok_or(PdfError::ObjectNotFound)?;
        self.resolve_ref(root_ref, arena)
    }

    /// Resolves the root `/Pages` tree node and returns its `/Count` page count.
    pub fn page_count(&self, arena: &PageArena) -> Result<u32, PdfError> {
        let cat = self.catalog(arena)?;
        let pages_raw = cat
            .obj
            .dict_get(cat.backing, b"Pages")
            .ok_or(PdfError::InvalidObject)?;
        let pages = self.follow_refs(pages_raw, cat.backing, arena, 0)?;
        let count_raw = pages
            .obj
            .dict_get(pages.backing, b"Count")
            .ok_or(PdfError::InvalidObject)?;
        let count = self.resolve_to_i64(count_raw, pages.backing, arena, 0)?;
        u32::try_from(count).map_err(|_| PdfError::InvalidObject)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{ObjEntry, TrailerInfo};

    fn push_xref_entry(buf: &mut Vec<u8>, field1: u64, generation: u16, kind: char) {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(s, "{field1:010} {generation:05} {kind}");
        // Traditional xref rows must be exactly 20 bytes (including 2-byte EOL or space+LF).
        let row = format!("{field1:010} {generation:05} {kind} \n");
        debug_assert_eq!(row.len(), 20);
        let _ = s;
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

    fn zlib_compress_stored(raw: &[u8]) -> Vec<u8> {
        assert!(raw.len() <= u16::MAX as usize);
        let mut out = Vec::new();
        // Zlib CMF=0x78, FLG=0x01 (FCHECK makes (0x78*256 + 0x01) % 31 == 0)
        out.extend_from_slice(&[0x78, 0x01]);
        // Single final stored deflate block (BFINAL=1, BTYPE=00)
        out.push(0x01);
        let len = raw.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(raw);
        // Adler-32
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let adler = (s2 << 16) | s1;
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    fn ascii85_encode(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in raw.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            let mut val = u32::from_be_bytes(buf);
            if chunk.len() == 4 && val == 0 {
                out.push(b'z');
                continue;
            }
            let mut digits = [0u8; 5];
            for d in digits.iter_mut().rev() {
                *d = (val % 85) as u8 + b'!';
                val /= 85;
            }
            out.extend_from_slice(&digits[..chunk.len() + 1]);
        }
        out.extend_from_slice(b"~>");
        out
    }

    #[test]
    fn test_direct_primitives_nested_arrays_and_dicts() {
        let body = br#"<<
            /Flag true
            /Count 42
            /Scale 3.5
            /Label /Hello
            /Text (world)
            /Hex <4142>
            /Nil null
            /Arr [1 2.25 false [ /Nested 99 ]]
            /Sub << /Inner 7 >>
        >>"#;
        let pdf = build_traditional_pdf(&[(1, 0, body)], 1);
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let res = doc.resolve_object_num(1, &arena).unwrap();
        assert_eq!(
            res.obj
                .dict_get(res.backing, b"Flag")
                .and_then(PdfObj::as_bool),
            Some(true)
        );
        assert_eq!(
            res.obj
                .dict_get(res.backing, b"Count")
                .and_then(PdfObj::as_int),
            Some(42)
        );
        assert_eq!(
            res.obj
                .dict_get(res.backing, b"Count")
                .and_then(PdfObj::as_f64),
            Some(42.0)
        );
        assert_eq!(
            res.obj
                .dict_get(res.backing, b"Scale")
                .and_then(PdfObj::as_f64),
            Some(3.5)
        );
        assert_eq!(
            res.obj
                .dict_get(res.backing, b"Label")
                .and_then(|o| o.as_name(res.backing)),
            Some(b"Hello".as_slice())
        );
        assert_eq!(res.obj.dict_get(res.backing, b"Nil"), Some(PdfObj::Null));

        let arr = res
            .obj
            .dict_get(res.backing, b"Arr")
            .and_then(PdfObj::as_array)
            .unwrap();
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[0].as_int(), Some(1));
        assert_eq!(arr[1].as_f64(), Some(2.25));
        assert_eq!(arr[2].as_bool(), Some(false));
        let nested = arr[3].as_array().unwrap();
        assert_eq!(nested[0].as_name(res.backing), Some(b"Nested".as_slice()));
        assert_eq!(nested[1].as_int(), Some(99));

        let sub = res.obj.dict_get(res.backing, b"Sub").unwrap();
        assert_eq!(
            sub.dict_get(res.backing, b"Inner").and_then(PdfObj::as_int),
            Some(7)
        );
    }

    #[test]
    fn test_indirect_refs_and_missing_free_mismatch_null() {
        let pdf = build_traditional_pdf(
            &[
                (
                    1,
                    0,
                    b"<< /Ref2 2 0 R /Missing 99 0 R /Free 3 0 R /WrongGen 4 0 R >>",
                ),
                (2, 0, b"(ok)"),
                (4, 2, b"123"),
            ],
            1,
        );
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let root = doc
            .resolve_ref(
                ObjRef {
                    num: 1,
                    generation: 0,
                },
                &arena,
            )
            .unwrap();

        let ref2 = root
            .obj
            .dict_get(root.backing, b"Ref2")
            .unwrap()
            .as_ref()
            .unwrap();
        let r2 = doc.resolve_ref(ref2, &arena).unwrap();
        assert!(matches!(r2.obj, PdfObj::LitString(sp) if sp.as_bytes(r2.backing) == Some(b"ok")));

        let missing = root
            .obj
            .dict_get(root.backing, b"Missing")
            .unwrap()
            .as_ref()
            .unwrap();
        assert_eq!(doc.resolve_ref(missing, &arena).unwrap().obj, PdfObj::Null);

        let free_ref = root
            .obj
            .dict_get(root.backing, b"Free")
            .unwrap()
            .as_ref()
            .unwrap();
        assert_eq!(doc.resolve_ref(free_ref, &arena).unwrap().obj, PdfObj::Null);

        let wrong_gen = root
            .obj
            .dict_get(root.backing, b"WrongGen")
            .unwrap()
            .as_ref()
            .unwrap();
        assert_eq!(
            doc.resolve_ref(wrong_gen, &arena).unwrap().obj,
            PdfObj::Null
        );
        assert_eq!(
            doc.resolve_ref(
                ObjRef {
                    num: 4,
                    generation: 2
                },
                &arena
            )
            .unwrap()
            .obj,
            PdfObj::Int(123)
        );
    }

    #[test]
    fn test_stream_with_indirect_length_and_strict_eol() {
        let payload = b"BT /F1 12 Tf (Hello) Tj ET";
        let mut stm_body = Vec::new();
        stm_body.extend_from_slice(b"<< /Length 2 0 R >>\nstream\n");
        stm_body.extend_from_slice(payload);
        stm_body.extend_from_slice(b"\nendstream");

        let len_body = format!("{}", payload.len());
        let pdf = build_traditional_pdf(&[(1, 0, &stm_body), (2, 0, len_body.as_bytes())], 1);
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let res = doc.resolve_object_num(1, &arena).unwrap();
        let stm = res.obj.as_stream().unwrap();
        assert_eq!(stm.data.as_bytes(res.backing), Some(payload.as_slice()));
        let decoded = doc.decode_stream(stm, res.backing, &arena, 4096).unwrap();
        assert_eq!(decoded, payload);

        // Strict EOL check: `stream foo\n` (missing immediate CRLF or LF) must fail.
        let bad_stm = b"<< /Length 3 >>\nstream foo\nendstream";
        let bad_pdf = build_traditional_pdf(&[(1, 0, bad_stm)], 1);
        let bad_xref = XRefTable::parse(&bad_pdf).unwrap();
        let bad_doc = PdfDoc::new(&bad_pdf, &bad_xref);
        assert_eq!(
            bad_doc.resolve_object_num(1, &arena).unwrap_err(),
            PdfError::InvalidObject
        );
    }

    #[test]
    fn test_multi_filter_chain_ascii85_flate() {
        let original = b"Multi-filter PDF stream payload 0123456789!";
        let flated = zlib_compress_stored(original);
        let encoded = ascii85_encode(&flated);

        let mut stm_body = Vec::new();
        stm_body.extend_from_slice(
            format!(
                "<< /Length {} /Filter [/ASCII85Decode /FlateDecode] >>\nstream\r\n",
                encoded.len()
            )
            .as_bytes(),
        );
        stm_body.extend_from_slice(&encoded);
        stm_body.extend_from_slice(b"\r\nendstream");

        let pdf = build_traditional_pdf(&[(1, 0, &stm_body)], 1);
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let res = doc.resolve_object_num(1, &arena).unwrap();
        let stm = res.obj.as_stream().unwrap();
        let decoded = doc.decode_stream(stm, res.backing, &arena, 4096).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_compressed_objstm_resolution_and_nested_rejection() {
        // Objects 2 and 3 packed inside ObjStm (object 10), compressed with FlateDecode.
        let obj2 = b"<< /Type /Pages /Count 3 >>";
        let obj3 = b"(compressed-string)";
        let header = format!("2 0 3 {} ", obj2.len());
        let first = header.len();
        let mut stm_raw = Vec::new();
        stm_raw.extend_from_slice(header.as_bytes());
        stm_raw.extend_from_slice(obj2);
        stm_raw.extend_from_slice(obj3);
        let stm_compressed = zlib_compress_stored(&stm_raw);

        let mut stm_body = Vec::new();
        stm_body.extend_from_slice(
            format!(
                "<< /Type /ObjStm /N 2 /First {first} /Filter /FlateDecode /Length {} >>\nstream\n",
                stm_compressed.len()
            )
            .as_bytes(),
        );
        stm_body.extend_from_slice(&stm_compressed);
        stm_body.extend_from_slice(b"\nendstream");

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");
        let off1 = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let off10 = pdf.len() as u64;
        pdf.extend_from_slice(b"10 0 obj\n");
        pdf.extend_from_slice(&stm_body);
        pdf.extend_from_slice(b"\nendobj\n");

        let mut entries = vec![ObjEntry::UNSET; 12];
        entries[0] = ObjEntry::free(0, 65535);
        entries[1] = ObjEntry::in_use(off1, 0).unwrap();
        entries[2] = ObjEntry::compressed(10, 0);
        entries[3] = ObjEntry::compressed(10, 1);
        entries[10] = ObjEntry::in_use(off10, 0).unwrap();
        // Object 11 claims to be inside compressed object 2 (nested compressed ObjStm -> forbidden).
        entries[11] = ObjEntry::compressed(2, 0);

        let xref = XRefTable {
            version: (1, 5),
            entries,
            trailer: TrailerInfo {
                size: 12,
                root: Some(ObjRef {
                    num: 1,
                    generation: 0,
                }),
                ..TrailerInfo::default()
            },
            sections_parsed: 1,
        };

        let arena = PageArena::new(128 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        // Catalog -> Pages -> Count traversal across uncompressed + compressed ObjStm.
        assert_eq!(doc.page_count(&arena).unwrap(), 3);

        // Resolve compressed string and inspect bytes via `resolved.backing`.
        let res3 = doc
            .resolve_ref(
                ObjRef {
                    num: 3,
                    generation: 0,
                },
                &arena,
            )
            .unwrap();
        assert!(
            matches!(res3.obj, PdfObj::LitString(sp) if sp.as_bytes(res3.backing) == Some(b"compressed-string"))
        );

        // Wrong generation on compressed object returns Null (ISO 32000-1 §7.5.7).
        let wrong_gen = doc
            .resolve_ref(
                ObjRef {
                    num: 3,
                    generation: 1,
                },
                &arena,
            )
            .unwrap();
        assert_eq!(wrong_gen.obj, PdfObj::Null);

        // Nested compressed ObjStm must be rejected.
        assert_eq!(
            doc.resolve_object_num(11, &arena).unwrap_err(),
            PdfError::InvalidObjectStream
        );
    }

    #[test]
    fn test_deeply_nested_array_exceeds_recursion_limit() {
        let mut body = Vec::with_capacity(131);
        body.resize(65, b'[');
        body.push(b'1');
        body.resize(131, b']');
        let pdf = build_traditional_pdf(&[(1, 0, &body)], 1);
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        assert_eq!(
            doc.resolve_object_num(1, &arena).unwrap_err(),
            PdfError::RecursionLimitExceeded
        );
    }

    #[test]
    fn test_indirect_length_self_cycle_returns_recursion_limit() {
        let stm_body = b"<< /Length 1 0 R >>\nstream\nhello\nendstream";
        let pdf = build_traditional_pdf(&[(1, 0, stm_body)], 1);
        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        assert_eq!(
            doc.resolve_object_num(1, &arena).unwrap_err(),
            PdfError::RecursionLimitExceeded
        );
    }
}
