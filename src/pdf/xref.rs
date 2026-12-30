//! Zero-copy PDF header, `startxref`, traditional XRef table, and PDF 1.5+ XRef stream parser.

use crate::inflate::{self, PredictorParams};
use crate::pdf::{ObjEntry, ObjRef, TrailerInfo, XRefTable};
use crate::{PdfError, Span};

const MAX_XREF_ENTRIES: usize = 10_000_000;
const MAX_PREV_DEPTH: usize = 128;
const MAX_XREF_STREAM_BYTES: usize = 64 * 1024 * 1024;
const MAX_NEST_DEPTH: u32 = 64;

#[inline]
const fn is_pdf_ws(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

#[inline]
const fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

#[inline]
const fn is_ws_or_delim(b: u8) -> bool {
    is_pdf_ws(b) || is_pdf_delim(b)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterKind {
    None,
    FlateDecode,
}

#[derive(Debug, Clone, Copy)]
struct XRefStreamDict {
    is_xref_type: bool,
    length: Option<usize>,
    w: Option<[u8; 3]>,
    index_span: Option<Span>,
    filter: FilterKind,
    decode_parms: Option<PredictorParams>,
    trailer: TrailerInfo,
}

impl Default for XRefStreamDict {
    fn default() -> Self {
        Self {
            is_xref_type: false,
            length: None,
            w: None,
            index_span: None,
            filter: FilterKind::None,
            decode_parms: None,
            trailer: TrailerInfo::default(),
        }
    }
}

enum StreamBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> StreamBytes<'a> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy cursor over an immutable PDF byte buffer.
struct Lexer<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    #[inline]
    const fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    #[inline]
    fn starts_with(&self, pat: &[u8]) -> bool {
        self.data
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(pat))
    }

    #[inline]
    fn starts_with_keyword(&self, kw: &[u8]) -> bool {
        let Some(rest) = self.data.get(self.pos..) else {
            return false;
        };
        if !rest.starts_with(kw) {
            return false;
        }
        rest.get(kw.len()).is_none_or(|&b| is_ws_or_delim(b))
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(&b) = self.data.get(self.pos) {
            if is_pdf_ws(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while let Some(&c) = self.data.get(self.pos) {
                    self.pos += 1;
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn read_atom(&mut self) -> Option<&'a [u8]> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while let Some(&b) = self.data.get(self.pos) {
            if is_ws_or_delim(b) {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            None
        } else {
            Some(&self.data[start..self.pos])
        }
    }

    #[inline]
    fn read_keyword(&mut self) -> Option<&'a [u8]> {
        self.read_atom()
    }

    fn read_u64(&mut self) -> Option<u64> {
        self.skip_ws_and_comments();
        let saved = self.pos;
        let mut val = 0u64;
        let mut digits = 0usize;
        while let Some(&b) = self.data.get(self.pos) {
            if b.is_ascii_digit() {
                val = val.checked_mul(10)?.checked_add((b - b'0') as u64)?;
                self.pos += 1;
                digits += 1;
            } else if is_ws_or_delim(b) {
                break;
            } else {
                self.pos = saved;
                return None;
            }
        }
        if digits == 0 {
            self.pos = saved;
            None
        } else {
            Some(val)
        }
    }

    fn read_name(&mut self) -> Option<&'a [u8]> {
        self.skip_ws_and_comments();
        if self.peek() != Some(b'/') {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(&b) = self.data.get(self.pos) {
            if is_ws_or_delim(b) {
                break;
            }
            self.pos += 1;
        }
        Some(&self.data[start..self.pos])
    }

    fn try_read_obj_ref(&mut self) -> Option<ObjRef> {
        let saved = self.pos;
        let Some(num_u64) = self.read_u64() else {
            self.pos = saved;
            return None;
        };
        let Ok(num) = u32::try_from(num_u64) else {
            self.pos = saved;
            return None;
        };
        let Some(gen_u64) = self.read_u64() else {
            self.pos = saved;
            return None;
        };
        let Ok(generation) = u16::try_from(gen_u64) else {
            self.pos = saved;
            return None;
        };
        if self.read_keyword() != Some(b"R") {
            self.pos = saved;
            return None;
        }
        Some(ObjRef { num, generation })
    }

    fn skip_literal_string(&mut self) -> Result<Span, PdfError> {
        self.skip_ws_and_comments();
        if self.peek() != Some(b'(') {
            return Err(PdfError::InvalidTrailer);
        }
        let start = self.pos;
        self.pos += 1;
        let mut depth = 1usize;
        while let Some(&b) = self.data.get(self.pos) {
            self.pos += 1;
            match b {
                b'\\' => {
                    if self.pos >= self.data.len() {
                        return Err(PdfError::UnexpectedEof);
                    }
                    self.pos += 1;
                }
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Span::from_range(start, self.pos).ok_or(PdfError::InvalidTrailer);
                    }
                }
                _ => {}
            }
        }
        Err(PdfError::UnexpectedEof)
    }

    fn skip_hex_string(&mut self) -> Result<Span, PdfError> {
        self.skip_ws_and_comments();
        if !self.starts_with(b"<") || self.starts_with(b"<<") {
            return Err(PdfError::InvalidTrailer);
        }
        let start = self.pos;
        self.pos += 1;
        while let Some(&b) = self.data.get(self.pos) {
            self.pos += 1;
            if b == b'>' {
                return Span::from_range(start, self.pos).ok_or(PdfError::InvalidTrailer);
            }
        }
        Err(PdfError::UnexpectedEof)
    }

    fn skip_array(&mut self, depth: u32) -> Result<Span, PdfError> {
        self.skip_ws_and_comments();
        if depth > MAX_NEST_DEPTH || self.peek() != Some(b'[') {
            return Err(PdfError::InvalidTrailer);
        }
        self.pos += 1;
        let inner_start = self.pos;
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b"]") {
                let inner_end = self.pos;
                self.pos += 1;
                return Span::from_range(inner_start, inner_end).ok_or(PdfError::InvalidTrailer);
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            self.skip_value(depth + 1)?;
        }
    }

    fn skip_dict(&mut self, depth: u32) -> Result<Span, PdfError> {
        self.skip_ws_and_comments();
        if depth > MAX_NEST_DEPTH || !self.starts_with(b"<<") {
            return Err(PdfError::InvalidTrailer);
        }
        let start = self.pos;
        self.pos += 2;
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b">>") {
                self.pos += 2;
                return Span::from_range(start, self.pos).ok_or(PdfError::InvalidTrailer);
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            if self.peek() != Some(b'/') {
                return Err(PdfError::InvalidTrailer);
            }
            let _ = self.read_name().ok_or(PdfError::InvalidTrailer)?;
            self.skip_value(depth + 1)?;
        }
    }

    #[inline(never)]
    fn skip_value(&mut self, depth: u32) -> Result<(), PdfError> {
        if depth > MAX_NEST_DEPTH {
            return Err(PdfError::InvalidTrailer);
        }
        self.skip_ws_and_comments();
        let Some(b) = self.peek() else {
            return Err(PdfError::UnexpectedEof);
        };
        match b {
            b'<' => {
                if self.starts_with(b"<<") {
                    let _ = self.skip_dict(depth + 1)?;
                } else {
                    let _ = self.skip_hex_string()?;
                }
            }
            b'(' => {
                let _ = self.skip_literal_string()?;
            }
            b'[' => {
                let _ = self.skip_array(depth + 1)?;
            }
            b'/' => {
                let _ = self.read_name().ok_or(PdfError::InvalidTrailer)?;
            }
            b'>' | b']' | b')' | b'{' | b'}' => {
                return Err(PdfError::InvalidTrailer);
            }
            _ => {
                if self.try_read_obj_ref().is_none() && self.read_atom().is_none() {
                    return Err(PdfError::InvalidTrailer);
                }
            }
        }
        Ok(())
    }

    fn parse_id_array(&mut self) -> Result<Option<[Span; 2]>, PdfError> {
        self.skip_ws_and_comments();
        if self.peek() != Some(b'[') {
            return Err(PdfError::InvalidTrailer);
        }
        self.pos += 1;
        let mut ids = [Span::default(); 2];
        let mut count = 0usize;
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b"]") {
                self.pos += 1;
                break;
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            if self.starts_with(b"<<") {
                return Err(PdfError::InvalidTrailer);
            } else if self.starts_with(b"<") {
                let sp = self.skip_hex_string()?;
                if count < 2 {
                    ids[count] = sp;
                    count += 1;
                }
            } else if self.starts_with(b"(") {
                let sp = self.skip_literal_string()?;
                if count < 2 {
                    ids[count] = sp;
                    count += 1;
                }
            } else {
                self.skip_value(1)?;
            }
        }
        if count == 2 { Ok(Some(ids)) } else { Ok(None) }
    }

    #[inline(never)]
    fn parse_trailer_key(
        &mut self,
        key: &[u8],
        trailer: &mut TrailerInfo,
    ) -> Result<bool, PdfError> {
        match key {
            b"Size" => {
                let v = self.read_u64().ok_or(PdfError::InvalidTrailer)?;
                trailer.size = u32::try_from(v).map_err(|_| PdfError::ObjectNumberOutOfRange)?;
                Ok(true)
            }
            b"Root" => {
                trailer.root = Some(self.try_read_obj_ref().ok_or(PdfError::InvalidTrailer)?);
                Ok(true)
            }
            b"Info" => {
                self.skip_ws_and_comments();
                if self.starts_with_keyword(b"null") {
                    self.pos += 4;
                    trailer.info = None;
                } else {
                    trailer.info = Some(self.try_read_obj_ref().ok_or(PdfError::InvalidTrailer)?);
                }
                Ok(true)
            }
            b"Encrypt" => {
                self.skip_ws_and_comments();
                if self.starts_with_keyword(b"null") {
                    self.pos += 4;
                    trailer.encrypt = None;
                } else {
                    trailer.encrypt =
                        Some(self.try_read_obj_ref().ok_or(PdfError::InvalidTrailer)?);
                }
                Ok(true)
            }
            b"ID" => {
                trailer.id = self.parse_id_array()?;
                Ok(true)
            }
            b"Prev" => {
                let v = self.read_u64().ok_or(PdfError::InvalidTrailer)?;
                trailer.prev = Some(v);
                Ok(true)
            }
            b"XRefStm" => {
                let v = self.read_u64().ok_or(PdfError::InvalidTrailer)?;
                trailer.xref_stm = Some(v);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    #[inline(never)]
    fn parse_trailer_dict(&mut self) -> Result<TrailerInfo, PdfError> {
        self.skip_ws_and_comments();
        if !self.starts_with(b"<<") {
            return Err(PdfError::InvalidTrailer);
        }
        self.pos += 2;
        let mut trailer = TrailerInfo::default();
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b">>") {
                self.pos += 2;
                return Ok(trailer);
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            let key = self.read_name().ok_or(PdfError::InvalidTrailer)?;
            if !self.parse_trailer_key(key, &mut trailer)? {
                self.skip_value(1)?;
            }
        }
    }

    fn parse_w_array(&mut self) -> Result<[u8; 3], PdfError> {
        self.skip_ws_and_comments();
        if self.peek() != Some(b'[') {
            return Err(PdfError::InvalidXrefStream);
        }
        self.pos += 1;
        let mut w = [0u8; 3];
        for slot in &mut w {
            let v = self.read_u64().ok_or(PdfError::InvalidXrefStream)?;
            if v > 8 {
                return Err(PdfError::InvalidXrefStream);
            }
            *slot = v as u8;
        }
        self.skip_ws_and_comments();
        if self.peek() != Some(b']') {
            return Err(PdfError::InvalidXrefStream);
        }
        self.pos += 1;
        Ok(w)
    }

    fn parse_filter_value(&mut self) -> Result<FilterKind, PdfError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(b'/') => {
                let name = self.read_name().ok_or(PdfError::InvalidXrefStream)?;
                if name == b"FlateDecode" {
                    Ok(FilterKind::FlateDecode)
                } else {
                    Err(PdfError::UnsupportedFilter)
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws_and_comments();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(FilterKind::None);
                }
                let name = self.read_name().ok_or(PdfError::UnsupportedFilter)?;
                if name != b"FlateDecode" {
                    return Err(PdfError::UnsupportedFilter);
                }
                self.skip_ws_and_comments();
                if self.peek() != Some(b']') {
                    return Err(PdfError::UnsupportedFilter);
                }
                self.pos += 1;
                Ok(FilterKind::FlateDecode)
            }
            _ => {
                if self.read_atom() == Some(b"null") {
                    Ok(FilterKind::None)
                } else {
                    Err(PdfError::UnsupportedFilter)
                }
            }
        }
    }

    #[inline(never)]
    fn parse_predictor_dict(&mut self) -> Result<PredictorParams, PdfError> {
        self.skip_ws_and_comments();
        if !self.starts_with(b"<<") {
            return Err(PdfError::InvalidXrefStream);
        }
        self.pos += 2;
        let mut params = PredictorParams::default();
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b">>") {
                self.pos += 2;
                return Ok(params);
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            let key = self.read_name().ok_or(PdfError::InvalidXrefStream)?;
            match key {
                b"Predictor" => {
                    let v = self.read_u64().ok_or(PdfError::UnsupportedPredictor)?;
                    params.predictor =
                        u16::try_from(v).map_err(|_| PdfError::UnsupportedPredictor)?;
                }
                b"Columns" => {
                    let v = self.read_u64().ok_or(PdfError::UnsupportedPredictor)?;
                    params.columns =
                        usize::try_from(v).map_err(|_| PdfError::UnsupportedPredictor)?;
                }
                b"Colors" => {
                    let v = self.read_u64().ok_or(PdfError::UnsupportedPredictor)?;
                    params.colors =
                        usize::try_from(v).map_err(|_| PdfError::UnsupportedPredictor)?;
                }
                b"BitsPerComponent" => {
                    let v = self.read_u64().ok_or(PdfError::UnsupportedPredictor)?;
                    params.bits_per_component =
                        usize::try_from(v).map_err(|_| PdfError::UnsupportedPredictor)?;
                }
                _ => self.skip_value(1)?,
            }
        }
    }

    fn parse_decode_parms(&mut self) -> Result<Option<PredictorParams>, PdfError> {
        self.skip_ws_and_comments();
        if self.starts_with(b"<<") {
            Ok(Some(self.parse_predictor_dict()?))
        } else if self.peek() == Some(b'[') {
            self.pos += 1;
            self.skip_ws_and_comments();
            let res = if self.peek() == Some(b']') {
                None
            } else if self.starts_with(b"<<") {
                Some(self.parse_predictor_dict()?)
            } else if self.read_atom() == Some(b"null") {
                None
            } else {
                return Err(PdfError::InvalidXrefStream);
            };
            self.skip_ws_and_comments();
            if self.peek() != Some(b']') {
                return Err(PdfError::InvalidXrefStream);
            }
            self.pos += 1;
            Ok(res)
        } else if self.read_atom() == Some(b"null") {
            Ok(None)
        } else {
            Err(PdfError::InvalidXrefStream)
        }
    }

    fn parse_xref_stream_dict(&mut self) -> Result<XRefStreamDict, PdfError> {
        self.skip_ws_and_comments();
        if !self.starts_with(b"<<") {
            return Err(PdfError::InvalidXrefStream);
        }
        self.pos += 2;
        let mut dict = XRefStreamDict::default();
        loop {
            self.skip_ws_and_comments();
            if self.starts_with(b">>") {
                self.pos += 2;
                return Ok(dict);
            }
            if self.is_eof() {
                return Err(PdfError::UnexpectedEof);
            }
            let key = self.read_name().ok_or(PdfError::InvalidXrefStream)?;
            match key {
                b"Type" => {
                    let val = self.read_name().ok_or(PdfError::InvalidXrefStream)?;
                    dict.is_xref_type = val == b"XRef";
                }
                b"Length" => {
                    let v = self.read_u64().ok_or(PdfError::InvalidXrefStream)?;
                    dict.length =
                        Some(usize::try_from(v).map_err(|_| PdfError::InvalidXrefStream)?);
                }
                b"W" => {
                    dict.w = Some(self.parse_w_array()?);
                }
                b"Index" => {
                    dict.index_span = Some(self.skip_array(1)?);
                }
                b"Filter" => {
                    dict.filter = self.parse_filter_value()?;
                }
                b"DecodeParms" => {
                    dict.decode_parms = self.parse_decode_parms()?;
                }
                _ => {
                    if !self.parse_trailer_key(key, &mut dict.trailer)? {
                        self.skip_value(1)?;
                    }
                }
            }
        }
    }
}

/// Parses `%PDF-X.Y` within the first 1024 bytes of `data`.
pub fn parse_header(data: &[u8]) -> Result<(u8, u8), PdfError> {
    let window = &data[..data.len().min(1024)];
    for w in window.windows(8) {
        if w.starts_with(b"%PDF-") && w[5].is_ascii_digit() && w[6] == b'.' && w[7].is_ascii_digit()
        {
            return Ok((w[5] - b'0', w[7] - b'0'));
        }
    }
    Err(PdfError::InvalidPdfHeader)
}

/// Locates the final `startxref` byte offset within the trailing 4096 bytes of `data`.
pub fn find_startxref(data: &[u8]) -> Result<u64, PdfError> {
    let tail_start = data.len().saturating_sub(4096);
    let tail = &data[tail_start..];

    let search_limit = tail
        .windows(5)
        .rposition(|w| w == b"%%EOF")
        .unwrap_or(tail.len());
    let search_slice = &tail[..search_limit];

    const KW: &[u8] = b"startxref";
    if search_slice.len() < KW.len() {
        return Err(PdfError::MissingStartXref);
    }

    let mut idx = search_slice.len() - KW.len();
    loop {
        if &search_slice[idx..idx + KW.len()] == KW {
            let left_ok = idx == 0 || is_ws_or_delim(search_slice[idx - 1]);
            let right_pos = idx + KW.len();
            let right_ok =
                right_pos < search_slice.len() && is_ws_or_delim(search_slice[right_pos]);
            if left_ok && right_ok {
                let mut lexer = Lexer::new(data, tail_start + right_pos);
                let offset = lexer.read_u64().ok_or(PdfError::MissingStartXref)?;
                if offset >= data.len() as u64 {
                    return Err(PdfError::InvalidXrefOffset);
                }
                return Ok(offset);
            }
        }
        if idx == 0 {
            break;
        }
        idx -= 1;
    }

    Err(PdfError::MissingStartXref)
}

#[inline]
fn read_be_u64(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes {
        val = (val << 8) | (b as u64);
    }
    val
}

#[inline]
fn read_be_fast(bytes: &[u8], w: usize) -> u64 {
    match w {
        0 => 0,
        1 => u64::from(bytes[0]),
        2 => u64::from(u16::from_be_bytes([bytes[0], bytes[1]])),
        3 => (u64::from(bytes[0]) << 16) | (u64::from(bytes[1]) << 8) | u64::from(bytes[2]),
        4 => u64::from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        _ => read_be_u64(&bytes[..w]),
    }
}

/// Fast parser for canonical 20-byte ISO 32000-1 traditional XRef rows
/// (`NNNNNNNNNN GGGGG (n|f) ( \n| \r|\r\n)`).
#[inline]
fn try_parse_xref_row_20(row: &[u8]) -> Option<(u64, u16, u8)> {
    if row.len() < 20 || row[10] != b' ' || row[16] != b' ' {
        return None;
    }
    let status = row[17];
    if status != b'n' && status != b'f' {
        return None;
    }
    let eol_ok = matches!(
        (row[18], row[19]),
        (b' ', b'\n') | (b' ', b'\r') | (b'\r', b'\n')
    );
    if !eol_ok {
        return None;
    }
    let mut offset = 0u64;
    for &b in &row[0..10] {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        offset = offset * 10 + u64::from(d);
    }
    let mut gen_num = 0u32;
    for &b in &row[11..16] {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        gen_num = gen_num * 10 + u32::from(d);
    }
    let gen_u16 = u16::try_from(gen_num).ok()?;
    Some((offset, gen_u16, status))
}

fn record_visited(
    visited: &mut [u64; MAX_PREV_DEPTH],
    visited_len: &mut usize,
    offset: u64,
    data_len: usize,
) -> Result<(), PdfError> {
    if offset >= data_len as u64 {
        return Err(PdfError::InvalidXrefOffset);
    }
    if visited[..*visited_len].contains(&offset) || *visited_len >= MAX_PREV_DEPTH {
        return Err(PdfError::XrefCycleDetected);
    }
    visited[*visited_len] = offset;
    *visited_len += 1;
    Ok(())
}

fn parse_xref_table(
    data: &[u8],
    offset: u64,
    entries: &mut Vec<ObjEntry>,
) -> Result<TrailerInfo, PdfError> {
    let mut lexer = Lexer::new(data, offset as usize);
    lexer.skip_ws_and_comments();
    if !lexer.starts_with_keyword(b"xref") {
        return Err(PdfError::InvalidXrefTable);
    }
    lexer.pos += 4;

    loop {
        lexer.skip_ws_and_comments();
        if lexer.starts_with_keyword(b"trailer") {
            lexer.pos += 7;
            return lexer.parse_trailer_dict();
        }
        if lexer.is_eof() {
            return Err(PdfError::InvalidXrefTable);
        }

        let first_obj = lexer.read_u64().ok_or(PdfError::InvalidXrefTable)?;
        let count = lexer.read_u64().ok_or(PdfError::InvalidXrefTable)?;
        let end_obj = first_obj
            .checked_add(count)
            .ok_or(PdfError::ObjectNumberOutOfRange)?;
        if end_obj > MAX_XREF_ENTRIES as u64 {
            return Err(PdfError::ObjectNumberOutOfRange);
        }

        // Reject truncated subsections before allocating up to `MAX_XREF_ENTRIES` slots.
        let count_usize = usize::try_from(count).map_err(|_| PdfError::InvalidXrefTable)?;
        let min_bytes = count_usize
            .checked_mul(5)
            .ok_or(PdfError::InvalidXrefTable)?;
        if min_bytes > data.len().saturating_sub(lexer.pos) {
            return Err(PdfError::InvalidXrefTable);
        }

        let end_usize = end_obj as usize;
        if end_usize > entries.len() {
            entries.resize(end_usize, ObjEntry::UNSET);
        }
        lexer.skip_ws_and_comments();

        let mut pos = lexer.pos;
        for dst in &mut entries[first_obj as usize..end_usize] {
            if let Some(row) = data.get(pos..pos + 20)
                && let Some((entry_offset, gen_u16, status)) = try_parse_xref_row_20(row)
            {
                pos += 20;
                if dst.is_unset() {
                    *dst = if status == b'n' {
                        ObjEntry::in_use(entry_offset, gen_u16)?
                    } else {
                        ObjEntry::free(entry_offset, gen_u16)
                    };
                }
                continue;
            }

            lexer.pos = pos;
            let entry_offset = lexer.read_u64().ok_or(PdfError::InvalidXrefTable)?;
            let entry_gen = lexer.read_u64().ok_or(PdfError::InvalidXrefTable)?;
            let gen_u16 = u16::try_from(entry_gen).map_err(|_| PdfError::InvalidXrefTable)?;

            lexer.skip_ws_and_comments();
            let status = lexer.peek().ok_or(PdfError::InvalidXrefTable)?;
            if status != b'n' && status != b'f' {
                return Err(PdfError::InvalidXrefTable);
            }
            lexer.pos += 1;
            if let Some(next) = lexer.peek()
                && !is_ws_or_delim(next)
            {
                return Err(PdfError::InvalidXrefTable);
            }
            pos = lexer.pos;

            if dst.is_unset() {
                *dst = if status == b'n' {
                    ObjEntry::in_use(entry_offset, gen_u16)?
                } else {
                    ObjEntry::free(entry_offset, gen_u16)
                };
            }
        }
        lexer.pos = pos;
    }
}

#[inline(always)]
fn write_xref_stream_entry(
    dst: &mut ObjEntry,
    field1: u64,
    field2: u64,
    field3: u64,
) -> Result<(), PdfError> {
    if dst.is_unset() {
        *dst = match field1 {
            0 => ObjEntry::free(
                field2,
                u16::try_from(field3).map_err(|_| PdfError::InvalidXrefStream)?,
            ),
            1 => ObjEntry::in_use(
                field2,
                u16::try_from(field3).map_err(|_| PdfError::InvalidXrefStream)?,
            )?,
            2 => ObjEntry::compressed(
                u32::try_from(field2).map_err(|_| PdfError::InvalidXrefStream)?,
                u16::try_from(field3).map_err(|_| PdfError::InvalidXrefStream)?,
            ),
            _ => ObjEntry::free(0, 0),
        };
    }
    Ok(())
}

fn apply_xref_subsection(
    decoded: &[u8],
    byte_pos: &mut usize,
    first_obj: u64,
    count: u64,
    w: [u8; 3],
    entry_size: usize,
    entries: &mut Vec<ObjEntry>,
) -> Result<(), PdfError> {
    let end_obj = first_obj
        .checked_add(count)
        .ok_or(PdfError::ObjectNumberOutOfRange)?;
    if end_obj > MAX_XREF_ENTRIES as u64 {
        return Err(PdfError::ObjectNumberOutOfRange);
    }

    let count_usize = usize::try_from(count).map_err(|_| PdfError::InvalidXrefStream)?;
    let needed = count_usize
        .checked_mul(entry_size)
        .ok_or(PdfError::InvalidXrefStream)?;
    let end_byte = byte_pos
        .checked_add(needed)
        .ok_or(PdfError::InvalidXrefStream)?;
    if end_byte > decoded.len() {
        return Err(PdfError::InvalidXrefStream);
    }

    let end_usize = end_obj as usize;
    if end_usize > entries.len() {
        entries.resize(end_usize, ObjEntry::UNSET);
    }

    let slice = &decoded[*byte_pos..end_byte];
    let dst_entries = &mut entries[first_obj as usize..end_usize];

    match w {
        [1, 2, 1] => {
            for (dst, ch) in dst_entries.iter_mut().zip(slice.as_chunks::<4>().0) {
                let f1 = u64::from(ch[0]);
                let f2 = u64::from(u16::from_be_bytes([ch[1], ch[2]]));
                let f3 = u64::from(ch[3]);
                write_xref_stream_entry(dst, f1, f2, f3)?;
            }
        }
        [1, 3, 1] => {
            for (dst, ch) in dst_entries.iter_mut().zip(slice.as_chunks::<5>().0) {
                let f1 = u64::from(ch[0]);
                let f2 = (u64::from(ch[1]) << 16) | (u64::from(ch[2]) << 8) | u64::from(ch[3]);
                let f3 = u64::from(ch[4]);
                write_xref_stream_entry(dst, f1, f2, f3)?;
            }
        }
        [1, 4, 1] => {
            for (dst, ch) in dst_entries.iter_mut().zip(slice.as_chunks::<6>().0) {
                let f1 = u64::from(ch[0]);
                let f2 = u64::from(u32::from_be_bytes([ch[1], ch[2], ch[3], ch[4]]));
                let f3 = u64::from(ch[5]);
                write_xref_stream_entry(dst, f1, f2, f3)?;
            }
        }
        [1, 3, 2] => {
            for (dst, ch) in dst_entries.iter_mut().zip(slice.as_chunks::<6>().0) {
                let f1 = u64::from(ch[0]);
                let f2 = (u64::from(ch[1]) << 16) | (u64::from(ch[2]) << 8) | u64::from(ch[3]);
                let f3 = u64::from(u16::from_be_bytes([ch[4], ch[5]]));
                write_xref_stream_entry(dst, f1, f2, f3)?;
            }
        }
        [1, 4, 2] => {
            for (dst, ch) in dst_entries.iter_mut().zip(slice.as_chunks::<7>().0) {
                let f1 = u64::from(ch[0]);
                let f2 = u64::from(u32::from_be_bytes([ch[1], ch[2], ch[3], ch[4]]));
                let f3 = u64::from(u16::from_be_bytes([ch[5], ch[6]]));
                write_xref_stream_entry(dst, f1, f2, f3)?;
            }
        }
        _ => {
            let w0 = w[0] as usize;
            let w1 = w[1] as usize;
            let w2 = w[2] as usize;
            for (dst, ch) in dst_entries.iter_mut().zip(slice.chunks_exact(entry_size)) {
                let field1 = if w0 == 0 {
                    1
                } else {
                    read_be_fast(&ch[..w0], w0)
                };
                let field2 = read_be_fast(&ch[w0..w0 + w1], w1);
                let field3 = read_be_fast(&ch[w0 + w1..entry_size], w2);
                write_xref_stream_entry(dst, field1, field2, field3)?;
            }
        }
    }

    *byte_pos = end_byte;
    Ok(())
}

#[inline(never)]
fn parse_xref_stream(
    data: &[u8],
    offset: u64,
    entries: &mut Vec<ObjEntry>,
) -> Result<TrailerInfo, PdfError> {
    let mut lexer = Lexer::new(data, offset as usize);
    lexer.skip_ws_and_comments();

    let _obj_num = lexer.read_u64().ok_or(PdfError::InvalidXrefStream)?;
    let _obj_gen = lexer.read_u64().ok_or(PdfError::InvalidXrefStream)?;
    if lexer.read_keyword() != Some(b"obj") {
        return Err(PdfError::InvalidXrefStream);
    }

    let dict = lexer.parse_xref_stream_dict()?;
    if !dict.is_xref_type {
        return Err(PdfError::InvalidXrefStream);
    }
    let length = dict.length.ok_or(PdfError::InvalidXrefStream)?;
    let w = dict.w.ok_or(PdfError::InvalidXrefStream)?;
    let entry_size = (w[0] as usize) + (w[1] as usize) + (w[2] as usize);
    if entry_size == 0 {
        return Err(PdfError::InvalidXrefStream);
    }

    lexer.skip_ws_and_comments();
    if !lexer.starts_with(b"stream") {
        return Err(PdfError::InvalidXrefStream);
    }
    lexer.pos += 6;

    // ISO 32000-1 §7.3.8.1: `stream` must be immediately followed by CRLF or LF.
    if lexer.starts_with(b"\r\n") {
        lexer.pos += 2;
    } else if lexer.starts_with(b"\n") {
        lexer.pos += 1;
    } else {
        return Err(PdfError::InvalidXrefStream);
    }

    let stream_start = lexer.pos;
    let stream_end = stream_start
        .checked_add(length)
        .ok_or(PdfError::InvalidXrefStream)?;
    if stream_end > data.len() {
        return Err(PdfError::UnexpectedEof);
    }

    let raw = &data[stream_start..stream_end];
    let decoded_buf = match dict.filter {
        FilterKind::None => StreamBytes::Borrowed(raw),
        FilterKind::FlateDecode => StreamBytes::Owned(inflate::decode_flate_stream(
            raw,
            dict.decode_parms,
            MAX_XREF_STREAM_BYTES,
        )?),
    };
    let decoded = decoded_buf.as_slice();

    let mut byte_pos = 0usize;
    if let Some(index_span) = dict.index_span {
        let index_bytes = index_span
            .as_bytes(data)
            .ok_or(PdfError::InvalidXrefStream)?;
        let mut idx_lexer = Lexer::new(index_bytes, 0);
        loop {
            idx_lexer.skip_ws_and_comments();
            if idx_lexer.is_eof() {
                break;
            }
            let first = idx_lexer.read_u64().ok_or(PdfError::InvalidXrefStream)?;
            let count = idx_lexer.read_u64().ok_or(PdfError::InvalidXrefStream)?;
            apply_xref_subsection(decoded, &mut byte_pos, first, count, w, entry_size, entries)?;
        }
    } else {
        apply_xref_subsection(
            decoded,
            &mut byte_pos,
            0,
            dict.trailer.size as u64,
            w,
            entry_size,
            entries,
        )?;
    }

    Ok(dict.trailer)
}

/// Fills still-unset slots of `entries` (newer revisions) from an older `section`.
fn merge_older_section(entries: &mut Vec<ObjEntry>, section: &[ObjEntry]) {
    if section.len() > entries.len() {
        entries.resize(section.len(), ObjEntry::UNSET);
    }
    for (dst, &src) in entries.iter_mut().zip(section) {
        if dst.is_unset() {
            *dst = src;
        }
    }
}

/// Parses the PDF header, `startxref`, and complete `/Prev` XRef chain into `XRefTable`.
#[inline(never)]
pub fn parse_xref(data: &[u8]) -> Result<XRefTable, PdfError> {
    let version = parse_header(data)?;
    let start_offset = find_startxref(data)?;

    let mut entries = Vec::new();
    let mut visited = [0u64; MAX_PREV_DEPTH];
    let mut visited_len = 0usize;
    let mut sections_parsed = 0u32;
    let mut primary_trailer: Option<TrailerInfo> = None;
    let mut current_offset = Some(start_offset);

    while let Some(offset) = current_offset {
        record_visited(&mut visited, &mut visited_len, offset, data.len())?;

        let mut probe = Lexer::new(data, offset as usize);
        probe.skip_ws_and_comments();
        let trailer = if probe.starts_with_keyword(b"xref") {
            if entries.is_empty() {
                // Fast zero-copy primary revision path (no temporary `section` Vec allocation).
                let t = parse_xref_table(data, offset, &mut entries)?;
                sections_parsed += 1;

                if let Some(stm_off) = t.xref_stm {
                    record_visited(&mut visited, &mut visited_len, stm_off, data.len())?;
                    let mut stm_section = Vec::new();
                    let _ = parse_xref_stream(data, stm_off, &mut stm_section)?;
                    sections_parsed += 1;
                    // ISO 32000-1 §7.5.8.4: hybrid files list compressed objects as free in the
                    // legacy table; the companion `/XRefStm` entry is authoritative for them.
                    if stm_section.len() > entries.len() {
                        entries.resize(stm_section.len(), ObjEntry::UNSET);
                    }
                    for (dst, &src) in entries.iter_mut().zip(&stm_section) {
                        if !src.is_unset() && !dst.is_in_use() {
                            *dst = src;
                        }
                    }
                }
                t
            } else {
                // Parse older revisions into a private section so hybrid `/XRefStm` entries can
                // replace same-revision `f` placeholders without overriding newer revisions.
                let mut section = Vec::new();
                let t = parse_xref_table(data, offset, &mut section)?;
                sections_parsed += 1;

                if let Some(stm_off) = t.xref_stm {
                    record_visited(&mut visited, &mut visited_len, stm_off, data.len())?;
                    let mut stm_section = Vec::new();
                    let _ = parse_xref_stream(data, stm_off, &mut stm_section)?;
                    sections_parsed += 1;
                    if stm_section.len() > section.len() {
                        section.resize(stm_section.len(), ObjEntry::UNSET);
                    }
                    for (dst, &src) in section.iter_mut().zip(&stm_section) {
                        if !src.is_unset() && !dst.is_in_use() {
                            *dst = src;
                        }
                    }
                }
                merge_older_section(&mut entries, &section);
                t
            }
        } else {
            let t = parse_xref_stream(data, offset, &mut entries)?;
            sections_parsed += 1;
            t
        };

        if primary_trailer.is_none() {
            primary_trailer = Some(trailer);
        }
        current_offset = trailer.prev;
    }

    Ok(XRefTable {
        version,
        entries,
        trailer: primary_trailer.ok_or(PdfError::InvalidTrailer)?,
        sections_parsed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::ObjKind;

    fn adler32_test(data: &[u8]) -> u32 {
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn stored_zlib(data: &[u8]) -> Vec<u8> {
        assert!(data.len() <= 65535);
        let len = data.len() as u16;
        let nlen = !len;
        let mut out = vec![0x78, 0x01, 0x01]; // CMF/FLG, BFINAL=1 BTYPE=0
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&adler32_test(data).to_be_bytes());
        out
    }

    fn push_xref_entry(buf: &mut Vec<u8>, offset: u64, generation: u16, status: char) {
        use std::io::Write;
        writeln!(buf, "{offset:010} {generation:05} {status} ").unwrap();
    }

    #[test]
    fn test_obj_entry_bit_packing() {
        assert_eq!(core::mem::size_of::<ObjEntry>(), 8);

        let unset = ObjEntry::UNSET;
        assert!(unset.is_unset());
        assert!(unset.is_free());
        assert_eq!(unset.kind(), ObjKind::Free);
        assert_eq!(unset.offset(), None);

        let max_entry = ObjEntry::in_use(ObjEntry::MAX_OFFSET, u16::MAX).unwrap();
        assert!(!max_entry.is_unset());
        assert!(max_entry.is_in_use());
        assert_eq!(max_entry.kind(), ObjKind::InUse);
        assert_eq!(max_entry.offset(), Some(ObjEntry::MAX_OFFSET));
        assert_eq!(max_entry.generation(), u16::MAX);
        assert_eq!(max_entry.compressed_location(), None);

        assert_eq!(
            ObjEntry::in_use(ObjEntry::MAX_OFFSET + 1, 0),
            Err(PdfError::InvalidXrefOffset)
        );

        let comp = ObjEntry::compressed(0x1234_5678, 42);
        assert!(comp.is_compressed());
        assert_eq!(comp.kind(), ObjKind::Compressed);
        assert_eq!(comp.compressed_location(), Some((0x1234_5678, 42)));
        assert_eq!(comp.generation(), 0);
        assert_eq!(comp.raw_gen_or_index(), 42);

        let free = ObjEntry::free(0, 65535);
        assert!(!free.is_unset());
        assert!(free.is_free());
        assert_eq!(free.kind(), ObjKind::Free);
        assert_eq!(free.generation(), 65535);
    }

    #[test]
    fn test_traditional_xref_multi_subsection_and_trailing_garbage() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let off1 = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog >>\nendobj\n");
        let off5 = pdf.len() as u64;
        pdf.extend_from_slice(b"5 2 obj\n<< /Count 0 >>\nendobj\n");

        let xref_off = pdf.len();
        pdf.extend_from_slice(b"xref\n0 2\n");
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        push_xref_entry(&mut pdf, off1, 0, 'n');
        pdf.extend_from_slice(b"5 1\n");
        push_xref_entry(&mut pdf, off5, 2, 'n');

        let trailer = format!(
            "trailer\n<< /Size 6 /Root 1 0 R /ID [<AABB> <CCDD>] >>\nstartxref\n{xref_off}\n%%EOF\ntrailing startxref 999999"
        );
        pdf.extend_from_slice(trailer.as_bytes());

        let table = parse_xref(&pdf).unwrap();
        assert_eq!(table.version, (1, 7));
        assert_eq!(table.sections_parsed, 1);
        assert_eq!(table.len(), 6);
        assert_eq!(table.in_use_count(), 2);
        assert_eq!(
            table.trailer.root,
            Some(ObjRef {
                num: 1,
                generation: 0
            })
        );
        assert!(table.trailer.id.is_some());
        let id = table.trailer.id.unwrap();
        assert_eq!(id[0].as_bytes(&pdf), Some(b"<AABB>".as_slice()));
        assert_eq!(id[1].as_bytes(&pdf), Some(b"<CCDD>".as_slice()));
        assert_eq!(table.get(1).unwrap().offset(), Some(off1));
        assert_eq!(table.get(5).unwrap().offset(), Some(off5));
        assert_eq!(table.get(5).unwrap().generation(), 2);
        assert!(table.get(3).unwrap().is_unset());
    }

    #[test]
    fn test_incremental_prev_update_and_deletion() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        let off1_old = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<<>>\nendobj\n");
        let off2_old = pdf.len() as u64;
        pdf.extend_from_slice(b"2 0 obj\n<<>>\nendobj\n");

        let xref1 = pdf.len();
        pdf.extend_from_slice(b"xref\n0 3\n");
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        push_xref_entry(&mut pdf, off1_old, 0, 'n');
        push_xref_entry(&mut pdf, off2_old, 0, 'n');
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref1}\n%%EOF\n").as_bytes(),
        );

        // Incremental update: object 1 moved, object 2 deleted (`f`)!
        let off1_new = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<< /Updated true >>\nendobj\n");
        let xref2 = pdf.len();
        pdf.extend_from_slice(b"xref\n1 2\n");
        push_xref_entry(&mut pdf, off1_new, 0, 'n');
        push_xref_entry(&mut pdf, 0, 1, 'f');
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size 3 /Root 1 0 R /Prev {xref1} >>\nstartxref\n{xref2}\n%%EOF\n"
            )
            .as_bytes(),
        );

        let table = parse_xref(&pdf).unwrap();
        assert_eq!(table.sections_parsed, 2);
        assert_eq!(table.get(1).unwrap().offset(), Some(off1_new));
        assert!(table.get(2).unwrap().is_free());
        assert!(!table.get(2).unwrap().is_unset());
        assert_eq!(table.get(2).unwrap().generation(), 1);
    }

    #[test]
    fn test_prev_cycle_detected() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        let xref1 = pdf.len();
        pdf.extend_from_slice(b"xref\n0 1\n");
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 1 /Prev {xref1} >>\nstartxref\n{xref1}\n%%EOF\n").as_bytes(),
        );

        assert_eq!(parse_xref(&pdf).unwrap_err(), PdfError::XrefCycleDetected);
    }

    #[test]
    fn test_uncompressed_xref_stream_custom_index_and_w0() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");

        // Test /W [1 2 1] with custom /Index [0 2 5 2]
        // Entries:
        // obj 0: type 0, next=0, gen=255
        // obj 1: type 1, offset=15, gen=0
        // obj 5: type 2, obj_stm=10, idx=3
        // obj 6: type 9 (unknown -> free), 0, 0
        let stream_data = vec![
            0, 0, 0, 255, // obj 0
            1, 0, 15, 0, // obj 1
            2, 0, 10, 3, // obj 5
            9, 0, 0, 0, // obj 6
        ];

        let xref_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "7 0 obj\n<< /Type /XRef /Size 7 /W [1 2 1] /Index [0 2 5 2] /Root 1 0 R /Length {} >>\nstream\n",
                stream_data.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&stream_data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(format!("startxref\n{xref_off}\n%%EOF\n").as_bytes());

        let table = parse_xref(&pdf).unwrap();
        assert_eq!(table.version, (1, 5));
        assert!(table.get(0).unwrap().is_free());
        assert_eq!(table.get(1).unwrap().offset(), Some(15));
        assert_eq!(table.get(5).unwrap().compressed_location(), Some((10, 3)));
        assert!(table.get(6).unwrap().is_free());

        // Also test w1 == 0 (defaults field1 to 1 = InUse)
        let mut pdf2 = Vec::new();
        pdf2.extend_from_slice(b"%PDF-1.5\n");
        let stream2 = vec![0u8, 20]; // 1 byte offset = 20
        let xref_off2 = pdf2.len();
        pdf2.extend_from_slice(
            format!(
                "1 0 obj\n<< /Type /XRef /Size 1 /W [0 2 0] /Length {} >>\nstream\r\n",
                stream2.len()
            )
            .as_bytes(),
        );
        pdf2.extend_from_slice(&stream2);
        pdf2.extend_from_slice(b"\nendstream\nendobj\n");
        pdf2.extend_from_slice(format!("startxref\n{xref_off2}\n%%EOF\n").as_bytes());

        let table2 = parse_xref(&pdf2).unwrap();
        assert_eq!(table2.get(0).unwrap().offset(), Some(20));
    }

    #[test]
    fn test_compressed_xref_stream_flate_and_png_up_predictor() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.6\n");

        // /W [1 2 1], row_bytes = 4
        let raw_rows: [[u8; 4]; 3] = [
            [0, 0, 0, 255], // obj 0: free
            [1, 0, 9, 0],   // obj 1: in-use offset 9
            [2, 0, 1, 0],   // obj 2: compressed in obj_stm 1 idx 0
        ];
        // PNG Up (filter byte 2 on every row)
        let mut predicted = Vec::new();
        for r in 0..3 {
            predicted.push(2u8); // PNG Up filter
            for i in 0..4 {
                let up = if r > 0 { raw_rows[r - 1][i] } else { 0 };
                predicted.push(raw_rows[r][i].wrapping_sub(up));
            }
        }
        let compressed = stored_zlib(&predicted);

        let xref_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "3 0 obj\n<< /Type /XRef /Size 3 /W [1 2 1] /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 4 >> /Length {} >>\nstream\n",
                compressed.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(format!("startxref\n{xref_off}\n%%EOF\n").as_bytes());

        let table = parse_xref(&pdf).unwrap();
        assert!(table.get(0).unwrap().is_free());
        assert_eq!(table.get(1).unwrap().offset(), Some(9));
        assert_eq!(table.get(2).unwrap().compressed_location(), Some((1, 0)));
    }

    #[test]
    fn test_hybrid_xref_stm() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");
        let off1 = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /ObjStm >>\nendobj\n");

        // Hybrid XRef stream at current revision defining object 2 as compressed inside obj 1
        let stm_data = vec![2, 0, 1, 0];
        let stm_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "3 0 obj\n<< /Type /XRef /Size 4 /W [1 2 1] /Index [2 1] /Length {} >>\nstream\n",
                stm_data.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&stm_data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        // Traditional xref defining obj 0 and obj 1, plus /XRefStm pointing to stm_off
        let xref_off = pdf.len();
        pdf.extend_from_slice(b"xref\n0 2\n");
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        push_xref_entry(&mut pdf, off1, 0, 'n');
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size 4 /Root 2 0 R /XRefStm {stm_off} >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );

        let table = parse_xref(&pdf).unwrap();
        assert_eq!(table.sections_parsed, 2);
        assert_eq!(table.get(1).unwrap().offset(), Some(off1));
        assert_eq!(table.get(2).unwrap().compressed_location(), Some((1, 0)));
    }

    #[test]
    fn test_hybrid_xref_stm_overrides_free_placeholders() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");
        let off1 = pdf.len() as u64;
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /ObjStm >>\nendobj\n");

        let stm_data = vec![2, 0, 1, 0];
        let stm_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "3 0 obj\n<< /Type /XRef /Size 4 /W [1 2 1] /Index [2 1] /Length {} >>\nstream\n",
                stm_data.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&stm_data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        // Legacy table marks compressed object 2 as a free placeholder (common in hybrid files).
        let xref_off = pdf.len();
        pdf.extend_from_slice(b"xref\n0 3\n");
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        push_xref_entry(&mut pdf, off1, 0, 'n');
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size 4 /Root 2 0 R /XRefStm {stm_off} >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );

        let table = parse_xref(&pdf).unwrap();
        assert_eq!(table.get(1).unwrap().offset(), Some(off1));
        assert_eq!(table.get(2).unwrap().compressed_location(), Some((1, 0)));
        assert!(table.get(0).unwrap().is_free());
    }

    #[test]
    fn test_strict_stream_eol_rule() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");
        let xref_off = pdf.len();
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /XRef /Size 1 /W [1 2 1] /Length 4 >>\nstream foo\n\x00\x00\x00\x00\nendstream\nendobj\n",
        );
        pdf.extend_from_slice(format!("startxref\n{xref_off}\n%%EOF\n").as_bytes());

        assert_eq!(parse_xref(&pdf).unwrap_err(), PdfError::InvalidXrefStream);
    }
}
