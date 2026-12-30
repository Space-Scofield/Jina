use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zpdf::arena::PageArena;
use zpdf::inflate::{
    CcittParams, FilterDecodeParms, PredictorParams, StreamFilter, decode_ascii_hex,
    decode_ascii85, decode_ccitt_fax, decode_filter_chain, decode_run_length, decompress_zlib_bmi2,
    decompress_zlib_scalar,
};
use zpdf::mmap::MmapFile;
use zpdf::pdf::XRefTable;
use zpdf::pdf::object::{PdfDoc, PdfObj};
use zpdf::simd_lexer::{SimdLexer, Token};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII temporary PDF file deleted automatically on drop.
struct TempPdf {
    path: PathBuf,
}

impl TempPdf {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_step2_{name}_{pid}_{seq}.pdf"));
        std::fs::write(&path, bytes).expect("write temp PDF");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempPdf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn push_xref_entry(buf: &mut Vec<u8>, offset: u64, generation: u16, status: char) {
    writeln!(buf, "{offset:010} {generation:05} {status} ").expect("write xref entry");
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn encode_zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    if data.is_empty() {
        out.push(0x01);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let total = data.chunks(65_535).len();
        for (idx, chunk) in data.chunks(65_535).enumerate() {
            let is_last = idx + 1 == total;
            out.push(u8::from(is_last));
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

struct LsbBitWriter {
    bytes: Vec<u8>,
    cur: u64,
    bits: u8,
}

impl LsbBitWriter {
    fn new(cap: usize) -> Self {
        let mut bytes = Vec::with_capacity(cap);
        bytes.extend_from_slice(&[0x78, 0x9C]);
        Self {
            bytes,
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u32, n: u8) {
        self.cur |= u64::from(val) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push(self.cur as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
    }

    fn push_huff(&mut self, code: u16, len: u8) {
        let rev = code.reverse_bits() >> (16 - len);
        self.push_bits(u32::from(rev), len);
    }

    fn push_literal(&mut self, b: u8) {
        if b < 144 {
            self.push_huff(0x30 + u16::from(b), 8);
        } else {
            self.push_huff(0x190 + u16::from(b - 144), 9);
        }
    }

    fn push_match(&mut self, len: usize, dist: usize) {
        const LEN_BASES: [u16; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASES: [u16; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u8; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];

        let li = if len == 258 {
            28
        } else {
            LEN_BASES.partition_point(|&b| b <= len as u16) - 1
        };
        let lsym = 257 + li;
        if lsym <= 279 {
            self.push_huff((lsym - 256) as u16, 7);
        } else {
            self.push_huff((0xC0 + (lsym - 280)) as u16, 8);
        }
        if LEN_EXTRA[li] > 0 {
            self.push_bits((len as u32) - u32::from(LEN_BASES[li]), LEN_EXTRA[li]);
        }

        let di = DIST_BASES.partition_point(|&b| b <= dist as u16) - 1;
        self.push_huff(di as u16, 5);
        if DIST_EXTRA[di] > 0 {
            self.push_bits((dist as u32) - u32::from(DIST_BASES[di]), DIST_EXTRA[di]);
        }
    }

    fn finish(mut self, raw: &[u8]) -> Vec<u8> {
        self.push_huff(0, 7);
        if self.bits > 0 {
            self.bytes.push(self.cur as u8);
        }
        self.bytes.extend_from_slice(&adler32(raw).to_be_bytes());
        self.bytes
    }
}

fn encode_zlib_fixed_lz77(data: &[u8]) -> Vec<u8> {
    let mut bw = LsbBitWriter::new(data.len() + 32);
    bw.push_bits(0b011, 3); // BFINAL=1, BTYPE=01 (fixed Huffman)

    let mut head = [u32::MAX; 4096];
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 4 <= data.len() {
            let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            let h = ((v.wrapping_mul(0x1E35_A7BD)) >> 20) as usize & 4095;
            let prev = head[h];
            head[h] = pos as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = pos - p;
                if dist > 0 && dist <= 32_768 && data[p..p + 3] == data[pos..pos + 3] {
                    let max_len = 258.min(data.len() - pos);
                    let mut len = 3usize;
                    while len < max_len && data[p + len] == data[pos + len] {
                        len += 1;
                    }
                    bw.push_match(len, dist);
                    pos += len;
                    continue;
                }
            }
        }
        bw.push_literal(data[pos]);
        pos += 1;
    }

    bw.finish(data)
}

fn encode_ascii85(raw: &[u8]) -> Vec<u8> {
    let mut a85 = Vec::with_capacity((raw.len() * 5) / 4 + 8);
    for chunk in raw.chunks(4) {
        if chunk.len() == 4 {
            let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if v == 0 {
                a85.push(b'z');
            } else {
                let mut x = v;
                let mut digs = [0u8; 5];
                for d in digs.iter_mut().rev() {
                    *d = (x % 85) as u8 + b'!';
                    x /= 85;
                }
                a85.extend_from_slice(&digs);
            }
        } else {
            let mut padded = [0u8; 4];
            padded[..chunk.len()].copy_from_slice(chunk);
            let mut x = u32::from_be_bytes(padded);
            let mut digs = [0u8; 5];
            for d in digs.iter_mut().rev() {
                *d = (x % 85) as u8 + b'!';
                x /= 85;
            }
            a85.extend_from_slice(&digs[..chunk.len() + 1]);
        }
    }
    a85.extend_from_slice(b"~>");
    a85
}

fn encode_png_up(raw: &[u8], cols: usize) -> Vec<u8> {
    assert!(cols > 0 && raw.len().is_multiple_of(cols));
    let mut out = Vec::with_capacity(raw.len() + raw.len() / cols);
    let mut prev = vec![0u8; cols];
    for row in raw.chunks_exact(cols) {
        out.push(2);
        for (cur, &up) in row.iter().zip(prev.iter()) {
            out.push(cur.wrapping_sub(up));
        }
        prev.copy_from_slice(row);
    }
    out
}

struct MsbBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl MsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u32, len: u8) {
        for i in (0..len).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn push_eol(&mut self) {
        self.push_bits(0b0000_0000_0001, 12);
    }

    fn push_white_term(&mut self, run: usize) {
        const WHITE_TERM: [(u16, u8); 10] = [
            (0x35, 8), // 0
            (0x07, 6), // 1
            (0x07, 4), // 2
            (0x08, 4), // 3
            (0x0B, 4), // 4
            (0x0C, 4), // 5
            (0x0E, 4), // 6
            (0x0F, 4), // 7
            (0x13, 5), // 8
            (0x14, 5), // 9
        ];
        let (code, len) = WHITE_TERM[run];
        self.push_bits(u32::from(code), len);
    }

    fn push_black_term(&mut self, run: usize) {
        const BLACK_TERM: [(u16, u8); 10] = [
            (0x37, 10), // 0
            (0x02, 3),  // 1
            (0x03, 2),  // 2
            (0x02, 2),  // 3
            (0x03, 3),  // 4
            (0x03, 4),  // 5
            (0x02, 4),  // 6
            (0x03, 5),  // 7
            (0x05, 6),  // 8
            (0x04, 6),  // 9
        ];
        let (code, len) = BLACK_TERM[run];
        self.push_bits(u32::from(code), len);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

#[test]
fn full_pdf17_catalog_pages_and_chained_stream_from_disk() {
    let content_stream = b"q\n1 0 0 1 72.5 720.25 cm\nBT /F1 12 Tf (Hello Step 2 PDF!) Tj ET\nQ\nq\n1 0 0 1 72.5 700.25 cm\nBT /F1 12 Tf (Hello Step 2 PDF!) Tj ET\nQ\n";
    let deflated = encode_zlib_fixed_lz77(content_stream);
    let encoded_stream = encode_ascii85(&deflated);

    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let mut offsets = [0u64; 8];
    offsets[1] = pdf.len() as u64;
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets[2] = pdf.len() as u64;
    pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Pages /Count 3 /Kids [3 0 R 4 0 R 5 0 R] >>\nendobj\n",
    );

    offsets[3] = pdf.len() as u64;
    pdf.extend_from_slice(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>\nendobj\n");

    offsets[4] = pdf.len() as u64;
    pdf.extend_from_slice(b"4 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");

    offsets[5] = pdf.len() as u64;
    pdf.extend_from_slice(b"5 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");

    offsets[6] = pdf.len() as u64;
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Length 7 0 R /Filter [/ASCII85Decode /FlateDecode] >>\nstream\n",
    );
    pdf.extend_from_slice(&encoded_stream);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    offsets[7] = pdf.len() as u64;
    writeln!(pdf, "7 0 obj\n{}\nendobj", encoded_stream.len()).expect("write indirect length");

    let xref_off = pdf.len();
    pdf.extend_from_slice(b"xref\n0 8\n");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    for &off in &offsets[1..8] {
        push_xref_entry(&mut pdf, off, 0, 'n');
    }
    writeln!(
        pdf,
        "trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF"
    )
    .expect("write trailer");

    let tmp = TempPdf::new("pdf17_chained", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let xref = XRefTable::parse_mmap(&mapped).expect("parse xref");
    assert_eq!(xref.version, (1, 7));

    let arena = PageArena::new(1024 * 1024).expect("arena");
    let doc = PdfDoc::new(mapped.as_bytes(), &xref);
    assert_eq!(doc.page_count(&arena).expect("page_count"), 3);

    let catalog = doc.catalog(&arena).expect("catalog");
    let pages_ref = catalog
        .obj
        .dict_get(catalog.backing, b"Pages")
        .and_then(PdfObj::as_ref)
        .expect("/Pages ref");
    let pages = doc.resolve_ref(pages_ref, &arena).expect("pages");
    let kids = pages
        .obj
        .dict_get(pages.backing, b"Kids")
        .and_then(PdfObj::as_array)
        .expect("/Kids array");
    assert_eq!(kids.len(), 3);

    let page1_ref = kids[0].as_ref().expect("page1 ref");
    let page1 = doc.resolve_ref(page1_ref, &arena).expect("page1");
    let contents_ref = page1
        .obj
        .dict_get(page1.backing, b"Contents")
        .and_then(PdfObj::as_ref)
        .expect("/Contents ref");
    let contents = doc.resolve_ref(contents_ref, &arena).expect("contents");
    let stream = contents.obj.as_stream().expect("contents stream");

    let decoded = doc
        .decode_stream(stream, contents.backing, &arena, 65_536)
        .expect("decode chained stream");
    assert_eq!(decoded.as_slice(), content_stream);
}

#[test]
fn pdf15_compressed_xref_and_objstm_from_disk() {
    let obj1 = b"<< /Type /Catalog /Pages 2 0 R /Extra 3 0 R >>";
    let obj2 = b"<< /Type /Pages /Count 2 /Kids [5 0 R 6 0 R] >>";
    let obj3 = b"<< /Title (Nested ObjStm Title) /Meta << /Author <7A706466> /Tags [(fast) (zero-bloat) [1 2 3]] >> >>";

    let mut body = Vec::new();
    let rel1 = body.len();
    body.extend_from_slice(obj1);
    body.push(b'\n');
    let rel2 = body.len();
    body.extend_from_slice(obj2);
    body.push(b'\n');
    let rel3 = body.len();
    body.extend_from_slice(obj3);
    body.push(b'\n');

    let header = format!("1 {rel1} 2 {rel2} 3 {rel3}\n");
    let first = header.len();
    let mut objstm_raw = Vec::with_capacity(first + body.len());
    objstm_raw.extend_from_slice(header.as_bytes());
    objstm_raw.extend_from_slice(&body);
    let objstm_compressed = encode_zlib_fixed_lz77(&objstm_raw);

    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");

    let off4 = pdf.len();
    write!(
        pdf,
        "4 0 obj\n<< /Type /ObjStm /N 3 /First {first} /Filter /FlateDecode /Length {} >>\nstream\n",
        objstm_compressed.len()
    )
    .expect("write objstm header");
    pdf.extend_from_slice(&objstm_compressed);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off5 = pdf.len();
    pdf.extend_from_slice(b"5 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");

    let off6 = pdf.len();
    pdf.extend_from_slice(b"6 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");

    let xref_off = pdf.len();
    let mut raw_xref = Vec::with_capacity(8 * 4);
    let push_w121 = |dst: &mut Vec<u8>, kind: u8, f2: u16, f3: u8| {
        dst.push(kind);
        dst.extend_from_slice(&f2.to_be_bytes());
        dst.push(f3);
    };
    push_w121(&mut raw_xref, 0, 0, 255); // obj 0: free
    push_w121(&mut raw_xref, 2, 4, 0); // obj 1: compressed in objstm 4 idx 0
    push_w121(&mut raw_xref, 2, 4, 1); // obj 2: compressed in objstm 4 idx 1
    push_w121(&mut raw_xref, 2, 4, 2); // obj 3: compressed in objstm 4 idx 2
    push_w121(&mut raw_xref, 1, u16::try_from(off4).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off5).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off6).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(xref_off).unwrap(), 0);

    let xref_compressed = encode_zlib_stored(&raw_xref);
    write!(
        pdf,
        "7 0 obj\n<< /Type /XRef /Size 8 /W [1 2 1] /Root 1 0 R /Filter /FlateDecode /Length {} >>\nstream\n",
        xref_compressed.len()
    )
    .expect("write xref stream header");
    pdf.extend_from_slice(&xref_compressed);
    writeln!(pdf, "\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF")
        .expect("write xref stream footer");

    let tmp = TempPdf::new("pdf15_objstm", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let xref = XRefTable::parse_mmap(&mapped).expect("parse compressed xref");
    assert_eq!(xref.version, (1, 5));
    assert_eq!(xref.compressed_count(), 3);

    let mut arena = PageArena::new(256 * 1024).expect("arena");
    let doc = PdfDoc::new(mapped.as_bytes(), &xref);

    for _ in 0..200 {
        assert_eq!(doc.page_count(&arena).expect("page_count"), 2);

        let r1 = doc.resolve_object_num(1, &arena).expect("resolve obj 1");
        assert_eq!(
            r1.obj
                .dict_get(r1.backing, b"Type")
                .and_then(|v| v.as_name(r1.backing)),
            Some(b"Catalog".as_slice())
        );

        let r2 = doc.resolve_object_num(2, &arena).expect("resolve obj 2");
        assert_eq!(
            r2.obj
                .dict_get(r2.backing, b"Count")
                .and_then(PdfObj::as_int),
            Some(2)
        );

        let r3 = doc.resolve_object_num(3, &arena).expect("resolve obj 3");
        let PdfObj::LitString(title_span) =
            r3.obj.dict_get(r3.backing, b"Title").expect("/Title entry")
        else {
            panic!("expected LitString for /Title");
        };
        assert_eq!(
            title_span.as_bytes(r3.backing),
            Some(b"Nested ObjStm Title".as_slice())
        );

        let meta = r3.obj.dict_get(r3.backing, b"Meta").expect("/Meta dict");
        let PdfObj::HexString(author_span) = meta.dict_get(r3.backing, b"Author").expect("/Author")
        else {
            panic!("expected HexString for /Author");
        };
        assert_eq!(
            author_span.as_bytes(r3.backing),
            Some(b"7A706466".as_slice())
        );

        let tags = meta
            .dict_get(r3.backing, b"Tags")
            .and_then(PdfObj::as_array)
            .expect("/Tags array");
        assert_eq!(tags.len(), 3);
        let PdfObj::LitString(tag0) = tags[0] else {
            panic!("expected LitString tag0");
        };
        let PdfObj::LitString(tag1) = tags[1] else {
            panic!("expected LitString tag1");
        };
        assert_eq!(tag0.as_bytes(r3.backing), Some(b"fast".as_slice()));
        assert_eq!(tag1.as_bytes(r3.backing), Some(b"zero-bloat".as_slice()));
        let nested_nums = tags[2].as_array().expect("nested numbers array");
        assert_eq!(nested_nums[0].as_int(), Some(1));
        assert_eq!(nested_nums[1].as_int(), Some(2));
        assert_eq!(nested_nums[2].as_int(), Some(3));

        arena.reset();
        assert_eq!(arena.used(), 0);
    }
}

#[test]
fn simd_lexer_differential_over_mmap_file() {
    let rich_pdf = b"%PDF-1.7\n\
% comment with special chars () [] << >> /Name\n\
1 0 obj\n\
<< /Type /Catalog /Flag true /Disabled false /Empty null\n\
   /Count -42 /Scale +3.14159 /Tiny -.0025\n\
   /Title (Literal \\(escaped\\) and (nested (parens)) string)\n\
   /Hex <48656C6C6F205A504446>\n\
   /Array [1 2.5 [true false null /SubName (inner)] << /K 99 >>]\n\
>>\n\
endobj\n\
q 1 0 0 1 72.5 720.25 cm BT /F1 12 Tf (Hello) Tj ET Q\n";

    let tmp = TempPdf::new("lexer_diff", rich_pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let data = mapped.as_bytes();

    let mut simd = SimdLexer::new(data);
    let mut scalar = SimdLexer::new_scalar(data, 0);

    let mut seen_dict = false;
    let mut seen_array = false;
    let mut seen_name = false;
    let mut seen_lit = false;
    let mut seen_hex = false;
    let mut seen_int = false;
    let mut seen_real = false;
    let mut seen_bool = false;
    let mut seen_null = false;
    let mut seen_kw = false;

    loop {
        let t_simd = simd.next_token().expect("simd token");
        let t_scalar = scalar.next_token().expect("scalar token");
        assert_eq!(t_simd, t_scalar);

        let Some(tok) = t_simd else {
            break;
        };
        match tok {
            Token::DictStart | Token::DictEnd => seen_dict = true,
            Token::ArrayStart | Token::ArrayEnd => seen_array = true,
            Token::Name(_) => seen_name = true,
            Token::LitString(_) => seen_lit = true,
            Token::HexString(_) => seen_hex = true,
            Token::Int(_) => seen_int = true,
            Token::Real(_) => seen_real = true,
            Token::Bool(_) => seen_bool = true,
            Token::Null => seen_null = true,
            Token::Keyword(_) => seen_kw = true,
        }
    }

    assert!(
        seen_dict
            && seen_array
            && seen_name
            && seen_lit
            && seen_hex
            && seen_int
            && seen_real
            && seen_bool
            && seen_null
            && seen_kw
    );
}

#[test]
fn all_stream_filters_integration() {
    // 1. Zlib stored + fixed-Huffman LZ77 differential: BMI2 vs scalar
    let payload =
        b"BT /F1 12 Tf (Repeat payload! Repeat payload! Repeat payload!) Tj ET\n".repeat(16);
    let z_stored = encode_zlib_stored(&payload);
    let z_lz77 = encode_zlib_fixed_lz77(&payload);

    assert_eq!(
        decompress_zlib_bmi2(&z_stored, 4096).unwrap(),
        decompress_zlib_scalar(&z_stored, 4096).unwrap()
    );
    let dec_bmi2 = decompress_zlib_bmi2(&z_lz77, 4096).unwrap();
    let dec_scalar = decompress_zlib_scalar(&z_lz77, 4096).unwrap();
    assert_eq!(dec_bmi2, payload);
    assert_eq!(dec_scalar, payload);

    // 2. ASCIIHexDecode
    assert_eq!(
        decode_ascii_hex(b"7A 70 64 66 2D 73 74 65 70 32>", 64).unwrap(),
        b"zpdf-step2"
    );

    // 3. ASCII85Decode
    assert_eq!(decode_ascii85(b"z9jqo^~>", 64).unwrap(), b"\0\0\0\0Man ");

    // 4. RunLengthDecode
    let rle = [3, b'Z', b'P', b'D', b'F', 253, b'!', 128];
    assert_eq!(decode_run_length(&rle, 64).unwrap(), b"ZPDF!!!!");

    // 5. CCITT Fax Decode: Group 3 1D (k = 0) and Group 4 2D (k = -1)
    // Group 3 1D: 1 row of 8 columns = 3 white + 5 black -> 0b0001_1111 = 0x1F (black_is_1 = true)
    let mut g3 = MsbBitWriter::new();
    g3.push_eol();
    g3.push_white_term(3);
    g3.push_black_term(5);
    g3.push_eol();
    g3.push_eol();
    let g3_bytes = g3.finish();
    let g3_out = decode_ccitt_fax(
        &g3_bytes,
        CcittParams {
            k: 0,
            end_of_line: true,
            encoded_byte_align: false,
            columns: 8,
            rows: 0,
            end_of_block: true,
            black_is_1: true,
        },
        128,
    )
    .unwrap();
    assert_eq!(g3_out, vec![0x1F]);

    // Group 4 2D: 8 columns, 2 rows:
    // Row 0: Horizontal(2 white, 6 black) => 0b0011_1111 = 0x3F
    // Row 1: V(0) (a1 = b1 = 2 -> 2 white, 6 black) => 0x3F
    let mut g4 = MsbBitWriter::new();
    g4.push_bits(0b001, 3); // Horizontal
    g4.push_white_term(2);
    g4.push_black_term(6);
    g4.push_bits(0b1, 1); // V(0)
    g4.push_bits(0b1, 1); // V(0)
    g4.push_eol();
    g4.push_eol();
    let g4_bytes = g4.finish();
    let g4_out = decode_ccitt_fax(
        &g4_bytes,
        CcittParams {
            k: -1,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 8,
            rows: 0,
            end_of_block: true,
            black_is_1: true,
        },
        128,
    )
    .unwrap();
    assert_eq!(g4_out, vec![0x3F, 0x3F]);

    // 6. Filter chain: ASCII85 -> FlateDecode with PNG Up predictor (Predictor 12, Columns 4)
    let raw_rows: [u8; 12] = [10, 20, 30, 40, 15, 25, 35, 45, 20, 30, 40, 50];
    let predicted = encode_png_up(&raw_rows, 4);
    let deflated_pred = encode_zlib_fixed_lz77(&predicted);
    let a85_pred = encode_ascii85(&deflated_pred);

    let chain = [
        (StreamFilter::Ascii85Decode, FilterDecodeParms::None),
        (
            StreamFilter::FlateDecode,
            FilterDecodeParms::Predictor(PredictorParams {
                predictor: 12,
                columns: 4,
                colors: 1,
                bits_per_component: 8,
            }),
        ),
    ];
    let decoded_chain = decode_filter_chain(&chain, &a85_pred, 4096).unwrap();
    assert_eq!(decoded_chain, raw_rows);
}
