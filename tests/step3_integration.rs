use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zpdf::PdfError;
use zpdf::arena::PageArena;
use zpdf::display_list::{
    DisplayList, DrawKind, FillRule, ImageColorSpace, PaintMode, VERB_CLOSE, VERB_CUBIC, VERB_LINE,
    VERB_MOVE,
};
use zpdf::mmap::MmapFile;
use zpdf::pdf::content::{compile_page, compile_page_into};
use zpdf::pdf::object::PdfDoc;
use zpdf::pdf::{ObjRef, XRefTable};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII temporary PDF file deleted automatically on drop.
struct TempPdf {
    path: PathBuf,
}

impl TempPdf {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_step3_{name}_{pid}_{seq}.pdf"));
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

fn assert_f32_eq(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-4,
        "expected {expected}, got {actual}"
    );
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

fn make_raw_stream(dict_extra: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if dict_extra.is_empty() {
        write!(out, "<< /Length {} >>\nstream\n", data.len()).expect("write stream dict");
    } else {
        write!(out, "<< {dict_extra} /Length {} >>\nstream\n", data.len())
            .expect("write stream dict");
    }
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

fn make_flate_stream(dict_extra: &str, raw_data: &[u8]) -> Vec<u8> {
    let compressed = encode_zlib_stored(raw_data);
    let mut out = Vec::new();
    if dict_extra.is_empty() {
        write!(
            out,
            "<< /Filter /FlateDecode /Length {} >>\nstream\n",
            compressed.len()
        )
        .expect("write flate stream dict");
    } else {
        write!(
            out,
            "<< {dict_extra} /Filter /FlateDecode /Length {} >>\nstream\n",
            compressed.len()
        )
        .expect("write flate stream dict");
    }
    out.extend_from_slice(&compressed);
    out.extend_from_slice(b"\nendstream");
    out
}

fn push_xref_entry(buf: &mut Vec<u8>, offset: u64, generation: u16, status: char) {
    writeln!(buf, "{offset:010} {generation:05} {status} ").expect("write xref entry");
}

fn build_traditional_pdf(objects: &[(u32, u16, &[u8])], root_num: u32) -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let max_num = objects.iter().map(|&(n, _, _)| n).max().unwrap_or(0);
    let size = max_num + 1;
    let mut offsets = vec![None; size as usize];

    for &(num, gen_num, body) in objects {
        offsets[num as usize] = Some((pdf.len() as u64, gen_num));
        writeln!(pdf, "{num} {gen_num} obj").expect("write obj header");
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }

    let xref_off = pdf.len();
    writeln!(pdf, "xref\n0 {size}").expect("write xref header");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    for slot in offsets.iter().skip(1) {
        if let Some((off, gen_num)) = *slot {
            push_xref_entry(&mut pdf, off, gen_num, 'n');
        } else {
            push_xref_entry(&mut pdf, 0, 65535, 'f');
        }
    }
    writeln!(
        pdf,
        "trailer\n<< /Size {size} /Root {root_num} 0 R >>\nstartxref\n{xref_off}\n%%EOF"
    )
    .expect("write trailer");
    pdf
}

#[test]
fn full_pdf_page_compile_soa_from_disk() {
    let stream1 = b"0.1 0.2 0.3 rg 10 20 30 40 re f \
        0 0 1 RG 2 w 50 60 m 70 80 l 75 90 85 95 100 100 c S \
        BT /F1 12 Tf 1 0 0 1 72 700 Tm (Hi) Tj [(A) -200 (B)] TJ ET";
    let stream2 = b"q 100 0 0 50 10 20 cm /Im1 Do Q 1 1 m 20 20 l S";
    let img_bytes = b"\xAA\xBB\xCC\xDD\xEE\xFF";

    let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
    let pages =
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] /Resources 4 0 R >>";
    let page = b"<< /Type /Page /Parent 2 0 R /Contents [7 0 R 8 0 R] >>";
    let resources = b"<< /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >>";
    let font1 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let image_stm = make_raw_stream(
        "/Type /XObject /Subtype /Image /Width 64 /Height 32 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
        img_bytes,
    );
    let flate1 = make_flate_stream("", stream1);
    let flate2 = make_flate_stream("", stream2);

    let pdf = build_traditional_pdf(
        &[
            (1, 0, catalog),
            (2, 0, pages),
            (3, 0, page),
            (4, 0, resources),
            (5, 0, font1),
            (6, 0, &image_stm),
            (7, 0, &flate1),
            (8, 0, &flate2),
        ],
        1,
    );

    let tmp = TempPdf::new("full_page_soa", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let xref = XRefTable::parse_mmap(&mapped).expect("parse xref");
    let doc = PdfDoc::new(mapped.as_bytes(), &xref);
    let arena = PageArena::new(1024 * 1024).expect("allocate PageArena");

    let dl = compile_page(&doc, 0, &arena).expect("compile page 0");

    assert_eq!(dl.media_box, [0.0, 0.0, 612.0, 792.0]);
    assert_eq!(dl.crop_box, [0.0, 0.0, 612.0, 792.0]);
    assert_eq!(dl.rotation, 0);

    assert_eq!(dl.fonts.len(), 1);
    assert_eq!(dl.fonts[0].name_bytes(), b"F1");
    assert_eq!(
        dl.fonts[0].obj_ref,
        Some(ObjRef {
            num: 5,
            generation: 0
        })
    );

    assert_eq!(dl.paths.len(), 3);
    assert!((dl.paths.coords.as_ptr() as usize).is_multiple_of(32));

    let s0 = dl.paths.styles[0];
    assert_eq!(s0.paint_mode, PaintMode::Fill);
    assert_eq!(s0.fill_rule, FillRule::NonZero);
    assert_eq!(
        &dl.paths.verbs[s0.verb_start as usize..(s0.verb_start + s0.verb_count) as usize],
        &[VERB_MOVE, VERB_LINE, VERB_LINE, VERB_LINE, VERB_CLOSE]
    );

    let s1 = dl.paths.styles[1];
    assert_eq!(s1.paint_mode, PaintMode::Stroke);
    assert_eq!(
        &dl.paths.verbs[s1.verb_start as usize..(s1.verb_start + s1.verb_count) as usize],
        &[VERB_MOVE, VERB_LINE, VERB_CUBIC]
    );

    let s2 = dl.paths.styles[2];
    assert_eq!(s2.paint_mode, PaintMode::Stroke);
    assert_eq!(
        &dl.paths.verbs[s2.verb_start as usize..(s2.verb_start + s2.verb_count) as usize],
        &[VERB_MOVE, VERB_LINE]
    );

    assert_eq!(dl.glyphs.len(), 4);
    assert_eq!(
        &dl.glyphs.char_codes[..],
        &[
            u32::from(b'H'),
            u32::from(b'i'),
            u32::from(b'A'),
            u32::from(b'B')
        ]
    );
    assert_f32_eq(dl.glyphs.x[0], 72.0);
    assert_f32_eq(dl.glyphs.y[0], 700.0);
    assert_f32_eq(dl.glyphs.x[1], 80.664);
    assert_f32_eq(dl.glyphs.x[2], 83.328);
    assert_f32_eq(dl.glyphs.x[3], 93.732);

    assert_eq!(dl.images.len(), 1);
    assert_eq!(dl.images.dst_rects[0], [10.0, 20.0, 110.0, 70.0]);
    assert_eq!(dl.images.src_refs[0].obj_num, 6);
    assert_eq!(
        dl.images.src_refs[0].color_space,
        ImageColorSpace::DeviceRgb
    );
    assert_eq!(
        dl.images.src_refs[0].span.as_bytes(mapped.as_bytes()),
        Some(img_bytes.as_slice())
    );

    assert_eq!(dl.batches.len(), 4);
    assert_eq!(dl.batches[0].kind, DrawKind::Path);
    assert_eq!(dl.batches[0].start, 0);
    assert_eq!(dl.batches[0].count, 2);
    assert_eq!(dl.batches[1].kind, DrawKind::GlyphRun);
    assert_eq!(dl.batches[1].start, 0);
    assert_eq!(dl.batches[1].count, 4);
    assert_eq!(dl.batches[2].kind, DrawKind::Image);
    assert_eq!(dl.batches[2].start, 0);
    assert_eq!(dl.batches[2].count, 1);
    assert_eq!(dl.batches[3].kind, DrawKind::Path);
    assert_eq!(dl.batches[3].start, 2);
    assert_eq!(dl.batches[3].count, 1);

    // Verify `compile_page_into` reuses allocated capacity cleanly across calls.
    let mut reused = DisplayList::new();
    compile_page_into(&doc, 0, &arena, &mut reused).expect("first compile_page_into");
    let coords_ptr = reused.paths.coords.as_ptr();
    let coords_cap = reused.paths.coords.capacity();
    let glyphs_cap = reused.glyphs.x.capacity();
    let batches_cap = reused.batches.capacity();

    compile_page_into(&doc, 0, &arena, &mut reused).expect("second compile_page_into");
    assert_eq!(reused.paths.coords.as_ptr(), coords_ptr);
    assert_eq!(reused.paths.coords.capacity(), coords_cap);
    assert_eq!(reused.glyphs.x.capacity(), glyphs_cap);
    assert_eq!(reused.batches.capacity(), batches_cap);
    assert_eq!(reused.paths.len(), dl.paths.len());
    assert_eq!(reused.glyphs.len(), dl.glyphs.len());
    assert_eq!(reused.images.len(), dl.images.len());
    assert_eq!(reused.batches, dl.batches);
}

#[test]
fn form_xobject_and_compressed_objstm_page_from_disk() {
    let obj1_catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
    let obj2_pages = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
    let obj3_page =
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 5 0 R /Contents 6 0 R >>";

    let mut objstm_body = Vec::new();
    let rel1 = objstm_body.len();
    objstm_body.extend_from_slice(obj1_catalog);
    objstm_body.push(b'\n');
    let rel2 = objstm_body.len();
    objstm_body.extend_from_slice(obj2_pages);
    objstm_body.push(b'\n');
    let rel3 = objstm_body.len();
    objstm_body.extend_from_slice(obj3_page);
    objstm_body.push(b'\n');

    let objstm_header = format!("1 {rel1} 2 {rel2} 3 {rel3}\n");
    let first = objstm_header.len();
    let mut objstm_raw = Vec::with_capacity(first + objstm_body.len());
    objstm_raw.extend_from_slice(objstm_header.as_bytes());
    objstm_raw.extend_from_slice(&objstm_body);
    let objstm_compressed = encode_zlib_stored(&objstm_raw);

    let page_res = b"<< /XObject << /Fm1 7 0 R >> >>";
    let page_content = b"q 1 0 0 1 10 20 cm /Fm1 Do Q q 1 0 0 1 100 200 cm /Fm1 Do Q";
    let page_stm = make_flate_stream("", page_content);

    let form_content = b"0 0 5 5 re f BT /F2 8 Tf (Yo) Tj ET";
    let form_stm = make_flate_stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Matrix [2 0 0 2 0 0] /Resources 8 0 R",
        form_content,
    );
    let form_res = b"<< /Font << /F2 9 0 R >> >>";
    let font2 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>";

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

    let mut emit_obj = |num: u32, body: &[u8]| -> usize {
        let off = pdf.len();
        writeln!(pdf, "{num} 0 obj").expect("write obj header");
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
        off
    };

    let off5 = emit_obj(5, page_res);
    let off6 = emit_obj(6, &page_stm);
    let off7 = emit_obj(7, &form_stm);
    let off8 = emit_obj(8, form_res);
    let off9 = emit_obj(9, font2);

    let xref_off = pdf.len();
    let mut raw_xref = Vec::with_capacity(11 * 4);
    let push_w121 = |dst: &mut Vec<u8>, kind: u8, f2: u16, f3: u8| {
        dst.push(kind);
        dst.extend_from_slice(&f2.to_be_bytes());
        dst.push(f3);
    };
    push_w121(&mut raw_xref, 0, 0, 255); // obj 0: free
    push_w121(&mut raw_xref, 2, 4, 0); // obj 1: Catalog in ObjStm 4 idx 0
    push_w121(&mut raw_xref, 2, 4, 1); // obj 2: Pages in ObjStm 4 idx 1
    push_w121(&mut raw_xref, 2, 4, 2); // obj 3: Page in ObjStm 4 idx 2
    push_w121(&mut raw_xref, 1, u16::try_from(off4).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off5).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off6).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off7).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off8).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(off9).unwrap(), 0);
    push_w121(&mut raw_xref, 1, u16::try_from(xref_off).unwrap(), 0);

    let xref_compressed = encode_zlib_stored(&raw_xref);
    write!(
        pdf,
        "10 0 obj\n<< /Type /XRef /Size 11 /W [1 2 1] /Root 1 0 R /Filter /FlateDecode /Length {} >>\nstream\n",
        xref_compressed.len()
    )
    .expect("write xref stream header");
    pdf.extend_from_slice(&xref_compressed);
    writeln!(pdf, "\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF")
        .expect("write xref stream footer");

    let tmp = TempPdf::new("form_objstm", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let xref = XRefTable::parse_mmap(&mapped).expect("parse compressed xref");
    assert_eq!(xref.version, (1, 5));
    assert_eq!(xref.compressed_count(), 3);

    let doc = PdfDoc::new(mapped.as_bytes(), &xref);
    let mut arena = PageArena::new(256 * 1024).expect("allocate PageArena");
    let mut dl = compile_page(&doc, 0, &arena).expect("compile page 0");

    assert_eq!(dl.paths.len(), 2);
    assert_eq!(dl.glyphs.len(), 4);
    assert_eq!(dl.fonts.len(), 1);
    assert_eq!(dl.fonts[0].name_bytes(), b"F2");
    assert_eq!(
        dl.fonts[0].obj_ref,
        Some(ObjRef {
            num: 9,
            generation: 0
        })
    );

    // Form invocation 1: Matrix [2 0 0 2 0 0] + cm [1 0 0 1 10 20] -> [0..5, 0..5] becomes [10..20, 20..30]
    let p0 = dl.paths.styles[0];
    let c0 = &dl.paths.coords[p0.coord_start as usize..];
    assert_f32_eq(c0[0], 10.0);
    assert_f32_eq(c0[1], 20.0);
    assert_f32_eq(c0[2], 20.0);
    assert_f32_eq(c0[3], 20.0);
    assert_f32_eq(c0[4], 20.0);
    assert_f32_eq(c0[5], 30.0);
    assert_f32_eq(c0[6], 10.0);
    assert_f32_eq(c0[7], 30.0);

    // Form invocation 2: cm [1 0 0 1 100 200] -> [100..110, 200..210]
    let p1 = dl.paths.styles[1];
    let c1 = &dl.paths.coords[p1.coord_start as usize..];
    assert_f32_eq(c1[0], 100.0);
    assert_f32_eq(c1[1], 200.0);
    assert_f32_eq(c1[4], 110.0);
    assert_f32_eq(c1[5], 210.0);

    assert_eq!(
        &dl.glyphs.char_codes[..],
        &[
            u32::from(b'Y'),
            u32::from(b'o'),
            u32::from(b'Y'),
            u32::from(b'o')
        ]
    );
    assert_f32_eq(dl.glyphs.x[0], 10.0);
    assert_f32_eq(dl.glyphs.y[0], 20.0);
    assert_f32_eq(dl.glyphs.scale[0], 16.0);
    assert_f32_eq(dl.glyphs.x[1], 19.6);
    assert_f32_eq(dl.glyphs.y[1], 20.0);

    assert_f32_eq(dl.glyphs.x[2], 100.0);
    assert_f32_eq(dl.glyphs.y[2], 200.0);
    assert_f32_eq(dl.glyphs.scale[2], 16.0);
    assert_f32_eq(dl.glyphs.x[3], 109.6);
    assert_f32_eq(dl.glyphs.y[3], 200.0);

    // Verify PageArena::reset() + compile_page_into works across 50 iterations.
    for _ in 0..50 {
        arena.reset();
        assert_eq!(arena.used(), 0);
        compile_page_into(&doc, 0, &arena, &mut dl).expect("recompile after arena reset");
        assert_eq!(dl.paths.len(), 2);
        assert_eq!(dl.glyphs.len(), 4);
        assert!((dl.paths.coords.as_ptr() as usize).is_multiple_of(32));
        assert_f32_eq(dl.glyphs.x[2], 100.0);
        assert_f32_eq(dl.glyphs.y[2], 200.0);
    }
}

#[test]
fn page_tree_multi_level_and_errors_from_disk() {
    let catalog = b"<< /Type /Catalog /Pages 2 0 R >>";
    let root_pages = b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 3 /MediaBox [0 0 612 792] >>";
    let pages_a = b"<< /Type /Pages /Parent 2 0 R /Kids [5 0 R 6 0 R] /Count 2 >>";
    let pages_b =
        b"<< /Type /Pages /Parent 2 0 R /Kids [7 0 R] /Count 1 /MediaBox [0 0 595 842] >>";
    let page0 = b"<< /Type /Page /Parent 3 0 R /Contents 8 0 R >>";
    let page1 = b"<< /Type /Page /Parent 3 0 R /Rotate 90 /Contents 9 0 R >>";
    let page2 = b"<< /Type /Page /Parent 4 0 R /Contents 10 0 R >>";

    let stm0 = make_raw_stream("", b"0 0 10 10 re f");
    let stm1 = make_raw_stream("", b"0 0 10 10 re f 20 20 10 10 re f");
    let stm2 = make_raw_stream("", b"0 0 10 10 re f 20 20 10 10 re f 40 40 10 10 re f");

    let pdf = build_traditional_pdf(
        &[
            (1, 0, catalog),
            (2, 0, root_pages),
            (3, 0, pages_a),
            (4, 0, pages_b),
            (5, 0, page0),
            (6, 0, page1),
            (7, 0, page2),
            (8, 0, &stm0),
            (9, 0, &stm1),
            (10, 0, &stm2),
        ],
        1,
    );

    let tmp = TempPdf::new("page_tree_2level", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let xref = XRefTable::parse_mmap(&mapped).expect("parse xref");
    let doc = PdfDoc::new(mapped.as_bytes(), &xref);
    let arena = PageArena::new(256 * 1024).expect("allocate PageArena");

    assert_eq!(doc.page_count(&arena), Ok(3));

    let dl0 = compile_page(&doc, 0, &arena).expect("compile page 0");
    assert_eq!(dl0.rotation, 0);
    assert_eq!(dl0.media_box, [0.0, 0.0, 612.0, 792.0]);
    assert_eq!(dl0.paths.len(), 1);

    let dl1 = compile_page(&doc, 1, &arena).expect("compile page 1");
    assert_eq!(dl1.rotation, 90);
    assert_eq!(dl1.media_box, [0.0, 0.0, 612.0, 792.0]);
    assert_eq!(dl1.paths.len(), 2);

    let dl2 = compile_page(&doc, 2, &arena).expect("compile page 2");
    assert_eq!(dl2.rotation, 0);
    assert_eq!(dl2.media_box, [0.0, 0.0, 595.0, 842.0]);
    assert_eq!(dl2.paths.len(), 3);

    let err = compile_page(&doc, 3, &arena).unwrap_err();
    assert_eq!(err, PdfError::PageOutOfRange);
}
