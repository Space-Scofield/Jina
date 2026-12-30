use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(debug_assertions))]
use std::time::Instant;

use zpdf::arena::PageArena;
use zpdf::display_list::{COLOR_WHITE, rgba8};
use zpdf::font::{FontFace, FontRegistry, GlyphAtlas};
use zpdf::mmap::MmapFile;
use zpdf::pdf::XRefTable;
use zpdf::pdf::content::compile_page;
use zpdf::pdf::object::PdfDoc;
use zpdf::rasterizer::{
    TILE_PIXELS, TILE_SIZE, TileCache, TileKey, TileView, blend_coverage_src_over,
    blend_coverage_src_over_scalar, blend_rgba_src_over, blend_rgba_src_over_scalar, cmyk_to_srgb,
    cmyk_to_srgb_scalar, gray_to_srgb, gray_to_srgb_scalar, render_tile,
};
use zpdf::search::DocumentTextIndex;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII temporary PDF file deleted automatically on drop.
struct TempPdf {
    path: PathBuf,
}

impl TempPdf {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_step4_{name}_{pid}_{seq}.pdf"));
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

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_i16(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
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

fn build_pdf_from_objects(objects: &[&[u8]]) -> Vec<u8> {
    let mut pdf = Vec::with_capacity(4096);
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let mut offsets = Vec::with_capacity(objects.len());
    for (idx, body) in objects.iter().enumerate() {
        let obj_num = idx + 1;
        offsets.push(pdf.len());
        writeln!(pdf, "{obj_num} 0 obj").expect("write obj header");
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }

    let xref_off = pdf.len();
    let size = objects.len() + 1;
    writeln!(pdf, "xref").expect("write xref");
    writeln!(pdf, "0 {size}").expect("write xref range");
    writeln!(pdf, "0000000000 65535 f ").expect("write free entry");
    for off in offsets {
        writeln!(pdf, "{off:010} 00000 n ").expect("write xref entry");
    }
    write!(
        pdf,
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n"
    )
    .expect("write trailer");
    pdf
}

/// Builds a minimal valid TrueType font with simple triangle glyphs at GIDs 65 ('A') and 66 ('B')
/// and `cmap` Format 4 + `hmtx`.
fn build_synthetic_ttf_for_ascii() -> Vec<u8> {
    const NUM_GLYPHS: u16 = 67;

    let mut head = vec![0u8; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
    head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat = 0 (short)

    let mut maxp = vec![0u8; 6];
    maxp[4..6].copy_from_slice(&NUM_GLYPHS.to_be_bytes());

    let mut hhea = vec![0u8; 36];
    hhea[34..36].copy_from_slice(&NUM_GLYPHS.to_be_bytes());

    let mut hmtx = Vec::with_capacity(usize::from(NUM_GLYPHS) * 4);
    for gid in 0..NUM_GLYPHS {
        let adv = if gid == 65 {
            700
        } else if gid == 66 {
            750
        } else {
            500
        };
        let lsb = if gid == 65 || gid == 66 { 50 } else { 0 };
        push_u16(&mut hmtx, adv);
        push_i16(&mut hmtx, lsb);
    }

    // cmap format 4 mapping 'A' (65) -> 65 and 'B' (66) -> 66 (idDelta=0, idRangeOffset=0).
    let mut cmap = Vec::new();
    push_u16(&mut cmap, 0); // version
    push_u16(&mut cmap, 1); // numTables
    push_u16(&mut cmap, 3); // platformID (Windows)
    push_u16(&mut cmap, 1); // encodingID (Unicode BMP)
    push_u32(&mut cmap, 12); // subtable offset
    push_u16(&mut cmap, 4); // format
    push_u16(&mut cmap, 32); // length
    push_u16(&mut cmap, 0); // language
    push_u16(&mut cmap, 4); // segCountX2 = 2 * 2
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
    push_u16(&mut cmap, 0); // idRangeOffset[0]
    push_u16(&mut cmap, 0); // idRangeOffset[1]

    // Simple triangle glyph: (100,0) -> (700,0) -> (400,700)
    let mut g_tri = Vec::new();
    push_i16(&mut g_tri, 1); // numContours
    push_i16(&mut g_tri, 100);
    push_i16(&mut g_tri, 0);
    push_i16(&mut g_tri, 700);
    push_i16(&mut g_tri, 700);
    push_u16(&mut g_tri, 2); // endPts[0]
    push_u16(&mut g_tri, 0); // instructionLength
    g_tri.extend_from_slice(&[0x01, 0x01, 0x01]);
    push_i16(&mut g_tri, 100);
    push_i16(&mut g_tri, 600);
    push_i16(&mut g_tri, -300);
    push_i16(&mut g_tri, 0);
    push_i16(&mut g_tri, 0);
    push_i16(&mut g_tri, 700);
    if !g_tri.len().is_multiple_of(2) {
        g_tri.push(0);
    }

    // Second simple triangle glyph (wider/taller) for 'B'
    let mut g_tri_b = Vec::new();
    push_i16(&mut g_tri_b, 1); // numContours
    push_i16(&mut g_tri_b, 80);
    push_i16(&mut g_tri_b, 0);
    push_i16(&mut g_tri_b, 720);
    push_i16(&mut g_tri_b, 750);
    push_u16(&mut g_tri_b, 2);
    push_u16(&mut g_tri_b, 0);
    g_tri_b.extend_from_slice(&[0x01, 0x01, 0x01]);
    push_i16(&mut g_tri_b, 80);
    push_i16(&mut g_tri_b, 640);
    push_i16(&mut g_tri_b, -320);
    push_i16(&mut g_tri_b, 0);
    push_i16(&mut g_tri_b, 0);
    push_i16(&mut g_tri_b, 750);
    if !g_tri_b.len().is_multiple_of(2) {
        g_tri_b.push(0);
    }

    let mut glyf = Vec::new();
    glyf.extend_from_slice(&g_tri);
    let off_b = (glyf.len() / 2) as u16;
    glyf.extend_from_slice(&g_tri_b);
    let off_end = (glyf.len() / 2) as u16;

    let mut loca = Vec::with_capacity(usize::from(NUM_GLYPHS + 1) * 2);
    for gid in 0..=NUM_GLYPHS {
        let word_off = if gid <= 65 {
            0
        } else if gid == 66 {
            off_b
        } else {
            off_end
        };
        push_u16(&mut loca, word_off);
    }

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

/// Builds a minimal valid CFF v1 font with a curved glyph at CharString index 65 ('A').
fn build_synthetic_cff_for_ascii() -> Vec<u8> {
    let cs_empty = [14u8]; // endchar
    let mut cs_a = Vec::new();
    encode_cff_int(100, &mut cs_a);
    encode_cff_int(0, &mut cs_a);
    cs_a.push(21); // rmoveto
    encode_cff_int(600, &mut cs_a);
    encode_cff_int(0, &mut cs_a);
    cs_a.push(5); // rlineto
    for d in [0, 300, -150, 400, -300, 0] {
        encode_cff_int(d, &mut cs_a);
    }
    cs_a.push(8); // rrcurveto
    cs_a.push(14); // endchar

    let mut cs_items: Vec<&[u8]> = vec![&cs_empty; 66];
    cs_items[65] = &cs_a;
    let cs_index = build_cff_index(&cs_items);

    let mut priv_dict = Vec::new();
    encode_cff_int(650, &mut priv_dict);
    priv_dict.push(20); // defaultWidthX

    let name_idx = build_cff_index(&[b"TestType1C"]);
    let string_idx = build_cff_index(&[]);
    let gsubr_idx = build_cff_index(&[]);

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
fn embedded_truetype_and_tounicode_render_and_search_from_disk() {
    let ttf_bytes = build_synthetic_ttf_for_ascii();
    let to_unicode_src = b"\
/CIDInit /ProcSet findresource begin
begincmap
2 beginbfchar
<0041> <005A>
<0042> <0051>
endbfchar
endcmap
";
    // Page 0 mediaBox is [0 0 300 300] so y=200..250 -> tile_y=50..100, and y=150 -> tile_y=150.
    let content_src =
        b"1 0 0 rg 10 200 60 50 re f 0 0 0 rg BT /F1 32 Tf 1 0 0 1 20 150 Tm (AB) Tj ET";

    let obj1 = b"<< /Type /Catalog /Pages 2 0 R >>";
    let obj2 = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
    let obj3 = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>";
    let obj4 = make_raw_stream("", content_src);
    let obj5 = b"<< /Type /Font /Subtype /TrueType /BaseFont /TestTT /FontDescriptor 6 0 R /ToUnicode 8 0 R >>";
    let obj6 = b"<< /Type /FontDescriptor /FontName /TestTT /Flags 32 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>";
    let obj7 = make_flate_stream("", &ttf_bytes);
    let obj8 = make_raw_stream("", to_unicode_src);

    let pdf_bytes = build_pdf_from_objects(&[obj1, obj2, obj3, &obj4, obj5, obj6, &obj7, &obj8]);
    let tmp = TempPdf::new("tt_tounicode", &pdf_bytes);

    let mmap = MmapFile::open(tmp.path()).expect("open temp pdf");
    let xref = XRefTable::parse_mmap(&mmap).expect("parse xref");
    let arena = PageArena::new(1024 * 1024).expect("create arena");
    let doc = PdfDoc::new(mmap.as_bytes(), &xref);

    let dl = compile_page(&doc, 0, &arena).expect("compile page 0");
    assert_eq!(dl.glyphs.len(), 2);

    let mut registry = FontRegistry::new();
    registry
        .load_from_pdf(&doc, &dl.fonts, &arena)
        .expect("load fonts from pdf");
    let reg_font = registry.get(0).expect("registered font 0");
    assert!(
        matches!(reg_font.face, FontFace::TrueType(_)),
        "expected embedded TrueType face"
    );
    assert!(reg_font.to_unicode.is_some(), "expected parsed ToUnicode");

    let mut atlas = GlyphAtlas::new(512, 512);
    let mut cache = TileCache::new(4);
    let key00 = TileKey {
        page: 0,
        tile_x: 0,
        tile_y: 0,
        zoom_q: 100,
    };
    let view00 = TileView {
        page_height: dl.media_box[3] - dl.media_box[1],
        media_x0: dl.media_box[0],
        media_y0: dl.media_box[1],
        zoom: 1.0,
        tile_x: 0,
        tile_y: 0,
    };

    let tile_pixels: Vec<u32> = cache
        .get_or_render(key00, |dst| {
            let arr: &mut [u32; TILE_PIXELS] = dst.try_into().expect("256x256 tile slice");
            render_tile(&dl, view00, &registry, &mut atlas, &[], arr);
        })
        .to_vec();

    // Red rectangle [10..70] x [50..100] in tile (0, 0)
    assert_eq!(tile_pixels[75 * TILE_SIZE + 40], rgba8(255, 0, 0, 255));
    // Background outside shapes stays white
    assert_eq!(tile_pixels[10 * TILE_SIZE + 10], COLOR_WHITE);

    // Check glyph rasterization around baseline y=150, x=20..65
    let mut non_white_glyph_px = 0usize;
    let mut aa_glyph_px = 0usize;
    for y in 120..155 {
        for x in 20..65 {
            let px = tile_pixels[y * TILE_SIZE + x];
            if px != COLOR_WHITE {
                non_white_glyph_px += 1;
                if px != rgba8(0, 0, 0, 255) {
                    aa_glyph_px += 1;
                }
            }
        }
    }
    assert!(non_white_glyph_px > 20, "expected rendered glyph pixels");
    assert!(aa_glyph_px > 0, "expected anti-aliased glyph edge pixels");

    // Extract text via ToUnicode into DocumentTextIndex and search "ZQ"
    let mut index = DocumentTextIndex::new();
    index.push_page_from_display_list(&dl, |font_id, glyph_id, out| {
        if let Some(rf) = registry.get(font_id)
            && let Some(tu) = &rf.to_unicode
        {
            tu.push_mapped(glyph_id, out);
        }
    });
    assert_eq!(index.text_bytes(), b"ZQ");

    let matches = index.search("ZQ");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].page, 0);
    assert_eq!(matches[0].len, 2);
    assert!(matches[0].bbox[2] > matches[0].bbox[0]);
    assert!(matches[0].bbox[3] > matches[0].bbox[1]);
}

#[test]
fn embedded_cff_paths_and_lru_tile_cache_from_disk() {
    let cff_bytes = build_synthetic_cff_for_ascii();
    // MediaBox [0 0 600 600]:
    // - Concentric squares at x=240..280, y=480..520 (EvenOdd hole f*) span tiles (0,0) and (1,0)
    //   with tile_y = 80..120 (since 600 - 520 = 80, 600 - 480 = 120).
    // - CFF text at (40, 200) -> tile_y = 400 (inside tile (0, 1), local y = 144).
    let content_src = b"0.1 0.2 0.8 rg 240 480 40 40 re 250 490 20 20 re f* \
                        0 0 0 rg BT /F1 32 Tf 1 0 0 1 40 200 Tm (A) Tj ET";

    let obj1 = b"<< /Type /Catalog /Pages 2 0 R >>";
    let obj2 = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
    let obj3 = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 600] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>";
    let obj4 = make_raw_stream("", content_src);
    let obj5 = b"<< /Type /Font /Subtype /Type1 /BaseFont /TestCFF /FontDescriptor 6 0 R >>";
    let obj6 = b"<< /Type /FontDescriptor /FontName /TestCFF /Flags 32 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile3 7 0 R >>";
    let obj7 = make_raw_stream("/Subtype /Type1C", &cff_bytes);

    let pdf_bytes = build_pdf_from_objects(&[obj1, obj2, obj3, &obj4, obj5, obj6, &obj7]);
    let tmp = TempPdf::new("cff_lru", &pdf_bytes);

    let mmap = MmapFile::open(tmp.path()).expect("open temp pdf");
    let xref = XRefTable::parse_mmap(&mmap).expect("parse xref");
    let arena = PageArena::new(1024 * 1024).expect("create arena");
    let doc = PdfDoc::new(mmap.as_bytes(), &xref);

    let dl = compile_page(&doc, 0, &arena).expect("compile page 0");
    let mut registry = FontRegistry::new();
    registry
        .load_from_pdf(&doc, &dl.fonts, &arena)
        .expect("load CFF font from pdf");
    assert!(
        matches!(registry.get(0).map(|f| &f.face), Some(FontFace::Cff(_))),
        "expected embedded CFF face"
    );

    let mut atlas = GlyphAtlas::new(512, 512);
    let mut cache = TileCache::new(2);

    let make_key = |tile_x: i32, tile_y: i32| TileKey {
        page: 0,
        tile_x,
        tile_y,
        zoom_q: 100,
    };
    let make_view = |tile_x: i32, tile_y: i32| TileView {
        page_height: 600.0,
        media_x0: 0.0,
        media_y0: 0.0,
        zoom: 1.0,
        tile_x,
        tile_y,
    };

    let key00 = make_key(0, 0);
    let key10 = make_key(1, 0);
    let key01 = make_key(0, 1);

    // 1. Render tile (0, 0)
    let tile00 = cache
        .get_or_render(key00, |dst| {
            let arr: &mut [u32; TILE_PIXELS] = dst.try_into().expect("tile slice");
            render_tile(&dl, make_view(0, 0), &registry, &mut atlas, &[], arr);
        })
        .to_vec();
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
    // Border at x=245, y=100 is non-white; EvenOdd hole center at x=253, y=100 is white
    assert_ne!(tile00[100 * TILE_SIZE + 245], COLOR_WHITE);
    assert_eq!(tile00[100 * TILE_SIZE + 253], COLOR_WHITE);

    // 2. Render tile (1, 0) across seam x=256..280
    let tile10 = cache
        .get_or_render(key10, |dst| {
            let arr: &mut [u32; TILE_PIXELS] = dst.try_into().expect("tile slice");
            render_tile(&dl, make_view(1, 0), &registry, &mut atlas, &[], arr);
        })
        .to_vec();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.misses(), 2);
    assert_eq!(cache.hits(), 0);
    // Border at global x=275 (local x=19), y=100 is non-white; hole at global x=260 (local x=4), y=100 is white
    assert_ne!(tile10[100 * TILE_SIZE + 19], COLOR_WHITE);
    assert_eq!(tile10[100 * TILE_SIZE + 4], COLOR_WHITE);

    // Hit on (1, 0) keeps it MRU, leaving (0, 0) as LRU
    assert!(cache.get(key10).is_some());
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 2);

    // 3. Render tile (0, 1) -> evicts LRU tile (0, 0), keeps capacity=2
    let tile01 = cache
        .get_or_render(key01, |dst| {
            let arr: &mut [u32; TILE_PIXELS] = dst.try_into().expect("tile slice");
            render_tile(&dl, make_view(0, 1), &registry, &mut atlas, &[], arr);
        })
        .to_vec();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.misses(), 3);
    assert_eq!(cache.hits(), 1);

    let mut cff_glyph_px = 0usize;
    for y in 115..150 {
        for x in 38..70 {
            if tile01[y * TILE_SIZE + x] != COLOR_WHITE {
                cff_glyph_px += 1;
            }
        }
    }
    assert!(
        cff_glyph_px > 10,
        "expected rendered CFF glyph in tile (0, 1)"
    );

    // Verify LRU eviction state
    assert!(cache.get(key00).is_none(), "tile (0, 0) should be evicted");
    assert!(cache.get(key10).is_some(), "tile (1, 0) should remain");
    assert!(cache.get(key01).is_some(), "tile (0, 1) should remain");
    assert_eq!(cache.hits(), 3);
    assert_eq!(cache.misses(), 3);
}

#[test]
fn search_1000_pages_avx2_under_2ms() {
    const PAGES: usize = 1000;
    const NEEDLE: &str = "ZPDF_INTEGRATION_NEEDLE";
    const FILLER: &str = "Zero-bloat data-oriented PDF layout engine indexing realistic ASCII page text without heap churn. ";

    let mut index = DocumentTextIndex::new();
    let mut page_text = String::with_capacity(2200);
    let mut boxes = Vec::with_capacity(2200);

    for page in 0..PAGES {
        page_text.clear();
        boxes.clear();
        for rep in 0..22 {
            page_text.push_str(FILLER);
            if rep == 10 && (page == 77 || page == 444 || page == 987) {
                page_text.push_str(NEEDLE);
                page_text.push(' ');
            }
        }
        for i in 0..page_text.len() {
            let x = 36.0 + ((i % 72) as f32) * 6.5;
            let y = 720.0 - ((i / 72) as f32) * 14.0;
            boxes.push([x, y, x + 6.0, y + 12.0]);
        }
        index.push_page_text(&page_text, &boxes);
    }
    assert_eq!(index.page_count(), PAGES);
    assert!(index.text_bytes().len() >= 2_000_000);

    let scalar_matches = index.search_with_mode(NEEDLE, true);
    let avx2_matches = index.search_with_mode(NEEDLE, false);
    assert_eq!(avx2_matches, scalar_matches);
    assert_eq!(avx2_matches.len(), 3);
    assert_eq!(avx2_matches[0].page, 77);
    assert_eq!(avx2_matches[1].page, 444);
    assert_eq!(avx2_matches[2].page, 987);

    for m in &avx2_matches {
        assert_eq!(m.len as usize, NEEDLE.len());
        assert!(m.bbox[2] > m.bbox[0]);
        assert!(m.bbox[3] > m.bbox[1]);
    }

    #[cfg(not(debug_assertions))]
    {
        let _ = index.search(NEEDLE);
        let t0 = Instant::now();
        let timed = index.search(NEEDLE);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(timed.len(), 3);
        assert!(
            elapsed_ms < 2.0,
            "1000-page AVX2 search took {elapsed_ms:.3} ms (expected < 2.0 ms)"
        );
    }
}

#[test]
fn simd_blend_and_color_conv_parity() {
    for len in [37usize, 256, TILE_PIXELS] {
        let mut dst_scalar = Vec::with_capacity(len);
        let mut src = Vec::with_capacity(len);
        let mut cov = Vec::with_capacity(len);
        let mut cmyk = Vec::with_capacity(len * 4);
        let mut gray = Vec::with_capacity(len);

        for i in 0..len {
            let r = ((i * 17 + 3) & 0xFF) as u8;
            let g = ((i * 31 + 19) & 0xFF) as u8;
            let b = ((i * 53 + 71) & 0xFF) as u8;
            let a = match i % 5 {
                0 => 0,
                1 => 255,
                _ => ((i * 13 + 64) & 0xFF) as u8,
            };
            dst_scalar.push(rgba8(255 - r, g ^ 0x33, b, 200));
            src.push(rgba8(r, g, b, a));
            cov.push(a);

            cmyk.push(r);
            cmyk.push(g);
            cmyk.push(b);
            cmyk.push(((i * 29) & 0xFF) as u8);
            gray.push(((i * 41 + 9) & 0xFF) as u8);
        }

        // 1. blend_rgba_src_over parity
        let mut dst_avx2 = dst_scalar.clone();
        blend_rgba_src_over_scalar(&mut dst_scalar, &src);
        blend_rgba_src_over(&mut dst_avx2, &src);
        assert_eq!(
            dst_avx2, dst_scalar,
            "blend_rgba_src_over mismatch at len={len}"
        );

        // 2. blend_coverage_src_over parity
        let color = rgba8(42, 180, 230, 192);
        let mut cov_dst_scalar = dst_scalar.clone();
        let mut cov_dst_avx2 = dst_scalar.clone();
        blend_coverage_src_over_scalar(&mut cov_dst_scalar, &cov, color);
        blend_coverage_src_over(&mut cov_dst_avx2, &cov, color);
        assert_eq!(
            cov_dst_avx2, cov_dst_scalar,
            "blend_coverage_src_over mismatch at len={len}"
        );

        // 3. cmyk_to_srgb parity
        let mut cmyk_scalar = vec![0u32; len];
        let mut cmyk_avx2 = vec![0u32; len];
        cmyk_to_srgb_scalar(&cmyk, &mut cmyk_scalar);
        cmyk_to_srgb(&cmyk, &mut cmyk_avx2);
        assert_eq!(cmyk_avx2, cmyk_scalar, "cmyk_to_srgb mismatch at len={len}");

        // 4. gray_to_srgb parity
        let mut gray_scalar = vec![0u32; len];
        let mut gray_avx2 = vec![0u32; len];
        gray_to_srgb_scalar(&gray, &mut gray_scalar);
        gray_to_srgb(&gray, &mut gray_avx2);
        assert_eq!(gray_avx2, gray_scalar, "gray_to_srgb mismatch at len={len}");
    }
}
