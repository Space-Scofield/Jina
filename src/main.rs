//! Thin CLI and self-benchmark binary for `zpdf`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::process::ExitCode;
use std::time::Instant;

use zpdf::PdfError;
use zpdf::arena::PageArena;
use zpdf::mmap::MmapFile;
use zpdf::pdf::XRefTable;
use zpdf::pdf::content::compile_page;
use zpdf::pdf::object::PdfDoc;
use zpdf::simd_lexer::CpuFeatures;
use zpdf::sys;

#[cfg(feature = "bench")]
use std::hint::black_box;
#[cfg(feature = "bench")]
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
#[cfg(feature = "bench")]
use std::path::PathBuf;
#[cfg(feature = "bench")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "bench")]
use zpdf::display_list::{DisplayList, rgba8};
#[cfg(feature = "bench")]
use zpdf::font::{FontFace, FontRegistry, GlyphAtlas, ToUnicodeCache};
#[cfg(feature = "bench")]
use zpdf::inflate::{decompress_zlib_bmi2, decompress_zlib_scalar};
#[cfg(feature = "bench")]
use zpdf::pdf::content::{ContentCompiler, compile_content_stream};
#[cfg(feature = "bench")]
use zpdf::pdf::page::collect_page_table;
#[cfg(feature = "bench")]
use zpdf::rasterizer::{
    TILE_PIXELS, TileView, blend_rgba_src_over, blend_rgba_src_over_scalar, cmyk_to_srgb,
    cmyk_to_srgb_scalar, gray_to_srgb, gray_to_srgb_scalar, render_tile,
};
#[cfg(feature = "bench")]
use zpdf::search::DocumentTextIndex;
#[cfg(feature = "bench")]
use zpdf::simd_lexer::{SimdLexer, find_ws_or_delim, find_ws_or_delim_scalar, parse_f64_fast};
#[cfg(feature = "bench")]
use zpdf::spsc;
#[cfg(feature = "bench")]
use zpdf::viewer::{ViewerEngine, blit_rgba_to_bgra, blit_rgba_to_bgra_scalar};
#[cfg(feature = "bench")]
use zpdf::window::{Key, Modifiers, WindowEvent};

const STDOUT_FD: i32 = 1;
const STDERR_FD: i32 = 2;

struct OutBuf {
    fd: i32,
    buf: [u8; 512],
    len: usize,
}

impl OutBuf {
    #[inline]
    const fn new(fd: i32) -> Self {
        Self {
            fd,
            buf: [0u8; 512],
            len: 0,
        }
    }

    fn flush(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.fd` is a valid standard stream descriptor (`STDOUT_FD` or `STDERR_FD`).
            let _ = unsafe { sys::write_all_fd(self.fd, &self.buf[..self.len]) };
            self.len = 0;
        }
    }

    fn push_bytes(&mut self, s: &[u8]) {
        if s.len() <= self.buf.len() - self.len {
            self.buf[self.len..self.len + s.len()].copy_from_slice(s);
            self.len += s.len();
            return;
        }
        self.flush();
        if s.len() >= self.buf.len() {
            // SAFETY: `self.fd` is a valid standard stream descriptor (`STDOUT_FD` or `STDERR_FD`).
            let _ = unsafe { sys::write_all_fd(self.fd, s) };
        } else {
            self.buf[..s.len()].copy_from_slice(s);
            self.len = s.len();
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_bytes(s.as_bytes());
    }

    fn push_u64(&mut self, mut v: u64) {
        if v == 0 {
            self.push_bytes(b"0");
            return;
        }
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        while v > 0 {
            i -= 1;
            tmp[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        self.push_bytes(&tmp[i..]);
    }

    fn push_i32(&mut self, v: i32) {
        if v < 0 {
            self.push_bytes(b"-");
        }
        self.push_u64(u64::from(v.unsigned_abs()));
    }

    fn push_u64_pad2(&mut self, v: u64) {
        if v < 10 {
            self.push_bytes(b"0");
        }
        self.push_u64(v);
    }

    #[inline]
    fn push_bool(&mut self, b: bool) {
        self.push_bytes(if b { b"true" } else { b"false" });
    }

    fn push_err(&mut self, err: PdfError) {
        let (head, detail, errno) = err.as_desc_parts();
        if let Some(code) = errno {
            self.push_str("syscall `");
            self.push_str(head);
            self.push_str("` failed with errno ");
            self.push_i32(code);
        } else {
            self.push_str(head);
            self.push_str(detail);
        }
    }
}

fn print_usage() {
    let mut out = OutBuf::new(STDERR_FD);
    #[cfg(feature = "bench")]
    out.push_str(
        "usage:\n  jina <file.pdf>\n  jina <file.pdf> LADO_PX PREFIJO PAGINA...\n  jina --inspect <file.pdf>\n  jina --self-bench\n  jina --bench-file <file.pdf> [query]\n",
    );
    #[cfg(not(feature = "bench"))]
    out.push_str("usage:\n  jina <file.pdf>\n  jina <file.pdf> LADO_PX PREFIJO PAGINA...\n  jina --inspect <file.pdf>\n");
    out.flush();
}

fn print_cpu_features(f: CpuFeatures) {
    let mut out = OutBuf::new(STDOUT_FD);
    out.push_str("cpu_features: avx2=");
    out.push_bool(f.avx2);
    out.push_str(" avx512f=");
    out.push_bool(f.avx512f);
    out.push_str(" bmi2=");
    out.push_bool(f.bmi2);
    out.push_str(" neon=");
    out.push_bool(f.neon);
    out.push_str("\n");
    out.flush();
}

#[inline(never)]
fn inspect_file(path: &str) -> Result<(), PdfError> {
    print_cpu_features(CpuFeatures::detect());

    let file = MmapFile::open(path)?;
    let t0 = Instant::now();
    let c0 = sys::rdtsc_start();
    let xref = XRefTable::parse_mmap(&file)?;
    let arena = PageArena::new(1024 * 1024)?;
    let doc = PdfDoc::new(file.as_bytes(), &xref);
    let pages = doc.page_count(&arena);
    let c1 = sys::rdtsc_end();
    let elapsed = t0.elapsed();

    let cycles = c1.saturating_sub(c0);
    let elapsed_ns = elapsed.as_nanos();
    let elapsed_us_int = (elapsed_ns / 1_000) as u64;
    let elapsed_us_frac = ((elapsed_ns % 1_000) / 10) as u64;

    let mut out = OutBuf::new(STDOUT_FD);
    out.push_str("pdf_version: ");
    out.push_u64(u64::from(xref.version.0));
    out.push_str(".");
    out.push_u64(u64::from(xref.version.1));
    out.push_str("\nfile_bytes: ");
    out.push_u64(file.len() as u64);
    out.push_str("\nxref_sections: ");
    out.push_u64(u64::from(xref.sections_parsed));
    out.push_str("\ntotal_entries: ");
    out.push_u64(xref.len() as u64);
    out.push_str("\nin_use: ");
    out.push_u64(xref.in_use_count() as u64);
    out.push_str("\ncompressed: ");
    out.push_u64(xref.compressed_count() as u64);
    match xref.trailer.root {
        Some(r) => {
            out.push_str("\nroot: ");
            out.push_u64(u64::from(r.num));
            out.push_str(" ");
            out.push_u64(u64::from(r.generation));
            out.push_str(" R");
        }
        None => out.push_str("\nroot: none"),
    }
    match pages {
        Ok(n) => {
            out.push_str("\npages: ");
            out.push_u64(u64::from(n));
        }
        Err(_) => out.push_str("\npages: unknown"),
    }
    out.push_str("\nelapsed_us: ");
    out.push_u64(elapsed_us_int);
    out.push_str(".");
    out.push_u64_pad2(elapsed_us_frac);
    out.push_str("\ncycles: ");
    out.push_u64(cycles);
    out.push_str("\n");

    if let Ok(n) = pages
        && n > 0
    {
        let pt0 = Instant::now();
        let pc0 = sys::rdtsc_start();
        let page0 = compile_page(&doc, 0, &arena);
        let pc1 = sys::rdtsc_end();
        let p_elapsed = pt0.elapsed();

        match page0 {
            Ok(dl) => {
                let p_ns = p_elapsed.as_nanos();
                let p_us_int = (p_ns / 1_000) as u64;
                let p_us_frac = ((p_ns % 1_000) / 10) as u64;
                let p_cycles = pc1.saturating_sub(pc0);
                out.push_str("page0_glyphs: ");
                out.push_u64(dl.glyphs.len() as u64);
                out.push_str("\npage0_paths: ");
                out.push_u64(dl.paths.len() as u64);
                out.push_str("\npage0_verbs: ");
                out.push_u64(dl.paths.verb_count() as u64);
                out.push_str("\npage0_images: ");
                out.push_u64(dl.images.len() as u64);
                out.push_str("\npage0_batches: ");
                out.push_u64(dl.batches.len() as u64);
                out.push_str("\npage0_compile_us: ");
                out.push_u64(p_us_int);
                out.push_str(".");
                out.push_u64_pad2(p_us_frac);
                out.push_str("\npage0_compile_cycles: ");
                out.push_u64(p_cycles);
                out.push_str("\n");
            }
            Err(err) => {
                out.push_str("page0_compile: err (");
                out.push_err(err);
                out.push_str(")\n");
            }
        }
    }

    out.push_str("rss_kb: ");
    out.push_u64(sys::current_rss_kb().unwrap_or(0));
    out.push_str("\n");
    out.flush();

    Ok(())
}

#[cfg(feature = "bench")]
fn build_synthetic_pdf(num_objects: u32) -> Vec<u8> {
    let mut pdf = Vec::with_capacity((num_objects as usize) * 80);
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let mut offsets = Vec::with_capacity(num_objects as usize);
    for id in 1..=num_objects {
        offsets.push(pdf.len() as u64);
        if id == 1 {
            let _ = writeln!(pdf, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj");
        } else {
            let _ = writeln!(pdf, "{id} 0 obj\n<< /Id {id} >>\nendobj");
        }
    }

    let xref_offset = pdf.len();
    let size = num_objects + 1;
    let _ = writeln!(pdf, "xref\n0 {size}");
    let _ = writeln!(pdf, "0000000000 65535 f ");
    for off in offsets {
        let _ = writeln!(pdf, "{off:010} 00000 n ");
    }
    let _ = write!(
        pdf,
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    );
    pdf
}

#[cfg(feature = "bench")]
struct BitWriter {
    bytes: Vec<u8>,
    cur: u64,
    bits: u8,
}

#[cfg(feature = "bench")]
impl BitWriter {
    fn new(cap: usize) -> Self {
        let mut bytes = Vec::with_capacity(cap);
        bytes.extend_from_slice(&[0x78, 0x9C]);
        Self {
            bytes,
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    fn push_bits(&mut self, val: u32, n: u8) {
        self.cur |= u64::from(val) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push(self.cur as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn push_huff(&mut self, code: u16, len: u8) {
        let rev = code.reverse_bits() >> (16 - len);
        self.push_bits(u32::from(rev), len);
    }

    #[inline]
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
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        self.bytes
            .extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        self.bytes
    }
}

/// Compact RFC 1951 §3.2.6 fixed-Huffman LZ77 + Zlib encoder for benchmark payloads.
#[cfg(feature = "bench")]
fn encode_zlib_fixed_lz77(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(data.len() / 2 + 32);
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

#[cfg(feature = "bench")]
fn build_content_stream_buf(target_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(target_bytes + 256);
    let mut idx = 0u32;
    while buf.len() < target_bytes {
        let _ = writeln!(
            buf,
            "% line {idx}\nq 1 0 0 1 72.5 720.25 cm BT /F1 12 Tf (Hello zero-bloat PDF reader!) Tj ET Q [10 20 30] << /K /V >>"
        );
        idx += 1;
    }
    buf
}

#[cfg(feature = "bench")]
fn build_soa_content_stream_buf(target_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(target_bytes + 256);
    let mut idx = 0u32;
    while buf.len() < target_bytes {
        let tx = idx % 400;
        let ty = (idx * 17) % 600;
        let _ = writeln!(
            buf,
            "q 1 0 0 1 {tx} {ty} cm 0.2 0.4 0.8 rg 0.1 0.2 0.3 RG 1.5 w \
             0 0 40 25 re f 5 5 m 20 5 l 25 15 35 25 40 10 c S \
             BT /F1 12 Tf 1 0 0 1 72 700 Tm (Hello) Tj 0 -14 Td [(A) -200 (B)] TJ ET Q"
        );
        idx += 1;
    }
    buf
}

#[cfg(feature = "bench")]
fn count_tokens(data: &[u8], scalar: bool) -> Result<usize, PdfError> {
    let mut lex = if scalar {
        SimdLexer::new_scalar(data, 0)
    } else {
        SimdLexer::new(data)
    };
    let mut count = 0usize;
    while lex.next_token()?.is_some() {
        count += 1;
    }
    Ok(count)
}

#[cfg(feature = "bench")]
fn bench_lexer_simd_vs_scalar() -> Result<(), PdfError> {
    const WARMUP: usize = 3;
    const ITERS: usize = 20;

    let buf = build_content_stream_buf(256 * 1024);

    for _ in 0..WARMUP {
        black_box(count_tokens(black_box(&buf), true)?);
        black_box(count_tokens(black_box(&buf), false)?);
    }

    let mut scalar_tokens = 0usize;
    let mut scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        scalar_tokens = count_tokens(black_box(&buf), true)?;
        let c1 = sys::rdtsc_end();
        scalar_cycles += c1.saturating_sub(c0);
    }

    let mut simd_tokens = 0usize;
    let mut avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        simd_tokens = count_tokens(black_box(&buf), false)?;
        let c1 = sys::rdtsc_end();
        avx2_cycles += c1.saturating_sub(c0);
    }

    if simd_tokens != scalar_tokens {
        return Err(PdfError::InvalidToken);
    }

    let total_bytes = (buf.len() * ITERS) as f64;
    let speedup = (scalar_cycles as f64) / (avx2_cycles.max(1) as f64);
    let cpb = (avx2_cycles as f64) / total_bytes;
    println!(
        "bench_lexer_simd_vs_scalar: bytes={} tokens={} scalar_cycles={} avx2_cycles={} speedup={speedup:.2}x avx2_cycles_per_byte={cpb:.2}",
        buf.len(),
        simd_tokens,
        scalar_cycles / (ITERS as u64),
        avx2_cycles / (ITERS as u64),
    );

    // Raw whitespace/delimiter scanner benchmark over long identifier runs.
    let mut scan_buf = Vec::with_capacity(256 * 1024 + 128);
    while scan_buf.len() < 256 * 1024 {
        scan_buf.extend_from_slice(&[b'A'; 63]);
        scan_buf.push(b' ');
    }

    let scan_with = |use_avx2: bool| -> usize {
        let mut p = 0usize;
        let mut hits = 0usize;
        let data = black_box(scan_buf.as_slice());
        while p < data.len() {
            let next = if use_avx2 {
                find_ws_or_delim(data, p)
            } else {
                find_ws_or_delim_scalar(data, p)
            };
            hits += next;
            p = next + 1;
        }
        hits
    };

    for _ in 0..WARMUP {
        black_box(scan_with(false));
        black_box(scan_with(true));
    }

    let mut ws_scalar_cycles = 0u64;
    let mut ws_avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        black_box(scan_with(false));
        let c1 = sys::rdtsc_end();
        ws_scalar_cycles += c1.saturating_sub(c0);

        let c2 = sys::rdtsc_start();
        black_box(scan_with(true));
        let c3 = sys::rdtsc_end();
        ws_avx2_cycles += c3.saturating_sub(c2);
    }

    let ws_speedup = (ws_scalar_cycles as f64) / (ws_avx2_cycles.max(1) as f64);
    println!(
        "bench_ws_scan_avx2_vs_scalar: bytes={} scalar_cycles={} avx2_cycles={} speedup={ws_speedup:.2}x",
        scan_buf.len(),
        ws_scalar_cycles / (ITERS as u64),
        ws_avx2_cycles / (ITERS as u64),
    );
    Ok(())
}

#[cfg(feature = "bench")]
fn bench_float_fast_vs_std() {
    const SAMPLES: [&str; 8] = [
        "1.0", "0.0", "-12.345", "72.5", "720.25", "0.000125", "1024.75", "-0.9999",
    ];
    const OUTER: usize = 12_500;
    const TOTAL: usize = OUTER * SAMPLES.len();

    let mut std_sum = 0.0f64;
    for _ in 0..100 {
        for &s in &SAMPLES {
            std_sum += black_box(s).parse::<f64>().unwrap_or(0.0);
        }
    }
    black_box(std_sum);

    let c0 = sys::rdtsc_start();
    let mut sum_std = 0.0f64;
    for _ in 0..OUTER {
        for &s in &SAMPLES {
            sum_std += black_box(s).parse::<f64>().unwrap_or(0.0);
        }
    }
    let c1 = sys::rdtsc_end();
    black_box(sum_std);

    let c2 = sys::rdtsc_start();
    let mut sum_fast = 0.0f64;
    for _ in 0..OUTER {
        for &s in &SAMPLES {
            sum_fast += parse_f64_fast(black_box(s.as_bytes())).unwrap_or(0.0);
        }
    }
    let c3 = sys::rdtsc_end();
    black_box(sum_fast);

    let std_cycles = c1.saturating_sub(c0);
    let fast_cycles = c3.saturating_sub(c2);
    let std_per = (std_cycles as f64) / (TOTAL as f64);
    let fast_per = (fast_cycles as f64) / (TOTAL as f64);
    let speedup = (std_cycles as f64) / (fast_cycles.max(1) as f64);
    println!(
        "bench_float_fast_vs_std: n={TOTAL} std_cycles_per_num={std_per:.2} fast_cycles_per_num={fast_per:.2} speedup={speedup:.2}x"
    );
}

#[cfg(feature = "bench")]
fn bench_inflate_bmi2_vs_scalar() -> Result<(), PdfError> {
    const WARMUP: usize = 3;
    const ITERS: usize = 30;
    const MAX_OUT: usize = 256 * 1024;

    let payload = build_content_stream_buf(128 * 1024);
    let compressed = encode_zlib_fixed_lz77(&payload);

    for _ in 0..WARMUP {
        let s = decompress_zlib_scalar(black_box(&compressed), MAX_OUT)?;
        let f = decompress_zlib_bmi2(black_box(&compressed), MAX_OUT)?;
        black_box((s.len(), f.len()));
    }

    let mut scalar_cycles = 0u64;
    let mut scalar_out = Vec::new();
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        scalar_out = decompress_zlib_scalar(black_box(&compressed), MAX_OUT)?;
        let c1 = sys::rdtsc_end();
        scalar_cycles += c1.saturating_sub(c0);
    }

    let mut bmi2_cycles = 0u64;
    let mut fast_out = Vec::new();
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        fast_out = decompress_zlib_bmi2(black_box(&compressed), MAX_OUT)?;
        let c1 = sys::rdtsc_end();
        bmi2_cycles += c1.saturating_sub(c0);
    }

    if fast_out != scalar_out || fast_out != payload {
        return Err(PdfError::InflateError("bench mismatch"));
    }

    let speedup = (scalar_cycles as f64) / (bmi2_cycles.max(1) as f64);
    println!(
        "bench_inflate_bmi2_vs_scalar: raw_bytes={} compressed_bytes={} scalar_cycles={} bmi2_cycles={} speedup={speedup:.2}x",
        payload.len(),
        compressed.len(),
        scalar_cycles / (ITERS as u64),
        bmi2_cycles / (ITERS as u64),
    );
    Ok(())
}

#[cfg(feature = "bench")]
fn bench_content_stream_soa() -> Result<(), PdfError> {
    const WARMUP: usize = 3;
    const ITERS: usize = 30;

    let buf = build_soa_content_stream_buf(128 * 1024);
    let mut dl = DisplayList::new();

    for _ in 0..WARMUP {
        dl.clear();
        compile_content_stream(black_box(&buf), &mut dl)?;
        black_box((dl.glyphs.len(), dl.paths.len(), dl.batches.len()));
    }

    let mut total_cycles = 0u64;
    let t0 = Instant::now();
    for _ in 0..ITERS {
        dl.clear();
        let c0 = sys::rdtsc_start();
        compile_content_stream(black_box(&buf), &mut dl)?;
        let c1 = sys::rdtsc_end();
        total_cycles += c1.saturating_sub(c0);
        black_box((dl.glyphs.len(), dl.paths.len(), dl.batches.len()));
    }
    let elapsed = t0.elapsed();

    assert!((dl.paths.coords.as_ptr() as usize).is_multiple_of(32));

    let avg_us = (elapsed.as_secs_f64() * 1_000_000.0) / (ITERS as f64);
    let cycles_per_byte = (total_cycles as f64) / ((buf.len() * ITERS) as f64);
    println!(
        "bench_content_stream_soa: bytes={} glyphs={} paths={} verbs={} batches={} avg_us={avg_us:.2} cycles_per_byte={cycles_per_byte:.2}",
        buf.len(),
        dl.glyphs.len(),
        dl.paths.len(),
        dl.paths.verb_count(),
        dl.batches.len(),
    );
    Ok(())
}

#[cfg(feature = "bench")]
fn run_self_bench() -> Result<(), PdfError> {
    const NUM_OBJS: u32 = 10_000;
    const XREF_WARMUP: u32 = 5;
    const XREF_ITERS: u32 = 50;
    const ARENA_ITERS: u32 = 1_000;
    const SPSC_ITEMS: u64 = 100_000;
    const SPSC_BATCH: u64 = 512;

    print_cpu_features(CpuFeatures::detect());

    let pdf = build_synthetic_pdf(NUM_OBJS);

    // 1. XRefTable::parse benchmark over 10,000 objects
    for _ in 0..XREF_WARMUP {
        let t = XRefTable::parse(black_box(&pdf))?;
        black_box(t.len());
    }

    let mut total_cycles = 0u64;
    let t0 = Instant::now();
    for _ in 0..XREF_ITERS {
        let c0 = sys::rdtsc_start();
        let t = XRefTable::parse(black_box(&pdf))?;
        let c1 = sys::rdtsc_end();
        total_cycles += c1.saturating_sub(c0);
        debug_assert_eq!(t.in_use_count(), NUM_OBJS as usize);
        black_box(t.len());
    }
    let xref_elapsed = t0.elapsed();
    let avg_us = (xref_elapsed.as_secs_f64() * 1_000_000.0) / (XREF_ITERS as f64);
    let avg_ms = avg_us / 1_000.0;
    let cycles_per_entry = (total_cycles as f64) / ((XREF_ITERS as f64) * (NUM_OBJS as f64));
    println!(
        "bench_xref_10k: bytes={} avg_ms={avg_ms:.3} avg_us={avg_us:.1} cycles_per_entry={cycles_per_entry:.1}",
        pdf.len()
    );

    // 2. PageArena (1 MiB): allocate 64x 4096-byte slices + O(1) reset()
    let mut arena = PageArena::new(1024 * 1024)?;
    let mut reset_cycles = 0u64;
    for _ in 0..ARENA_ITERS {
        for _ in 0..64 {
            let slice = arena.alloc_bytes(4096).ok_or(PdfError::ArenaExhausted)?;
            slice[0] = 1;
            black_box(slice.as_ptr());
        }
        let c0 = sys::rdtsc_start();
        arena.reset();
        let c1 = sys::rdtsc_end();
        black_box(arena.used());
        reset_cycles += c1.saturating_sub(c0);
    }
    let cycles_per_reset = (reset_cycles as f64) / (ARENA_ITERS as f64);
    println!(
        "bench_arena_reset: capacity={} iters={ARENA_ITERS} cycles_per_reset={cycles_per_reset:.1}",
        arena.capacity()
    );

    // 3. SpscQueue<u64, 1024>: push/pop 100,000 items
    let (mut prod, mut cons) = spsc::channel::<u64, 1024>();
    let mut pushed = 0u64;
    let mut sum = 0u64;
    let c0 = sys::rdtsc_start();
    while pushed < SPSC_ITEMS {
        let batch = (SPSC_ITEMS - pushed).min(SPSC_BATCH);
        for i in 0..batch {
            let v = pushed + i;
            if prod.try_push(black_box(v)).is_err() {
                return Err(PdfError::InvalidCapacity);
            }
        }
        for _ in 0..batch {
            let v = cons.try_pop().ok_or(PdfError::UnexpectedEof)?;
            sum = sum.wrapping_add(v);
        }
        pushed += batch;
    }
    let c1 = sys::rdtsc_end();
    black_box(sum);

    let total_ops = SPSC_ITEMS * 2;
    let cycles_per_op = (c1.saturating_sub(c0) as f64) / (total_ops as f64);
    println!(
        "bench_spsc_100k: items={SPSC_ITEMS} ops={total_ops} cycles_per_op={cycles_per_op:.2}"
    );

    // 4-6. Step 2 SIMD / BMI2 micro-benchmarks
    bench_lexer_simd_vs_scalar()?;
    bench_float_fast_vs_std();
    bench_inflate_bmi2_vs_scalar()?;

    // 7. Step 3 SoA content stream compiler benchmark
    bench_content_stream_soa()?;

    // 8-13. Step 4 & Step 5 SIMD rasterizer, search, tile rasterization, blit, and viewer benchmarks
    bench_alpha_blend_avx2_vs_scalar();
    bench_color_conv_avx2_vs_scalar();
    bench_search_1000_pages_avx2_vs_scalar();
    bench_tile_raster_256x256()?;
    bench_blit_rgba_to_bgra_avx2_vs_scalar();
    bench_viewer_frame_and_rss()?;

    Ok(())
}

#[cfg(feature = "bench")]
fn bench_alpha_blend_avx2_vs_scalar() {
    const WARMUP: usize = 5;
    const ITERS: usize = 200;

    let mut dst_init = vec![0u32; TILE_PIXELS];
    let mut src = vec![0u32; TILE_PIXELS];
    for i in 0..TILE_PIXELS {
        let r = ((i * 13) & 0xFF) as u8;
        let g = ((i * 29 + 17) & 0xFF) as u8;
        let b = ((i * 47 + 83) & 0xFF) as u8;
        dst_init[i] = rgba8(r, g, b, 255);
        src[i] = rgba8(
            255 - r,
            g ^ 0x55,
            b.wrapping_add(33),
            ((i * 7 + 64) & 0xFF) as u8,
        );
    }

    let mut warmup_dst = dst_init.clone();
    for _ in 0..WARMUP {
        blend_rgba_src_over_scalar(black_box(&mut warmup_dst), black_box(&src));
        blend_rgba_src_over(black_box(&mut warmup_dst), black_box(&src));
    }

    let mut dst_scalar = dst_init.clone();
    let mut scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        blend_rgba_src_over_scalar(black_box(&mut dst_scalar), black_box(&src));
        let c1 = sys::rdtsc_end();
        scalar_cycles += c1.saturating_sub(c0);
    }

    let mut dst_avx2 = dst_init;
    let mut avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        blend_rgba_src_over(black_box(&mut dst_avx2), black_box(&src));
        let c1 = sys::rdtsc_end();
        avx2_cycles += c1.saturating_sub(c0);
    }

    assert_eq!(dst_avx2, dst_scalar);

    let speedup = (scalar_cycles as f64) / (avx2_cycles.max(1) as f64);
    println!(
        "bench_alpha_blend_avx2_vs_scalar: pixels={TILE_PIXELS} iters={ITERS} scalar_cycles={} avx2_cycles={} speedup={speedup:.2}x",
        scalar_cycles / (ITERS as u64),
        avx2_cycles / (ITERS as u64),
    );
}

#[cfg(feature = "bench")]
fn bench_color_conv_avx2_vs_scalar() {
    const WARMUP: usize = 5;
    const ITERS: usize = 100;

    let mut cmyk = vec![0u8; TILE_PIXELS * 4];
    let mut gray = vec![0u8; TILE_PIXELS];
    for i in 0..TILE_PIXELS {
        cmyk[i * 4] = ((i * 11) & 0xFF) as u8;
        cmyk[i * 4 + 1] = ((i * 23 + 41) & 0xFF) as u8;
        cmyk[i * 4 + 2] = ((i * 37 + 97) & 0xFF) as u8;
        cmyk[i * 4 + 3] = ((i * 7) & 0x7F) as u8;
        gray[i] = ((i * 19 + 5) & 0xFF) as u8;
    }

    let mut dst_scalar = vec![0u32; TILE_PIXELS];
    let mut dst_avx2 = vec![0u32; TILE_PIXELS];

    for _ in 0..WARMUP {
        cmyk_to_srgb_scalar(black_box(&cmyk), black_box(&mut dst_scalar));
        cmyk_to_srgb(black_box(&cmyk), black_box(&mut dst_avx2));
    }

    let mut cmyk_scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        cmyk_to_srgb_scalar(black_box(&cmyk), black_box(&mut dst_scalar));
        let c1 = sys::rdtsc_end();
        cmyk_scalar_cycles += c1.saturating_sub(c0);
    }

    let mut cmyk_avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        cmyk_to_srgb(black_box(&cmyk), black_box(&mut dst_avx2));
        let c1 = sys::rdtsc_end();
        cmyk_avx2_cycles += c1.saturating_sub(c0);
    }
    assert_eq!(dst_avx2, dst_scalar);

    let cmyk_speedup = (cmyk_scalar_cycles as f64) / (cmyk_avx2_cycles.max(1) as f64);
    println!(
        "bench_cmyk_avx2_vs_scalar: pixels={TILE_PIXELS} iters={ITERS} scalar_cycles={} avx2_cycles={} speedup={cmyk_speedup:.2}x",
        cmyk_scalar_cycles / (ITERS as u64),
        cmyk_avx2_cycles / (ITERS as u64),
    );

    for _ in 0..WARMUP {
        gray_to_srgb_scalar(black_box(&gray), black_box(&mut dst_scalar));
        gray_to_srgb(black_box(&gray), black_box(&mut dst_avx2));
    }

    let mut gray_scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        gray_to_srgb_scalar(black_box(&gray), black_box(&mut dst_scalar));
        let c1 = sys::rdtsc_end();
        gray_scalar_cycles += c1.saturating_sub(c0);
    }

    let mut gray_avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        gray_to_srgb(black_box(&gray), black_box(&mut dst_avx2));
        let c1 = sys::rdtsc_end();
        gray_avx2_cycles += c1.saturating_sub(c0);
    }
    assert_eq!(dst_avx2, dst_scalar);

    let gray_speedup = (gray_scalar_cycles as f64) / (gray_avx2_cycles.max(1) as f64);
    println!(
        "bench_gray_avx2_vs_scalar: pixels={TILE_PIXELS} iters={ITERS} scalar_cycles={} avx2_cycles={} speedup={gray_speedup:.2}x",
        gray_scalar_cycles / (ITERS as u64),
        gray_avx2_cycles / (ITERS as u64),
    );
}

#[cfg(feature = "bench")]
fn bench_search_1000_pages_avx2_vs_scalar() {
    const PAGES: usize = 1000;
    const WARMUP: usize = 5;
    const ITERS: usize = 50;
    const NEEDLE: &str = "ZPDF_NEEDLE_X86_64";
    const BASE_PARA: &str = "Zero-bloat data-oriented PDF text layout and SIMD search benchmark paragraph with realistic spacing and ASCII tokens. ";

    let mut index = DocumentTextIndex::new();
    let mut page_text = String::with_capacity(2200);
    let mut boxes = Vec::with_capacity(2200);
    for page in 0..PAGES {
        page_text.clear();
        boxes.clear();
        for rep in 0..19 {
            page_text.push_str(BASE_PARA);
            if rep == 9 && (page == 123 || page == 500 || page == 999) {
                page_text.push_str(NEEDLE);
                page_text.push(' ');
            }
        }
        for i in 0..page_text.len() {
            let x = ((i % 80) as f32) * 6.0;
            let y = 720.0 - ((i / 80) as f32) * 14.0;
            boxes.push([x, y, x + 5.5, y + 12.0]);
        }
        index.push_page_text(&page_text, &boxes);
    }

    for _ in 0..WARMUP {
        black_box(index.search_with_mode(black_box(NEEDLE), true));
        black_box(index.search_with_mode(black_box(NEEDLE), false));
    }

    let mut scalar_matches = Vec::new();
    let mut scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        scalar_matches = index.search_with_mode(black_box(NEEDLE), true);
        let c1 = sys::rdtsc_end();
        scalar_cycles += c1.saturating_sub(c0);
    }

    let mut avx2_matches = Vec::new();
    let mut avx2_cycles = 0u64;
    let t0 = Instant::now();
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        avx2_matches = index.search_with_mode(black_box(NEEDLE), false);
        let c1 = sys::rdtsc_end();
        avx2_cycles += c1.saturating_sub(c0);
    }
    let elapsed = t0.elapsed();

    assert!(avx2_matches == scalar_matches && avx2_matches.len() == 3);

    let avg_ms = (elapsed.as_secs_f64() * 1_000.0) / (ITERS as f64);
    let speedup = (scalar_cycles as f64) / (avx2_cycles.max(1) as f64);
    println!(
        "bench_search_1000_pages_avx2_vs_scalar: bytes={} pages={PAGES} hits={} avg_ms={avg_ms:.3} scalar_cycles={} avx2_cycles={} speedup={speedup:.2}x",
        index.text_bytes().len(),
        avx2_matches.len(),
        scalar_cycles / (ITERS as u64),
        avx2_cycles / (ITERS as u64),
    );
}

#[cfg(feature = "bench")]
fn bench_tile_raster_256x256() -> Result<(), PdfError> {
    const WARMUP: usize = 3;
    const ITERS: usize = 20;

    let mut stream = Vec::with_capacity(2048);
    for i in 0..8 {
        let x = 10 + i * 28;
        let y = 50 + (i % 4) * 45;
        let _ = writeln!(
            stream,
            "0.85 0.2 0.2 rg {x} {y} 24 30 re f \
             0.1 0.3 0.7 RG 2.0 w {x} {y} m {x1} {y1} {x2} {y2} {x3} {y3} c S \
             BT /F1 18 Tf 0 0 0 rg 1 0 0 1 {x} {yt} Tm (zpdf) Tj ET",
            x1 = x + 12,
            y1 = y + 36,
            x2 = x + 28,
            y2 = y - 10,
            x3 = x + 34,
            y3 = y + 25,
            yt = y + 8,
        );
    }

    let mut dl = DisplayList::new();
    dl.media_box = [0.0, 0.0, 256.0, 256.0];
    dl.crop_box = dl.media_box;
    compile_content_stream(&stream, &mut dl)?;

    let mut registry = FontRegistry::new();
    registry.register(0, FontFace::BuiltinFallback, None);
    let mut atlas = GlyphAtlas::new(512, 512);
    let view = TileView {
        page_height: 256.0,
        media_x0: 0.0,
        media_y0: 0.0,
        zoom: 1.0,
        tile_x: 0,
        tile_y: 0,
    };

    let mut tile_buf = vec![0u32; TILE_PIXELS];
    let tile_arr: &mut [u32; TILE_PIXELS] = tile_buf
        .as_mut_slice()
        .try_into()
        .map_err(|_| PdfError::InvalidCapacity)?;

    for _ in 0..WARMUP {
        render_tile(black_box(&dl), view, &registry, &mut atlas, &[], tile_arr);
        black_box(tile_arr[0]);
    }

    let mut total_cycles = 0u64;
    let t0 = Instant::now();
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        render_tile(black_box(&dl), view, &registry, &mut atlas, &[], tile_arr);
        let c1 = sys::rdtsc_end();
        total_cycles += c1.saturating_sub(c0);
        black_box(tile_arr[0]);
    }
    let elapsed = t0.elapsed();

    let avg_us = (elapsed.as_secs_f64() * 1_000_000.0) / (ITERS as f64);
    let avg_cycles = total_cycles / (ITERS as u64);
    println!("bench_tile_raster_256x256: iters={ITERS} avg_us={avg_us:.1} avg_cycles={avg_cycles}");
    Ok(())
}

#[cfg(feature = "bench")]
fn bench_blit_rgba_to_bgra_avx2_vs_scalar() {
    const PIXELS: usize = 1280 * 720;
    const WARMUP: usize = 5;
    const ITERS: usize = 50;

    let mut src = Vec::with_capacity(PIXELS);
    for i in 0..PIXELS {
        let r = ((i * 37 + 11) & 0xFF) as u8;
        let g = ((i * 73 + 29) & 0xFF) as u8;
        let b = ((i * 113 + 53) & 0xFF) as u8;
        let a = ((i * 19 + 7) & 0xFF) as u8;
        src.push(rgba8(r, g, b, a));
    }

    let mut dst_scalar = vec![0u32; PIXELS];
    let mut dst_avx2 = vec![0u32; PIXELS];

    for _ in 0..WARMUP {
        blit_rgba_to_bgra_scalar(black_box(&mut dst_scalar), black_box(&src));
    }

    let mut scalar_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        blit_rgba_to_bgra_scalar(black_box(&mut dst_scalar), black_box(&src));
        let c1 = sys::rdtsc_end();
        scalar_cycles += c1.saturating_sub(c0);
    }

    for _ in 0..WARMUP {
        blit_rgba_to_bgra(black_box(&mut dst_avx2), black_box(&src));
    }

    let mut avx2_cycles = 0u64;
    for _ in 0..ITERS {
        let c0 = sys::rdtsc_start();
        blit_rgba_to_bgra(black_box(&mut dst_avx2), black_box(&src));
        let c1 = sys::rdtsc_end();
        avx2_cycles += c1.saturating_sub(c0);
    }

    assert_eq!(dst_avx2, dst_scalar);

    let speedup = (scalar_cycles as f64) / (avx2_cycles.max(1) as f64);
    println!(
        "bench_blit_rgba_to_bgra_avx2_vs_scalar: pixels={PIXELS} iters={ITERS} scalar_cycles={} avx2_cycles={} speedup={speedup:.2}x",
        scalar_cycles / (ITERS as u64),
        avx2_cycles / (ITERS as u64),
    );
}

#[cfg(feature = "bench")]
static BENCH_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "bench")]
struct BenchTempPdf {
    path: PathBuf,
}

#[cfg(feature = "bench")]
impl BenchTempPdf {
    fn new(tag: &str, data: &[u8]) -> Result<Self, PdfError> {
        let seq = BENCH_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_bench_{tag}_{pid}_{seq}.pdf"));
        std::fs::write(&path, data).map_err(|_| PdfError::InvalidPath)?;
        Ok(Self { path })
    }
}

#[cfg(feature = "bench")]
impl Drop for BenchTempPdf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(feature = "bench")]
fn build_viewer_bench_pdf_5p() -> Vec<u8> {
    const NUM_PAGES: usize = 5;
    let mut pdf = Vec::with_capacity(8192);
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let font_id = 3 + NUM_PAGES * 2;
    let mut offsets = vec![0u64; font_id + 1];

    offsets[1] = pdf.len() as u64;
    let _ = writeln!(pdf, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj");

    offsets[2] = pdf.len() as u64;
    let mut kids = String::new();
    for p in 0..NUM_PAGES {
        if p > 0 {
            kids.push(' ');
        }
        let page_id = 3 + p * 2;
        kids.push_str(&format!("{page_id} 0 R"));
    }
    let _ = writeln!(
        pdf,
        "2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {NUM_PAGES} >>\nendobj"
    );

    for p in 0..NUM_PAGES {
        let page_id = 3 + p * 2;
        let stream_id = page_id + 1;
        offsets[page_id] = pdf.len() as u64;
        let _ = writeln!(
            pdf,
            "{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {stream_id} 0 R >>\nendobj"
        );

        let mut stream = Vec::with_capacity(1024);
        for k in 0..6 {
            let x = 48 + k * 84;
            let y = 140 + (k % 3) * 180;
            let r = 0.15 + 0.12 * (k as f32);
            let g = 0.25 + 0.10 * (p as f32);
            let b = 0.75 - 0.08 * (k as f32);
            let _ = writeln!(
                stream,
                "{r:.2} {g:.2} {b:.2} rg {x} {y} 64 42 re f \
                 0.1 0.2 0.4 RG 1.5 w {x} {y} m {x1} {y1} {x2} {y2} {x3} {y3} c S \
                 BT /F1 16 Tf 0 0 0 rg 1 0 0 1 {x} {yt} Tm (zpdf page {p1} block {k}) Tj ET",
                x1 = x + 20,
                y1 = y + 60,
                x2 = x + 44,
                y2 = y - 16,
                x3 = x + 64,
                y3 = y + 40,
                yt = y + 16,
                p1 = p + 1,
            );
        }

        offsets[stream_id] = pdf.len() as u64;
        let _ = write!(
            pdf,
            "{stream_id} 0 obj\n<< /Length {} >>\nstream\n",
            stream.len()
        );
        pdf.extend_from_slice(&stream);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }

    offsets[font_id] = pdf.len() as u64;
    let _ = writeln!(
        pdf,
        "{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj"
    );

    let xref_offset = pdf.len();
    let size = font_id + 1;
    let _ = writeln!(pdf, "xref\n0 {size}");
    let _ = writeln!(pdf, "0000000000 65535 f ");
    for &off in &offsets[1..] {
        let _ = writeln!(pdf, "{off:010} 00000 n ");
    }
    let _ = write!(
        pdf,
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    );
    pdf
}

#[cfg(feature = "bench")]
fn bench_viewer_frame_and_rss() -> Result<(), PdfError> {
    const W: u32 = 1280;
    const H: u32 = 720;
    const PAN_FRAMES: usize = 60;

    let pdf_bytes = build_viewer_bench_pdf_5p();
    let tmp = BenchTempPdf::new("viewer_5p", &pdf_bytes)?;
    let mut engine = ViewerEngine::open(&tmp.path, W, H, true)?;
    let mut fb = vec![0u32; (W as usize) * (H as usize)];

    let cold_stats = engine.composite_frame(&mut fb, W, H);
    black_box(fb[0]);
    let cold_ms = (cold_stats.frame_us as f64) / 1000.0;

    let mut pan_total_us = 0u64;
    let mut pan_max_us = 0u64;
    for i in 0..PAN_FRAMES {
        let phase = (i / 15) & 1;
        let (dx, dy) = if phase == 0 {
            (-0.25, -0.0625)
        } else {
            (0.25, 0.0625)
        };
        let _ = engine.handle_event(WindowEvent::Scroll {
            dx,
            dy,
            mods: Modifiers::default(),
        });
        let st = engine.composite_frame(&mut fb, W, H);
        black_box(fb[0]);
        pan_total_us += st.frame_us;
        pan_max_us = pan_max_us.max(st.frame_us);
    }

    // Exercise zoom in/out/reset within the same warmed session.
    let _ = engine.handle_event(WindowEvent::KeyDown {
        key: Key::Plus,
        mods: Modifiers::default(),
    });
    let _ = engine.composite_frame(&mut fb, W, H);
    let _ = engine.handle_event(WindowEvent::KeyDown {
        key: Key::Minus,
        mods: Modifiers::default(),
    });
    let _ = engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'0'),
        mods: Modifiers::default(),
    });
    let final_stats = engine.composite_frame(&mut fb, W, H);
    black_box(fb[0]);

    let pan_avg_ms = (pan_total_us as f64) / ((PAN_FRAMES as f64) * 1000.0);
    let pan_max_ms = (pan_max_us as f64) / 1000.0;
    println!(
        "bench_viewer_frame_and_rss: cold_ms={cold_ms:.3} pan_avg_ms={pan_avg_ms:.3} pan_max_ms={pan_max_ms:.3} cache_hits={} cache_misses={} rss_kb={}",
        final_stats.cache_hits, final_stats.cache_misses, final_stats.rss_kb,
    );
    Ok(())
}

#[cfg(feature = "bench")]
fn bench_file(path: &std::path::Path, query: &str) -> Result<(), PdfError> {
    const W: u32 = 1280;
    const H: u32 = 720;
    const PAN_FRAMES: usize = 60;
    const SEARCH_ITERS: usize = 20;

    let file = MmapFile::open(path)?;
    let t0 = Instant::now();
    let c0 = sys::rdtsc_start();
    let xref = XRefTable::parse_mmap(&file)?;
    let mut arena = PageArena::new(4 * 1024 * 1024)?;
    let doc = PdfDoc::new(file.as_bytes(), &xref);
    let pages_res = doc.page_count(&arena);
    let c1 = sys::rdtsc_end();
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let open_cycles = c1.saturating_sub(c0);

    let pages = pages_res.unwrap_or(0);
    println!(
        "bench_file: path={} bytes={} version={}.{} xref_sections={} entries={} in_use={} compressed={} pages={} open_ms={open_ms:.3} open_cycles={open_cycles}",
        path.display(),
        file.len(),
        xref.version.0,
        xref.version.1,
        xref.sections_parsed,
        xref.len(),
        xref.in_use_count(),
        xref.compressed_count(),
        pages,
    );
    if let Err(err) = pages_res {
        println!("  page_count_err: {err}");
    }

    if pages > 0 {
        arena.reset();
        let pt0 = Instant::now();
        match compile_page(&doc, 0, &arena) {
            Ok(dl) => {
                let p0_ms = pt0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  page0: ok compile_ms={p0_ms:.3} glyphs={} paths={} verbs={} images={} batches={} fonts={}",
                    dl.glyphs.len(),
                    dl.paths.len(),
                    dl.paths.verb_count(),
                    dl.images.len(),
                    dl.batches.len(),
                    dl.fonts.len(),
                );
            }
            Err(err) => {
                println!("  page0: err ({err})");
            }
        }
    }

    // Viewer render & continuous 180Hz pan benchmark (headless, no prefetch worker).
    match ViewerEngine::open(path, W, H, false) {
        Ok(mut engine) => {
            let mut fb = vec![0u32; (W as usize) * (H as usize)];
            let cold_stats = engine.composite_frame(&mut fb, W, H);
            black_box(fb[0]);
            let cold_ms = (cold_stats.frame_us as f64) / 1000.0;

            let mut pan_total_us = 0u64;
            let mut pan_max_us = 0u64;
            for i in 0..PAN_FRAMES {
                let phase = (i / 15) & 1;
                let (dx, dy) = if phase == 0 {
                    (-0.25, -0.0625)
                } else {
                    (0.25, 0.0625)
                };
                let _ = engine.handle_event(WindowEvent::Scroll {
                    dx,
                    dy,
                    mods: Modifiers::default(),
                });
                let st = engine.composite_frame(&mut fb, W, H);
                black_box(fb[0]);
                pan_total_us += st.frame_us;
                pan_max_us = pan_max_us.max(st.frame_us);
            }
            let pan_avg_ms = (pan_total_us as f64) / ((PAN_FRAMES as f64) * 1000.0);
            let pan_max_ms = (pan_max_us as f64) / 1000.0;
            let (hits, misses, cached) = engine.tile_cache_stats();
            println!(
                "  viewer: cold_ms={cold_ms:.3} pan_avg_ms={pan_avg_ms:.3} pan_max_ms={pan_max_ms:.3} tiles_drawn={} hits={hits} misses={misses} cached={cached} rss_kb={}",
                cold_stats.tiles_drawn,
                sys::current_rss_kb().unwrap_or(0),
            );
        }
        Err(err) => {
            println!("  viewer: err ({err})");
        }
    }

    // Full-document text indexing + AVX2 vs scalar search benchmark.
    let it0 = Instant::now();
    let page_table = collect_page_table(&doc, &mut arena).ok();
    let mut index = DocumentTextIndex::new();
    let mut compiler = ContentCompiler::new();
    let mut tmp_dl = DisplayList::new();
    let mut tu_cache = ToUnicodeCache::new();
    let mut page_slots = Vec::new();
    let mut ok_pages = 0u32;
    let mut first_err: Option<PdfError> = None;

    for p in 0..pages {
        arena.reset();
        tmp_dl.clear();
        let compiled = if let Some(slot) = page_table.as_ref().and_then(|t| t.get(p as usize)) {
            compiler.compile_page_from_slot(&doc, slot, &arena, &mut tmp_dl)
        } else {
            compiler.compile_page_into(&doc, p, &arena, &mut tmp_dl)
        };
        match compiled {
            Ok(()) => {
                ok_pages += 1;
                tu_cache.index_page_fonts(&doc, &tmp_dl.fonts, &arena, &mut page_slots);
                index.push_page_from_display_list(&tmp_dl, |font_id, glyph_id, out| {
                    if let Some(&Some(slot)) = page_slots.get(usize::from(font_id))
                        && let Some(tu) = tu_cache.get_by_slot(slot)
                    {
                        tu.push_mapped(glyph_id, out);
                        return;
                    }
                    if (1..=0xFF).contains(&glyph_id) {
                        let mut tmp = [0u8; 4];
                        let s = char::from(glyph_id as u8).encode_utf8(&mut tmp);
                        out.extend_from_slice(s.as_bytes());
                    }
                });
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
                index.push_page_text("", &[]);
            }
        }
    }
    let index_ms = it0.elapsed().as_secs_f64() * 1000.0;

    let mut scalar_hits = 0usize;
    let mut scalar_cycles = 0u64;
    let mut avx2_hits = 0usize;
    let mut avx2_cycles = 0u64;
    let mut avx2_ms = 0.0f64;

    if !index.text_bytes().is_empty() && !query.is_empty() {
        for _ in 0..3 {
            black_box(index.search_with_mode(black_box(query), true));
            black_box(index.search_with_mode(black_box(query), false));
        }
        for _ in 0..SEARCH_ITERS {
            let sc0 = sys::rdtsc_start();
            let m = index.search_with_mode(black_box(query), true);
            let sc1 = sys::rdtsc_end();
            scalar_hits = m.len();
            scalar_cycles += sc1.saturating_sub(sc0);
        }
        let st0 = Instant::now();
        for _ in 0..SEARCH_ITERS {
            let ac0 = sys::rdtsc_start();
            let m = index.search_with_mode(black_box(query), false);
            let ac1 = sys::rdtsc_end();
            avx2_hits = m.len();
            avx2_cycles += ac1.saturating_sub(ac0);
        }
        avx2_ms = (st0.elapsed().as_secs_f64() * 1000.0) / (SEARCH_ITERS as f64);
    }

    let speedup = (scalar_cycles as f64) / (avx2_cycles.max(1) as f64);
    println!(
        "  index_search: ok_pages={ok_pages}/{pages} index_ms={index_ms:.2} text_bytes={} query={query:?} hits={avx2_hits} scalar_hits={scalar_hits} avx2_ms={avx2_ms:.3} speedup={speedup:.2}x rss_kb={}",
        index.text_bytes().len(),
        sys::current_rss_kb().unwrap_or(0),
    );
    if let Some(err) = first_err {
        println!("  first_page_err: {err}");
    }

    Ok(())
}

fn json_escape_into(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{00}'..='\u{1F}' => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", ch as u32);
            }
            _ => out.push(ch),
        }
    }
    out.push('"');
}

fn emit_arena_line(line: &str) {
    use std::io::Write as _;
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(line.as_bytes());
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
}

fn emit_arena_error(paso: &str, page: Option<u32>, msg: &str) {
    use core::fmt::Write as _;
    let mut line = String::with_capacity(64 + msg.len());
    line.push_str("{\"paso\":");
    json_escape_into(paso, &mut line);
    if let Some(n) = page {
        let _ = write!(line, ",\"n\":{n}");
    }
    line.push_str(",\"error\":");
    json_escape_into(msg, &mut line);
    line.push('}');
    emit_arena_line(&line);
}

fn run_arena_cli(
    file_os: &std::ffi::OsStr,
    lado_os: &std::ffi::OsStr,
    prefix_os: &std::ffi::OsStr,
    page_args: &[std::ffi::OsString],
) -> ExitCode {
    use core::fmt::Write as _;
    use std::io::Write as _;

    emit_arena_line("{\"paso\":\"motor\",\"nombre\":\"Jina\",\"version\":\"0.1.0\"}");

    let Ok(lado_px) = lado_os.to_str().unwrap_or("").parse::<u32>() else {
        emit_arena_error("abrir", None, "invalid lado_px");
        return ExitCode::from(1);
    };
    if lado_px == 0 {
        emit_arena_error("abrir", None, "lado_px must be > 0");
        return ExitCode::from(1);
    }

    let t0 = Instant::now();
    let (mut renderer, page_count) = match zpdf::viewer::ArenaRenderer::open(file_os) {
        Ok(res) => res,
        Err(err) => {
            let msg = format!("{err}");
            emit_arena_error("abrir", None, &msg);
            return ExitCode::from(1);
        }
    };
    let open_s = t0.elapsed().as_secs_f64();
    let mut open_line = String::with_capacity(64);
    let _ = write!(
        open_line,
        "{{\"paso\":\"abrir\",\"s\":{open_s:.6},\"paginas\":{page_count}}}"
    );
    emit_arena_line(&open_line);

    let prefix = prefix_os.to_str().unwrap_or("out");
    let mut failed = false;

    for p_os in page_args {
        let Ok(p) = p_os.to_str().unwrap_or("").parse::<u32>() else {
            emit_arena_error("pagina", None, "invalid page number");
            failed = true;
            continue;
        };

        let pt0 = Instant::now();
        match renderer.render_page_rgb24(p, lado_px) {
            Ok(out) => {
                let render_s = pt0.elapsed().as_secs_f64();
                let mut line = String::with_capacity(96);
                let _ = write!(
                    line,
                    "{{\"paso\":\"pagina\",\"n\":{p},\"s\":{render_s:.6},\"pt\":[{:.3},{:.3}],\"px\":[{},{}]}}",
                    out.w_pt, out.h_pt, out.w_px, out.h_px
                );
                emit_arena_line(&line);

                let ppm_path = format!("{prefix}_p{p}.ppm");
                if let Ok(mut f) = std::fs::File::create(&ppm_path) {
                    let hdr = format!("P6\n{} {}\n255\n", out.w_px, out.h_px);
                    let _ = f.write_all(hdr.as_bytes());
                    let _ = f.write_all(&out.rgb24);
                }
            }
            Err(err) => {
                let msg = format!("{err}");
                emit_arena_error("pagina", Some(p), &msg);
                failed = true;
            }
        }
    }

    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn print_err_exit(err: PdfError) -> ExitCode {
    let mut out = OutBuf::new(STDERR_FD);
    out.push_str("zpdf: ");
    out.push_err(err);
    out.push_str("\n");
    out.flush();
    ExitCode::from(1)
}

fn main() -> ExitCode {
    let mut args = std::env::args_os();
    let _prog = args.next();

    let Some(arg1) = args.next() else {
        print_usage();
        return ExitCode::from(1);
    };

    if let Some(arg2) = args.next() {
        // PDF Arena standard protocol: `jina file.pdf LADO_PX PREFIJO PAGINA...` (no flag).
        if !arg1.to_string_lossy().starts_with("--") {
            let pages: Vec<std::ffi::OsString> = args.collect();
            if pages.len() < 2 {
                print_usage();
                return ExitCode::from(1);
            }
            return run_arena_cli(&arg1, &arg2, &pages[0], &pages[1..]);
        }
        if arg1 == "--arena" {
            let Some(lado_os) = args.next() else {
                print_usage();
                return ExitCode::from(1);
            };
            let Some(prefix_os) = args.next() else {
                print_usage();
                return ExitCode::from(1);
            };
            let pages: Vec<std::ffi::OsString> = args.collect();
            if pages.is_empty() {
                print_usage();
                return ExitCode::from(1);
            }
            return run_arena_cli(&arg2, &lado_os, &prefix_os, &pages);
        }
        #[cfg(feature = "bench")]
        if arg1 == "--bench-file" {
            let query_os = args.next();
            if args.next().is_some() {
                print_usage();
                return ExitCode::from(1);
            }
            let query = match query_os.as_ref().map(|s| s.to_str()) {
                Some(Some(q)) => q,
                Some(None) => return print_err_exit(PdfError::InvalidPath),
                None => "the",
            };
            return match bench_file(std::path::Path::new(&arg2), query) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => print_err_exit(err),
            };
        }
        if args.next().is_some() || arg1 != "--inspect" {
            print_usage();
            return ExitCode::from(1);
        }
        let res = match arg2.to_str() {
            Some(path) => inspect_file(path),
            None => Err(PdfError::InvalidPath),
        };
        return match res {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => print_err_exit(err),
        };
    }

    #[cfg(feature = "bench")]
    if arg1 == "--self-bench" {
        return match run_self_bench() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => print_err_exit(err),
        };
    }

    if arg1.as_bytes().starts_with(b"-") {
        print_usage();
        return ExitCode::from(1);
    }

    match zpdf::viewer::run_viewer(&arg1) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => print_err_exit(err),
    }
}
