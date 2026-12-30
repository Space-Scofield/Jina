use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use zpdf::arena::{CACHE_LINE_SIZE, PageArena};
use zpdf::mmap::MmapFile;
use zpdf::pdf::{ObjKind, ObjRef, XRefTable};
use zpdf::spsc;
use zpdf::sys::{pin_current_thread_to_core, rdtsc_end, rdtsc_start};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII temporary PDF file deleted automatically on drop.
struct TempPdf {
    path: PathBuf,
}

impl TempPdf {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_step1_{name}_{pid}_{seq}.pdf"));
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

#[test]
fn traditional_pdf_multi_subsection_from_disk() {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let off1 = pdf.len() as u64;
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let off2 = pdf.len() as u64;
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 0 /Kids [] >>\nendobj\n");
    let off5 = pdf.len() as u64;
    pdf.extend_from_slice(b"5 3 obj\n<< /Title (zpdf step1 test) >>\nendobj\n");
    let off6 = pdf.len() as u64;
    pdf.extend_from_slice(b"6 1 obj\n<< /Producer (zpdf) >>\nendobj\n");

    let xref_off = pdf.len();
    pdf.extend_from_slice(b"xref\n0 3\n");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    push_xref_entry(&mut pdf, off1, 0, 'n');
    push_xref_entry(&mut pdf, off2, 0, 'n');
    pdf.extend_from_slice(b"5 2\n");
    push_xref_entry(&mut pdf, off5, 3, 'n');
    push_xref_entry(&mut pdf, off6, 1, 'n');

    writeln!(
        pdf,
        "trailer\n<< /Size 7 /Root 1 0 R /Info 5 3 R /ID [<0123456789ABCDEF> <FEDCBA9876543210>] >>\nstartxref\n{xref_off}\n%%EOF"
    )
    .expect("write trailer");

    let tmp = TempPdf::new("traditional_multi", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    assert!(!mapped.is_empty());
    assert_eq!(mapped.len(), pdf.len());
    mapped
        .advise_willneed(0, mapped.len())
        .expect("advise willneed");

    let table = XRefTable::parse_mmap(&mapped).expect("parse traditional xref");
    assert_eq!(table.version, (1, 7));
    assert_eq!(table.sections_parsed, 1);
    assert_eq!(table.len(), 7);
    assert_eq!(table.in_use_count(), 4);
    assert_eq!(table.compressed_count(), 0);

    assert_eq!(table.trailer.size, 7);
    assert_eq!(
        table.trailer.root,
        Some(ObjRef {
            num: 1,
            generation: 0
        })
    );
    assert_eq!(
        table.trailer.info,
        Some(ObjRef {
            num: 5,
            generation: 3
        })
    );
    assert_eq!(table.trailer.encrypt, None);
    assert_eq!(table.trailer.prev, None);
    assert_eq!(table.trailer.xref_stm, None);

    let id = table.trailer.id.expect("trailer /ID");
    assert_eq!(
        id[0].as_bytes(mapped.as_bytes()),
        Some(b"<0123456789ABCDEF>".as_slice())
    );
    assert_eq!(
        id[1].as_bytes(mapped.as_bytes()),
        Some(b"<FEDCBA9876543210>".as_slice())
    );

    let e0 = table.get(0).expect("obj 0");
    assert!(e0.is_free() && !e0.is_unset());
    assert_eq!(e0.kind(), ObjKind::Free);
    assert_eq!(e0.generation(), 65535);
    assert_eq!(e0.offset(), None);

    let e1 = table.get(1).expect("obj 1");
    assert!(e1.is_in_use());
    assert_eq!(e1.kind(), ObjKind::InUse);
    assert_eq!(e1.offset(), Some(off1));
    assert_eq!(e1.generation(), 0);

    let e2 = table.get(2).expect("obj 2");
    assert!(e2.is_in_use());
    assert_eq!(e2.offset(), Some(off2));
    assert_eq!(e2.generation(), 0);

    assert!(table.get(3).expect("obj 3").is_unset());
    assert!(table.get(4).expect("obj 4").is_unset());

    let e5 = table.get(5).expect("obj 5");
    assert!(e5.is_in_use());
    assert_eq!(e5.offset(), Some(off5));
    assert_eq!(e5.generation(), 3);

    let e6 = table.get(6).expect("obj 6");
    assert!(e6.is_in_use());
    assert_eq!(e6.offset(), Some(off6));
    assert_eq!(e6.generation(), 1);

    assert_eq!(table.get(7), None);
    mapped
        .advise_dontneed(0, mapped.len())
        .expect("advise dontneed");
}

#[test]
fn incremental_prev_update_and_deletion_from_disk() {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");

    let off1_rev1 = pdf.len() as u64;
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 3 0 R >>\nendobj\n");
    let off2_rev1 = pdf.len() as u64;
    pdf.extend_from_slice(b"2 0 obj\n<< /Temp true >>\nendobj\n");
    let off3_rev1 = pdf.len() as u64;
    pdf.extend_from_slice(b"3 0 obj\n<< /Type /Pages /Count 0 >>\nendobj\n");

    let xref1 = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    push_xref_entry(&mut pdf, off1_rev1, 0, 'n');
    push_xref_entry(&mut pdf, off2_rev1, 0, 'n');
    push_xref_entry(&mut pdf, off3_rev1, 0, 'n');
    writeln!(
        pdf,
        "trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref1}\n%%EOF"
    )
    .expect("write rev1 trailer");

    let off1_rev2 = pdf.len() as u64;
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 3 0 R /Updated true >>\nendobj\n");

    let xref2 = pdf.len();
    pdf.extend_from_slice(b"xref\n1 2\n");
    push_xref_entry(&mut pdf, off1_rev2, 0, 'n');
    push_xref_entry(&mut pdf, 0, 1, 'f');
    writeln!(
        pdf,
        "trailer\n<< /Size 4 /Root 1 0 R /Prev {xref1} >>\nstartxref\n{xref2}\n%%EOF"
    )
    .expect("write rev2 trailer");

    let tmp = TempPdf::new("incremental_prev", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let table = XRefTable::parse_mmap(&mapped).expect("parse incremental xref");

    assert_eq!(table.version, (1, 4));
    assert_eq!(table.sections_parsed, 2);
    assert_eq!(table.trailer.prev, Some(xref1 as u64));
    assert_eq!(table.in_use_count(), 2);

    let e1 = table.get(1).expect("obj 1");
    assert!(e1.is_in_use());
    assert_eq!(e1.offset(), Some(off1_rev2));
    assert_eq!(e1.generation(), 0);

    let e2 = table.get(2).expect("obj 2");
    assert!(e2.is_free() && !e2.is_unset());
    assert_eq!(e2.kind(), ObjKind::Free);
    assert_eq!(e2.offset(), None);
    assert_eq!(e2.generation(), 1);

    let e3 = table.get(3).expect("obj 3");
    assert!(e3.is_in_use());
    assert_eq!(e3.offset(), Some(off3_rev1));
    assert_eq!(e3.generation(), 0);
}

#[test]
fn hybrid_xref_stm_from_disk() {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");

    let off1 = pdf.len() as u64;
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let off4 = pdf.len() as u64;
    pdf.extend_from_slice(
        b"4 0 obj\n<< /Type /ObjStm /N 2 /First 0 >>\nstream\n\nendstream\nendobj\n",
    );

    // Compressed /FlateDecode XRef stream defining objects 2 and 3 as Type 2 inside /ObjStm 4.
    let raw_stm = [
        2u8, 0, 4, 0, // obj 2 -> obj_stm 4, idx 0
        2u8, 0, 4, 1, // obj 3 -> obj_stm 4, idx 1
    ];
    let compressed_stm = encode_zlib_stored(&raw_stm);

    let stm_off = pdf.len();
    write!(
        pdf,
        "5 0 obj\n<< /Type /XRef /Size 6 /W [1 2 1] /Index [2 2] /Filter /FlateDecode /Length {} >>\nstream\n",
        compressed_stm.len()
    )
    .expect("write xref stream header");
    pdf.extend_from_slice(&compressed_stm);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_off = pdf.len();
    pdf.extend_from_slice(b"xref\n0 2\n");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    push_xref_entry(&mut pdf, off1, 0, 'n');
    pdf.extend_from_slice(b"4 2\n");
    push_xref_entry(&mut pdf, off4, 0, 'n');
    push_xref_entry(&mut pdf, stm_off as u64, 0, 'n');
    writeln!(
        pdf,
        "trailer\n<< /Size 6 /Root 1 0 R /XRefStm {stm_off} >>\nstartxref\n{xref_off}\n%%EOF"
    )
    .expect("write hybrid trailer");

    let tmp = TempPdf::new("hybrid_xref_stm", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let table = XRefTable::parse_mmap(&mapped).expect("parse hybrid xref");

    assert_eq!(table.version, (1, 5));
    assert_eq!(table.sections_parsed, 2);
    assert_eq!(table.trailer.xref_stm, Some(stm_off as u64));
    assert_eq!(table.in_use_count(), 3);
    assert_eq!(table.compressed_count(), 2);

    assert!(table.get(0).expect("obj 0").is_free());
    assert_eq!(table.get(1).expect("obj 1").offset(), Some(off1));

    let e2 = table.get(2).expect("obj 2");
    assert!(e2.is_compressed());
    assert_eq!(e2.kind(), ObjKind::Compressed);
    assert_eq!(e2.compressed_location(), Some((4, 0)));
    assert_eq!(e2.offset(), None);

    let e3 = table.get(3).expect("obj 3");
    assert!(e3.is_compressed());
    assert_eq!(e3.kind(), ObjKind::Compressed);
    assert_eq!(e3.compressed_location(), Some((4, 1)));
    assert_eq!(e3.offset(), None);

    assert_eq!(table.get(4).expect("obj 4").offset(), Some(off4));
    assert_eq!(table.get(5).expect("obj 5").offset(), Some(stm_off as u64));
}

#[test]
fn compressed_xref_stream_flate_png_up_from_disk() {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.6\n");

    // /W [1 3 1] -> 5 bytes per row (/Columns 5) with PNG Up (/Predictor 12).
    let raw_entries: [u8; 30] = [
        0, 0x00, 0x00, 0x05, 255, // obj 0: Type 0 (free), next=5, gen=255
        1, 0x00, 0x00, 0x0F, 0, // obj 1: Type 1 (in-use), offset=15, gen=0
        1, 0x01, 0x23, 0x45, 7, // obj 2: Type 1 (in-use), offset=0x012345 (74565), gen=7
        2, 0x00, 0x00, 0x0A, 4, // obj 3: Type 2 (compressed), obj_stm=10, index=4
        2, 0x01, 0x00, 0x02, 19, // obj 4: Type 2 (compressed), obj_stm=65538, index=19
        0, 0x00, 0x00, 0x00, 2, // obj 5: Type 0 (free), next=0, gen=2
    ];
    let predicted = encode_png_up(&raw_entries, 5);
    let compressed = encode_zlib_stored(&predicted);

    let xref_off = pdf.len();
    write!(
        pdf,
        "6 0 obj\n<< /Type /XRef /Size 6 /W [1 3 1] /Root 1 0 R /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 5 >> /Length {} >>\nstream\n",
        compressed.len()
    )
    .expect("write xref stream header");
    pdf.extend_from_slice(&compressed);
    writeln!(pdf, "\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF")
        .expect("write xref stream footer");

    let tmp = TempPdf::new("flate_png_up", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open mapped PDF");
    let table = XRefTable::parse_mmap(&mapped).expect("parse flate PNG Up xref stream");

    assert_eq!(table.version, (1, 6));
    assert_eq!(table.sections_parsed, 1);
    assert_eq!(table.len(), 6);
    assert_eq!(table.in_use_count(), 2);
    assert_eq!(table.compressed_count(), 2);
    assert_eq!(
        table.trailer.root,
        Some(ObjRef {
            num: 1,
            generation: 0
        })
    );

    let e0 = table.get(0).expect("obj 0");
    assert!(e0.is_free() && !e0.is_unset());
    assert_eq!(e0.kind(), ObjKind::Free);
    assert_eq!(e0.generation(), 255);
    assert_eq!(e0.offset(), None);
    assert_eq!(e0.compressed_location(), None);

    let e1 = table.get(1).expect("obj 1");
    assert!(e1.is_in_use());
    assert_eq!(e1.kind(), ObjKind::InUse);
    assert_eq!(e1.offset(), Some(15));
    assert_eq!(e1.generation(), 0);
    assert_eq!(e1.compressed_location(), None);

    let e2 = table.get(2).expect("obj 2");
    assert!(e2.is_in_use());
    assert_eq!(e2.kind(), ObjKind::InUse);
    assert_eq!(e2.offset(), Some(0x01_2345));
    assert_eq!(e2.generation(), 7);
    assert_eq!(e2.compressed_location(), None);

    let e3 = table.get(3).expect("obj 3");
    assert!(e3.is_compressed());
    assert_eq!(e3.kind(), ObjKind::Compressed);
    assert_eq!(e3.compressed_location(), Some((10, 4)));
    assert_eq!(e3.offset(), None);
    assert_eq!(e3.generation(), 0);

    let e4 = table.get(4).expect("obj 4");
    assert!(e4.is_compressed());
    assert_eq!(e4.kind(), ObjKind::Compressed);
    assert_eq!(e4.compressed_location(), Some((65_538, 19)));
    assert_eq!(e4.offset(), None);
    assert_eq!(e4.generation(), 0);

    let e5 = table.get(5).expect("obj 5");
    assert!(e5.is_free() && !e5.is_unset());
    assert_eq!(e5.kind(), ObjKind::Free);
    assert_eq!(e5.generation(), 2);
    assert_eq!(e5.offset(), None);
}

#[test]
fn scale_10000_objects_mmap_under_5ms() {
    const OBJECT_COUNT: usize = 10_000;

    let mut pdf = Vec::with_capacity(640 * 1024);
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let mut offsets = Vec::with_capacity(OBJECT_COUNT);
    for obj_num in 1..=OBJECT_COUNT {
        offsets.push(pdf.len() as u64);
        if obj_num == 1 {
            pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        } else {
            writeln!(pdf, "{obj_num} 0 obj\n<< /Id {obj_num} >>\nendobj").expect("write object");
        }
    }

    let xref_off = pdf.len();
    writeln!(pdf, "xref\n0 {}", OBJECT_COUNT + 1).expect("write xref header");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    for &off in &offsets {
        push_xref_entry(&mut pdf, off, 0, 'n');
    }
    writeln!(
        pdf,
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF",
        OBJECT_COUNT + 1
    )
    .expect("write trailer");

    let tmp = TempPdf::new("scale_10k", &pdf);
    let mapped = MmapFile::open(tmp.path()).expect("open 10k PDF");

    let tsc_start = rdtsc_start();
    let t0 = Instant::now();
    let table = XRefTable::parse_mmap(&mapped).expect("parse 10k xref");
    let elapsed = t0.elapsed();
    let tsc_end = rdtsc_end();

    let cycles = tsc_end.wrapping_sub(tsc_start);
    let elapsed_us = elapsed.as_micros();
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    eprintln!(
        "scale_10000_objects_mmap_under_5ms: {elapsed_ms:.3} ms ({elapsed_us} us), {cycles} rdtsc cycles"
    );

    assert_eq!(table.len(), 10_001);
    assert_eq!(table.in_use_count(), 10_000);
    assert!(table.get(0).expect("obj 0").is_free());

    for &obj_num in &[1usize, 2, 100, 5_000, 5_001, 9_999, 10_000] {
        let entry = table.get(obj_num as u32).expect("spot-checked object");
        assert!(entry.is_in_use());
        assert_eq!(entry.offset(), Some(offsets[obj_num - 1]));
        assert_eq!(entry.generation(), 0);
    }

    #[cfg(not(debug_assertions))]
    assert!(
        elapsed < std::time::Duration::from_millis(5),
        "10,000-object parse took {elapsed_ms:.3} ms (expected < 5 ms)"
    );
}

#[test]
fn pinned_core_spsc_200k_stress() {
    const ITEM_COUNT: u64 = 200_000;
    let (mut prod, mut cons) = spsc::channel::<u64, 1024>();

    let producer = thread::spawn(move || {
        pin_current_thread_to_core(0).expect("pin producer thread to core 0");
        for i in 0..ITEM_COUNT {
            let mut val = i;
            while let Err(returned) = prod.try_push(val) {
                val = returned;
                core::hint::spin_loop();
            }
        }
    });

    let consumer = thread::spawn(move || {
        if pin_current_thread_to_core(1).is_err() {
            let _ = pin_current_thread_to_core(0);
        }
        let mut expected = 0u64;
        while expected < ITEM_COUNT {
            if let Some(val) = cons.try_pop() {
                assert_eq!(val, expected, "out-of-order SPSC value");
                expected += 1;
            } else {
                core::hint::spin_loop();
            }
        }
        assert_eq!(cons.try_pop(), None);
        expected
    });

    producer.join().expect("producer thread panicked");
    let count = consumer.join().expect("consumer thread panicked");
    assert_eq!(count, ITEM_COUNT);
}

#[test]
fn page_arena_10000_resets_and_alignment() {
    let mut arena = PageArena::new(16 * 1024).expect("allocate PageArena");
    assert!(arena.capacity() >= 16 * 1024);
    assert!(arena.capacity().is_multiple_of(4096));
    assert_eq!(arena.used(), 0);
    assert_eq!(arena.remaining(), arena.capacity());

    for cycle in 0..10_000u64 {
        let buf = arena.alloc_bytes_zeroed(73).expect("alloc_bytes_zeroed");
        let buf_start = buf.as_ptr() as usize;
        let buf_end = buf_start + buf.len();
        assert!(buf_start.is_multiple_of(CACHE_LINE_SIZE));
        assert!(buf.iter().all(|&b| b == 0));
        buf.fill(0xA5);

        let val = arena
            .alloc_val(cycle ^ 0xDEAD_BEEF_CAFE_BABE)
            .expect("alloc_val");
        let val_start = (val as *const u64) as usize;
        let val_end = val_start + core::mem::size_of::<u64>();
        assert!(val_start.is_multiple_of(CACHE_LINE_SIZE));
        assert!(val_start >= buf_end);

        let slice = arena
            .alloc_slice_fill(9, 0x5Au32)
            .expect("alloc_slice_fill");
        let slice_start = slice.as_ptr() as usize;
        let slice_end = slice_start + core::mem::size_of_val(slice);
        assert!(slice_start.is_multiple_of(CACHE_LINE_SIZE));
        assert!(slice_start >= val_end);
        assert!(slice.iter().all(|&x| x == 0x5A));

        let unzeroed = arena.alloc_bytes(33).expect("alloc_bytes");
        let unzeroed_start = unzeroed.as_ptr() as usize;
        assert!(unzeroed_start.is_multiple_of(CACHE_LINE_SIZE));
        assert!(unzeroed_start >= slice_end);
        unzeroed.fill(0x55);

        assert!(buf.iter().all(|&b| b == 0xA5));
        assert_eq!(*val, cycle ^ 0xDEAD_BEEF_CAFE_BABE);
        assert!(slice.iter().all(|&x| x == 0x5A));

        assert!(arena.used() > 0);
        assert_eq!(arena.used() + arena.remaining(), arena.capacity());

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), arena.capacity());
    }

    arena.release_pages().expect("release_pages");
    assert_eq!(arena.used(), 0);
    assert_eq!(arena.remaining(), arena.capacity());

    let post_release = arena.alloc_bytes(256).expect("post-release alloc_bytes");
    assert!((post_release.as_ptr() as usize).is_multiple_of(CACHE_LINE_SIZE));
    assert!(post_release.iter().all(|&b| b == 0));
}
