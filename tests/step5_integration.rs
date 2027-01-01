use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use zpdf::mmap::MmapFile;
#[cfg(target_os = "linux")]
use zpdf::sys::{self, POLLIN};
use zpdf::viewer::{InputMode, ViewerEngine};
#[cfg(target_os = "linux")]
use zpdf::wayland::WaylandWindow;
use zpdf::window::{Key, Modifiers, WindowEvent};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII temporary PDF file deleted automatically on drop.
struct TempPdf {
    path: PathBuf,
}

impl TempPdf {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zpdf_step5_{name}_{pid}_{seq}.pdf"));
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

/// RAII file descriptor guard for mock compositor threads.
#[cfg(target_os = "linux")]
struct FdGuard(i32);

#[cfg(target_os = "linux")]
impl Drop for FdGuard {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an exclusively owned open fd.
            let _ = unsafe { sys::close_fd(self.0) };
        }
    }
}

fn push_xref_entry(buf: &mut Vec<u8>, field1: u64, generation: u16, kind: char) {
    let row = format!("{field1:010} {generation:05} {kind} \n");
    debug_assert_eq!(row.len(), 20);
    buf.extend_from_slice(row.as_bytes());
}

fn build_pdf_from_page_streams(page_streams: &[&[u8]]) -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");

    let n = page_streams.len();
    let font_id = 3 + n * 2;
    let mut offsets = vec![0u64; font_id + 1];

    offsets[1] = pdf.len() as u64;
    let _ = writeln!(pdf, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj");

    offsets[2] = pdf.len() as u64;
    let mut kids = String::new();
    for i in 0..n {
        if i > 0 {
            kids.push(' ');
        }
        let page_id = 3 + i * 2;
        kids.push_str(&format!("{page_id} 0 R"));
    }
    let _ = writeln!(
        pdf,
        "2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {n} >>\nendobj"
    );

    for (i, stream) in page_streams.iter().enumerate() {
        let page_id = 3 + i * 2;
        let stream_id = page_id + 1;
        offsets[page_id] = pdf.len() as u64;
        let _ = writeln!(
            pdf,
            "{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {stream_id} 0 R >>\nendobj"
        );

        offsets[stream_id] = pdf.len() as u64;
        let _ = write!(
            pdf,
            "{stream_id} 0 obj\n<< /Length {} >>\nstream\n",
            stream.len()
        );
        pdf.extend_from_slice(stream);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }

    offsets[font_id] = pdf.len() as u64;
    let _ = writeln!(
        pdf,
        "{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj"
    );

    let xref_off = pdf.len();
    let size = font_id + 1;
    let _ = writeln!(pdf, "xref\n0 {size}");
    push_xref_entry(&mut pdf, 0, 65535, 'f');
    for &off in &offsets[1..] {
        push_xref_entry(&mut pdf, off, 0, 'n');
    }
    let _ = write!(
        pdf,
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n"
    );
    pdf
}

// ---------------------------------------------------------------------------
// Test 1: Navigation, Zoom, Page Jump, AVX2 Search & Highlight from Disk
// ---------------------------------------------------------------------------

#[test]
fn viewer_navigation_zoom_search_and_page_jump_from_disk() {
    let p0 = b"0.2 0.4 0.8 rg 72 600 120 40 re f BT /F1 18 Tf 0 0 0 rg 72 700 Td (PageOne) Tj ET";
    let p1 = b"0.8 0.2 0.3 rg 72 560 120 40 re f BT /F1 18 Tf 0 0 0 rg 72 680 Td (PageTwo) Tj ET";
    let p2 =
        b"0.2 0.7 0.3 rg 72 420 140 40 re f BT /F1 18 Tf 0 0 0 rg 72 500 Td (TargetWord) Tj ET";
    let p3 = b"0.6 0.3 0.7 rg 72 580 120 40 re f BT /F1 18 Tf 0 0 0 rg 72 640 Td (PageFour) Tj ET";

    let pdf_bytes = build_pdf_from_page_streams(&[p0, p1, p2, p3]);
    let tmp = TempPdf::new("nav_zoom_search_jump", &pdf_bytes);

    let mut engine = ViewerEngine::open(tmp.path(), 1280, 720, true).expect("ViewerEngine::open");
    assert_eq!(engine.page_count(), 4);
    assert_eq!(engine.current_page(), 0);

    let mut fb = vec![0u32; 1280 * 720];
    let st0 = engine.composite_frame(&mut fb, 1280, 720);
    assert!(st0.tiles_drawn > 0);
    assert!(st0.rss_kb > 0);

    // `j` / `k` scroll changes `scroll_y`.
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'j'),
        mods: Modifiers::default(),
    }));
    let sy_after_j = engine.scroll().1;
    assert!(sy_after_j > 0.0, "expected scroll_y > 0 after j");

    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'k'),
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.scroll().1, 0.0);

    // `+` / `-` / `0` zoom.
    let z0 = engine.zoom();
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Plus,
        mods: Modifiers::default(),
    }));
    assert!(engine.zoom() > z0);

    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Minus,
        mods: Modifiers::default(),
    }));
    assert!((engine.zoom() - 1.0).abs() < 1e-5);

    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Plus,
        mods: Modifiers::default(),
    }));
    assert!(engine.zoom() > 1.0);
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'0'),
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.zoom(), 1.0);

    // `g`, `'3'`, `Enter` page jump -> page index 2.
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'g'),
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.input_mode(), InputMode::PageJump);
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'3'),
        mods: Modifiers::default(),
    }));
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Enter,
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.input_mode(), InputMode::Normal);
    assert_eq!(engine.current_page(), 2);

    // Reset back to page 0 before searching so search proves page navigation too.
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Home,
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.current_page(), 0);

    // `Ctrl+F`, "TargetWord", `Enter` -> 1 match on page 2.
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'f'),
        mods: Modifiers {
            ctrl: true,
            shift: false,
            alt: false,
        },
    }));
    assert_eq!(engine.input_mode(), InputMode::Search);
    for &ch in b"TargetWord" {
        assert!(engine.handle_event(WindowEvent::KeyDown {
            key: Key::Char(ch),
            mods: Modifiers::default(),
        }));
    }
    assert!(engine.handle_event(WindowEvent::KeyDown {
        key: Key::Enter,
        mods: Modifiers::default(),
    }));
    assert_eq!(engine.input_mode(), InputMode::Normal);
    assert_eq!(engine.search_matches().len(), 1);
    assert_eq!(engine.search_matches()[0].page, 2);
    assert_eq!(engine.current_page(), 2);

    // Composite frame and verify yellow search highlight tint pixels in BGRA framebuffer.
    let _ = engine.composite_frame(&mut fb, 1280, 720);
    let yellow_pixels = fb
        .iter()
        .filter(|&&px| {
            let [b, g, r, a] = px.to_le_bytes();
            a == 0xFF && r >= g && g > b && b <= 180 && r >= 90
        })
        .count();
    assert!(
        yellow_pixels > 0,
        "expected yellow search highlight pixels in 1280x720 BGRA framebuffer"
    );

    // Allow background prefetch worker a brief tick, then `q` quits and `Drop` joins cleanly.
    thread::sleep(Duration::from_millis(10));
    assert!(!engine.handle_event(WindowEvent::KeyDown {
        key: Key::Char(b'q'),
        mods: Modifiers::default(),
    }));
    drop(engine);
}

// ---------------------------------------------------------------------------
// Test 2: Mock Wayland Compositor End-to-End Present + Input
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod wayland_mock {
    use super::*;

    const WL_DISPLAY_ID: u32 = 1;
    const WL_REGISTRY_ID: u32 = 2;

    const WL_DISPLAY_SYNC: u16 = 0;
    const WL_DISPLAY_GET_REGISTRY: u16 = 1;
    const WL_REGISTRY_BIND: u16 = 0;
    const WL_COMPOSITOR_CREATE_SURFACE: u16 = 0;
    const WL_SHM_CREATE_POOL: u16 = 0;
    const WL_SHM_POOL_CREATE_BUFFER: u16 = 0;
    const WL_SURFACE_ATTACH: u16 = 1;
    const WL_SURFACE_COMMIT: u16 = 6;
    const WL_SURFACE_DAMAGE_BUFFER: u16 = 9;
    const XDG_WM_BASE_GET_XDG_SURFACE: u16 = 2;
    const XDG_WM_BASE_PONG: u16 = 3;
    const XDG_SURFACE_GET_TOPLEVEL: u16 = 1;
    const XDG_SURFACE_ACK_CONFIGURE: u16 = 4;
    const XDG_TOPLEVEL_SET_TITLE: u16 = 2;
    const WL_SEAT_GET_KEYBOARD: u16 = 1;

    const WL_REGISTRY_EVENT_GLOBAL: u16 = 0;
    const WL_CALLBACK_EVENT_DONE: u16 = 0;
    const XDG_WM_BASE_EVENT_PING: u16 = 0;
    const XDG_SURFACE_EVENT_CONFIGURE: u16 = 0;
    const XDG_TOPLEVEL_EVENT_CLOSE: u16 = 1;
    const WL_SEAT_EVENT_CAPABILITIES: u16 = 0;
    const WL_KEYBOARD_EVENT_KEY: u16 = 3;
    const WL_BUFFER_EVENT_RELEASE: u16 = 0;

    fn push_words(buf: &mut Vec<u8>, obj_id: u32, opcode: u16, args: &[u32]) {
        let total_size = 8 + args.len() * 4;
        buf.reserve(total_size);
        buf.extend_from_slice(&obj_id.to_le_bytes());
        buf.extend_from_slice(&(((total_size as u32) << 16) | u32::from(opcode)).to_le_bytes());
        for &w in args {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn push_global_event(buf: &mut Vec<u8>, name: u32, iface: &[u8], version: u32) {
        let str_len_nul = iface.len() + 1;
        let str_padded = (str_len_nul + 3) & !3;
        let total_size = 8 + 4 + 4 + str_padded + 4;
        buf.extend_from_slice(&WL_REGISTRY_ID.to_le_bytes());
        buf.extend_from_slice(
            &(((total_size as u32) << 16) | u32::from(WL_REGISTRY_EVENT_GLOBAL)).to_le_bytes(),
        );
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&(str_len_nul as u32).to_le_bytes());
        buf.extend_from_slice(iface);
        buf.push(0);
        for _ in 0..(str_padded - str_len_nul) {
            buf.push(0);
        }
        buf.extend_from_slice(&version.to_le_bytes());
    }

    fn read_u32(data: &[u8], off: &mut usize) -> u32 {
        let val = u32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
        *off += 4;
        val
    }

    fn read_i32(data: &[u8], off: &mut usize) -> i32 {
        read_u32(data, off) as i32
    }

    fn read_str<'a>(data: &'a [u8], off: &mut usize) -> &'a [u8] {
        let len_incl_nul = read_u32(data, off) as usize;
        assert!(len_incl_nul > 0);
        let padded = (len_incl_nul + 3) & !3;
        let s = &data[*off..*off + len_incl_nul - 1];
        *off += padded;
        s
    }

    fn srv_send_all(fd: i32, mut data: &[u8]) {
        while !data.is_empty() {
            // SAFETY: `fd` is a valid open socket owned by the mock compositor thread.
            let n = unsafe { sys::send_bytes_with_fd(fd, data, None) }.expect("srv send");
            assert!(n > 0);
            data = &data[n..];
        }
    }

    fn srv_next_msg(fd: i32, rx: &mut Vec<u8>, fds: &mut Vec<i32>) -> (u32, u16, Vec<u8>) {
        loop {
            if rx.len() >= 8 {
                let obj_id = u32::from_le_bytes([rx[0], rx[1], rx[2], rx[3]]);
                let hdr = u32::from_le_bytes([rx[4], rx[5], rx[6], rx[7]]);
                let size = (hdr >> 16) as usize;
                let op = (hdr & 0xFFFF) as u16;
                assert!(size >= 8 && (size & 3) == 0);
                if rx.len() >= size {
                    let payload = rx[8..size].to_vec();
                    rx.drain(..size);
                    return (obj_id, op, payload);
                }
            }

            // SAFETY: `fd` is a valid open socket owned by the mock compositor thread.
            let rev = unsafe { sys::poll_fd(fd, POLLIN, 2000) }.expect("srv poll");
            assert_ne!(
                rev & POLLIN,
                0,
                "mock compositor timed out waiting for client"
            );

            let mut tmp = [0u8; 4096];
            // SAFETY: `fd` is a valid open socket and `tmp` is a writable stack buffer.
            if let Some((n, opt_fd)) =
                unsafe { sys::recv_bytes_with_fd(fd, &mut tmp) }.expect("srv recvmsg")
            {
                assert!(n > 0, "mock compositor saw unexpected EOF");
                rx.extend_from_slice(&tmp[..n]);
                if let Some(passed) = opt_fd {
                    fds.push(passed);
                }
            }
        }
    }

    #[test]
    fn wayland_mock_compositor_end_to_end_present_and_input() {
        let page_stream = b"0.15 0.35 0.85 rg 16 620 140 140 re f \
                        0.90 0.25 0.20 rg 90 560 110 80 re f \
                        BT /F1 18 Tf 0 0 0 rg 24 720 Td (WaylandTest) Tj ET";
        let pdf_bytes = build_pdf_from_page_streams(&[page_stream]);
        let tmp = TempPdf::new("wayland_e2e", &pdf_bytes);

        let (client_fd, server_fd) = sys::unix_socketpair(true).expect("unix_socketpair");

        let server = thread::spawn(move || {
            let _srv_guard = FdGuard(server_fd);
            let mut rx = Vec::new();
            let mut got_fds = Vec::new();

            // 1. Handshake: get_registry + sync.
            let (obj0, op0, p0) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            assert_eq!((obj0, op0), (WL_DISPLAY_ID, WL_DISPLAY_GET_REGISTRY));
            let mut off = 0;
            let reg_id = read_u32(&p0, &mut off);
            assert_eq!(reg_id, WL_REGISTRY_ID);

            let (obj1, op1, p1) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            assert_eq!((obj1, op1), (WL_DISPLAY_ID, WL_DISPLAY_SYNC));
            off = 0;
            let sync_cb_id = read_u32(&p1, &mut off);

            let mut out = Vec::new();
            push_global_event(&mut out, 1, b"wl_compositor", 4);
            push_global_event(&mut out, 2, b"wl_shm", 1);
            push_global_event(&mut out, 3, b"xdg_wm_base", 1);
            push_global_event(&mut out, 4, b"wl_seat", 5);
            push_words(&mut out, sync_cb_id, WL_CALLBACK_EVENT_DONE, &[0]);
            srv_send_all(server_fd, &out);

            // 2. Expect bindings + surface/xdg/shm creation + initial commit.
            let mut compositor_id = 0u32;
            let mut shm_id = 0u32;
            let mut xdg_wm_base_id = 0u32;
            let mut seat_id = 0u32;
            let mut surface_id = 0u32;
            let mut xdg_surface_id = 0u32;
            let mut xdg_toplevel_id = 0u32;
            let mut pool_id = 0u32;
            let mut buf0_id = 0u32;
            let mut got_title = false;

            loop {
                let (obj, op, payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                let mut o = 0;
                if obj == WL_REGISTRY_ID && op == WL_REGISTRY_BIND {
                    let _name = read_u32(&payload, &mut o);
                    let iface = read_str(&payload, &mut o);
                    let _ver = read_u32(&payload, &mut o);
                    let new_id = read_u32(&payload, &mut o);
                    match iface {
                        b"wl_compositor" => compositor_id = new_id,
                        b"wl_shm" => shm_id = new_id,
                        b"xdg_wm_base" => xdg_wm_base_id = new_id,
                        b"wl_seat" => seat_id = new_id,
                        other => panic!("unexpected bind {:?}", String::from_utf8_lossy(other)),
                    }
                } else if obj == compositor_id && op == WL_COMPOSITOR_CREATE_SURFACE {
                    surface_id = read_u32(&payload, &mut o);
                } else if obj == xdg_wm_base_id && op == XDG_WM_BASE_GET_XDG_SURFACE {
                    xdg_surface_id = read_u32(&payload, &mut o);
                } else if obj == xdg_surface_id && op == XDG_SURFACE_GET_TOPLEVEL {
                    xdg_toplevel_id = read_u32(&payload, &mut o);
                } else if obj == xdg_toplevel_id && op == XDG_TOPLEVEL_SET_TITLE {
                    assert_eq!(read_str(&payload, &mut o), b"zpdf-test");
                    got_title = true;
                } else if obj == shm_id && op == WL_SHM_CREATE_POOL {
                    pool_id = read_u32(&payload, &mut o);
                    let size = read_i32(&payload, &mut o);
                    assert_eq!(size, 256 * 256 * 4 * 2);
                } else if obj == pool_id && op == WL_SHM_POOL_CREATE_BUFFER {
                    let id = read_u32(&payload, &mut o);
                    if buf0_id == 0 {
                        buf0_id = id;
                    }
                } else if obj == surface_id && op == WL_SURFACE_COMMIT {
                    break;
                }
            }

            assert!(got_title);
            assert_eq!(got_fds.len(), 1, "expected SCM_RIGHTS shm memfd");
            let shm_fd_guard = FdGuard(got_fds.pop().unwrap());

            // 3. Send ping, configure, and seat capabilities (keyboard only = 2).
            out.clear();
            push_words(&mut out, xdg_wm_base_id, XDG_WM_BASE_EVENT_PING, &[11]);
            push_words(&mut out, xdg_surface_id, XDG_SURFACE_EVENT_CONFIGURE, &[22]);
            push_words(&mut out, seat_id, WL_SEAT_EVENT_CAPABILITIES, &[2]);
            srv_send_all(server_fd, &out);

            // 4. Expect pong, ack_configure, get_keyboard, attach, damage_buffer, commit.
            let mut got_pong = false;
            let mut got_ack = false;
            let mut keyboard_id = 0u32;
            let mut got_attach = false;
            let mut got_damage_buffer = false;

            loop {
                let (obj, op, payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                let mut o = 0;
                if obj == xdg_wm_base_id && op == XDG_WM_BASE_PONG {
                    assert_eq!(read_u32(&payload, &mut o), 11);
                    got_pong = true;
                } else if obj == xdg_surface_id && op == XDG_SURFACE_ACK_CONFIGURE {
                    assert_eq!(read_u32(&payload, &mut o), 22);
                    got_ack = true;
                } else if obj == seat_id && op == WL_SEAT_GET_KEYBOARD {
                    keyboard_id = read_u32(&payload, &mut o);
                } else if obj == surface_id && op == WL_SURFACE_ATTACH {
                    assert_eq!(read_u32(&payload, &mut o), buf0_id);
                    got_attach = true;
                } else if obj == surface_id && op == WL_SURFACE_DAMAGE_BUFFER {
                    assert_eq!(read_i32(&payload, &mut o), 0);
                    assert_eq!(read_i32(&payload, &mut o), 0);
                    assert_eq!(read_i32(&payload, &mut o), 256);
                    assert_eq!(read_i32(&payload, &mut o), 256);
                    got_damage_buffer = true;
                } else if obj == surface_id && op == WL_SURFACE_COMMIT {
                    break;
                }
            }

            assert!(got_pong && got_ack && keyboard_id != 0);
            assert!(got_attach && got_damage_buffer);

            // Verify the SCM_RIGHTS memfd contains rendered non-zero (and non-uniform-white) pixels.
            let shm_bytes = 256 * 256 * 4 * 2;
            // SAFETY: `shm_fd_guard.0` is a valid memfd of size `shm_bytes`.
            let mapped = unsafe { sys::mmap_file_ro(shm_bytes, shm_fd_guard.0) }.expect("mmap shm");
            // SAFETY: `mapped` covers `shm_bytes` bytes (4-byte aligned, 256*256 u32s in slot 0).
            let buf0_pixels =
                unsafe { core::slice::from_raw_parts(mapped.as_ptr().cast::<u32>(), 256 * 256) };
            let non_zero = buf0_pixels.iter().filter(|&&px| px != 0).count();
            let colored = buf0_pixels
                .iter()
                .filter(|&&px| px != 0 && px != 0xFFFF_FFFF)
                .count();
            assert_eq!(non_zero, 256 * 256, "expected full 256x256 XRGB frame");
            assert!(colored > 1000, "expected rendered PDF pixels in shm memfd");
            // SAFETY: `mapped` was mapped above and `buf0_pixels` is no longer used.
            unsafe { sys::munmap_region(mapped, shm_bytes) }.expect("munmap shm");

            // 5. Send buffer.release, keyboard.key(36 = 'j', pressed=1), and xdg_toplevel.close.
            out.clear();
            push_words(&mut out, buf0_id, WL_BUFFER_EVENT_RELEASE, &[]);
            push_words(
                &mut out,
                keyboard_id,
                WL_KEYBOARD_EVENT_KEY,
                &[1, 50, 36, 1],
            );
            push_words(&mut out, xdg_toplevel_id, XDG_TOPLEVEL_EVENT_CLOSE, &[]);
            srv_send_all(server_fd, &out);

            // Brief bounded wait for client teardown before closing server_fd.
            // SAFETY: `server_fd` is a valid open socket owned by this thread.
            let _ = unsafe { sys::poll_fd(server_fd, POLLIN, 200) };
        });

        let mut win =
            WaylandWindow::connect_fd(client_fd, 256, 256, "zpdf-test").expect("connect_fd");
        assert_eq!(win.size(), (256, 256));

        let mmap_file = MmapFile::open(tmp.path()).expect("MmapFile::open");
        let mut engine = ViewerEngine::from_mmap(mmap_file, 256, 256, false).expect("from_mmap");
        let stats = engine.composite_frame(win.framebuffer_mut(), 256, 256);
        assert!(stats.tiles_drawn > 0);

        win.present_dirty(&[[0, 0, 256, 256]])
            .expect("present_dirty");

        let mut events = Vec::new();
        for _ in 0..10 {
            if events.len() >= 2 {
                break;
            }
            win.poll_events(200, &mut events).expect("poll_events");
        }

        assert_eq!(
            events,
            vec![
                WindowEvent::KeyDown {
                    key: Key::Char(b'j'),
                    mods: Modifiers::default(),
                },
                WindowEvent::Close,
            ]
        );

        drop(win);
        server.join().expect("mock compositor thread panicked");
    }
} // mod wayland_mock

// ---------------------------------------------------------------------------
// Test 3: Continuous Pan 180Hz (< 5.5 ms avg in release) & RSS Check
// ---------------------------------------------------------------------------

#[test]
fn viewer_continuous_pan_180hz_under_5_5ms_and_rss() {
    let mut stream = Vec::with_capacity(2048);
    for i in 0..8 {
        let x = 48 + i * 64;
        let y = 140 + (i % 3) * 180;
        let _ = writeln!(
            stream,
            "0.25 0.55 0.85 rg {x} {y} 48 36 re f \
             0.1 0.2 0.4 RG 1.5 w {x} {y} m {x1} {y1} {x2} {y2} {x3} {y3} c S \
             BT /F1 14 Tf 0 0 0 rg 1 0 0 1 {x} {yt} Tm (zpdf pan test {i}) Tj ET",
            x1 = x + 16,
            y1 = y + 48,
            x2 = x + 36,
            y2 = y - 14,
            x3 = x + 52,
            y3 = y + 32,
            yt = y + 14,
        );
    }
    let pdf_bytes = build_pdf_from_page_streams(&[&stream]);
    let tmp = TempPdf::new("pan_180hz", &pdf_bytes);

    let mut engine = ViewerEngine::open(tmp.path(), 1280, 720, false).expect("ViewerEngine::open");
    let mut fb = vec![0u32; 1280 * 720];

    // Warm TileCache across initial viewport (including bottom tiles within 72px scroll).
    let warm0 = engine.composite_frame(&mut fb, 1280, 720);
    assert!(warm0.tiles_drawn > 0);
    let _ = engine.handle_event(WindowEvent::Scroll {
        dx: 0.0,
        dy: -1.5,
        mods: Modifiers::default(),
    });
    let _ = engine.composite_frame(&mut fb, 1280, 720);
    let _ = engine.handle_event(WindowEvent::Scroll {
        dx: 0.0,
        dy: 1.5,
        mods: Modifiers::default(),
    });

    const PAN_FRAMES: usize = 30;
    let t0 = Instant::now();
    let mut last_stats = warm0;
    for i in 0..PAN_FRAMES {
        let dir = if i < 15 { -1.0 } else { 1.0 };
        let _ = engine.handle_event(WindowEvent::Scroll {
            dx: dir * 0.125,
            dy: dir * 0.0625,
            mods: Modifiers::default(),
        });
        last_stats = engine.composite_frame(&mut fb, 1280, 720);
    }
    let elapsed = t0.elapsed();
    let avg_ms = elapsed.as_secs_f64() * 1000.0 / (PAN_FRAMES as f64);

    eprintln!(
        "viewer_continuous_pan_180hz_under_5_5ms_and_rss: frames={PAN_FRAMES} avg_ms={avg_ms:.3} rss_kb={} hits={} misses={}",
        last_stats.rss_kb, last_stats.cache_hits, last_stats.cache_misses
    );

    assert!(last_stats.rss_kb > 0);
    assert!(last_stats.cache_hits > warm0.cache_hits);

    #[cfg(not(debug_assertions))]
    assert!(
        avg_ms < 5.5,
        "expected continuous pan avg < 5.5 ms (180 Hz), got {avg_ms:.3} ms"
    );
}
