//! Zero-dependency raw X11 wire protocol client (`'l'` little-endian) over Unix sockets.

use std::os::unix::ffi::OsStrExt;
use std::time::Instant;

use crate::PdfError;
use crate::sys;
use crate::window::{Modifiers, WindowEvent, evdev_to_key};

const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;
const IO_TIMEOUT_MS: u64 = 2000;

const X11_EVENT_MASK: u32 = 0x0002_804D; // KeyPress | ButtonPress | ButtonRelease | PointerMotion | Exposure | StructureNotify
const CW_EVENT_MASK: u32 = 1 << 11;

const OP_CREATE_WINDOW: u8 = 1;
const OP_MAP_WINDOW: u8 = 8;
const OP_INTERN_ATOM: u8 = 16;
const OP_CHANGE_PROPERTY: u8 = 18;
const OP_CREATE_GC: u8 = 55;
const OP_PUT_IMAGE: u8 = 72;

const ATOM_ATOM: u32 = 4;
const ATOM_STRING: u32 = 31;
const ATOM_WM_NAME: u32 = 39;

const XAUTH_FAMILY_LOCAL: u16 = 256;
const XAUTH_FAMILY_WILD: u16 = 65535;

/// Raw X11 wire protocol window backed by a Unix domain socket and an `XRGB8888` pixel buffer.
pub struct X11Window {
    fd: i32,
    width: u32,
    height: u32,
    window_id: u32,
    gc_id: u32,
    root_depth: u8,
    max_request_len: u32,
    wm_delete_window: u32,
    fb: Vec<u32>,
    rx_buf: Vec<u8>,
    tx_buf: Vec<u8>,
}

struct OwnedFd(i32);

impl OwnedFd {
    fn into_raw(mut self) -> i32 {
        let fd = self.0;
        self.0 = -1;
        fd
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an open file descriptor owned exclusively by this guard.
            let _ = unsafe { sys::close_fd(self.0) };
            self.0 = -1;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SetupInfo {
    resource_id_base: u32,
    resource_id_mask: u32,
    max_request_len: u32,
    root_window: u32,
    root_visual: u32,
    root_depth: u8,
}

impl X11Window {
    /// Connects to the local X11 server from `$DISPLAY`, authenticates via `.Xauthority`,
    /// creates and maps a top-level window, and allocates the pixel framebuffer.
    #[inline(never)]
    pub fn connect(width: u32, height: u32, title: &str) -> Result<Self, PdfError> {
        let display_os = std::env::var_os("DISPLAY")
            .ok_or(PdfError::DisplayConnectionFailed("DISPLAY is not set"))?;
        let (display_num, path_buf, path_len) = parse_display(display_os.as_bytes())?;
        let sock_path = &path_buf[..path_len];

        let (auth_name, auth_name_len, auth_data, auth_data_len) = read_xauthority(display_num);

        let fd_guard = OwnedFd(
            sys::connect_unix_socket(sock_path, true)
                .map_err(|_| PdfError::DisplayConnectionFailed("failed to connect X11 socket"))?,
        );
        let fd = fd_guard.0;

        let setup =
            perform_handshake(fd, &auth_name[..auth_name_len], &auth_data[..auth_data_len])?;

        let shift = setup.resource_id_mask.trailing_zeros();
        let alloc_id = |seq: u32| -> u32 {
            setup.resource_id_base | ((seq.wrapping_shl(shift)) & setup.resource_id_mask)
        };
        let window_id = alloc_id(1);
        let gc_id = alloc_id(2);

        let w = width.clamp(1, u16::MAX as u32);
        let h = height.clamp(1, u16::MAX as u32);

        send_create_window(fd, window_id, &setup, w as u16, h as u16)?;
        send_create_gc(fd, gc_id, window_id)?;

        let mut rx_buf = Vec::with_capacity(4096);
        let wm_protocols = intern_atom(fd, b"WM_PROTOCOLS", &mut rx_buf)?;
        let wm_delete_window = intern_atom(fd, b"WM_DELETE_WINDOW", &mut rx_buf)?;

        let title_bytes = title.as_bytes();
        let title_cap = title_bytes.len().min(256);
        send_change_property(
            fd,
            window_id,
            ATOM_WM_NAME,
            ATOM_STRING,
            8,
            title_cap as u32,
            &title_bytes[..title_cap],
        )?;

        if wm_protocols != 0 && wm_delete_window != 0 {
            let delete_bytes = wm_delete_window.to_le_bytes();
            send_change_property(fd, window_id, wm_protocols, ATOM_ATOM, 32, 1, &delete_bytes)?;
        }

        send_map_window(fd, window_id)?;

        let pixel_count = (w as usize)
            .checked_mul(h as usize)
            .ok_or(PdfError::InvalidCapacity)?;

        Ok(Self {
            fd: fd_guard.into_raw(),
            width: w,
            height: h,
            window_id,
            gc_id,
            root_depth: setup.root_depth,
            max_request_len: setup.max_request_len,
            wm_delete_window,
            fb: vec![0u32; pixel_count],
            rx_buf,
            tx_buf: Vec::new(),
        })
    }

    /// Returns the current `(width, height)` of the window in pixels.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns mutable access to the `XRGB8888` pixel framebuffer (`width * height` pixels).
    #[inline]
    pub fn framebuffer_mut(&mut self) -> &mut [u32] {
        &mut self.fb
    }

    /// Uploads `dirty_rects` (`[x, y, w, h]`) via chunked `PutImage` requests, or blits the full
    /// framebuffer if `dirty_rects` is empty.
    #[inline(never)]
    pub fn present_dirty(&mut self, dirty_rects: &[[i32; 4]]) -> Result<(), PdfError> {
        let fd = self.fd;
        encode_put_image_chunks(
            &self.fb,
            self.width,
            self.height,
            self.window_id,
            self.gc_id,
            self.root_depth,
            self.max_request_len,
            dirty_rects,
            &mut self.tx_buf,
            |chunk| send_all(fd, chunk),
        )
    }

    /// Polls the X11 socket up to `timeout_ms` and appends decoded events to `out`.
    #[inline(never)]
    pub fn poll_events(
        &mut self,
        timeout_ms: i32,
        out: &mut Vec<WindowEvent>,
    ) -> Result<(), PdfError> {
        let mut eof = drain_socket_nonblock(self.fd, &mut self.rx_buf)?;

        if self.rx_buf.len() < 32 && timeout_ms != 0 && !eof {
            // SAFETY: `self.fd` is an open X11 socket owned by `self`.
            let revents = unsafe { sys::poll_fd(self.fd, sys::POLLIN, timeout_ms)? };
            if revents != 0 {
                eof = drain_socket_nonblock(self.fd, &mut self.rx_buf)?;
            }
        }

        let mut offset = 0usize;
        while self.rx_buf.len() - offset >= 32 {
            let pkt: &[u8; 32] = self.rx_buf[offset..offset + 32]
                .try_into()
                .map_err(|_| PdfError::ProtocolError("invalid event slice"))?;
            let ev_type = pkt[0] & 0x7F;

            // Replies (1) and GeGenericEvent (35) carry extra 4-byte words after the 32-byte header.
            if ev_type == 1 || ev_type == 35 {
                let extra_words = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
                let total = 32usize.saturating_add(extra_words.saturating_mul(4));
                if self.rx_buf.len() - offset < total {
                    break;
                }
                offset += total;
                continue;
            }

            offset += 32;
            if let Some(ev) = decode_event(pkt, self.wm_delete_window) {
                if let WindowEvent::Resize { width, height } = ev
                    && (width != self.width || height != self.height)
                {
                    let new_len = (width as usize)
                        .checked_mul(height as usize)
                        .ok_or(PdfError::InvalidCapacity)?;
                    self.fb.resize(new_len, 0);
                    self.width = width;
                    self.height = height;
                }
                out.push(ev);
            }
        }

        if offset > 0 {
            let rem = self.rx_buf.len() - offset;
            self.rx_buf.copy_within(offset.., 0);
            self.rx_buf.truncate(rem);
        }

        if eof && out.is_empty() {
            return Err(PdfError::ProtocolError("X11 server closed connection"));
        }

        Ok(())
    }
}

impl Drop for X11Window {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an open socket owned exclusively by `self`.
            let _ = unsafe { sys::close_fd(self.fd) };
            self.fd = -1;
        }
    }
}

#[inline]
const fn pad4(len: usize) -> usize {
    (4 - (len & 3)) & 3
}

/// Parses a local X11 `$DISPLAY` string (`:N`, `:N.S`, `unix:N`, `unix:N.S`) into
/// `(display_num, socket_path_buf, socket_path_len)`.
fn parse_display(display: &[u8]) -> Result<(u32, [u8; 108], usize), PdfError> {
    if display.is_empty() {
        return Err(PdfError::DisplayConnectionFailed("empty DISPLAY"));
    }

    let rest = if let Some(s) = display.strip_prefix(b"unix:") {
        s
    } else if let Some(s) = display.strip_prefix(b":") {
        s
    } else {
        return Err(PdfError::DisplayConnectionFailed(
            "remote DISPLAY is not supported",
        ));
    };

    if rest.is_empty() {
        return Err(PdfError::DisplayConnectionFailed(
            "missing X11 display number",
        ));
    }

    let (num_bytes, screen_opt) = match rest.iter().position(|&b| b == b'.') {
        Some(dot) => (&rest[..dot], Some(&rest[dot + 1..])),
        None => (rest, None),
    };

    if num_bytes.is_empty() || !num_bytes.iter().all(u8::is_ascii_digit) {
        return Err(PdfError::DisplayConnectionFailed(
            "invalid X11 display number",
        ));
    }

    if let Some(screen) = screen_opt
        && (screen.is_empty() || !screen.iter().all(u8::is_ascii_digit))
    {
        return Err(PdfError::DisplayConnectionFailed(
            "invalid X11 screen number",
        ));
    }

    let mut display_num = 0u32;
    for &b in num_bytes {
        display_num = display_num
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u32))
            .ok_or(PdfError::DisplayConnectionFailed("DISPLAY number overflow"))?;
    }

    let mut path = [0u8; 108];
    let prefix = b"/tmp/.X11-unix/X";
    path[..prefix.len()].copy_from_slice(prefix);
    let mut len = prefix.len();
    len += format_u32_ascii(display_num, &mut path[len..]);

    Ok((display_num, path, len))
}

fn format_u32_ascii(mut val: u32, dst: &mut [u8]) -> usize {
    let mut tmp = [0u8; 10];
    let mut idx = tmp.len();
    loop {
        idx -= 1;
        tmp[idx] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    let digits = &tmp[idx..];
    let n = digits.len().min(dst.len());
    dst[..n].copy_from_slice(&digits[..n]);
    n
}

#[inline(never)]
fn read_xauthority(display_num: u32) -> ([u8; 64], usize, [u8; 64], usize) {
    let empty = ([0u8; 64], 0, [0u8; 64], 0);
    let mut path_buf = [0u8; 4096];
    let path_len = if let Some(p) = std::env::var_os("XAUTHORITY") {
        let bytes = p.as_bytes();
        if bytes.is_empty() || bytes.len() >= path_buf.len() || bytes.contains(&0) {
            return empty;
        }
        path_buf[..bytes.len()].copy_from_slice(bytes);
        bytes.len()
    } else if let Some(home) = std::env::var_os("HOME") {
        let hbytes = home.as_bytes();
        let suffix = b"/.Xauthority";
        let total = hbytes.len().saturating_add(suffix.len());
        if hbytes.is_empty() || total >= path_buf.len() || hbytes.contains(&0) {
            return empty;
        }
        path_buf[..hbytes.len()].copy_from_slice(hbytes);
        path_buf[hbytes.len()..total].copy_from_slice(suffix);
        total
    } else {
        return empty;
    };
    path_buf[path_len] = 0;

    // SAFETY: `path_buf` is NUL-terminated at `path_len < path_buf.len()`.
    let Ok(fd) = (unsafe { sys::openat_readonly(path_buf.as_ptr()) }) else {
        return empty;
    };
    let _guard = OwnedFd(fd);

    let mut data = Vec::with_capacity(1024);
    let mut tmp = [0u8; 2048];
    while data.len() < 65536 {
        // SAFETY: `fd` is an open read-only file descriptor owned by `_guard`.
        match unsafe { sys::recv_bytes(fd, &mut tmp) } {
            Ok(Some(0)) | Err(_) => break,
            Ok(Some(n)) => data.extend_from_slice(&tmp[..n]),
            Ok(None) => break,
        }
    }

    parse_xauthority(&data, display_num).unwrap_or(empty)
}

/// Parses `.Xauthority` binary records and returns `(name, name_len, data, data_len)` for
/// the first matching `MIT-MAGIC-COOKIE-1` entry.
fn parse_xauthority(data: &[u8], display_num: u32) -> Option<([u8; 64], usize, [u8; 64], usize)> {
    let mut num_ascii = [0u8; 10];
    let num_ascii_len = format_u32_ascii(display_num, &mut num_ascii);
    let expected_num = &num_ascii[..num_ascii_len];

    let mut pos = 0usize;
    while pos < data.len() {
        let family = read_be_u16(data, &mut pos)?;
        let addr_len = read_be_u16(data, &mut pos)? as usize;
        let _addr = read_slice(data, &mut pos, addr_len)?;

        let num_len = read_be_u16(data, &mut pos)? as usize;
        let num = read_slice(data, &mut pos, num_len)?;

        let name_len = read_be_u16(data, &mut pos)? as usize;
        let name = read_slice(data, &mut pos, name_len)?;

        let auth_len = read_be_u16(data, &mut pos)? as usize;
        let auth_data = read_slice(data, &mut pos, auth_len)?;

        let family_ok = family == XAUTH_FAMILY_LOCAL || family == XAUTH_FAMILY_WILD;
        let num_ok = num.is_empty() || num == expected_num;
        let name_ok = name == b"MIT-MAGIC-COOKIE-1";

        if family_ok && num_ok && name_ok && name.len() <= 64 && auth_data.len() <= 64 {
            let mut out_name = [0u8; 64];
            let mut out_data = [0u8; 64];
            out_name[..name.len()].copy_from_slice(name);
            out_data[..auth_data.len()].copy_from_slice(auth_data);
            return Some((out_name, name.len(), out_data, auth_data.len()));
        }
    }

    None
}

#[inline]
fn read_be_u16(data: &[u8], pos: &mut usize) -> Option<u16> {
    let bytes = read_slice(data, pos, 2)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[inline]
fn read_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = pos.checked_add(len)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

#[inline(never)]
fn perform_handshake(fd: i32, auth_name: &[u8], auth_data: &[u8]) -> Result<SetupInfo, PdfError> {
    let name_pad = pad4(auth_name.len());
    let data_pad = pad4(auth_data.len());
    let total_len = 12 + auth_name.len() + name_pad + auth_data.len() + data_pad;
    let mut req = vec![0u8; total_len];

    req[0] = b'l';
    req[1] = 0;
    req[2..4].copy_from_slice(&11u16.to_le_bytes());
    req[4..6].copy_from_slice(&0u16.to_le_bytes());
    req[6..8].copy_from_slice(&(auth_name.len() as u16).to_le_bytes());
    req[8..10].copy_from_slice(&(auth_data.len() as u16).to_le_bytes());
    req[10..12].copy_from_slice(&0u16.to_le_bytes());

    let mut off = 12;
    req[off..off + auth_name.len()].copy_from_slice(auth_name);
    off += auth_name.len() + name_pad;
    req[off..off + auth_data.len()].copy_from_slice(auth_data);

    send_all(fd, &req)?;

    let mut header = [0u8; 8];
    read_exact_blocking(fd, &mut header)?;

    if header[0] != 1 {
        return Err(PdfError::DisplayConnectionFailed(
            "X11 server rejected connection",
        ));
    }

    let additional_words = u16::from_le_bytes([header[6], header[7]]) as usize;
    let body_len = additional_words
        .checked_mul(4)
        .ok_or(PdfError::ProtocolError("X11 setup body overflow"))?;
    let mut body = vec![0u8; body_len];
    read_exact_blocking(fd, &mut body)?;

    if body.len() < 32 {
        return Err(PdfError::ProtocolError("truncated X11 setup reply"));
    }

    let resource_id_base = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    let resource_id_mask = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
    let vendor_len = u16::from_le_bytes([body[16], body[17]]) as usize;
    let raw_max_req = u16::from_le_bytes([body[18], body[19]]) as u32;
    let max_request_len = if raw_max_req == 0 { 16384 } else { raw_max_req };
    let num_screens = body[20] as usize;
    let num_formats = body[21] as usize;

    if num_screens == 0 {
        return Err(PdfError::ProtocolError("X11 setup returned zero screens"));
    }

    let vendor_padded = vendor_len + pad4(vendor_len);
    let formats_len = num_formats.saturating_mul(8);
    let screen_off = 32usize
        .checked_add(vendor_padded)
        .and_then(|v| v.checked_add(formats_len))
        .ok_or(PdfError::ProtocolError("X11 setup offset overflow"))?;

    let screen = body
        .get(screen_off..screen_off + 40)
        .ok_or(PdfError::ProtocolError("truncated X11 screen record"))?;

    let root_window = u32::from_le_bytes([screen[0], screen[1], screen[2], screen[3]]);
    let root_visual = u32::from_le_bytes([screen[32], screen[33], screen[34], screen[35]]);
    let root_depth = screen[38];

    Ok(SetupInfo {
        resource_id_base,
        resource_id_mask,
        max_request_len,
        root_window,
        root_visual,
        root_depth,
    })
}

fn send_create_window(
    fd: i32,
    window_id: u32,
    setup: &SetupInfo,
    width: u16,
    height: u16,
) -> Result<(), PdfError> {
    let mut req = [0u8; 36];
    req[0] = OP_CREATE_WINDOW;
    req[1] = setup.root_depth;
    req[2..4].copy_from_slice(&9u16.to_le_bytes());
    req[4..8].copy_from_slice(&window_id.to_le_bytes());
    req[8..12].copy_from_slice(&setup.root_window.to_le_bytes());
    req[12..14].copy_from_slice(&0i16.to_le_bytes());
    req[14..16].copy_from_slice(&0i16.to_le_bytes());
    req[16..18].copy_from_slice(&width.to_le_bytes());
    req[18..20].copy_from_slice(&height.to_le_bytes());
    req[20..22].copy_from_slice(&0u16.to_le_bytes()); // border-width
    req[22..24].copy_from_slice(&1u16.to_le_bytes()); // InputOutput
    req[24..28].copy_from_slice(&setup.root_visual.to_le_bytes());
    req[28..32].copy_from_slice(&CW_EVENT_MASK.to_le_bytes());
    req[32..36].copy_from_slice(&X11_EVENT_MASK.to_le_bytes());
    send_all(fd, &req)
}

fn send_create_gc(fd: i32, gc_id: u32, drawable: u32) -> Result<(), PdfError> {
    let mut req = [0u8; 16];
    req[0] = OP_CREATE_GC;
    req[1] = 0;
    req[2..4].copy_from_slice(&4u16.to_le_bytes());
    req[4..8].copy_from_slice(&gc_id.to_le_bytes());
    req[8..12].copy_from_slice(&drawable.to_le_bytes());
    req[12..16].copy_from_slice(&0u32.to_le_bytes());
    send_all(fd, &req)
}

#[inline(never)]
fn intern_atom(fd: i32, name: &[u8], rx_buf: &mut Vec<u8>) -> Result<u32, PdfError> {
    let pad = pad4(name.len());
    let req_words = 2 + (name.len() + pad) / 4;
    let mut req = vec![0u8; req_words * 4];
    req[0] = OP_INTERN_ATOM;
    req[1] = 0; // only-if-exists = false
    req[2..4].copy_from_slice(&(req_words as u16).to_le_bytes());
    req[4..6].copy_from_slice(&(name.len() as u16).to_le_bytes());
    req[8..8 + name.len()].copy_from_slice(name);
    send_all(fd, &req)?;

    let mut pkt = [0u8; 32];
    loop {
        read_exact_blocking(fd, &mut pkt)?;
        let kind = pkt[0] & 0x7F;
        if kind == 1 {
            let extra_words = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
            if extra_words > 0 {
                let mut discard = vec![0u8; extra_words.saturating_mul(4)];
                read_exact_blocking(fd, &mut discard)?;
            }
            return Ok(u32::from_le_bytes([pkt[8], pkt[9], pkt[10], pkt[11]]));
        }
        if kind == 0 {
            return Err(PdfError::ProtocolError("X11 InternAtom failed"));
        }
        rx_buf.extend_from_slice(&pkt);
        if kind == 35 {
            let extra_words = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
            if extra_words > 0 {
                let start = rx_buf.len();
                rx_buf.resize(start + extra_words.saturating_mul(4), 0);
                read_exact_blocking(fd, &mut rx_buf[start..])?;
            }
        }
    }
}

fn send_change_property(
    fd: i32,
    window: u32,
    property: u32,
    prop_type: u32,
    format: u8,
    num_units: u32,
    data: &[u8],
) -> Result<(), PdfError> {
    let pad = pad4(data.len());
    let req_words = 6 + (data.len() + pad) / 4;
    let mut req = vec![0u8; req_words * 4];
    req[0] = OP_CHANGE_PROPERTY;
    req[1] = 0; // Replace
    req[2..4].copy_from_slice(&(req_words as u16).to_le_bytes());
    req[4..8].copy_from_slice(&window.to_le_bytes());
    req[8..12].copy_from_slice(&property.to_le_bytes());
    req[12..16].copy_from_slice(&prop_type.to_le_bytes());
    req[16] = format;
    req[20..24].copy_from_slice(&num_units.to_le_bytes());
    req[24..24 + data.len()].copy_from_slice(data);
    send_all(fd, &req)
}

fn send_map_window(fd: i32, window: u32) -> Result<(), PdfError> {
    let mut req = [0u8; 8];
    req[0] = OP_MAP_WINDOW;
    req[2..4].copy_from_slice(&2u16.to_le_bytes());
    req[4..8].copy_from_slice(&window.to_le_bytes());
    send_all(fd, &req)
}

#[allow(clippy::too_many_arguments)]
fn encode_put_image_chunks<F>(
    fb: &[u32],
    fb_w: u32,
    fb_h: u32,
    window_id: u32,
    gc_id: u32,
    depth: u8,
    max_request_len: u32,
    dirty_rects: &[[i32; 4]],
    scratch: &mut Vec<u8>,
    mut emit: F,
) -> Result<(), PdfError>
where
    F: FnMut(&[u8]) -> Result<(), PdfError>,
{
    if fb_w == 0 || fb_h == 0 {
        return Ok(());
    }
    let expected_pixels = (fb_w as usize)
        .checked_mul(fb_h as usize)
        .ok_or(PdfError::InvalidCapacity)?;
    if fb.len() < expected_pixels {
        return Err(PdfError::InvalidCapacity);
    }

    let max_payload_bytes =
        (max_request_len.clamp(64, u16::MAX as u32) as usize * 4).saturating_sub(24);
    let max_pixels_per_req = (max_payload_bytes / 4).max(1);

    let full_rect = [[0, 0, fb_w as i32, fb_h as i32]];
    let rects = if dirty_rects.is_empty() {
        &full_rect[..]
    } else {
        dirty_rects
    };

    for &[rx, ry, rw, rh] in rects {
        if rw <= 0 || rh <= 0 {
            continue;
        }
        let x0 = rx.max(0) as i64;
        let y0 = ry.max(0) as i64;
        let x1 = (rx as i64 + rw as i64).min(fb_w as i64);
        let y1 = (ry as i64 + rh as i64).min(fb_h as i64);
        if x0 >= x1 || y0 >= y1 {
            continue;
        }

        let rect_x = x0 as usize;
        let rect_y = y0 as usize;
        let rect_w = (x1 - x0) as usize;
        let rect_h = (y1 - y0) as usize;

        let tile_w = rect_w.min(max_pixels_per_req);
        let mut col_off = 0usize;
        while col_off < rect_w {
            let chunk_w = (rect_w - col_off).min(tile_w);
            let max_rows = (max_pixels_per_req / chunk_w).max(1);

            let mut row_off = 0usize;
            while row_off < rect_h {
                let strip_rows = (rect_h - row_off).min(max_rows);
                let payload_bytes = strip_rows * chunk_w * 4;
                let req_bytes = 24 + payload_bytes;
                let req_words = (req_bytes / 4) as u16;

                scratch.clear();
                scratch.resize(req_bytes, 0);

                scratch[0] = OP_PUT_IMAGE;
                scratch[1] = 2; // ZPixmap
                scratch[2..4].copy_from_slice(&req_words.to_le_bytes());
                scratch[4..8].copy_from_slice(&window_id.to_le_bytes());
                scratch[8..12].copy_from_slice(&gc_id.to_le_bytes());
                scratch[12..14].copy_from_slice(&(chunk_w as u16).to_le_bytes());
                scratch[14..16].copy_from_slice(&(strip_rows as u16).to_le_bytes());
                scratch[16..18].copy_from_slice(&((rect_x + col_off) as i16).to_le_bytes());
                scratch[18..20].copy_from_slice(&((rect_y + row_off) as i16).to_le_bytes());
                scratch[20] = 0; // left-pad
                scratch[21] = depth;

                let mut dst_off = 24usize;
                for r in 0..strip_rows {
                    let src_start = (rect_y + row_off + r) * (fb_w as usize) + rect_x + col_off;
                    for &px in &fb[src_start..src_start + chunk_w] {
                        scratch[dst_off..dst_off + 4].copy_from_slice(&px.to_le_bytes());
                        dst_off += 4;
                    }
                }

                emit(scratch)?;
                row_off += strip_rows;
            }

            col_off += chunk_w;
        }
    }

    Ok(())
}

/// Decodes a single 32-byte X11 wire event into a backend-agnostic `WindowEvent`.
pub fn decode_event(ev: &[u8; 32], wm_delete_window: u32) -> Option<WindowEvent> {
    let ev_type = ev[0] & 0x7F;
    match ev_type {
        0 | 1 => None, // Error / Reply
        2 => {
            // KeyPress
            let keycode = ev[1];
            let state = u16::from_le_bytes([ev[28], ev[29]]);
            let mods = decode_modifiers(state);
            let evdev = keycode.checked_sub(8)?;
            let key = evdev_to_key(u32::from(evdev), mods.shift)?;
            Some(WindowEvent::KeyDown { key, mods })
        }
        4 => {
            // ButtonPress
            let detail = ev[1];
            let x = i16::from_le_bytes([ev[24], ev[25]]) as i32;
            let y = i16::from_le_bytes([ev[26], ev[27]]) as i32;
            let state = u16::from_le_bytes([ev[28], ev[29]]);
            let mods = decode_modifiers(state);
            match detail {
                4 => Some(WindowEvent::Scroll {
                    dx: 0.0,
                    dy: 1.0,
                    mods,
                }),
                5 => Some(WindowEvent::Scroll {
                    dx: 0.0,
                    dy: -1.0,
                    mods,
                }),
                _ => Some(WindowEvent::MouseDown {
                    x,
                    y,
                    button: detail,
                }),
            }
        }
        5 => {
            // ButtonRelease
            let detail = ev[1];
            if detail == 4 || detail == 5 {
                return None;
            }
            let x = i16::from_le_bytes([ev[24], ev[25]]) as i32;
            let y = i16::from_le_bytes([ev[26], ev[27]]) as i32;
            Some(WindowEvent::MouseUp {
                x,
                y,
                button: detail,
            })
        }
        6 => {
            // MotionNotify
            let x = i16::from_le_bytes([ev[24], ev[25]]) as i32;
            let y = i16::from_le_bytes([ev[26], ev[27]]) as i32;
            Some(WindowEvent::MouseMove { x, y })
        }
        12 => Some(WindowEvent::Expose),
        22 => {
            // ConfigureNotify
            let w = u16::from_le_bytes([ev[20], ev[21]]) as u32;
            let h = u16::from_le_bytes([ev[22], ev[23]]) as u32;
            if w > 0 && h > 0 {
                Some(WindowEvent::Resize {
                    width: w,
                    height: h,
                })
            } else {
                None
            }
        }
        33 => {
            // ClientMessage
            if ev[1] == 32 && wm_delete_window != 0 {
                let data0 = u32::from_le_bytes([ev[12], ev[13], ev[14], ev[15]]);
                if data0 == wm_delete_window {
                    return Some(WindowEvent::Close);
                }
            }
            None
        }
        _ => None,
    }
}

#[inline]
const fn decode_modifiers(state: u16) -> Modifiers {
    Modifiers {
        shift: (state & 1) != 0,
        ctrl: (state & 4) != 0,
        alt: (state & 8) != 0,
    }
}

#[inline]
fn remaining_ms(deadline: Instant) -> Option<i32> {
    let now = Instant::now();
    if now >= deadline {
        return None;
    }
    let ms = (deadline - now).as_millis();
    Some(i32::try_from(ms).unwrap_or(i32::MAX).max(1))
}

fn send_all(fd: i32, mut data: &[u8]) -> Result<(), PdfError> {
    let deadline = Instant::now() + std::time::Duration::from_millis(IO_TIMEOUT_MS);
    while !data.is_empty() {
        // SAFETY: `fd` is a valid open X11 socket owned by `X11Window` or `connect`.
        match unsafe { sys::send_bytes_with_fd(fd, data, None) } {
            Ok(0) => return Err(PdfError::ProtocolError("X11 socket write returned zero")),
            Ok(n) => data = &data[n..],
            Err(PdfError::SyscallFailed { errno, .. }) if errno == sys::EAGAIN => {
                let rem_ms = remaining_ms(deadline)
                    .ok_or(PdfError::ProtocolError("X11 socket write timed out"))?;
                // SAFETY: `fd` is a valid open socket descriptor.
                let revents = unsafe { sys::poll_fd(fd, sys::POLLOUT, rem_ms)? };
                if revents == 0 {
                    return Err(PdfError::ProtocolError("X11 socket write timed out"));
                }
                if (revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 {
                    return Err(PdfError::ProtocolError("X11 socket closed during write"));
                }
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn read_exact_blocking(fd: i32, mut dst: &mut [u8]) -> Result<(), PdfError> {
    let deadline = Instant::now() + std::time::Duration::from_millis(IO_TIMEOUT_MS);
    while !dst.is_empty() {
        // SAFETY: `fd` is a valid open X11 socket descriptor.
        match unsafe { sys::recv_bytes(fd, dst)? } {
            Some(0) => return Err(PdfError::ProtocolError("unexpected X11 EOF")),
            Some(n) => dst = &mut dst[n..],
            None => {
                let rem_ms = remaining_ms(deadline)
                    .ok_or(PdfError::ProtocolError("X11 socket read timed out"))?;
                // SAFETY: `fd` is a valid open socket descriptor.
                let revents = unsafe { sys::poll_fd(fd, sys::POLLIN, rem_ms)? };
                if revents == 0 {
                    return Err(PdfError::ProtocolError("X11 socket read timed out"));
                }
                if (revents & sys::POLLIN) == 0 && (revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 {
                    return Err(PdfError::ProtocolError("X11 socket error during read"));
                }
            }
        }
    }
    Ok(())
}

fn drain_socket_nonblock(fd: i32, rx_buf: &mut Vec<u8>) -> Result<bool, PdfError> {
    let mut tmp = [0u8; 4096];
    loop {
        // SAFETY: `fd` is a valid open non-blocking X11 socket descriptor.
        match unsafe { sys::recv_bytes(fd, &mut tmp)? } {
            Some(0) => return Ok(true),
            Some(n) => rx_buf.extend_from_slice(&tmp[..n]),
            None => return Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Key;

    #[test]
    fn parse_display_variants() {
        let (n0, p0, l0) = parse_display(b":0").expect(":0");
        assert_eq!(n0, 0);
        assert_eq!(&p0[..l0], b"/tmp/.X11-unix/X0");

        let (n1, p1, l1) = parse_display(b":1.0").expect(":1.0");
        assert_eq!(n1, 1);
        assert_eq!(&p1[..l1], b"/tmp/.X11-unix/X1");

        let (n2, p2, l2) = parse_display(b"unix:2").expect("unix:2");
        assert_eq!(n2, 2);
        assert_eq!(&p2[..l2], b"/tmp/.X11-unix/X2");

        let (n3, p3, l3) = parse_display(b"unix:12.3").expect("unix:12.3");
        assert_eq!(n3, 12);
        assert_eq!(&p3[..l3], b"/tmp/.X11-unix/X12");

        assert!(matches!(
            parse_display(b"localhost:0"),
            Err(PdfError::DisplayConnectionFailed(_))
        ));
        assert!(matches!(
            parse_display(b""),
            Err(PdfError::DisplayConnectionFailed(_))
        ));
        assert!(matches!(
            parse_display(b":0."),
            Err(PdfError::DisplayConnectionFailed(_))
        ));
        assert!(matches!(
            parse_display(b":"),
            Err(PdfError::DisplayConnectionFailed(_))
        ));
    }

    fn push_xauth_record(
        buf: &mut Vec<u8>,
        family: u16,
        addr: &[u8],
        num: &[u8],
        name: &[u8],
        data: &[u8],
    ) {
        buf.extend_from_slice(&family.to_be_bytes());
        buf.extend_from_slice(&(addr.len() as u16).to_be_bytes());
        buf.extend_from_slice(addr);
        buf.extend_from_slice(&(num.len() as u16).to_be_bytes());
        buf.extend_from_slice(num);
        buf.extend_from_slice(&(name.len() as u16).to_be_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&(data.len() as u16).to_be_bytes());
        buf.extend_from_slice(data);
    }

    #[test]
    fn parse_xauthority_records() {
        let mut raw = Vec::new();
        // Wrong display number -> skipped
        push_xauth_record(
            &mut raw,
            XAUTH_FAMILY_LOCAL,
            b"myhost",
            b"1",
            b"MIT-MAGIC-COOKIE-1",
            b"wrong-cookie-123",
        );
        // Wrong auth name -> skipped
        push_xauth_record(
            &mut raw,
            XAUTH_FAMILY_LOCAL,
            b"myhost",
            b"0",
            b"XDM-AUTHORIZATION-1",
            b"other-cookie-123",
        );
        // Matching display number
        push_xauth_record(
            &mut raw,
            XAUTH_FAMILY_LOCAL,
            b"myhost",
            b"0",
            b"MIT-MAGIC-COOKIE-1",
            b"0123456789abcdef",
        );

        let (name, nlen, cookie, clen) = parse_xauthority(&raw, 0).expect("matching record");
        assert_eq!(&name[..nlen], b"MIT-MAGIC-COOKIE-1");
        assert_eq!(&cookie[..clen], b"0123456789abcdef");

        // FamilyWild with empty display number matches any display
        let mut wild = Vec::new();
        push_xauth_record(
            &mut wild,
            XAUTH_FAMILY_WILD,
            b"",
            b"",
            b"MIT-MAGIC-COOKIE-1",
            b"wildcookie123456",
        );
        let (wname, wnlen, wcookie, wclen) = parse_xauthority(&wild, 7).expect("FamilyWild");
        assert_eq!(&wname[..wnlen], b"MIT-MAGIC-COOKIE-1");
        assert_eq!(&wcookie[..wclen], b"wildcookie123456");

        // Truncated record does not panic and returns None
        let truncated = &raw[..raw.len() - 5];
        assert!(parse_xauthority(truncated, 0).is_none());
        assert!(parse_xauthority(&raw, 99).is_none());
    }

    #[test]
    fn put_image_strip_chunking_respects_max_request_len() {
        let w = 80u32;
        let h = 10u32;
        let mut fb = vec![0u32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                fb[(y * w + x) as usize] = (y << 16) | x;
            }
        }

        let mut scratch = Vec::new();
        let mut covered = vec![false; (w * h) as usize];
        let mut chunk_count = 0usize;

        encode_put_image_chunks(
            &fb,
            w,
            h,
            0x1000_0001,
            0x1000_0002,
            24,
            64,
            &[],
            &mut scratch,
            |chunk| {
                chunk_count += 1;
                assert!(chunk.len() <= 64 * 4);
                assert_eq!(chunk[0], OP_PUT_IMAGE);
                assert_eq!(chunk[1], 2);
                let words = u16::from_le_bytes([chunk[2], chunk[3]]) as usize;
                assert_eq!(words * 4, chunk.len());

                let cw = u16::from_le_bytes([chunk[12], chunk[13]]) as usize;
                let ch = u16::from_le_bytes([chunk[14], chunk[15]]) as usize;
                let dx = i16::from_le_bytes([chunk[16], chunk[17]]) as usize;
                let dy = i16::from_le_bytes([chunk[18], chunk[19]]) as usize;
                assert_eq!(24 + cw * ch * 4, chunk.len());

                for r in 0..ch {
                    for c in 0..cw {
                        let off = 24 + (r * cw + c) * 4;
                        let px = u32::from_le_bytes([
                            chunk[off],
                            chunk[off + 1],
                            chunk[off + 2],
                            chunk[off + 3],
                        ]);
                        let gx = dx + c;
                        let gy = dy + r;
                        assert_eq!(px, ((gy as u32) << 16) | (gx as u32));
                        covered[gy * (w as usize) + gx] = true;
                    }
                }
                Ok(())
            },
        )
        .expect("encode_put_image_chunks");

        assert!(chunk_count > 1);
        assert!(covered.into_iter().all(|v| v));
    }

    #[test]
    fn decode_x11_events() {
        let delete_atom = 300u32;

        // KeyPress Ctrl+F (evdev 33 => X11 keycode 41, state = 4)
        let mut ev = [0u8; 32];
        ev[0] = 2 | 0x80; // with SendEvent bit set
        ev[1] = 41;
        ev[28..30].copy_from_slice(&4u16.to_le_bytes());
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::KeyDown {
                key: Key::Char(b'f'),
                mods: Modifiers {
                    ctrl: true,
                    shift: false,
                    alt: false,
                },
            })
        );

        // KeyPress Shift+; => ':' (evdev 39 => X11 keycode 47, state = 1)
        let mut ev = [0u8; 32];
        ev[0] = 2;
        ev[1] = 47;
        ev[28..30].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::KeyDown {
                key: Key::Char(b':'),
                mods: Modifiers {
                    ctrl: false,
                    shift: true,
                    alt: false,
                },
            })
        );

        // Wheel up (ButtonPress 4) and down (ButtonPress 5)
        let mut ev = [0u8; 32];
        ev[0] = 4;
        ev[1] = 4;
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::Scroll {
                dx: 0.0,
                dy: 1.0,
                mods: Modifiers::default(),
            })
        );
        ev[1] = 5;
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::Scroll {
                dx: 0.0,
                dy: -1.0,
                mods: Modifiers::default(),
            })
        );

        // MouseDown, MouseUp, MouseMove
        ev = [0u8; 32];
        ev[0] = 4;
        ev[1] = 1;
        ev[24..26].copy_from_slice(&120i16.to_le_bytes());
        ev[26..28].copy_from_slice(&240i16.to_le_bytes());
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::MouseDown {
                x: 120,
                y: 240,
                button: 1,
            })
        );
        ev[0] = 5;
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::MouseUp {
                x: 120,
                y: 240,
                button: 1,
            })
        );
        ev[0] = 6;
        ev[24..26].copy_from_slice(&(-5i16).to_le_bytes());
        ev[26..28].copy_from_slice(&18i16.to_le_bytes());
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::MouseMove { x: -5, y: 18 })
        );

        // Expose
        ev = [0u8; 32];
        ev[0] = 12;
        assert_eq!(decode_event(&ev, delete_atom), Some(WindowEvent::Expose));

        // ConfigureNotify
        ev = [0u8; 32];
        ev[0] = 22;
        ev[20..22].copy_from_slice(&1024u16.to_le_bytes());
        ev[22..24].copy_from_slice(&768u16.to_le_bytes());
        assert_eq!(
            decode_event(&ev, delete_atom),
            Some(WindowEvent::Resize {
                width: 1024,
                height: 768,
            })
        );

        // ClientMessage WM_DELETE_WINDOW
        ev = [0u8; 32];
        ev[0] = 33;
        ev[1] = 32;
        ev[12..16].copy_from_slice(&delete_atom.to_le_bytes());
        assert_eq!(decode_event(&ev, delete_atom), Some(WindowEvent::Close));

        // Error packet handled cleanly
        ev = [0u8; 32];
        ev[0] = 0;
        assert_eq!(decode_event(&ev, delete_atom), None);
    }
}
