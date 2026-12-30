//! Zero-dependency raw Wayland wire protocol client with double-buffered `wl_shm`.

use core::ptr::NonNull;
use std::os::unix::ffi::OsStrExt;
use std::time::Instant;

use crate::PdfError;
use crate::sys::{self, EAGAIN, POLLIN, POLLOUT};
use crate::window::{Modifiers, WindowEvent, evdev_to_key};

const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;

// Core Wayland object IDs.
const WL_DISPLAY_ID: u32 = 1;
const WL_REGISTRY_ID: u32 = 2;

// Wayland SHM pixel format (`WL_SHM_FORMAT_XRGB8888`).
const WL_SHM_FORMAT_XRGB8888: u32 = 1;

// Request opcodes.
const WL_DISPLAY_SYNC: u16 = 0;
const WL_DISPLAY_GET_REGISTRY: u16 = 1;
const WL_REGISTRY_BIND: u16 = 0;
const WL_COMPOSITOR_CREATE_SURFACE: u16 = 0;
const WL_SHM_CREATE_POOL: u16 = 0;
const WL_SHM_POOL_CREATE_BUFFER: u16 = 0;
const WL_SHM_POOL_DESTROY: u16 = 1;
const WL_BUFFER_DESTROY: u16 = 0;
const WL_SURFACE_DESTROY: u16 = 0;
const WL_SURFACE_ATTACH: u16 = 1;
const WL_SURFACE_DAMAGE: u16 = 2;
const WL_SURFACE_COMMIT: u16 = 6;
const WL_SURFACE_DAMAGE_BUFFER: u16 = 9;
const XDG_WM_BASE_GET_XDG_SURFACE: u16 = 2;
const XDG_WM_BASE_PONG: u16 = 3;
const XDG_SURFACE_GET_TOPLEVEL: u16 = 1;
const XDG_SURFACE_ACK_CONFIGURE: u16 = 4;
const XDG_TOPLEVEL_SET_TITLE: u16 = 2;
const WL_SEAT_GET_POINTER: u16 = 0;
const WL_SEAT_GET_KEYBOARD: u16 = 1;

// Event opcodes.
const WL_DISPLAY_EVENT_ERROR: u16 = 0;
const WL_DISPLAY_EVENT_DELETE_ID: u16 = 1;
const WL_REGISTRY_EVENT_GLOBAL: u16 = 0;
const WL_CALLBACK_EVENT_DONE: u16 = 0;
const XDG_WM_BASE_EVENT_PING: u16 = 0;
const XDG_SURFACE_EVENT_CONFIGURE: u16 = 0;
const XDG_TOPLEVEL_EVENT_CONFIGURE: u16 = 0;
const XDG_TOPLEVEL_EVENT_CLOSE: u16 = 1;
const WL_SEAT_EVENT_CAPABILITIES: u16 = 0;
const WL_KEYBOARD_EVENT_KEY: u16 = 3;
const WL_KEYBOARD_EVENT_MODIFIERS: u16 = 4;
const WL_POINTER_EVENT_ENTER: u16 = 0;
const WL_POINTER_EVENT_MOTION: u16 = 2;
const WL_POINTER_EVENT_BUTTON: u16 = 3;
const WL_POINTER_EVENT_AXIS: u16 = 4;
const WL_BUFFER_EVENT_RELEASE: u16 = 0;

// Linux evdev button code for left mouse button.
const BTN_LEFT: u32 = 272;

// Bounded handshake timeout for initial registry sync and surface configure.
const HANDSHAKE_TIMEOUT_MS: u64 = 2000;
const RESIZE_FLUSH_TIMEOUT_MS: u64 = 500;

#[inline]
fn push_words(buf: &mut Vec<u8>, obj_id: u32, opcode: u16, args: &[u32]) {
    let total_size = 8 + args.len() * 4;
    buf.reserve(total_size);
    buf.extend_from_slice(&obj_id.to_le_bytes());
    buf.extend_from_slice(&(((total_size as u32) << 16) | (opcode as u32)).to_le_bytes());
    for &w in args {
        buf.extend_from_slice(&w.to_le_bytes());
    }
}

#[inline]
fn begin_msg(buf: &mut Vec<u8>, obj_id: u32, opcode: u16) -> usize {
    let start = buf.len();
    buf.extend_from_slice(&obj_id.to_le_bytes());
    buf.extend_from_slice(&(opcode as u32).to_le_bytes());
    start
}

#[inline]
fn end_msg(buf: &mut Vec<u8>, start: usize) -> Result<(), PdfError> {
    let total = buf.len() - start;
    if total > u16::MAX as usize || (total & 3) != 0 {
        buf.truncate(start);
        return Err(PdfError::ProtocolError("wayland message size invalid"));
    }
    let opcode = u32::from_le_bytes([
        buf[start + 4],
        buf[start + 5],
        buf[start + 6],
        buf[start + 7],
    ]) & 0xFFFF;
    let header_word = ((total as u32) << 16) | opcode;
    buf[start + 4..start + 8].copy_from_slice(&header_word.to_le_bytes());
    Ok(())
}

fn push_str(buf: &mut Vec<u8>, s: &[u8]) -> Result<(), PdfError> {
    let len_incl_nul = s
        .len()
        .checked_add(1)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(PdfError::ProtocolError("wayland string too long"))?;
    let padded = (len_incl_nul as usize)
        .checked_add(3)
        .map(|n| n & !3)
        .ok_or(PdfError::ProtocolError("wayland string overflow"))?;
    buf.reserve(4 + padded);
    buf.extend_from_slice(&len_incl_nul.to_le_bytes());
    buf.extend_from_slice(s);
    buf.push(0);
    let pad = padded - (s.len() + 1);
    for _ in 0..pad {
        buf.push(0);
    }
    Ok(())
}

#[inline]
fn read_u32(data: &[u8], off: &mut usize) -> Result<u32, PdfError> {
    let end = off
        .checked_add(4)
        .ok_or(PdfError::ProtocolError("wayland offset overflow"))?;
    if end > data.len() {
        return Err(PdfError::ProtocolError("truncated wayland u32"));
    }
    let val = u32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
    *off = end;
    Ok(val)
}

#[inline]
fn read_i32(data: &[u8], off: &mut usize) -> Result<i32, PdfError> {
    Ok(read_u32(data, off)? as i32)
}

fn read_str<'a>(data: &'a [u8], off: &mut usize) -> Result<&'a [u8], PdfError> {
    let len_incl_nul = read_u32(data, off)? as usize;
    if len_incl_nul == 0 {
        return Ok(&[]);
    }
    let padded = len_incl_nul
        .checked_add(3)
        .map(|n| n & !3)
        .ok_or(PdfError::ProtocolError("wayland string length overflow"))?;
    let end = off
        .checked_add(padded)
        .ok_or(PdfError::ProtocolError("wayland string end overflow"))?;
    if end > data.len() {
        return Err(PdfError::ProtocolError("truncated wayland string"));
    }
    let s = &data[*off..*off + len_incl_nul - 1];
    *off = end;
    Ok(s)
}

/// Raw Wayland client window backed by double-buffered `wl_shm` (`memfd_create` + `SCM_RIGHTS`).
pub struct WaylandWindow {
    sock_fd: i32,
    shm_fd: i32,
    shm_ptr: Option<NonNull<u8>>,
    shm_size: usize,
    width: u32,
    height: u32,
    next_id: u32,
    compositor_id: u32,
    compositor_ver: u32,
    shm_id: u32,
    xdg_wm_base_id: u32,
    seat_id: u32,
    pointer_id: u32,
    keyboard_id: u32,
    surface_id: u32,
    xdg_surface_id: u32,
    xdg_toplevel_id: u32,
    pool_id: u32,
    buf_ids: [u32; 2],
    buf_busy: [bool; 2],
    active_buf: usize,
    sync_cb_id: u32,
    sync_done: bool,
    configured: bool,
    pending_size: Option<(u32, u32)>,
    mods: Modifiers,
    cursor_x: i32,
    cursor_y: i32,
    tx_buf: Vec<u8>,
    pending_fds: Vec<(usize, i32)>,
    retired_fds: Vec<i32>,
    rx_buf: Vec<u8>,
}

impl WaylandWindow {
    /// Connects to the Wayland compositor using `$XDG_RUNTIME_DIR` and `$WAYLAND_DISPLAY`
    /// (defaulting to `"wayland-0"`), initializes `xdg_toplevel` and double-buffered `wl_shm`.
    #[inline(never)]
    pub fn connect(width: u32, height: u32, title: &str) -> Result<Self, PdfError> {
        let display_os = std::env::var_os("WAYLAND_DISPLAY");
        let display_bytes: &[u8] = match display_os.as_ref() {
            Some(v) if !v.is_empty() => v.as_bytes(),
            _ => b"wayland-0",
        };

        let mut path_buf = [0u8; 108];
        let path_len = if display_bytes[0] == b'/' {
            if display_bytes.len() > 107 {
                return Err(PdfError::InvalidPath);
            }
            path_buf[..display_bytes.len()].copy_from_slice(display_bytes);
            display_bytes.len()
        } else {
            let runtime_os = std::env::var_os("XDG_RUNTIME_DIR")
                .filter(|v| !v.is_empty())
                .ok_or(PdfError::DisplayConnectionFailed("XDG_RUNTIME_DIR not set"))?;
            let runtime = runtime_os.as_bytes();
            let need_slash = !runtime.ends_with(b"/");
            let total = runtime
                .len()
                .checked_add(usize::from(need_slash))
                .and_then(|n| n.checked_add(display_bytes.len()))
                .ok_or(PdfError::InvalidPath)?;
            if total > 107 {
                return Err(PdfError::InvalidPath);
            }
            path_buf[..runtime.len()].copy_from_slice(runtime);
            let mut pos = runtime.len();
            if need_slash {
                path_buf[pos] = b'/';
                pos += 1;
            }
            path_buf[pos..pos + display_bytes.len()].copy_from_slice(display_bytes);
            total
        };

        let fd = sys::connect_unix_socket(&path_buf[..path_len], true)?;
        Self::connect_fd(fd, width, height, title)
    }

    /// Initializes a [`WaylandWindow`] over an already-connected Wayland Unix socket `fd`.
    ///
    /// Always closes `fd` if initialization fails.
    #[inline(never)]
    pub fn connect_fd(fd: i32, width: u32, height: u32, title: &str) -> Result<Self, PdfError> {
        if fd < 0 {
            return Err(PdfError::DisplayConnectionFailed("invalid socket fd"));
        }
        if width == 0 || height == 0 {
            // SAFETY: `fd` is an open descriptor owned exclusively on error path.
            let _ = unsafe { sys::close_fd(fd) };
            return Err(PdfError::InvalidCapacity);
        }

        let mut win = Self {
            sock_fd: fd,
            shm_fd: -1,
            shm_ptr: None,
            shm_size: 0,
            width,
            height,
            next_id: 3,
            compositor_id: 0,
            compositor_ver: 0,
            shm_id: 0,
            xdg_wm_base_id: 0,
            seat_id: 0,
            pointer_id: 0,
            keyboard_id: 0,
            surface_id: 0,
            xdg_surface_id: 0,
            xdg_toplevel_id: 0,
            pool_id: 0,
            buf_ids: [0, 0],
            buf_busy: [false, false],
            active_buf: 0,
            sync_cb_id: 0,
            sync_done: false,
            configured: false,
            pending_size: None,
            mods: Modifiers::default(),
            cursor_x: 0,
            cursor_y: 0,
            tx_buf: Vec::with_capacity(512),
            pending_fds: Vec::new(),
            retired_fds: Vec::new(),
            rx_buf: Vec::with_capacity(4096),
        };

        // `wl_display.get_registry(2)` + `wl_display.sync(sync_cb_id)`
        push_words(
            &mut win.tx_buf,
            WL_DISPLAY_ID,
            WL_DISPLAY_GET_REGISTRY,
            &[WL_REGISTRY_ID],
        );
        let sync_id = win.alloc_id()?;
        win.sync_cb_id = sync_id;
        push_words(&mut win.tx_buf, WL_DISPLAY_ID, WL_DISPLAY_SYNC, &[sync_id]);
        win.flush_tx_blocking(HANDSHAKE_TIMEOUT_MS)?;

        // Wait for `sync.done` so all advertised globals are processed and bound.
        let deadline = Instant::now() + std::time::Duration::from_millis(HANDSHAKE_TIMEOUT_MS);
        while !win.sync_done {
            let rem_ms = remaining_ms(deadline).ok_or(PdfError::DisplayConnectionFailed(
                "wayland registry sync timed out",
            ))?;
            win.step_io(rem_ms, None)?;
        }

        if win.compositor_id == 0 || win.shm_id == 0 || win.xdg_wm_base_id == 0 {
            return Err(PdfError::DisplayConnectionFailed(
                "missing required wayland global",
            ));
        }

        // Create wl_surface -> xdg_surface -> xdg_toplevel, set title, create shm buffers, commit.
        win.surface_id = win.alloc_id()?;
        push_words(
            &mut win.tx_buf,
            win.compositor_id,
            WL_COMPOSITOR_CREATE_SURFACE,
            &[win.surface_id],
        );

        win.xdg_surface_id = win.alloc_id()?;
        push_words(
            &mut win.tx_buf,
            win.xdg_wm_base_id,
            XDG_WM_BASE_GET_XDG_SURFACE,
            &[win.xdg_surface_id, win.surface_id],
        );

        win.xdg_toplevel_id = win.alloc_id()?;
        push_words(
            &mut win.tx_buf,
            win.xdg_surface_id,
            XDG_SURFACE_GET_TOPLEVEL,
            &[win.xdg_toplevel_id],
        );

        let title_start = begin_msg(&mut win.tx_buf, win.xdg_toplevel_id, XDG_TOPLEVEL_SET_TITLE);
        push_str(&mut win.tx_buf, title.as_bytes())?;
        end_msg(&mut win.tx_buf, title_start)?;

        win.create_shm_buffers(width, height)?;
        push_words(&mut win.tx_buf, win.surface_id, WL_SURFACE_COMMIT, &[]);
        win.flush_tx_blocking(HANDSHAKE_TIMEOUT_MS)?;

        // Wait for initial `xdg_surface.configure`.
        let cfg_deadline = Instant::now() + std::time::Duration::from_millis(HANDSHAKE_TIMEOUT_MS);
        while !win.configured {
            let rem_ms = remaining_ms(cfg_deadline).ok_or(PdfError::DisplayConnectionFailed(
                "wayland initial configure timed out",
            ))?;
            win.step_io(rem_ms, None)?;
        }

        // Flush `ack_configure` (and any resize buffers queued during configure).
        win.flush_tx_blocking(RESIZE_FLUSH_TIMEOUT_MS)?;
        Ok(win)
    }

    /// Returns the current surface dimensions `(width, height)` in pixels.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns a mutable slice to the active `XRGB8888` back-buffer (`width * height` pixels).
    #[inline]
    pub fn framebuffer_mut(&mut self) -> &mut [u32] {
        let ptr = self.shm_ptr.expect("shm mapping initialized");
        let pixels = (self.width as usize) * (self.height as usize);
        let byte_offset = self.active_buf * pixels * 4;
        debug_assert!(byte_offset + pixels * 4 <= self.shm_size);
        // SAFETY: `shm_ptr` is a page-aligned `MAP_SHARED` region of `shm_size` bytes.
        // `byte_offset` is a multiple of 4 (`pixels * 4`), `byte_offset + pixels * 4 <= shm_size`,
        // and `&mut self` guarantees exclusive access to the active back-buffer slice.
        unsafe {
            core::slice::from_raw_parts_mut(ptr.as_ptr().add(byte_offset).cast::<u32>(), pixels)
        }
    }

    /// Attaches the active back-buffer, marks `dirty_rects` (`[x, y, w, h]`) as damaged,
    /// commits the surface, swaps to the next free buffer slot, and flushes outbound bytes.
    pub fn present_dirty(&mut self, dirty_rects: &[[i32; 4]]) -> Result<(), PdfError> {
        let slot = self.active_buf;
        let buf_id = self.buf_ids[slot];
        if buf_id == 0 {
            return Err(PdfError::ShmError("no active wl_buffer"));
        }

        push_words(
            &mut self.tx_buf,
            self.surface_id,
            WL_SURFACE_ATTACH,
            &[buf_id, 0, 0],
        );

        let damage_op = if self.compositor_ver >= 4 {
            WL_SURFACE_DAMAGE_BUFFER
        } else {
            WL_SURFACE_DAMAGE
        };

        if dirty_rects.is_empty() {
            push_words(
                &mut self.tx_buf,
                self.surface_id,
                damage_op,
                &[0, 0, self.width, self.height],
            );
        } else {
            for &[x, y, w, h] in dirty_rects {
                if w > 0 && h > 0 {
                    push_words(
                        &mut self.tx_buf,
                        self.surface_id,
                        damage_op,
                        &[x as u32, y as u32, w as u32, h as u32],
                    );
                }
            }
        }

        push_words(&mut self.tx_buf, self.surface_id, WL_SURFACE_COMMIT, &[]);
        self.buf_busy[slot] = true;

        let other = 1 - slot;
        if !self.buf_busy[other] {
            self.active_buf = other;
        }

        self.flush_tx()
    }

    /// Flushes any pending outbound bytes, polls the Wayland socket up to `timeout_ms`,
    /// reads incoming wire messages (handling partial reads), and appends decoded [`WindowEvent`]s.
    pub fn poll_events(
        &mut self,
        timeout_ms: i32,
        out: &mut Vec<WindowEvent>,
    ) -> Result<(), PdfError> {
        self.step_io(timeout_ms, Some(out))
    }

    fn alloc_id(&mut self) -> Result<u32, PdfError> {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(PdfError::ProtocolError("wayland object id exhausted"))?;
        Ok(id)
    }

    #[inline(never)]
    fn create_shm_buffers(&mut self, width: u32, height: u32) -> Result<(), PdfError> {
        let frame_pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(PdfError::InvalidCapacity)?;
        let frame_bytes = frame_pixels
            .checked_mul(4)
            .ok_or(PdfError::InvalidCapacity)?;
        let total_size = frame_bytes
            .checked_mul(2)
            .ok_or(PdfError::InvalidCapacity)?;
        let total_i32 = i32::try_from(total_size).map_err(|_| PdfError::InvalidCapacity)?;
        let stride_i32 = width
            .checked_mul(4)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or(PdfError::InvalidCapacity)?;
        let frame_i32 = i32::try_from(frame_bytes).map_err(|_| PdfError::InvalidCapacity)?;
        let width_i32 = i32::try_from(width).map_err(|_| PdfError::InvalidCapacity)?;
        let height_i32 = i32::try_from(height).map_err(|_| PdfError::InvalidCapacity)?;

        // Reserve 3 object IDs and allocate the new SHM backing before tearing down
        // the existing mapping so resize failures leave the previous state intact.
        let next_id_after = self
            .next_id
            .checked_add(3)
            .ok_or(PdfError::ProtocolError("wayland object id exhausted"))?;
        let pool_id = self.next_id;
        let buf0_id = pool_id + 1;
        let buf1_id = pool_id + 2;
        let (new_fd, new_ptr) = sys::create_shm_memfd(total_size)?;
        self.next_id = next_id_after;

        // Tear down any previous buffers/pool before replacing the backing shm fd.
        for slot in 0..2 {
            if self.buf_ids[slot] != 0 {
                push_words(&mut self.tx_buf, self.buf_ids[slot], WL_BUFFER_DESTROY, &[]);
                self.buf_ids[slot] = 0;
                self.buf_busy[slot] = false;
            }
        }
        if self.pool_id != 0 {
            push_words(&mut self.tx_buf, self.pool_id, WL_SHM_POOL_DESTROY, &[]);
            self.pool_id = 0;
        }
        if let Some(old_ptr) = self.shm_ptr.take() {
            // SAFETY: `old_ptr` was mapped with `self.shm_size` bytes and no references remain.
            let _ = unsafe { sys::munmap_region(old_ptr, self.shm_size) };
            self.shm_size = 0;
        }
        if self.shm_fd >= 0 {
            let old_fd = self.shm_fd;
            self.shm_fd = -1;
            if self.pending_fds.iter().any(|&(_, fd)| fd == old_fd) {
                let _ = self.flush_tx();
            }
            if self.pending_fds.iter().any(|&(_, fd)| fd == old_fd) {
                self.retired_fds.push(old_fd);
            } else {
                // SAFETY: `old_fd` is no longer queued for `SCM_RIGHTS` and is owned by `self`.
                let _ = unsafe { sys::close_fd(old_fd) };
            }
        }

        self.shm_fd = new_fd;
        self.shm_ptr = Some(new_ptr);
        self.shm_size = total_size;
        self.width = width;
        self.height = height;
        self.pool_id = pool_id;
        self.buf_ids = [buf0_id, buf1_id];
        self.buf_busy = [false, false];
        self.active_buf = 0;

        let msg_offset = self.tx_buf.len();
        push_words(
            &mut self.tx_buf,
            self.shm_id,
            WL_SHM_CREATE_POOL,
            &[pool_id, total_i32 as u32],
        );
        self.pending_fds.push((msg_offset, new_fd));

        push_words(
            &mut self.tx_buf,
            pool_id,
            WL_SHM_POOL_CREATE_BUFFER,
            &[
                buf0_id,
                0,
                width_i32 as u32,
                height_i32 as u32,
                stride_i32 as u32,
                WL_SHM_FORMAT_XRGB8888,
            ],
        );
        push_words(
            &mut self.tx_buf,
            pool_id,
            WL_SHM_POOL_CREATE_BUFFER,
            &[
                buf1_id,
                frame_i32 as u32,
                width_i32 as u32,
                height_i32 as u32,
                stride_i32 as u32,
                WL_SHM_FORMAT_XRGB8888,
            ],
        );
        Ok(())
    }

    fn flush_tx(&mut self) -> Result<(), PdfError> {
        while !self.tx_buf.is_empty() {
            let (chunk_end, pass_fd) = match self.pending_fds.first().copied() {
                Some((0, fd)) => {
                    let next_off = self
                        .pending_fds
                        .get(1)
                        .map_or(self.tx_buf.len(), |&(off, _)| off);
                    (next_off, Some(fd))
                }
                Some((off, _)) => (off, None),
                None => (self.tx_buf.len(), None),
            };

            // SAFETY: `self.sock_fd` is a valid connected socket, and `pass_fd` (if `Some`)
            // is an open `memfd` retained in `self.shm_fd` or `self.retired_fds`.
            let res = unsafe {
                sys::send_bytes_with_fd(self.sock_fd, &self.tx_buf[..chunk_end], pass_fd)
            };
            match res {
                Ok(0) => break,
                Ok(sent) => {
                    if let Some(fd) = pass_fd {
                        self.pending_fds.remove(0);
                        if let Some(pos) = self.retired_fds.iter().position(|&r| r == fd) {
                            self.retired_fds.swap_remove(pos);
                            // SAFETY: `fd` was retired and has now been transmitted via `SCM_RIGHTS`.
                            let _ = unsafe { sys::close_fd(fd) };
                        }
                    }
                    self.tx_buf.drain(..sent);
                    for (off, _) in &mut self.pending_fds {
                        *off -= sent;
                    }
                }
                Err(PdfError::SyscallFailed { errno: EAGAIN, .. }) => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    fn flush_tx_blocking(&mut self, timeout_ms: u64) -> Result<(), PdfError> {
        let deadline = Instant::now() + std::time::Duration::from_millis(timeout_ms);
        loop {
            self.flush_tx()?;
            if self.tx_buf.is_empty() {
                return Ok(());
            }
            let rem_ms = remaining_ms(deadline)
                .ok_or(PdfError::ProtocolError("wayland outbound flush timed out"))?;
            // SAFETY: `self.sock_fd` is a valid open socket descriptor.
            let revents = unsafe { sys::poll_fd(self.sock_fd, POLLOUT, rem_ms) }?;
            if (revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 {
                return Err(PdfError::ProtocolError("wayland socket closed during send"));
            }
        }
    }

    #[inline(never)]
    fn step_io(
        &mut self,
        timeout_ms: i32,
        mut out: Option<&mut Vec<WindowEvent>>,
    ) -> Result<(), PdfError> {
        self.flush_tx()?;

        let events = POLLIN | if self.tx_buf.is_empty() { 0 } else { POLLOUT };
        // SAFETY: `self.sock_fd` is a valid open socket descriptor.
        let revents = unsafe { sys::poll_fd(self.sock_fd, events, timeout_ms) }?;

        if (revents & POLLOUT) != 0 && !self.tx_buf.is_empty() {
            self.flush_tx()?;
        }

        let mut saw_eof = false;
        if (revents & POLLIN) != 0 {
            let mut tmp = [0u8; 4096];
            loop {
                // SAFETY: `self.sock_fd` is a valid open socket descriptor.
                match unsafe { sys::recv_bytes(self.sock_fd, &mut tmp) }? {
                    Some(0) => {
                        saw_eof = true;
                        break;
                    }
                    Some(n) => {
                        self.rx_buf.extend_from_slice(&tmp[..n]);
                        // Check non-blocking readiness before reading again so blocking fds never hang.
                        // SAFETY: `self.sock_fd` is a valid open socket descriptor.
                        let next_revents = unsafe { sys::poll_fd(self.sock_fd, POLLIN, 0) }?;
                        if (next_revents & POLLIN) == 0 {
                            break;
                        }
                    }
                    None => break,
                }
            }
        }

        let start_out_len = out.as_ref().map_or(0, |v| v.len());
        self.dispatch_rx(out.as_deref_mut())?;
        // Flush any automatic protocol replies (`pong`, `ack_configure`, `bind`, `get_pointer`/`keyboard`).
        self.flush_tx()?;

        if saw_eof {
            let emitted_any = out.as_ref().is_some_and(|v| v.len() > start_out_len);
            if !self.rx_buf.is_empty() {
                return Err(PdfError::ProtocolError("truncated wayland message at EOF"));
            }
            if !emitted_any {
                return Err(PdfError::ProtocolError(
                    "wayland compositor closed connection",
                ));
            }
            return Ok(());
        }

        if (revents & POLLIN) == 0 && (revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 {
            return Err(PdfError::ProtocolError("wayland socket error"));
        }

        Ok(())
    }

    fn dispatch_rx(&mut self, mut out: Option<&mut Vec<WindowEvent>>) -> Result<(), PdfError> {
        let mut buf = core::mem::take(&mut self.rx_buf);
        let mut cursor = 0usize;
        let mut res = Ok(());

        while cursor + 8 <= buf.len() {
            let hdr_slice = &buf[cursor..];
            let obj_id =
                u32::from_le_bytes([hdr_slice[0], hdr_slice[1], hdr_slice[2], hdr_slice[3]]);
            let size_op =
                u32::from_le_bytes([hdr_slice[4], hdr_slice[5], hdr_slice[6], hdr_slice[7]]);
            let msg_size = (size_op >> 16) as usize;
            let opcode = (size_op & 0xFFFF) as u16;

            if msg_size < 8 || (msg_size & 3) != 0 {
                res = Err(PdfError::ProtocolError("invalid wayland event header"));
                break;
            }
            if cursor + msg_size > buf.len() {
                break;
            }

            let payload = &buf[cursor + 8..cursor + msg_size];
            cursor += msg_size;
            if let Err(err) = self.handle_event(obj_id, opcode, payload, out.as_deref_mut()) {
                res = Err(err);
                break;
            }
        }

        if cursor > 0 {
            let remaining = buf.len() - cursor;
            buf.copy_within(cursor.., 0);
            buf.truncate(remaining);
        }
        self.rx_buf = buf;
        res
    }

    #[inline(never)]
    fn handle_event(
        &mut self,
        obj_id: u32,
        opcode: u16,
        payload: &[u8],
        out: Option<&mut Vec<WindowEvent>>,
    ) -> Result<(), PdfError> {
        let mut off = 0usize;

        if obj_id == WL_DISPLAY_ID {
            match opcode {
                WL_DISPLAY_EVENT_ERROR => {
                    return Err(PdfError::ProtocolError("wayland display error"));
                }
                WL_DISPLAY_EVENT_DELETE_ID => {}
                _ => {}
            }
            return Ok(());
        }

        if obj_id == WL_REGISTRY_ID {
            if opcode == WL_REGISTRY_EVENT_GLOBAL {
                let name = read_u32(payload, &mut off)?;
                let iface = read_str(payload, &mut off)?;
                let version = read_u32(payload, &mut off)?;
                self.bind_global(name, iface, version)?;
            }
            return Ok(());
        }

        if self.sync_cb_id != 0 && obj_id == self.sync_cb_id {
            if opcode == WL_CALLBACK_EVENT_DONE {
                self.sync_done = true;
                self.sync_cb_id = 0;
            }
            return Ok(());
        }

        if self.xdg_wm_base_id != 0 && obj_id == self.xdg_wm_base_id {
            if opcode == XDG_WM_BASE_EVENT_PING {
                let serial = read_u32(payload, &mut off)?;
                push_words(
                    &mut self.tx_buf,
                    self.xdg_wm_base_id,
                    XDG_WM_BASE_PONG,
                    &[serial],
                );
            }
            return Ok(());
        }

        if self.xdg_surface_id != 0 && obj_id == self.xdg_surface_id {
            if opcode == XDG_SURFACE_EVENT_CONFIGURE {
                let serial = read_u32(payload, &mut off)?;
                push_words(
                    &mut self.tx_buf,
                    self.xdg_surface_id,
                    XDG_SURFACE_ACK_CONFIGURE,
                    &[serial],
                );
                self.configured = true;
                if let Some((new_w, new_h)) = self.pending_size.take()
                    && new_w > 0
                    && new_h > 0
                    && (new_w, new_h) != (self.width, self.height)
                {
                    self.create_shm_buffers(new_w, new_h)?;
                    if let Some(events) = out {
                        events.push(WindowEvent::Resize {
                            width: new_w,
                            height: new_h,
                        });
                    }
                }
            }
            return Ok(());
        }

        if self.xdg_toplevel_id != 0 && obj_id == self.xdg_toplevel_id {
            match opcode {
                XDG_TOPLEVEL_EVENT_CONFIGURE => {
                    let w = read_i32(payload, &mut off)?;
                    let h = read_i32(payload, &mut off)?;
                    if w > 0 && h > 0 {
                        self.pending_size = Some((w as u32, h as u32));
                    }
                }
                XDG_TOPLEVEL_EVENT_CLOSE => {
                    if let Some(events) = out {
                        events.push(WindowEvent::Close);
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if self.seat_id != 0 && obj_id == self.seat_id {
            if opcode == WL_SEAT_EVENT_CAPABILITIES {
                let caps = read_u32(payload, &mut off)?;
                if (caps & 1) != 0 && self.pointer_id == 0 {
                    let id = self.alloc_id()?;
                    self.pointer_id = id;
                    push_words(&mut self.tx_buf, self.seat_id, WL_SEAT_GET_POINTER, &[id]);
                }
                if (caps & 2) != 0 && self.keyboard_id == 0 {
                    let id = self.alloc_id()?;
                    self.keyboard_id = id;
                    push_words(&mut self.tx_buf, self.seat_id, WL_SEAT_GET_KEYBOARD, &[id]);
                }
            }
            return Ok(());
        }

        if self.keyboard_id != 0 && obj_id == self.keyboard_id {
            match opcode {
                WL_KEYBOARD_EVENT_KEY => {
                    let _serial = read_u32(payload, &mut off)?;
                    let _time = read_u32(payload, &mut off)?;
                    let key_code = read_u32(payload, &mut off)?;
                    let state = read_u32(payload, &mut off)?;
                    if state == 1
                        && let Some(key) = evdev_to_key(key_code, self.mods.shift)
                        && let Some(events) = out
                    {
                        events.push(WindowEvent::KeyDown {
                            key,
                            mods: self.mods,
                        });
                    }
                }
                WL_KEYBOARD_EVENT_MODIFIERS => {
                    let _serial = read_u32(payload, &mut off)?;
                    let mods_depressed = read_u32(payload, &mut off)?;
                    self.mods = Modifiers {
                        shift: (mods_depressed & 1) != 0,
                        ctrl: (mods_depressed & 4) != 0,
                        alt: (mods_depressed & 8) != 0,
                    };
                }
                _ => {}
            }
            return Ok(());
        }

        if self.pointer_id != 0 && obj_id == self.pointer_id {
            match opcode {
                WL_POINTER_EVENT_ENTER => {
                    let _serial = read_u32(payload, &mut off)?;
                    let _surface = read_u32(payload, &mut off)?;
                    let sx_fixed = read_i32(payload, &mut off)?;
                    let sy_fixed = read_i32(payload, &mut off)?;
                    self.cursor_x = sx_fixed >> 8;
                    self.cursor_y = sy_fixed >> 8;
                }
                WL_POINTER_EVENT_MOTION => {
                    let _time = read_u32(payload, &mut off)?;
                    let sx_fixed = read_i32(payload, &mut off)?;
                    let sy_fixed = read_i32(payload, &mut off)?;
                    self.cursor_x = sx_fixed >> 8;
                    self.cursor_y = sy_fixed >> 8;
                    if let Some(events) = out {
                        events.push(WindowEvent::MouseMove {
                            x: self.cursor_x,
                            y: self.cursor_y,
                        });
                    }
                }
                WL_POINTER_EVENT_BUTTON => {
                    let _serial = read_u32(payload, &mut off)?;
                    let _time = read_u32(payload, &mut off)?;
                    let button = read_u32(payload, &mut off)?;
                    let state = read_u32(payload, &mut off)?;
                    let btn = if button == BTN_LEFT { 1 } else { button as u8 };
                    if let Some(events) = out {
                        if state == 1 {
                            events.push(WindowEvent::MouseDown {
                                x: self.cursor_x,
                                y: self.cursor_y,
                                button: btn,
                            });
                        } else if state == 0 {
                            events.push(WindowEvent::MouseUp {
                                x: self.cursor_x,
                                y: self.cursor_y,
                                button: btn,
                            });
                        }
                    }
                }
                WL_POINTER_EVENT_AXIS => {
                    let _time = read_u32(payload, &mut off)?;
                    let axis = read_u32(payload, &mut off)?;
                    let value_fixed = read_i32(payload, &mut off)?;
                    let delta = -(value_fixed as f32) / 256.0;
                    if let Some(events) = out {
                        if axis == 0 {
                            events.push(WindowEvent::Scroll {
                                dx: 0.0,
                                dy: delta,
                                mods: self.mods,
                            });
                        } else if axis == 1 {
                            events.push(WindowEvent::Scroll {
                                dx: delta,
                                dy: 0.0,
                                mods: self.mods,
                            });
                        }
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if opcode == WL_BUFFER_EVENT_RELEASE {
            let released = if obj_id == self.buf_ids[0] {
                Some(0)
            } else if obj_id == self.buf_ids[1] {
                Some(1)
            } else {
                None
            };
            if let Some(slot) = released {
                self.buf_busy[slot] = false;
                if self.buf_busy[self.active_buf] {
                    self.active_buf = slot;
                }
            }
        }

        Ok(())
    }

    fn bind_global(&mut self, name: u32, iface: &[u8], version: u32) -> Result<(), PdfError> {
        let (target_ver, slot): (u32, u8) = match iface {
            b"wl_compositor" if self.compositor_id == 0 => (version.min(4), 0),
            b"wl_shm" if self.shm_id == 0 => (version.min(1), 1),
            b"xdg_wm_base" if self.xdg_wm_base_id == 0 => (version.min(1), 2),
            b"wl_seat" if self.seat_id == 0 => (version.min(5), 3),
            _ => return Ok(()),
        };

        let new_id = self.alloc_id()?;
        let start = begin_msg(&mut self.tx_buf, WL_REGISTRY_ID, WL_REGISTRY_BIND);
        self.tx_buf.extend_from_slice(&name.to_le_bytes());
        push_str(&mut self.tx_buf, iface)?;
        self.tx_buf.extend_from_slice(&target_ver.to_le_bytes());
        self.tx_buf.extend_from_slice(&new_id.to_le_bytes());
        end_msg(&mut self.tx_buf, start)?;

        match slot {
            0 => {
                self.compositor_id = new_id;
                self.compositor_ver = target_ver;
            }
            1 => self.shm_id = new_id,
            2 => self.xdg_wm_base_id = new_id,
            3 => self.seat_id = new_id,
            _ => {}
        }
        Ok(())
    }
}

impl Drop for WaylandWindow {
    fn drop(&mut self) {
        if self.surface_id != 0 && self.sock_fd >= 0 {
            for slot in 0..2 {
                if self.buf_ids[slot] != 0 {
                    push_words(&mut self.tx_buf, self.buf_ids[slot], WL_BUFFER_DESTROY, &[]);
                }
            }
            if self.pool_id != 0 {
                push_words(&mut self.tx_buf, self.pool_id, WL_SHM_POOL_DESTROY, &[]);
            }
            push_words(&mut self.tx_buf, self.surface_id, WL_SURFACE_DESTROY, &[]);
            let _ = self.flush_tx();
        }
        if let Some(ptr) = self.shm_ptr.take() {
            // SAFETY: `ptr..ptr + self.shm_size` is an active mapping owned exclusively by `self`.
            let _ = unsafe { sys::munmap_region(ptr, self.shm_size) };
            self.shm_size = 0;
        }
        for fd in self.retired_fds.drain(..) {
            if fd >= 0 {
                // SAFETY: `fd` is a retired `memfd` owned exclusively by `self`.
                let _ = unsafe { sys::close_fd(fd) };
            }
        }
        if self.shm_fd >= 0 {
            // SAFETY: `self.shm_fd` is owned exclusively by `self`.
            let _ = unsafe { sys::close_fd(self.shm_fd) };
            self.shm_fd = -1;
        }
        if self.sock_fd >= 0 {
            // SAFETY: `self.sock_fd` is owned exclusively by `self`.
            let _ = unsafe { sys::close_fd(self.sock_fd) };
            self.sock_fd = -1;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Key;

    struct FdGuard(i32);

    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: `self.0` is an open test fd owned exclusively by `FdGuard`.
                let _ = unsafe { sys::close_fd(self.0) };
                self.0 = -1;
            }
        }
    }

    #[test]
    fn wire_header_and_padded_string_roundtrip() {
        let mut buf = Vec::new();
        push_words(&mut buf, 42, 7, &[10, 20]);
        assert_eq!(buf.len(), 16);
        assert_eq!(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), 42);
        let hdr = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        assert_eq!(hdr >> 16, 16);
        assert_eq!(hdr & 0xFFFF, 7);
        assert_eq!(u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]), 10);
        assert_eq!(u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]), 20);

        // String padding cases: "", "a", "abcd", "wl_compositor"
        let cases: &[&[u8]] = &[b"", b"a", b"abcd", b"wl_compositor"];
        let mut sbuf = Vec::new();
        for &s in cases {
            push_str(&mut sbuf, s).expect("push_str");
        }
        assert_eq!(sbuf.len() % 4, 0);

        let mut off = 0usize;
        for &expected in cases {
            let decoded = read_str(&sbuf, &mut off).expect("read_str");
            assert_eq!(decoded, expected);
        }
        assert_eq!(off, sbuf.len());

        // Length 0 encodes a null/empty string without trailing NUL bytes.
        let null_str = [0u8; 4];
        let mut null_off = 0usize;
        assert_eq!(read_str(&null_str, &mut null_off).unwrap(), b"");
        assert_eq!(null_off, 4);
    }

    #[test]
    fn evdev_keycode_and_modifier_mapping() {
        assert_eq!(evdev_to_key(36, false), Some(Key::Char(b'j')));
        assert_eq!(evdev_to_key(36, true), Some(Key::Char(b'J')));
        assert_eq!(evdev_to_key(37, false), Some(Key::Char(b'k')));
        assert_eq!(evdev_to_key(34, false), Some(Key::Char(b'g')));
        assert_eq!(evdev_to_key(34, true), Some(Key::Char(b'G')));
        assert_eq!(evdev_to_key(33, false), Some(Key::Char(b'f')));
        assert_eq!(evdev_to_key(12, false), Some(Key::Minus));
        assert_eq!(evdev_to_key(13, false), Some(Key::Char(b'=')));
        assert_eq!(evdev_to_key(13, true), Some(Key::Plus));
        assert_eq!(evdev_to_key(39, false), Some(Key::Char(b';')));
        assert_eq!(evdev_to_key(39, true), Some(Key::Char(b':')));
        assert_eq!(evdev_to_key(104, false), Some(Key::PageUp));
        assert_eq!(evdev_to_key(109, false), Some(Key::PageDown));
        assert_eq!(evdev_to_key(102, false), Some(Key::Home));
        assert_eq!(evdev_to_key(107, false), Some(Key::End));
        assert_eq!(evdev_to_key(103, false), Some(Key::Up));
        assert_eq!(evdev_to_key(108, false), Some(Key::Down));
        assert_eq!(evdev_to_key(105, false), Some(Key::Left));
        assert_eq!(evdev_to_key(106, false), Some(Key::Right));
        assert_eq!(evdev_to_key(28, false), Some(Key::Enter));
        assert_eq!(evdev_to_key(1, false), Some(Key::Escape));
        assert_eq!(evdev_to_key(14, false), Some(Key::Backspace));
        assert_eq!(evdev_to_key(2, false), Some(Key::Char(b'1')));
        assert_eq!(evdev_to_key(11, false), Some(Key::Char(b'0')));
    }

    fn srv_send_all(fd: i32, data: &[u8]) {
        let mut off = 0usize;
        while off < data.len() {
            // SAFETY: `fd` is a valid connected socket owned by the mock compositor thread.
            let revents = unsafe { sys::poll_fd(fd, POLLOUT, 500) }.expect("srv poll POLLOUT");
            assert_ne!(revents & POLLOUT, 0, "srv POLLOUT timeout");
            // SAFETY: `fd` is valid and `data[off..]` is readable.
            match unsafe { sys::send_bytes_with_fd(fd, &data[off..], None) } {
                Ok(n) => {
                    assert!(n > 0, "srv send returned 0");
                    off += n;
                }
                Err(PdfError::SyscallFailed { errno: EAGAIN, .. }) => continue,
                Err(err) => panic!("srv send error: {err}"),
            }
        }
    }

    fn srv_read_into(fd: i32, rx: &mut Vec<u8>, fds: &mut Vec<i32>) {
        // SAFETY: `fd` is a valid connected socket owned by the mock compositor thread.
        let revents = unsafe { sys::poll_fd(fd, POLLIN, 500) }.expect("srv poll POLLIN");
        assert_ne!(revents & POLLIN, 0, "srv POLLIN timeout");
        let mut tmp = [0u8; 2048];
        // SAFETY: `fd` is valid and `tmp` is writable.
        if let Some((n, opt_fd)) =
            unsafe { sys::recv_bytes_with_fd(fd, &mut tmp) }.expect("srv recv")
        {
            assert!(n > 0, "srv unexpected EOF");
            rx.extend_from_slice(&tmp[..n]);
            if let Some(passed) = opt_fd {
                fds.push(passed);
            }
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
            srv_read_into(fd, rx, fds);
        }
    }

    #[test]
    fn mock_compositor_full_roundtrip() {
        let (client_fd, server_fd) = sys::unix_socketpair(true).expect("unix_socketpair");

        let server = std::thread::spawn(move || {
            let _srv_guard = FdGuard(server_fd);
            let mut rx = Vec::new();
            let mut got_fds = Vec::new();

            // 1. Expect wl_display.get_registry + wl_display.sync
            let (obj0, op0, p0) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            assert_eq!((obj0, op0), (WL_DISPLAY_ID, WL_DISPLAY_GET_REGISTRY));
            let mut off = 0;
            let reg_id = read_u32(&p0, &mut off).unwrap();
            assert_eq!(reg_id, WL_REGISTRY_ID);

            let (obj1, op1, p1) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            assert_eq!((obj1, op1), (WL_DISPLAY_ID, WL_DISPLAY_SYNC));
            off = 0;
            let sync_cb_id = read_u32(&p1, &mut off).unwrap();

            // Send registry globals + sync done
            let mut out = Vec::new();
            for &(name, iface, ver) in &[
                (1u32, b"wl_compositor".as_slice(), 4u32),
                (2, b"wl_shm".as_slice(), 1),
                (3, b"xdg_wm_base".as_slice(), 1),
                (4, b"wl_seat".as_slice(), 5),
            ] {
                let s = begin_msg(&mut out, WL_REGISTRY_ID, WL_REGISTRY_EVENT_GLOBAL);
                out.extend_from_slice(&name.to_le_bytes());
                push_str(&mut out, iface).unwrap();
                out.extend_from_slice(&ver.to_le_bytes());
                end_msg(&mut out, s).unwrap();
            }
            push_words(&mut out, sync_cb_id, WL_CALLBACK_EVENT_DONE, &[0]);
            srv_send_all(server_fd, &out);

            // 2. Expect bindings + surface/xdg/shm creation + initial commit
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
                    let _name = read_u32(&payload, &mut o).unwrap();
                    let iface = read_str(&payload, &mut o).unwrap();
                    let _ver = read_u32(&payload, &mut o).unwrap();
                    let new_id = read_u32(&payload, &mut o).unwrap();
                    match iface {
                        b"wl_compositor" => compositor_id = new_id,
                        b"wl_shm" => shm_id = new_id,
                        b"xdg_wm_base" => xdg_wm_base_id = new_id,
                        b"wl_seat" => seat_id = new_id,
                        _ => panic!("unexpected bind"),
                    }
                } else if obj == compositor_id && op == WL_COMPOSITOR_CREATE_SURFACE {
                    surface_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == xdg_wm_base_id && op == XDG_WM_BASE_GET_XDG_SURFACE {
                    xdg_surface_id = read_u32(&payload, &mut o).unwrap();
                    assert_eq!(read_u32(&payload, &mut o).unwrap(), surface_id);
                } else if obj == xdg_surface_id && op == XDG_SURFACE_GET_TOPLEVEL {
                    xdg_toplevel_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == xdg_toplevel_id && op == XDG_TOPLEVEL_SET_TITLE {
                    assert_eq!(read_str(&payload, &mut o).unwrap(), b"zpdf-test");
                    got_title = true;
                } else if obj == shm_id && op == WL_SHM_CREATE_POOL {
                    pool_id = read_u32(&payload, &mut o).unwrap();
                    let size = read_i32(&payload, &mut o).unwrap();
                    assert_eq!(size, 64 * 32 * 4 * 2);
                } else if obj == pool_id && op == WL_SHM_POOL_CREATE_BUFFER {
                    let id = read_u32(&payload, &mut o).unwrap();
                    if buf0_id == 0 {
                        buf0_id = id;
                    }
                } else if obj == surface_id && op == WL_SURFACE_COMMIT {
                    break;
                }
            }

            assert!(got_title);
            assert_eq!(got_fds.len(), 1, "expected SCM_RIGHTS shm fd");
            let shm_fd_guard = FdGuard(got_fds.pop().unwrap());
            // SAFETY: `shm_fd_guard.0` is a valid received memfd.
            let st = unsafe { sys::fstat_fd(shm_fd_guard.0) }.expect("fstat shm fd");
            assert_eq!(st.st_size, (64 * 32 * 4 * 2) as i64);

            // 3. Send xdg_wm_base.ping, xdg_surface.configure, wl_seat.capabilities(3)
            out.clear();
            push_words(&mut out, xdg_wm_base_id, XDG_WM_BASE_EVENT_PING, &[77]);
            push_words(&mut out, xdg_surface_id, XDG_SURFACE_EVENT_CONFIGURE, &[88]);
            push_words(&mut out, seat_id, WL_SEAT_EVENT_CAPABILITIES, &[3]);
            srv_send_all(server_fd, &out);

            // 4. Expect pong(77), ack_configure(88), get_pointer, get_keyboard, attach/damage_buffer/commit
            let mut got_pong = false;
            let mut got_ack = false;
            let mut pointer_id = 0u32;
            let mut keyboard_id = 0u32;
            let mut got_attach = false;
            let mut got_damage_buffer = false;

            loop {
                let (obj, op, payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                let mut o = 0;
                if obj == xdg_wm_base_id && op == XDG_WM_BASE_PONG {
                    assert_eq!(read_u32(&payload, &mut o).unwrap(), 77);
                    got_pong = true;
                } else if obj == xdg_surface_id && op == XDG_SURFACE_ACK_CONFIGURE {
                    assert_eq!(read_u32(&payload, &mut o).unwrap(), 88);
                    got_ack = true;
                } else if obj == seat_id && op == WL_SEAT_GET_POINTER {
                    pointer_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == seat_id && op == WL_SEAT_GET_KEYBOARD {
                    keyboard_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == surface_id && op == WL_SURFACE_ATTACH {
                    assert_eq!(read_u32(&payload, &mut o).unwrap(), buf0_id);
                    got_attach = true;
                } else if obj == surface_id && op == WL_SURFACE_DAMAGE_BUFFER {
                    assert_eq!(read_i32(&payload, &mut o).unwrap(), 1);
                    assert_eq!(read_i32(&payload, &mut o).unwrap(), 2);
                    assert_eq!(read_i32(&payload, &mut o).unwrap(), 10);
                    assert_eq!(read_i32(&payload, &mut o).unwrap(), 12);
                    got_damage_buffer = true;
                } else if obj == surface_id && op == WL_SURFACE_COMMIT {
                    break;
                }
            }

            assert!(got_pong && got_ack && pointer_id != 0 && keyboard_id != 0);
            assert!(got_attach && got_damage_buffer);

            // Verify pixel written by client via shared memfd
            // SAFETY: `shm_fd_guard.0` is a valid memfd of size `64 * 32 * 4 * 2`.
            let mapped =
                unsafe { sys::mmap_file_ro(64 * 32 * 4 * 2, shm_fd_guard.0) }.expect("mmap shm fd");
            // SAFETY: `mapped` is 4096-byte aligned and covers at least 4 bytes.
            let first_pixel = unsafe { core::ptr::read_volatile(mapped.as_ptr().cast::<u32>()) };
            // SAFETY: `mapped` was just mapped above and no references remain.
            unsafe { sys::munmap_region(mapped, 64 * 32 * 4 * 2) }.expect("munmap shm");
            assert_eq!(first_pixel, 0x0011_2233);

            // 5. Send buffer.release, keyboard.modifiers(4), keyboard.key(33=f), pointer.axis, xdg_toplevel.close
            out.clear();
            push_words(&mut out, buf0_id, WL_BUFFER_EVENT_RELEASE, &[]);
            push_words(
                &mut out,
                keyboard_id,
                WL_KEYBOARD_EVENT_MODIFIERS,
                &[1, 4, 0, 0, 0],
            );
            push_words(
                &mut out,
                keyboard_id,
                WL_KEYBOARD_EVENT_KEY,
                &[2, 100, 33, 1],
            );
            push_words(
                &mut out,
                pointer_id,
                WL_POINTER_EVENT_AXIS,
                &[101, 0, (-512i32) as u32],
            );
            push_words(&mut out, xdg_toplevel_id, XDG_TOPLEVEL_EVENT_CLOSE, &[]);
            srv_send_all(server_fd, &out);

            // Wait briefly for client shutdown/destroy before closing server fd
            // SAFETY: `server_fd` is a valid open socket fd owned by this thread.
            let _ = unsafe { sys::poll_fd(server_fd, POLLIN, 200) };
        });

        let mut win = WaylandWindow::connect_fd(client_fd, 64, 32, "zpdf-test")
            .expect("WaylandWindow::connect_fd");
        assert_eq!(win.size(), (64, 32));

        win.framebuffer_mut()[0] = 0x0011_2233;
        win.present_dirty(&[[1, 2, 10, 12]]).expect("present_dirty");

        let mut events = Vec::new();
        for _ in 0..10 {
            if events.len() >= 3 {
                break;
            }
            win.poll_events(200, &mut events).expect("poll_events");
        }

        assert_eq!(
            events,
            vec![
                WindowEvent::KeyDown {
                    key: Key::Char(b'f'),
                    mods: Modifiers {
                        ctrl: true,
                        shift: false,
                        alt: false,
                    },
                },
                WindowEvent::Scroll {
                    dx: 0.0,
                    dy: 2.0,
                    mods: Modifiers {
                        ctrl: true,
                        shift: false,
                        alt: false,
                    },
                },
                WindowEvent::Close,
            ]
        );
        assert!(
            !win.buf_busy[0],
            "wl_buffer.release should clear buf_busy[0]"
        );

        drop(win);
        server.join().expect("mock compositor thread panicked");
    }

    #[test]
    fn partial_read_pointer_and_resize() {
        let (client_fd, server_fd) = sys::unix_socketpair(true).expect("unix_socketpair");

        let server = std::thread::spawn(move || {
            let _srv_guard = FdGuard(server_fd);
            let mut rx = Vec::new();
            let mut got_fds = Vec::new();

            let (_, _, _) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            let (_, _, p1) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
            let mut off = 0;
            let sync_cb_id = read_u32(&p1, &mut off).unwrap();

            let mut out = Vec::new();
            for &(name, iface, ver) in &[
                (1u32, b"wl_compositor".as_slice(), 4u32),
                (2, b"wl_shm".as_slice(), 1),
                (3, b"xdg_wm_base".as_slice(), 1),
                (4, b"wl_seat".as_slice(), 5),
            ] {
                let s = begin_msg(&mut out, WL_REGISTRY_ID, WL_REGISTRY_EVENT_GLOBAL);
                out.extend_from_slice(&name.to_le_bytes());
                push_str(&mut out, iface).unwrap();
                out.extend_from_slice(&ver.to_le_bytes());
                end_msg(&mut out, s).unwrap();
            }
            push_words(&mut out, sync_cb_id, WL_CALLBACK_EVENT_DONE, &[0]);
            srv_send_all(server_fd, &out);

            let mut compositor_id = 0u32;
            let mut shm_id = 0u32;
            let mut xdg_wm_base_id = 0u32;
            let mut seat_id = 0u32;
            let mut surface_id = 0u32;
            let mut xdg_surface_id = 0u32;
            let mut xdg_toplevel_id = 0u32;

            loop {
                let (obj, op, payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                let mut o = 0;
                if obj == WL_REGISTRY_ID && op == WL_REGISTRY_BIND {
                    let _ = read_u32(&payload, &mut o).unwrap();
                    let iface = read_str(&payload, &mut o).unwrap();
                    let _ = read_u32(&payload, &mut o).unwrap();
                    let new_id = read_u32(&payload, &mut o).unwrap();
                    match iface {
                        b"wl_compositor" => compositor_id = new_id,
                        b"wl_shm" => shm_id = new_id,
                        b"xdg_wm_base" => xdg_wm_base_id = new_id,
                        b"wl_seat" => seat_id = new_id,
                        _ => {}
                    }
                } else if obj == compositor_id && op == WL_COMPOSITOR_CREATE_SURFACE {
                    surface_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == xdg_wm_base_id && op == XDG_WM_BASE_GET_XDG_SURFACE {
                    xdg_surface_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == xdg_surface_id && op == XDG_SURFACE_GET_TOPLEVEL {
                    xdg_toplevel_id = read_u32(&payload, &mut o).unwrap();
                } else if obj == shm_id && op == WL_SHM_CREATE_POOL {
                    if let Some(fd) = got_fds.pop() {
                        // SAFETY: `fd` is an open test fd received via `SCM_RIGHTS`.
                        let _ = unsafe { sys::close_fd(fd) };
                    }
                } else if obj == surface_id && op == WL_SURFACE_COMMIT {
                    break;
                }
            }

            out.clear();
            push_words(&mut out, xdg_surface_id, XDG_SURFACE_EVENT_CONFIGURE, &[1]);
            push_words(&mut out, seat_id, WL_SEAT_EVENT_CAPABILITIES, &[1]);
            srv_send_all(server_fd, &out);

            let mut pointer_id = 0u32;
            while pointer_id == 0 {
                let (obj, op, payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                let mut o = 0;
                if obj == seat_id && op == WL_SEAT_GET_POINTER {
                    pointer_id = read_u32(&payload, &mut o).unwrap();
                }
            }

            // Send pointer motion split across two writes + button + resize configure
            let mut batch = Vec::new();
            push_words(
                &mut batch,
                pointer_id,
                WL_POINTER_EVENT_MOTION,
                &[10, (12 << 8) as u32, (24 << 8) as u32],
            );
            push_words(
                &mut batch,
                pointer_id,
                WL_POINTER_EVENT_BUTTON,
                &[2, 11, BTN_LEFT, 1],
            );
            let cfg_start = begin_msg(&mut batch, xdg_toplevel_id, XDG_TOPLEVEL_EVENT_CONFIGURE);
            batch.extend_from_slice(&120i32.to_le_bytes());
            batch.extend_from_slice(&80i32.to_le_bytes());
            batch.extend_from_slice(&0u32.to_le_bytes()); // empty states array
            end_msg(&mut batch, cfg_start).unwrap();
            push_words(
                &mut batch,
                xdg_surface_id,
                XDG_SURFACE_EVENT_CONFIGURE,
                &[2],
            );

            srv_send_all(server_fd, &batch[..10]);
            std::thread::sleep(std::time::Duration::from_millis(10));
            srv_send_all(server_fd, &batch[10..]);

            // Drain client messages until the resized shm pool and its SCM_RIGHTS fd arrive.
            loop {
                let (obj, op, _payload) = srv_next_msg(server_fd, &mut rx, &mut got_fds);
                if obj == shm_id && op == WL_SHM_CREATE_POOL {
                    break;
                }
            }
            for fd in got_fds.drain(..) {
                // SAFETY: `fd` is an open test fd received via `SCM_RIGHTS`.
                let _ = unsafe { sys::close_fd(fd) };
            }
        });

        let mut win = WaylandWindow::connect_fd(client_fd, 64, 32, "resize-test")
            .expect("WaylandWindow::connect_fd");

        let mut events = Vec::new();
        for _ in 0..10 {
            if events.len() >= 3 {
                break;
            }
            win.poll_events(200, &mut events).expect("poll_events");
        }

        assert_eq!(
            events,
            vec![
                WindowEvent::MouseMove { x: 12, y: 24 },
                WindowEvent::MouseDown {
                    x: 12,
                    y: 24,
                    button: 1,
                },
                WindowEvent::Resize {
                    width: 120,
                    height: 80,
                },
            ]
        );
        assert_eq!(win.size(), (120, 80));
        assert_eq!(win.framebuffer_mut().len(), 120 * 80);

        drop(win);
        server.join().expect("resize mock thread panicked");
    }
}
