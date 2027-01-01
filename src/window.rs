//! Backend-agnostic window input event types and native Wayland/X11/Cocoa wrapper for `zpdf`.

use crate::PdfError;
#[cfg(target_os = "macos")]
use crate::macos::MacosWindow;
#[cfg(target_os = "linux")]
use crate::wayland::WaylandWindow;
#[cfg(target_os = "linux")]
use crate::x11::X11Window;

/// Active keyboard modifier state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modifiers {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

/// Logical key codes produced by native Wayland and X11 backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Char(u8),
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Home,
    End,
    Enter,
    Backspace,
    Escape,
    Plus,
    Minus,
}

/// Maps a Linux evdev keycode and active `shift` state to a logical [`Key`].
#[cfg(any(target_os = "linux", test))]
pub(crate) fn evdev_to_key(code: u32, shift: bool) -> Option<Key> {
    const ROW_QWERTY: &[u8; 10] = b"qwertyuiop";
    const ROW_ASDF: &[u8; 9] = b"asdfghjkl";
    const ROW_ZXCV: &[u8; 7] = b"zxcvbnm";

    match code {
        1 => Some(Key::Escape),
        2..=10 => Some(Key::Char(b'1' + (code - 2) as u8)),
        11 => Some(Key::Char(b'0')),
        12 | 74 => Some(Key::Minus),
        13 => Some(if shift { Key::Plus } else { Key::Char(b'=') }),
        78 => Some(Key::Plus),
        14 => Some(Key::Backspace),
        15 => Some(Key::Char(b'\t')),
        16..=25 => {
            let ch = ROW_QWERTY[(code - 16) as usize];
            Some(Key::Char(if shift { ch - 32 } else { ch }))
        }
        28 | 96 => Some(Key::Enter),
        30..=38 => {
            let ch = ROW_ASDF[(code - 30) as usize];
            Some(Key::Char(if shift { ch - 32 } else { ch }))
        }
        39 => Some(Key::Char(if shift { b':' } else { b';' })),
        44..=50 => {
            let ch = ROW_ZXCV[(code - 44) as usize];
            Some(Key::Char(if shift { ch - 32 } else { ch }))
        }
        51 => Some(Key::Char(if shift { b'<' } else { b',' })),
        52 => Some(Key::Char(if shift { b'>' } else { b'.' })),
        53 => Some(Key::Char(if shift { b'?' } else { b'/' })),
        57 => Some(Key::Char(b' ')),
        102 => Some(Key::Home),
        103 => Some(Key::Up),
        104 => Some(Key::PageUp),
        105 => Some(Key::Left),
        106 => Some(Key::Right),
        107 => Some(Key::End),
        108 => Some(Key::Down),
        109 => Some(Key::PageDown),
        _ => None,
    }
}

/// Window and input events dispatched to the PDF viewer engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowEvent {
    KeyDown { key: Key, mods: Modifiers },
    Scroll { dx: f32, dy: f32, mods: Modifiers },
    MouseDown { x: i32, y: i32, button: u8 },
    MouseUp { x: i32, y: i32, button: u8 },
    MouseMove { x: i32, y: i32 },
    Resize { width: u32, height: u32 },
    Expose,
    Close,
}

/// Concrete native window backend (Wayland/X11 on Linux, Cocoa on macOS; zero vtables).
pub enum NativeWindow {
    #[cfg(target_os = "linux")]
    Wayland(WaylandWindow),
    #[cfg(target_os = "linux")]
    X11(X11Window),
    #[cfg(target_os = "macos")]
    Macos(MacosWindow),
}

impl NativeWindow {
    /// Opens a native window of `width x height`.
    pub fn open(width: u32, height: u32, title: &str) -> Result<Self, PdfError> {
        #[cfg(target_os = "linux")]
        {
            WaylandWindow::connect(width, height, title)
                .map(Self::Wayland)
                .or_else(|_| X11Window::connect(width, height, title).map(Self::X11))
        }
        #[cfg(target_os = "macos")]
        {
            MacosWindow::connect(width, height, title).map(Self::Macos)
        }
    }

    /// Returns the current `(width, height)` of the window in pixels.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(w) => w.size(),
            #[cfg(target_os = "linux")]
            Self::X11(w) => w.size(),
            #[cfg(target_os = "macos")]
            Self::Macos(w) => w.size(),
        }
    }

    /// Returns mutable access to the `XRGB8888` pixel framebuffer (`width * height` pixels).
    #[inline]
    pub fn framebuffer_mut(&mut self) -> &mut [u32] {
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(w) => w.framebuffer_mut(),
            #[cfg(target_os = "linux")]
            Self::X11(w) => w.framebuffer_mut(),
            #[cfg(target_os = "macos")]
            Self::Macos(w) => w.framebuffer_mut(),
        }
    }

    /// Presents `dirty_rects` (`[x, y, w, h]`), or the full framebuffer if `dirty_rects` is empty.
    #[inline]
    pub fn present_dirty(&mut self, dirty_rects: &[[i32; 4]]) -> Result<(), PdfError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(w) => w.present_dirty(dirty_rects),
            #[cfg(target_os = "linux")]
            Self::X11(w) => w.present_dirty(dirty_rects),
            #[cfg(target_os = "macos")]
            Self::Macos(w) => w.present_dirty(dirty_rects),
        }
    }

    /// Polls the display connection up to `timeout_ms` and appends decoded events to `out`.
    #[inline]
    pub fn poll_events(
        &mut self,
        timeout_ms: i32,
        out: &mut Vec<WindowEvent>,
    ) -> Result<(), PdfError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(w) => w.poll_events(timeout_ms, out),
            #[cfg(target_os = "linux")]
            Self::X11(w) => w.poll_events(timeout_ms, out),
            #[cfg(target_os = "macos")]
            Self::Macos(w) => w.poll_events(timeout_ms, out),
        }
    }

    /// Returns `"wayland"`, `"x11"`, or `"cocoa"` identifying the active native backend.
    #[inline]
    pub fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(_) => "wayland",
            #[cfg(target_os = "linux")]
            Self::X11(_) => "x11",
            #[cfg(target_os = "macos")]
            Self::Macos(_) => "cocoa",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evdev_to_key_covers_navigation_punctuation_and_letters() {
        assert_eq!(evdev_to_key(1, false), Some(Key::Escape));
        assert_eq!(evdev_to_key(14, false), Some(Key::Backspace));
        assert_eq!(evdev_to_key(15, false), Some(Key::Char(b'\t')));
        assert_eq!(evdev_to_key(28, false), Some(Key::Enter));
        assert_eq!(evdev_to_key(96, false), Some(Key::Enter));
        assert_eq!(evdev_to_key(74, false), Some(Key::Minus));
        assert_eq!(evdev_to_key(78, false), Some(Key::Plus));
        assert_eq!(evdev_to_key(51, false), Some(Key::Char(b',')));
        assert_eq!(evdev_to_key(51, true), Some(Key::Char(b'<')));
        assert_eq!(evdev_to_key(52, false), Some(Key::Char(b'.')));
        assert_eq!(evdev_to_key(52, true), Some(Key::Char(b'>')));
        assert_eq!(evdev_to_key(53, false), Some(Key::Char(b'/')));
        assert_eq!(evdev_to_key(53, true), Some(Key::Char(b'?')));
        assert_eq!(evdev_to_key(57, false), Some(Key::Char(b' ')));
        assert_eq!(evdev_to_key(16, false), Some(Key::Char(b'q')));
        assert_eq!(evdev_to_key(16, true), Some(Key::Char(b'Q')));
        assert_eq!(evdev_to_key(50, false), Some(Key::Char(b'm')));
        assert_eq!(evdev_to_key(50, true), Some(Key::Char(b'M')));
        assert_eq!(evdev_to_key(0, false), None);
    }
}
