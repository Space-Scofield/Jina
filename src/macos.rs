//! Native zero-dependency macOS Cocoa (`AppKit`) + `CoreGraphics` window backend for `zpdf`.
//!
//! Uses direct Objective-C runtime (`objc_msgSend` transmuted to exact fixed-arity signatures
//! for ARM64 ABI compliance) and presents `XRGB8888` framebuffers via `CGImage` assigned to a
//! layer-backed `NSView`.

use core::ffi::c_void;
use core::mem::transmute;
use core::ptr;

use crate::PdfError;
use crate::window::{Key, Modifiers, WindowEvent};

type Id = *mut c_void;
type Sel = *mut c_void;
type Class = *mut c_void;
type CGColorSpaceRef = *mut c_void;
type CGDataProviderRef = *mut c_void;
type CGImageRef = *mut c_void;
type CFDataRef = *const c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

// AppKit / CoreGraphics constants.
const NS_WINDOW_STYLE_MASK_TITLED: usize = 1 << 0;
const NS_WINDOW_STYLE_MASK_CLOSABLE: usize = 1 << 1;
const NS_WINDOW_STYLE_MASK_MINIATURIZABLE: usize = 1 << 2;
const NS_WINDOW_STYLE_MASK_RESIZABLE: usize = 1 << 3;
const NS_BACKING_STORE_BUFFERED: usize = 2;
const NS_APPLICATION_ACTIVATION_POLICY_REGULAR: isize = 0;
const NS_EVENT_MASK_ANY: u64 = u64::MAX;

// NSEventType values.
const NS_EVENT_TYPE_LEFT_MOUSE_DOWN: usize = 1;
const NS_EVENT_TYPE_LEFT_MOUSE_UP: usize = 2;
const NS_EVENT_TYPE_MOUSE_MOVED: usize = 5;
const NS_EVENT_TYPE_LEFT_MOUSE_DRAGGED: usize = 6;
const NS_EVENT_TYPE_KEY_DOWN: usize = 10;
const NS_EVENT_TYPE_SCROLL_WHEEL: usize = 22;

// NSEventModifierFlags masks.
const NS_EVENT_MOD_SHIFT: usize = 1 << 17;
const NS_EVENT_MOD_CONTROL: usize = 1 << 18;
const NS_EVENT_MOD_OPTION: usize = 1 << 19;
const NS_EVENT_MOD_COMMAND: usize = 1 << 20;

// kCGBitmapByteOrder32Little (2 << 12 = 0x2000) | kCGImageAlphaNoneSkipFirst (6) = 0x2006.
const CG_BITMAP_INFO_XRGB8888_LE: u32 = 0x2006;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const u8) -> Class;
    fn sel_registerName(name: *const u8) -> Sel;
    fn objc_msgSend();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> CFDataRef;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorSpaceCreateDeviceRGB() -> CGColorSpaceRef;
    fn CGColorSpaceRelease(space: CGColorSpaceRef);
    fn CGDataProviderCreateWithCFData(data: CFDataRef) -> CGDataProviderRef;
    fn CGDataProviderRelease(provider: CGDataProviderRef);
    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: CGColorSpaceRef,
        bitmap_info: u32,
        provider: CGDataProviderRef,
        decode: *const f64,
        should_interpolate: bool,
        intent: i32,
    ) -> CGImageRef;
    fn CGImageRelease(image: CGImageRef);
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    static NSDefaultRunLoopMode: Id;
}

// Force AppKit linkage so NSApplication/NSWindow/NSEvent classes exist at runtime.
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}

#[inline]
fn class(name: &core::ffi::CStr) -> Class {
    // SAFETY: `name` is a valid NUL-terminated static C string.
    unsafe { objc_getClass(name.as_ptr().cast::<u8>()) }
}

#[inline]
fn sel(name: &core::ffi::CStr) -> Sel {
    // SAFETY: `name` is a valid NUL-terminated static C string.
    unsafe { sel_registerName(name.as_ptr().cast::<u8>()) }
}

#[inline]
unsafe fn msg_id_0(obj: Id, s: Sel) -> Id {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> id`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_void_0(obj: Id, s: Sel) {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> void`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) = transmute(objc_msgSend as *const ());
        f(obj, s);
    }
}

#[inline]
unsafe fn msg_bool_0(obj: Id, s: Sel) -> bool {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> BOOL`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> i8 = transmute(objc_msgSend as *const ());
        f(obj, s) != 0
    }
}

#[inline]
unsafe fn msg_usize_0(obj: Id, s: Sel) -> usize {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> NSUInteger`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_f64_0(obj: Id, s: Sel) -> f64 {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> CGFloat`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> f64 = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_u16_0(obj: Id, s: Sel) -> u16 {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `() -> unsigned short`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> u16 = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_void_1_id(obj: Id, s: Sel, arg: Id) {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `(id) -> void`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) = transmute(objc_msgSend as *const ());
        f(obj, s, arg);
    }
}

#[inline]
unsafe fn msg_void_1_bool(obj: Id, s: Sel, arg: bool) {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `(BOOL) -> void`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, i8) = transmute(objc_msgSend as *const ());
        f(obj, s, i8::from(arg));
    }
}

#[inline]
unsafe fn msg_bool_1_isize(obj: Id, s: Sel, arg: isize) -> bool {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `(NSInteger) -> BOOL`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, isize) -> i8 = transmute(objc_msgSend as *const ());
        f(obj, s, arg) != 0
    }
}

#[inline]
unsafe fn msg_id_1_cstr(obj: Id, s: Sel, arg: *const u8) -> Id {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `(const char *) -> id`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, *const u8) -> Id =
            transmute(objc_msgSend as *const ());
        f(obj, s, arg)
    }
}

#[inline]
unsafe fn msg_id_1_f64(obj: Id, s: Sel, arg: f64) -> Id {
    // SAFETY: Caller ensures `obj` responds to `s` with signature `(NSTimeInterval) -> id`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, f64) -> Id = transmute(objc_msgSend as *const ());
        f(obj, s, arg)
    }
}

#[inline]
unsafe fn msg_id_init_window(
    obj: Id,
    s: Sel,
    rect: CGRect,
    style: usize,
    backing: usize,
    defer: bool,
) -> Id {
    // SAFETY: Caller ensures `obj` is an allocated `NSWindow` and `s` is
    // `initWithContentRect:styleMask:backing:defer:`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, CGRect, usize, usize, i8) -> Id =
            transmute(objc_msgSend as *const ());
        f(obj, s, rect, style, backing, i8::from(defer))
    }
}

#[inline]
unsafe fn msg_id_next_event(obj: Id, s: Sel, mask: u64, until: Id, mode: Id, dequeue: bool) -> Id {
    // SAFETY: Caller ensures `obj` is `NSApp` and `s` is
    // `nextEventMatchingMask:untilDate:inMode:dequeue:`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, u64, Id, Id, i8) -> Id =
            transmute(objc_msgSend as *const ());
        f(obj, s, mask, until, mode, i8::from(dequeue))
    }
}

#[inline]
unsafe fn msg_rect_0(obj: Id, s: Sel) -> CGRect {
    // SAFETY: On ARM64, structs are returned indirectly via x8 using normal `objc_msgSend`.
    // On x86-64, 32-byte `CGRect` requires `objc_msgSend_stret`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> CGRect = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> CGRect = transmute(objc_msgSend_stret as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_point_0(obj: Id, s: Sel) -> CGPoint {
    // SAFETY: 16-byte `CGPoint` returns in two float registers on both ARM64 and x86-64.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> CGPoint = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

#[inline]
unsafe fn msg_utf8_0(obj: Id, s: Sel) -> *const u8 {
    // SAFETY: Caller ensures `obj` responds to `s` returning `const char *`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> *const u8 = transmute(objc_msgSend as *const ());
        f(obj, s)
    }
}

/// Pure mapping from macOS virtual keycode / first ASCII byte + shift state to logical [`Key`].
pub(crate) fn macos_keycode_to_key(keycode: u16, ch: Option<u8>, shift: bool) -> Option<Key> {
    match keycode {
        53 => return Some(Key::Escape),
        36 | 76 => return Some(Key::Enter),
        51 => return Some(Key::Backspace),
        126 => return Some(Key::Up),
        125 => return Some(Key::Down),
        123 => return Some(Key::Left),
        124 => return Some(Key::Right),
        116 => return Some(Key::PageUp),
        121 => return Some(Key::PageDown),
        115 => return Some(Key::Home),
        119 => return Some(Key::End),
        69 => return Some(Key::Plus),
        78 => return Some(Key::Minus),
        24 => return Some(if shift { Key::Plus } else { Key::Char(b'=') }),
        27 => return Some(Key::Minus),
        _ => {}
    }
    let b = ch?;
    match b {
        b'+' => Some(Key::Plus),
        b'-' => Some(Key::Minus),
        b'\r' | b'\n' => Some(Key::Enter),
        0x7F | 0x08 => Some(Key::Backspace),
        0x1B => Some(Key::Escape),
        0x09 | 0x20..=0x7E => Some(Key::Char(b)),
        _ => None,
    }
}

/// Native zero-dependency macOS Cocoa window backed by a `CGImage` layer framebuffer.
pub struct MacosWindow {
    app: Id,
    window: Id,
    view: Id,
    layer: Id,
    color_space: CGColorSpaceRef,
    width: u32,
    height: u32,
    fb: Vec<u32>,
    closed: bool,
}

impl MacosWindow {
    /// Creates and displays a native Cocoa window of `width x height` pixels.
    pub fn connect(width: u32, height: u32, title: &str) -> Result<Self, PdfError> {
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w as usize)
            .checked_mul(h as usize)
            .ok_or(PdfError::InvalidCapacity)?;

        // SAFETY: All AppKit/CoreGraphics calls run inside an autorelease pool with exact
        // Objective-C selector signatures matching macOS AppKit headers.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let ns_app_cls = class(c"NSApplication");
            let ns_win_cls = class(c"NSWindow");
            let ns_str_cls = class(c"NSString");
            if ns_app_cls.is_null() || ns_win_cls.is_null() || ns_str_cls.is_null() {
                objc_autoreleasePoolPop(pool);
                return Err(PdfError::InvalidObject);
            }

            let app = msg_id_0(ns_app_cls, sel(c"sharedApplication"));
            if app.is_null() {
                objc_autoreleasePoolPop(pool);
                return Err(PdfError::InvalidObject);
            }
            let _ = msg_bool_1_isize(
                app,
                sel(c"setActivationPolicy:"),
                NS_APPLICATION_ACTIVATION_POLICY_REGULAR,
            );

            let rect = CGRect {
                origin: CGPoint { x: 100.0, y: 100.0 },
                size: CGSize {
                    width: f64::from(w),
                    height: f64::from(h),
                },
            };
            let style = NS_WINDOW_STYLE_MASK_TITLED
                | NS_WINDOW_STYLE_MASK_CLOSABLE
                | NS_WINDOW_STYLE_MASK_MINIATURIZABLE
                | NS_WINDOW_STYLE_MASK_RESIZABLE;
            let win_alloc = msg_id_0(ns_win_cls, sel(c"alloc"));
            let window = msg_id_init_window(
                win_alloc,
                sel(c"initWithContentRect:styleMask:backing:defer:"),
                rect,
                style,
                NS_BACKING_STORE_BUFFERED,
                false,
            );
            if window.is_null() {
                objc_autoreleasePoolPop(pool);
                return Err(PdfError::InvalidObject);
            }
            msg_void_1_bool(window, sel(c"setReleasedWhenClosed:"), false);
            msg_void_1_bool(window, sel(c"setAcceptsMouseMovedEvents:"), true);

            let mut title_c = Vec::with_capacity(title.len() + 1);
            title_c.extend_from_slice(title.as_bytes());
            title_c.push(0);
            let ns_title =
                msg_id_1_cstr(ns_str_cls, sel(c"stringWithUTF8String:"), title_c.as_ptr());
            if !ns_title.is_null() {
                msg_void_1_id(window, sel(c"setTitle:"), ns_title);
            }

            let view = msg_id_0(window, sel(c"contentView"));
            msg_void_1_bool(view, sel(c"setWantsLayer:"), true);
            let layer = msg_id_0(view, sel(c"layer"));
            if view.is_null() || layer.is_null() {
                msg_void_0(window, sel(c"release"));
                objc_autoreleasePoolPop(pool);
                return Err(PdfError::InvalidObject);
            }

            let color_space = CGColorSpaceCreateDeviceRGB();
            if color_space.is_null() {
                msg_void_0(window, sel(c"release"));
                objc_autoreleasePoolPop(pool);
                return Err(PdfError::InvalidObject);
            }

            msg_void_1_id(window, sel(c"makeKeyAndOrderFront:"), ptr::null_mut());
            msg_void_1_bool(app, sel(c"activateIgnoringOtherApps:"), true);
            msg_void_0(app, sel(c"finishLaunching"));
            objc_autoreleasePoolPop(pool);

            Ok(Self {
                app,
                window,
                view,
                layer,
                color_space,
                width: w,
                height: h,
                fb: vec![0xFF28_2828; pixel_count],
                closed: false,
            })
        }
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

    /// Presents the framebuffer via a fresh `CGImage` copied safely through `CFDataCreate`.
    pub fn present_dirty(&mut self, _dirty_rects: &[[i32; 4]]) -> Result<(), PdfError> {
        if self.closed {
            return Ok(());
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let bytes_per_row = w.checked_mul(4).ok_or(PdfError::InvalidCapacity)?;
        let total_bytes = bytes_per_row
            .checked_mul(h)
            .ok_or(PdfError::InvalidCapacity)?;
        let fb_bytes = self.fb.len().saturating_mul(4);
        if fb_bytes < total_bytes {
            return Err(PdfError::InvalidCapacity);
        }

        // SAFETY: `self.fb` holds at least `total_bytes` initialized bytes. `CFDataCreate` copies
        // the framebuffer bytes so subsequent resizes cannot cause a use-after-free in CoreAnimation.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let cf_data = CFDataCreate(
                ptr::null(),
                self.fb.as_ptr().cast::<u8>(),
                total_bytes as isize,
            );
            if !cf_data.is_null() {
                let provider = CGDataProviderCreateWithCFData(cf_data);
                if !provider.is_null() {
                    let img = CGImageCreate(
                        w,
                        h,
                        8,
                        32,
                        bytes_per_row,
                        self.color_space,
                        CG_BITMAP_INFO_XRGB8888_LE,
                        provider,
                        ptr::null(),
                        false,
                        0,
                    );
                    if !img.is_null() {
                        msg_void_1_id(self.layer, sel(c"setContents:"), img);
                        CGImageRelease(img);
                    }
                    CGDataProviderRelease(provider);
                }
                CFRelease(cf_data);
            }
            objc_autoreleasePoolPop(pool);
        }
        Ok(())
    }

    /// Polls Cocoa events up to `timeout_ms` and appends translated [`WindowEvent`]s to `out`.
    pub fn poll_events(
        &mut self,
        timeout_ms: i32,
        out: &mut Vec<WindowEvent>,
    ) -> Result<(), PdfError> {
        if self.closed {
            out.push(WindowEvent::Close);
            return Ok(());
        }

        // SAFETY: All AppKit calls execute inside an autorelease pool with exact fixed-arity
        // selector signatures; pointers are checked against null before dereferencing.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let ns_date_cls = class(c"NSDate");
            let mut first_wait = if timeout_ms > 0 {
                f64::from(timeout_ms) / 1000.0
            } else {
                0.0
            };

            loop {
                let until = if first_wait > 0.0 {
                    msg_id_1_f64(
                        ns_date_cls,
                        sel(c"dateWithTimeIntervalSinceNow:"),
                        first_wait,
                    )
                } else {
                    msg_id_0(ns_date_cls, sel(c"distantPast"))
                };
                first_wait = 0.0;

                let event = msg_id_next_event(
                    self.app,
                    sel(c"nextEventMatchingMask:untilDate:inMode:dequeue:"),
                    NS_EVENT_MASK_ANY,
                    until,
                    NSDefaultRunLoopMode,
                    true,
                );
                if event.is_null() {
                    break;
                }

                let ev_type = msg_usize_0(event, sel(c"type"));
                let flags = msg_usize_0(event, sel(c"modifierFlags"));
                let mods = Modifiers {
                    ctrl: (flags & (NS_EVENT_MOD_CONTROL | NS_EVENT_MOD_COMMAND)) != 0,
                    shift: (flags & NS_EVENT_MOD_SHIFT) != 0,
                    alt: (flags & NS_EVENT_MOD_OPTION) != 0,
                };

                match ev_type {
                    NS_EVENT_TYPE_KEY_DOWN => {
                        let keycode = msg_u16_0(event, sel(c"keyCode"));
                        let chars_obj = msg_id_0(event, sel(c"charactersIgnoringModifiers"));
                        let ch = if !chars_obj.is_null() {
                            let utf8 = msg_utf8_0(chars_obj, sel(c"UTF8String"));
                            if !utf8.is_null() {
                                let b = *utf8;
                                if b != 0 { Some(b) } else { None }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(key) = macos_keycode_to_key(keycode, ch, mods.shift) {
                            out.push(WindowEvent::KeyDown { key, mods });
                        }
                    }
                    NS_EVENT_TYPE_SCROLL_WHEEL => {
                        let precise = msg_bool_0(event, sel(c"hasPreciseScrollingDeltas"));
                        let scale = if precise { 1.0f32 } else { 24.0f32 };
                        let dx = (msg_f64_0(event, sel(c"scrollingDeltaX")) as f32) * scale;
                        let dy = (msg_f64_0(event, sel(c"scrollingDeltaY")) as f32) * scale;
                        out.push(WindowEvent::Scroll { dx, dy, mods });
                        msg_void_1_id(self.app, sel(c"sendEvent:"), event);
                    }
                    NS_EVENT_TYPE_LEFT_MOUSE_DOWN => {
                        let pt = msg_point_0(event, sel(c"locationInWindow"));
                        let y = (f64::from(self.height) - pt.y).round() as i32;
                        out.push(WindowEvent::MouseDown {
                            x: pt.x.round() as i32,
                            y,
                            button: 1,
                        });
                        msg_void_1_id(self.app, sel(c"sendEvent:"), event);
                    }
                    NS_EVENT_TYPE_LEFT_MOUSE_UP => {
                        let pt = msg_point_0(event, sel(c"locationInWindow"));
                        let y = (f64::from(self.height) - pt.y).round() as i32;
                        out.push(WindowEvent::MouseUp {
                            x: pt.x.round() as i32,
                            y,
                            button: 1,
                        });
                        msg_void_1_id(self.app, sel(c"sendEvent:"), event);
                    }
                    NS_EVENT_TYPE_MOUSE_MOVED | NS_EVENT_TYPE_LEFT_MOUSE_DRAGGED => {
                        let pt = msg_point_0(event, sel(c"locationInWindow"));
                        let y = (f64::from(self.height) - pt.y).round() as i32;
                        out.push(WindowEvent::MouseMove {
                            x: pt.x.round() as i32,
                            y,
                        });
                        msg_void_1_id(self.app, sel(c"sendEvent:"), event);
                    }
                    _ => {
                        msg_void_1_id(self.app, sel(c"sendEvent:"), event);
                    }
                }
            }

            if !msg_bool_0(self.window, sel(c"isVisible")) {
                self.closed = true;
                out.push(WindowEvent::Close);
            } else {
                let bounds = msg_rect_0(self.view, sel(c"bounds"));
                let new_w = (bounds.size.width.round() as i64).max(1) as u32;
                let new_h = (bounds.size.height.round() as i64).max(1) as u32;
                if (new_w != self.width || new_h != self.height)
                    && let Some(count) = (new_w as usize).checked_mul(new_h as usize)
                {
                    self.width = new_w;
                    self.height = new_h;
                    self.fb.resize(count, 0xFF28_2828);
                    out.push(WindowEvent::Resize {
                        width: new_w,
                        height: new_h,
                    });
                }
            }

            objc_autoreleasePoolPop(pool);
        }
        Ok(())
    }
}

impl Drop for MacosWindow {
    fn drop(&mut self) {
        // SAFETY: `self.color_space` and `self.window` are uniquely owned by `MacosWindow`.
        unsafe {
            if !self.color_space.is_null() {
                CGColorSpaceRelease(self.color_space);
                self.color_space = ptr::null_mut();
            }
            if !self.window.is_null() {
                msg_void_0(self.window, sel(c"close"));
                msg_void_0(self.window, sel(c"release"));
                self.window = ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_keycode_mapping() {
        assert_eq!(macos_keycode_to_key(53, None, false), Some(Key::Escape));
        assert_eq!(macos_keycode_to_key(36, None, false), Some(Key::Enter));
        assert_eq!(macos_keycode_to_key(51, None, false), Some(Key::Backspace));
        assert_eq!(macos_keycode_to_key(126, None, false), Some(Key::Up));
        assert_eq!(macos_keycode_to_key(125, None, false), Some(Key::Down));
        assert_eq!(macos_keycode_to_key(123, None, false), Some(Key::Left));
        assert_eq!(macos_keycode_to_key(124, None, false), Some(Key::Right));
        assert_eq!(macos_keycode_to_key(116, None, false), Some(Key::PageUp));
        assert_eq!(macos_keycode_to_key(121, None, false), Some(Key::PageDown));
        assert_eq!(macos_keycode_to_key(115, None, false), Some(Key::Home));
        assert_eq!(macos_keycode_to_key(119, None, false), Some(Key::End));
        assert_eq!(macos_keycode_to_key(24, None, true), Some(Key::Plus));
        assert_eq!(macos_keycode_to_key(24, None, false), Some(Key::Char(b'=')));
        assert_eq!(macos_keycode_to_key(27, None, false), Some(Key::Minus));
        assert_eq!(
            macos_keycode_to_key(38, Some(b'j'), false),
            Some(Key::Char(b'j'))
        );
        assert_eq!(macos_keycode_to_key(0, None, false), None);
    }
}
