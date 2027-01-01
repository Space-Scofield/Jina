//! Step 4: AVX2 vectorized text search and 32-byte-aligned document text index.
//!
//! Provides a 32-byte-aligned `u8` buffer (`AlignedU8Vec`), AVX2 + scalar
//! exact and ASCII case-insensitive substring search with overlapping match
//! semantics, and `DocumentTextIndex` for cross-page-safe full-document search
//! with `O(log N)` bounding-box resolution.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16_t, vaddq_u8, vaddv_u8, vandq_u8, vceqq_u8, vcgeq_u8, vcleq_u8, vdupq_n_u8,
    vget_high_u8, vget_low_u8, vld1q_u8, vmaxvq_u8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi8, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
};
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error, realloc};

use crate::display_list::DisplayList;

/// Required byte alignment for 256-bit AVX2 operations.
pub const SEARCH_ALIGN: usize = 32;

const EMPTY_U8_SENTINEL: NonNull<u8> =
    NonNull::new(core::ptr::without_provenance_mut::<u8>(SEARCH_ALIGN)).expect("non-zero");

/// Computes a 32-byte-aligned [`Layout`] for `cap` bytes, panicking on overflow.
#[inline]
fn layout_for(cap: usize) -> Layout {
    Layout::from_size_align(cap, SEARCH_ALIGN).expect("AlignedU8Vec layout exceeds isize::MAX")
}

/// Contiguous `u8` vector whose backing pointer is always 32-byte aligned for AVX2 loads.
pub struct AlignedU8Vec {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedU8Vec` exclusively owns its heap allocation with no interior
// mutability or thread-local state, and `u8` is `Send`.
unsafe impl Send for AlignedU8Vec {}

// SAFETY: `AlignedU8Vec` only exposes shared `&[u8]` access via `&self`
// (`u8` is `Sync`) and requires `&mut self` for any mutation.
unsafe impl Sync for AlignedU8Vec {}

impl AlignedU8Vec {
    /// Creates an empty `AlignedU8Vec` with a 32-byte-aligned sentinel pointer and zero capacity.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ptr: EMPTY_U8_SENTINEL,
            len: 0,
            cap: 0,
        }
    }

    /// Creates an empty `AlignedU8Vec` preallocated for at least `cap` bytes.
    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let layout = layout_for(cap);
        // SAFETY: `layout.size() == cap > 0` and alignment is `SEARCH_ALIGN` (32).
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self { ptr, len: 0, cap }
    }

    /// Returns the number of bytes stored in the vector.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the allocated capacity in bytes.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns `true` when the vector contains zero bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears all bytes without releasing the underlying 32-byte-aligned allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns a 32-byte-aligned pointer to the start of the buffer.
    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns a 32-byte-aligned mutable pointer to the start of the buffer.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns a shared slice of the initialized bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: When `cap == 0`, `len == 0` and `ptr` is the non-null aligned
        // sentinel (32), valid for a zero-length slice. When `cap > 0`, `ptr`
        // points to a live allocation initialized for `len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice of the initialized bytes.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Same invariants as `as_slice`, with exclusive `&mut self` borrow.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Ensures capacity for at least `additional` more bytes beyond `self.len()`.
    pub fn reserve(&mut self, additional: usize) {
        let needed = self
            .len
            .checked_add(additional)
            .expect("AlignedU8Vec capacity overflow");
        if needed <= self.cap {
            return;
        }
        let new_cap = self.cap.saturating_mul(2).max(needed).max(SEARCH_ALIGN);
        let new_layout = layout_for(new_cap);

        if self.cap == 0 {
            // SAFETY: `new_layout.size() >= SEARCH_ALIGN > 0`.
            let raw = unsafe { alloc(new_layout) };
            let Some(ptr) = NonNull::new(raw) else {
                handle_alloc_error(new_layout);
            };
            self.ptr = ptr;
            self.cap = new_cap;
        } else {
            let old_layout = layout_for(self.cap);
            // SAFETY: `self.ptr` was allocated by the global allocator with `old_layout`,
            // `new_layout.size() > 0`, and `old_layout.align() == new_layout.align()`.
            let raw = unsafe { realloc(self.ptr.as_ptr(), old_layout, new_layout.size()) };
            let Some(ptr) = NonNull::new(raw) else {
                handle_alloc_error(new_layout);
            };
            self.ptr = ptr;
            self.cap = new_cap;
        }
    }

    /// Appends a single byte to the end of the vector.
    #[inline]
    pub fn push(&mut self, val: u8) {
        if self.len == self.cap {
            self.reserve(1);
        }
        // SAFETY: `self.len < self.cap`, so `ptr.add(self.len)` is within the
        // allocated buffer and valid for writing a `u8`.
        unsafe {
            self.ptr.as_ptr().add(self.len).write(val);
        }
        self.len += 1;
    }

    /// Appends all bytes from `slice` to the end of the vector.
    pub fn extend_from_slice(&mut self, slice: &[u8]) {
        if slice.is_empty() {
            return;
        }
        self.reserve(slice.len());
        // SAFETY: `reserve(slice.len())` guarantees capacity for `slice.len()`
        // bytes at `ptr.add(self.len)`, and `&mut self` precludes aliasing with `slice`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                slice.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                slice.len(),
            );
        }
        self.len += slice.len();
    }
}

impl Drop for AlignedU8Vec {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = layout_for(self.cap);
            // SAFETY: `self.cap > 0` guarantees `self.ptr` was allocated with
            // `layout_for(self.cap)` by the global allocator and has not been freed.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

impl Default for AlignedU8Vec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for AlignedU8Vec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl Deref for AlignedU8Vec {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedU8Vec {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl PartialEq for AlignedU8Vec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Scalar exact substring search appending every overlapping match start index to `out`.
pub fn search_bytes_scalar(haystack: &[u8], needle: &[u8], out: &mut Vec<usize>) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let first = needle[0];
    if m == 1 {
        for (i, &b) in haystack.iter().enumerate() {
            if b == first {
                out.push(i);
            }
        }
        return;
    }
    let last = needle[m - 1];
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    for i in 0..limit {
        if haystack[i] == first && haystack[i + m - 1] == last && haystack[i + 1..i + m - 1] == *mid
        {
            out.push(i);
        }
    }
}

/// AVX2 exact substring search using broadcasted first/last-byte comparison.
///
/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn search_bytes_avx2(haystack: &[u8], needle: &[u8], out: &mut Vec<usize>) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let ptr = haystack.as_ptr();

    if m == 1 {
        let target = _mm256_set1_epi8(needle[0] as i8);
        let mut p = 0usize;
        while n - p >= 32 {
            // SAFETY: `n - p >= 32` guarantees `ptr.add(p)` is in-bounds for a 32-byte
            // unaligned load (`_mm256_loadu_si256`).
            #[allow(clippy::cast_ptr_alignment)]
            let chunk = unsafe { _mm256_loadu_si256(ptr.add(p).cast::<__m256i>()) };
            let eq = _mm256_cmpeq_epi8(chunk, target);
            let mut mask = _mm256_movemask_epi8(eq) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                out.push(p + bit);
                mask &= mask - 1;
            }
            p += 32;
        }
        while p < n {
            if haystack[p] == needle[0] {
                out.push(p);
            }
            p += 1;
        }
        return;
    }

    let first = _mm256_set1_epi8(needle[0] as i8);
    let last = _mm256_set1_epi8(needle[m - 1] as i8);
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    let mut p = 0usize;

    while limit - p >= 32 {
        // SAFETY: `limit - p >= 32` implies `p + 32 <= n - m + 1`, hence both `p + 32 <= n`
        // and `p + (m - 1) + 32 <= n`, so both 32-byte unaligned loads remain within `haystack`.
        #[allow(clippy::cast_ptr_alignment)]
        let v_first = unsafe { _mm256_loadu_si256(ptr.add(p).cast::<__m256i>()) };
        // SAFETY: See safety proof above (`p + (m - 1) + 32 <= n`).
        #[allow(clippy::cast_ptr_alignment)]
        let v_last = unsafe { _mm256_loadu_si256(ptr.add(p + m - 1).cast::<__m256i>()) };

        let eq_first = _mm256_cmpeq_epi8(v_first, first);
        let eq_last = _mm256_cmpeq_epi8(v_last, last);
        let mut mask = _mm256_movemask_epi8(_mm256_and_si256(eq_first, eq_last)) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let cand = p + bit;
            if haystack[cand + 1..cand + m - 1] == *mid {
                out.push(cand);
            }
            mask &= mask - 1;
        }
        p += 32;
    }

    while p < limit {
        if haystack[p] == needle[0]
            && haystack[p + m - 1] == needle[m - 1]
            && haystack[p + 1..p + m - 1] == *mid
        {
            out.push(p);
        }
        p += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_movemask_u8(v: uint8x16_t) -> u16 {
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `WEIGHTS` is a static 16-byte array valid for unaligned NEON load.
    let w = unsafe { vld1q_u8(WEIGHTS.as_ptr()) };
    let masked = vandq_u8(v, w);
    let lo = u16::from(vaddv_u8(vget_low_u8(masked)));
    let hi = u16::from(vaddv_u8(vget_high_u8(masked)));
    lo | (hi << 8)
}

/// ARM64 NEON exact substring search using broadcasted first/last-byte comparison (16 B/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn search_bytes_neon(haystack: &[u8], needle: &[u8], out: &mut Vec<usize>) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let ptr = haystack.as_ptr();

    if m == 1 {
        let target = vdupq_n_u8(needle[0]);
        let mut p = 0usize;
        while n - p >= 16 {
            // SAFETY: `n - p >= 16` ensures 16 bytes at `ptr.add(p)` are in bounds.
            let chunk = unsafe { vld1q_u8(ptr.add(p)) };
            let eq = vceqq_u8(chunk, target);
            if vmaxvq_u8(eq) != 0 {
                let mut mask = neon_movemask_u8(eq);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    out.push(p + bit);
                    mask &= mask - 1;
                }
            }
            p += 16;
        }
        while p < n {
            if haystack[p] == needle[0] {
                out.push(p);
            }
            p += 1;
        }
        return;
    }

    let first = vdupq_n_u8(needle[0]);
    let last = vdupq_n_u8(needle[m - 1]);
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    let mut p = 0usize;

    while limit - p >= 16 {
        // SAFETY: `limit - p >= 16` implies `p + 16 <= n` and `p + m - 1 + 16 <= n`.
        let v_first = unsafe { vld1q_u8(ptr.add(p)) };
        // SAFETY: See bounds proof above.
        let v_last = unsafe { vld1q_u8(ptr.add(p + m - 1)) };
        let eq = vandq_u8(vceqq_u8(v_first, first), vceqq_u8(v_last, last));
        if vmaxvq_u8(eq) != 0 {
            let mut mask = neon_movemask_u8(eq);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = p + bit;
                if haystack[cand + 1..cand + m - 1] == *mid {
                    out.push(cand);
                }
                mask &= mask - 1;
            }
        }
        p += 16;
    }

    while p < limit {
        if haystack[p] == needle[0]
            && haystack[p + m - 1] == needle[m - 1]
            && haystack[p + 1..p + m - 1] == *mid
        {
            out.push(p);
        }
        p += 1;
    }
}

/// Exact substring search dispatching to AVX2 (`x86_64`) or NEON (`aarch64`).
#[inline]
pub fn search_bytes(haystack: &[u8], needle: &[u8], out: &mut Vec<usize>) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        search_bytes_avx2(haystack, needle, out);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support at runtime.
            unsafe { search_bytes_avx2(haystack, needle, out) }
        } else {
            search_bytes_scalar(haystack, needle, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        search_bytes_neon(haystack, needle, out);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    search_bytes_scalar(haystack, needle, out);
}

/// Scalar ASCII case-insensitive substring search appending every overlapping match index.
pub fn search_bytes_ascii_case_insensitive_scalar(
    haystack: &[u8],
    needle: &[u8],
    out: &mut Vec<usize>,
) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let first = needle[0].to_ascii_lowercase();
    if m == 1 {
        for (i, &b) in haystack.iter().enumerate() {
            if b.to_ascii_lowercase() == first {
                out.push(i);
            }
        }
        return;
    }
    let last = needle[m - 1].to_ascii_lowercase();
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    for i in 0..limit {
        if haystack[i].to_ascii_lowercase() == first
            && haystack[i + m - 1].to_ascii_lowercase() == last
            && haystack[i + 1..i + m - 1].eq_ignore_ascii_case(mid)
        {
            out.push(i);
        }
    }
}

/// Branchless AVX2 ASCII uppercase-to-lowercase folding (`'A'..='Z'` -> `'a'..='z'`),
/// leaving all other bytes (including non-ASCII UTF-8 bytes `>= 0x80`) untouched.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fold_ascii_lower_avx2(v: __m256i) -> __m256i {
    let lo = _mm256_set1_epi8((b'A' - 1) as i8);
    let hi = _mm256_set1_epi8((b'Z' + 1) as i8);
    let case_bit = _mm256_set1_epi8(0x20);
    // Signed comparison: `'A'..='Z'` is `65..=90`; bytes `>= 0x80` are negative in `i8`
    // (`-128..=-1`), so `_mm256_cmpgt_epi8(v, 64)` is 0 for all non-ASCII UTF-8 bytes.
    let gt_lo = _mm256_cmpgt_epi8(v, lo);
    let lt_hi = _mm256_cmpgt_epi8(hi, v);
    let is_upper = _mm256_and_si256(gt_lo, lt_hi);
    let delta = _mm256_and_si256(is_upper, case_bit);
    _mm256_add_epi8(v, delta)
}

/// AVX2 ASCII case-insensitive substring search using branchless ASCII folding.
///
/// # Safety
///
/// The caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn search_bytes_ascii_case_insensitive_avx2(
    haystack: &[u8],
    needle: &[u8],
    out: &mut Vec<usize>,
) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let ptr = haystack.as_ptr();
    let first_lower = needle[0].to_ascii_lowercase();

    if m == 1 {
        let target = _mm256_set1_epi8(first_lower as i8);
        let mut p = 0usize;
        while n - p >= 32 {
            // SAFETY: `n - p >= 32` guarantees `ptr.add(p)` is in-bounds for a 32-byte
            // unaligned load.
            #[allow(clippy::cast_ptr_alignment)]
            let chunk = unsafe { _mm256_loadu_si256(ptr.add(p).cast::<__m256i>()) };
            // SAFETY: CPU supports `avx2` as required by this function's safety contract.
            let folded = unsafe { fold_ascii_lower_avx2(chunk) };
            let eq = _mm256_cmpeq_epi8(folded, target);
            let mut mask = _mm256_movemask_epi8(eq) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                out.push(p + bit);
                mask &= mask - 1;
            }
            p += 32;
        }
        while p < n {
            if haystack[p].to_ascii_lowercase() == first_lower {
                out.push(p);
            }
            p += 1;
        }
        return;
    }

    let last_lower = needle[m - 1].to_ascii_lowercase();
    let first = _mm256_set1_epi8(first_lower as i8);
    let last = _mm256_set1_epi8(last_lower as i8);
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    let mut p = 0usize;

    while limit - p >= 32 {
        // SAFETY: `limit - p >= 32` ensures both `p + 32 <= n` and `p + (m - 1) + 32 <= n`.
        #[allow(clippy::cast_ptr_alignment)]
        let v_first = unsafe { _mm256_loadu_si256(ptr.add(p).cast::<__m256i>()) };
        // SAFETY: See safety proof above (`p + (m - 1) + 32 <= n`).
        #[allow(clippy::cast_ptr_alignment)]
        let v_last = unsafe { _mm256_loadu_si256(ptr.add(p + m - 1).cast::<__m256i>()) };

        // SAFETY: CPU supports `avx2` as required by this function's safety contract.
        let folded_first = unsafe { fold_ascii_lower_avx2(v_first) };
        // SAFETY: CPU supports `avx2` as required by this function's safety contract.
        let folded_last = unsafe { fold_ascii_lower_avx2(v_last) };

        let eq_first = _mm256_cmpeq_epi8(folded_first, first);
        let eq_last = _mm256_cmpeq_epi8(folded_last, last);
        let mut mask = _mm256_movemask_epi8(_mm256_and_si256(eq_first, eq_last)) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let cand = p + bit;
            if haystack[cand + 1..cand + m - 1].eq_ignore_ascii_case(mid) {
                out.push(cand);
            }
            mask &= mask - 1;
        }
        p += 32;
    }

    while p < limit {
        if haystack[p].to_ascii_lowercase() == first_lower
            && haystack[p + m - 1].to_ascii_lowercase() == last_lower
            && haystack[p + 1..p + m - 1].eq_ignore_ascii_case(mid)
        {
            out.push(p);
        }
        p += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn fold_ascii_lower_neon(v: uint8x16_t) -> uint8x16_t {
    let lo = vdupq_n_u8(b'A');
    let hi = vdupq_n_u8(b'Z');
    let case_bit = vdupq_n_u8(0x20);
    let is_upper = vandq_u8(vcgeq_u8(v, lo), vcleq_u8(v, hi));
    vaddq_u8(v, vandq_u8(is_upper, case_bit))
}

/// ARM64 NEON ASCII case-insensitive substring search using branchless folding (16 B/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports the `neon` target feature (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub fn search_bytes_ascii_case_insensitive_neon(
    haystack: &[u8],
    needle: &[u8],
    out: &mut Vec<usize>,
) {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 || m > n {
        return;
    }
    let ptr = haystack.as_ptr();
    let first_lower = needle[0].to_ascii_lowercase();

    if m == 1 {
        let target = vdupq_n_u8(first_lower);
        let mut p = 0usize;
        while n - p >= 16 {
            // SAFETY: `n - p >= 16` ensures 16 bytes at `ptr.add(p)` are in bounds.
            let chunk = unsafe { vld1q_u8(ptr.add(p)) };
            let eq = vceqq_u8(fold_ascii_lower_neon(chunk), target);
            if vmaxvq_u8(eq) != 0 {
                let mut mask = neon_movemask_u8(eq);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    out.push(p + bit);
                    mask &= mask - 1;
                }
            }
            p += 16;
        }
        while p < n {
            if haystack[p].to_ascii_lowercase() == first_lower {
                out.push(p);
            }
            p += 1;
        }
        return;
    }

    let last_lower = needle[m - 1].to_ascii_lowercase();
    let first = vdupq_n_u8(first_lower);
    let last = vdupq_n_u8(last_lower);
    let mid = &needle[1..m - 1];
    let limit = n - m + 1;
    let mut p = 0usize;

    while limit - p >= 16 {
        // SAFETY: `limit - p >= 16` implies `p + 16 <= n` and `p + m - 1 + 16 <= n`.
        let v_first = unsafe { vld1q_u8(ptr.add(p)) };
        // SAFETY: See bounds proof above.
        let v_last = unsafe { vld1q_u8(ptr.add(p + m - 1)) };
        let eq = vandq_u8(
            vceqq_u8(fold_ascii_lower_neon(v_first), first),
            vceqq_u8(fold_ascii_lower_neon(v_last), last),
        );
        if vmaxvq_u8(eq) != 0 {
            let mut mask = neon_movemask_u8(eq);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = p + bit;
                if haystack[cand + 1..cand + m - 1].eq_ignore_ascii_case(mid) {
                    out.push(cand);
                }
                mask &= mask - 1;
            }
        }
        p += 16;
    }

    while p < limit {
        if haystack[p].to_ascii_lowercase() == first_lower
            && haystack[p + m - 1].to_ascii_lowercase() == last_lower
            && haystack[p + 1..p + m - 1].eq_ignore_ascii_case(mid)
        {
            out.push(p);
        }
        p += 1;
    }
}

/// ASCII case-insensitive substring search dispatching to AVX2 (`x86_64`) or NEON (`aarch64`).
#[inline]
pub fn search_bytes_ascii_case_insensitive(haystack: &[u8], needle: &[u8], out: &mut Vec<usize>) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `target_feature = "avx2"` guarantees AVX2 support at compile time.
    unsafe {
        search_bytes_ascii_case_insensitive_avx2(haystack, needle, out);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support at runtime.
            unsafe { search_bytes_ascii_case_insensitive_avx2(haystack, needle, out) }
        } else {
            search_bytes_ascii_case_insensitive_scalar(haystack, needle, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory baseline ISA on `aarch64`.
    unsafe {
        search_bytes_ascii_case_insensitive_neon(haystack, needle, out);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    search_bytes_ascii_case_insensitive_scalar(haystack, needle, out);
}

/// Resolved search match on a single page with its unioned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchMatch {
    pub page: u32,
    pub byte_offset: u32,
    pub len: u32,
    pub bbox: [f32; 4],
}

const BOX_CHUNK: usize = 64;

#[inline]
fn quantize_coord(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    (v * 4.0)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

#[inline]
fn quantize_box(b: [f32; 4]) -> [i16; 4] {
    [
        quantize_coord(b[0]),
        quantize_coord(b[1]),
        quantize_coord(b[2]),
        quantize_coord(b[3]),
    ]
}

#[inline]
fn dequantize_box(q: [i16; 4]) -> [f32; 4] {
    [
        f32::from(q[0]) * 0.25,
        f32::from(q[1]) * 0.25,
        f32::from(q[2]) * 0.25,
        f32::from(q[3]) * 0.25,
    ]
}

/// Flat 32-byte-aligned document text index with per-page boundaries and compact chunked boxes.
///
/// Stores quarter-point quantized `[i16; 4]` boxes (8 B) + 1 B byte length per glyph/char and
/// one `u32` chunk start every 64 boxes (9.06 B/entry vs 20 B/entry previously).
#[derive(Debug)]
pub struct DocumentTextIndex {
    text: AlignedU8Vec,
    boxes: Vec<[i16; 4]>,
    box_byte_lens: Vec<u8>,
    chunk_byte_starts: Vec<u32>,
    page_byte_starts: Vec<u32>,
    scratch: Vec<u8>,
}

impl Default for DocumentTextIndex {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentTextIndex {
    /// Creates an empty `DocumentTextIndex`.
    pub fn new() -> Self {
        Self {
            text: AlignedU8Vec::new(),
            boxes: Vec::new(),
            box_byte_lens: Vec::new(),
            chunk_byte_starts: Vec::new(),
            page_byte_starts: vec![0],
            scratch: Vec::with_capacity(8),
        }
    }

    /// Clears all indexed text, bounding boxes, and page boundaries while retaining capacity.
    pub fn clear(&mut self) {
        self.text.clear();
        self.boxes.clear();
        self.box_byte_lens.clear();
        self.chunk_byte_starts.clear();
        self.page_byte_starts.clear();
        self.page_byte_starts.push(0);
        self.scratch.clear();
    }

    /// Returns the number of pages indexed so far.
    #[inline]
    pub fn page_count(&self) -> usize {
        self.page_byte_starts.len().saturating_sub(1)
    }

    /// Returns the contiguous flat UTF-8 byte stream across all indexed pages.
    #[inline]
    pub fn text_bytes(&self) -> &[u8] {
        self.text.as_slice()
    }

    /// Returns the 32-byte-aligned base pointer to the flat UTF-8 byte stream.
    #[inline]
    pub const fn text_ptr(&self) -> *const u8 {
        self.text.as_ptr()
    }

    #[inline]
    fn push_box_entry(&mut self, abs_byte: u32, byte_len: u8, bbox: [f32; 4]) {
        if self.boxes.len().is_multiple_of(BOX_CHUNK) {
            self.chunk_byte_starts.push(abs_byte);
        }
        self.boxes.push(quantize_box(bbox));
        self.box_byte_lens.push(byte_len);
    }

    /// Appends a page's UTF-8 text and parallel per-character bounding boxes.
    pub fn push_page_text(&mut self, text: &str, char_boxes: &[[f32; 4]]) {
        let base_offset = self.text.len();
        let char_count = text.chars().count();
        self.boxes.reserve(char_count);
        self.box_byte_lens.reserve(char_count);
        self.chunk_byte_starts.reserve(char_count / BOX_CHUNK + 1);

        for (char_idx, (rel_byte, ch)) in text.char_indices().enumerate() {
            let abs_byte = u32::try_from(base_offset + rel_byte)
                .expect("DocumentTextIndex text length exceeds u32::MAX");
            let bbox = char_boxes.get(char_idx).copied().unwrap_or([0.0; 4]);
            self.push_box_entry(abs_byte, ch.len_utf8() as u8, bbox);
        }

        self.text.extend_from_slice(text.as_bytes());
        let end_offset =
            u32::try_from(self.text.len()).expect("DocumentTextIndex text length exceeds u32::MAX");
        self.page_byte_starts.push(end_offset);
    }

    /// Appends a page extracted from a [`DisplayList`] using a caller-supplied glyph mapper.
    pub fn push_page_from_display_list(
        &mut self,
        dl: &DisplayList,
        mut map_glyph: impl FnMut(u16, u32, &mut Vec<u8>),
    ) {
        let count = dl.glyphs.len();
        self.text.reserve(count);
        self.boxes.reserve(count);
        self.box_byte_lens.reserve(count);
        self.chunk_byte_starts.reserve(count / BOX_CHUNK + 1);

        let mut scratch = core::mem::take(&mut self.scratch);
        for i in 0..count {
            scratch.clear();
            let code = dl
                .glyphs
                .char_codes
                .get(i)
                .copied()
                .unwrap_or(dl.glyphs.glyph_id[i]);
            map_glyph(dl.glyphs.font_id[i], code, &mut scratch);
            if scratch.is_empty() {
                continue;
            }
            let x = dl.glyphs.x[i];
            let y = dl.glyphs.y[i];
            let scale = dl.glyphs.scale[i];
            let bbox = [x, y, x + scale * 0.5, y + scale];
            if scratch.len() == 1 {
                let start_byte = u32::try_from(self.text.len())
                    .expect("DocumentTextIndex text length exceeds u32::MAX");
                self.push_box_entry(start_byte, 1, bbox);
                self.text.push(scratch[0]);
            } else {
                let mut off = 0usize;
                while off < scratch.len() {
                    let step = (scratch.len() - off).min(u8::MAX as usize);
                    let start_byte = u32::try_from(self.text.len() + off)
                        .expect("DocumentTextIndex text length exceeds u32::MAX");
                    self.push_box_entry(start_byte, step as u8, bbox);
                    off += step;
                }
                self.text.extend_from_slice(&scratch);
            }
        }
        self.scratch = scratch;

        let end_offset =
            u32::try_from(self.text.len()).expect("DocumentTextIndex text length exceeds u32::MAX");
        self.page_byte_starts.push(end_offset);
    }

    /// Searches all indexed pages for exact occurrences of `query`.
    #[inline]
    pub fn search(&self, query: &str) -> Vec<SearchMatch> {
        self.search_with_mode(query, false)
    }

    /// Searches all indexed pages for exact occurrences of `query`, optionally forcing scalar mode.
    pub fn search_with_mode(&self, query: &str, force_scalar: bool) -> Vec<SearchMatch> {
        let needle = query.as_bytes();
        if needle.is_empty() || needle.len() > self.text.len() {
            return Vec::new();
        }
        let mut offsets = Vec::new();
        if force_scalar {
            search_bytes_scalar(self.text.as_slice(), needle, &mut offsets);
        } else {
            search_bytes(self.text.as_slice(), needle, &mut offsets);
        }
        self.resolve_matches(&offsets, needle.len())
    }

    /// Searches all indexed pages for ASCII case-insensitive occurrences of `query`.
    pub fn search_ascii_case_insensitive(&self, query: &str) -> Vec<SearchMatch> {
        let needle = query.as_bytes();
        if needle.is_empty() || needle.len() > self.text.len() {
            return Vec::new();
        }
        let mut offsets = Vec::new();
        search_bytes_ascii_case_insensitive(self.text.as_slice(), needle, &mut offsets);
        self.resolve_matches(&offsets, needle.len())
    }

    #[inline(never)]
    fn resolve_matches(&self, offsets: &[usize], needle_len: usize) -> Vec<SearchMatch> {
        let mut matches = Vec::with_capacity(offsets.len());
        let page_count = self.page_count();
        if page_count == 0 {
            return matches;
        }
        let total_bytes = self.text.len();

        for &start in offsets {
            let end = start + needle_len;
            // Find the non-empty page containing `start`.
            let upper = self
                .page_byte_starts
                .partition_point(|&s| (s as usize) <= start);
            if upper == 0 || upper > page_count {
                continue;
            }
            let page = upper - 1;
            let page_start = self.page_byte_starts[page] as usize;
            let page_end = self.page_byte_starts[page + 1] as usize;
            if end > page_end {
                continue;
            }

            let bbox = self.union_boxes_for_range(start, end, total_bytes);
            matches.push(SearchMatch {
                page: page as u32,
                byte_offset: (start - page_start) as u32,
                len: needle_len as u32,
                bbox,
            });
        }
        matches
    }

    fn union_boxes_for_range(&self, start: usize, end: usize, _total_bytes: usize) -> [f32; 4] {
        if self.boxes.is_empty() || self.chunk_byte_starts.is_empty() {
            return [0.0; 4];
        }
        let pos = self
            .chunk_byte_starts
            .partition_point(|&b| (b as usize) <= start);
        let chunk_idx = pos.saturating_sub(1);
        let mut cur_byte = self.chunk_byte_starts[chunk_idx] as usize;
        let mut idx = chunk_idx * BOX_CHUNK;
        let mut acc: Option<[f32; 4]> = None;

        while idx < self.boxes.len() && cur_byte < end {
            let box_end = cur_byte + usize::from(self.box_byte_lens[idx]);
            if box_end > start {
                let b = dequantize_box(self.boxes[idx]);
                acc = Some(match acc {
                    None => b,
                    Some(cur) => [
                        cur[0].min(b[0]),
                        cur[1].min(b[1]),
                        cur[2].max(b[2]),
                        cur[3].max(b[3]),
                    ],
                });
            }
            cur_byte = box_end;
            idx += 1;
        }

        acc.unwrap_or([0.0; 4])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_u8_vec_alignment_growth_clear_and_drop() {
        let mut v = AlignedU8Vec::new();
        assert!(v.is_empty());
        assert_eq!(v.len(), 0);
        assert_eq!(v.capacity(), 0);
        assert_eq!((v.as_ptr() as usize) % SEARCH_ALIGN, 0);

        for i in 0..500usize {
            v.push((i & 0xFF) as u8);
            assert_eq!((v.as_ptr() as usize) % SEARCH_ALIGN, 0);
        }
        assert_eq!(v.len(), 500);
        assert_eq!(v[0], 0);
        assert_eq!(v[255], 255);
        assert_eq!(v[256], 0);

        let extra = vec![0xABu8; 2000];
        v.extend_from_slice(&extra);
        assert_eq!(v.len(), 2500);
        assert_eq!((v.as_ptr() as usize) % SEARCH_ALIGN, 0);
        assert_eq!(&v[500..], extra.as_slice());

        let cap_before_clear = v.capacity();
        v.clear();
        assert!(v.is_empty());
        assert_eq!(v.capacity(), cap_before_clear);
        assert_eq!((v.as_ptr() as usize) % SEARCH_ALIGN, 0);
        drop(v);

        let v0 = AlignedU8Vec::with_capacity(0);
        assert_eq!((v0.as_ptr() as usize) % SEARCH_ALIGN, 0);
        drop(v0);

        let mut v1 = AlignedU8Vec::with_capacity(64);
        assert_eq!((v1.as_ptr() as usize) % SEARCH_ALIGN, 0);
        v1.extend_from_slice(b"hello world");
        assert_eq!(v1.as_slice(), b"hello world");
    }

    #[test]
    fn avx2_vs_scalar_differential_exact() {
        let needle_lens = [0usize, 1, 2, 3, 7, 16, 31, 32, 33, 64];
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

        for &nlen in &needle_lens {
            let needle: Vec<u8> = (0..nlen).map(|i| b'a' + (i % 23) as u8).collect();
            for offset in 0..66usize {
                for &extra_tail in &[0usize, 1, 15, 31, 32, 33] {
                    let total = offset + nlen + extra_tail;
                    let mut haystack = vec![b'Z'; total];
                    if nlen > 0 {
                        haystack[offset..offset + nlen].copy_from_slice(&needle);
                        if total >= nlen {
                            haystack[total - nlen..].copy_from_slice(&needle);
                        }
                    }

                    let mut expected = Vec::new();
                    search_bytes_scalar(&haystack, &needle, &mut expected);

                    let mut actual_dispatch = Vec::new();
                    search_bytes(&haystack, &needle, &mut actual_dispatch);
                    assert_eq!(
                        actual_dispatch, expected,
                        "dispatch mismatch nlen={nlen} offset={offset} tail={extra_tail}"
                    );

                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        let mut actual_avx2 = Vec::new();
                        // SAFETY: `has_avx2` verified AVX2 support at runtime.
                        unsafe {
                            search_bytes_avx2(&haystack, &needle, &mut actual_avx2);
                        }
                        assert_eq!(
                            actual_avx2, expected,
                            "avx2 mismatch nlen={nlen} offset={offset} tail={extra_tail}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn overlapping_matches_exact_and_case_insensitive() {
        let cases: &[(&[u8], &[u8], &[usize])] = &[
            (b"ababa", b"aba", &[0, 2]),
            (b"aaaaa", b"aaa", &[0, 1, 2]),
            (b"aaaaa", b"a", &[0, 1, 2, 3, 4]),
            (
                b"abababababababababababababababababab",
                b"aba",
                &[
                    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
                ],
            ),
        ];
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

        for &(hay, needle, expected) in cases {
            let mut s = Vec::new();
            search_bytes_scalar(hay, needle, &mut s);
            assert_eq!(s.as_slice(), expected);

            let mut d = Vec::new();
            search_bytes(hay, needle, &mut d);
            assert_eq!(d.as_slice(), expected);

            let mut ci = Vec::new();
            search_bytes_ascii_case_insensitive(hay, needle, &mut ci);
            assert_eq!(ci.as_slice(), expected);

            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                let mut a = Vec::new();
                // SAFETY: `has_avx2` verified AVX2 support at runtime.
                unsafe { search_bytes_avx2(hay, needle, &mut a) };
                assert_eq!(a.as_slice(), expected);
            }
        }
    }

    #[test]
    fn avx2_vs_scalar_differential_ascii_case_insensitive() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let needle_lens = [0usize, 1, 2, 3, 7, 16, 31, 32, 33, 64];

        for &nlen in &needle_lens {
            let needle: Vec<u8> = (0..nlen)
                .map(|i| {
                    if i % 2 == 0 {
                        b'A' + (i % 26) as u8
                    } else {
                        b'a' + (i % 26) as u8
                    }
                })
                .collect();
            for offset in 0..66usize {
                let total = offset + nlen + 33;
                let mut haystack = Vec::with_capacity(total);
                for j in 0..total {
                    // Include '@' (0x40), '[' (0x5B), and non-ASCII bytes (0xC1, 0xE1, 0x80)
                    // so boundary and UTF-8 high-bit preservation are exercised across lanes.
                    let byte = match j % 5 {
                        0 => 0x40,
                        1 => 0x5B,
                        2 => 0xC1,
                        3 => 0xE1,
                        _ => b'.',
                    };
                    haystack.push(byte);
                }
                if nlen > 0 {
                    for (k, &b) in needle.iter().enumerate() {
                        haystack[offset + k] = if k % 3 == 0 {
                            b.to_ascii_uppercase()
                        } else {
                            b.to_ascii_lowercase()
                        };
                    }
                }

                let mut expected = Vec::new();
                search_bytes_ascii_case_insensitive_scalar(&haystack, &needle, &mut expected);

                let mut actual = Vec::new();
                search_bytes_ascii_case_insensitive(&haystack, &needle, &mut actual);
                assert_eq!(actual, expected);

                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    let mut avx2_out = Vec::new();
                    // SAFETY: `has_avx2` verified AVX2 support at runtime.
                    unsafe {
                        search_bytes_ascii_case_insensitive_avx2(&haystack, &needle, &mut avx2_out);
                    }
                    assert_eq!(avx2_out, expected);
                }
            }
        }

        // Verify non-ASCII UTF-8 bytes remain untouched (0xC1 != 0xE1, "Á" != "á")
        // within the 32-byte AVX2 loop as well as the scalar path.
        let utf8_hay = "Café \u{00C1}BC \u{00E1}bc @ [................................".as_bytes();
        let mut s_non_ascii = Vec::new();
        search_bytes_ascii_case_insensitive_scalar(
            utf8_hay,
            "\u{00E1}bc".as_bytes(),
            &mut s_non_ascii,
        );
        let mut a_non_ascii = Vec::new();
        search_bytes_ascii_case_insensitive(utf8_hay, "\u{00E1}bc".as_bytes(), &mut a_non_ascii);
        assert_eq!(s_non_ascii, vec![11]);
        assert_eq!(a_non_ascii, s_non_ascii);
    }

    #[test]
    fn document_text_index_multipage_boundary_and_bbox_union() {
        let mut idx = DocumentTextIndex::new();
        assert_eq!(idx.page_count(), 0);
        assert_eq!((idx.text_ptr() as usize) % SEARCH_ALIGN, 0);

        // Page 0: "hello foo"
        let p0 = "hello foo";
        let p0_boxes: Vec<[f32; 4]> = (0..p0.len())
            .map(|i| {
                let x = i as f32 * 10.0;
                [x, 100.0, x + 8.0, 112.0]
            })
            .collect();
        idx.push_page_text(p0, &p0_boxes);

        // Page 1: "bar world" -> "foobar" crosses boundary and MUST be rejected.
        let p1 = "bar world";
        let p1_boxes: Vec<[f32; 4]> = (0..p1.len())
            .map(|i| {
                let x = 20.0 + i as f32 * 10.0;
                [x, 200.0, x + 8.0, 212.0]
            })
            .collect();
        idx.push_page_text(p1, &p1_boxes);

        // Page 2: "Café Foo" (multi-byte UTF-8 'é')
        let p2 = "Café Foo";
        let p2_boxes: Vec<[f32; 4]> = (0..p2.chars().count())
            .map(|i| {
                let x = i as f32 * 12.0;
                [x, 300.0, x + 10.0, 314.0]
            })
            .collect();
        idx.push_page_text(p2, &p2_boxes);

        assert_eq!(idx.page_count(), 3);
        assert_eq!(idx.text_bytes(), b"hello foobar worldCaf\xC3\xA9 Foo");
        assert!(idx.search("foobar").is_empty());

        let foo_matches = idx.search("foo");
        assert_eq!(
            foo_matches,
            vec![SearchMatch {
                page: 0,
                byte_offset: 6,
                len: 3,
                bbox: [60.0, 100.0, 88.0, 112.0],
            }]
        );
        assert_eq!(idx.search_with_mode("foo", true), foo_matches);

        let ci_foo = idx.search_ascii_case_insensitive("FOO");
        assert_eq!(
            ci_foo,
            vec![
                SearchMatch {
                    page: 0,
                    byte_offset: 6,
                    len: 3,
                    bbox: [60.0, 100.0, 88.0, 112.0],
                },
                SearchMatch {
                    page: 2,
                    byte_offset: 6,
                    len: 3,
                    bbox: [60.0, 300.0, 94.0, 314.0],
                },
            ]
        );

        let cafe_matches = idx.search("Café");
        assert_eq!(
            cafe_matches,
            vec![SearchMatch {
                page: 2,
                byte_offset: 0,
                len: 5,
                bbox: [0.0, 300.0, 46.0, 314.0],
            }]
        );
    }

    #[test]
    fn document_text_index_from_display_list_and_1000_pages() {
        let mut idx = DocumentTextIndex::new();
        let mut dl = DisplayList::new();
        for (i, ch) in b"ZPDF".iter().enumerate() {
            dl.glyphs
                .push(10.0 + i as f32 * 8.0, 50.0, u32::from(*ch), 0, 0xFF, 12.0);
        }
        idx.push_page_from_display_list(&dl, |_font_id, glyph_id, out| {
            if let Ok(byte) = u8::try_from(glyph_id) {
                out.push(byte);
            }
        });
        assert_eq!(idx.page_count(), 1);
        assert_eq!(
            idx.search("PDF"),
            vec![SearchMatch {
                page: 0,
                byte_offset: 1,
                len: 3,
                bbox: [18.0, 50.0, 40.0, 62.0],
            }]
        );

        idx.clear();
        assert_eq!(idx.page_count(), 0);

        for page in 0..1000u32 {
            let line = if page == 777 {
                "header needle_777 footer"
            } else {
                "header filler_text footer"
            };
            let boxes: Vec<[f32; 4]> = (0..line.len())
                .map(|i| {
                    [
                        i as f32 * 5.0,
                        page as f32,
                        i as f32 * 5.0 + 4.0,
                        page as f32 + 10.0,
                    ]
                })
                .collect();
            idx.push_page_text(line, &boxes);
        }

        assert_eq!(idx.page_count(), 1000);
        assert_eq!((idx.text_ptr() as usize) % SEARCH_ALIGN, 0);

        let avx2_hits = idx.search("needle_777");
        let scalar_hits = idx.search_with_mode("needle_777", true);
        assert_eq!(avx2_hits, scalar_hits);
        assert_eq!(
            avx2_hits,
            vec![SearchMatch {
                page: 777,
                byte_offset: 7,
                len: 10,
                bbox: [35.0, 777.0, 84.0, 787.0],
            }]
        );
    }

    #[test]
    fn document_text_index_chunked_compact_boxes_multichunk() {
        let mut idx = DocumentTextIndex::new();
        let mut text = String::new();
        let mut boxes = Vec::new();
        for i in 0..220usize {
            let ch = if i == 195 {
                'é'
            } else if i == 196 {
                'X'
            } else {
                'a'
            };
            text.push(ch);
            let x = (i as f32) * 3.25;
            boxes.push([x, 10.5, x + 2.5, 22.75]);
        }
        idx.push_page_text(&text, &boxes);
        let hits = idx.search("éX");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].page, 0);
        assert_eq!(hits[0].byte_offset, 195);
        assert_eq!(hits[0].len, 3);
        let x0 = 195.0 * 3.25;
        let x1 = 196.0 * 3.25 + 2.5;
        assert_eq!(hits[0].bbox, [x0, 10.5, x1, 22.75]);
    }
}
