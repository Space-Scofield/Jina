//! Per-worker bump arena backed by an anonymous `mmap` region with 64-byte cache-line alignment.

use core::cell::{Cell, RefCell};
use core::ptr::NonNull;

use crate::{PdfError, sys};

/// CPU cache-line size in bytes used to eliminate false sharing across allocations.
pub const CACHE_LINE_SIZE: usize = 64;

const OBJ_STM_CACHE_SLOTS: usize = 4;
const OBJ_STM_CACHE_MAX_BYTES: usize = 256 * 1024;

pub(crate) type CachedObjStm<'a> = (usize, usize, &'a [u8]);

#[derive(Default)]
struct ObjStmSlot {
    doc_ptr: usize,
    doc_len: usize,
    stm_num: u32,
    n: usize,
    first: usize,
    decoded: Vec<u8>,
}

#[derive(Default)]
struct ObjStmCache {
    slots: [ObjStmSlot; OBJ_STM_CACHE_SLOTS],
    next_evict: usize,
    views: [ArenaObjStmView; OBJ_STM_CACHE_SLOTS],
    view_next: usize,
}

#[derive(Clone, Copy, Default)]
struct ArenaObjStmView {
    doc_ptr: usize,
    doc_len: usize,
    stm_num: u32,
    n: usize,
    first: usize,
    arena_off: usize,
    arena_len: usize,
    valid: bool,
}

/// Fast bump allocator backed by a single anonymous `mmap` region.
///
/// `PageArena` is `Send` (can be moved to a worker thread) and `!Sync` (via `Cell`/`RefCell`),
/// ensuring all bump allocations happen on a single thread with zero atomic overhead.
pub struct PageArena {
    base: NonNull<u8>,
    capacity: usize,
    offset: Cell<usize>,
    /// Tracks whether any typed `T: Copy` write (which may contain padding or `MaybeUninit`)
    /// has occurred since creation or the last successful `release_pages()`.
    wrote_typed: Cell<bool>,
    /// Set by `reset()` once `wrote_typed` is true so subsequent `alloc_bytes()` calls zero
    /// reused memory instead of exposing potentially uninitialized padding bytes.
    needs_zero_on_bytes: Cell<bool>,
    /// Bounded 4-slot decoded `/ObjStm` cache (persists across `reset()`, cleared on `release_pages()`).
    objstm_cache: RefCell<ObjStmCache>,
    /// Number of valid `/ObjStm` arena views in `objstm_cache.views` for the current generation.
    objstm_view_len: Cell<u8>,
}

// SAFETY: `PageArena` exclusively owns its anonymous `mmap` region `[base, base + capacity)`.
// Moving ownership between threads transfers the mapping cleanly, and `!Sync` prevents
// concurrent `&self` sharing across threads.
unsafe impl Send for PageArena {}

impl PageArena {
    /// Allocates a new `PageArena` whose capacity is `min_capacity` rounded up to `PAGE_SIZE`.
    pub fn new(min_capacity: usize) -> Result<Self, PdfError> {
        if min_capacity == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        let page_mask = sys::PAGE_SIZE - 1;
        let capacity = min_capacity
            .checked_add(page_mask)
            .ok_or(PdfError::InvalidCapacity)?
            & !page_mask;
        let base = sys::mmap_anon_rw(capacity)?;
        Ok(Self {
            base,
            capacity,
            offset: Cell::new(0),
            wrote_typed: Cell::new(false),
            needs_zero_on_bytes: Cell::new(false),
            objstm_cache: RefCell::new(ObjStmCache::default()),
            objstm_view_len: Cell::new(0),
        })
    }

    /// Bumps the arena offset to allocate `size` bytes aligned to `align`.
    ///
    /// Returns `None` if `align` is not a power of two or if capacity is exceeded.
    #[inline]
    pub fn alloc_raw(&self, size: usize, align: usize) -> Option<NonNull<u8>> {
        if !align.is_power_of_two() {
            return None;
        }
        let base_addr = self.base.as_ptr() as usize;
        let current = self.offset.get();
        let cur_addr = base_addr.checked_add(current)?;
        let align_mask = align - 1;
        let aligned_addr = cur_addr.checked_add(align_mask)? & !align_mask;
        let aligned = aligned_addr - base_addr;
        let end = aligned.checked_add(size)?;
        if end > self.capacity {
            return None;
        }
        self.offset.set(end);
        // SAFETY: `aligned <= end <= self.capacity`, so `self.base.as_ptr().add(aligned)`
        // stays within (or one-past-the-end of, for `size == 0`) the owned `mmap` region
        // and cannot be null.
        Some(unsafe { NonNull::new_unchecked(self.base.as_ptr().add(aligned)) })
    }

    /// Allocates `len` bytes aligned to `CACHE_LINE_SIZE` (64 bytes).
    ///
    /// # Initialization invariant
    /// Anonymous `mmap` pages are zero-initialized by the kernel. If only byte allocations have
    /// been made since creation or `release_pages()`, reused bytes after `reset(&mut self)`
    /// remain initialized `u8` values with zero clearing cost. If any typed `T: Copy` allocation
    /// (which may include padding or `MaybeUninit`) occurred before `reset(&mut self)`, this
    /// method zeroes the returned slice to guarantee no uninitialized bytes are exposed.
    ///
    /// Callers using `alloc_raw` directly must not write uninitialized bytes and later call
    /// `alloc_bytes` without first calling `release_pages()`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub fn alloc_bytes(&self, len: usize) -> Option<&mut [u8]> {
        let ptr = self.alloc_raw(len, CACHE_LINE_SIZE)?;
        // SAFETY: `ptr` is non-null, 64-byte aligned, points to a disjoint `[aligned, aligned + len)`
        // byte range inside the arena's `mmap` region, and all bytes are initialized `u8`s (either
        // fresh kernel-zeroed pages, previously written `u8`s, or explicitly zeroed below).
        // Monotonic bump advancement ensures disjointness from all other live arena borrows
        // until `reset(&mut self)`.
        unsafe {
            if self.needs_zero_on_bytes.get() {
                core::ptr::write_bytes(ptr.as_ptr(), 0, len);
            }
            Some(core::slice::from_raw_parts_mut(ptr.as_ptr(), len))
        }
    }

    /// Allocates `len` zero-initialized bytes aligned to `CACHE_LINE_SIZE` (64 bytes).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub fn alloc_bytes_zeroed(&self, len: usize) -> Option<&mut [u8]> {
        let ptr = self.alloc_raw(len, CACHE_LINE_SIZE)?;
        // SAFETY: `ptr` points to a disjoint `len`-byte range owned by the arena and valid for
        // writes; zeroing initializes every byte before creating `&mut [u8]`.
        unsafe {
            core::ptr::write_bytes(ptr.as_ptr(), 0, len);
            Some(core::slice::from_raw_parts_mut(ptr.as_ptr(), len))
        }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn alloc_val_aligned<T: Copy>(&self, val: T, align: usize) -> Option<&mut T> {
        let ptr = self
            .alloc_raw(core::mem::size_of::<T>(), align)?
            .cast::<T>();
        if core::mem::size_of::<T>() > 0 {
            self.wrote_typed.set(true);
        }
        // SAFETY: `ptr` is non-null, aligned to at least `align_of::<T>()`, valid for writing
        // `size_of::<T>()` bytes, and strictly disjoint from all other live arena borrows.
        unsafe {
            ptr.as_ptr().write(val);
            Some(&mut *ptr.as_ptr())
        }
    }

    /// Allocates and initializes a single `T`, aligned to `max(align_of::<T>(), 64)`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub fn alloc_val<T: Copy>(&self, val: T) -> Option<&mut T> {
        self.alloc_val_aligned(val, core::mem::align_of::<T>().max(CACHE_LINE_SIZE))
    }

    /// Allocates a slice of `len` copies of `val`, aligned to `max(align_of::<T>(), 64)`.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_slice_fill<T: Copy>(&self, len: usize, val: T) -> Option<&mut [T]> {
        let bytes = len.checked_mul(core::mem::size_of::<T>())?;
        let align = core::mem::align_of::<T>().max(CACHE_LINE_SIZE);
        let ptr = self.alloc_raw(bytes, align)?.cast::<T>();
        if core::mem::size_of::<T>() == 0 {
            // SAFETY: For zero-sized `T`, `ptr` is non-null and properly aligned for `T`, and
            // `len` elements occupy zero bytes.
            return Some(unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), len) });
        }
        if len > 0 {
            self.wrote_typed.set(true);
        }
        // SAFETY: `ptr` is non-null, aligned to `align >= align_of::<T>()`, valid for writing
        // `len` contiguous `T` elements, and strictly disjoint from all other live arena borrows.
        unsafe {
            for i in 0..len {
                ptr.as_ptr().add(i).write(val);
            }
            Some(core::slice::from_raw_parts_mut(ptr.as_ptr(), len))
        }
    }

    /// Allocates a slice and copies `src` into it, aligned to `max(align_of::<T>(), 64)`.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> Option<&mut [T]> {
        let bytes = src.len().checked_mul(core::mem::size_of::<T>())?;
        let align = core::mem::align_of::<T>().max(CACHE_LINE_SIZE);
        let ptr = self.alloc_raw(bytes, align)?.cast::<T>();
        if bytes > 0 {
            self.wrote_typed.set(true);
        }
        // SAFETY: `ptr` is non-null, aligned to `align >= align_of::<T>()`, valid for writing
        // `src.len()` contiguous `T` elements, and disjoint from `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
            Some(core::slice::from_raw_parts_mut(ptr.as_ptr(), src.len()))
        }
    }

    /// Allocates and initializes a single `T` with its natural alignment (`align_of::<T>()`).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub fn alloc_compact<T: Copy>(&self, val: T) -> Option<&mut T> {
        self.alloc_val_aligned(val, core::mem::align_of::<T>())
    }

    /// Returns `(n, first, backing)` if `/ObjStm` `stm_num` is already placed in the current
    /// arena generation (zero copy and zero decompression).
    pub(crate) fn objstm_arena_view(
        &self,
        doc_ptr: usize,
        doc_len: usize,
        stm_num: u32,
    ) -> Option<(usize, usize, &[u8])> {
        let len = self.objstm_view_len.get() as usize;
        if len == 0 {
            return None;
        }
        let cache = self.objstm_cache.borrow();
        for v in &cache.views[..len] {
            if v.valid && v.doc_ptr == doc_ptr && v.doc_len == doc_len && v.stm_num == stm_num {
                // SAFETY: `v.valid` is only set after `alloc_bytes(v.arena_len)` placed and
                // initialized `[v.arena_off..v.arena_off + v.arena_len]` in the current arena
                // generation, and `objstm_view_len` is reset to `0` by `reset(&mut self)` and
                // `release_pages(&mut self)` before any arena memory can be overwritten.
                let slice = unsafe {
                    core::slice::from_raw_parts(self.base.as_ptr().add(v.arena_off), v.arena_len)
                };
                return Some((v.n, v.first, slice));
            }
        }
        None
    }

    fn record_objstm_view(
        &self,
        doc_ptr: usize,
        doc_len: usize,
        stm_num: u32,
        n: usize,
        first: usize,
        arena_buf: &[u8],
    ) {
        let arena_off = (arena_buf.as_ptr() as usize) - (self.base.as_ptr() as usize);
        let len = self.objstm_view_len.get() as usize;
        let mut cache = self.objstm_cache.borrow_mut();
        if len == 0 {
            cache.view_next = 0;
        }
        let idx = cache.view_next % OBJ_STM_CACHE_SLOTS;
        cache.view_next = idx + 1;
        cache.views[idx] = ArenaObjStmView {
            doc_ptr,
            doc_len,
            stm_num,
            n,
            first,
            arena_off,
            arena_len: arena_buf.len(),
            valid: true,
        };
        self.objstm_view_len
            .set((len + 1).min(OBJ_STM_CACHE_SLOTS) as u8);
    }

    /// On a cross-page cache hit, copies the cached decoded `/ObjStm` bytes into this arena
    /// generation without re-decompressing.
    pub(crate) fn objstm_cached_copy(
        &self,
        doc_ptr: usize,
        doc_len: usize,
        stm_num: u32,
    ) -> Option<Result<CachedObjStm<'_>, PdfError>> {
        let cache = self.objstm_cache.borrow();
        let slot = cache.slots.iter().find(|s| {
            !s.decoded.is_empty()
                && s.doc_ptr == doc_ptr
                && s.doc_len == doc_len
                && s.stm_num == stm_num
        })?;
        let Some(arena_buf) = self.alloc_bytes(slot.decoded.len()) else {
            return Some(Err(PdfError::ArenaExhausted));
        };
        arena_buf.copy_from_slice(&slot.decoded);
        let n = slot.n;
        let first = slot.first;
        drop(cache);
        self.record_objstm_view(doc_ptr, doc_len, stm_num, n, first, arena_buf);
        Some(Ok((n, first, arena_buf)))
    }

    /// Copies freshly decoded `/ObjStm` bytes into the current arena generation and caches
    /// streams `<= OBJ_STM_CACHE_MAX_BYTES` across resets.
    pub(crate) fn objstm_store(
        &self,
        doc_ptr: usize,
        doc_len: usize,
        stm_num: u32,
        n: usize,
        first: usize,
        decoded: Vec<u8>,
    ) -> Result<&[u8], PdfError> {
        let arena_buf = self
            .alloc_bytes(decoded.len())
            .ok_or(PdfError::ArenaExhausted)?;
        arena_buf.copy_from_slice(&decoded);
        self.record_objstm_view(doc_ptr, doc_len, stm_num, n, first, arena_buf);

        if decoded.len() <= OBJ_STM_CACHE_MAX_BYTES {
            let mut cache = self.objstm_cache.borrow_mut();
            let idx = cache.next_evict % OBJ_STM_CACHE_SLOTS;
            cache.next_evict = idx + 1;
            cache.slots[idx] = ObjStmSlot {
                doc_ptr,
                doc_len,
                stm_num,
                n,
                first,
                decoded,
            };
        }

        Ok(arena_buf)
    }

    /// Resets the bump cursor to 0 in O(1) time without releasing physical pages.
    ///
    /// Taking `&mut self` statically prevents any previously borrowed slice or reference from
    /// remaining live across the reset.
    #[inline]
    pub fn reset(&mut self) {
        self.offset.set(0);
        self.objstm_view_len.set(0);
        if self.wrote_typed.get() {
            self.needs_zero_on_bytes.set(true);
        }
    }

    /// Resets the arena and discards physical backing pages via `MADV_DONTNEED`.
    pub fn release_pages(&mut self) -> Result<(), PdfError> {
        self.reset();
        let mut cache = self.objstm_cache.borrow_mut();
        for slot in &mut cache.slots {
            *slot = ObjStmSlot::default();
        }
        cache.next_evict = 0;
        cache.view_next = 0;
        drop(cache);
        // SAFETY: `self.base` is page-aligned and mapped for `self.capacity` bytes, and `&mut self`
        // guarantees no live references into the arena exist while `MADV_DONTNEED` zeroes pages.
        unsafe { sys::madvise_region(self.base, self.capacity, sys::MADV_DONTNEED)? };
        self.wrote_typed.set(false);
        self.needs_zero_on_bytes.set(false);
        Ok(())
    }

    /// Returns the number of bytes currently consumed in the arena.
    #[inline]
    pub fn used(&self) -> usize {
        self.offset.get()
    }

    /// Returns the total byte capacity of the arena (a multiple of `PAGE_SIZE`).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the remaining unallocated byte capacity in the arena.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.capacity - self.offset.get()
    }
}

impl Drop for PageArena {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.capacity` were allocated by `sys::mmap_anon_rw` and
        // `&mut self` guarantees no live references into the arena remain.
        let _ = unsafe { sys::munmap_region(self.base, self.capacity) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Zst;

    #[test]
    fn capacity_validation_and_rounding() {
        assert_eq!(PageArena::new(0).err(), Some(PdfError::InvalidCapacity));
        assert_eq!(
            PageArena::new(usize::MAX).err(),
            Some(PdfError::InvalidCapacity)
        );

        let arena = PageArena::new(1).expect("1 byte rounds up to PAGE_SIZE");
        assert_eq!(arena.capacity(), sys::PAGE_SIZE);
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), sys::PAGE_SIZE);
    }

    #[test]
    fn cache_line_alignment_and_disjoint_borrows() {
        let arena = PageArena::new(2 * sys::PAGE_SIZE).expect("arena alloc");

        let a = arena.alloc_bytes(7).expect("alloc a");
        let a_addr = a.as_ptr() as usize;
        assert_eq!(a_addr % CACHE_LINE_SIZE, 0);
        a.fill(0xAA);

        let b = arena.alloc_val(0x1234_5678_u64).expect("alloc b");
        let b_addr = (b as *const u64) as usize;
        assert_eq!(b_addr % CACHE_LINE_SIZE, 0);
        assert!(b_addr >= a_addr + CACHE_LINE_SIZE);

        let c = arena.alloc_slice_copy(&[1u32, 2, 3, 4]).expect("alloc c");
        let c_addr = c.as_ptr() as usize;
        assert_eq!(c_addr % CACHE_LINE_SIZE, 0);
        assert_eq!(c, &[1, 2, 3, 4]);

        // Both `a`, `b`, and `c` are simultaneously valid and disjoint.
        assert_eq!(a, &[0xAA; 7]);
        assert_eq!(*b, 0x1234_5678);
    }

    #[test]
    fn compact_zero_len_and_zst_allocs() {
        let arena = PageArena::new(sys::PAGE_SIZE).expect("arena alloc");

        let empty = arena.alloc_bytes(0).expect("zero-len bytes");
        assert_eq!(empty.len(), 0);
        assert_eq!((empty.as_ptr() as usize) % CACHE_LINE_SIZE, 0);

        let zst_val = arena.alloc_val(Zst).expect("zst val");
        assert_eq!(*zst_val, Zst);

        let zst_slice = arena.alloc_slice_fill(1024, Zst).expect("zst slice");
        assert_eq!(zst_slice.len(), 1024);

        let x = arena.alloc_compact(10u8).expect("compact u8");
        let y = arena.alloc_compact(20u8).expect("compact u8");
        assert_eq!((y as *const u8) as usize - (x as *const u8) as usize, 1);
    }

    #[test]
    fn exhaustion_reset_and_zeroing() {
        let mut arena = PageArena::new(sys::PAGE_SIZE).expect("arena alloc");
        let first_ptr = {
            let full = arena.alloc_bytes(sys::PAGE_SIZE).expect("exact capacity");
            full.fill(0x55);
            full.as_ptr() as usize
        };

        assert!(arena.alloc_bytes(1).is_none());
        assert_eq!(arena.remaining(), 0);

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), sys::PAGE_SIZE);

        let reused = arena.alloc_bytes_zeroed(128).expect("reused zeroed");
        assert_eq!(reused.as_ptr() as usize, first_ptr);
        assert!(reused.iter().all(|&b| b == 0));

        arena.release_pages().expect("release pages");
        assert_eq!(arena.used(), 0);
        let after_release = arena.alloc_bytes(128).expect("post release alloc");
        assert!(after_release.iter().all(|&b| b == 0));
    }

    #[test]
    fn typed_alloc_reset_zeroes_subsequent_alloc_bytes() {
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Padded(u8, u32);

        let mut arena = PageArena::new(sys::PAGE_SIZE).expect("arena alloc");
        let val = arena.alloc_val(Padded(0xAA, 0xBBCC_DDEE)).expect("padded");
        assert_eq!(val.0, 0xAA);
        assert_eq!(val.1, 0xBBCC_DDEE);

        arena.reset();
        let bytes = arena.alloc_bytes(64).expect("reused bytes");
        assert!(bytes.iter().all(|&b| b == 0));

        arena.release_pages().expect("release clears sticky flag");
        let fresh = arena.alloc_bytes(64).expect("fresh bytes");
        fresh.fill(0x33);
        arena.reset();
        let fast_reused = arena.alloc_bytes(64).expect("fast reused bytes");
        assert!(fast_reused.iter().all(|&b| b == 0x33));
    }

    #[test]
    fn objstm_cache_and_reset_lifecycle() {
        let mut arena = PageArena::new(sys::PAGE_SIZE).expect("arena alloc");
        let payload = b"1 0 << /Type /Page >>".to_vec();
        let doc_ptr = 0x1000usize;
        let doc_len = 4096usize;
        let stm_num = 7u32;

        {
            let stored = arena
                .objstm_store(doc_ptr, doc_len, stm_num, 1, 4, payload.clone())
                .expect("store objstm");
            assert_eq!(stored, payload.as_slice());
            let (n, first, view) = arena
                .objstm_arena_view(doc_ptr, doc_len, stm_num)
                .expect("arena view hit");
            assert_eq!((n, first, view), (1, 4, payload.as_slice()));
        }

        arena.reset();
        assert!(arena.objstm_arena_view(doc_ptr, doc_len, stm_num).is_none());

        {
            let (n, first, copied) = arena
                .objstm_cached_copy(doc_ptr, doc_len, stm_num)
                .expect("cross-reset cache hit")
                .expect("copy fits");
            assert_eq!((n, first, copied), (1, 4, payload.as_slice()));
            let (vn, vfirst, view) = arena
                .objstm_arena_view(doc_ptr, doc_len, stm_num)
                .expect("arena view hit after cached copy");
            assert_eq!((vn, vfirst, view), (1, 4, payload.as_slice()));
        }

        arena.release_pages().expect("release pages");
        assert!(arena.objstm_arena_view(doc_ptr, doc_len, stm_num).is_none());
        assert!(
            arena
                .objstm_cached_copy(doc_ptr, doc_len, stm_num)
                .is_none()
        );
    }
}
