//! Read-only zero-copy `mmap` file wrapper with `madvise` paging hints.

use core::ops::Deref;
use core::ptr::NonNull;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::{PdfError, sys};

/// Kernel paging advice corresponding to `madvise(2)` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MAdvice {
    Normal,
    Random,
    Sequential,
    WillNeed,
    DontNeed,
    HugePage,
}

impl MAdvice {
    #[inline]
    const fn as_raw(self) -> i32 {
        match self {
            Self::Normal => sys::MADV_NORMAL,
            Self::Random => sys::MADV_RANDOM,
            Self::Sequential => sys::MADV_SEQUENTIAL,
            Self::WillNeed => sys::MADV_WILLNEED,
            Self::DontNeed => sys::MADV_DONTNEED,
            Self::HugePage => sys::MADV_HUGEPAGE,
        }
    }
}

/// RAII guard ensuring an opened file descriptor is closed on every exit path.
struct FdGuard(i32);

impl Drop for FdGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid open file descriptor owned exclusively by this guard.
        let _ = unsafe { sys::close_fd(self.0) };
    }
}

fn open_nul(bytes: &[u8]) -> Result<i32, PdfError> {
    if bytes.contains(&0) {
        return Err(PdfError::InvalidPath);
    }
    if bytes.len() < 4096 {
        let mut buf = [0u8; 4096];
        buf[..bytes.len()].copy_from_slice(bytes);
        buf[bytes.len()] = 0;
        // SAFETY: `buf` contains a valid NUL-terminated path with no interior NULs and lives
        // for the entire `openat_readonly` syscall.
        return unsafe { sys::openat_readonly(buf.as_ptr()) };
    }
    let mut buf = Vec::with_capacity(bytes.len() + 1);
    buf.extend_from_slice(bytes);
    buf.push(0);
    // SAFETY: `buf` contains a valid NUL-terminated path with no interior NULs and lives
    // for the entire `openat_readonly` syscall.
    unsafe { sys::openat_readonly(buf.as_ptr()) }
}

/// Immutable, `mmap`-backed view of a regular file.
pub struct MmapFile {
    ptr: NonNull<u8>,
    len: usize,
}

impl MmapFile {
    /// Opens `path` read-only, validates it is a regular file, and maps it with `MAP_PRIVATE`.
    ///
    /// Empty regular files succeed without invoking `mmap(2)`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PdfError> {
        let bytes = path.as_ref().as_os_str().as_bytes();
        let fd = FdGuard(open_nul(bytes)?);

        // SAFETY: `fd.0` is a valid open file descriptor owned by `fd`.
        let st = unsafe { sys::fstat_fd(fd.0)? };
        if (st.st_mode & sys::S_IFMT) != sys::S_IFREG {
            return Err(PdfError::NotRegularFile);
        }
        if st.st_size < 0 {
            return Err(PdfError::InvalidCapacity);
        }
        let len = usize::try_from(st.st_size).map_err(|_| PdfError::InvalidCapacity)?;
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
            });
        }

        // SAFETY: `fd.0` refers to an open regular file of `len` (> 0) bytes.
        let ptr = unsafe { sys::mmap_file_ro(len, fd.0)? };
        Ok(Self { ptr, len })
    }

    /// Returns the entire mapped file as an immutable byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to a valid read-only `MAP_PRIVATE` mapping of `self.len`
            // bytes that stays mapped and unmodified for `&self`'s lifetime (under the standard
            // `mmap` precondition that no external process concurrently truncates the file).
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Returns the length of the mapped file in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the mapped file is zero bytes long.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Issues `advice` over the entire mapped file.
    pub fn advise(&self, advice: MAdvice) -> Result<(), PdfError> {
        if self.len == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` is page-aligned (returned by `mmap`) and valid for `self.len`
        // bytes; `MmapFile` is read-only (`PROT_READ`), so paging hints cannot invalidate data.
        unsafe { sys::madvise_region(self.ptr, self.len, advice.as_raw()) }
    }

    /// Hints random access over the whole file (`MADV_RANDOM`).
    #[inline]
    pub fn advise_random(&self) -> Result<(), PdfError> {
        self.advise(MAdvice::Random)
    }

    /// Hints sequential access over the whole file (`MADV_SEQUENTIAL`).
    #[inline]
    pub fn advise_sequential(&self) -> Result<(), PdfError> {
        self.advise(MAdvice::Sequential)
    }

    /// Prefetches `[offset, offset + len)` into the page cache (`MADV_WILLNEED`).
    #[inline]
    pub fn advise_willneed(&self, offset: usize, len: usize) -> Result<(), PdfError> {
        self.advise_range(offset, len, MAdvice::WillNeed)
    }

    /// Releases pages covering `[offset, offset + len)` (`MADV_DONTNEED`).
    #[inline]
    pub fn advise_dontneed(&self, offset: usize, len: usize) -> Result<(), PdfError> {
        self.advise_range(offset, len, MAdvice::DontNeed)
    }

    /// Issues `advice` over `[offset, offset + len)`, clamping to file bounds and aligning down
    /// to `PAGE_SIZE`. Out-of-range or zero-length requests are no-ops.
    pub fn advise_range(&self, offset: usize, len: usize, advice: MAdvice) -> Result<(), PdfError> {
        if self.len == 0 || len == 0 || offset >= self.len {
            return Ok(());
        }
        let end = offset.saturating_add(len).min(self.len);
        let aligned_start = offset & !(sys::PAGE_SIZE - 1);
        let aligned_len = end - aligned_start;

        // SAFETY: `aligned_start <= offset < self.len`, so `self.ptr.as_ptr().add(aligned_start)`
        // stays within the mapped region and remains non-null.
        let ptr = unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(aligned_start)) };
        // SAFETY: `ptr` is `PAGE_SIZE`-aligned (since `self.ptr` is page-aligned and
        // `aligned_start` is a multiple of `PAGE_SIZE`), and `ptr..ptr+aligned_len` lies within
        // this read-only mapping.
        unsafe { sys::madvise_region(ptr, aligned_len, advice.as_raw()) }
    }
}

impl Deref for MmapFile {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for MmapFile {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` were obtained from `sys::mmap_file_ro`, are still
            // mapped, and `&mut self` guarantees no live references remain.
            let _ = unsafe { sys::munmap_region(self.ptr, self.len) };
        }
    }
}

// SAFETY: `MmapFile` owns an immutable `PROT_READ | MAP_PRIVATE` kernel mapping and exposes no
// interior mutability; transferring ownership across threads is safe. (As with any file `mmap`,
// external concurrent truncation of the underlying file by another process is outside Rust's
// memory model.)
unsafe impl Send for MmapFile {}

// SAFETY: Concurrent shared reads (`&[u8]`) and kernel-synchronized `madvise(2)` hints over a
// read-only `PROT_READ | MAP_PRIVATE` mapping are thread-safe, and `munmap` only runs in `Drop`
// with `&mut self`. (External concurrent truncation of the backing file is outside Rust's
// memory model.)
unsafe impl Sync for MmapFile {}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicU64, Ordering};
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn create(contents: &[u8]) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let name = format!("zpdf_mmap_test_{}_{}.bin", sys::gettid(), id);
            let path = std::env::temp_dir().join(name);
            fs::write(&path, contents).expect("write temp file");
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn open_and_read_contents() {
        let mut payload = vec![0u8; 16 * 1024 + 123];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let tmp = TempFile::create(&payload);
        let mapped = MmapFile::open(&tmp.path).expect("open mmap file");
        assert_eq!(mapped.len(), payload.len());
        assert!(!mapped.is_empty());
        assert_eq!(mapped.as_bytes(), payload.as_slice());
        assert_eq!(&*mapped, payload.as_slice());
        assert_eq!(mapped.as_ref(), payload.as_slice());
    }

    #[test]
    fn empty_file_succeeds() {
        let tmp = TempFile::create(&[]);
        let mapped = MmapFile::open(&tmp.path).expect("open empty file");
        assert_eq!(mapped.len(), 0);
        assert!(mapped.is_empty());
        assert_eq!(mapped.as_bytes(), &[]);
        assert_eq!(mapped.advise_random(), Ok(()));
        assert_eq!(mapped.advise_willneed(0, 4096), Ok(()));
    }

    #[test]
    fn missing_file_errors() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let missing = std::env::temp_dir().join(format!(
            "zpdf_definitely_missing_{}_{}.pdf",
            sys::gettid(),
            id
        ));
        let err = MmapFile::open(&missing)
            .err()
            .expect("missing file should fail");
        assert!(matches!(
            err,
            PdfError::SyscallFailed {
                syscall: "openat",
                ..
            }
        ));
    }

    #[test]
    fn directory_returns_not_regular_file() {
        let err = MmapFile::open(std::env::temp_dir())
            .err()
            .expect("directory should fail");
        assert_eq!(err, PdfError::NotRegularFile);
    }

    #[test]
    fn interior_nul_returns_invalid_path() {
        let err = MmapFile::open("/tmp/bad\0path.pdf")
            .err()
            .expect("interior nul should fail");
        assert_eq!(err, PdfError::InvalidPath);
    }

    #[test]
    fn madvise_hints_and_bounds() {
        let payload = vec![0x5Au8; 3 * sys::PAGE_SIZE + 77];
        let tmp = TempFile::create(&payload);
        let mapped = MmapFile::open(&tmp.path).expect("open mmap file");

        assert_eq!(mapped.advise_random(), Ok(()));
        assert_eq!(mapped.advise_sequential(), Ok(()));
        assert_eq!(mapped.advise_willneed(17, 5000), Ok(()));
        assert_eq!(mapped.advise_dontneed(sys::PAGE_SIZE + 13, 2000), Ok(()));
        // Out-of-range and zero-length hints are safe no-ops.
        assert_eq!(
            mapped.advise_range(payload.len(), 64, MAdvice::WillNeed),
            Ok(())
        );
        assert_eq!(
            mapped.advise_range(payload.len() + 4096, 64, MAdvice::DontNeed),
            Ok(())
        );
        assert_eq!(mapped.advise_range(128, 0, MAdvice::Random), Ok(()));
        assert_eq!(
            mapped.advise_willneed(payload.len() - 10, usize::MAX),
            Ok(())
        );
    }
}
