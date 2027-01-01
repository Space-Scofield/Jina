//! Direct Linux x86-64 syscall wrappers, macOS `libSystem` bindings, kernel ABI structs,
//! and cycle counters.

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_os = "macos",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )
)))]
compile_error!("zpdf targets Linux x86_64 or macOS (aarch64/x86_64)");

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    target_arch = "aarch64"
))]
use core::arch::asm;
use core::ptr::NonNull;

use crate::PdfError;

#[cfg(target_os = "linux")]
mod platform {
    use super::*;

    // Verified Linux x86-64 syscall numbers (`/usr/include/asm/unistd_64.h`).
    pub const SYS_READ: usize = 0;
    pub const SYS_WRITE: usize = 1;
    pub const SYS_CLOSE: usize = 3;
    pub const SYS_FSTAT: usize = 5;
    pub const SYS_POLL: usize = 7;
    pub const SYS_MMAP: usize = 9;
    pub const SYS_MUNMAP: usize = 11;
    pub const SYS_MADVISE: usize = 28;
    pub const SYS_NANOSLEEP: usize = 35;
    pub const SYS_GETPID: usize = 39;
    pub const SYS_SOCKET: usize = 41;
    pub const SYS_CONNECT: usize = 42;
    pub const SYS_SENDMSG: usize = 46;
    pub const SYS_RECVMSG: usize = 47;
    pub const SYS_SOCKETPAIR: usize = 53;
    pub const SYS_FTRUNCATE: usize = 77;
    pub const SYS_GETTID: usize = 186;
    pub const SYS_SCHED_SETAFFINITY: usize = 203;
    pub const SYS_OPENAT: usize = 257;
    pub const SYS_MEMFD_CREATE: usize = 319;

    // Verified Linux kernel constants.
    pub const AT_FDCWD: isize = -100;
    pub const O_RDONLY: i32 = 0;
    pub const O_CLOEXEC: i32 = 1 << 19;

    pub const PROT_READ: i32 = 0x1;
    pub const PROT_WRITE: i32 = 0x2;
    pub const MAP_SHARED: i32 = 0x1;
    pub const MAP_PRIVATE: i32 = 0x2;
    pub const MAP_ANONYMOUS: i32 = 0x20;

    pub const AF_UNIX: i32 = 1;
    pub const SOCK_STREAM: i32 = 1;
    pub const SOCK_CLOEXEC: i32 = 0o2000000;
    pub const SOCK_NONBLOCK: i32 = 0o4000;
    pub const SOL_SOCKET: i32 = 1;
    pub const SCM_RIGHTS: i32 = 1;
    pub const MSG_NOSIGNAL: i32 = 0x4000;
    pub const MSG_CMSG_CLOEXEC: i32 = 0x4000_0000;

    pub const POLLIN: i16 = 0x0001;
    pub const POLLOUT: i16 = 0x0004;

    pub const MFD_CLOEXEC: u32 = 0x0001;

    pub const EINTR: i32 = 4;
    pub const EAGAIN: i32 = 11;

    pub const MADV_NORMAL: i32 = 0;
    pub const MADV_RANDOM: i32 = 1;
    pub const MADV_SEQUENTIAL: i32 = 2;
    pub const MADV_WILLNEED: i32 = 3;
    pub const MADV_DONTNEED: i32 = 4;
    pub const MADV_HUGEPAGE: i32 = 14;

    pub const S_IFMT: u32 = 0o170000;
    pub const S_IFREG: u32 = 0o100000;

    pub const PAGE_SIZE: usize = 4096;

    /// Exact Linux x86-64 `struct stat` layout (`/usr/include/asm/stat.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct KernelStat {
        pub st_dev: u64,
        pub st_ino: u64,
        pub st_nlink: u64,
        pub st_mode: u32,
        pub st_uid: u32,
        pub st_gid: u32,
        pub __pad0: u32,
        pub st_rdev: u64,
        pub st_size: i64,
        pub st_blksize: i64,
        pub st_blocks: i64,
        pub st_atime: u64,
        pub st_atime_nsec: u64,
        pub st_mtime: u64,
        pub st_mtime_nsec: u64,
        pub st_ctime: u64,
        pub st_ctime_nsec: u64,
        pub __unused: [i64; 3],
    }

    const _: () = assert!(core::mem::size_of::<KernelStat>() == 144);
    const _: () = assert!(core::mem::offset_of!(KernelStat, st_mode) == 24);
    const _: () = assert!(core::mem::offset_of!(KernelStat, st_size) == 48);

    /// Exact Linux x86-64 `struct iovec` layout (`/usr/include/bits/types/struct_iovec.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct IoVec {
        pub iov_base: *mut u8,
        pub iov_len: usize,
    }

    const _: () = assert!(core::mem::size_of::<IoVec>() == 16);

    /// Exact Linux x86-64 `struct msghdr` layout (`/usr/include/bits/socket.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct MsgHdr {
        pub msg_name: *mut u8,
        pub msg_namelen: u32,
        pub _pad0: u32,
        pub msg_iov: *mut IoVec,
        pub msg_iovlen: usize,
        pub msg_control: *mut u8,
        pub msg_controllen: usize,
        pub msg_flags: i32,
        pub _pad1: i32,
    }

    const _: () = assert!(core::mem::size_of::<MsgHdr>() == 56);
    const _: () = assert!(core::mem::offset_of!(MsgHdr, msg_iov) == 16);
    const _: () = assert!(core::mem::offset_of!(MsgHdr, msg_control) == 32);
    const _: () = assert!(core::mem::offset_of!(MsgHdr, msg_flags) == 48);

    /// Ancillary control message buffer for passing a single file descriptor via `SCM_RIGHTS`.
    ///
    /// `CMSG_LEN(size_of::<i32>()) == 16 + 4 == 20`, `CMSG_SPACE(size_of::<i32>()) == 24`.
    #[repr(C, align(8))]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct CmsgFdBuf {
        pub cmsg_len: usize,
        pub cmsg_level: i32,
        pub cmsg_type: i32,
        pub fd: i32,
        pub _pad: u32,
    }

    const _: () = assert!(core::mem::size_of::<CmsgFdBuf>() == 24);

    /// Exact Linux x86-64 `struct pollfd` layout (`/usr/include/sys/poll.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct PollFd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }

    const _: () = assert!(core::mem::size_of::<PollFd>() == 8);

    /// Exact Linux x86-64 `struct sockaddr_un` layout (`/usr/include/sys/un.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SockAddrUn {
        pub sun_family: u16,
        pub sun_path: [u8; 108],
    }

    const _: () = assert!(core::mem::size_of::<SockAddrUn>() == 110);

    /// Exact Linux x86-64 `struct timespec` layout (`/usr/include/linux/time_types.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct KernelTimespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    const _: () = assert!(core::mem::size_of::<KernelTimespec>() == 16);
    const _: () = assert!(core::mem::size_of::<usize>() == 8);

    impl Default for SockAddrUn {
        #[inline]
        fn default() -> Self {
            Self {
                sun_family: 0,
                sun_path: [0u8; 108],
            }
        }
    }

    /// Executes a 0-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr` must be a valid Linux x86-64 syscall number whose kernel contract is satisfied with
    /// zero register arguments, and whose side effects do not violate Rust aliasing/lifetime rules.
    #[inline]
    pub unsafe fn syscall0(nr: usize) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees `nr` is a valid 0-argument syscall. `rcx` and `r11` are
        // clobbered by the x86-64 `syscall` instruction; `nostack` holds because `syscall` does
        // not touch the user stack.
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Executes a 1-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr` and `a1` must satisfy the kernel ABI and memory/fd preconditions of that syscall.
    #[inline]
    pub unsafe fn syscall1(nr: usize, a1: usize) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees syscall `nr` preconditions for `a1`. Registers follow the
        // Linux x86-64 syscall ABI (`rax`, `rdi`, clobbers `rcx`/`r11`).
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                in("rdi") a1,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Executes a 2-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr`, `a1`, and `a2` must satisfy the kernel ABI and memory/fd preconditions of that syscall.
    #[inline]
    pub unsafe fn syscall2(nr: usize, a1: usize, a2: usize) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees syscall `nr` preconditions for `a1..=a2`. Registers follow the
        // Linux x86-64 syscall ABI (`rax`, `rdi`, `rsi`, clobbers `rcx`/`r11`).
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                in("rdi") a1,
                in("rsi") a2,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Executes a 3-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr` and `a1..=a3` must satisfy the kernel ABI and memory/fd preconditions of that syscall.
    #[inline]
    pub unsafe fn syscall3(nr: usize, a1: usize, a2: usize, a3: usize) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees syscall `nr` preconditions for `a1..=a3`. Registers follow the
        // Linux x86-64 syscall ABI (`rax`, `rdi`, `rsi`, `rdx`, clobbers `rcx`/`r11`).
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                in("rdi") a1,
                in("rsi") a2,
                in("rdx") a3,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Executes a 4-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr` and `a1..=a4` must satisfy the kernel ABI and memory/fd preconditions of that syscall.
    #[inline]
    pub unsafe fn syscall4(nr: usize, a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees syscall `nr` preconditions for `a1..=a4`. Registers follow the
        // Linux x86-64 syscall ABI (`rax`, `rdi`, `rsi`, `rdx`, `r10`, clobbers `rcx`/`r11`).
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                in("rdi") a1,
                in("rsi") a2,
                in("rdx") a3,
                in("r10") a4,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Executes a 6-argument Linux x86-64 syscall.
    ///
    /// # Safety
    /// `nr` and `a1..=a6` must satisfy the kernel ABI and memory/fd preconditions of that syscall.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub unsafe fn syscall6(
        nr: usize,
        a1: usize,
        a2: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
    ) -> usize {
        let ret: usize;
        // SAFETY: Caller guarantees syscall `nr` preconditions for `a1..=a6`. Registers follow the
        // Linux x86-64 syscall ABI (`rax`, `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9`, clobbers
        // `rcx`/`r11`).
        unsafe {
            asm!(
                "syscall",
                inout("rax") nr => ret,
                in("rdi") a1,
                in("rsi") a2,
                in("rdx") a3,
                in("r10") a4,
                in("r8") a5,
                in("r9") a6,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Converts a raw Linux syscall return value into `Result<usize, PdfError>`.
    #[inline]
    pub fn check_syscall(ret: usize, syscall: &'static str) -> Result<usize, PdfError> {
        if ret >= (-4095isize as usize) {
            Err(PdfError::SyscallFailed {
                syscall,
                errno: -(ret as isize) as i32,
            })
        } else {
            Ok(ret)
        }
    }

    /// Opens `path_nul` read-only with `O_CLOEXEC` relative to `AT_FDCWD`.
    ///
    /// # Safety
    /// `path_nul` must be non-null and point to a valid NUL-terminated C byte string readable
    /// for the duration of the syscall.
    pub unsafe fn openat_readonly(path_nul: *const u8) -> Result<i32, PdfError> {
        // SAFETY: Caller guarantees `path_nul` points to a valid NUL-terminated string.
        let ret = unsafe {
            syscall4(
                SYS_OPENAT,
                AT_FDCWD as usize,
                path_nul as usize,
                (O_RDONLY | O_CLOEXEC) as usize,
                0,
            )
        };
        check_syscall(ret, "openat").map(|fd| fd as i32)
    }

    /// Closes a file descriptor.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor owned exclusively by the caller.
    pub unsafe fn close_fd(fd: i32) -> Result<(), PdfError> {
        // SAFETY: Caller guarantees `fd` is a valid open file descriptor.
        let ret = unsafe { syscall1(SYS_CLOSE, fd as isize as usize) };
        check_syscall(ret, "close").map(|_| ())
    }

    /// Queries file metadata via `fstat(2)`.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor.
    pub unsafe fn fstat_fd(fd: i32) -> Result<KernelStat, PdfError> {
        let mut stat = KernelStat::default();
        // SAFETY: Caller guarantees `fd` is valid; `&mut stat` is a writable 144-byte `KernelStat`
        // buffer aligned to 8 bytes.
        let ret = unsafe {
            syscall2(
                SYS_FSTAT,
                fd as isize as usize,
                (&mut stat as *mut KernelStat) as usize,
            )
        };
        check_syscall(ret, "fstat")?;
        Ok(stat)
    }

    /// Creates a private read-only file mapping (`PROT_READ | MAP_PRIVATE`) at offset 0.
    ///
    /// # Safety
    /// `fd` must be a valid readable file descriptor backing a mappable regular file of at
    /// least `len` bytes.
    pub unsafe fn mmap_file_ro(len: usize, fd: i32) -> Result<NonNull<u8>, PdfError> {
        if len == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        // SAFETY: `addr = 0` lets the kernel pick a fresh non-overlapping address range. Caller
        // guarantees `fd` is a valid readable regular file descriptor.
        let ret = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                len,
                PROT_READ as usize,
                MAP_PRIVATE as usize,
                fd as isize as usize,
                0,
            )
        };
        let addr = check_syscall(ret, "mmap")?;
        NonNull::new(addr as *mut u8).ok_or(PdfError::SyscallFailed {
            syscall: "mmap",
            errno: 0,
        })
    }

    /// Creates a private read-write anonymous mapping (`PROT_READ | PROT_WRITE | MAP_PRIVATE | MAP_ANONYMOUS`).
    pub fn mmap_anon_rw(len: usize) -> Result<NonNull<u8>, PdfError> {
        if len == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        // SAFETY: `MAP_ANONYMOUS | MAP_PRIVATE` with `addr = 0` and `fd = -1` requests a fresh,
        // zero-initialized anonymous virtual memory region from the kernel.
        let ret = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                len,
                (PROT_READ | PROT_WRITE) as usize,
                (MAP_PRIVATE | MAP_ANONYMOUS) as usize,
                -1i32 as isize as usize,
                0,
            )
        };
        let addr = check_syscall(ret, "mmap")?;
        NonNull::new(addr as *mut u8).ok_or(PdfError::SyscallFailed {
            syscall: "mmap",
            errno: 0,
        })
    }

    /// Unmaps a virtual memory region previously returned by `mmap`.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be a valid mapped region owned by the caller with no outstanding
    /// references or concurrent accesses.
    pub unsafe fn munmap_region(ptr: NonNull<u8>, len: usize) -> Result<(), PdfError> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr..ptr+len` is a valid owned mapping with no live borrows.
        let ret = unsafe { syscall2(SYS_MUNMAP, ptr.as_ptr() as usize, len) };
        check_syscall(ret, "munmap").map(|_| ())
    }

    /// Issues a kernel paging hint via `madvise(2)`.
    ///
    /// # Safety
    /// `ptr` must be page-aligned and `ptr..ptr+len` must lie inside a mapped region. When
    /// `advice == MADV_DONTNEED` on writable anonymous memory, the caller must hold exclusive
    /// access (no live references to the discarded bytes).
    pub unsafe fn madvise_region(
        ptr: NonNull<u8>,
        len: usize,
        advice: i32,
    ) -> Result<(), PdfError> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` is page-aligned, `ptr..ptr+len` is mapped, and
        // destructive advices such as `MADV_DONTNEED` do not race with live Rust references.
        let ret = unsafe {
            syscall3(
                SYS_MADVISE,
                ptr.as_ptr() as usize,
                len,
                advice as isize as usize,
            )
        };
        check_syscall(ret, "madvise").map(|_| ())
    }

    /// Returns the Linux thread ID (`TID`) of the calling thread.
    #[inline]
    pub fn gettid() -> i32 {
        // SAFETY: `SYS_GETTID` takes no arguments, accesses no user memory, and never fails.
        unsafe { syscall0(SYS_GETTID) as i32 }
    }

    /// Pins the calling thread to a single logical CPU core (`0..1024`).
    pub fn pin_current_thread_to_core(core_id: usize) -> Result<(), PdfError> {
        if core_id >= 1024 {
            return Err(PdfError::InvalidCoreId);
        }
        let mut mask = [0u64; 16];
        mask[core_id / 64] |= 1u64 << (core_id % 64);
        // SAFETY: `pid = 0` refers to the calling thread, and `mask` is a valid 128-byte
        // `cpu_set_t` bitmask readable for `size_of::<[u64; 16]>()` bytes.
        let ret = unsafe {
            syscall3(
                SYS_SCHED_SETAFFINITY,
                0,
                core::mem::size_of::<[u64; 16]>(),
                mask.as_ptr() as usize,
            )
        };
        check_syscall(ret, "sched_setaffinity").map(|_| ())
    }

    /// Connects a `SOCK_STREAM` Unix domain socket to a filesystem or `\0`-prefixed abstract path.
    ///
    /// Always closes the created socket descriptor if `connect` fails.
    pub fn connect_unix_socket(path: &[u8], nonblock: bool) -> Result<i32, PdfError> {
        if path.is_empty() {
            return Err(PdfError::InvalidPath);
        }

        let addrlen = if path[0] == 0 {
            if path.len() > 108 {
                return Err(PdfError::InvalidPath);
            }
            2 + path.len()
        } else {
            if path.len() > 107 || path.contains(&0) {
                return Err(PdfError::InvalidPath);
            }
            2 + path.len() + 1
        };

        let mut addr = SockAddrUn {
            sun_family: AF_UNIX as u16,
            sun_path: [0u8; 108],
        };
        addr.sun_path[..path.len()].copy_from_slice(path);

        let sock_type = SOCK_STREAM | SOCK_CLOEXEC | if nonblock { SOCK_NONBLOCK } else { 0 };
        // SAFETY: `SYS_SOCKET` with valid `AF_UNIX`, `SOCK_STREAM` flags, and protocol `0`
        // touches no user memory and returns a new fd or negative errno.
        let ret = unsafe { syscall3(SYS_SOCKET, AF_UNIX as usize, sock_type as usize, 0) };
        let fd = check_syscall(ret, "socket")? as i32;

        loop {
            // SAFETY: `fd` is a valid open `AF_UNIX` socket owned by this function, and `&addr`
            // points to `addrlen <= size_of::<SockAddrUn>()` initialized bytes.
            let ret = unsafe {
                syscall3(
                    SYS_CONNECT,
                    fd as isize as usize,
                    (&addr as *const SockAddrUn) as usize,
                    addrlen,
                )
            };
            match check_syscall(ret, "connect") {
                Ok(_) => return Ok(fd),
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(err) => {
                    // SAFETY: `fd` was opened above and `connect` failed, so we retain sole ownership.
                    let _ = unsafe { close_fd(fd) };
                    return Err(err);
                }
            }
        }
    }

    /// Creates a connected pair of `SOCK_STREAM` Unix domain sockets with `SOCK_CLOEXEC`.
    pub fn unix_socketpair(nonblock: bool) -> Result<(i32, i32), PdfError> {
        let mut sv = [0i32; 2];
        let sock_type = SOCK_STREAM | SOCK_CLOEXEC | if nonblock { SOCK_NONBLOCK } else { 0 };
        // SAFETY: `sv` is a writable `[i32; 2]` buffer; `SYS_SOCKETPAIR` writes two new fds on
        // success.
        let ret = unsafe {
            syscall4(
                SYS_SOCKETPAIR,
                AF_UNIX as usize,
                sock_type as usize,
                0,
                sv.as_mut_ptr() as usize,
            )
        };
        check_syscall(ret, "socketpair")?;
        Ok((sv[0], sv[1]))
    }

    /// Sends `data` over a Unix socket via `sendmsg(2)` (`MSG_NOSIGNAL`), optionally passing `pass_fd`
    /// via `SCM_RIGHTS`.
    ///
    /// # Safety
    /// `fd` must be a valid open socket file descriptor, and if `pass_fd` is `Some(pfd)`, `pfd`
    /// must be a valid open file descriptor.
    pub unsafe fn send_bytes_with_fd(
        fd: i32,
        data: &[u8],
        pass_fd: Option<i32>,
    ) -> Result<usize, PdfError> {
        // Kernel reads `iov_base..iov_base + iov_len` without mutating it in `sendmsg`.
        let mut iov = IoVec {
            iov_base: data.as_ptr() as *mut u8,
            iov_len: data.len(),
        };
        let mut cmsg = CmsgFdBuf {
            cmsg_len: 20,
            cmsg_level: SOL_SOCKET,
            cmsg_type: SCM_RIGHTS,
            fd: pass_fd.unwrap_or(-1),
            _pad: 0,
        };
        let (msg_control, msg_controllen) = if pass_fd.is_some() {
            (
                (&mut cmsg as *mut CmsgFdBuf) as *mut u8,
                core::mem::size_of::<CmsgFdBuf>(),
            )
        } else {
            (core::ptr::null_mut(), 0)
        };
        let mut msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut iov,
            msg_iovlen: 1,
            msg_control,
            msg_controllen,
            msg_flags: 0,
            _pad1: 0,
        };

        loop {
            // SAFETY: Caller guarantees `fd` (and `pass_fd` when `Some`) are valid open fds.
            // `msg`, `iov`, and `cmsg` remain alive and valid for the duration of `SYS_SENDMSG`.
            let ret = unsafe {
                syscall3(
                    SYS_SENDMSG,
                    fd as isize as usize,
                    (&mut msg as *mut MsgHdr) as usize,
                    MSG_NOSIGNAL as usize,
                )
            };
            match check_syscall(ret, "sendmsg") {
                Ok(n) => return Ok(n),
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(err) => return Err(err),
            }
        }
    }

    /// Reads bytes from `fd` via `read(2)`, retrying on `EINTR`.
    ///
    /// Returns `Ok(None)` on `EAGAIN`, `Ok(Some(0))` on EOF, or `Ok(Some(n))` on bytes read.
    ///
    /// # Safety
    /// `fd` must be a valid open readable file descriptor.
    pub unsafe fn recv_bytes(fd: i32, buf: &mut [u8]) -> Result<Option<usize>, PdfError> {
        loop {
            // SAFETY: Caller guarantees `fd` is a valid readable fd, and `buf` is uniquely borrowed
            // writable memory of `buf.len()` bytes.
            let ret = unsafe {
                syscall3(
                    SYS_READ,
                    fd as isize as usize,
                    buf.as_mut_ptr() as usize,
                    buf.len(),
                )
            };
            match check_syscall(ret, "read") {
                Ok(n) => return Ok(Some(n)),
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(PdfError::SyscallFailed { errno: EAGAIN, .. }) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    }

    /// Receives bytes and an optional `SCM_RIGHTS` file descriptor from a Unix socket via `recvmsg(2)`
    /// with `MSG_CMSG_CLOEXEC`.
    ///
    /// Returns `Ok(None)` on `EAGAIN`, or `Ok(Some((n, opt_fd)))` on success.
    ///
    /// # Safety
    /// `fd` must be a valid open Unix socket file descriptor.
    pub unsafe fn recv_bytes_with_fd(
        fd: i32,
        buf: &mut [u8],
    ) -> Result<Option<(usize, Option<i32>)>, PdfError> {
        let mut iov = IoVec {
            iov_base: buf.as_mut_ptr(),
            iov_len: buf.len(),
        };
        let mut cmsg = CmsgFdBuf::default();
        let mut msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut iov,
            msg_iovlen: 1,
            msg_control: (&mut cmsg as *mut CmsgFdBuf) as *mut u8,
            msg_controllen: core::mem::size_of::<CmsgFdBuf>(),
            msg_flags: 0,
            _pad1: 0,
        };

        loop {
            msg.msg_controllen = core::mem::size_of::<CmsgFdBuf>();
            msg.msg_flags = 0;
            // SAFETY: Caller guarantees `fd` is a valid open Unix socket. `msg`, `iov` (pointing
            // into uniquely borrowed `buf`), and `cmsg` are valid writable buffers for `SYS_RECVMSG`.
            let ret = unsafe {
                syscall3(
                    SYS_RECVMSG,
                    fd as isize as usize,
                    (&mut msg as *mut MsgHdr) as usize,
                    MSG_CMSG_CLOEXEC as usize,
                )
            };
            match check_syscall(ret, "recvmsg") {
                Ok(n) => {
                    let passed_fd = if msg.msg_controllen >= 20
                        && cmsg.cmsg_level == SOL_SOCKET
                        && cmsg.cmsg_type == SCM_RIGHTS
                        && cmsg.cmsg_len >= 20
                    {
                        if cmsg.cmsg_len >= 24 && msg.msg_controllen >= 24 {
                            // SAFETY: Linux x86-64 `scm_detach_fds` can place a second received fd in
                            // the trailing 4 bytes (`cmsg._pad`) of the 24-byte `CmsgFdBuf`; close it
                            // here so `recv_bytes_with_fd` never leaks descriptors.
                            let _ = unsafe { close_fd(cmsg._pad as i32) };
                        }
                        Some(cmsg.fd)
                    } else {
                        None
                    };
                    return Ok(Some((n, passed_fd)));
                }
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(PdfError::SyscallFailed { errno: EAGAIN, .. }) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    }

    /// Writes the entirety of `data` to `fd` via `write(2)`, retrying on `EINTR` and short writes.
    ///
    /// # Safety
    /// `fd` must be a valid open writable file descriptor.
    pub unsafe fn write_all_fd(fd: i32, mut data: &[u8]) -> Result<(), PdfError> {
        while !data.is_empty() {
            // SAFETY: Caller guarantees `fd` is a valid writable fd, and `data` is readable for
            // `data.len()` bytes.
            let ret = unsafe {
                syscall3(
                    SYS_WRITE,
                    fd as isize as usize,
                    data.as_ptr() as usize,
                    data.len(),
                )
            };
            match check_syscall(ret, "write") {
                Ok(0) => {
                    return Err(PdfError::SyscallFailed {
                        syscall: "write",
                        errno: 0,
                    });
                }
                Ok(n) => data = &data[n..],
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Polls a single file descriptor via `poll(2)`, retrying on `EINTR`.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor (or negative per `poll(2)`).
    pub unsafe fn poll_fd(fd: i32, events: i16, timeout_ms: i32) -> Result<i16, PdfError> {
        let mut pfd = PollFd {
            fd,
            events,
            revents: 0,
        };
        loop {
            // SAFETY: Caller guarantees `fd` is valid; `&mut pfd` is a valid 1-element `PollFd` slice.
            let ret = unsafe {
                syscall3(
                    SYS_POLL,
                    (&mut pfd as *mut PollFd) as usize,
                    1,
                    timeout_ms as isize as usize,
                )
            };
            match check_syscall(ret, "poll") {
                Ok(_) => return Ok(pfd.revents),
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn ftruncate_fd(fd: i32, size: usize) -> Result<(), PdfError> {
        if size > i64::MAX as usize {
            return Err(PdfError::InvalidCapacity);
        }
        loop {
            // SAFETY: Caller module ensures `fd` is a valid resizable memfd and `size <= i64::MAX`.
            let ret = unsafe { syscall2(SYS_FTRUNCATE, fd as isize as usize, size) };
            match check_syscall(ret, "ftruncate") {
                Ok(_) => return Ok(()),
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(err) => return Err(err),
            }
        }
    }

    unsafe fn mmap_shared_rw(fd: i32, size: usize) -> Result<NonNull<u8>, PdfError> {
        // SAFETY: Caller guarantees `fd` is a valid readable/writable memfd of at least `size` bytes.
        // `addr = 0` lets the kernel choose a fresh non-overlapping mapping.
        let ret = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                size,
                (PROT_READ | PROT_WRITE) as usize,
                MAP_SHARED as usize,
                fd as isize as usize,
                0,
            )
        };
        let addr = check_syscall(ret, "mmap")?;
        NonNull::new(addr as *mut u8).ok_or(PdfError::SyscallFailed {
            syscall: "mmap",
            errno: 0,
        })
    }

    /// Creates a `memfd_create` shared memory file (`MFD_CLOEXEC`), sizes it via `ftruncate`, and
    /// maps it `PROT_READ | PROT_WRITE | MAP_SHARED`.
    ///
    /// Always closes the created `fd` if `ftruncate` or `mmap` fails.
    pub fn create_shm_memfd(size: usize) -> Result<(i32, NonNull<u8>), PdfError> {
        if size == 0 || size > i64::MAX as usize {
            return Err(PdfError::InvalidCapacity);
        }
        // SAFETY: `c"zpdf-shm"` is a static NUL-terminated C string and `MFD_CLOEXEC` is valid.
        let ret = unsafe {
            syscall2(
                SYS_MEMFD_CREATE,
                c"zpdf-shm".as_ptr() as usize,
                MFD_CLOEXEC as usize,
            )
        };
        let fd = check_syscall(ret, "memfd_create")? as i32;

        if let Err(err) = ftruncate_fd(fd, size) {
            // SAFETY: `fd` was created above and has no other owners.
            let _ = unsafe { close_fd(fd) };
            return Err(err);
        }

        // SAFETY: `fd` was created above and truncated to `size` bytes.
        match unsafe { mmap_shared_rw(fd, size) } {
            Ok(ptr) => Ok((fd, ptr)),
            Err(err) => {
                // SAFETY: `fd` was created above and `mmap` failed, so we retain sole ownership.
                let _ = unsafe { close_fd(fd) };
                Err(err)
            }
        }
    }

    /// Resizes an existing `memfd_create` shared memory object, maps the new `MAP_SHARED` region,
    /// and unmaps `old_ptr..old_ptr + old_size` only after the new mapping succeeds.
    ///
    /// # Safety
    /// `fd` must be a valid open memfd descriptor, and `old_ptr..old_ptr + old_size` must be an
    /// active mapping owned exclusively by the caller with no live references.
    pub unsafe fn resize_shm_memfd(
        fd: i32,
        old_ptr: NonNull<u8>,
        old_size: usize,
        new_size: usize,
    ) -> Result<NonNull<u8>, PdfError> {
        if new_size == 0 || new_size > i64::MAX as usize {
            return Err(PdfError::InvalidCapacity);
        }
        ftruncate_fd(fd, new_size)?;
        // SAFETY: Caller guarantees `fd` is a valid memfd, now truncated to `new_size` bytes.
        let new_ptr = unsafe { mmap_shared_rw(fd, new_size) }?;
        // SAFETY: `new_ptr` succeeded; caller guarantees `old_ptr..old_ptr + old_size` is owned
        // with no live references.
        let _ = unsafe { munmap_region(old_ptr, old_size) };
        Ok(new_ptr)
    }

    /// Reads `/proc/self/statm` without heap allocations and returns the current resident set size
    /// in kilobytes (`KiB`), or `None` if unavailable or malformed.
    pub fn current_rss_kb() -> Option<u64> {
        // SAFETY: `c"/proc/self/statm"` is a static NUL-terminated C string.
        let fd = unsafe { openat_readonly(c"/proc/self/statm".as_ptr().cast::<u8>()) }.ok()?;
        let mut buf = [0u8; 128];
        let mut n = 0usize;
        loop {
            // SAFETY: `fd` is open read-only and `buf` is a local 128-byte writable buffer.
            let ret = unsafe {
                syscall3(
                    SYS_READ,
                    fd as isize as usize,
                    buf.as_mut_ptr() as usize,
                    buf.len(),
                )
            };
            match check_syscall(ret, "read") {
                Ok(read_len) => {
                    n = read_len;
                    break;
                }
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => continue,
                Err(_) => break,
            }
        }
        // SAFETY: `fd` was opened above and is owned exclusively by this function.
        let _ = unsafe { close_fd(fd) };

        if n == 0 {
            return None;
        }

        let bytes = &buf[..n];
        let mut idx = 0usize;
        // Skip leading whitespace.
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        // Skip 1st field (total program size in pages).
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        // Skip whitespace before 2nd field.
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        // Parse 2nd field (resident set size in pages).
        let mut pages = 0u64;
        let mut saw_digit = false;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            let b = bytes[idx];
            if !b.is_ascii_digit() {
                return None;
            }
            saw_digit = true;
            pages = pages.checked_mul(10)?.checked_add((b - b'0') as u64)?;
            idx += 1;
        }
        if !saw_digit {
            return None;
        }
        pages.checked_mul((PAGE_SIZE / 1024) as u64)
    }

    /// Sleeps for at least `ms` milliseconds via `nanosleep(2)`, retrying on `EINTR`.
    pub fn sleep_ms(ms: u32) {
        let mut req = KernelTimespec {
            tv_sec: i64::from(ms / 1000),
            tv_nsec: i64::from(ms % 1000) * 1_000_000,
        };
        let mut rem = KernelTimespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        loop {
            // SAFETY: `req` and `rem` are valid stack-allocated `KernelTimespec` structs;
            // `SYS_NANOSLEEP` reads `req` and writes remaining time into `rem` on `EINTR`.
            let ret = unsafe {
                syscall2(
                    SYS_NANOSLEEP,
                    (&req as *const KernelTimespec) as usize,
                    (&mut rem as *mut KernelTimespec) as usize,
                )
            };
            match check_syscall(ret, "nanosleep") {
                Err(PdfError::SyscallFailed { errno: EINTR, .. }) => {
                    req = rem;
                }
                _ => break,
            }
        }
    }
} // mod platform

#[cfg(target_os = "macos")]
mod platform {
    use super::*;

    // Verified macOS / XNU constants (`<fcntl.h>`, `<sys/mman.h>`, `<sys/errno.h>`, `<sys/stat.h>`).
    pub const O_RDONLY: i32 = 0;
    pub const O_CLOEXEC: i32 = 0x0100_0000;

    pub const PROT_READ: i32 = 0x1;
    pub const PROT_WRITE: i32 = 0x2;
    pub const MAP_SHARED: i32 = 0x1;
    pub const MAP_PRIVATE: i32 = 0x2;
    pub const MAP_ANONYMOUS: i32 = 0x1000;

    pub const EINTR: i32 = 4;
    pub const EAGAIN: i32 = 35;

    pub const MADV_NORMAL: i32 = 0;
    pub const MADV_RANDOM: i32 = 1;
    pub const MADV_SEQUENTIAL: i32 = 2;
    pub const MADV_WILLNEED: i32 = 3;
    pub const MADV_DONTNEED: i32 = 4;
    /// Unsupported on Darwin; `madvise_region` treats negative advices as no-ops.
    pub const MADV_HUGEPAGE: i32 = -1;

    pub const S_IFMT: u32 = 0o170000;
    pub const S_IFREG: u32 = 0o100000;

    #[cfg(target_arch = "aarch64")]
    pub const PAGE_SIZE: usize = 16_384;
    #[cfg(target_arch = "x86_64")]
    pub const PAGE_SIZE: usize = 4096;

    const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    const MACH_TASK_BASIC_INFO: u32 = 20;

    /// Minimal cross-platform metadata view matching Linux `KernelStat` fields used by `mmap`.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct KernelStat {
        pub st_mode: u32,
        pub st_size: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DarwinTimespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    /// Exact 64-bit Darwin `struct stat` (with 64-bit inodes, 144 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct DarwinStat {
        st_dev: i32,
        st_mode: u16,
        st_nlink: u16,
        st_ino: u64,
        st_uid: u32,
        st_gid: u32,
        st_rdev: i32,
        _pad0: i32,
        st_atimespec: DarwinTimespec,
        st_mtimespec: DarwinTimespec,
        st_ctimespec: DarwinTimespec,
        st_birthtimespec: DarwinTimespec,
        st_size: i64,
        st_blocks: i64,
        st_blksize: i32,
        st_flags: u32,
        st_gen: u32,
        st_lspare: i32,
        st_qspare: [i64; 2],
    }

    const _: () = assert!(core::mem::size_of::<DarwinStat>() == 144);
    const _: () = assert!(core::mem::offset_of!(DarwinStat, st_mode) == 4);
    const _: () = assert!(core::mem::offset_of!(DarwinStat, st_size) == 96);

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct TimeValueT {
        seconds: i32,
        microseconds: i32,
    }

    /// Exact 64-bit Darwin `mach_task_basic_info` layout (48 bytes, `count = 12`).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: TimeValueT,
        system_time: TimeValueT,
        policy: i32,
        suspend_count: i32,
    }

    const _: () = assert!(core::mem::size_of::<MachTaskBasicInfo>() == 48);

    #[link(name = "System")]
    unsafe extern "C" {
        fn __error() -> *mut i32;
        fn open(path: *const core::ffi::c_char, oflag: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
        fn fstat(fd: i32, buf: *mut DarwinStat) -> i32;
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        fn nanosleep(rqtp: *const DarwinTimespec, rmtp: *mut DarwinTimespec) -> i32;
        fn pthread_threadid_np(thread: usize, thread_id: *mut u64) -> i32;
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    #[inline]
    fn last_errno() -> i32 {
        // SAFETY: `__error()` returns the calling thread's valid `errno` storage pointer on Darwin.
        unsafe { *__error() }
    }

    /// Opens `path_nul` read-only with `O_CLOEXEC`.
    ///
    /// # Safety
    /// `path_nul` must be non-null and point to a valid NUL-terminated C byte string readable
    /// for the duration of the call.
    pub unsafe fn openat_readonly(path_nul: *const u8) -> Result<i32, PdfError> {
        // SAFETY: Caller guarantees `path_nul` points to a valid NUL-terminated string.
        let fd = unsafe {
            open(
                path_nul.cast::<core::ffi::c_char>(),
                O_RDONLY | O_CLOEXEC,
                0i32,
            )
        };
        if fd < 0 {
            Err(PdfError::SyscallFailed {
                syscall: "open",
                errno: last_errno(),
            })
        } else {
            Ok(fd)
        }
    }

    /// Closes a file descriptor.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor owned exclusively by the caller.
    pub unsafe fn close_fd(fd: i32) -> Result<(), PdfError> {
        // SAFETY: Caller guarantees `fd` is a valid open file descriptor.
        let rc = unsafe { close(fd) };
        if rc < 0 {
            Err(PdfError::SyscallFailed {
                syscall: "close",
                errno: last_errno(),
            })
        } else {
            Ok(())
        }
    }

    /// Queries file metadata via `fstat(2)`.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor.
    pub unsafe fn fstat_fd(fd: i32) -> Result<KernelStat, PdfError> {
        let mut st = DarwinStat::default();
        // SAFETY: Caller guarantees `fd` is valid; `&mut st` is a writable 144-byte `DarwinStat`.
        let rc = unsafe { fstat(fd, &mut st) };
        if rc < 0 {
            Err(PdfError::SyscallFailed {
                syscall: "fstat",
                errno: last_errno(),
            })
        } else {
            Ok(KernelStat {
                st_mode: u32::from(st.st_mode),
                st_size: st.st_size,
            })
        }
    }

    /// Creates a private read-only file mapping (`PROT_READ | MAP_PRIVATE`) at offset 0.
    ///
    /// # Safety
    /// `fd` must be a valid readable file descriptor backing a mappable regular file of at
    /// least `len` bytes.
    pub unsafe fn mmap_file_ro(len: usize, fd: i32) -> Result<NonNull<u8>, PdfError> {
        if len == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        // SAFETY: Null address lets XNU pick a fresh mapping; caller guarantees `fd` is valid.
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
        if ptr == MAP_FAILED {
            return Err(PdfError::SyscallFailed {
                syscall: "mmap",
                errno: last_errno(),
            });
        }
        NonNull::new(ptr.cast::<u8>()).ok_or(PdfError::SyscallFailed {
            syscall: "mmap",
            errno: 0,
        })
    }

    /// Creates a private read-write anonymous mapping (`PROT_READ | PROT_WRITE | MAP_PRIVATE | MAP_ANONYMOUS`).
    pub fn mmap_anon_rw(len: usize) -> Result<NonNull<u8>, PdfError> {
        if len == 0 {
            return Err(PdfError::InvalidCapacity);
        }
        // SAFETY: `MAP_ANONYMOUS | MAP_PRIVATE` with null addr and `fd = -1` allocates fresh
        // zero-filled virtual memory from XNU.
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(PdfError::SyscallFailed {
                syscall: "mmap",
                errno: last_errno(),
            });
        }
        NonNull::new(ptr.cast::<u8>()).ok_or(PdfError::SyscallFailed {
            syscall: "mmap",
            errno: 0,
        })
    }

    /// Unmaps a virtual memory region previously returned by `mmap`.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be a valid mapped region owned by the caller with no live borrows.
    pub unsafe fn munmap_region(ptr: NonNull<u8>, len: usize) -> Result<(), PdfError> {
        if len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr..ptr+len` is an owned mapping with no live borrows.
        let rc = unsafe { munmap(ptr.as_ptr().cast::<core::ffi::c_void>(), len) };
        if rc < 0 {
            Err(PdfError::SyscallFailed {
                syscall: "munmap",
                errno: last_errno(),
            })
        } else {
            Ok(())
        }
    }

    /// Issues a paging hint via `madvise(2)`. Negative advices (unsupported hints) are no-ops.
    ///
    /// # Safety
    /// `ptr` must be page-aligned and `ptr..ptr+len` must lie inside a mapped region.
    pub unsafe fn madvise_region(
        ptr: NonNull<u8>,
        len: usize,
        advice: i32,
    ) -> Result<(), PdfError> {
        if len == 0 || advice < 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` is page-aligned and mapped for `len` bytes.
        let rc = unsafe { madvise(ptr.as_ptr().cast::<core::ffi::c_void>(), len, advice) };
        if rc < 0 {
            Err(PdfError::SyscallFailed {
                syscall: "madvise",
                errno: last_errno(),
            })
        } else {
            Ok(())
        }
    }

    /// Returns a positive per-thread identifier using `pthread_threadid_np`.
    #[inline]
    pub fn gettid() -> i32 {
        let mut tid = 0u64;
        // SAFETY: Passing `0` queries the calling thread and writes into valid stack `&mut tid`.
        unsafe {
            let _ = pthread_threadid_np(0, &mut tid);
        }
        ((tid & 0x7FFF_FFFF) as i32).max(1)
    }

    /// Promotes the calling thread to `QOS_CLASS_USER_INTERACTIVE` so Apple Silicon schedules it
    /// on performance (P) cores. Validates `core_id < 1024` for parity with Linux.
    pub fn pin_current_thread_to_core(core_id: usize) -> Result<(), PdfError> {
        if core_id >= 1024 {
            return Err(PdfError::InvalidCoreId);
        }
        // SAFETY: Valid QoS class constant and relative priority `0` affect only the calling thread.
        let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
        if rc != 0 {
            Err(PdfError::SyscallFailed {
                syscall: "pthread_set_qos_class_self_np",
                errno: rc,
            })
        } else {
            Ok(())
        }
    }

    /// Writes the entirety of `data` to `fd`, retrying on `EINTR` and short writes.
    ///
    /// # Safety
    /// `fd` must be a valid open writable file descriptor.
    pub unsafe fn write_all_fd(fd: i32, mut data: &[u8]) -> Result<(), PdfError> {
        while !data.is_empty() {
            // SAFETY: Caller guarantees `fd` is writable; `data` is readable for `data.len()`.
            let n = unsafe { write(fd, data.as_ptr().cast::<core::ffi::c_void>(), data.len()) };
            if n < 0 {
                let errno = last_errno();
                if errno == EINTR {
                    continue;
                }
                return Err(PdfError::SyscallFailed {
                    syscall: "write",
                    errno,
                });
            }
            if n == 0 {
                return Err(PdfError::SyscallFailed {
                    syscall: "write",
                    errno: 0,
                });
            }
            data = &data[n as usize..];
        }
        Ok(())
    }

    /// Queries current resident set size in KiB via Mach `task_info(MACH_TASK_BASIC_INFO)`.
    pub fn current_rss_kb() -> Option<u64> {
        let mut info = MachTaskBasicInfo::default();
        let mut count =
            (core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<u32>()) as u32;
        // SAFETY: `mach_task_self_` identifies the current process, `&mut info` is a writable
        // 48-byte buffer matching `MACH_TASK_BASIC_INFO`, and `count` equals 12 `natural_t` words.
        let kr = unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, &mut info, &mut count) };
        if kr == 0 {
            Some(info.resident_size / 1024)
        } else {
            None
        }
    }

    /// Sleeps for at least `ms` milliseconds via `nanosleep(2)`, retrying on `EINTR`.
    pub fn sleep_ms(ms: u32) {
        let mut req = DarwinTimespec {
            tv_sec: i64::from(ms / 1000),
            tv_nsec: i64::from(ms % 1000) * 1_000_000,
        };
        let mut rem = DarwinTimespec::default();
        loop {
            // SAFETY: `req` and `rem` are valid stack-allocated `DarwinTimespec` structs.
            let rc = unsafe { nanosleep(&req, &mut rem) };
            if rc < 0 && last_errno() == EINTR {
                req = rem;
            } else {
                break;
            }
        }
    }

    #[cfg(test)]
    mod macos_tests {
        use super::*;

        #[test]
        fn darwin_struct_layouts() {
            assert_eq!(core::mem::size_of::<DarwinStat>(), 144);
            assert_eq!(core::mem::offset_of!(DarwinStat, st_mode), 4);
            assert_eq!(core::mem::offset_of!(DarwinStat, st_size), 96);
            assert_eq!(core::mem::size_of::<MachTaskBasicInfo>(), 48);
        }
    }
}

pub use platform::*;

/// Reads the serialized start timestamp counter (`LFENCE` followed by `RDTSC`).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn rdtsc_start() -> u64 {
    // SAFETY: `_mm_lfence` (baseline SSE2 on x86-64) and `_rdtsc` serialize prior instructions
    // and read the hardware timestamp counter without touching memory.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
}

/// Reads the serialized end timestamp counter (`RDTSCP` followed by `LFENCE`).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn rdtsc_end() -> u64 {
    let mut aux: u32 = 0;
    // SAFETY: `__rdtscp` and `_mm_lfence` are supported on x86-64, and `&mut aux` points to a
    // valid mutable `u32`.
    unsafe {
        let tsc = core::arch::x86_64::__rdtscp(&mut aux);
        core::arch::x86_64::_mm_lfence();
        tsc
    }
}

/// Reads the serialized start virtual counter (`ISB` followed by `MRS CNTVCT_EL0`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn rdtsc_start() -> u64 {
    let cnt: u64;
    // SAFETY: `cntvct_el0` is readable from EL0 on ARMv8-A / Apple Silicon; `isb` serializes
    // instruction execution before sampling the counter.
    unsafe {
        asm!(
            "isb",
            "mrs {cnt}, cntvct_el0",
            cnt = out(reg) cnt,
            options(nostack, preserves_flags),
        );
    }
    cnt
}

/// Reads the serialized end virtual counter (`ISB`, `MRS CNTVCT_EL0`, `ISB`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn rdtsc_end() -> u64 {
    let cnt: u64;
    // SAFETY: `cntvct_el0` is readable from EL0 on ARMv8-A / Apple Silicon; surrounding `isb`
    // barriers prevent reordering around the counter read.
    unsafe {
        asm!(
            "isb",
            "mrs {cnt}, cntvct_el0",
            "isb",
            cnt = out(reg) cnt,
            options(nostack, preserves_flags),
        );
    }
    cnt
}

unsafe extern "C" {
    fn pthread_create(
        thread: *mut usize,
        attr: *const core::ffi::c_void,
        start_routine: unsafe extern "C" fn(*mut core::ffi::c_void) -> *mut core::ffi::c_void,
        arg: *mut core::ffi::c_void,
    ) -> i32;
    fn pthread_join(thread: usize, retval: *mut *mut core::ffi::c_void) -> i32;
}

/// Minimal zero-`std::thread` POSIX thread wrapper using glibc's `pthread_create`/`pthread_join`.
pub struct RawThread {
    tid: usize,
    joined: bool,
}

// SAFETY: `RawThread` exclusively owns the joinable pthread handle and only joins it via
// `pthread_join`, which is safe to invoke from another thread.
unsafe impl Send for RawThread {}

impl RawThread {
    /// Spawns a new joinable OS thread running `f`.
    pub fn spawn<F: FnOnce() + Send + 'static>(f: F) -> Result<Self, PdfError> {
        unsafe extern "C" fn trampoline<F: FnOnce() + Send + 'static>(
            arg: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void {
            // SAFETY: `arg` was allocated by `Box::into_raw(Box::new(f))` in `RawThread::spawn`
            // and transferred uniquely to this thread when `pthread_create` succeeded.
            let b = unsafe { Box::from_raw(arg.cast::<F>()) };
            (*b)();
            core::ptr::null_mut()
        }

        let raw = Box::into_raw(Box::new(f)).cast::<core::ffi::c_void>();
        let mut tid: usize = 0;
        // SAFETY: `&mut tid` is a writable 8-byte `pthread_t` (`unsigned long` on Linux x86-64
        // glibc), `attr` is null for default joinable attributes, and `raw` transfers ownership
        // of `Box<F>` to `trampoline::<F>` iff `pthread_create` returns `0`.
        let rc = unsafe { pthread_create(&mut tid, core::ptr::null(), trampoline::<F>, raw) };
        if rc != 0 {
            // SAFETY: `pthread_create` failed, so `trampoline` was not started and `raw` is still
            // uniquely owned here.
            let _ = unsafe { Box::from_raw(raw.cast::<F>()) };
            return Err(PdfError::SyscallFailed {
                syscall: "pthread_create",
                errno: rc,
            });
        }
        Ok(Self { tid, joined: false })
    }

    /// Waits for the thread to terminate and reclaims its resources.
    pub fn join(mut self) {
        self.join_inner();
    }

    fn join_inner(&mut self) {
        if !self.joined {
            self.joined = true;
            // SAFETY: `self.tid` is a valid joinable `pthread_t` from `pthread_create` and
            // `self.joined` ensures `pthread_join` is called at most once.
            let _ = unsafe { pthread_join(self.tid, core::ptr::null_mut()) };
        }
    }
}

impl Drop for RawThread {
    fn drop(&mut self) {
        self.join_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn kernel_stat_layout() {
        assert_eq!(core::mem::size_of::<KernelStat>(), 144);
        assert_eq!(core::mem::offset_of!(KernelStat, st_mode), 24);
        assert_eq!(core::mem::offset_of!(KernelStat, st_size), 48);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ipc_abi_struct_layouts() {
        assert_eq!(core::mem::size_of::<IoVec>(), 16);
        assert_eq!(core::mem::size_of::<MsgHdr>(), 56);
        assert_eq!(core::mem::offset_of!(MsgHdr, msg_iov), 16);
        assert_eq!(core::mem::offset_of!(MsgHdr, msg_control), 32);
        assert_eq!(core::mem::offset_of!(MsgHdr, msg_flags), 48);
        assert_eq!(core::mem::size_of::<CmsgFdBuf>(), 24);
        assert_eq!(core::mem::size_of::<PollFd>(), 8);
        assert_eq!(core::mem::size_of::<SockAddrUn>(), 110);
    }

    #[test]
    fn gettid_is_positive() {
        assert!(gettid() > 0);
    }

    #[test]
    fn current_rss_kb_is_positive() {
        let rss = current_rss_kb().expect("statm readable");
        assert!(rss > 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn create_and_resize_shm_memfd() {
        let (fd, ptr) = create_shm_memfd(PAGE_SIZE).expect("create_shm_memfd");
        let pattern = b"zpdf-memfd-pattern";
        // SAFETY: `ptr` points to a newly mapped `PAGE_SIZE`-byte RW region.
        unsafe {
            core::ptr::copy_nonoverlapping(pattern.as_ptr(), ptr.as_ptr(), pattern.len());
        }

        // SAFETY: `fd` is open and `ptr..ptr+PAGE_SIZE` has no live Rust references.
        let new_ptr =
            unsafe { resize_shm_memfd(fd, ptr, PAGE_SIZE, PAGE_SIZE * 2) }.expect("resize");
        // SAFETY: `new_ptr` maps the resized `PAGE_SIZE * 2` region backing the same memfd.
        let slice = unsafe { core::slice::from_raw_parts(new_ptr.as_ptr(), pattern.len()) };
        assert_eq!(slice, pattern);

        // SAFETY: `new_ptr` and `fd` are owned by this test and no references remain.
        unsafe {
            munmap_region(new_ptr, PAGE_SIZE * 2).expect("munmap");
            close_fd(fd).expect("close");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unix_socketpair_scm_rights_roundtrip() {
        let (tx, rx) = unix_socketpair(false).expect("unix_socketpair");
        let (memfd, ptr) = create_shm_memfd(PAGE_SIZE).expect("create_shm_memfd");
        let payload = b"zpdf-ipc";
        // SAFETY: `ptr` points to a writable `PAGE_SIZE`-byte mapping.
        unsafe {
            core::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.as_ptr(), payload.len());
            munmap_region(ptr, PAGE_SIZE).expect("munmap sender view");
        }

        // SAFETY: `tx` and `memfd` are valid open descriptors.
        let sent =
            unsafe { send_bytes_with_fd(tx, b"ok", Some(memfd)) }.expect("send_bytes_with_fd");
        assert_eq!(sent, 2);

        let mut recv_buf = [0u8; 8];
        // SAFETY: `rx` is a valid open Unix stream socket.
        let (recvd, opt_fd) = unsafe { recv_bytes_with_fd(rx, &mut recv_buf) }
            .expect("recv_bytes_with_fd")
            .expect("expected message");
        assert_eq!(recvd, 2);
        assert_eq!(&recv_buf[..recvd], b"ok");
        let passed_fd = opt_fd.expect("expected SCM_RIGHTS fd");

        // SAFETY: `passed_fd` is a valid received memfd of size `PAGE_SIZE`.
        let mapped = unsafe { mmap_file_ro(PAGE_SIZE, passed_fd) }.expect("mmap received fd");
        // SAFETY: `mapped` covers `PAGE_SIZE` readable bytes.
        let view = unsafe { core::slice::from_raw_parts(mapped.as_ptr(), payload.len()) };
        assert_eq!(view, payload);

        // SAFETY: All descriptors and mappings are owned by this test and no references remain.
        unsafe {
            munmap_region(mapped, PAGE_SIZE).expect("munmap receiver view");
            close_fd(passed_fd).expect("close passed_fd");
            close_fd(memfd).expect("close memfd");
            close_fd(tx).expect("close tx");
            close_fd(rx).expect("close rx");
        }
    }

    #[test]
    fn rdtsc_is_monotonic() {
        let start = rdtsc_start();
        core::hint::black_box(42u64);
        let end = rdtsc_end();
        assert!(end >= start);
    }

    #[test]
    fn thread_pinning() {
        assert_eq!(pin_current_thread_to_core(0), Ok(()));
        assert_eq!(
            pin_current_thread_to_core(1024),
            Err(PdfError::InvalidCoreId)
        );
    }

    #[test]
    fn raw_thread_spawn_join_and_sleep() {
        use core::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let done_join = Arc::new(AtomicBool::new(false));
        let done_join_t = Arc::clone(&done_join);
        let t1 = RawThread::spawn(move || {
            sleep_ms(1);
            done_join_t.store(true, Ordering::Release);
        })
        .expect("RawThread::spawn");
        t1.join();
        assert!(done_join.load(Ordering::Acquire));

        let done_drop = Arc::new(AtomicBool::new(false));
        let done_drop_t = Arc::clone(&done_drop);
        {
            let _t2 = RawThread::spawn(move || {
                sleep_ms(1);
                done_drop_t.store(true, Ordering::Release);
            })
            .expect("RawThread::spawn");
        }
        assert!(done_drop.load(Ordering::Acquire));
    }
}
