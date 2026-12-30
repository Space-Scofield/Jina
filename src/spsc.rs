//! Lock-free, cache-line-padded Single-Producer Single-Consumer (SPSC) ring buffer.

use core::cell::{Cell, UnsafeCell};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[repr(align(64))]
struct CachePadded<T>(T);

const _: () = assert!(core::mem::align_of::<CachePadded<AtomicUsize>>() == 64);

/// Bounded, wait-free SPSC ring buffer with cache-line-separated producer and consumer cursors.
///
/// `N` must be a power of two `>= 2` (enforced at compile time).
pub struct SpscQueue<T, const N: usize> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: `SpscQueue` owns `buffer` and transfers `T` values between at most one producer and
// one consumer; when `T: Send`, moving the queue across threads is safe.
unsafe impl<T: Send, const N: usize> Send for SpscQueue<T, N> {}

// SAFETY: `SpscQueue` exposes no uncoordinated `&self` push/pop methods. Concurrent mutations
// to `head`, `tail`, and `buffer` slots occur strictly via split single-producer /
// single-consumer handles (`channel()` or `split(&mut self)`) synchronized with Acquire/Release.
unsafe impl<T: Send, const N: usize> Sync for SpscQueue<T, N> {}

impl<T, const N: usize> SpscQueue<T, N> {
    /// Allocates a new empty `SpscQueue` of capacity `N`.
    ///
    /// Allocates the ring buffer directly on the heap to avoid large stack frames for big `N`.
    pub fn new() -> Self {
        const {
            assert!(
                N >= 2 && N.is_power_of_two(),
                "SpscQueue capacity N must be a power of two >= 2"
            );
        }
        let mut vec = Vec::with_capacity(N);
        for _ in 0..N {
            vec.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            buffer: vec.into_boxed_slice(),
        }
    }

    /// Splits exclusive access to this queue into a borrowed producer and consumer pair.
    #[inline]
    pub fn split(&mut self) -> (LocalProducer<'_, T, N>, LocalConsumer<'_, T, N>) {
        let head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        (
            LocalProducer {
                queue: self,
                cached_head: head,
                _not_sync: PhantomData,
            },
            LocalConsumer {
                queue: self,
                cached_tail: tail,
                _not_sync: PhantomData,
            },
        )
    }

    /// Returns the fixed ring-buffer capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns an approximate count of items currently in the queue.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        tail.wrapping_sub(head).min(N)
    }

    /// Returns `true` if the queue appears empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn producer_len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    fn consumer_len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Acquire);
        let head = self.head.0.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    /// # Safety
    /// Caller must be the sole concurrent producer for `self`, and `cached_head` must be
    /// initialized to a valid historical `head` value and updated only by that producer.
    #[inline]
    unsafe fn try_push_inner(&self, cached_head: &mut usize, value: T) -> Result<(), T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        if tail.wrapping_sub(*cached_head) == N {
            *cached_head = self.head.0.load(Ordering::Acquire);
            if tail.wrapping_sub(*cached_head) == N {
                return Err(value);
            }
        }
        let idx = tail & (N - 1);
        // SAFETY: `tail.wrapping_sub(head) < N`, so slot `idx` is currently unowned by the
        // consumer, and the caller is the sole producer writing to `buffer[idx]`.
        unsafe {
            self.buffer[idx].get().write(MaybeUninit::new(value));
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// # Safety
    /// Caller must be the sole concurrent consumer for `self`, and `cached_tail` must be
    /// initialized to a valid historical `tail` value and updated only by that consumer.
    #[inline]
    unsafe fn try_pop_inner(&self, cached_tail: &mut usize) -> Option<T> {
        let head = self.head.0.load(Ordering::Relaxed);
        if *cached_tail == head {
            *cached_tail = self.tail.0.load(Ordering::Acquire);
            if *cached_tail == head {
                return None;
            }
        }
        let idx = head & (N - 1);
        // SAFETY: `head != tail` (observed via Acquire load of `tail`), so the producer has
        // initialized slot `idx` before its Release store to `tail`, and the caller is the sole
        // consumer reading `buffer[idx]`.
        let value = unsafe { (*self.buffer[idx].get()).assume_init_read() };
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(value)
    }
}

impl<T, const N: usize> Default for SpscQueue<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> Drop for SpscQueue<T, N> {
    fn drop(&mut self) {
        if core::mem::needs_drop::<T>() {
            let mut head = *self.head.0.get_mut();
            let tail = *self.tail.0.get_mut();
            while head != tail {
                let idx = head & (N - 1);
                // SAFETY: Every slot in `[head, tail)` was initialized by the producer and has
                // not been popped by the consumer; `&mut self` guarantees exclusive access.
                unsafe {
                    self.buffer[idx].get_mut().assume_init_drop();
                }
                head = head.wrapping_add(1);
            }
        }
    }
}

/// Creates a heap-backed SPSC channel split into owned producer and consumer endpoints.
pub fn channel<T, const N: usize>() -> (SpscProducer<T, N>, SpscConsumer<T, N>) {
    let queue = Arc::new(SpscQueue::new());
    let producer = SpscProducer {
        queue: Arc::clone(&queue),
        cached_head: 0,
        _not_sync: PhantomData,
    };
    let consumer = SpscConsumer {
        queue,
        cached_tail: 0,
        _not_sync: PhantomData,
    };
    (producer, consumer)
}

/// Owned producer endpoint of a heap-backed [`SpscQueue`].
pub struct SpscProducer<T, const N: usize> {
    queue: Arc<SpscQueue<T, N>>,
    cached_head: usize,
    _not_sync: PhantomData<Cell<()>>,
}

/// Owned consumer endpoint of a heap-backed [`SpscQueue`].
pub struct SpscConsumer<T, const N: usize> {
    queue: Arc<SpscQueue<T, N>>,
    cached_tail: usize,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `SpscProducer` is the unique producer handle for `self.queue` and requires `T: Send`
// because pushed `T` values are sent to the consumer thread.
unsafe impl<T: Send, const N: usize> Send for SpscProducer<T, N> {}

// SAFETY: `SpscConsumer` is the unique consumer handle for `self.queue` and requires `T: Send`
// because popped `T` values were sent from the producer thread.
unsafe impl<T: Send, const N: usize> Send for SpscConsumer<T, N> {}

impl<T, const N: usize> SpscProducer<T, N> {
    /// Attempts to push `value` into the queue without blocking, returning `Err(value)` if full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        // SAFETY: `SpscProducer` is neither `Clone` nor `Sync` and is the sole producer for
        // `self.queue`; `&mut self` provides exclusive access to `self.cached_head`.
        unsafe { self.queue.try_push_inner(&mut self.cached_head, value) }
    }

    /// Returns the number of items currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.producer_len()
    }

    /// Returns `true` if the queue is currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the queue is currently full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == N
    }

    /// Returns the fixed capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns `true` if the paired [`SpscConsumer`] has been dropped.
    #[inline]
    pub fn is_disconnected(&self) -> bool {
        Arc::strong_count(&self.queue) == 1
    }
}

impl<T, const N: usize> SpscConsumer<T, N> {
    /// Attempts to pop the next item without blocking, returning `None` if empty.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        // SAFETY: `SpscConsumer` is neither `Clone` nor `Sync` and is the sole consumer for
        // `self.queue`; `&mut self` provides exclusive access to `self.cached_tail`.
        unsafe { self.queue.try_pop_inner(&mut self.cached_tail) }
    }

    /// Returns the number of items currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.consumer_len()
    }

    /// Returns `true` if the queue is currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the queue is currently full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == N
    }

    /// Returns the fixed capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns `true` if the paired [`SpscProducer`] has been dropped.
    #[inline]
    pub fn is_disconnected(&self) -> bool {
        Arc::strong_count(&self.queue) == 1
    }
}

/// Borrowed producer endpoint created by [`SpscQueue::split`].
pub struct LocalProducer<'a, T, const N: usize> {
    queue: &'a SpscQueue<T, N>,
    cached_head: usize,
    _not_sync: PhantomData<Cell<()>>,
}

/// Borrowed consumer endpoint created by [`SpscQueue::split`].
pub struct LocalConsumer<'a, T, const N: usize> {
    queue: &'a SpscQueue<T, N>,
    cached_tail: usize,
    _not_sync: PhantomData<Cell<()>>,
}

impl<'a, T, const N: usize> LocalProducer<'a, T, N> {
    /// Attempts to push `value` into the queue without blocking, returning `Err(value)` if full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        // SAFETY: `SpscQueue::split(&mut self)` creates a single `LocalProducer` for the borrow
        // lifetime, and `LocalProducer` is neither `Clone` nor `Sync`.
        unsafe { self.queue.try_push_inner(&mut self.cached_head, value) }
    }

    /// Returns the number of items currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.producer_len()
    }

    /// Returns `true` if the queue is currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the queue is currently full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == N
    }

    /// Returns the fixed capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }
}

impl<'a, T, const N: usize> LocalConsumer<'a, T, N> {
    /// Attempts to pop the next item without blocking, returning `None` if empty.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        // SAFETY: `SpscQueue::split(&mut self)` creates a single `LocalConsumer` for the borrow
        // lifetime, and `LocalConsumer` is neither `Clone` nor `Sync`.
        unsafe { self.queue.try_pop_inner(&mut self.cached_tail) }
    }

    /// Returns the number of items currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.consumer_len()
    }

    /// Returns `true` if the queue is currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the queue is currently full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == N
    }

    /// Returns the fixed capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }
}

#[cfg(test)]
mod tests {
    use core::ptr::addr_of;
    use std::thread;

    use super::*;

    #[test]
    fn head_and_tail_are_cache_line_separated() {
        let q = SpscQueue::<u64, 16>::new();
        let head_addr = addr_of!(q.head) as usize;
        let tail_addr = addr_of!(q.tail) as usize;
        assert!(tail_addr.abs_diff(head_addr) >= 64);
    }

    #[test]
    fn exact_capacity_and_wraparound() {
        let mut q = SpscQueue::<usize, 8>::new();
        let (mut prod, mut cons) = q.split();
        assert_eq!(prod.capacity(), 8);
        assert!(prod.is_empty());
        assert!(cons.is_empty());

        for i in 0..8 {
            assert_eq!(prod.try_push(i), Ok(()));
        }
        assert!(prod.is_full());
        assert_eq!(prod.try_push(999), Err(999));

        for i in 0..8 {
            assert_eq!(cons.try_pop(), Some(i));
        }
        assert!(cons.is_empty());
        assert_eq!(cons.try_pop(), None);

        // Wrap around across 1000 cycles, re-splitting partway through to test cursor init.
        for cycle in 0..500usize {
            assert_eq!(prod.try_push(cycle), Ok(()));
            assert_eq!(cons.try_pop(), Some(cycle));
        }
        let (mut prod2, mut cons2) = q.split();
        for cycle in 500..1000usize {
            assert_eq!(prod2.try_push(cycle), Ok(()));
            assert_eq!(cons2.try_pop(), Some(cycle));
        }
    }

    #[test]
    fn drops_unread_elements_exactly_once() {
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        {
            let (mut prod, mut cons) = channel::<DropTracker, 8>();
            for _ in 0..6 {
                assert!(prod.try_push(DropTracker(Arc::clone(&drops))).is_ok());
            }
            // Pop 2 items and drop them immediately.
            assert!(cons.try_pop().is_some());
            assert!(cons.try_pop().is_some());
            assert_eq!(drops.load(Ordering::Relaxed), 2);
            assert!(!prod.is_disconnected());
            drop(cons);
            assert!(prod.is_disconnected());
            // Remaining 4 items stay in the queue until `prod` drops.
            assert_eq!(drops.load(Ordering::Relaxed), 2);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn multithreaded_stress_fifo() {
        const COUNT: u64 = 1_000_000;
        let (mut prod, mut cons) = channel::<u64, 1024>();

        let producer = thread::spawn(move || {
            for i in 0..COUNT {
                let mut v = i;
                while let Err(returned) = prod.try_push(v) {
                    v = returned;
                    core::hint::spin_loop();
                }
            }
        });

        let consumer = thread::spawn(move || {
            let mut expected = 0u64;
            while expected < COUNT {
                if let Some(v) = cons.try_pop() {
                    assert_eq!(v, expected);
                    expected += 1;
                } else {
                    core::hint::spin_loop();
                }
            }
            assert_eq!(cons.try_pop(), None);
        });

        producer.join().expect("producer panicked");
        consumer.join().expect("consumer panicked");
    }
}
