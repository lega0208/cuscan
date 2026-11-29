//! Test-only, epoch-safe measurement of allocations made by selected threads.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const LIVE_BITS: u32 = 44;
const LIVE_MASK: u64 = (1 << LIVE_BITS) - 1;
const MAX_EPOCH: u64 = (1 << (64 - LIVE_BITS)) - 1;
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static MEASUREMENT: Mutex<()> = Mutex::new(());

thread_local! {
    static TRACKED: Cell<bool> = const { Cell::new(false) };
    static PARK_ON_FREE: Cell<bool> = const { Cell::new(false) };
}
static HOOK_LOADED: AtomicBool = AtomicBool::new(false);
static HOOK_RELEASE: AtomicBool = AtomicBool::new(false);

struct ProbeAllocator;

#[global_allocator]
static ALLOCATOR: ProbeAllocator = ProbeAllocator;

fn header_size(layout: Layout) -> usize {
    layout.align().max(16)
}

fn backing_layout(layout: Layout) -> Option<Layout> {
    Layout::from_size_align(
        layout.size().checked_add(header_size(layout))?,
        layout.align().max(std::mem::align_of::<u64>()),
    )
    .ok()
}

// A stamp of zero is never accounted. The hook deliberately occurs after the
// epoch check, so the rollover test exercises the stale-CAS interleaving.
fn account(stamp: u64, size: usize, add: bool) -> u64 {
    if stamp == 0 {
        return 0;
    }
    let mut old = LIVE.load(Ordering::SeqCst);
    loop {
        if old >> LIVE_BITS != stamp {
            return 0;
        }
        if !add && PARK_ON_FREE.try_with(Cell::get).unwrap_or(false) {
            HOOK_LOADED.store(true, Ordering::SeqCst);
            while !HOOK_RELEASE.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
        }
        let live = old & LIVE_MASK;
        let next = if add {
            live.checked_add(size as u64).filter(|n| *n <= LIVE_MASK)
        } else {
            live.checked_sub(size as u64)
        };
        // Allocator methods must not unwind.
        let Some(next) = next else {
            std::process::abort()
        };
        let new = (stamp << LIVE_BITS) | next;
        match LIVE.compare_exchange_weak(old, new, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return next,
            Err(actual) => old = actual,
        }
    }
}

fn record_allocation(size: usize) -> u64 {
    if !TRACKED.try_with(Cell::get).unwrap_or(false) {
        return 0;
    }
    // A measurement cannot be started concurrently with another measurement,
    // but stale frees can overlap it. Retry if the epoch changes before CAS.
    loop {
        let old = LIVE.load(Ordering::SeqCst);
        let epoch = old >> LIVE_BITS;
        if epoch == 0 {
            return 0;
        }
        let live = old & LIVE_MASK;
        let Some(next) = live.checked_add(size as u64).filter(|n| *n <= LIVE_MASK) else {
            std::process::abort();
        };
        if LIVE
            .compare_exchange_weak(
                old,
                (epoch << LIVE_BITS) | next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            let mut peak = PEAK.load(Ordering::SeqCst);
            while peak >> LIVE_BITS == epoch && (peak & LIVE_MASK) < next {
                match PEAK.compare_exchange_weak(
                    peak,
                    (epoch << LIVE_BITS) | next,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(actual) => peak = actual,
                }
            }
            return epoch;
        }
    }
}

unsafe impl GlobalAlloc for ProbeAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(backing) = backing_layout(layout) else {
            return std::ptr::null_mut();
        };
        let base = unsafe { System.alloc(backing) };
        if base.is_null() {
            return base;
        }
        let stamp = record_allocation(layout.size());
        unsafe { base.cast::<u64>().write(stamp) };
        unsafe { base.add(header_size(layout)) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let base = unsafe { ptr.sub(header_size(layout)) };
        let stamp = unsafe { base.cast::<u64>().read() };
        account(stamp, layout.size(), false);
        unsafe { System.dealloc(base, backing_layout(layout).unwrap_unchecked()) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        let Some(new_backing) = backing_layout(new_layout) else {
            return std::ptr::null_mut();
        };
        let new_base = unsafe { System.alloc(new_backing) };
        if new_base.is_null() {
            return new_base;
        }
        let new_ptr = unsafe { new_base.add(header_size(new_layout)) };
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
        }
        let old_base = unsafe { ptr.sub(header_size(layout)) };
        let old_stamp = unsafe { old_base.cast::<u64>().read() };
        account(old_stamp, layout.size(), false);
        let new_stamp = record_allocation(new_size);
        unsafe { new_base.cast::<u64>().write(new_stamp) };
        unsafe { System.dealloc(old_base, backing_layout(layout).unwrap_unchecked()) };
        new_ptr
    }
}

fn start_epoch() -> u64 {
    let epoch = (LIVE.load(Ordering::SeqCst) >> LIVE_BITS) + 1;
    assert!(epoch <= MAX_EPOCH, "allocation probe epoch exhausted");
    LIVE.store(epoch << LIVE_BITS, Ordering::SeqCst);
    PEAK.store(epoch << LIVE_BITS, Ordering::SeqCst);
    epoch
}

/// Measures allocations on the calling thread, returning the result and peak bytes.
pub(crate) fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let _lock = MEASUREMENT.lock().unwrap_or_else(|e| e.into_inner());
    start_epoch();
    TRACKED.with(|tracked| tracked.set(true));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACKED.with(|tracked| tracked.set(false));
        }
    }
    let reset = Reset;
    let result = f();
    drop(reset);
    (result, (PEAK.load(Ordering::SeqCst) & LIVE_MASK) as usize)
}

/// Runs `f` on the supplied dedicated pool and returns its result and peak bytes.
/// Pool construction must happen before calling this function.
pub(crate) fn peak_during<F, R>(pool: &rayon::ThreadPool, f: F) -> (R, usize)
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let _lock = MEASUREMENT.lock().unwrap_or_else(|e| e.into_inner());
    start_epoch();
    pool.broadcast(|_| TRACKED.with(|tracked| tracked.set(true)));
    // Always clear worker flags even if the measured closure panics.
    struct Reset<'a>(&'a rayon::ThreadPool);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0
                .broadcast(|_| TRACKED.with(|tracked| tracked.set(false)));
        }
    }
    let reset = Reset(pool);
    let result = pool.install(f);
    drop(reset);
    (result, (PEAK.load(Ordering::SeqCst) & LIVE_MASK) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    fn counts() -> (u64, u64) {
        (
            LIVE.load(Ordering::SeqCst) & LIVE_MASK,
            PEAK.load(Ordering::SeqCst) & LIVE_MASK,
        )
    }

    #[test]
    fn measure_reports_peak_and_result() {
        let (result, peak) = measure(|| {
            let value = std::hint::black_box(Vec::<u8>::with_capacity(41));
            drop(value);
            7
        });
        assert_eq!(result, 7);
        assert_eq!(peak, 41);
    }

    #[test]
    fn pool_measurement_tracks_workers() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (result, peak) = peak_during(&pool, || {
            let value = std::hint::black_box(Vec::<u8>::with_capacity(47));
            drop(value);
            9
        });
        assert_eq!(result, 9);
        assert!(peak >= 47);
    }

    #[test]
    fn allocation_lifetimes_and_reallocation() {
        let _lock = MEASUREMENT.lock().unwrap_or_else(|e| e.into_inner());
        let mut old = Vec::<u8>::with_capacity(32);
        let untracked = Vec::<u8>::with_capacity(17);
        start_epoch();
        TRACKED.with(|v| v.set(true));
        drop(untracked);
        assert_eq!(counts(), (0, 0));
        old.reserve_exact(64);
        assert_eq!(counts(), (old.capacity() as u64, old.capacity() as u64));
        drop(old);
        assert_eq!(counts().0, 0);
        let block = Vec::<u8>::with_capacity(23);
        assert_eq!(counts().0, 23);
        drop(block);
        assert_eq!(counts().0, 0);
        let previous = Vec::<u8>::with_capacity(29);
        TRACKED.with(|v| v.set(false));
        start_epoch();
        TRACKED.with(|v| v.set(true));
        drop(previous);
        assert_eq!(counts(), (0, 0));
        TRACKED.with(|v| v.set(false));
    }

    #[test]
    fn stale_free_cannot_modify_new_epoch() {
        let _lock = MEASUREMENT.lock().unwrap_or_else(|e| e.into_inner());
        let barrier = Arc::new(Barrier::new(2));
        let helper_barrier = Arc::clone(&barrier);
        let helper = std::thread::spawn(move || {
            helper_barrier.wait();
            PARK_ON_FREE.with(|v| v.set(true));
            // Ownership is passed as an integer to avoid allocating on the helper.
            let address = ADDRESS.load(Ordering::SeqCst) as *mut u8;
            unsafe { ALLOCATOR.dealloc(address, Layout::from_size_align(37, 1).unwrap()) };
            PARK_ON_FREE.with(|v| v.set(false));
        });
        static ADDRESS: AtomicU64 = AtomicU64::new(0);
        HOOK_LOADED.store(false, Ordering::SeqCst);
        HOOK_RELEASE.store(false, Ordering::SeqCst);
        start_epoch();
        TRACKED.with(|v| v.set(true));
        let layout = Layout::from_size_align(37, 1).unwrap();
        let ptr = unsafe { ALLOCATOR.alloc(layout) };
        TRACKED.with(|v| v.set(false));
        ADDRESS.store(ptr as u64, Ordering::SeqCst);
        barrier.wait();
        while !HOOK_LOADED.load(Ordering::SeqCst) {
            std::hint::spin_loop();
        }
        start_epoch();
        TRACKED.with(|v| v.set(true));
        let known_layout = Layout::from_size_align(53, 1).unwrap();
        let known = unsafe { ALLOCATOR.alloc(known_layout) };
        TRACKED.with(|v| v.set(false));
        HOOK_RELEASE.store(true, Ordering::SeqCst);
        helper.join().unwrap();
        assert_eq!(counts(), (53, 53));
        unsafe { ALLOCATOR.dealloc(known, known_layout) };
    }

    #[test]
    fn concurrent_stale_frees_do_not_change_live() {
        let _lock = MEASUREMENT.lock().unwrap_or_else(|e| e.into_inner());
        let barrier = Arc::new(Barrier::new(5));
        let mut helpers = Vec::new();
        let addresses = Arc::new([
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ]);
        for index in 0..4 {
            let barrier = Arc::clone(&barrier);
            let addresses = Arc::clone(&addresses);
            helpers.push(std::thread::spawn(move || {
                barrier.wait();
                unsafe {
                    ALLOCATOR.dealloc(
                        addresses[index].load(Ordering::SeqCst) as *mut u8,
                        Layout::from_size_align(31, 1).unwrap(),
                    )
                };
            }));
        }
        start_epoch();
        TRACKED.with(|v| v.set(true));
        for address in addresses.iter() {
            address.store(
                unsafe { ALLOCATOR.alloc(Layout::from_size_align(31, 1).unwrap()) } as u64,
                Ordering::SeqCst,
            );
        }
        TRACKED.with(|v| v.set(false));
        start_epoch();
        barrier.wait();
        TRACKED.with(|v| v.set(true));
        let layout = Layout::from_size_align(79, 1).unwrap();
        let known = unsafe { ALLOCATOR.alloc(layout) };
        TRACKED.with(|v| v.set(false));
        for helper in helpers {
            helper.join().unwrap();
        }
        assert_eq!(counts().0, 79);
        unsafe { ALLOCATOR.dealloc(known, layout) };
    }
}
