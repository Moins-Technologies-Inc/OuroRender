//! Zero-`unsafe` thread-local allocation probe gated behind `feature = "alloc-tests"`
//! (`CORE-001` acceptance 11, E14).

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// Thread-local heap allocation counts captured during [`measure_allocs`].
///
/// ```
/// use ouro_render::alloc_probe::measure_allocs;
///
/// let (sum, stats) = measure_allocs(|| 21 + 21);
/// assert_eq!(sum, 42);
/// assert_eq!(stats.count_total, 0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// Total heap allocations made on the current thread.
    pub count_total: u64,
    /// Net live allocations (allocations minus deallocations).
    pub count_current: i64,
    /// Peak concurrent live allocations.
    pub count_max: u64,
    /// Total bytes allocated on the current thread.
    pub bytes_total: u64,
    /// Net live bytes allocated.
    pub bytes_current: i64,
    /// Peak concurrent live bytes.
    pub bytes_max: u64,
}

impl From<allocation_counter::AllocationInfo> for AllocStats {
    fn from(info: allocation_counter::AllocationInfo) -> Self {
        Self {
            count_total: info.count_total,
            count_current: info.count_current,
            count_max: info.count_max,
            bytes_total: info.bytes_total,
            bytes_current: info.bytes_current,
            bytes_max: info.bytes_max,
        }
    }
}

/// Measure thread-local heap allocations performed by `f` in an unwind-safe manner.
///
/// ```
/// use ouro_render::alloc_probe::measure_allocs;
///
/// let (val, stats) = measure_allocs(|| 10_u32.saturating_mul(4));
/// assert_eq!(val, 40);
/// assert_eq!(stats.count_total, 0);
/// ```
pub fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    let mut f = Some(f);
    let mut outcome: Option<std::thread::Result<R>> = None;
    let info = allocation_counter::measure(|| {
        if let Some(func) = f.take() {
            outcome = Some(catch_unwind(AssertUnwindSafe(func)));
        }
    });
    match outcome {
        Some(Ok(val)) => (val, AllocStats::from(info)),
        Some(Err(payload)) => resume_unwind(payload),
        None => unreachable!("allocation_counter::measure always runs its closure once"),
    }
}
