//! 16-entry GPU timestamp query readback ring (`TIMESTAMP_QUERY_INSIDE_ENCODERS`,
//! `render.gpu_timing`; `CORE-001` §"Measurement protocol", §"Config keys", §§6–7).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{debug, trace};

use crate::config::GpuTimingMode;
use crate::surface::SurfaceKey;

/// Number of in-flight GPU timestamp readback slots in the ring (`CORE-001` §"Measurement protocol").
pub const TIMESTAMP_RING_SIZE: usize = 16;

/// Sampling cadence when `render.gpu_timing = sampled` (1 frame in 60; `CORE-001` §"Config keys").
pub const SAMPLED_CADENCE: u64 = 60;

/// Device features required for encoder-level GPU timestamps.
pub const REQUIRED_TIMESTAMP_FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

/// Bytes occupied by a begin/end timestamp pair (`2 * size_of::<u64>()`).
const PAIR_BYTES: u64 = 16;

/// Stride per slot in the query-resolve buffer (`wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT` = 256).
const RESOLVE_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;

/// Decide whether frame `frame_index` should record GPU timestamps under `mode`.
///
/// ```
/// use ouro_render::config::GpuTimingMode;
/// use ouro_render::timing::should_sample_frame;
///
/// assert!(!should_sample_frame(GpuTimingMode::Off, 0));
/// assert!(should_sample_frame(GpuTimingMode::Always, 7));
/// assert!(should_sample_frame(GpuTimingMode::Sampled, 0));
/// assert!(!should_sample_frame(GpuTimingMode::Sampled, 1));
/// assert!(should_sample_frame(GpuTimingMode::Sampled, 60));
/// ```
#[must_use]
pub const fn should_sample_frame(mode: GpuTimingMode, frame_index: u64) -> bool {
    match mode {
        GpuTimingMode::Off => false,
        GpuTimingMode::Sampled => frame_index.is_multiple_of(SAMPLED_CADENCE),
        GpuTimingMode::Always => true,
    }
}

/// Convert a `(start, end)` GPU timestamp tick pair into nanoseconds using `period_ns`
/// (from [`wgpu::Queue::get_timestamp_period`]), saturating to `0` on invalid or wrapped inputs.
///
/// ```
/// use ouro_render::timing::timestamp_delta_ns;
///
/// assert_eq!(timestamp_delta_ns(10, 110, 1.0), 100);
/// assert_eq!(timestamp_delta_ns(10, 110, 2.5), 250);
/// assert_eq!(timestamp_delta_ns(110, 10, 1.0), 0);
/// ```
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn timestamp_delta_ns(start: u64, end: u64, period_ns: f32) -> u64 {
    if !period_ns.is_finite() || period_ns <= 0.0 || end < start {
        return 0;
    }
    let ticks = end.saturating_sub(start) as f64;
    let ns = ticks * f64::from(period_ns);
    if !ns.is_finite() || ns < 0.0 {
        0
    } else if ns >= u64::MAX as f64 {
        u64::MAX
    } else {
        ns.round() as u64
    }
}

/// Completed GPU timing measurement read back from the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTimingSample {
    /// Surface key that recorded this GPU pass.
    pub surface_key: SurfaceKey,
    /// Measured GPU pass duration in nanoseconds.
    pub gpu_ns: u64,
}

/// Active timestamp query slot opened in `render()` and closed right after the GPU look encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingSlotHandle {
    slot_idx: usize,
    surface_key: SurfaceKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Idle,
    Recording { surface_key: SurfaceKey },
    PendingMap { surface_key: SurfaceKey },
    Mapping { surface_key: SurfaceKey },
}

struct ReadbackSlot {
    readback: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    map_ok: Arc<AtomicBool>,
    state: SlotState,
}

struct GpuRingResources {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    slots: [ReadbackSlot; TIMESTAMP_RING_SIZE],
    next_slot: usize,
    timestamp_period_ns: f32,
}

struct TimingRingInner {
    mode: GpuTimingMode,
    frame_counter: u64,
    samples_completed: u64,
    samples_dropped_full: u64,
    gpu: Option<GpuRingResources>,
}

/// Non-blocking 16-entry GPU timestamp query readback ring with automatic CPU-only fallback
/// when the Vulkan device lacks `TIMESTAMP_QUERY | TIMESTAMP_QUERY_INSIDE_ENCODERS`.
pub struct GpuTimingRing {
    inner: Mutex<TimingRingInner>,
}

impl core::fmt::Debug for GpuTimingRing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.inner.lock() {
            Ok(guard) => f
                .debug_struct("GpuTimingRing")
                .field("mode", &guard.mode)
                .field("gpu_supported", &guard.gpu.is_some())
                .field("samples_completed", &guard.samples_completed)
                .field("samples_dropped_full", &guard.samples_dropped_full)
                .finish(),
            Err(_) => f
                .debug_struct("GpuTimingRing")
                .field("poisoned", &true)
                .finish(),
        }
    }
}

impl GpuTimingRing {
    /// Initialise a [`GpuTimingRing`] for `device` and `queue`.
    ///
    /// Allocates GPU query/readback buffers only when `device.features()` includes
    /// [`REQUIRED_TIMESTAMP_FEATURES`]; otherwise operates in CPU-only fallback mode.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, mode: GpuTimingMode) -> Self {
        let gpu = if device.features().contains(REQUIRED_TIMESTAMP_FEATURES) {
            let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ouro-render-gpu-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: u32::try_from(TIMESTAMP_RING_SIZE * 2).unwrap_or(32),
            });
            let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ouro-render-gpu-timestamps-resolve"),
                size: RESOLVE_STRIDE * u64::try_from(TIMESTAMP_RING_SIZE).unwrap_or(16),
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let slots = core::array::from_fn(|_| ReadbackSlot {
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ouro-render-gpu-timestamp-readback"),
                    size: PAIR_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                ready: Arc::new(AtomicBool::new(false)),
                map_ok: Arc::new(AtomicBool::new(false)),
                state: SlotState::Idle,
            });
            Some(GpuRingResources {
                query_set,
                resolve_buf,
                slots,
                next_slot: 0,
                timestamp_period_ns: queue.get_timestamp_period(),
            })
        } else {
            debug!(
                "GPU timestamp queries unavailable on this device; using CPU-only timing fallback"
            );
            None
        };

        Self {
            inner: Mutex::new(TimingRingInner {
                mode,
                frame_counter: 0,
                samples_completed: 0,
                samples_dropped_full: 0,
                gpu,
            }),
        }
    }

    /// `true` when the device supports `TIMESTAMP_QUERY | TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    #[must_use]
    pub fn gpu_supported(&self) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.gpu.is_some(),
            Err(_) => false,
        }
    }

    /// Current [`GpuTimingMode`].
    #[must_use]
    pub fn mode(&self) -> GpuTimingMode {
        match self.inner.lock() {
            Ok(guard) => guard.mode,
            Err(_) => GpuTimingMode::Off,
        }
    }

    /// Hot-update the [`GpuTimingMode`].
    pub fn set_mode(&self, mode: GpuTimingMode) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.mode = mode;
        }
    }

    /// Total number of GPU timestamp samples successfully read back.
    #[must_use]
    pub fn samples_completed(&self) -> u64 {
        match self.inner.lock() {
            Ok(guard) => guard.samples_completed,
            Err(_) => 0,
        }
    }

    /// Number of frames skipped because all 16 ring slots were still in flight.
    #[must_use]
    pub fn samples_dropped_full(&self) -> u64 {
        match self.inner.lock() {
            Ok(guard) => guard.samples_dropped_full,
            Err(_) => 0,
        }
    }

    /// Begin a GPU timestamp bracket for `surface_key` on `encoder` if sampling is enabled for
    /// this frame and a ring slot is available.
    #[must_use]
    pub fn begin_frame(
        &self,
        surface_key: SurfaceKey,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<TimingSlotHandle> {
        let mut guard = self.inner.lock().ok()?;
        let frame_idx = guard.frame_counter;
        guard.frame_counter = guard.frame_counter.wrapping_add(1);
        if !should_sample_frame(guard.mode, frame_idx) {
            return None;
        }
        let gpu = guard.gpu.as_mut()?;

        let mut chosen = None;
        for offset in 0..TIMESTAMP_RING_SIZE {
            let idx = (gpu.next_slot + offset) % TIMESTAMP_RING_SIZE;
            if let Some(slot) = gpu.slots.get(idx)
                && slot.state == SlotState::Idle
            {
                chosen = Some(idx);
                break;
            }
        }

        let Some(slot_idx) = chosen else {
            guard.samples_dropped_full = guard.samples_dropped_full.saturating_add(1);
            return None;
        };

        gpu.next_slot = (slot_idx + 1) % TIMESTAMP_RING_SIZE;
        if let Some(slot) = gpu.slots.get_mut(slot_idx) {
            slot.state = SlotState::Recording { surface_key };
        }
        let begin_query = u32::try_from(slot_idx * 2).ok()?;
        encoder.write_timestamp(&gpu.query_set, begin_query);
        Some(TimingSlotHandle {
            slot_idx,
            surface_key,
        })
    }

    /// Close a GPU timestamp bracket opened by [`Self::begin_frame`], resolving and copying the
    /// pair into the slot's staging buffer.
    pub fn end_frame(&self, handle: TimingSlotHandle, encoder: &mut wgpu::CommandEncoder) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let Some(gpu) = guard.gpu.as_mut() else {
            return;
        };
        let Some(slot) = gpu.slots.get_mut(handle.slot_idx) else {
            return;
        };
        if slot.state
            != (SlotState::Recording {
                surface_key: handle.surface_key,
            })
        {
            return;
        }
        let Ok(begin_query) = u32::try_from(handle.slot_idx * 2) else {
            slot.state = SlotState::Idle;
            return;
        };
        let end_query = begin_query + 1;
        let resolve_offset = RESOLVE_STRIDE * u64::try_from(handle.slot_idx).unwrap_or(0);

        encoder.write_timestamp(&gpu.query_set, end_query);
        encoder.resolve_query_set(
            &gpu.query_set,
            begin_query..(end_query + 1),
            &gpu.resolve_buf,
            resolve_offset,
        );
        encoder.copy_buffer_to_buffer(
            &gpu.resolve_buf,
            resolve_offset,
            &slot.readback,
            0,
            PAIR_BYTES,
        );
        slot.state = SlotState::PendingMap {
            surface_key: handle.surface_key,
        };
    }

    /// Submit `map_async` requests for recently encoded slots, poll `device`, and invoke
    /// `on_sample` for every completed readback.
    ///
    /// Pass `wait = false` on the live render path (`Pipeline::trim`) so it never blocks;
    /// pass `wait = true` in tests/benchmarks after `Queue::submit`.
    pub fn poll_completed(
        &self,
        device: &wgpu::Device,
        wait: bool,
        mut on_sample: impl FnMut(GpuTimingSample),
    ) -> usize {
        let Ok(mut guard) = self.inner.lock() else {
            return 0;
        };
        let mut completed_now = 0usize;
        let Some(gpu) = guard.gpu.as_mut() else {
            return 0;
        };

        let mut any_in_flight = false;
        for slot in &mut gpu.slots {
            if let SlotState::PendingMap { surface_key } = slot.state {
                slot.ready.store(false, Ordering::Release);
                slot.map_ok.store(false, Ordering::Release);
                let ready = Arc::clone(&slot.ready);
                let map_ok = Arc::clone(&slot.map_ok);
                slot.readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        map_ok.store(res.is_ok(), Ordering::Release);
                        ready.store(true, Ordering::Release);
                    });
                slot.state = SlotState::Mapping { surface_key };
                any_in_flight = true;
            } else if matches!(slot.state, SlotState::Mapping { .. }) {
                any_in_flight = true;
            }
        }

        if !any_in_flight {
            return 0;
        }

        let poll_ty = if wait {
            wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            }
        } else {
            wgpu::PollType::Poll
        };
        if let Err(err) = device.poll(poll_ty) {
            debug!(error = %err, "GPU timestamp poll returned error");
        }

        let period_ns = gpu.timestamp_period_ns;
        for slot in &mut gpu.slots {
            if let SlotState::Mapping { surface_key } = slot.state
                && slot.ready.load(Ordering::Acquire)
            {
                if slot.map_ok.load(Ordering::Acquire) {
                    if let Ok(mapped) = slot.readback.slice(..).get_mapped_range() {
                        let bytes: &[u8] = &mapped;
                        if let (Some(b0), Some(b1)) = (bytes.get(0..8), bytes.get(8..16))
                            && let (Ok(a0), Ok(a1)) =
                                (<[u8; 8]>::try_from(b0), <[u8; 8]>::try_from(b1))
                        {
                            let start = u64::from_le_bytes(a0);
                            let end = u64::from_le_bytes(a1);
                            let gpu_ns = timestamp_delta_ns(start, end, period_ns);
                            trace!(
                                surface.key = surface_key,
                                span = "render.gpu_glass",
                                gpu_ns,
                                gpu_us = gpu_ns / 1_000,
                                "GPU timestamp query completed"
                            );
                            on_sample(GpuTimingSample {
                                surface_key,
                                gpu_ns,
                            });
                            completed_now = completed_now.saturating_add(1);
                        }
                    }
                    slot.readback.unmap();
                }
                slot.ready.store(false, Ordering::Release);
                slot.state = SlotState::Idle;
            }
        }

        guard.samples_completed = guard
            .samples_completed
            .saturating_add(u64::try_from(completed_now).unwrap_or(0));
        completed_now
    }
}
