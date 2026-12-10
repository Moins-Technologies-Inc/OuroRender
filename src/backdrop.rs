//! Per-surface captured backdrop handoff slot (`CORE-001` §"Backdrop", `CORE-005` N4).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ouro_capture::{Captured, DamageRects};

use crate::error::RenderError;

/// Captured Wayland backdrop frame delivered by `ouro-capture`.
///
/// Moves the pooled buffer [`ouro_capture::Lease`] straight in with zero pixel copy;
/// dropping the frame recycles the buffer slot back to `ouro-capture`'s pool.
pub type BackdropFrame = Captured;

/// Latest captured frame for one surface; holds at most one pending unconsumed frame.
///
/// ```
/// use ouro_render::BackdropSlot;
///
/// let slot = BackdropSlot::new();
/// assert_eq!(slot.generation(), 0);
/// assert!(!slot.has_backdrop());
/// assert!(!slot.has_pending());
/// ```
#[derive(Default)]
pub struct BackdropSlot {
    pending: Mutex<Option<BackdropFrame>>,
    generation: AtomicU64,
    has_real: AtomicBool,
}

impl core::fmt::Debug for BackdropSlot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BackdropSlot")
            .field("generation", &self.generation())
            .field("has_backdrop", &self.has_backdrop())
            .field("has_pending", &self.has_pending())
            .finish()
    }
}

impl BackdropSlot {
    /// Create an empty [`BackdropSlot`] with generation `0` and no real backdrop.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Mutex::new(None),
            generation: AtomicU64::new(0),
            has_real: AtomicBool::new(false),
        }
    }

    /// Publish a newly captured backdrop frame from the capture thread (`CORE-005` sink).
    ///
    /// If an unconsumed frame is already pending in the slot, its damage is merged into
    /// `frame` before the previous frame is dropped (recycling its buffer lease immediately):
    /// - If `size`, `format`, or `src` differ between the replaced and incoming frames,
    ///   `frame.damage` is set to full `src` damage (`(0, 0, src.w, src.h)`).
    /// - Otherwise `frame.damage` becomes the union of the replaced and incoming damage
    ///   (inline cap 16 rects, collapsing to their enclosing bounding box on the 17th).
    ///
    /// Returns `Err(RenderError)` with [`crate::error::RenderErrorKind::Poisoned`] if the
    /// slot mutex is poisoned (dropping `frame` so its lease is still returned).
    pub fn publish(&self, mut frame: BackdropFrame) -> Result<(), RenderError> {
        let Ok(mut guard) = self.pending.lock() else {
            drop(frame);
            return Err(RenderError::poisoned("backdrop_slot"));
        };

        if let Some(prev) = guard.take() {
            if prev.size != frame.size || prev.format != frame.format || prev.src != frame.src {
                frame.damage = DamageRects::full((frame.src.w, frame.src.h));
            } else {
                frame.damage = prev.damage.union(&frame.damage);
            }
            drop(prev);
        }

        *guard = Some(frame);
        self.generation.fetch_add(1, Ordering::Release);
        self.has_real.store(true, Ordering::Release);
        drop(guard);
        Ok(())
    }

    /// Take the currently pending frame (if any) together with its generation counter.
    ///
    /// Taking the pending frame for GPU upload does not clear [`Self::has_backdrop`], because
    /// the surface retains its uploaded backdrop until [`Self::clear`] or [`Self::mark_unusable`].
    pub fn take_pending(&self) -> Result<Option<(BackdropFrame, u64)>, RenderError> {
        let Ok(mut guard) = self.pending.lock() else {
            return Err(RenderError::poisoned("backdrop_slot"));
        };
        let frame = guard.take();
        let generation = self.generation.load(Ordering::Acquire);
        Ok(frame.map(|f| (f, generation)))
    }

    /// Clear any pending frame and mark the surface as having no real backdrop
    /// (capture disabled or surface hidden for good).
    pub fn clear(&self) {
        match self.pending.lock() {
            Ok(mut guard) => {
                *guard = None;
                self.has_real.store(false, Ordering::Release);
            }
            Err(mut poisoned) => {
                **poisoned.get_mut() = None;
                self.has_real.store(false, Ordering::Release);
            }
        }
    }

    /// Mark the surface's uploaded backdrop as unusable after a failed GPU upload (`R75-3`),
    /// forcing `solid` until a new capture is published.
    pub fn mark_unusable(&self) {
        self.has_real.store(false, Ordering::Release);
    }

    /// Monotonically increasing generation counter incremented on every [`Self::publish`].
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// `true` if at least one real backdrop has been published since creation or the last
    /// [`Self::clear`] / [`Self::mark_unusable`].
    #[must_use]
    pub fn has_backdrop(&self) -> bool {
        self.has_real.load(Ordering::Acquire)
    }

    /// `true` if an unconsumed frame is currently waiting in the slot.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        match self.pending.lock() {
            Ok(guard) => guard.is_some(),
            Err(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use ouro_capture::{LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform};

    use super::*;
    use crate::error::RenderErrorKind;

    #[test]
    fn poisoned_mutex_returns_poisoned_error_and_drops_lease() {
        let slot = Arc::new(BackdropSlot::new());
        let poison_handle = Arc::clone(&slot);
        let joined = thread::spawn(move || {
            let _guard = poison_handle.pending.lock();
            #[allow(clippy::panic)]
            {
                panic!("intentional mutex poison for test");
            }
        })
        .join();
        assert!(joined.is_err());

        let pool = SurfacePool::new(4096, false);
        let writer = pool.try_acquire_write(64, 16);
        assert!(writer.is_ok());
        if let Ok(w) = writer {
            let frame = Captured {
                lease: w.into_lease(),
                size: (4, 4),
                format: PixelFormat::Bgra8,
                transform: Transform::IDENTITY,
                src: PhysicalRect {
                    x: 0,
                    y: 0,
                    w: 4,
                    h: 4,
                },
                damage: DamageRects::full((4, 4)),
                scale: 1.0,
                logical: LogicalRect {
                    x: 0,
                    y: 0,
                    w: 4,
                    h: 4,
                },
            };
            let res = slot.publish(frame);
            assert!(res.is_err());
            if let Err(err) = res {
                assert_eq!(err.kind(), RenderErrorKind::Poisoned);
            }
        }
        // Both slots of the 2-slot pool must remain acquirable (frame was dropped).
        let w1 = pool.try_acquire_write(64, 16);
        let w2 = pool.try_acquire_write(64, 16);
        assert!(w1.is_ok());
        assert!(w2.is_ok());
    }

    #[test]
    fn concurrent_publish_and_take_never_observes_stale_generation_or_missing_backdrop() {
        let slot = Arc::new(BackdropSlot::new());
        let done = Arc::new(AtomicBool::new(false));
        let producer_slot = Arc::clone(&slot);
        let producer_done = Arc::clone(&done);

        let producer = thread::spawn(move || {
            let pool = SurfacePool::new(4096, false);
            for _ in 0..500u32 {
                let writer = loop {
                    if let Ok(w) = pool.try_acquire_write(64, 16) {
                        break w;
                    }
                    thread::yield_now();
                };
                let frame = Captured {
                    lease: writer.into_lease(),
                    size: (4, 4),
                    format: PixelFormat::Bgra8,
                    transform: Transform::IDENTITY,
                    src: PhysicalRect {
                        x: 0,
                        y: 0,
                        w: 4,
                        h: 4,
                    },
                    damage: DamageRects::full((4, 4)),
                    scale: 1.0,
                    logical: LogicalRect {
                        x: 0,
                        y: 0,
                        w: 4,
                        h: 4,
                    },
                };
                let res = producer_slot.publish(frame);
                assert!(res.is_ok());
            }
            producer_done.store(true, Ordering::Release);
        });

        let mut last_gen = 0u64;
        let mut observed = 0u64;
        loop {
            match slot.take_pending() {
                Ok(Some((frame, generation))) => {
                    assert!(
                        generation > last_gen,
                        "take_pending observed stale generation {generation} <= {last_gen}"
                    );
                    assert!(
                        slot.has_backdrop(),
                        "take_pending observed frame while has_backdrop() was false"
                    );
                    last_gen = generation;
                    observed += 1;
                    drop(frame);
                }
                Ok(None) => {
                    if done.load(Ordering::Acquire) {
                        if let Ok(Some((frame, generation))) = slot.take_pending() {
                            assert!(generation > last_gen);
                            assert!(slot.has_backdrop());
                            last_gen = generation;
                            observed += 1;
                            drop(frame);
                        }
                        break;
                    }
                    thread::yield_now();
                }
                Err(err) => {
                    assert!(
                        err.kind() != RenderErrorKind::Poisoned,
                        "unexpected poisoned slot: {err}"
                    );
                    break;
                }
            }
        }

        assert!(producer.join().is_ok());
        assert!(observed > 0);
        assert_eq!(last_gen, 500);
        assert_eq!(slot.generation(), 500);
        assert!(slot.has_backdrop());
    }
}
