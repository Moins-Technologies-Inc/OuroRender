//! Preallocated linear-search per-surface registry (`SurfaceRegistry`,
//! `INITIAL_SURFACE_CAPACITY`; `CORE-001` §"Per-surface state").

use core::fmt;
use std::sync::{Arc, Weak};

use tracing::{debug, warn};

use crate::surface::{GlassSurface, SurfaceHandle, SurfaceKey};

/// Initial preallocated capacity of per-surface state storage (`CORE-001` §"How the bridge works").
pub const INITIAL_SURFACE_CAPACITY: usize = 16;

struct RegistryEntry<T> {
    key: SurfaceKey,
    surface: Weak<GlassSurface>,
    last_epoch: u64,
    value: T,
}

/// Preallocated linear-search per-surface registry with epoch duplicate detection and
/// dead-[`Weak`] trimming (`CORE-001` §"Per-surface state").
///
/// Used directly by [`crate::pipeline::OuroPipeline`] and exercised hermetically on CPU in
/// unit tests.
pub struct SurfaceRegistry<T> {
    entries: Vec<RegistryEntry<T>>,
    epoch: u64,
    duplicate_primitives: u64,
    duplicate_warned: bool,
}

impl<T> fmt::Debug for SurfaceRegistry<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SurfaceRegistry")
            .field("len", &self.entries.len())
            .field("capacity", &self.entries.capacity())
            .field("epoch", &self.epoch)
            .field("duplicate_primitives", &self.duplicate_primitives)
            .finish()
    }
}

impl<T> Default for SurfaceRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SurfaceRegistry<T> {
    /// Create a new registry preallocated with [`INITIAL_SURFACE_CAPACITY`] slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(INITIAL_SURFACE_CAPACITY),
            epoch: 1,
            duplicate_primitives: 0,
            duplicate_warned: false,
        }
    }

    /// Preallocated slot capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Number of tracked surfaces currently alive in the registry.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when no surfaces are tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current frame epoch (incremented on every [`Self::trim`]).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Total count of duplicate primitives rejected in the same epoch
    /// (`render.duplicate_primitive`).
    #[must_use]
    pub const fn duplicate_primitives(&self) -> u64 {
        self.duplicate_primitives
    }

    /// `true` once the warn-once duplicate-primitive diagnostic has fired.
    #[must_use]
    pub const fn duplicate_warned(&self) -> bool {
        self.duplicate_warned
    }

    /// Look up a surface's stored state by [`SurfaceKey`].
    #[must_use]
    pub fn get(&self, key: SurfaceKey) -> Option<&T> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.value)
    }

    /// Mutably look up a surface's stored state by [`SurfaceKey`].
    #[must_use]
    pub fn get_mut(&mut self, key: SurfaceKey) -> Option<&mut T> {
        self.entries
            .iter_mut()
            .find(|e| e.key == key)
            .map(|e| &mut e.value)
    }

    /// Iterate over all live `(SurfaceKey, &T)` pairs currently stored in the registry.
    pub fn iter(&self) -> impl Iterator<Item = (SurfaceKey, &T)> {
        self.entries.iter().map(|e| (e.key, &e.value))
    }

    /// Upgrade and return the live [`SurfaceHandle`] for `key`, if still alive.
    #[must_use]
    pub fn surface_handle(&self, key: SurfaceKey) -> Option<SurfaceHandle> {
        self.entries
            .iter()
            .find(|e| e.key == key)
            .and_then(|e| e.surface.upgrade())
    }

    /// Visit every live `(SurfaceKey, SurfaceHandle, &mut T)` entry without heap allocation.
    pub fn for_each_live_mut(&mut self, mut f: impl FnMut(SurfaceKey, &SurfaceHandle, &mut T)) {
        for entry in &mut self.entries {
            if let Some(handle) = entry.surface.upgrade() {
                f(entry.key, &handle, &mut entry.value);
            }
        }
    }

    /// Look up or insert state for `surface` without advancing or checking the epoch.
    pub fn get_or_insert(
        &mut self,
        surface: &SurfaceHandle,
        make: impl FnOnce() -> T,
    ) -> (usize, &mut T) {
        let key = surface.key();
        let pos = if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            pos
        } else {
            self.entries.push(RegistryEntry {
                key,
                surface: Arc::downgrade(surface),
                last_epoch: 0,
                value: make(),
            });
            self.entries.len().saturating_sub(1)
        };
        match self.entries.get_mut(pos) {
            Some(entry) => {
                entry.surface = Arc::downgrade(surface);
                (pos, &mut entry.value)
            }
            None => unreachable!(),
        }
    }

    /// Begin preparing `surface` for the current epoch.
    ///
    /// Returns `None` if `surface` was already prepared in the current epoch (incrementing
    /// `render.duplicate_primitive` and logging a warn-once message).
    pub fn begin_prepare(
        &mut self,
        surface: &SurfaceHandle,
        make: impl FnOnce() -> T,
    ) -> Option<&mut T> {
        let key = surface.key();
        let pos = if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            pos
        } else {
            self.entries.push(RegistryEntry {
                key,
                surface: Arc::downgrade(surface),
                last_epoch: 0,
                value: make(),
            });
            self.entries.len().saturating_sub(1)
        };

        let entry = self.entries.get_mut(pos)?;
        if entry.last_epoch == self.epoch {
            self.duplicate_primitives = self.duplicate_primitives.saturating_add(1);
            if !self.duplicate_warned {
                self.duplicate_warned = true;
                warn!(
                    surface.key = key,
                    surface.role = ?surface.role(),
                    reason = "duplicate_primitive",
                    count = self.duplicate_primitives,
                    "duplicate glass primitive for surface in same frame; skipping"
                );
            }
            return None;
        }
        entry.last_epoch = self.epoch;
        entry.surface = Arc::downgrade(surface);
        Some(&mut entry.value)
    }

    /// Advance the frame epoch and drop every entry whose [`Weak<GlassSurface>`] no longer
    /// upgrades. Returns the number of released entries.
    pub fn trim(&mut self) -> usize {
        let next = self.epoch.wrapping_add(1);
        self.epoch = if next == 0 { 1 } else { next };

        let before = self.entries.len();
        self.entries.retain(|entry| {
            let alive = entry.surface.upgrade().is_some();
            if !alive {
                debug!(
                    surface.key = entry.key,
                    "releasing closed surface GPU state on trim"
                );
            }
            alive
        });
        before.saturating_sub(self.entries.len())
    }
}
