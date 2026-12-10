//! Per-surface GPU resource lifecycle policy (`render.release_unused_after_s` and
//! `render.keep_hidden_state`; `CORE-001` §"Per-surface state", §"Config keys").

use std::time::{Duration, Instant};

use crate::config::RenderConfig;
use crate::looks::LookId;

/// Hot-reloadable eviction policy for per-surface GPU look state and backdrops.
///
/// ```
/// use std::time::Duration;
/// use ouro_render::config::RenderConfig;
/// use ouro_render::lifecycle::LifecyclePolicy;
///
/// let policy = LifecyclePolicy::from_config(&RenderConfig::default());
/// assert_eq!(policy.release_unused_after(), Duration::from_secs(30));
/// assert!(policy.keep_hidden_state());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifecyclePolicy {
    release_unused_after: Duration,
    keep_hidden_state: bool,
}

impl Default for LifecyclePolicy {
    fn default() -> Self {
        Self {
            release_unused_after: Duration::from_secs(30),
            keep_hidden_state: true,
        }
    }
}

impl LifecyclePolicy {
    /// Construct a [`LifecyclePolicy`] with explicit inactive-release delay and hidden-surface
    /// retention flag.
    ///
    /// A `release_unused_after` of [`Duration::ZERO`] releases inactive GPU state on the very
    /// next `trim()` call (`CORE-001` §"Per-surface state").
    ///
    /// ```
    /// use std::time::Duration;
    /// use ouro_render::lifecycle::LifecyclePolicy;
    ///
    /// let p = LifecyclePolicy::new(Duration::ZERO, false);
    /// assert_eq!(p.release_unused_after(), Duration::ZERO);
    /// assert!(!p.keep_hidden_state());
    /// ```
    #[must_use]
    pub const fn new(release_unused_after: Duration, keep_hidden_state: bool) -> Self {
        Self {
            release_unused_after,
            keep_hidden_state,
        }
    }

    /// Derive a [`LifecyclePolicy`] from a [`RenderConfig`].
    #[must_use]
    pub fn from_config(config: &RenderConfig) -> Self {
        Self {
            release_unused_after: Duration::from_secs(u64::from(*config.release_unused_after_s())),
            keep_hidden_state: *config.keep_hidden_state(),
        }
    }

    /// Configured duration before inactive GPU look state is released (`0` = next `trim`).
    #[must_use]
    pub const fn release_unused_after(self) -> Duration {
        self.release_unused_after
    }

    /// Whether a hidden (or pre-warmed waiting) surface retains its active GPU look state.
    #[must_use]
    pub const fn keep_hidden_state(self) -> bool {
        self.keep_hidden_state
    }
}

/// Per-surface timer and counter tracking inactive GPU look eviction on `trim()`.
///
/// ```
/// use std::time::{Duration, Instant};
/// use ouro_render::lifecycle::{LifecyclePolicy, SurfaceLifecycle};
/// use ouro_render::looks::LookId;
///
/// let mut lc = SurfaceLifecycle::new();
/// let t0 = Instant::now();
/// let immediate = LifecyclePolicy::new(Duration::ZERO, true);
/// assert!(!lc.evaluate_trim(t0, immediate, true, LookId::LiquidGlass, false, false));
/// assert!(lc.evaluate_trim(t0, immediate, true, LookId::Solid, false, false));
/// assert_eq!(lc.evictions(), 1);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceLifecycle {
    inactive_since: Option<Instant>,
    last_active_look: Option<LookId>,
    evictions: u64,
}

impl SurfaceLifecycle {
    /// Create a fresh [`SurfaceLifecycle`] with no pending eviction timer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inactive_since: None,
            last_active_look: None,
            evictions: 0,
        }
    }

    /// Record that `look` was actively used for a GPU frame, resetting any inactivity timer.
    pub fn mark_active(&mut self, look: LookId) {
        self.inactive_since = None;
        self.last_active_look = Some(look);
    }

    /// Last GPU [`LookId`] actively rendered by this surface, if any.
    #[must_use]
    pub const fn last_active_look(&self) -> Option<LookId> {
        self.last_active_look
    }

    /// `true` while an inactivity countdown is running.
    #[must_use]
    pub const fn is_counting_down(&self) -> bool {
        self.inactive_since.is_some()
    }

    /// Total number of GPU state evictions triggered for this surface.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Evaluate whether the surface's GPU look state and backdrop textures should be evicted
    /// at `now` under `policy`.
    ///
    /// Returns `true` when GPU resources should be dropped immediately; returns `false` when
    /// they should be kept.
    #[must_use]
    pub fn evaluate_trim(
        &mut self,
        now: Instant,
        policy: LifecyclePolicy,
        has_gpu_state: bool,
        configured_look: LookId,
        hidden: bool,
        prewarmed_waiting: bool,
    ) -> bool {
        if !has_gpu_state {
            self.inactive_since = None;
            return false;
        }

        let retained = if configured_look.is_gpu() {
            if hidden || prewarmed_waiting {
                policy.keep_hidden_state
            } else {
                true
            }
        } else {
            false
        };

        if retained {
            self.inactive_since = None;
            return false;
        }

        if policy.release_unused_after.is_zero() {
            self.inactive_since = None;
            self.evictions = self.evictions.saturating_add(1);
            return true;
        }

        let since = *self.inactive_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= policy.release_unused_after {
            self.inactive_since = None;
            self.evictions = self.evictions.saturating_add(1);
            true
        } else {
            false
        }
    }
}
