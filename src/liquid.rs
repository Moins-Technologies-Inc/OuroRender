//! `LiquidGlass` [`GpuLook`] implementation wrapping `liquid_rust::Renderer` (`=0.2.6`;
//! `CORE-001` §"Standard API", §"How the bridge works").

use core::fmt;

use liquid_rust::{Frame, Renderer};
use tracing::{debug, trace};

use crate::error::RenderError;
use crate::looks::{FrameInput, Gpu, GpuLook, LookId};
use crate::scene::GlassScene;

/// Liquid-glass GPU look backed by [`liquid_rust::Renderer`].
///
/// One instance is owned per surface inside `OuroPipeline` so that each surface keeps its own
/// blur pyramid and GPU buffer diff state (`CORE-001` acceptance 5).
pub struct LiquidGlass {
    renderer: Renderer,
    last_size: Option<(u32, u32)>,
    pyramid_reallocs: u64,
}

impl fmt::Debug for LiquidGlass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiquidGlass")
            .field("format", &self.renderer.format())
            .field("last_size", &self.last_size)
            .field("pyramid_reallocs", &self.pyramid_reallocs)
            .finish()
    }
}

impl LiquidGlass {
    /// Target [`wgpu::TextureFormat`] this renderer was compiled for.
    #[must_use]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.renderer.format()
    }

    /// Number of size-induced blur pyramid reallocations observed after the first frame
    /// (`render.liquid.pyramid_realloc`, `CORE-001` acceptance 5).
    #[must_use]
    pub const fn pyramid_reallocs(&self) -> u64 {
        self.pyramid_reallocs
    }
}

impl GpuLook for LiquidGlass {
    const ID: LookId = LookId::LiquidGlass;

    fn new(gpu: &Gpu, target_format: wgpu::TextureFormat) -> Result<Self, RenderError> {
        if !target_format.is_srgb() {
            return Err(RenderError::invalid_argument(format!(
                "liquid-glass target format must be sRGB, got {target_format:?}"
            )));
        }
        debug!(
            look = Self::ID.as_str(),
            format = ?target_format,
            "creating liquid-rust renderer"
        );
        let renderer = Renderer::new(&gpu.device, target_format);
        Ok(Self {
            renderer,
            last_size: None,
            pyramid_reallocs: 0,
        })
    }

    fn prepare(
        &mut self,
        _gpu: &Gpu,
        frame: &FrameInput<'_>,
        _scene: &GlassScene,
    ) -> Result<(), RenderError> {
        if frame.size_px.0 == 0 || frame.size_px.1 == 0 {
            return Ok(());
        }
        if !frame.scale.is_finite() || frame.scale <= 0.0 {
            return Err(RenderError::invalid_argument(
                "frame scale must be finite and positive",
            ));
        }
        if let Some(prev) = self.last_size
            && prev != frame.size_px
        {
            self.pyramid_reallocs = self.pyramid_reallocs.saturating_add(1);
            debug!(
                look = Self::ID.as_str(),
                prev_size = ?prev,
                next_size = ?frame.size_px,
                pyramid_reallocs = self.pyramid_reallocs,
                "liquid-glass target size changed; pyramid will reallocate"
            );
        }
        self.last_size = Some(frame.size_px);
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        frame: &FrameInput<'_>,
        scene: &GlassScene,
    ) {
        if frame.size_px.0 == 0 || frame.size_px.1 == 0 {
            return;
        }
        trace!(
            look = Self::ID.as_str(),
            size_px = ?frame.size_px,
            scale = frame.scale,
            content_changed = frame.content_changed,
            "encoding liquid-rust frame"
        );
        let lr_frame = Frame {
            content: frame.backdrop,
            target,
            size: frame.size_px,
            scale: frame.scale,
            content_changed: frame.content_changed,
        };
        self.renderer.render(
            &gpu.device,
            &gpu.queue,
            encoder,
            &lr_frame,
            scene.native_ref(),
        );
    }
}
