//! Offscreen look-validation frame, look creation with `gpu::scoped`, and synthetic-backdrop
//! clear pass (`CORE-001` §"Device, adapter and errors", §"Backdrop" step 6, N2/S11).

use liquid_rust::Color;
use ouro_capture::{PixelFormat, Transform};
use tracing::{debug, error};

use crate::error::{GpuError, RenderError};
use crate::gpu;
use crate::looks::{FrameInput, Gpu, GpuLookState, LookId};
use crate::normalise::{BACKDROP_FORMAT, raw_texture_format};
use crate::scene::GlassScene;
use crate::surface::BaseTint;

pub(crate) struct RawBackdrop {
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) size: (u32, u32),
    pub(crate) format: PixelFormat,
    pub(crate) transform: Transform,
    pub(crate) generation: u64,
}

pub(crate) struct NormalisedBackdrop {
    pub(crate) _texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) size: (u32, u32),
}

/// Default panel fallback colour (`glass.panel.fallback`: `#171918E6`, `CORE-004` / `INTERFACES.md`).
const DEFAULT_PANEL_FALLBACK: Color = Color::hex(0x171918).with_alpha(0.90);

/// Convert an sRGB-encoded [`Color`] into a [`wgpu::Color`] for a clear-only pass on an
/// sRGB render attachment (converting RGB channels to linear so the sRGB texture stores the
/// exact sRGB fallback bytes with alpha `1.0`).
///
/// ```
/// use ouro_render::validation::synthetic_clear_color;
///
/// let c = synthetic_clear_color(None);
/// assert!((c.a - 1.0).abs() < 1e-6);
/// ```
#[must_use]
pub fn synthetic_clear_color(base_tint: Option<BaseTint>) -> wgpu::Color {
    let color = base_tint.map_or(DEFAULT_PANEL_FALLBACK, |t| t.color);
    wgpu::Color {
        r: srgb_to_linear(f64::from(color.r)),
        g: srgb_to_linear(f64::from(color.g)),
        b: srgb_to_linear(f64::from(color.b)),
        a: 1.0,
    }
}

fn srgb_to_linear(c: f64) -> f64 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

/// Allocate a persistent raw-capture texture and its default view.
#[must_use]
pub(crate) fn create_raw_texture(
    device: &wgpu::Device,
    size: (u32, u32),
    format: PixelFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ouro-raw-backdrop"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: raw_texture_format(format),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Allocate a normalised sRGB backdrop texture (`BACKDROP_FORMAT`) and its default view.
#[must_use]
pub(crate) fn create_backdrop_texture(
    device: &wgpu::Device,
    size: (u32, u32),
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ouro-backdrop"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: BACKDROP_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Encode a clear-only render pass on `backdrop_view` to populate a synthetic backdrop with
/// zero CPU upload (`CORE-001` §"Backdrop" step 6, N2).
pub fn encode_synthetic_clear(
    encoder: &mut wgpu::CommandEncoder,
    backdrop_view: &wgpu::TextureView,
    clear_color: wgpu::Color,
) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ouro-synthetic-backdrop-clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: backdrop_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear_color),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Create a [`GpuLookState`] inside [`gpu::scoped`] and immediately run its offscreen
/// look-validation frame (`CORE-001` §"Device, adapter and errors").
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_and_validate_look(
    gpu_ctx: &Gpu,
    format: wgpu::TextureFormat,
    look_creates: &mut u64,
    effective_look: LookId,
    backdrop_view: &wgpu::TextureView,
    size_px: (u32, u32),
    scale: f32,
    scene: &GlassScene,
    synthetic_clear: Option<wgpu::Color>,
) -> Result<GpuLookState, RenderError> {
    *look_creates = look_creates.saturating_add(1);
    let created_res = gpu::scoped(&gpu_ctx.device, || {
        #[cfg(feature = "fault-injection")]
        if crate::fault::active_fault() == crate::config::DevFault::LookPipeline {
            crate::fault::inject_look_pipeline_error(&gpu_ctx.device);
        }
        GpuLookState::new(effective_look, gpu_ctx, format)
    });
    let mut look = match created_res {
        Ok(Ok(look)) => look,
        Ok(Err(render_err)) => return Err(render_err),
        Err(gpu_err) => {
            error!(
                adapter.name = %gpu_ctx.info.name,
                adapter.vendor = gpu_ctx.info.vendor,
                adapter.device_type = ?gpu_ctx.info.device_type,
                adapter.backend = ?gpu_ctx.info.backend,
                adapter.driver = %gpu_ctx.info.driver,
                look = effective_look.as_str(),
                error = %gpu_err,
                error.class = "immediate",
                "GPU look creation failed inside scoped error check; falling back to solid"
            );
            return Err(RenderError::from(gpu_err));
        }
    };

    validate_look_frame(
        gpu_ctx,
        &mut look,
        format,
        backdrop_view,
        size_px,
        scale,
        scene,
        synthetic_clear,
    )?;

    Ok(look)
}

/// Run an offscreen look-validation frame for `look` inside [`gpu::scoped`], isolating
/// deterministic encode errors to `solid` before any visible frame (`CORE-001` §"Device,
/// adapter and errors").
///
/// When `synthetic_clear` is `Some(color)`, the encoder first runs a clear-only pass on
/// `backdrop_view` (pre-warm path, zero CPU upload). The command buffer is submitted ONLY if
/// `gpu::scoped` returns `Ok`.
#[allow(clippy::too_many_arguments)]
pub fn validate_look_frame(
    gpu_ctx: &Gpu,
    look: &mut GpuLookState,
    target_format: wgpu::TextureFormat,
    backdrop_view: &wgpu::TextureView,
    size_px: (u32, u32),
    scale: f32,
    scene: &GlassScene,
    synthetic_clear: Option<wgpu::Color>,
) -> Result<(), GpuError> {
    if size_px.0 == 0 || size_px.1 == 0 {
        return Ok(());
    }

    let look_name = look.id().as_str();
    let frame_input = FrameInput {
        backdrop: backdrop_view,
        size_px,
        scale,
        content_changed: true,
    };

    let prepare_res = gpu::scoped(&gpu_ctx.device, || {
        look.prepare(gpu_ctx, &frame_input, scene)
    })?;
    if let Err(err) = prepare_res {
        return Err(GpuError::validation(err.to_string()));
    }

    let cmd = gpu::scoped(&gpu_ctx.device, || {
        let offscreen = gpu_ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ouro-look-validation-target"),
            size: wgpu::Extent3d {
                width: size_px.0,
                height: size_px.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let offscreen_view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = gpu_ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ouro-look-validation"),
            });

        if let Some(clear_color) = synthetic_clear {
            encode_synthetic_clear(&mut encoder, backdrop_view, clear_color);
        }

        look.encode(gpu_ctx, &mut encoder, &offscreen_view, &frame_input, scene);

        #[cfg(feature = "fault-injection")]
        if crate::fault::active_fault() == crate::config::DevFault::LookEncode {
            crate::fault::inject_incompatible_encode_error(
                &gpu_ctx.device,
                &mut encoder,
                &offscreen_view,
                target_format,
                "ouro-fault-look-encode",
            );
        }

        encoder.finish()
    });

    match cmd {
        Ok(command_buffer) => {
            gpu_ctx.queue.submit(Some(command_buffer));
            debug!(
                look = look_name,
                size_px = ?size_px,
                synthetic = synthetic_clear.is_some(),
                "look-validation frame succeeded"
            );
            Ok(())
        }
        Err(err) => {
            error!(
                adapter.name = %gpu_ctx.info.name,
                adapter.vendor = gpu_ctx.info.vendor,
                adapter.device_type = ?gpu_ctx.info.device_type,
                adapter.backend = ?gpu_ctx.info.backend,
                adapter.driver = %gpu_ctx.info.driver,
                look = look_name,
                error = %err,
                error.class = "encode-validation",
                "look-validation frame failed; isolating look to solid"
            );
            Err(err)
        }
    }
}
