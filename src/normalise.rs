//! Single-pass WGSL backdrop normaliser (`CORE-001` §"Backdrop").
//!
//! Converts a raw capture texture (`Bgra8UnormSrgb` or `Rgba8UnormSrgb`) into an opaque
//! `Rgba8UnormSrgb` backdrop texture of the exact target physical size:
//! - forces alpha = 1.0 (the X byte of `XRGB`/`XBGR` captures is undefined),
//! - applies 0/90/180/270° counter-clockwise rotation and `flip_y`,
//! - bilinear-resamples fractional/mismatched captures to target physical size,
//! - composites the optional [`BaseTint`] rounded-rect SDF in sRGB-encoded space.

use core::fmt;

use ouro_capture::{Captured, PhysicalRect, PixelFormat, Transform};
use tracing::debug;

use crate::surface::BaseTint;

/// Embedded WGSL source for the normalise pass (`src/normalise.wgsl`).
pub const NORMALISE_WGSL: &str = include_str!("normalise.wgsl");

/// Exact uniform buffer size in bytes (`5 * vec4<f32> = 80` bytes).
pub const UNIFORM_BYTE_SIZE: usize = 80;

/// Normalised backdrop output format required by `liquid-rust` (`Rgba8UnormSrgb`).
pub const BACKDROP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Inverse 2D UV affine transform mapping destination UV `(du, dv)` to source UV `(su, sv)`.
///
/// `su = row_x[0] * du + row_x[1] * dv + row_x[2]`
/// `sv = row_y[0] * du + row_y[1] * dv + row_y[2]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvTransform {
    /// First row `(m00, m01, tx)`.
    pub row_x: [f32; 3],
    /// Second row `(m10, m11, ty)`.
    pub row_y: [f32; 3],
}

/// Compute the inverse UV affine transform for a capture [`Transform`].
///
/// Applies inverse CCW rotation (`0`, `90`, `180`, `270` degrees) followed by inverse `flip_y`
/// so destination UV `(du, dv)` samples the upright source pixel.
///
/// ```
/// use ouro_capture::Transform;
/// use ouro_render::normalise::{apply_uv_transform, normalise_uv_transform};
///
/// let t = normalise_uv_transform(Transform { rotate_deg: 90, flip_y: false });
/// let (su, sv) = apply_uv_transform(t, 0.2, 0.1);
/// assert!((su - 0.9).abs() < 1e-5 && (sv - 0.2).abs() < 1e-5);
/// ```
#[must_use]
pub const fn normalise_uv_transform(transform: Transform) -> UvTransform {
    let (row_x, mut row_y) = match transform.rotate_deg % 360 {
        90 => ([0.0, -1.0, 1.0], [1.0, 0.0, 0.0]),
        180 => ([-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]),
        270 => ([0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]),
        _ => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    };
    if transform.flip_y {
        row_y = [-row_y[0], -row_y[1], 1.0 - row_y[2]];
    }
    UvTransform { row_x, row_y }
}

/// Evaluate a [`UvTransform`] at destination UV `(du, dv)`.
#[must_use]
pub fn apply_uv_transform(t: UvTransform, du: f32, dv: f32) -> (f32, f32) {
    let su = t.row_x[0] * du + t.row_x[1] * dv + t.row_x[2];
    let sv = t.row_y[0] * du + t.row_y[1] * dv + t.row_y[2];
    (su, sv)
}

/// Map a capture [`PixelFormat`] to the corresponding sRGB `wgpu::TextureFormat` for the
/// persistent raw texture (`CORE-001` §"Backdrop" step 3).
///
/// ```
/// use ouro_capture::PixelFormat;
/// use ouro_render::normalise::raw_texture_format;
///
/// assert_eq!(raw_texture_format(PixelFormat::Bgrx8), wgpu::TextureFormat::Bgra8UnormSrgb);
/// assert_eq!(raw_texture_format(PixelFormat::Rgbx8), wgpu::TextureFormat::Rgba8UnormSrgb);
/// ```
#[must_use]
pub const fn raw_texture_format(format: PixelFormat) -> wgpu::TextureFormat {
    match format {
        PixelFormat::Bgra8 | PixelFormat::Bgrx8 => wgpu::TextureFormat::Bgra8UnormSrgb,
        PixelFormat::Rgba8 | PixelFormat::Rgbx8 => wgpu::TextureFormat::Rgba8UnormSrgb,
    }
}

/// Decide whether the normalise pass must run on this frame (`CORE-001` §"Backdrop" step 4).
///
/// Returns `true` if a new capture was uploaded, the backdrop target size changed, the
/// [`BaseTint`] changed, or `scale` changed while a [`BaseTint`] is active.
///
/// ```
/// use ouro_render::normalise::needs_renormalise;
///
/// assert!(!needs_renormalise(false, Some((800, 600)), (800, 600), None, None, 2.0, 2.0));
/// assert!(needs_renormalise(true, Some((800, 600)), (800, 600), None, None, 2.0, 2.0));
/// ```
#[must_use]
pub fn needs_renormalise(
    capture_uploaded: bool,
    current_backdrop_size: Option<(u32, u32)>,
    target_size_px: (u32, u32),
    prev_base_tint: Option<BaseTint>,
    next_base_tint: Option<BaseTint>,
    prev_scale: f32,
    next_scale: f32,
) -> bool {
    if capture_uploaded {
        return true;
    }
    if current_backdrop_size != Some(target_size_px) {
        return true;
    }
    if prev_base_tint != next_base_tint {
        return true;
    }
    if next_base_tint.is_some() && (prev_scale - next_scale).abs() > f32::EPSILON {
        return true;
    }
    false
}

/// CPU-side uniform data for [`NormalisePass`], serialised to [`UNIFORM_BYTE_SIZE`] bytes
/// with zero `unsafe`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormaliseUniforms {
    uv_x: [f32; 4],
    uv_y: [f32; 4],
    tint_rect: [f32; 4],
    tint_color: [f32; 4],
    params: [f32; 4],
}

impl NormaliseUniforms {
    /// Build [`NormaliseUniforms`] from the capture [`Transform`], optional [`BaseTint`],
    /// and surface scale factor.
    ///
    /// ```
    /// use ouro_capture::Transform;
    /// use ouro_render::normalise::{NormaliseUniforms, UNIFORM_BYTE_SIZE};
    ///
    /// let u = NormaliseUniforms::new(Transform::IDENTITY, None, 2.0);
    /// assert_eq!(u.to_bytes().len(), UNIFORM_BYTE_SIZE);
    /// ```
    #[must_use]
    pub fn new(transform: Transform, base_tint: Option<BaseTint>, scale: f32) -> Self {
        let uv = normalise_uv_transform(transform);
        let (tint_rect, tint_color, tint_radius, tint_enabled) = match base_tint {
            Some(tint) => (
                [tint.rect.x, tint.rect.y, tint.rect.width, tint.rect.height],
                [tint.color.r, tint.color.g, tint.color.b, tint.color.a],
                tint.radius,
                1.0_f32,
            ),
            None => ([0.0; 4], [0.0; 4], 0.0_f32, 0.0_f32),
        };
        Self {
            uv_x: [uv.row_x[0], uv.row_x[1], uv.row_x[2], 0.0],
            uv_y: [uv.row_y[0], uv.row_y[1], uv.row_y[2], 0.0],
            tint_rect,
            tint_color,
            params: [tint_radius, scale, tint_enabled, 0.0],
        }
    }

    /// Pack into little-endian bytes matching the WGSL `NormaliseUniforms` struct layout.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; UNIFORM_BYTE_SIZE] {
        let floats: [f32; 20] = [
            self.uv_x[0],
            self.uv_x[1],
            self.uv_x[2],
            self.uv_x[3],
            self.uv_y[0],
            self.uv_y[1],
            self.uv_y[2],
            self.uv_y[3],
            self.tint_rect[0],
            self.tint_rect[1],
            self.tint_rect[2],
            self.tint_rect[3],
            self.tint_color[0],
            self.tint_color[1],
            self.tint_color[2],
            self.tint_color[3],
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
        ];
        let mut out = [0_u8; UNIFORM_BYTE_SIZE];
        for (i, &val) in floats.iter().enumerate() {
            let le = val.to_le_bytes();
            let base = i * 4;
            if let Some(dst) = out.get_mut(base..base + 4) {
                dst.copy_from_slice(&le);
            }
        }
        out
    }
}

/// Upload merged damage rectangles of `frame` into `raw_texture` (whose dimensions are
/// `(frame.src.w, frame.src.h)`) using `Queue::write_texture`.
///
/// When `force_full` is `true` (first upload, size/format change), uploads the entire `src`
/// sub-rectangle in one call. Returns total uploaded bytes.
pub fn upload_damage_rects(
    queue: &wgpu::Queue,
    raw_texture: &wgpu::Texture,
    frame: &mut Captured,
    force_full: bool,
) -> usize {
    let stride = frame.lease.stride();
    let bytes = frame.lease.bytes();
    let bpp = frame.format.bytes_per_pixel();
    let src = frame.src;
    if src.is_empty() || stride == 0 {
        return 0;
    }

    let full_rect = [PhysicalRect {
        x: 0,
        y: 0,
        w: src.w,
        h: src.h,
    }];
    let rects: &[PhysicalRect] = if force_full || frame.damage.as_slice().is_empty() {
        &full_rect
    } else {
        frame.damage.as_slice()
    };

    let mut total_bytes = 0_usize;
    for &rect in rects {
        if rect.is_empty() || rect.x >= src.w || rect.y >= src.h {
            continue;
        }
        let w = rect.w.min(src.w.saturating_sub(rect.x));
        let h = rect.h.min(src.h.saturating_sub(rect.y));
        if w == 0 || h == 0 {
            continue;
        }
        let buf_x = src.x.saturating_add(rect.x);
        let buf_y = src.y.saturating_add(rect.y);
        let offset = (buf_y as usize)
            .saturating_mul(stride as usize)
            .saturating_add((buf_x as usize).saturating_mul(bpp as usize));
        let row_bytes = (w as usize).saturating_mul(bpp as usize);
        let required_end = offset
            .saturating_add((h.saturating_sub(1) as usize).saturating_mul(stride as usize))
            .saturating_add(row_bytes);
        if required_end > bytes.len() {
            debug!(
                offset,
                required_end,
                buf_len = bytes.len(),
                "skipping out-of-bounds damage rect in capture lease"
            );
            continue;
        }
        let Some(slice) = bytes.get(offset..required_end) else {
            continue;
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: raw_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: rect.x,
                    y: rect.y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            slice,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        total_bytes = total_bytes.saturating_add(row_bytes.saturating_mul(h as usize));
    }
    total_bytes
}

/// Compiled GPU render pipeline and sampler for the single-pass backdrop normaliser.
pub struct NormalisePass {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl fmt::Debug for NormalisePass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NormalisePass").finish_non_exhaustive()
    }
}

impl NormalisePass {
    /// Compile the normalise WGSL shader and pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ouro-normalise shader"),
            source: wgpu::ShaderSource::Wgsl(NORMALISE_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ouro-normalise bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(UNIFORM_BYTE_SIZE as u64),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ouro-normalise layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ouro-normalise pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_full"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_normalise"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: BACKDROP_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ouro-normalise linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        Self {
            pipeline,
            bind_group_layout,
            sampler,
        }
    }

    /// Allocate a per-surface uniform buffer sized for [`NormaliseUniforms`].
    #[must_use]
    pub fn create_uniform_buffer(&self, device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ouro-normalise uniforms"),
            size: UNIFORM_BYTE_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Create a bind group binding `raw_view` and `uniform_buffer` for this pass.
    #[must_use]
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        raw_view: &wgpu::TextureView,
        uniform_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ouro-normalise bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode the full-screen triangle normalise pass into `encoder`, writing `target`.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        bind_group: &wgpu::BindGroup,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ouro-normalise"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }
}
