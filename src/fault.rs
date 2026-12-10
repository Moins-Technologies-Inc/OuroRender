//! Test-only GPU fault injection (`feature = "fault-injection"`, `CORE-001` acceptance 13).
//!
//! Never enabled in packaged builds. Exposes the process-wide `render.dev.fault` selector and
//! deterministic GPU defect injectors used to exercise `gpu::scoped`, look-validation frames,
//! `FrameCheck::finish`, `RunnerHooks::on_frame_error`, and device-lost handling.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::config::DevFault;

static ACTIVE_FAULT: AtomicU8 = AtomicU8::new(0);

const fn encode_fault(fault: DevFault) -> u8 {
    match fault {
        DevFault::None => 0,
        DevFault::LookPipeline => 1,
        DevFault::LookEncode => 2,
        DevFault::LookEncodeLive => 3,
        DevFault::LookLiveCreate => 4,
        DevFault::RunnerEncode => 5,
        DevFault::DeviceDestroy => 6,
    }
}

const fn decode_fault(raw: u8) -> DevFault {
    match raw {
        1 => DevFault::LookPipeline,
        2 => DevFault::LookEncode,
        3 => DevFault::LookEncodeLive,
        4 => DevFault::LookLiveCreate,
        5 => DevFault::RunnerEncode,
        6 => DevFault::DeviceDestroy,
        _ => DevFault::None,
    }
}

/// Set the process-wide injected [`DevFault`].
///
/// ```
/// use ouro_render::config::DevFault;
/// use ouro_render::fault::{active_fault, clear_fault, set_fault};
///
/// set_fault(DevFault::LookPipeline);
/// assert_eq!(active_fault(), DevFault::LookPipeline);
/// clear_fault();
/// assert_eq!(active_fault(), DevFault::None);
/// ```
pub fn set_fault(fault: DevFault) {
    ACTIVE_FAULT.store(encode_fault(fault), Ordering::Release);
}

/// Clear any active injected [`DevFault`] (restores [`DevFault::None`]).
pub fn clear_fault() {
    set_fault(DevFault::None);
}

/// Read the currently active [`DevFault`].
#[must_use]
pub fn active_fault() -> DevFault {
    decode_fault(ACTIVE_FAULT.load(Ordering::Acquire))
}

/// RAII guard that activates a [`DevFault`] and restores the previous fault on drop.
///
/// ```
/// use ouro_render::config::DevFault;
/// use ouro_render::fault::{DevFaultGuard, active_fault};
///
/// assert_eq!(active_fault(), DevFault::None);
/// {
///     let _g = DevFaultGuard::new(DevFault::LookEncode);
///     assert_eq!(active_fault(), DevFault::LookEncode);
/// }
/// assert_eq!(active_fault(), DevFault::None);
/// ```
#[derive(Debug)]
pub struct DevFaultGuard {
    prev: DevFault,
}

impl DevFaultGuard {
    /// Activate `fault` until this guard is dropped.
    #[must_use]
    pub fn new(fault: DevFault) -> Self {
        let prev = decode_fault(ACTIVE_FAULT.swap(encode_fault(fault), Ordering::AcqRel));
        Self { prev }
    }
}

impl Drop for DevFaultGuard {
    fn drop(&mut self) {
        set_fault(self.prev);
    }
}

/// Trigger an immediate `wgpu` validation error during look pipeline creation (`13a`).
pub fn inject_look_pipeline_error(device: &wgpu::Device) {
    let bad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ouro-fault-look-pipeline"),
        source: wgpu::ShaderSource::Wgsl("invalid wgsl syntax @@@".into()),
    });
    let _pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ouro-fault-look-pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &bad_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: None,
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
}

/// Encode a render pass with an incompatible attachment format into `encoder` so
/// `CommandEncoder::finish` raises a `wgpu` validation error (`13b`, `13c`, `13d`, `13e`).
pub fn inject_incompatible_encode_error(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    target_format: wgpu::TextureFormat,
    label: &'static str,
) {
    let incompatible = if target_format == wgpu::TextureFormat::Rgba16Float {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba16Float
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { \
             return vec4<f32>(0.0, 0.0, 0.0, 1.0); } \
             @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: incompatible,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..1);
}

/// Compute an oversized frame size `(2 * max_texture_dimension_2d + 2, 64)` so `liquid-rust`'s
/// lazy `Pyramid::new` (`size.div_ceil(2)`) exceeds `max_texture_dimension_2d` and triggers a
/// `Device::create_texture` validation error with label `liquid-rust pyramid` (`13g`, `R3-2`).
#[must_use]
pub fn oversized_live_create_size(device: &wgpu::Device) -> (u32, u32) {
    let max_dim = device.limits().max_texture_dimension_2d;
    (max_dim.saturating_mul(2).saturating_add(2), 64)
}
