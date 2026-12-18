use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use backend_wgpu::capture;
use backend_wgpu::sink::{Renderer, TargetAspect, ThreadedSink};
use repose_core::{Modifier, PaintCallbackInfo, View};
use repose_render_wgpu::{Callback, CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use repose_ui::Embedded;

pub const CAPTURE_NONE: u8 = 0;
pub const CAPTURE_GAME: u8 = 1;
pub const CAPTURE_FULL: u8 = 2;
#[cfg(feature = "renderdoc-capture")]
pub const CAPTURE_RENDERDOC: u8 = 3;

/// GPU state shared between the debugger shell and the XFB paint callback.
/// The renderer is created lazily from the Repose device in `prepare`, and the
/// matching emulator sink is handed back to the shell on the next frame.
pub struct SharedRender {
    pub renderer: Mutex<Option<Renderer>>,
    pub pending_sink: Mutex<Option<ThreadedSink>>,
    pub target_aspect: TargetAspect,
    pub upscale: u32,
    pub capture: AtomicU8,
}

impl SharedRender {
    pub fn new(target_aspect: TargetAspect, upscale: u32) -> Self {
        Self {
            renderer: Mutex::new(None),
            pending_sink: Mutex::new(None),
            target_aspect,
            upscale,
            capture: AtomicU8::new(CAPTURE_NONE),
        }
    }

    pub fn request_capture(&self, kind: u8) {
        self.capture.store(kind, Ordering::Relaxed);
    }
}

const BLIT_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[index];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_smp, in.uv);
}
"#;

struct GameViewGpu {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
}

pub struct GameView {
    shared: Arc<SharedRender>,
}

impl GameView {
    pub fn view(shared: Arc<SharedRender>) -> View {
        Embedded(Modifier::new().fill_max_size(), Callback::new(Self { shared }))
    }
}

impl WgpuCallback for GameView {
    fn resource_key(&self) -> Option<&str> {
        Some("recko.debugger")
    }

    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let size = [screen.size_in_pixels[0].max(1), screen.size_in_pixels[1].max(1)];
        let format = screen.target_format;
        let samples = screen.sample_count.max(1);
        let stale = resources
            .get::<GameViewGpu>()
            .is_none_or(|gpu| gpu.size != size || gpu.format != format || gpu.samples != samples);
        if stale {
            resources.insert(build_gpu(device, size, format, samples));
        }

        let mut slot = self.shared.renderer.lock().unwrap();
        if slot.is_none() {
            let (renderer, sink) = Renderer::new(
                device.clone(),
                queue.clone(),
                format,
                self.shared.target_aspect,
                self.shared.upscale,
            );
            renderer.set_frame_ready_callback(|_| repose_core::request_frame_globally());
            *self.shared.pending_sink.lock().unwrap() = Some(sink);
            *slot = Some(renderer);
        }

        if let Some(renderer) = slot.as_ref() {
            if let Some(gpu) = resources.get::<GameViewGpu>() {
                renderer.blit_into_encoder(
                    encoder,
                    &gpu.view,
                    (size[0], size[1]),
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                );
            }

            match self.shared.capture.swap(CAPTURE_NONE, Ordering::Relaxed) {
                CAPTURE_NONE => {}
                #[cfg(feature = "renderdoc-capture")]
                CAPTURE_RENDERDOC => renderer.capture_next_renderdoc_emulated_frame(),
                _ => {
                    if let Some(captured) = renderer.capture_xfb() {
                        capture::save_png_async(capture::timestamped_path("game"), captured, true);
                    }
                }
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        info: PaintCallbackInfo,
        render_pass: &mut CallbackRenderPass<'_, '_>,
        resources: &CallbackResources,
    ) {
        let Some(gpu) = resources.get::<GameViewGpu>() else {
            return;
        };
        let viewport = info.viewport;
        render_pass.set_viewport(
            viewport.x,
            viewport.y,
            viewport.w.max(1.0),
            viewport.h.max(1.0),
            0.0,
            1.0,
        );
        render_pass.set_pipeline(&gpu.pipeline);
        render_pass.set_bind_group(0, &gpu.bind, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

fn build_gpu(device: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat, samples: u32) -> GameViewGpu {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("recko_debugger_target"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("recko_debugger_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("recko_debugger_blit_layout"),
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
        ],
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("recko_debugger_blit_bind"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("recko_debugger_blit"),
        source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("recko_debugger_blit_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_debugger_blit"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        // The repose callback pass carries a depth-stencil attachment, and
        // the pipeline's format has to match it even when unused.
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    });

    GameViewGpu {
        _texture: texture,
        view,
        bind,
        pipeline,
        size,
        format,
        samples,
    }
}
