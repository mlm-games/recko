use std::collections::HashSet;
use std::sync::Arc;

use repose_core::input::{PhysicalKey, PointerButton};
use repose_core::runtime::Scheduler;
use repose_core::{Modifier, PaintCallbackInfo, View};
use repose_render_wgpu::{Callback, CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use repose_ui::Embedded;

use crate::keybinds::Hotkey;
use crate::player::state::PlayerState;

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

/// The emulator frame as a Repose paint callback: the emulator renders through
/// the same wgpu device Repose uses, into an offscreen target this view blits.
pub struct GameView {
    pub state: Arc<PlayerState>,
}

impl GameView {
    pub fn view(state: Arc<PlayerState>) -> View {
        Embedded(Modifier::new().fill_max_size(), Callback::new(Self { state }))
    }
}

impl WgpuCallback for GameView {
    fn resource_key(&self) -> Option<&str> {
        Some("recko.player")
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
            resources.insert(self::build_gpu(device, size, format, samples));
        }

        PlayerState::start_boot(&self.state, device, queue, format);
        if let Some(gpu) = resources.get::<GameViewGpu>() {
            self.state.blit(
                encoder,
                &gpu.view,
                (size[0], size[1]),
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            );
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
        label: Some("recko_player_target"),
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
        label: Some("recko_player_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("recko_player_blit_layout"),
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
        label: Some("recko_player_blit_bind"),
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
        label: Some("recko_player_blit"),
        source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("recko_player_blit_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_player_blit"),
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

/// Edge-detected keyboard and mouse input for the emulator, read from
/// Repose's per-frame scheduler state instead of iced subscription events.
#[derive(Default)]
pub struct GameInput {
    held: HashSet<PhysicalKey>,
    primary: bool,
    secondary: bool,
}

impl GameInput {
    /// Feed this frame's held keys and pointer buttons to the player. Hotkeys
    /// are handed to `on_hotkey`; everything else drives the emulated pad.
    pub fn sync(&mut self, state: &PlayerState, sched: &Scheduler, mut on_hotkey: impl FnMut(Hotkey)) {
        for &key in sched.held_keys.difference(&self.held) {
            match state.hotkey(key) {
                Some(hotkey) => on_hotkey(hotkey),
                None => state.handle_keyboard(key, true),
            }
        }
        for &key in self.held.difference(&sched.held_keys) {
            state.handle_keyboard(key, false);
        }
        self.held.clone_from(&sched.held_keys);

        if sched.mouse_primary != self.primary {
            self.primary = sched.mouse_primary;
            state.handle_mouse_button(PointerButton::Primary, self.primary);
        }
        if sched.mouse_secondary != self.secondary {
            self.secondary = sched.mouse_secondary;
            state.handle_mouse_button(PointerButton::Secondary, self.secondary);
        }
    }
}
