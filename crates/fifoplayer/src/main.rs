mod debug;
mod playback;

use backend_wgpu::sink::{InlineSink, TargetAspect};
use clap::Parser;
use recko::system::{GC, WII};
use repose_core::{Modifier, PaintCallbackInfo, View};
use repose_render_wgpu::{Callback, CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use repose_ui::{Embedded, ViewExt};
use std::path::PathBuf;

use crate::playback::{Playback, PlayerSink};

#[derive(Parser)]
#[command(about = "FIFO player (compatible with Dolphin)")]
struct Args {
    /// Path to the .dff FIFO log
    file: PathBuf,

    /// First frame of the playback range
    #[arg(long, default_value_t = 0)]
    start: usize,

    /// Last frame of the playback range (inclusive, default: last)
    #[arg(long)]
    end: Option<usize>,

    /// Play the range once instead of looping (windowed mode)
    #[arg(long)]
    once: bool,

    /// Headless: play up to --end once, write the presented XFB as PNG, exit
    #[arg(long)]
    screenshot: Option<PathBuf>,

    /// Headless: dump the decoded texture cache as PNGs into this directory
    /// after playback
    #[arg(long)]
    dump_textures: Option<PathBuf>,

    /// Display aspect ratio: auto (16:9 Wii / 4:3 GC), 4:3, 16:9, stretch
    #[arg(long, default_value = "auto")]
    aspect: String,

    /// Open the FIFO debugger (stepping, disassembly, editing). With
    /// --screenshot, replays through the stepping engine headlessly instead.
    #[arg(long)]
    debug: bool,
}

fn main() {
    if tracing::level_filters::STATIC_MAX_LEVEL != tracing::level_filters::LevelFilter::OFF {
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"))
            .add_directive("wgpu_core=warn".parse().unwrap())
            .add_directive("wgpu_hal=warn".parse().unwrap())
            .add_directive("naga=warn".parse().unwrap());
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .without_time()
            .init();
    }

    let args = Args::parse();

    let mut file = console_formats::gc::dff::DffFile::load(&args.file).unwrap_or_else(|e| {
        eprintln!("failed to load {}: {e}", args.file.display());
        std::process::exit(1);
    });

    if file.frames.is_empty() {
        eprintln!("{}: no frames", args.file.display());
        std::process::exit(1);
    }

    for frame in &mut file.frames {
        frame.memory_updates.sort_by_key(|u| u.fifo_position);
    }

    eprintln!(
        "{}: {} [{}] {} frames",
        args.file.display(),
        file.game_id,
        if file.is_wii { "Wii" } else { "GC" },
        file.frames.len(),
    );

    if file.is_wii {
        self::run::<WII>(file, args);
    } else {
        self::run::<GC>(file, args);
    }
}

fn run<const SYSTEM: recko::SystemId>(file: console_formats::gc::dff::DffFile, args: Args) {
    let last = file.frames.len() - 1;
    let start = args.start.min(last);
    let end = args.end.unwrap_or(last).clamp(start, last);
    let aspect = TargetAspect::from_arg(&args.aspect, file.is_wii);

    if args.debug {
        if let Some(ref out) = args.screenshot {
            debug::ui::run_headless::<SYSTEM>(file, args.file, start, end, out, aspect);
        } else {
            debug::ui::run_debug::<SYSTEM>(file, args.file, start, end);
        }
    } else if let Some(ref out) = args.screenshot {
        self::run_headless::<SYSTEM>(&file, start, end, out, args.dump_textures.as_deref(), aspect);
    } else {
        self::run_windowed::<SYSTEM>(file, start, end, args.once, aspect);
    }
}

pub(crate) fn init_wgpu() -> (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no compatible wgpu adapter");

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .expect("failed to acquire wgpu device");

    (instance, adapter, device, queue)
}

fn run_headless<const SYSTEM: recko::SystemId>(
    file: &console_formats::gc::dff::DffFile,
    start: usize,
    end: usize,
    out: &PathBuf,
    dump_textures: Option<&std::path::Path>,
    aspect: TargetAspect,
) {
    let (_instance, _adapter, device, queue) = self::init_wgpu();

    let (gx, sink) = InlineSink::new(device.clone(), queue.clone(), wgpu::TextureFormat::Rgba8Unorm);
    let mut sink = PlayerSink::new(Box::new(sink));

    let mut playback = Playback::<SYSTEM>::new();
    playback.load_state(file, &mut sink);

    let mut presented = 0usize;

    for frame in &file.frames[start..=end] {
        if playback.play_frame(frame, &mut sink) {
            presented += 1;
        }
    }

    eprintln!("played frames {start}..={end}, {presented} presents");

    if let Some(dir) = dump_textures {
        use recko::host::RenderSink;
        sink.exec(recko::host::GxAction::DumpTextures { dir: dir.to_path_buf() });
    }

    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    let g = gx.lock().unwrap();
    let captured = backend_wgpu::capture::capture_texture(&device, &queue, &g.xfb_texture)
        .expect("XFB capture failed")
        .with_aspect(aspect);
    backend_wgpu::capture::write_png(out, captured, true).expect("failed to write PNG");
    eprintln!("wrote {}", out.display());
}

struct Windowed<const SYSTEM: recko::SystemId> {
    file: console_formats::gc::dff::DffFile,
    playback: Playback<SYSTEM>,
    sink: Option<PlayerSink>,
    renderer: Option<backend_wgpu::sink::Renderer>,
    target_aspect: TargetAspect,
    start: usize,
    end: usize,
    once: bool,
    frame_idx: usize,
    finished: bool,
}

impl<const SYSTEM: recko::SystemId> Windowed<SYSTEM> {
    fn start(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) {
        if self.renderer.is_some() {
            return;
        }

        let (renderer, sink) = backend_wgpu::sink::Renderer::new(device.clone(), queue.clone(), format, self.target_aspect, 1);
        let mut sink = PlayerSink::new(Box::new(sink));
        self.playback.load_state(&self.file, &mut sink);

        self.sink = Some(sink);
        self.renderer = Some(renderer);
    }

    fn step(&mut self) {
        if self.finished {
            return;
        }

        let Some(sink) = self.sink.as_mut() else {
            return;
        };

        self.playback.play_frame(&self.file.frames[self.frame_idx], sink);

        if self.frame_idx >= self.end {
            if self.once {
                self.finished = true;
            } else {
                self.frame_idx = self.start;
                self.playback.load_state(&self.file, self.sink.as_mut().unwrap());
            }
        } else {
            self.frame_idx += 1;
        }
    }
}

struct PlayerView<const SYSTEM: recko::SystemId> {
    state: std::sync::Arc<std::sync::Mutex<Windowed<SYSTEM>>>,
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

struct PlayerGpu {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
}

impl<const SYSTEM: recko::SystemId> WgpuCallback for PlayerView<SYSTEM> {
    fn resource_key(&self) -> Option<&str> {
        Some("recko.fifoplayer")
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
            .get::<PlayerGpu>()
            .is_none_or(|gpu| gpu.size != size || gpu.format != format || gpu.samples != samples);
        if stale {
            resources.insert(build_blit_gpu(device, size, format, samples));
        }

        let mut state = self.state.lock().unwrap();
        state.start(device, queue, format);
        state.step();

        if let Some(gpu) = resources.get::<PlayerGpu>()
            && let Some(renderer) = &state.renderer
        {
            renderer.blit_into_encoder(encoder, &gpu.view, (size[0], size[1]), wgpu::LoadOp::Clear(wgpu::Color::BLACK));
        }

        let running = !state.finished;
        drop(state);

        if running {
            repose_core::request_frame_globally();
        }

        Vec::new()
    }

    fn paint(&self, info: PaintCallbackInfo, render_pass: &mut CallbackRenderPass<'_, '_>, resources: &CallbackResources) {
        let Some(gpu) = resources.get::<PlayerGpu>() else {
            return;
        };
        let viewport = info.viewport;
        render_pass.set_viewport(viewport.x, viewport.y, viewport.w.max(1.0), viewport.h.max(1.0), 0.0, 1.0);
        render_pass.set_pipeline(&gpu.pipeline);
        render_pass.set_bind_group(0, &gpu.bind, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

fn build_blit_gpu(device: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat, samples: u32) -> PlayerGpu {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("recko_fifoplayer_target"),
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
        label: Some("recko_fifoplayer_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("recko_fifoplayer_blit_layout"),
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
        label: Some("recko_fifoplayer_blit_bind"),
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
        label: Some("recko_fifoplayer_blit"),
        source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("recko_fifoplayer_blit_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_fifoplayer_blit"),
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

    PlayerGpu {
        _texture: texture,
        view,
        bind,
        pipeline,
        size,
        format,
        samples,
    }
}

fn run_windowed<const SYSTEM: recko::SystemId>(
    file: console_formats::gc::dff::DffFile,
    start: usize,
    end: usize,
    once: bool,
    target_aspect: TargetAspect,
) {
    let state = std::sync::Arc::new(std::sync::Mutex::new(Windowed::<SYSTEM> {
        file,
        playback: Playback::new(),
        sink: None,
        renderer: None,
        target_aspect,
        start,
        end,
        once,
        frame_idx: start,
        finished: false,
    }));

    let config = repose_platform::AppConfig {
        common: Default::default(),
        window_title: "Recko - FIFO Player".into(),
        window_size: initial_window_size(target_aspect),
        fullscreen: false,
        enable_inspector: false,
    };

    let view = state.clone();
    run_repose_app(
        move |_sched, _rc| {
            repose_ui::Box(Modifier::new().fill_max_size()).child(Embedded(
                Modifier::new().fill_max_size(),
                Callback::new(PlayerView { state: view.clone() }),
            ))
        },
        config,
    );
}

fn run_repose_app(root: impl FnMut(&mut repose_core::runtime::Scheduler, &repose_core::RenderContext) -> View + 'static, config: repose_platform::AppConfig) {
    repose_platform::run_desktop_app_with_config(root, config).expect("failed to run the Repose app");
}

/// Pick a sensible initial window size for the given target aspect.
fn initial_window_size(target_aspect: TargetAspect) -> (u32, u32) {
    match target_aspect {
        TargetAspect::Stretch => (1280, 720),
        TargetAspect::Ratio(ar) => {
            let h: u32 = 720;
            let w = ((h as f32) * ar).round() as u32;
            (w, h)
        }
    }
}
