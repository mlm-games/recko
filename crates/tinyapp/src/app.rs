use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use backend_wgpu::capture;
use backend_wgpu::sink::{Renderer, TargetAspect};
use recko::HostInput;
use recko::fps::{self, FpsShared};
use recko::hollywood::starlet::hle::usb;
use recko::system::{System, SystemId};
use repose_core::input::PhysicalKey;
use repose_core::runtime::Scheduler;
use repose_core::{AlignItems, Color, JustifyContent, Modifier, PaintCallbackInfo, RenderContext, UnitExt, View};
use repose_render_wgpu::{Callback, CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use repose_ui::{Column, Embedded, Row, Text, TextStyle, ViewExt, ZStack};

use crate::SavestateRequests;

const NOTICE_TIMEOUT: Duration = Duration::from_secs(5);

pub struct Boot<const SYSTEM: SystemId> {
    pub emulator: System<SYSTEM>,
    pub input_config: hostinput::InputConfig,
    pub cache_game_id: Option<String>,
    pub fifo_record: Option<String>,
    pub savestate_path: std::path::PathBuf,
    pub throttle: bool,
}

pub struct Shared<const SYSTEM: SystemId> {
    pub input: Arc<Mutex<HostInput>>,
    pub start_gate: Arc<AtomicBool>,
    pub shutdown: Arc<AtomicBool>,
    pub notice: Mutex<Option<(Instant, String)>>,
    pub fps_shared: FpsShared,
    pub target_aspect: TargetAspect,
    pub upscale: u32,
    pub texture_pack: Option<(std::path::PathBuf, String)>,
    pub savestate_requests: Arc<SavestateRequests>,
    boot: Mutex<Option<Boot<SYSTEM>>>,
    renderer: Mutex<Option<Renderer>>,
    pub thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl<const SYSTEM: SystemId> Shared<SYSTEM> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input: Arc<Mutex<HostInput>>,
        start_gate: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        fps_shared: FpsShared,
        target_aspect: TargetAspect,
        upscale: u32,
        texture_pack: Option<(std::path::PathBuf, String)>,
        savestate_requests: Arc<SavestateRequests>,
        boot: Boot<SYSTEM>,
    ) -> Self {
        Self {
            input,
            start_gate,
            shutdown,
            notice: Mutex::new(None),
            fps_shared,
            target_aspect,
            upscale,
            texture_pack,
            savestate_requests,
            boot: Mutex::new(Some(boot)),
            renderer: Mutex::new(None),
            thread: Mutex::new(None),
        }
    }

    fn start(&self, device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) {
        let mut boot = self.boot.lock().unwrap();
        let Some(boot) = boot.take() else {
            return;
        };

        let (renderer, sink) = Renderer::new(
            device.clone(),
            queue.clone(),
            format,
            self.target_aspect,
            self.upscale,
        );
        if let Some((root, id)) = &self.texture_pack {
            sink.load_texture_pack(root, id);
        }
        renderer.set_frame_ready_callback(|_| repose_core::request_frame_globally());
        *self.renderer.lock().unwrap() = Some(renderer);

        let mut emulator = boot.emulator;
        emulator.render_sink = Box::new(sink);

        let input = self.input.clone();
        let start_gate = self.start_gate.clone();
        let shutdown = self.shutdown.clone();
        let savestate_requests = self.savestate_requests.clone();

        let handle = std::thread::Builder::new()
            .name("emu".into())
            .spawn(move || {
                crate::thread::emu_thread(
                    emulator,
                    input,
                    boot.input_config,
                    boot.cache_game_id,
                    boot.throttle,
                    start_gate,
                    shutdown,
                    boot.fifo_record,
                    boot.savestate_path,
                    savestate_requests,
                )
            })
            .expect("failed to spawn emulator thread");

        *self.thread.lock().unwrap() = Some(handle);
    }

    fn blit(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, size: (u32, u32)) {
        let renderer = self.renderer.lock().unwrap();
        if let Some(renderer) = renderer.as_ref() {
            renderer.blit_into_encoder(
                encoder,
                target,
                size,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            );
        }
    }

    fn screenshot(&self) {
        let captured = self
            .renderer
            .lock()
            .unwrap()
            .as_ref()
            .and_then(Renderer::capture_xfb);

        if let Some(captured) = captured {
            capture::save_png_async(capture::timestamped_path("game"), captured, true);
        }
    }
}

/// The emulator frame as a Repose paint callback: the emulator renders through
/// the same wgpu device Repose uses, into an offscreen target this view blits.
pub struct GameView<const SYSTEM: SystemId> {
    shared: Arc<Shared<SYSTEM>>,
}

impl<const SYSTEM: SystemId> GameView<SYSTEM> {
    pub fn view(shared: Arc<Shared<SYSTEM>>) -> View {
        Embedded(Modifier::new().fill_max_size(), Callback::new(Self { shared }))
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

impl<const SYSTEM: SystemId> WgpuCallback for GameView<SYSTEM> {
    fn resource_key(&self) -> Option<&str> {
        Some("recko.tinyapp")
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

        self.shared.start(device, queue, format);
        if let Some(gpu) = resources.get::<GameViewGpu>() {
            self.shared.blit(encoder, &gpu.view, (size[0], size[1]));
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
        label: Some("recko_tinyapp_target"),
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
        label: Some("recko_tinyapp_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("recko_tinyapp_blit_layout"),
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
        label: Some("recko_tinyapp_blit_bind"),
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
        label: Some("recko_tinyapp_blit"),
        source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("recko_tinyapp_blit_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_tinyapp_blit"),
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

pub fn root<const SYSTEM: SystemId>(
    shared: Arc<Shared<SYSTEM>>,
) -> impl FnMut(&mut Scheduler, &RenderContext) -> View + 'static {
    let mut held: HashSet<PhysicalKey> = HashSet::new();
    let mut primary = false;
    let mut secondary = false;

    move |sched, _ctx| {
        let waiting = !shared.start_gate.load(Ordering::Acquire);

        for &key in sched.held_keys.difference(&held) {
            key_event(&shared, key, true, waiting);
        }
        for &key in held.difference(&sched.held_keys) {
            key_event(&shared, key, false, waiting);
        }
        held.clone_from(&sched.held_keys);

        if sched.mouse_primary != primary {
            primary = sched.mouse_primary;
            wiimote_button(&shared, usb::BTN_A, primary);
        }
        if sched.mouse_secondary != secondary {
            secondary = sched.mouse_secondary;
            wiimote_button(&shared, usb::BTN_B, secondary);
        }

        if !waiting {
            pointer(sched, &shared);
        }

        if let Some(message) = shared.savestate_requests.status.lock().unwrap().take() {
            *shared.notice.lock().unwrap() = Some((Instant::now(), message));
        }

        if waiting {
            wait_screen()
        } else {
            let mut layers = vec![GameView::view(shared.clone()), hud(&shared)];
            if let Some(notice) = notice(&shared) {
                layers.push(notice);
            }
            ZStack(Modifier::new().fill_max_size()).child(layers)
        }
    }
}

fn key_event<const SYSTEM: SystemId>(shared: &Shared<SYSTEM>, key: PhysicalKey, pressed: bool, waiting: bool) {
    if waiting {
        if pressed && key == PhysicalKey::Space {
            shared.start_gate.store(true, Ordering::Release);
        }
        return;
    }

    if pressed {
        match key {
            PhysicalKey::F5 => shared.savestate_requests.save.store(true, Ordering::Relaxed),
            PhysicalKey::F7 => shared.savestate_requests.load.store(true, Ordering::Relaxed),
            PhysicalKey::F8 | PhysicalKey::F9 => {
                let mut input = shared.input.lock().unwrap();
                let HostInput::Wii {
                    nunchuk_attached,
                    sideways,
                    ..
                } = &mut *input
                else {
                    return;
                };
                let message = if key == PhysicalKey::F8 {
                    *nunchuk_attached = !*nunchuk_attached;
                    if *nunchuk_attached {
                        "Nunchuk attached"
                    } else {
                        "Nunchuk detached"
                    }
                } else {
                    *sideways = !*sideways;
                    if *sideways {
                        "Wiimote sideways"
                    } else {
                        "Wiimote upright"
                    }
                };
                *shared.notice.lock().unwrap() = Some((Instant::now(), message.to_owned()));
                return;
            }
            PhysicalKey::F11 | PhysicalKey::F12 => {
                shared.screenshot();
                return;
            }
            _ => {}
        }
    }

    let mut input = shared.input.lock().unwrap();
    match &mut *input {
        HostInput::Gc(pad) => crate::update_pad(pad, key, pressed),
        HostInput::Wii {
            gamecube_pad,
            wiimote_buttons,
            wiimote_shake,
            nunchuk_buttons,
            nunchuk_stick_x,
            nunchuk_stick_y,
            ..
        } => {
            crate::update_pad(gamecube_pad, key, pressed);
            crate::update_wiimote_keys(wiimote_buttons, key, pressed);
            crate::update_wiimote_motion_keys(wiimote_shake, key, pressed);
            crate::update_nunchuk_keys(nunchuk_buttons, nunchuk_stick_x, nunchuk_stick_y, key, pressed);
        }
    }
}

fn wiimote_button<const SYSTEM: SystemId>(shared: &Shared<SYSTEM>, mask: u16, pressed: bool) {
    let mut input = shared.input.lock().unwrap();
    let HostInput::Wii { wiimote_buttons, .. } = &mut *input else {
        return;
    };

    let next = if pressed {
        *wiimote_buttons | mask
    } else {
        *wiimote_buttons & !mask
    };

    if next != *wiimote_buttons {
        *wiimote_buttons = next;
        tracing::debug!(mask = format!("{mask:#06x}"), pressed, "host mouse button mapped to Wiimote");
    }
}

fn pointer<const SYSTEM: SystemId>(sched: &Scheduler, shared: &Shared<SYSTEM>) {
    let aim = sched.pointer_pos_px.and_then(|(x, y)| {
        let (width, height) = sched.size;
        (width > 0 && height > 0).then(|| (x / width as f32, y / height as f32))
    });
    let target = aim.map(|(x, y)| recko::input::aim_to_ir(x, y));

    let mut input = shared.input.lock().unwrap();
    if let HostInput::Wii { ir_pointer, .. } = &mut *input
        && *ir_pointer != target
    {
        *ir_pointer = target;
    }
}

fn wait_screen() -> View {
    let line = |text: &str, size: f32, color: Color| Text(text.to_owned()).size(size.sp()).color(color);

    let card = Column(
        Modifier::new()
            .width(300.dp())
            .padding(20.dp())
            .gap(5.dp())
            .background(Color(20, 20, 20, 220))
            .border(1.dp(), Color(70, 70, 70, 255), 10.dp()),
    )
    .child(vec![
        line("Recko", 20.0, Color(255, 255, 255, 255)),
        line("GameCube / Wii emulator", 13.0, Color(200, 200, 200, 255)),
        line("https://github.com/ioncodes/recko", 12.0, Color(130, 170, 255, 255)),
        line("Author", 13.0, Color(255, 255, 255, 255)),
        line("Layle", 13.0, Color(200, 200, 200, 255)),
        line("Acknowledgements", 13.0, Color(255, 255, 255, 255)),
        line("zayd", 13.0, Color(200, 200, 200, 255)),
        line("vxpm", 13.0, Color(200, 200, 200, 255)),
        line("hazelwiss", 13.0, Color(200, 200, 200, 255)),
        line("Dolphin team", 13.0, Color(200, 200, 200, 255)),
        line("press space to start", 13.0, Color(170, 170, 170, 255)),
    ]);

    Column(
        Modifier::new()
            .fill_max_size()
            .align_items(AlignItems::CENTER)
            .justify_content(JustifyContent::CENTER),
    )
    .child(card)
}

fn hud<const SYSTEM: SystemId>(shared: &Shared<SYSTEM>) -> View {
    let (fps, native_pct) = fps::read(&shared.fps_shared);

    Column(Modifier::new().fill_max_size().padding(8.dp())).child(
        Row(Modifier::new().fill_max_width().justify_content(JustifyContent::END)).child(
            Text(format!("{fps:.1} FPS  {native_pct:.1}%"))
                .size(13.sp())
                .color(Color(230, 230, 230, 230)),
        ),
    )
}

fn notice<const SYSTEM: SystemId>(shared: &Shared<SYSTEM>) -> Option<View> {
    let notice = shared.notice.lock().unwrap();
    let (at, text) = notice.as_ref()?;
    if at.elapsed() >= NOTICE_TIMEOUT {
        return None;
    }

    Some(
        Column(Modifier::new().fill_max_size().padding(12.dp())).child(
            Row(Modifier::new().fill_max_width().justify_content(JustifyContent::CENTER)).child(
                Text(text.clone())
                    .size(13.sp())
                    .color(Color(255, 255, 255, 255)),
            ),
        ),
    )
}
