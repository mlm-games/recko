use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::ops::{BitAndAssign, BitOrAssign, Not};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use backend_wgpu::sink::TargetAspect;
use image::{ChunkedData, Dol};
use recko::audio::{AidBlock, AudioSink};
use recko::flipper::si::pad::{self, PadStatus, STICK_CENTER, STICK_MAX, STICK_MIN, TRIGGER_MAX, TRIGGER_MIN};
use recko::flipper::vi::regs::RefreshRate;
use recko::hollywood::starlet::hle::usb;
use recko::host::{DrawVertex, GxAction, RenderSink};
use recko::sdcard::SdCard;
use recko::{ConsoleFiles, GC, GameCube, HostInput, System, SystemId, WII, Wii};
use repose_core::input::PhysicalKey;
use repose_core::runtime::Scheduler;
use repose_core::{Color, Dp, JustifyContent, Modifier, PaddingValues, RenderContext, Sp, View};
use repose_platform::web::{WebOptions, run_web_app};
use repose_render_wgpu::{Callback, CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use repose_ui::{Box as ReposeBox, Column, Embedded, Row, Text, TextStyle, ViewExt, ZStack};
use wasm_bindgen::prelude::*;

mod allocator;
#[cfg(feature = "debug")]
mod debug_ui;

const MAX_LAG_MS: f64 = 100.0;
const AUDIO_LATENCY_SECONDS: f64 = 0.05;
const AUDIO_MAX_AHEAD_SECONDS: f64 = 0.2;

const INTERNAL_DIRECTORY: &str = "internal";
const SRAM_FILE: &str = "internal/sram.bin";
const MEMCARD_A_FILE: &str = "internal/memcard_a.raw";

const BLIT_SHADER: &str = "
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: VsOut;
    out.position = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let color = textureSample(src_tex, src_samp, in.uv);
    return vec4<f32>(color.rgb, 1.0);
}

@fragment
fn fs_main_flip(in: VsOut) -> @location(0) vec4<f32> {
    let color = textureSample(src_tex, src_samp, vec2<f32>(in.uv.x, 1.0 - in.uv.y));
    return vec4<f32>(color.rgb, 1.0);
}
";

/// One queued [`GxAction`] alongside the vertices appended to the sink's
/// scratch buffer since the previous action. The main-thread drainer
/// extends the renderer's `scratch_vertices` with `vertices` *before*
/// processing `action`, so each draw's `base_vertex` indexes correctly
/// even when an earlier action (e.g. `CopyXfb`) cleared the renderer's
/// scratch mid-batch.
struct ActionMessage {
    action: GxAction,
    vertices: Vec<DrawVertex>,
}

/// Shared between [`WebSink`] (running on the emulator side) and the
/// render callback that drains the queue. The `epoch` is bumped each time
/// the callback drains; the sink uses it to know when to reset its
/// mirrored vertex scratch.
struct WebSinkShared {
    messages: Vec<ActionMessage>,
    epoch: u64,
    reset_efb: bool,
}

type WebSinkQueue = Arc<Mutex<WebSinkShared>>;

/// RenderSink that queues actions for synchronous processing in the render
/// callback.
struct WebSink {
    shared: WebSinkQueue,
    /// Vertex scratch handed to the recko side via
    /// [`RenderSink::vertex_scratch`]. Cleared when the callback bumps
    /// `shared.epoch` (frame boundary) and again on any action that resets
    /// the renderer's scratch - keeping the recko side's `base_vertex` in
    /// step with the per-message deltas we ship to the drainer.
    scratch: Vec<DrawVertex>,
    /// How much of `scratch` has been shipped in a prior `exec` message.
    /// New vertices appended past this index are the delta for the next
    /// message.
    scratch_sent_len: usize,
    last_epoch: u64,
}

impl RenderSink for WebSink {
    fn exec(&mut self, action: GxAction) {
        let mut s = self.shared.lock().unwrap();
        if s.epoch != self.last_epoch {
            self.scratch.clear();
            self.scratch_sent_len = 0;
            self.last_epoch = s.epoch;
        }
        let vertices = if self.scratch.len() > self.scratch_sent_len {
            self.scratch[self.scratch_sent_len..].to_vec()
        } else {
            Vec::new()
        };
        self.scratch_sent_len = self.scratch.len();
        let resets = backend_wgpu::sink::action_resets_vertex_scratch(&action);
        s.messages.push(ActionMessage { action, vertices });
        drop(s);
        if resets {
            self.scratch.clear();
            self.scratch_sent_len = 0;
        }
    }

    fn vertex_scratch(&mut self) -> &mut Vec<DrawVertex> {
        let s = self.shared.lock().unwrap();
        if s.epoch != self.last_epoch {
            self.scratch.clear();
            self.scratch_sent_len = 0;
            self.last_epoch = s.epoch;
        }
        drop(s);
        &mut self.scratch
    }

    fn reset_efb(&mut self) {
        self.shared.lock().unwrap().reset_efb = true;
    }
}

struct GameRenderer {
    gx: backend_wgpu::GxRenderer,
    spare_vertices: Vec<DrawVertex>,
}

/// State shared between the app loop and the render callback. The GxRenderer
/// is created lazily from the wgpu device Repose owns.
struct Shared {
    action_queue: WebSinkQueue,
    renderer: Mutex<Option<GameRenderer>>,
    aspect: TargetAspect,
    efb_scale: u32,
}

struct AudioQueue {
    frames: Vec<(i16, i16)>,
    sample_rate: u32,
}

type SharedAudio = Arc<Mutex<AudioQueue>>;

struct WebAudioSink(SharedAudio);

impl AudioSink for WebAudioSink {
    fn set_sample_rate(&mut self, sample_rate: u32) {
        self.0.lock().unwrap().sample_rate = sample_rate;
    }

    fn push_stereo_i16(&mut self, left: i16, right: i16) {
        self.0.lock().unwrap().frames.push((left, right));
    }

    fn push_stereo_block(&mut self, frames: &AidBlock) {
        self.0.lock().unwrap().frames.extend_from_slice(frames);
    }
}

struct AudioOutput {
    context: web_sys::AudioContext,
    queue: SharedAudio,
    next_time: f64,
}

impl AudioOutput {
    fn flush(&mut self) -> Result<(), JsValue> {
        let (frames, sample_rate) = {
            let mut queue = self.queue.lock().unwrap();
            (std::mem::take(&mut queue.frames), queue.sample_rate)
        };

        if frames.is_empty() {
            return Ok(());
        }

        let now = self.context.current_time();
        if self.next_time < now {
            self.next_time = now + AUDIO_LATENCY_SECONDS;
        }
        if self.next_time - now > AUDIO_MAX_AHEAD_SECONDS {
            return Ok(());
        }

        let buffer = self.context.create_buffer(2, frames.len() as u32, sample_rate as f32)?;
        let left: Vec<f32> = frames.iter().map(|&(left, _)| left as f32 / 32768.0).collect();
        let right: Vec<f32> = frames.iter().map(|&(_, right)| right as f32 / 32768.0).collect();
        buffer.copy_to_channel(&left, 0)?;
        buffer.copy_to_channel(&right, 1)?;

        let source = self.context.create_buffer_source()?;
        source.set_buffer(Some(&buffer));
        source.connect_with_audio_node(&self.context.destination())?;
        source.start_with_when(self.next_time)?;

        self.next_time += frames.len() as f64 / sample_rate as f64;
        Ok(())
    }
}

fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
}

struct GameGpu {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
}

/// The emulator output as a Repose paint callback: the GX renderer draws into
/// its XFB through the same wgpu device Repose uses, and this view blits it.
struct GameView {
    shared: Arc<Shared>,
}

impl GameView {
    fn view(shared: Arc<Shared>) -> View {
        Embedded(Modifier::new().fill_max_size(), Callback::new(Self { shared }))
    }
}

impl WgpuCallback for GameView {
    fn resource_key(&self) -> Option<&str> {
        Some("recko.web")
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
            .get::<GameGpu>()
            .is_none_or(|gpu| gpu.size != size || gpu.format != format || gpu.samples != samples);
        if stale {
            resources.insert(build_gpu(device, size, format, samples));
        }

        let mut slot = self.shared.renderer.lock().unwrap();
        let renderer = slot.get_or_insert_with(|| GameRenderer {
            gx: backend_wgpu::GxRenderer::new(device, queue, format, self.shared.efb_scale),
            spare_vertices: Vec::new(),
        });

        drain_actions(&self.shared.action_queue, renderer, device, queue);

        if let Some(gpu) = resources.get::<GameGpu>() {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blit_bg"),
                layout: &gpu.blit_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&renderer.gx.xfb_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&gpu.blit_sampler),
                    },
                ],
            });

            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xfb_blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            let (x, y, width, height) = backend_wgpu::sink::viewport_for_aspect((size[0], size[1]), self.shared.aspect);
            rpass.set_viewport(x, y, width, height, 0.0, 1.0);
            rpass.set_pipeline(&gpu.blit_pipeline);
            rpass.set_bind_group(0, &bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        Vec::new()
    }

    fn paint(
        &self,
        info: repose_core::PaintCallbackInfo,
        render_pass: &mut CallbackRenderPass<'_, '_>,
        resources: &CallbackResources,
    ) {
        let Some(gpu) = resources.get::<GameGpu>() else {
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

fn drain_actions(action_queue: &WebSinkQueue, renderer: &mut GameRenderer, device: &wgpu::Device, queue: &wgpu::Queue) {
    let (messages, reset_efb) = {
        let mut s = action_queue.lock().unwrap();
        s.epoch = s.epoch.wrapping_add(1);
        (std::mem::take(&mut s.messages), std::mem::take(&mut s.reset_efb))
    };
    if reset_efb {
        renderer.gx.reset_efb(device, queue);
    }

    // Start the frame with an empty external scratch; each message
    // contributes its vertex delta to it before its action runs, and
    // actions that flush the renderer's scratch truncate the external
    // one back to zero in lockstep.
    let mut spare = std::mem::take(&mut renderer.spare_vertices);
    spare.clear();
    let mut external_scratch = renderer.gx.replace_vertex_scratch(spare);
    external_scratch.clear();
    for msg in messages {
        external_scratch.extend_from_slice(&msg.vertices);
        renderer
            .gx
            .process_action_with_external_scratch(device, queue, &msg.action, &mut external_scratch);
    }

    renderer.gx.flush_pending_draws(device, queue);
    renderer.spare_vertices = external_scratch;
}

fn build_gpu(device: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat, samples: u32) -> GameGpu {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("recko_web_target"),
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
        label: Some("recko_web_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("recko_web_blit_layout"),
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
        label: Some("recko_web_blit_bind"),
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
        label: Some("recko_web_blit"),
        source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("recko_web_blit_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_web_blit"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main_flip"),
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

    let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("recko_web_xfb_blit"),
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
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    GameGpu {
        _texture: texture,
        view,
        bind,
        pipeline,
        blit_pipeline,
        blit_bind_group_layout: layout,
        blit_sampler: sampler,
        size,
        format,
        samples,
    }
}

struct PendingPromise {
    resolve: js_sys::Function,
    reject: js_sys::Function,
}

impl PendingPromise {
    fn settle(self, result: Result<JsValue, recko::savestate::StateError>) {
        let _ = match result {
            Ok(value) => self.resolve.call1(&JsValue::NULL, &value),
            Err(err) => self.reject.call1(&JsValue::NULL, &err.to_string().into()),
        };
    }
}

enum Command {
    SaveState(PendingPromise),
    LoadState(Vec<u8>, PendingPromise),
    SetPaused(bool),
}

type CommandQueue = Rc<RefCell<Vec<Command>>>;

struct App<const S: SystemId> {
    emulator: System<S>,
    input: HostInput,
    shared: Arc<Shared>,
    commands: CommandQueue,
    audio: Option<AudioOutput>,
    paused: bool,
    uncapped: Rc<Cell<bool>>,
    held: HashSet<PhysicalKey>,
    primary: bool,
    secondary: bool,
    pointer_left: Rc<Cell<bool>>,
    #[cfg(feature = "debug")]
    last_pointer: Option<(f32, f32)>,
    last_frame_ms: f64,
    lag_ms: f64,
    fps_history: VecDeque<f64>,
    #[cfg(feature = "debug")]
    debug_state: debug_ui::DebugState,
    #[cfg(feature = "debug")]
    freecam_input_blocked: bool,
    #[cfg(feature = "debug")]
    debug_scroll: Rc<RefCell<f32>>,
}

impl<const S: SystemId> App<S> {
    fn frame(&mut self, sched: &mut Scheduler, ctx: &RenderContext) -> View {
        self.process_commands();

        #[cfg(feature = "debug")]
        self.debug_state.process_actions(&mut self.emulator);

        let now = now_ms();
        let text_focused = text_input_focused();
        let mut input_changed = false;

        let pressed = sched.held_keys.difference(&self.held).copied().collect::<Vec<_>>();
        for key in pressed {
            if key == PhysicalKey::Tab {
                self.uncapped.set(!self.uncapped.get());
            } else if !text_focused {
                self.key_event(key, true);
                input_changed = true;
            }
        }
        let released = self.held.difference(&sched.held_keys).copied().collect::<Vec<_>>();
        for key in released {
            if !text_focused {
                self.key_event(key, false);
                input_changed = true;
            }
        }
        self.held.clone_from(&sched.held_keys);

        if sched.mouse_primary != self.primary {
            self.primary = sched.mouse_primary;
            self.wiimote_button(usb::BTN_A, self.primary);
            input_changed = true;
        }
        if sched.mouse_secondary != self.secondary {
            self.secondary = sched.mouse_secondary;
            self.wiimote_button(usb::BTN_B, self.secondary);
            input_changed = true;
        }

        let pointer_left = self.pointer_left.replace(false);
        if let HostInput::Wii { ir_pointer, .. } = &mut self.input {
            let target = if pointer_left {
                None
            } else {
                sched.pointer_pos_px.and_then(|(x, y)| {
                    let (width, height) = sched.size;
                    (width > 0 && height > 0).then(|| recko::input::aim_to_ir(x / width as f32, y / height as f32))
                })
            };
            if *ir_pointer != target {
                *ir_pointer = target;
                input_changed = true;
            }
        }

        #[cfg(feature = "debug")]
        let freecam_enabled = {
            use repose_core::Vec2;

            let scale = sched.scale.max(0.0001);
            let pointer_delta = match (sched.pointer_pos_px, self.last_pointer) {
                (Some(cur), Some(prev)) => Vec2 {
                    x: (cur.0 - prev.0) / scale,
                    y: (cur.1 - prev.1) / scale,
                },
                _ => Vec2::default(),
            };
            self.last_pointer = sched.pointer_pos_px;

            let dt = ((now - self.last_frame_ms).max(0.0) / 1000.0) as f32;
            let scroll_y = std::mem::take(&mut *self.debug_scroll.borrow_mut());
            self.debug_state.update_freecam(
                dt,
                pointer_delta,
                scroll_y,
                sched.mouse_secondary,
                &sched.held_keys,
                text_focused,
            );
            let enabled = self.debug_state.freecam.enabled;

            if enabled != self.freecam_input_blocked {
                self.freecam_input_blocked = enabled;
                if enabled {
                    self.emulator.apply_host_input(&HostInput::neutral_for(S));
                } else {
                    self.emulator.apply_host_input(&self.input);
                }
            }

            enabled
        };
        #[cfg(not(feature = "debug"))]
        let freecam_enabled = false;

        if input_changed && !freecam_enabled {
            if let Some(audio) = &self.audio {
                let _ = audio.context.resume();
            }
            self.emulator.apply_host_input(&self.input);
        }

        if !self.paused {
            self.lag_ms = (self.lag_ms + now - self.last_frame_ms).min(MAX_LAG_MS);
        }
        self.last_frame_ms = now;

        if !self.paused && (self.uncapped.get() || self.lag_ms > 0.0) {
            self.emulate();
        }

        if self.uncapped.get() {
            self.lag_ms = 0.0;
        }

        let fps = self.fps_history.len() as f64;
        let native_hz = match self.emulator.vi.dcr.video_format().refresh_rate() {
            RefreshRate::Hz60 => 60.0_f64,
            RefreshRate::Hz50 => 50.0_f64,
        };
        let native_pct = (fps / native_hz) * 100.0;

        #[cfg(feature = "debug")]
        let debug_layer = Some(self.debug_state.view(&self.emulator, ctx));
        #[cfg(not(feature = "debug"))]
        let debug_layer: Option<View> = {
            let _ = ctx;
            None
        };

        let layers = [self.game_view(), self.hud(fps, native_pct)]
            .into_iter()
            .chain(debug_layer)
            .collect::<Vec<_>>();

        let view = ZStack(Modifier::new().fill_max_size()).child(layers);
        if !self.paused {
            repose_core::request_frame();
        }
        view
    }

    fn process_commands(&mut self) {
        let commands = std::mem::take(&mut *self.commands.borrow_mut());
        for command in commands {
            match command {
                Command::SaveState(promise) => {
                    let result = self.emulator.save_state();
                    promise.settle(result.map(|data| js_sys::Uint8Array::from(data.as_slice()).into()));
                }
                Command::LoadState(data, promise) => {
                    let result = self.emulator.load_state(&data);
                    self.emulator.apply_host_input(&self.input);
                    promise.settle(result.map(|()| JsValue::UNDEFINED));
                }
                Command::SetPaused(paused) => {
                    self.paused = paused;

                    if let Some(audio) = &self.audio {
                        let _ = if paused {
                            audio.context.suspend()
                        } else {
                            audio.context.resume()
                        };
                    }

                    self.last_frame_ms = now_ms();
                    self.lag_ms = 0.0;
                }
            }
        }
    }

    fn emulate(&mut self) {
        let start_cycles = self.emulator.scheduler.cycles;

        #[cfg(feature = "debug")]
        self.debug_state.tick(&mut self.emulator);
        #[cfg(not(feature = "debug"))]
        self.emulator.run_until_vsync();

        let emulated = recko::scheduler::cycles_to_duration(S, self.emulator.scheduler.cycles - start_cycles);
        self.lag_ms -= emulated.as_secs_f64() * 1000.0;

        let now = now_ms();
        self.fps_history.push_back(now);
        while self.fps_history.front().is_some_and(|&time| now - time > 1000.0) {
            self.fps_history.pop_front();
        }

        if let Some(audio) = &mut self.audio {
            let _ = audio.flush();
        }
    }

    fn game_view(&self) -> View {
        let pointer_left = self.pointer_left.clone();
        let modifier = Modifier::new()
            .fill_max_size()
            .on_pointer_leave(move |_| pointer_left.set(true));

        #[cfg(feature = "debug")]
        let modifier = {
            use repose_core::Vec2;

            let scroll = self.debug_scroll.clone();
            modifier.on_scroll(move |delta: Vec2| {
                *scroll.borrow_mut() += delta.y;
                Vec2::default()
            })
        };

        ReposeBox(modifier).child(GameView::view(self.shared.clone()))
    }

    fn hud(&self, fps: f64, native_pct: f64) -> View {
        let mode = if self.uncapped.get() {
            "Uncapped (Tab)"
        } else {
            "Capped (Tab)"
        };
        let label = format!("{fps:.0} FPS  {native_pct:.0}%  {mode}");

        let uncapped = self.uncapped.clone();
        Column(Modifier::new().fill_max_size().padding(Dp(8.0))).child(
            Row(Modifier::new().fill_max_width().justify_content(JustifyContent::END)).child(
                ReposeBox(
                    Modifier::new()
                        .padding_values(PaddingValues {
                            left: Dp(6.0),
                            right: Dp(6.0),
                            top: Dp(3.0),
                            bottom: Dp(3.0),
                        })
                        .background(Color(20, 20, 20, 180))
                        .on_click(move || {
                            uncapped.set(!uncapped.get());
                            repose_core::request_frame();
                        }),
                )
                .child(Text(label).size(Sp(13.0)).color(Color(230, 230, 230, 230))),
            ),
        )
    }

    fn key_event(&mut self, key: PhysicalKey, pressed: bool) {
        match &mut self.input {
            HostInput::Gc(pad) => update_pad(pad, key, pressed),
            HostInput::Wii {
                wiimote_buttons,
                wiimote_shake,
                nunchuk_buttons,
                nunchuk_stick_x,
                nunchuk_stick_y,
                ..
            } => {
                update_wiimote(
                    wiimote_buttons,
                    wiimote_shake,
                    nunchuk_buttons,
                    (nunchuk_stick_x, nunchuk_stick_y),
                    key,
                    pressed,
                );
            }
        }
    }

    fn wiimote_button(&mut self, mask: u16, pressed: bool) {
        if let HostInput::Wii { wiimote_buttons, .. } = &mut self.input {
            set_bits(wiimote_buttons, mask, pressed);
        }
    }
}

fn text_input_focused() -> bool {
    #[cfg(feature = "debug")]
    {
        dbglib::windows::text_input_focused()
    }
    #[cfg(not(feature = "debug"))]
    {
        false
    }
}

#[wasm_bindgen]
#[derive(Default)]
pub struct FileBuffer(Vec<Vec<u8>>);

#[wasm_bindgen]
impl FileBuffer {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: Vec<u8>) {
        self.0.push(chunk);
    }
}

#[wasm_bindgen]
pub struct Emulator {
    commands: CommandQueue,
    game_id: String,
    savestates: bool,
}

#[wasm_bindgen]
impl Emulator {
    #[wasm_bindgen(getter)]
    pub fn game_id(&self) -> String {
        self.game_id.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn savestates(&self) -> bool {
        self.savestates
    }

    pub fn save_state(&self) -> js_sys::Promise {
        let promise = js_sys::Promise::new(&mut |resolve, reject| {
            self.commands
                .borrow_mut()
                .push(Command::SaveState(PendingPromise { resolve, reject }));
        });
        repose_core::request_frame();
        promise
    }

    pub fn load_state(&self, data: Vec<u8>) -> js_sys::Promise {
        let promise = js_sys::Promise::new(&mut |resolve, reject| {
            self.commands
                .borrow_mut()
                .push(Command::LoadState(data.clone(), PendingPromise { resolve, reject }));
        });
        repose_core::request_frame();
        promise
    }

    pub fn set_paused(&self, paused: bool) {
        self.commands.borrow_mut().push(Command::SetPaused(paused));
        repose_core::request_frame();
    }
}

#[wasm_bindgen]
pub fn restore_file(path: String, data: Vec<u8>) {
    let path = Path::new(&path);
    if let Some(parent) = path.parent() {
        recko::vfs::create_dir_all(parent).unwrap();
    }

    recko::vfs::write(path, data).unwrap();
}

#[wasm_bindgen]
pub fn persistent_files_generation() -> f64 {
    recko::vfs::generation() as f64
}

#[wasm_bindgen]
pub fn persistent_files() -> js_sys::Array {
    let files = js_sys::Array::new();
    for directory in [Path::new(INTERNAL_DIRECTORY), recko::paths::fs_root().as_path()] {
        collect_files(directory, &files);
    }
    files
}

fn collect_files(directory: &Path, files: &js_sys::Array) {
    let Ok(entries) = recko::vfs::read_dir(directory) else {
        return;
    };

    for path in entries.flatten().map(|entry| entry.path()) {
        if recko::vfs::metadata(&path).is_ok_and(|metadata| metadata.is_dir()) {
            collect_files(&path, files);
        } else if let Ok(data) = recko::vfs::read(&path) {
            let path = JsValue::from(path.to_string_lossy().as_ref());
            files.push(&js_sys::Array::of2(&path, &js_sys::Uint8Array::from(data.as_slice())));
        }
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn start_emulator(
    rom: Option<FileBuffer>,
    filename: String,
    wii_dol: bool,
    lle: bool,
    dsp_irom: Option<Vec<u8>>,
    ipl: Option<Vec<u8>>,
    boot0: Option<Vec<u8>>,
    otp: Option<Vec<u8>>,
    seeprom: Option<Vec<u8>>,
    nand: Option<Vec<u8>>,
    upscale: u32,
) -> Emulator {
    console_error_panic_hook::set_once();

    let Some(rom) = rom else {
        if boot0.is_some() && otp.is_some() && nand.is_some() {
            let console = console_files(boot0, otp, seeprom, nand);
            let emulator = Wii::boot_system_menu(&console, SdCard::default());
            return spawn_app(emulator, "SystemMenu".into(), dsp_irom, upscale);
        }

        let ipl = ipl.expect("booting without a game requires an IPL or Wii console files");
        return spawn_app(GameCube::with_ipl(&ipl, false), "ipl".into(), dsp_irom, upscale);
    };

    let rom_data = ChunkedData::from_chunks(rom.0);
    let name = filename.to_lowercase();
    if name.ends_with(".bin") || name.ends_with(".ipl") {
        let emulator = GameCube::with_ipl(&rom_data.into_vec(), false);
        return spawn_app(emulator, "ipl".into(), dsp_irom, upscale);
    }

    if name.ends_with(".dol") {
        let data = rom_data.into_vec();
        let game_id = recko::jit::cache::dol_cache_id(&data);
        let dol = Dol::parse(data);
        return match (wii_dol, lle) {
            (true, true) => {
                let console = console_files(boot0, otp, seeprom, nand);
                let emulator = Wii::with_image_and_starlet_lle(&dol, Some(&console), SdCard::default());
                spawn_app(emulator, game_id, dsp_irom, upscale)
            }
            (true, false) => spawn_app(Wii::with_image(&dol), game_id, dsp_irom, upscale),
            (false, _) => spawn_app(GameCube::with_image(&dol), game_id, dsp_irom, upscale),
        };
    }

    let dvd = image::load_dvd(rom_data);
    let game_id = dvd.header().game_id();
    match (dvd.header().is_wii(), lle) {
        (true, true) => {
            let console = console_files(boot0, otp, seeprom, nand);
            let emulator = Wii::apploader_hle(dvd).starlet_lle(Some(console)).build();
            spawn_app(emulator, game_id, dsp_irom, upscale)
        }
        (true, false) => spawn_app(Wii::apploader_hle(dvd).build(), game_id, dsp_irom, upscale),
        (false, true) => {
            let mut emulator = GameCube::with_ipl(&ipl.expect("GameCube LLE requires an IPL"), false);
            emulator.insert_dvd(dvd);
            spawn_app(emulator, game_id, dsp_irom, upscale)
        }
        (false, false) => spawn_app(GameCube::with_ipl_hle(dvd), game_id, dsp_irom, upscale),
    }
}

fn console_files(
    boot0: Option<Vec<u8>>,
    otp: Option<Vec<u8>>,
    seeprom: Option<Vec<u8>>,
    nand: Option<Vec<u8>>,
) -> ConsoleFiles {
    let directory = Path::new("console");
    recko::vfs::create_dir_all(directory).unwrap();

    let store = |name: &str, data: Vec<u8>| {
        let path = directory.join(name);
        recko::vfs::write(&path, data).unwrap();
        path
    };

    ConsoleFiles {
        boot0: store("boot0.bin", boot0.expect("Wii LLE requires boot0")),
        otp: store("otp.bin", otp.expect("Wii LLE requires an OTP dump")),
        seeprom: seeprom.map(|data| store("seeprom.bin", data)),
        nand: store("nand.bin", nand.expect("Wii LLE requires a NAND image")),
        nand_read_only: false,
    }
}

fn spawn_app<const S: SystemId>(
    mut emulator: System<S>,
    game_id: String,
    dsp_irom: Option<Vec<u8>>,
    efb_scale: u32,
) -> Emulator {
    if let Some(irom) = dsp_irom {
        emulator.dsp.load_irom(&irom);
    }

    if S == GC {
        emulator.set_sram_path(SRAM_FILE.into());
        emulator.insert_memory_card(0, Some(MEMCARD_A_FILE.into()), 256);
    }

    let input = HostInput::neutral_for(S);
    emulator.apply_host_input(&input);

    let audio_queue = Arc::new(Mutex::new(AudioQueue {
        frames: Vec::new(),
        sample_rate: emulator.ai.control.aid_sample_rate_hz(),
    }));
    emulator.audio_sink = Box::new(WebAudioSink(audio_queue.clone()));
    let audio = web_sys::AudioContext::new().ok().map(|context| AudioOutput {
        context,
        queue: audio_queue,
        next_time: 0.0,
    });

    let action_queue: WebSinkQueue = Arc::new(Mutex::new(WebSinkShared {
        messages: Vec::new(),
        epoch: 0,
        reset_efb: false,
    }));
    emulator.render_sink = Box::new(WebSink {
        shared: action_queue.clone(),
        scratch: Vec::new(),
        scratch_sent_len: 0,
        last_epoch: 0,
    });

    let savestates = emulator.supports_savestates();
    let commands: CommandQueue = Rc::new(RefCell::new(Vec::new()));
    let shared = Arc::new(Shared {
        action_queue,
        renderer: Mutex::new(None),
        aspect: TargetAspect::auto(S == WII),
        efb_scale,
    });

    let mut app = App {
        emulator,
        input,
        shared,
        commands: commands.clone(),
        audio,
        paused: false,
        uncapped: Rc::new(Cell::new(false)),
        held: HashSet::new(),
        primary: false,
        secondary: false,
        pointer_left: Rc::new(Cell::new(false)),
        #[cfg(feature = "debug")]
        last_pointer: None,
        last_frame_ms: now_ms(),
        lag_ms: 0.0,
        fps_history: VecDeque::new(),
        #[cfg(feature = "debug")]
        debug_state: debug_ui::DebugState::default(),
        #[cfg(feature = "debug")]
        freecam_input_blocked: false,
        #[cfg(feature = "debug")]
        debug_scroll: Rc::new(RefCell::new(0.0)),
    };

    let root = move |sched: &mut Scheduler, ctx: &RenderContext| app.frame(sched, ctx);
    run_web_app(root, WebOptions::new(None)).expect("failed to run the Recko web app");

    Emulator {
        commands,
        game_id,
        savestates,
    }
}

fn set_bits<T: Copy + BitOrAssign + BitAndAssign + Not<Output = T>>(bits: &mut T, mask: T, on: bool) {
    if on {
        *bits |= mask;
    } else {
        *bits &= !mask;
    }
}

fn update_pad(pad: &mut PadStatus, key: PhysicalKey, pressed: bool) {
    match key {
        PhysicalKey::ArrowUp => pad.stick_y = if pressed { STICK_MAX } else { STICK_CENTER },
        PhysicalKey::ArrowDown => pad.stick_y = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowLeft => pad.stick_x = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowRight => pad.stick_x = if pressed { STICK_MAX } else { STICK_CENTER },
        PhysicalKey::KeyX => set_bits(&mut pad.buttons, pad::A, pressed),
        PhysicalKey::KeyZ => set_bits(&mut pad.buttons, pad::B, pressed),
        PhysicalKey::KeyC => set_bits(&mut pad.buttons, pad::X, pressed),
        PhysicalKey::KeyV => set_bits(&mut pad.buttons, pad::Y, pressed),
        PhysicalKey::Enter => set_bits(&mut pad.buttons, pad::START, pressed),
        PhysicalKey::KeyA => {
            set_bits(&mut pad.buttons, pad::L, pressed);
            pad.trigger_left = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyS => {
            set_bits(&mut pad.buttons, pad::R, pressed);
            pad.trigger_right = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyD => set_bits(&mut pad.buttons, pad::Z, pressed),
        PhysicalKey::KeyI => set_bits(&mut pad.buttons, pad::DPAD_UP, pressed),
        PhysicalKey::KeyK => set_bits(&mut pad.buttons, pad::DPAD_DOWN, pressed),
        PhysicalKey::KeyJ => set_bits(&mut pad.buttons, pad::DPAD_LEFT, pressed),
        PhysicalKey::KeyL => set_bits(&mut pad.buttons, pad::DPAD_RIGHT, pressed),
        _ => {}
    }
}

fn update_wiimote(
    buttons: &mut u16,
    shake: &mut bool,
    nunchuk_buttons: &mut u8,
    (stick_x, stick_y): (&mut u8, &mut u8),
    key: PhysicalKey,
    pressed: bool,
) {
    let deflect = |direction: u8| if pressed { direction } else { usb::NUNCHUK_STICK_CENTER };

    match key {
        PhysicalKey::ArrowUp => *stick_y = deflect(usb::NUNCHUK_STICK_MAX),
        PhysicalKey::ArrowDown => *stick_y = deflect(usb::NUNCHUK_STICK_MIN),
        PhysicalKey::ArrowLeft => *stick_x = deflect(usb::NUNCHUK_STICK_MIN),
        PhysicalKey::ArrowRight => *stick_x = deflect(usb::NUNCHUK_STICK_MAX),
        PhysicalKey::KeyX => set_bits(buttons, usb::BTN_A, pressed),
        PhysicalKey::KeyZ => set_bits(buttons, usb::BTN_B, pressed),
        PhysicalKey::KeyC => set_bits(buttons, usb::BTN_ONE, pressed),
        PhysicalKey::KeyV => set_bits(buttons, usb::BTN_TWO, pressed),
        PhysicalKey::Enter => set_bits(buttons, usb::BTN_PLUS, pressed),
        PhysicalKey::Backspace => set_bits(buttons, usb::BTN_MINUS, pressed),
        PhysicalKey::KeyH => set_bits(buttons, usb::BTN_HOME, pressed),
        PhysicalKey::KeyA => set_bits(nunchuk_buttons, usb::NUNCHUK_BTN_C, pressed),
        PhysicalKey::KeyS => set_bits(nunchuk_buttons, usb::NUNCHUK_BTN_Z, pressed),
        PhysicalKey::KeyD => *shake = pressed,
        PhysicalKey::KeyI => set_bits(buttons, usb::BTN_UP, pressed),
        PhysicalKey::KeyK => set_bits(buttons, usb::BTN_DOWN, pressed),
        PhysicalKey::KeyJ => set_bits(buttons, usb::BTN_LEFT, pressed),
        PhysicalKey::KeyL => set_bits(buttons, usb::BTN_RIGHT, pressed),
        _ => {}
    }
}
