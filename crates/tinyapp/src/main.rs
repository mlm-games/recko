mod app;
mod audio;
mod thread;

#[cfg(not(feature = "hotpath-alloc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "hotpath-alloc")]
#[derive(Default)]
struct DefaultMiMalloc;
#[cfg(feature = "hotpath-alloc")]
unsafe impl std::alloc::GlobalAlloc for DefaultMiMalloc {
    #[inline]
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe { std::alloc::GlobalAlloc::alloc(&mimalloc::MiMalloc, layout) }
    }
    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::GlobalAlloc::dealloc(&mimalloc::MiMalloc, ptr, layout) }
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe { std::alloc::GlobalAlloc::alloc_zeroed(&mimalloc::MiMalloc, layout) }
    }
    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        unsafe { std::alloc::GlobalAlloc::realloc(&mimalloc::MiMalloc, ptr, layout, new_size) }
    }
}

#[cfg(feature = "hotpath-alloc")]
#[global_allocator]
static GLOBAL: hotpath::CountingAllocator<DefaultMiMalloc> = hotpath::CountingAllocator::new();

use backend_wgpu::sink::TargetAspect;
use clap::error::ErrorKind;
use clap::{CommandFactory, Parser};
use recko::audio::{EmptyAudioSink, MultiplexAudioSink};
use recko::flipper::si::pad::{self, PadStatus, STICK_CENTER, STICK_MAX, STICK_MIN, TRIGGER_MAX, TRIGGER_MIN};
use recko::gamecube::GameCube;
use recko::hollywood::starlet::hle::usb as wiimote;
use recko::system::{self, System, SystemId};
use recko::wii::Wii;
use recko::{ConsoleFiles, HostInput};
use image::Dol;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use repose_core::input::PhysicalKey;

#[derive(Parser)]
#[command(
    about = "GameCube/Wii emulator",
    after_help = "Repository: https://github.com/ioncodes/recko"
)]
struct Args {
    /// Boot BootMii's armboot.bin with an SD card folder.
    #[arg(
        long,
        requires = "sd_card",
        requires = "console_files",
        conflicts_with_all = ["system_menu", "dol", "ipl", "dvd"]
    )]
    bootmii: Option<String>,

    /// Folder to import into an in-memory FAT SD card.
    #[arg(long, value_name = "FOLDER")]
    sd_card: Option<std::path::PathBuf>,

    /// Boot the Wii System Menu from NAND using Starlet LLE. Allows --dvd.
    #[arg(long, requires = "console_files", conflicts_with_all = ["dol", "ipl"])]
    system_menu: bool,
    #[arg(
        long,
        default_value_t = false,
        requires = "console_files",
        help = "Use Starlet LLE instead of HLE"
    )]
    starlet_lle: bool,

    #[command(flatten)]
    console: Option<ConsoleFiles>,

    /// Path to the DOL file (GameCube homebrew by default)
    #[arg(long)]
    dol: Option<String>,

    /// Boot the DOL as a Wii executable instead of GameCube
    #[arg(long)]
    wii: bool,

    /// Path to an IPL file (boot the real GameCube IPL)
    #[arg(long)]
    ipl: Option<String>,

    /// Patch the IPL to skip directly to disc boot
    #[arg(long)]
    skip_ipl: bool,

    /// Path to a disc image (.iso or .rvz). System (GameCube vs Wii) is
    /// autodetected from the disc magic; Wii discs require .rvz format.
    #[arg(long)]
    dvd: Option<String>,

    /// Use immediate present mode (no vsync)
    #[arg(long)]
    immediate: bool,

    /// Disable Dolphin texture replacements from the texturepacks directory
    #[arg(long)]
    no_texture_packs: bool,

    /// Override the texture pack root (defaults to texturepacks in the data directory)
    #[arg(long)]
    texture_pack_dir: Option<std::path::PathBuf>,

    /// Disable ANSI escape codes
    #[arg(long)]
    no_ansi: bool,

    /// Path to a DSP IROM binary (defaults to Dolphin's DSP ROM)
    #[arg(long)]
    dsp: Option<String>,

    /// Path to a DSP coefficient ROM binary (defaults to Dolphin's DSP ROM)
    #[arg(long)]
    coef: Option<String>,

    /// Path to a Lua script for scripting hooks
    #[cfg(feature = "scripting")]
    #[arg(long)]
    script: Option<String>,

    /// Display aspect ratio: auto (16:9 Wii / 4:3 GC), 4:3, 16:9, stretch.
    /// On Wii this also sets the console's widescreen setting (SYSCONF IPL.AR).
    #[arg(long, default_value = "auto")]
    aspect: String,

    /// Integer internal resolution multiplier: 1 (native) to 4
    #[arg(long, default_value_t = 1)]
    upscale: u32,

    /// Disable audio output
    #[arg(long)]
    no_audio: bool,

    /// Disable audio-driven framerate cap; emu runs as fast as possible
    #[arg(long)]
    no_cap: bool,

    #[command(flatten)]
    debug: recko::debug::DebugOptions,

    /// Show a small centered window and block until space is pressed before booting
    #[arg(long)]
    wait: bool,

    /// Wiimote pointer source: auto, gyro, stick, touchpad, or mouse
    #[arg(long, default_value = "mouse")]
    pointer: String,

    /// Start with the Nunchuk detached (F8 toggles attachment)
    #[arg(long)]
    no_nunchuk: bool,

    /// Hold the Wiimote sideways (F9 toggles orientation)
    #[arg(long)]
    sideways: bool,

    /// Force interpreter dispatch for CPU/DSP/Vertex (default: JIT)
    #[arg(long)]
    interpreter: bool,

    /// Record a Dolphin-compatible .dff FIFO dump to this path, from the
    /// first presented frame until the app exits
    #[arg(long)]
    fifo_record: Option<String>,

    /// Path to a GameCube Slot A memory card image (.raw), created blank if
    /// missing. No card is attached unless this is given.
    #[arg(long)]
    memcard: Option<String>,

    /// Path to a GameCube SRAM image (64 bytes), persisting console settings,
    /// clock bias and the memory card flash id across runs. Created on first
    /// write. The IPL boot uses an in-memory default if this is not given.
    #[arg(long)]
    sram: Option<String>,

    /// Load a savestate file right after boot. F5 saves and F7 loads at any
    /// time; the state file lives in the per-game cache directory next to the
    /// JIT caches.
    #[arg(long)]
    load_state: Option<String>,

    #[arg(long, help = "Disable loading and saving disk JIT caches")]
    no_jit_cache: bool,
}

pub struct SavestateRequests {
    pub save: AtomicBool,
    pub load: AtomicBool,
    pub status: Mutex<Option<String>>,
}

fn main() {
    #[cfg(feature = "hotpath")]
    let _hotpath_guard = hotpath::HotpathGuardBuilder::new("main")
        .percentiles(&[50.0, 95.0, 99.0])
        .functions_limit(64)
        .build();

    let args = Args::parse();

    let present_mode = if args.immediate || args.no_cap {
        wgpu::PresentMode::AutoNoVsync
    } else {
        wgpu::PresentMode::Fifo
    };

    if tracing::level_filters::STATIC_MAX_LEVEL != tracing::level_filters::LevelFilter::OFF {
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"))
            .add_directive("wgpu_core=warn".parse().unwrap())
            .add_directive("wgpu_hal=warn".parse().unwrap())
            .add_directive("naga=warn".parse().unwrap());

        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(!args.no_ansi)
            .with_env_filter(env_filter)
            .init();
    }

    // Boot dispatch:
    //   --dol           : GameCube homebrew (with_image), or Wii if --wii
    //   --ipl [+ --dvd] : GameCube real IPL boot (with_ipl)
    //   --dvd <path>    : autodetect Wii vs GC, HLE boot via apploader
    //   --system-menu [+ --dvd] or no boot input: Wii System Menu from NAND
    let sd_card = args
        .sd_card
        .as_ref()
        .map_or_else(recko::sdcard::SdCard::default, |path| {
            recko::sdcard::SdCard::from_folder(path)
                .unwrap_or_else(|err| panic!("failed to create SD card from {}: {err}", path.display()))
        });

    if let Some(armboot) = &args.bootmii {
        let armboot = std::fs::read(armboot).expect("failed to read BootMii ARM image");

        let mut emulator = Wii::boot_bootmii(args.required_console(), armboot, sd_card);
        configure(&mut emulator, &args);
        run(emulator, present_mode, &args, Some("BootMii".to_string()));
    } else if args.system_menu || (args.dol.is_none() && args.ipl.is_none() && args.dvd.is_none()) {
        let mut emulator = Wii::boot_system_menu(args.required_console(), sd_card);
        if let Some(ref dvd_path) = args.dvd {
            emulator.insert_dvd(load_dvd(dvd_path));
        }
        configure(&mut emulator, &args);
        run(emulator, present_mode, &args, Some("SystemMenu".to_string()));
    } else if let Some(ref dol) = args.dol {
        let data = std::fs::read(dol).expect("failed to read DOL");
        let game_id = recko::jit::cache::dol_cache_id(&data);
        let dol = Dol::parse(data);
        if args.wii {
            let mut emulator = Wii::with_image_and_starlet_lle(&dol, args.starlet_lle_console(), sd_card);
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, Some(game_id));
        } else {
            let mut emulator = GameCube::with_image(&dol);
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, Some(game_id));
        }
    } else if let Some(ref ipl_path) = args.ipl {
        let ipl_data = std::fs::read(ipl_path).expect("failed to read IPL");
        let mut emulator = GameCube::with_ipl(&ipl_data, args.skip_ipl);
        let game_id = if let Some(ref dvd_path) = args.dvd {
            let dvd = load_dvd(dvd_path);
            let game_id = dvd.header().game_id();
            emulator.insert_dvd(dvd);
            Some(game_id)
        } else {
            None
        };
        configure(&mut emulator, &args);
        run(emulator, present_mode, &args, game_id);
    } else if let Some(ref dvd_path) = args.dvd {
        let dvd = load_dvd(dvd_path);
        let game_id = dvd.header().game_id();
        if dvd.header().is_wii() {
            tracing::info!("Detected Wii disc, booting via apploader HLE");
            let builder = Wii::apploader_hle(dvd)
                .starlet_lle(args.starlet_lle_console().cloned())
                .sd_card(sd_card);
            #[cfg(feature = "scripting")]
            let builder = if let Some(ref path) = args.script {
                let host = scripting::LuaHost::from_file(path).expect("failed to load script");
                builder.lua_host(Box::new(host))
            } else {
                builder
            };
            let mut emulator = builder.build();
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, Some(game_id));
        } else {
            tracing::info!("Detected GameCube disc, booting via IPL HLE");
            let mut emulator = GameCube::with_ipl_hle(dvd);
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, Some(game_id));
        }
    }
}

impl Args {
    fn required_console(&self) -> &ConsoleFiles {
        self.console.as_ref().unwrap_or_else(|| {
            Self::command()
                .error(
                    ErrorKind::MissingRequiredArgument,
                    "Starlet LLE requires --boot0, --otp and --nand",
                )
                .exit()
        })
    }

    fn starlet_lle_console(&self) -> Option<&ConsoleFiles> {
        self.console.as_ref().filter(|_| self.starlet_lle)
    }
}

fn load_dvd(path: &str) -> Box<dyn image::Dvd> {
    image::load_dvd(std::fs::read(path).expect("failed to read DVD"))
}

fn initial_input<const SYSTEM: SystemId>(args: &Args) -> HostInput {
    HostInput::neutral_for(SYSTEM).with_wii_options(!args.no_nunchuk, args.sideways)
}

fn configure<const SYSTEM: SystemId>(emulator: &mut System<SYSTEM>, args: &Args) {
    emulator.set_execution_mode(if args.interpreter {
        recko::ExecutionMode::Interpreter
    } else {
        recko::ExecutionMode::Jit
    });

    if SYSTEM == system::WII {
        let widescreen = TargetAspect::from_arg(&args.aspect, true).is_widescreen();
        emulator.starlet.set_widescreen(widescreen);
    }

    if let Some(ref dsp_path) = args.dsp {
        let dsp_data = std::fs::read(dsp_path).expect("failed to read DSP IROM");
        emulator.dsp.load_irom(&dsp_data);
    }

    if let Some(ref coef_path) = args.coef {
        let coef_data = std::fs::read(coef_path).expect("failed to read DSP coefficient ROM");
        emulator.dsp.load_coef(&coef_data);
    }

    if SYSTEM == recko::GC {
        if let Some(path) = &args.memcard {
            emulator.insert_memory_card(0, Some(std::path::PathBuf::from(path)), 256);
        }

        if let Some(path) = &args.sram {
            emulator.set_sram_path(std::path::PathBuf::from(path));
        }
    }

    #[cfg(feature = "scripting")]
    if let Some(ref path) = args.script {
        // Already attached for Wii apploader HLE; only attach here for other
        // boot paths.
        if !emulator.has_hook_host() {
            let host = scripting::LuaHost::from_file(path).expect("failed to load script");
            emulator.set_hook_host(Box::new(host));
        }
    }

    emulator.apply_host_input(&initial_input::<SYSTEM>(args));

    args.debug.apply(emulator);
}

fn run<const SYSTEM: SystemId>(
    mut emulator: System<SYSTEM>,
    present_mode: wgpu::PresentMode,
    args: &Args,
    game_id: Option<String>,
) {
    let target_aspect = TargetAspect::from_arg(&args.aspect, SYSTEM == system::WII);

    let audio_stream = install_audio_sink(args, &mut emulator);
    let fps_shared = emulator.fps_counter.shared();
    let input = Arc::new(Mutex::new(initial_input::<SYSTEM>(args)));

    let shutdown_requested = Arc::new(AtomicBool::new(false));
    {
        let shutdown = shutdown_requested.clone();
        if let Err(err) = ctrlc::set_handler(move || {
            if shutdown.swap(true, Ordering::Relaxed) {
                std::process::exit(69);
            }
            tracing::info!("Ctrl+C received, requesting graceful shutdown");
            repose_core::request_frame_globally();
        }) {
            tracing::warn!(?err, "failed to install Ctrl+C handler");
        }
    }

    let savestate_requests = Arc::new(SavestateRequests {
        save: AtomicBool::new(false),
        load: AtomicBool::new(false),
        status: Mutex::new(None),
    });
    let savestate_path = recko::savestate::state_path(game_id.as_deref());
    let cache_game_id = game_id.clone().filter(|_| !args.no_jit_cache);

    if let Some(ref path) = args.load_state {
        match emulator.load_state_from_file(std::path::Path::new(path)) {
            Ok(()) => tracing::info!(path, "savestate loaded"),
            Err(err) => tracing::error!(%err, path, "failed to load savestate, booting normally"),
        }
    }

    if let Some(ref id) = cache_game_id {
        let (ppc_c, ppc_s, dsp_c, dsp_s, vtx_c, vtx_s) = emulator.load_jit_cache(id);
        if ppc_c > 0 || dsp_c > 0 || vtx_c > 0 || ppc_s > 0 || dsp_s > 0 || vtx_s > 0 {
            tracing::info!(
                game = id.as_str(),
                ppc_compiled = ppc_c,
                ppc_skipped = ppc_s,
                dsp_compiled = dsp_c,
                dsp_skipped = dsp_s,
                vtx_compiled = vtx_c,
                vtx_skipped = vtx_s,
                "JIT cache loaded",
            );
        }
    }

    let mut input_config = hostinput::InputConfig::default();
    input_config.wii.pointer = Some(args.pointer.clone());
    input_config.wii.nunchuk_attached = Some(!args.no_nunchuk);
    input_config.wii.sideways = Some(args.sideways);

    let texture_pack = (!args.no_texture_packs).then(|| {
        game_id.as_deref().map(|id| {
            let root = args
                .texture_pack_dir
                .clone()
                .unwrap_or_else(|| recko::paths::resolve("texturepacks"));
            (root, id.to_owned())
        })
    }).flatten();

    let shared = Arc::new(app::Shared::new(
        input,
        Arc::new(AtomicBool::new(!args.wait)),
        shutdown_requested,
        fps_shared,
        target_aspect,
        args.upscale,
        texture_pack,
        savestate_requests,
        app::Boot {
            emulator,
            input_config,
            cache_game_id,
            fifo_record: args.fifo_record.clone(),
            savestate_path,
            throttle: !args.no_cap,
        },
    ));

    let config = repose_platform::AppConfig {
        common: repose_platform::ReposeOptions {
            present_mode: match present_mode {
                wgpu::PresentMode::AutoNoVsync => repose_core::PresentModePref::Immediate,
                _ => repose_core::PresentModePref::Fifo,
            },
            ..Default::default()
        },
        window_title: "Tiny Recko".into(),
        window_size: initial_window_size(target_aspect),
        fullscreen: false,
        enable_inspector: false,
    };

    let root = app::root(shared.clone());
    repose_platform::run_desktop_app_with_config(root, config).expect("failed to run the Repose app");

    shared.shutdown.store(true, Ordering::Relaxed);
    if let Some(handle) = shared.thread.lock().unwrap().take()
        && let Err(err) = handle.join()
    {
        tracing::error!(?err, "emu thread panicked");
    }

    drop(audio_stream);
}

fn install_audio_sink<const SYSTEM: SystemId>(args: &Args, emulator: &mut System<SYSTEM>) -> Option<cpal::Stream> {
    let emulated_rate = emulator.ai.control.aid_sample_rate_hz();

    let mut sinks = args.debug.audio_sinks(emulated_rate);
    let mut stream: Option<cpal::Stream> = None;

    if !args.no_audio {
        match audio::open(emulated_rate) {
            Ok(backend) => {
                sinks.push(Box::new(backend.sink));
                stream = Some(backend.stream);
            }
            Err(err) => {
                tracing::warn!(?err, "Failed to open CPAL output; running silent");
            }
        }
    }

    emulator.audio_sink = match sinks.len() {
        0 => Box::new(EmptyAudioSink),
        1 => sinks.into_iter().next().unwrap(),
        _ => Box::new(MultiplexAudioSink::new(sinks)),
    };

    stream
}

#[inline(always)]
fn set_bit<T: std::ops::BitOrAssign + std::ops::BitAndAssign + std::ops::Not<Output = T> + Copy>(
    bits: &mut T,
    mask: T,
    on: bool,
) {
    if on {
        *bits |= mask;
    } else {
        *bits &= !mask;
    }
}

fn update_pad(pad: &mut PadStatus, key: PhysicalKey, pressed: bool) {
    match key {
        // Analog stick
        PhysicalKey::ArrowUp => pad.stick_y = if pressed { STICK_MAX } else { STICK_CENTER },
        PhysicalKey::ArrowDown => pad.stick_y = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowLeft => pad.stick_x = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowRight => pad.stick_x = if pressed { STICK_MAX } else { STICK_CENTER },

        // Face buttons
        PhysicalKey::KeyX => self::set_bit(&mut pad.buttons, pad::A, pressed),
        PhysicalKey::KeyZ => self::set_bit(&mut pad.buttons, pad::B, pressed),
        PhysicalKey::KeyC => self::set_bit(&mut pad.buttons, pad::X, pressed),
        PhysicalKey::KeyV => self::set_bit(&mut pad.buttons, pad::Y, pressed),
        PhysicalKey::Enter => self::set_bit(&mut pad.buttons, pad::START, pressed),

        // Triggers
        PhysicalKey::KeyA => {
            self::set_bit(&mut pad.buttons, pad::L, pressed);
            pad.trigger_left = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyS => {
            self::set_bit(&mut pad.buttons, pad::R, pressed);
            pad.trigger_right = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyD => self::set_bit(&mut pad.buttons, pad::Z, pressed),

        // D-pad
        PhysicalKey::KeyI => self::set_bit(&mut pad.buttons, pad::DPAD_UP, pressed),
        PhysicalKey::KeyK => self::set_bit(&mut pad.buttons, pad::DPAD_DOWN, pressed),
        PhysicalKey::KeyJ => self::set_bit(&mut pad.buttons, pad::DPAD_LEFT, pressed),
        PhysicalKey::KeyL => self::set_bit(&mut pad.buttons, pad::DPAD_RIGHT, pressed),

        _ => {}
    }
}

pub fn update_wiimote_keys(buttons: &mut u16, key: PhysicalKey, pressed: bool) {
    let mask = match key {
        PhysicalKey::Digit1 => wiimote::BTN_ONE,
        PhysicalKey::Digit2 => wiimote::BTN_TWO,
        PhysicalKey::Home => wiimote::BTN_HOME,
        PhysicalKey::Minus => wiimote::BTN_MINUS,
        PhysicalKey::Equal => wiimote::BTN_PLUS,
        PhysicalKey::ArrowUp => wiimote::BTN_UP,
        PhysicalKey::ArrowDown => wiimote::BTN_DOWN,
        PhysicalKey::ArrowLeft => wiimote::BTN_LEFT,
        PhysicalKey::ArrowRight => wiimote::BTN_RIGHT,
        _ => return,
    };
    self::set_bit(buttons, mask, pressed);
}

pub fn update_wiimote_motion_keys(shake: &mut bool, key: PhysicalKey, pressed: bool) {
    if let PhysicalKey::ShiftLeft = key {
        *shake = pressed;
    }
}

pub fn update_nunchuk_keys(buttons: &mut u8, stick_x: &mut u8, stick_y: &mut u8, key: PhysicalKey, pressed: bool) {
    use wiimote::{NUNCHUK_STICK_CENTER as C, NUNCHUK_STICK_MAX as MAX, NUNCHUK_STICK_MIN as MIN};
    match key {
        PhysicalKey::KeyW => *stick_y = if pressed { MAX } else { C },
        PhysicalKey::KeyS => *stick_y = if pressed { MIN } else { C },
        PhysicalKey::KeyA => *stick_x = if pressed { MIN } else { C },
        PhysicalKey::KeyD => *stick_x = if pressed { MAX } else { C },
        PhysicalKey::KeyQ => self::set_bit(buttons, wiimote::NUNCHUK_BTN_Z, pressed),
        PhysicalKey::KeyE => self::set_bit(buttons, wiimote::NUNCHUK_BTN_C, pressed),
        _ => {}
    }
}

/// Pick a sensible initial window size for the given target aspect.
fn initial_window_size(target_aspect: TargetAspect) -> (u32, u32) {
    match target_aspect {
        TargetAspect::Stretch => (1280, 720),
        TargetAspect::Ratio(ar) => {
            // 720 lines tall, width derived from AR.
            let h: u32 = 720;
            let w = ((h as f32) * ar).round() as u32;
            (w, h)
        }
    }
}
