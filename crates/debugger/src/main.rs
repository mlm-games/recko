use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use backend_wgpu::sink::TargetAspect;
use clap::Parser;
use image::Dol;
use recko::audio::{EmptyAudioSink, WavAudioSink};
use recko::gamecube::GameCube;
use recko::system::{System, SystemId};
use recko::wii::Wii;
use recko::{ConsoleFiles, HostInput};

use crate::debugger::DebuggerUi;
use crate::render::SharedRender;

mod debugger;
mod render;
mod ui;

#[derive(Parser)]
#[command(
    about = "GameCube/Wii debugger",
    after_help = "Repository: https://github.com/ioncodes/recko"
)]
struct Args {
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

    /// Path to a DSP IROM binary (defaults to Dolphin's DSP ROM)
    #[arg(long)]
    dsp: Option<String>,

    /// Path to a DSP coefficient ROM binary (defaults to Dolphin's DSP ROM)
    #[arg(long)]
    coef: Option<String>,

    /// Path to a symbol file (ELF, IDA .idb, or .i64)
    #[arg(long)]
    symbols: Option<String>,

    /// Path to a Lua script for scripting hooks
    #[arg(long)]
    script: Option<String>,

    /// Display aspect ratio: auto (16:9 Wii / 4:3 GC), 4:3, 16:9, stretch.
    /// On Wii this also sets the console's widescreen setting (SYSCONF IPL.AR).
    #[arg(long, default_value = "auto")]
    aspect: String,

    /// Start with the Nunchuk detached (F8 toggles attachment)
    #[arg(long)]
    no_nunchuk: bool,

    /// Hold the Wiimote sideways (F9 toggles orientation)
    #[arg(long)]
    sideways: bool,

    /// Force interpreter dispatch for CPU/DSP/Vertex (default: JIT)
    #[arg(long)]
    interpreter: bool,

    /// Load a savestate file right after boot
    #[arg(long)]
    load_state: Option<String>,
}

fn main() {
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"))
        .add_directive("wgpu_core=warn".parse().unwrap())
        .add_directive("wgpu_hal=warn".parse().unwrap())
        .add_directive("naga=warn".parse().unwrap());

    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .without_time()
        .init();

    let args = Args::parse();

    let present_mode = if args.immediate {
        wgpu::PresentMode::Immediate
    } else {
        wgpu::PresentMode::Fifo
    };

    if let Some(ref dol) = args.dol {
        let data = std::fs::read(dol).expect("failed to read DOL");
        let game_id = Some(recko::jit::cache::dol_cache_id(&data));
        let dol = Dol::parse(data);
        if args.wii {
            let mut emulator = Wii::with_image_and_starlet_lle(
                &dol,
                args.console.as_ref().filter(|_| args.starlet_lle),
                recko::sdcard::SdCard::default(),
            );
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, game_id);
        } else {
            let mut emulator = GameCube::with_image(&dol);
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, game_id);
        }
    } else if let Some(ref ipl) = args.ipl {
        let mut emulator = GameCube::with_ipl(&std::fs::read(ipl).expect("failed to read IPL"), args.skip_ipl);
        let mut game_id = None;
        if let Some(ref dvd) = args.dvd {
            let dvd = image::load_dvd(std::fs::read(dvd).expect("failed to read DVD"));
            game_id = Some(dvd.header().game_id());
            emulator.insert_dvd(dvd);
        }
        configure(&mut emulator, &args);
        run(emulator, present_mode, &args, game_id);
    } else if let Some(ref dvd_path) = args.dvd {
        let dvd_data = std::fs::read(dvd_path).expect("failed to read DVD");
        let dvd = image::load_dvd(dvd_data);
        let game_id = Some(dvd.header().game_id());
        if dvd.header().is_wii() {
            eprintln!("Detected Wii disc, booting via apploader HLE");
            let console = args.console.clone().filter(|_| args.starlet_lle);
            let mut emulator = Wii::apploader_hle(dvd).starlet_lle(console).build();
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, game_id);
        } else {
            eprintln!("Detected GameCube disc, booting via IPL HLE");
            let mut emulator = GameCube::with_ipl_hle(dvd);
            configure(&mut emulator, &args);
            run(emulator, present_mode, &args, game_id);
        }
    } else {
        panic!("provide one of --dol, --ipl, or --dvd");
    }
}

fn configure<const SYSTEM: SystemId>(emulator: &mut System<SYSTEM>, args: &Args) {
    emulator.set_execution_mode(if args.interpreter {
        recko::ExecutionMode::Interpreter
    } else {
        recko::ExecutionMode::Jit
    });

    if let Some(ref dsp_path) = args.dsp {
        let dsp_data = std::fs::read(dsp_path).expect("failed to read DSP IROM");
        emulator.dsp.load_irom(&dsp_data);
    }

    if let Some(ref coef_path) = args.coef {
        let coef_data = std::fs::read(coef_path).expect("failed to read DSP coefficient ROM");
        emulator.dsp.load_coef(&coef_data);
    }

    if SYSTEM == recko::system::WII {
        let widescreen = TargetAspect::from_arg(&args.aspect, true).is_widescreen();
        emulator.starlet.set_widescreen(widescreen);
    }

    if let Some(ref path) = args.script {
        let host = scripting::LuaHost::from_file(path).expect("failed to load script");
        emulator.set_hook_host(Box::new(host));
    }
}

fn run<const SYSTEM: SystemId>(
    mut emulator: System<SYSTEM>,
    present_mode: wgpu::PresentMode,
    args: &Args,
    game_id: Option<String>,
) {
    let symbols = args
        .symbols
        .as_ref()
        .map(|path| image::loader::load_symbols(std::path::Path::new(path)).expect("failed to load symbols"));

    let input = HostInput::neutral_for(SYSTEM).with_wii_options(!args.no_nunchuk, args.sideways);
    emulator.apply_host_input(&input);

    let emulated_rate = emulator.ai.control.aid_sample_rate_hz();
    emulator.audio_sink = Box::new(WavAudioSink::create("dump.wav", emulated_rate));

    let target_aspect = TargetAspect::from_arg(&args.aspect, SYSTEM == recko::system::WII);
    let shared_render = Arc::new(SharedRender::new(target_aspect, 1));

    let ui = DebuggerUi {
        symbols,
        savestate_path: recko::savestate::state_path(game_id.as_deref()),
        ..DebuggerUi::default()
    };

    if let Some(ref id) = game_id {
        let (ppc_c, ppc_s, dsp_c, dsp_s, vtx_c, vtx_s) = emulator.load_jit_cache(id);
        if ppc_c > 0 || dsp_c > 0 || vtx_c > 0 || ppc_s > 0 || dsp_s > 0 || vtx_s > 0 {
            eprintln!("JIT cache loaded for {id}: ppc {ppc_c}/{ppc_s}, dsp {dsp_c}/{dsp_s}, vtx {vtx_c}/{vtx_s}");
        }
    }

    if let Some(ref path) = args.load_state {
        let path = std::path::Path::new(path);
        match emulator.load_state_from_file(path) {
            Ok(()) => eprintln!("savestate loaded from {}", path.display()),
            Err(err) => eprintln!("failed to load savestate: {err}"),
        }
    }

    emulator.apply_host_input(&input);

    emulator.apply_host_input(&input);

    let shutdown = Arc::new(AtomicBool::new(false));
    {
        let shutdown = shutdown.clone();
        if let Err(err) = ctrlc::set_handler(move || {
            if shutdown.swap(true, Ordering::Relaxed) {
                std::process::exit(69);
            }
            eprintln!("Ctrl+C received, requesting graceful shutdown");
            repose_core::request_frame_globally();
        }) {
            eprintln!("failed to install Ctrl+C handler: {err:?}");
        }
    }

    let emulator = Rc::new(RefCell::new(emulator));

    let config = repose_platform::AppConfig {
        common: repose_platform::ReposeOptions {
            present_mode: match present_mode {
                wgpu::PresentMode::Immediate => repose_core::PresentModePref::Immediate,
                _ => repose_core::PresentModePref::Fifo,
            },
            ..Default::default()
        },
        window_title: "Recko Debugger".into(),
        window_size: initial_window_size(target_aspect),
        fullscreen: false,
        enable_inspector: false,
    };

    let root = ui::root(emulator.clone(), input, ui, shared_render, shutdown, game_id.clone());
    repose_platform::run_desktop_app_with_config(root, config).expect("failed to run the Repose app");

    finish_session(&mut emulator.borrow_mut(), game_id.as_deref());

    std::mem::forget(emulator);
}

fn finish_session<const SYSTEM: SystemId>(emulator: &mut System<SYSTEM>, game_id: Option<&str>) {
    if let Some(id) = game_id {
        match emulator.save_jit_cache(id) {
            Ok((ppc, dsp, vtx)) => {
                eprintln!("saved JIT cache: ppc {ppc} dsp {dsp} vtx {vtx}");
            }
            Err(err) => eprintln!("failed to save JIT cache: {err}"),
        }
    }

    emulator.audio_sink = Box::new(EmptyAudioSink);
}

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
