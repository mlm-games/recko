#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::path::PathBuf;

use clap::Parser;
use repose_core::runtime::Scheduler;
use repose_core::{Modifier, RenderContext, UnitExt, View};
use repose_ui::{Column, Text, ViewExt};
use tracing_subscriber::EnvFilter;

mod banner;
mod cache;
mod config;
mod game;
mod keybinds;
mod launcher;
mod library;
mod library_disc;
mod player;
mod setup;
mod theme;
mod update;
mod widgets;

#[derive(Parser, Debug, Clone)]
#[command(version, about = "Recko: A humble GameCube/Wii emulator")]
struct Args {
    #[arg(
        long,
        default_value_t = false,
        requires = "console_files",
        help = "Use Starlet LLE instead of HLE"
    )]
    starlet_lle: bool,

    #[command(flatten)]
    console: Option<recko::ConsoleFiles>,

    #[arg(long)]
    gcn: Option<PathBuf>,
    #[arg(long)]
    wii: Option<PathBuf>,
}

fn save_config(launcher: &launcher::Launcher) {
    if let Err(err) = config::save(&config::config_path(), &launcher.config) {
        tracing::warn!(%err, "failed to save config");
    }
}

fn main() -> anyhow::Result<()> {
    if tracing::level_filters::STATIC_MAX_LEVEL != tracing::level_filters::LevelFilter::OFF {
        tracing_subscriber::fmt()
            .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")))
            .init();
    }

    let args = Args::parse();
    let _ = (&args.gcn, &args.wii, &args.console, args.starlet_lle);

    let config = repose_platform::AppConfig {
        common: repose_platform::ReposeOptions::default(),
        window_title: "Recko".into(),
        window_size: (960, 720),
        fullscreen: false,
        enable_inspector: false,
    };

    let runtime = std::sync::Arc::new(tokio::runtime::Runtime::new().expect("tokio runtime"));
    let launcher = std::rc::Rc::new(std::cell::RefCell::new(launcher::Launcher::default()));
    {
        let mut launcher = launcher.borrow_mut();
        launcher.runtime = Some(runtime);
        launcher.config = config::load(&config::config_path());
        apply_global_theme(launcher.config.theme);
        launcher.cache = cache::load(&cache::cache_path());
        launcher.adopt_cache();
        let setup = setup::Setup::new(&launcher.config, None, None);
        if setup.needed(&launcher.config, config::config_path().is_file()) {
            launcher.setup = Some(setup);
        }
    }
    let actions: launcher::Actions = Default::default();
    let root = {
        let launcher = launcher.clone();
        let actions = actions.clone();
        let mut prev_held: std::collections::HashSet<repose_core::input::PhysicalKey> =
            std::collections::HashSet::new();
        let mut game_input = player::game_view::GameInput::default();
        let mut capture = player::mouse_capture::MouseCapture::default();
        let mut captured = true;
        let mut fullscreen = false;
        move |sched: &mut Scheduler, ctx: &RenderContext| -> View {
            let playing = launcher.borrow().player.clone();
            match playing {
                Some(player) => {
                    // Clicking after a release re-captures the mouse, and that
                    // click must not also reach the emulated pad.
                    if !captured && sched.mouse_primary {
                        captured = true;
                        sched.mouse_primary = false;
                    }
                    let mut hotkeys = Vec::new();
                    game_input.sync(&player, sched, |hotkey| hotkeys.push(hotkey));
                    for hotkey in hotkeys {
                        match hotkey {
                            keybinds::Hotkey::ReleaseMouse => captured = false,
                            keybinds::Hotkey::Pause => player.toggle_pause(),
                            keybinds::Hotkey::Uncapped => {
                                player.toggle_throttle();
                            }
                            keybinds::Hotkey::SaveState => player.request_save_state(),
                            keybinds::Hotkey::LoadState => player.request_load_state(),
                            keybinds::Hotkey::Fullscreen => {
                                fullscreen = !fullscreen;
                                sched.request_fullscreen(fullscreen);
                            }
                            keybinds::Hotkey::Screenshot => save_screenshot(&player),
                            keybinds::Hotkey::Overlay => {
                                let mut launcher = launcher.borrow_mut();
                                launcher.overlay = !launcher.overlay;
                            }
                        }
                    }
                    capture.set(sched, captured);
                }
                None => {
                    captured = true;
                    capture.set(sched, false);
                }
            }
            {
                let mut launcher = launcher.borrow_mut();
                if let Some(target) = launcher.capture
                    && let Some(key) = sched.held_keys.difference(&prev_held).min_by_key(|key| key.name()).copied()
                {
                    match keybinds::key_name(key) {
                        Some(name) => {
                            *keybinds::field(&mut launcher.config.keyboard, target) = Some(name.to_owned());
                            launcher.capture = None;
                            self::save_config(&launcher);
                        }
                        None => tracing::debug!(?key, "capture ignored an unsupported key"),
                    }
                }
            }
            {
                let capturing = launcher.borrow().capture.is_some();
                let playing = launcher.borrow().player.is_some();
                if !capturing && !playing {
                    let pressed = |key: repose_core::input::PhysicalKey| {
                        sched.held_keys.contains(&key) && !prev_held.contains(&key)
                    };
                    let mut launcher = launcher.borrow_mut();
                    let filtered: Vec<usize> = launcher.filtered().iter().map(|(index, _)| *index).collect();
                    if !filtered.is_empty() {
                        let pos = filtered
                            .iter()
                            .position(|index| *index == launcher.selected)
                            .unwrap_or(0);
                        launcher.selected = filtered[pos];
                        if pressed(repose_core::input::PhysicalKey::ArrowDown) {
                            launcher.selected = filtered[(pos + 1) % filtered.len()];
                        }
                        if pressed(repose_core::input::PhysicalKey::ArrowUp) {
                            launcher.selected = filtered[(pos + filtered.len() - 1) % filtered.len()];
                        }
                        let selected = launcher.selected;
                        if pressed(repose_core::input::PhysicalKey::Enter) {
                            launcher.launch(selected);
                        }
                    }
                }
            }
            prev_held.clone_from(&sched.held_keys);
            let view = {
                let mut launcher = launcher.borrow_mut();
                launcher.poll_scan();
                launcher.poll_picks();
                launcher.poll_updates();
                launcher.poll_setup();
                launcher.poll_pad_capture();
                launcher.poll_toasts();
                launcher.sync_query();
                launcher.view(ctx, &actions)
            };
            for action in actions.borrow_mut().drain(..) {
                match action {
                    launcher::Action::GameClicked(index) => {
                        let mut launcher = launcher.borrow_mut();
                        let now = std::time::Instant::now();
                        let double = launcher.last_click.is_some_and(|(last, at)| {
                            last == index && now.duration_since(at) < std::time::Duration::from_millis(400)
                        });
                        launcher.selected = index;
                        launcher.last_click = Some((index, now));
                        if double {
                            launcher.launch(index);
                        }
                    }
                    launcher::Action::ClosePlayer => launcher.borrow_mut().player = None,
                    launcher::Action::Rescan => launcher.borrow_mut().start_scan(),
                    launcher::Action::PickFolder(platform) => launcher
                        .borrow_mut()
                        .request_pick(launcher::PickRequest::Folder(platform)),
                    launcher::Action::PlayerResume => {
                        if let Some(player) = launcher.borrow().player.clone() {
                            player.toggle_pause();
                        }
                    }
                    launcher::Action::PlayerSaveState => {
                        if let Some(player) = launcher.borrow().player.clone() {
                            player.request_save_state();
                        }
                    }
                    launcher::Action::PlayerLoadState => {
                        if let Some(player) = launcher.borrow().player.clone() {
                            player.request_load_state();
                        }
                    }
                    launcher::Action::PlayerScreenshot => {
                        if let Some(player) = launcher.borrow().player.clone() {
                            save_screenshot(&player);
                        }
                    }
                    launcher::Action::PlayerToggleOverlay => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.overlay = !launcher.overlay;
                    }
                    launcher::Action::CaptureBind(target) => {
                        launcher.borrow_mut().arm_pad_capture(target);
                    }
                    launcher::Action::PickDol(platform) => {
                        launcher.borrow_mut().request_pick(launcher::PickRequest::Dol(platform))
                    }
                    launcher::Action::BootSystemMenu => {
                        let mut launcher = launcher.borrow_mut();
                        let config = launcher.config.clone();
                        let game = game::Game::system_menu();
                        launcher.player = Some(player::state::PlayerState::new(&game, &config, None));
                    }
                    launcher::Action::PickGameFile => {
                        launcher.borrow_mut().request_pick(launcher::PickRequest::GameFile)
                    }
                    launcher::Action::SetupPick(field) => launcher.borrow_mut().setup_pick(field),
                    launcher::Action::SetupToggleAdvanced => {
                        if let Some(setup) = launcher.borrow_mut().setup.as_mut() {
                            setup.toggle_advanced();
                        }
                    }
                    launcher::Action::SetupBack => launcher.borrow_mut().setup_step(false),
                    launcher::Action::SetupNext => launcher.borrow_mut().setup_step(true),
                    launcher::Action::SetupInstall => launcher.borrow_mut().setup_install(),
                    launcher::Action::CheckForUpdates => {
                        launcher.borrow_mut().request_update_check();
                    }
                    launcher::Action::ToggleNunchuk => {
                        let mut launcher = launcher.borrow_mut();
                        let wii = &mut launcher.config.input.wii;
                        wii.nunchuk_attached = Some(!wii.nunchuk_attached.unwrap_or(true));
                        self::save_config(&launcher);
                    }
                    launcher::Action::ToggleLeftStickDpad => {
                        let mut launcher = launcher.borrow_mut();
                        let wii = &mut launcher.config.input.wii;
                        wii.left_stick_dpad = Some(!wii.left_stick_dpad.unwrap_or(false));
                        self::save_config(&launcher);
                    }
                    launcher::Action::ToggleStickDpad => {
                        let mut launcher = launcher.borrow_mut();
                        let wii = &mut launcher.config.input.wii;
                        wii.stick_dpad = Some(!wii.stick_dpad.unwrap_or(false));
                        self::save_config(&launcher);
                    }
                    launcher::Action::WiiPreset(id) => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.select_wii_preset(id);
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::WiiPresetReset => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.reset_wii_preset();
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::SetUpscale(scale) => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.upscale = scale;
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::SetAspect(aspect) => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.aspect = aspect;
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::ToggleAbout => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.show_about = !launcher.show_about;
                    }
                    launcher::Action::ToggleSetting(setting) => {
                        let mut launcher = launcher.borrow_mut();
                        let config = &mut launcher.config;
                        match setting {
                            launcher::Setting::IplHle => config.ipl_hle = !config.ipl_hle,
                            launcher::Setting::SkipIpl => config.skip_ipl = !config.skip_ipl,
                            launcher::Setting::StarletLle => config.starlet_lle = !config.starlet_lle,
                            launcher::Setting::MemoryCard => {
                                config.memcard_enabled = !config.memcard_enabled;
                            }
                            launcher::Setting::Sram => config.sram_enabled = !config.sram_enabled,
                            launcher::Setting::TexturePacks => {
                                config.texture_packs = !config.texture_packs;
                            }
                        }
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::SetPointerSource(source) => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.input.wii.pointer = Some(source.to_owned());
                        self::save_config(&launcher);
                    }
                    launcher::Action::AdjustSensitivity(delta) => {
                        let mut launcher = launcher.borrow_mut();
                        let current = launcher.config.input.wii.pointer_sensitivity.unwrap_or(1.0);
                        launcher.config.input.wii.pointer_sensitivity = Some((current + delta).clamp(0.1, 10.0));
                        self::save_config(&launcher);
                    }
                    launcher::Action::InputTab(tab) => launcher.borrow_mut().input_tab = tab,
                    launcher::Action::KeyboardTab(tab) => launcher.borrow_mut().keyboard_tab = tab,
                    launcher::Action::CaptureKey(target) => launcher.borrow_mut().capture = Some(target),
                    launcher::Action::ToggleInputSettings => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.show_input = !launcher.show_input;
                        if !launcher.show_input {
                            launcher.capture = None;
                            launcher.pad_capture = None;
                        }
                    }
                    launcher::Action::ToggleInvert(target) => {
                        let mut launcher = launcher.borrow_mut();
                        let field = widgets::input_settings::invert_field(&mut launcher.config.input, target);
                        *field = Some(!field.unwrap_or(false));
                        self::save_config(&launcher);
                    }
                    launcher::Action::ToggleCpu => {
                        let mut launcher = launcher.borrow_mut();
                        launcher.cpu = match launcher.cpu {
                            game::CpuMode::Jit => game::CpuMode::Interpreter,
                            game::CpuMode::Interpreter => game::CpuMode::Jit,
                        };
                    }
                    launcher::Action::SetTheme(preference) => {
                        apply_global_theme(preference);
                        let mut launcher = launcher.borrow_mut();
                        launcher.config.theme = preference;
                        if let Err(err) = config::save(&config::config_path(), &launcher.config) {
                            tracing::warn!(%err, "failed to save config");
                        }
                    }
                    launcher::Action::OpenUrl(url) => {
                        if let Err(err) = webbrowser::open(url) {
                            tracing::warn!(%err, url, "failed to open url");
                        }
                    }
                    launcher::Action::Quit => std::process::exit(0),
                }
            }
            view
        }
    };

    repose_platform::run_desktop_app_with_config(root, config)?;
    Ok(())
}

/// Keep Repose's own (Material) theme in step with the palette choice, so M3
/// widgets and the hand-styled views agree on light or dark.
fn apply_global_theme(preference: game::ThemePreference) {
    let dark = matches!(theme::resolve(preference), theme::Mode::Dark);
    repose_core::locals::set_theme_default(if dark {
        repose_core::Theme::dark()
    } else {
        repose_core::Theme::light()
    });
}

fn save_screenshot(player: &player::state::PlayerState) {
    let Some(frame) = player.capture_frame() else {
        return;
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    backend_wgpu::capture::save_png_async(format!("screenshot-{stamp}.png").into(), frame, true);
}
