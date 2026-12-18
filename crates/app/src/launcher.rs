use std::cell::RefCell;
use std::pin::Pin;
use std::rc::Rc;

use futures::stream::Stream;
use futures::{FutureExt, StreamExt};

use repose_core::{
    AlignItems, Color, JustifyContent, Modifier, PaddingValues, RenderContext, ScrollAxisBinding, UnitExt, View,
};
use repose_ui::{Box, Column, Text, TextFieldState, TextStyle, ViewExt, ZStack};

use crate::cache::LibraryCache;
use crate::config::{Config, WiiPresetId};
use crate::game::{AspectMode, CpuMode, Game, Platform, ThemePreference};
use crate::keybinds::KeyTarget;
use crate::library::{self, ScanProgress};
use crate::player::game_view::GameView;
use crate::player::state::PlayerState;
use crate::setup::{Field, Setup, SetupResult, Step};
use crate::theme::Palette;
use crate::widgets::input_settings::{BindTarget, InputTab, InvertTarget, KeyboardTab};
use crate::widgets::{game_row, input_settings, menubar, overlay, search_bar, statusbar};

/// One transient status line.
pub struct Toast {
    pub text: String,
    pub expires: std::time::Instant,
}

/// Top-level menus the menubar can open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Menu {
    File,
    Settings,
    Help,
}

/// UI actions the Repose views queue while building; the root drains them.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    GameClicked(usize),
    ToggleMenu(Menu),
    ToggleCpu,
    SetTheme(ThemePreference),
    OpenUrl(&'static str),
    Quit,
    ClosePlayer,
    InputTab(InputTab),
    ToggleInvert(InvertTarget),
    ToggleInputSettings,
    Rescan,
    KeyboardTab(KeyboardTab),
    CaptureKey(KeyTarget),
    PickFolder(Platform),
    PickGameFile,
    PickDol(Platform),
    BootSystemMenu,
    CheckForUpdates,
    SetPointerSource(&'static str),
    AdjustSensitivity(f32),
    ToggleSetting(Setting),
    ToggleAbout,
    SetUpscale(u32),
    SetAspect(AspectMode),
    WiiPreset(WiiPresetId),
    WiiPresetReset,
    ToggleNunchuk,
    ToggleLeftStickDpad,
    ToggleStickDpad,
    CaptureBind(BindTarget),
    PlayerResume,
    PlayerSaveState,
    PlayerLoadState,
    PlayerScreenshot,
    PlayerToggleOverlay,
    SetupPick(Field),
    SetupToggleAdvanced,
    SetupBack,
    SetupNext,
    SetupInstall,
}

/// Boolean emulation settings the menu can flip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setting {
    IplHle,
    SkipIpl,
    StarletLle,
    MemoryCard,
    Sram,
    TexturePacks,
}

/// A pending native dialog request.
#[derive(Debug, Clone, Copy)]
pub enum PickRequest {
    Folder(Platform),
    GameFile,
    Dol(Platform),
}

/// What a finished native dialog returned.
pub enum Pick {
    Folder(Platform, Option<std::path::PathBuf>),
    GameFile(Option<std::path::PathBuf>),
    Dol(Platform, Option<std::path::PathBuf>),
}

/// One row of an open menu.
pub enum MenuRow {
    Entry {
        label: &'static str,
        checked: Option<bool>,
        action: Action,
    },
    Separator,
    Header(&'static str),
}

pub type Actions = Rc<RefCell<Vec<Action>>>;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum UpdateState {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available(String),
    Unpublished,
    Failed,
}

/// Launcher state the Repose view reads each frame.
#[derive(Default)]
pub struct Launcher {
    pub games: Vec<Game>,
    pub query: String,
    pub selected: usize,
    pub scanning: bool,
    pub cpu: CpuMode,
    pub update: UpdateState,
    pub search: Rc<RefCell<TextFieldState>>,
    pub open_menu: Option<Menu>,
    pub config: Config,
    pub cache: LibraryCache,
    pub scan_rx: Option<Pin<Box<dyn Stream<Item = ScanProgress> + Send>>>,
    pub pick_rx: Option<std::sync::mpsc::Receiver<Pick>>,
    pub update_rx: Option<std::sync::mpsc::Receiver<crate::update::Outcome>>,
    pub setup: Option<Setup>,
    pub setup_rx: Option<std::sync::mpsc::Receiver<SetupResult>>,
    pub runtime: Option<std::sync::Arc<tokio::runtime::Runtime>>,
    pub input_tab: InputTab,
    pub keyboard_tab: KeyboardTab,
    pub capture: Option<KeyTarget>,
    pub pad_capture: Option<BindTarget>,
    pub pad_baseline: u32,
    pub show_input: bool,
    pub show_about: bool,
    pub overlay: bool,
    pub player: Option<std::sync::Arc<PlayerState>>,
    pub last_click: Option<(usize, std::time::Instant)>,
    pub toasts: Vec<Toast>,
}

impl Launcher {
    pub fn palette(&self) -> Palette {
        Palette::for_mode(crate::theme::resolve(self.config.theme))
    }

    /// Games matching the current search, with their library indices.
    pub fn filtered(&self) -> Vec<(usize, &Game)> {
        let query = self.query.to_lowercase();
        self.games
            .iter()
            .enumerate()
            .filter(|(_, game)| game.matches_lc(&query))
            .collect()
    }

    /// Rows of `menu` in its open dropdown.
    pub fn menu_rows(&self, menu: Menu) -> Vec<MenuRow> {
        match menu {
            Menu::File => vec![
                MenuRow::Entry {
                    label: "Open Game",
                    checked: None,
                    action: Action::PickGameFile,
                },
                MenuRow::Entry {
                    label: "Open GameCube DOL",
                    checked: None,
                    action: Action::PickDol(Platform::Gcn),
                },
                MenuRow::Entry {
                    label: "Open Wii DOL",
                    checked: None,
                    action: Action::PickDol(Platform::Wii),
                },
                MenuRow::Entry {
                    label: "Boot Wii System Menu",
                    checked: None,
                    action: Action::BootSystemMenu,
                },
                MenuRow::Separator,
                MenuRow::Entry {
                    label: "Set GameCube Folder",
                    checked: None,
                    action: Action::PickFolder(Platform::Gcn),
                },
                MenuRow::Entry {
                    label: "Set Wii Folder",
                    checked: None,
                    action: Action::PickFolder(Platform::Wii),
                },
                MenuRow::Entry {
                    label: "Rescan Library",
                    checked: None,
                    action: Action::Rescan,
                },
                MenuRow::Separator,
                MenuRow::Entry {
                    label: "Quit",
                    checked: None,
                    action: Action::Quit,
                },
            ],
            Menu::Settings => vec![
                MenuRow::Header("Emulation"),
                MenuRow::Entry {
                    label: "JIT CPU",
                    checked: Some(self.cpu == CpuMode::Jit),
                    action: Action::ToggleCpu,
                },
                MenuRow::Entry {
                    label: "IPL HLE",
                    checked: Some(self.config.ipl_hle),
                    action: Action::ToggleSetting(Setting::IplHle),
                },
                MenuRow::Entry {
                    label: "Skip IPL",
                    checked: Some(self.config.skip_ipl),
                    action: Action::ToggleSetting(Setting::SkipIpl),
                },
                MenuRow::Entry {
                    label: "Starlet LLE",
                    checked: Some(self.config.starlet_lle),
                    action: Action::ToggleSetting(Setting::StarletLle),
                },
                MenuRow::Entry {
                    label: "Memory Card",
                    checked: Some(self.config.memcard_enabled),
                    action: Action::ToggleSetting(Setting::MemoryCard),
                },
                MenuRow::Entry {
                    label: "SRAM",
                    checked: Some(self.config.sram_enabled),
                    action: Action::ToggleSetting(Setting::Sram),
                },
                MenuRow::Entry {
                    label: "Texture Packs",
                    checked: Some(self.config.texture_packs),
                    action: Action::ToggleSetting(Setting::TexturePacks),
                },
                MenuRow::Separator,
                MenuRow::Header("Internal Resolution"),
                MenuRow::Entry {
                    label: "1x (Native)",
                    checked: Some(self.config.upscale == 1),
                    action: Action::SetUpscale(1),
                },
                MenuRow::Entry {
                    label: "2x",
                    checked: Some(self.config.upscale == 2),
                    action: Action::SetUpscale(2),
                },
                MenuRow::Entry {
                    label: "3x",
                    checked: Some(self.config.upscale == 3),
                    action: Action::SetUpscale(3),
                },
                MenuRow::Entry {
                    label: "4x",
                    checked: Some(self.config.upscale == 4),
                    action: Action::SetUpscale(4),
                },
                MenuRow::Separator,
                MenuRow::Header("Aspect Ratio"),
                MenuRow::Entry {
                    label: "Auto (16:9 Wii, 4:3 GC)",
                    checked: Some(self.config.aspect == AspectMode::Auto),
                    action: Action::SetAspect(AspectMode::Auto),
                },
                MenuRow::Entry {
                    label: "4:3",
                    checked: Some(self.config.aspect == AspectMode::Standard),
                    action: Action::SetAspect(AspectMode::Standard),
                },
                MenuRow::Entry {
                    label: "16:9",
                    checked: Some(self.config.aspect == AspectMode::Widescreen),
                    action: Action::SetAspect(AspectMode::Widescreen),
                },
                MenuRow::Entry {
                    label: "Stretch",
                    checked: Some(self.config.aspect == AspectMode::Stretch),
                    action: Action::SetAspect(AspectMode::Stretch),
                },
                MenuRow::Separator,
                MenuRow::Entry {
                    label: "Input Settings",
                    checked: None,
                    action: Action::ToggleInputSettings,
                },
                MenuRow::Separator,
                MenuRow::Header("Appearance"),
                MenuRow::Entry {
                    label: "Light",
                    checked: Some(self.config.theme == ThemePreference::Light),
                    action: Action::SetTheme(ThemePreference::Light),
                },
                MenuRow::Entry {
                    label: "Dark",
                    checked: Some(self.config.theme == ThemePreference::Dark),
                    action: Action::SetTheme(ThemePreference::Dark),
                },
                MenuRow::Entry {
                    label: "System",
                    checked: Some(self.config.theme == ThemePreference::System),
                    action: Action::SetTheme(ThemePreference::System),
                },
            ],
            Menu::Help => vec![
                MenuRow::Entry {
                    label: "About",
                    checked: None,
                    action: Action::ToggleAbout,
                },
                MenuRow::Separator,
                MenuRow::Entry {
                    label: "Check for updates",
                    checked: None,
                    action: Action::CheckForUpdates,
                },
                MenuRow::Separator,
                MenuRow::Entry {
                    label: "Repository",
                    checked: None,
                    action: Action::OpenUrl("https://github.com/ioncodes/recko"),
                },
                MenuRow::Entry {
                    label: "Report an issue",
                    checked: None,
                    action: Action::OpenUrl("https://github.com/ioncodes/recko/issues/new?template=bug_report.md"),
                },
            ],
        }
    }

    /// Open a native dialog on its own thread; the answer arrives through
    /// [`Launcher::poll_picks`].
    pub fn request_pick(&mut self, request: PickRequest) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let picked = match request {
                PickRequest::Folder(platform) => {
                    let path = rfd::FileDialog::new().pick_folder();
                    Pick::Folder(platform, path)
                }
                PickRequest::GameFile => {
                    let path = rfd::FileDialog::new()
                        .add_filter("GameCube/Wii image", &["iso", "rvz", "zip"])
                        .pick_file();
                    Pick::GameFile(path)
                }
                PickRequest::Dol(platform) => {
                    let path = rfd::FileDialog::new().add_filter("DOL", &["dol"]).pick_file();
                    Pick::Dol(platform, path)
                }
            };
            let _ = tx.send(picked);
        });
        self.pick_rx = Some(rx);
    }

    /// Arm a controller-button capture for `target`, ignoring buttons that
    /// are already held.
    pub fn arm_pad_capture(&mut self, target: BindTarget) {
        let held = hostinput::sdl::service()
            .shared
            .lock()
            .unwrap()
            .map(|port| port.state.buttons)
            .unwrap_or(0);
        self.pad_capture = Some(target);
        self.pad_baseline = held;
    }

    /// Assign the first newly pressed controller button to the armed target.
    pub fn poll_pad_capture(&mut self) {
        let Some(target) = self.pad_capture else {
            return;
        };
        let held = hostinput::sdl::service()
            .shared
            .lock()
            .unwrap()
            .map(|port| port.state.buttons)
            .unwrap_or(0);
        self.pad_baseline &= held;
        let fresh = held & !self.pad_baseline;
        if let Some(button) = crate::widgets::input_settings::pressed_button(fresh) {
            *crate::widgets::input_settings::field(&mut self.config.input, target) =
                Some(hostinput::config::button_name(button).to_owned());
            self.pad_capture = None;
        }
    }

    /// Open the file dialog a setup field asks for.
    pub fn setup_pick(&mut self, field: Field) {
        let Some(runtime) = self.runtime.clone() else {
            return;
        };
        let (tx, rx) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let path = crate::setup::pick(field).await;
            let _ = tx.send(SetupResult::Picked(field, path));
        });
        self.setup_rx = Some(rx);
    }

    /// Move the wizard, validating the current step on the way forward.
    pub fn setup_step(&mut self, forward: bool) {
        let Some(setup) = self.setup.as_mut() else {
            return;
        };
        if !forward {
            setup.step = setup.step.prev(setup.advanced);
            return;
        }
        match crate::setup::validate_step(&setup.sources, setup.step) {
            Ok(()) => {
                setup.error = None;
                setup.step = setup.step.next(setup.advanced);
            }
            Err(err) => setup.error = Some(format!("{err:#}")),
        }
    }

    /// Run the installer for the staged sources on the app's runtime.
    pub fn setup_install(&mut self) {
        let Some(runtime) = self.runtime.clone() else {
            return;
        };
        let Some(setup) = self.setup.as_mut() else {
            return;
        };
        if setup.step != Step::Finish || setup.busy {
            return;
        }
        setup.busy = true;
        setup.error = None;
        let sources = setup.install_sources();
        let config = self.config.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let result = crate::setup::run_install(sources, config).await;
            let _ = tx.send(SetupResult::Installed(result));
        });
        self.setup_rx = Some(rx);
    }

    /// Apply a finished dialog or install, if one answered since last frame.
    pub fn poll_setup(&mut self) {
        let Some(rx) = self.setup_rx.as_ref() else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.setup_rx = None;
                return;
            }
        };
        self.setup_rx = None;

        match result {
            SetupResult::Picked(field, Some(path)) => {
                if let Some(setup) = self.setup.as_mut() {
                    setup.sources.select(field, path);
                }
            }
            SetupResult::Picked(_, None) => {}
            SetupResult::Installed(Ok(config)) => {
                self.config = config;
                self.setup = None;
                self.toast("Setup complete");
                self.start_scan();
            }
            SetupResult::Installed(Err(err)) => {
                if let Some(setup) = self.setup.as_mut() {
                    setup.busy = false;
                    setup.error = Some(err);
                }
            }
        }
    }

    /// Ask the update endpoint about a newer build on the app's runtime.
    pub fn request_update_check(&mut self) {
        if self.update_rx.is_some() {
            return;
        }
        let Some(runtime) = self.runtime.clone() else {
            return;
        };
        let (tx, rx) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let _ = tx.send(crate::update::check().await);
        });
        self.update = UpdateState::Checking;
        self.update_rx = Some(rx);
    }

    /// Fold a finished update check into the status bar state.
    pub fn poll_updates(&mut self) {
        let Some(rx) = self.update_rx.as_ref() else {
            return;
        };
        let outcome = match rx.try_recv() {
            Ok(outcome) => outcome,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.update_rx = None;
                self.update = UpdateState::Failed;
                return;
            }
        };
        self.update_rx = None;
        self.update = match outcome {
            crate::update::Outcome::UpToDate => {
                self.toast("Already up to date");
                UpdateState::UpToDate
            }
            crate::update::Outcome::Available(url) => {
                self.toast("An update is available");
                UpdateState::Available(url)
            }
            crate::update::Outcome::Unpublished => UpdateState::Unpublished,
            crate::update::Outcome::Failed(err) => {
                tracing::warn!(%err, "update check failed");
                self.toast("Update check failed");
                UpdateState::Failed
            }
        };
    }

    /// Apply a finished dialog, if one answered since the last frame.
    pub fn poll_picks(&mut self) {
        let Some(rx) = self.pick_rx.as_ref() else {
            return;
        };
        let picked = match rx.try_recv() {
            Ok(picked) => picked,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pick_rx = None;
                return;
            }
        };
        self.pick_rx = None;

        match picked {
            Pick::Folder(platform, Some(path)) => {
                match platform {
                    Platform::Gcn => self.config.gcn_library = Some(path),
                    Platform::Wii => self.config.wii_library = Some(path),
                }
                if let Err(err) = crate::config::save(&crate::config::config_path(), &self.config) {
                    tracing::warn!(%err, "failed to save config");
                }
                self.start_scan();
            }
            Pick::Folder(_, None) => {}
            Pick::GameFile(Some(path)) => {
                let Some(format) = crate::game::Format::from_path(&path) else {
                    tracing::warn!(path = %path.display(), "unrecognised game file");
                    return;
                };
                match crate::library::load_one(&path, format) {
                    Ok(game) => {
                        self.toast(format!("Added {}", game.title));
                        self.games.push(game);
                        self.games.sort_by(|a, b| a.title_lc.cmp(&b.title_lc));
                    }
                    Err(err) => tracing::warn!(%err, path = %path.display(), "failed to load game"),
                }
            }
            Pick::GameFile(None) => {}
            Pick::Dol(platform, Some(path)) => match crate::library::load_dol(&path, platform) {
                Ok(game) => {
                    self.games.push(game);
                    self.games.sort_by(|a, b| a.title_lc.cmp(&b.title_lc));
                }
                Err(err) => tracing::warn!(%err, path = %path.display(), "failed to load DOL"),
            },
            Pick::Dol(_, None) => {}
        }
    }

    /// Roots the library scan walks.
    pub fn library_roots(&self) -> Vec<std::path::PathBuf> {
        [self.config.gcn_library.clone(), self.config.wii_library.clone()]
            .into_iter()
            .flatten()
            .collect()
    }

    /// Show the games the cached library already knows.
    pub fn adopt_cache(&mut self) {
        self.games = self.cache.entries.values().map(|entry| entry.game.clone()).collect();
        self.games.sort_by(|a, b| a.title_lc.cmp(&b.title_lc));
    }

    /// Kick off a library scan on the tokio runtime the app owns.
    pub fn start_scan(&mut self) {
        if self.scanning {
            return;
        }
        let Some(runtime) = self.runtime.clone() else {
            return;
        };
        let _enter = runtime.enter();
        let roots = self.library_roots();
        if roots.is_empty() {
            return;
        }
        self.scan_rx = Some(Box::pin(library::scan_library_stream(roots, self.cache.clone())));
        self.scanning = true;
    }

    /// Apply whatever the scan has produced since the last frame.
    pub fn poll_scan(&mut self) {
        let mut ready = Vec::new();
        if let Some(rx) = self.scan_rx.as_mut() {
            while let Some(Some(progress)) = rx.next().now_or_never() {
                ready.push(progress);
            }
        }
        for progress in ready {
            match progress {
                ScanProgress::Started { cached, .. } => {
                    self.games = cached;
                }
                ScanProgress::Loaded(game) => self.games.push(*game),
                ScanProgress::Checkpoint(cache) => self.cache = *cache,
                ScanProgress::Finished(cache) => {
                    self.cache = *cache;
                    self.scanning = false;
                    self.scan_rx = None;
                    let count = self.games.len();
                    self.toast(format!("Library scanned: {count} games"));
                }
                ScanProgress::Error(err) => {
                    tracing::warn!(%err, "library scan failed");
                    self.scanning = false;
                    self.scan_rx = None;
                }
            }
        }
        self.games.sort_by(|a, b| a.title_lc.cmp(&b.title_lc));
    }

    /// Queue a toast, keeping only the newest few.
    pub fn toast(&mut self, text: impl Into<String>) {
        self.toasts.push(Toast {
            text: text.into(),
            expires: std::time::Instant::now() + std::time::Duration::from_secs(3),
        });
        if self.toasts.len() > 3 {
            self.toasts.remove(0);
        }
    }

    /// Drop expired toasts.
    pub fn poll_toasts(&mut self) {
        let now = std::time::Instant::now();
        self.toasts.retain(|toast| toast.expires > now);
    }

    /// Boot the game at `index` into the embedded player.
    pub fn launch(&mut self, index: usize) {
        let Some(game) = self.games.get(index) else {
            return;
        };
        self.player = Some(PlayerState::new(game, &self.config, None));
    }

    /// Open `menu`, or close it when it is already open.
    pub fn toggle_menu(&mut self, menu: Menu) {
        self.open_menu = if self.open_menu == Some(menu) { None } else { Some(menu) };
    }

    /// The text field owns the query; mirror it before filtering.
    pub fn sync_query(&mut self) {
        self.query = self.search.borrow().text.clone();
    }

    /// The whole launcher as one Repose view tree.
    pub fn view(&self, ctx: &RenderContext, actions: &Actions) -> View {
        let palette = self.palette();

        if let Some(setup) = &self.setup {
            return crate::setup::view(setup, &palette, actions);
        }

        if let Some(player) = &self.player {
            let back = actions.clone();
            let mut layers = vec![GameView::view(player.clone())];
            if self.overlay {
                let (fps, native) = player.fps();
                let status = match player.status() {
                    crate::player::PlayerStatus::Booting => "booting".to_owned(),
                    crate::player::PlayerStatus::Failed(err) => format!("failed: {err}"),
                    crate::player::PlayerStatus::Ready => "running".to_owned(),
                };
                let mut lines = vec![format!("{fps:.1} fps ({native:.0}%)"), status];
                if player.is_paused() {
                    lines.push("paused".to_owned());
                }
                layers.push(
                    Box(Modifier::new()
                        .absolute()
                        .offset_right(12.dp())
                        .offset_top(12.dp())
                        .padding(8.dp())
                        .background(palette.bg_2)
                        .border(1.dp(), palette.border_2, 6.dp()))
                    .child(
                        Column(Modifier::new().gap(2.dp())).child(
                            lines
                                .into_iter()
                                .map(|line| Text(line).size(12.sp()).color(palette.text))
                                .collect::<Vec<_>>(),
                        ),
                    ),
                );
            }
            if player.is_paused() {
                layers.push(pause_menu(&palette, actions));
            }
            layers.push(
                Box(Modifier::new()
                    .absolute()
                    .offset_left(12.dp())
                    .offset_top(12.dp())
                    .padding_values(PaddingValues {
                        left: 10.dp(),
                        right: 10.dp(),
                        top: 4.dp(),
                        bottom: 4.dp(),
                    })
                    .background(palette.bg_2)
                    .border(1.dp(), palette.border_2, 6.dp())
                    .on_pointer_up(move |_| back.borrow_mut().push(Action::ClosePlayer)))
                .child(Text("Back".to_owned()).size(12.sp()).color(palette.text)),
            );
            return ZStack(Modifier::new().fill_max_size()).child(layers);
        }

        let games = self.filtered();

        let list = Column(Modifier::new().gap(2.dp()).fill_max_width()).child(
            games
                .iter()
                .map(|(index, game)| game_row::game_row(&palette, *index, game, *index == self.selected, ctx, actions))
                .collect::<Vec<_>>(),
        );

        let body = if games.is_empty() {
            game_row::empty_state(&palette, "No games found", "Add a game folder from the menu")
        } else {
            Box(Modifier::new().fill_max_size().vertical_scroll(ScrollAxisBinding {
                show_scrollbar: true,
                ..Default::default()
            }))
            .child(list)
        };

        let main = Column(Modifier::new().fill_max_size().background(palette.bg)).child(vec![
            menubar::menubar(&palette, self, actions),
            search_bar::search_bar(&palette, &self.search),
            Box(Modifier::new().weight(1.0)).child(body),
            statusbar::statusbar(&palette, self.cpu, self.games.len(), self.scanning, &self.update),
        ]);

        if self.show_about {
            let close = actions.clone();
            return ZStack(Modifier::new().fill_max_size()).child(vec![
                main,
                overlay::modal(
                    &palette,
                    320.0,
                    24.0,
                    move || close.borrow_mut().push(Action::ToggleAbout),
                    about_view(&palette, actions),
                ),
            ]);
        }

        if self.show_input {
            let close = actions.clone();
            return ZStack(Modifier::new().fill_max_size()).child(vec![
                main,
                overlay::modal(
                    &palette,
                    560.0,
                    12.0,
                    move || close.borrow_mut().push(Action::ToggleInputSettings),
                    input_settings::settings(&palette, self, actions),
                ),
            ]);
        }

        if self.toasts.is_empty() {
            return main;
        }

        ZStack(Modifier::new().fill_max_size()).child(vec![
            main,
            Box(Modifier::new()
                .fill_max_size()
                .align_items(AlignItems::START)
                .justify_content(JustifyContent::END)
                .padding(12.dp()))
            .child(
                Column(Modifier::new().gap(4.dp())).child(
                    self.toasts
                        .iter()
                        .map(|toast| toast_view(&palette, &toast.text))
                        .collect::<Vec<_>>(),
                ),
            ),
        ])
    }
}

fn toast_view(palette: &Palette, text: &str) -> View {
    Box(Modifier::new()
        .padding_values(PaddingValues {
            left: 12.dp(),
            right: 12.dp(),
            top: 6.dp(),
            bottom: 6.dp(),
        })
        .background(palette.surface_2)
        .border(1.dp(), palette.border_2, 6.dp()))
    .child(
        Text(text.to_owned())
            .size(12.sp())
            .color(palette.text)
            .single_line()
            .overflow_ellipsize(),
    )
}

fn about_view(palette: &Palette, actions: &Actions) -> View {
    let dim = palette.text_dim;
    let label = |text: &str, size: f32, color: Color| Text(text.to_owned()).size(size.sp()).color(color);

    let link_actions = actions.clone();
    let link = Box(Modifier::new().clip_rounded(3.dp()).on_pointer_up(move |_| {
        link_actions
            .borrow_mut()
            .push(Action::OpenUrl("https://github.com/ioncodes/recko"));
    }))
    .child(
        Text("github.com/ioncodes/recko".to_owned())
            .size(12.sp())
            .color(palette.accent),
    );

    let divider = Box(Modifier::new()
        .fill_max_width()
        .height(1.dp())
        .background(palette.border));

    let credits = |title: &str, names: &[&str]| {
        Column(Modifier::new().gap(2.dp()).align_items(AlignItems::CENTER)).child(
            std::iter::once(label(title, 13.0, palette.text))
                .chain(names.iter().map(|name| label(name, 12.0, dim)))
                .collect::<Vec<_>>(),
        )
    };

    let close_actions = actions.clone();
    let close = Box(Modifier::new()
        .padding_values(PaddingValues {
            left: 14.dp(),
            right: 14.dp(),
            top: 6.dp(),
            bottom: 6.dp(),
        })
        .background(palette.surface)
        .border(1.dp(), palette.border_2, 6.dp())
        .on_pointer_up(move |_| close_actions.borrow_mut().push(Action::ToggleAbout)))
    .child(label("Close", 13.0, palette.text));

    Column(Modifier::new().gap(8.dp()).align_items(AlignItems::CENTER)).child(vec![
        label("Recko", 28.0, palette.text),
        label("GameCube / Wii emulator", 13.0, dim),
        link,
        divider,
        credits("Author", &["Layle"]),
        credits("Acknowledgements", &["zayd", "vxpm", "hazelwiss", "Dolphin team"]),
        label(&format!("v{}", env!("CARGO_PKG_VERSION")), 11.0, palette.text_mute),
        close,
    ])
}

fn pause_menu(palette: &Palette, actions: &Actions) -> View {
    let entry = |label: &str, action: Action| {
        let actions = actions.clone();
        Box(Modifier::new()
            .fill_max_width()
            .padding_values(PaddingValues {
                left: 14.dp(),
                right: 14.dp(),
                top: 8.dp(),
                bottom: 8.dp(),
            })
            .background(palette.surface)
            .clip_rounded(6.dp())
            .on_pointer_up(move |_| actions.borrow_mut().push(action.clone())))
        .child(Text(label.to_owned()).size(13.sp()).color(palette.text))
    };

    Box(Modifier::new()
        .fill_max_size()
        .background(Color(0, 0, 0, 120))
        .align_items(AlignItems::CENTER)
        .justify_content(JustifyContent::CENTER))
    .child(
        Box(Modifier::new()
            .width(260.dp())
            .padding(14.dp())
            .background(palette.bg_2)
            .border(1.dp(), palette.border_2, 10.dp()))
        .child(Column(Modifier::new().gap(6.dp())).child(vec![
            entry("Resume", Action::PlayerResume),
            entry("Save state", Action::PlayerSaveState),
            entry("Load state", Action::PlayerLoadState),
            entry("Screenshot", Action::PlayerScreenshot),
            entry("Toggle overlay", Action::PlayerToggleOverlay),
            entry("Quit to launcher", Action::ClosePlayer),
        ])),
    )
}
