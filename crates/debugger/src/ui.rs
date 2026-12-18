use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dbglib::EmulatorState;
use dbglib::windows::gx::FreecamInput;
use dbglib::windows::{ActionQueue, WindowAction, WindowKind, push_action};
use recko::HostInput;
use recko::flipper::si::pad::{self, PadStatus, STICK_CENTER, STICK_MAX, STICK_MIN, TRIGGER_MAX, TRIGGER_MIN};
use recko::hollywood::starlet::hle::usb as wiimote;
use recko::system::{System, SystemId};
use repose_core::input::PhysicalKey;
use repose_core::locals::theme;
use repose_core::runtime::Scheduler;
use repose_core::{
    AlignItems, Color, Dp, JustifyContent, Modifier, PaddingValues, RenderContext, Sp, Vec2, View, request_frame,
};
use repose_ui::windowing::{FloatingWindow, WindowHost};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextStyle, ViewExt, ZStack};

use crate::debugger::DebuggerUi;
use crate::render::{CAPTURE_FULL, CAPTURE_GAME, GameView, SharedRender};

const MENU_BAR_HEIGHT: f32 = 28.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Menu {
    Emulator,
    Windows,
    Help,
}

pub fn root<const SYSTEM: SystemId>(
    emulator: Rc<RefCell<System<SYSTEM>>>,
    input: HostInput,
    ui: DebuggerUi,
    shared_render: Arc<SharedRender>,
    shutdown: Arc<AtomicBool>,
    game_id: Option<String>,
) -> impl FnMut(&mut Scheduler, &RenderContext) -> View + 'static {
    let mut input = input;
    let mut ui = ui;
    let actions = dbglib::windows::action_queue();
    let mut held: HashSet<PhysicalKey> = HashSet::new();
    let mut last_pointer: Option<(f32, f32)> = None;
    let scroll = Rc::new(RefCell::new(0.0f32));
    let menu: Rc<RefCell<Option<Menu>>> = Rc::new(RefCell::new(None));
    let snapshot: Rc<RefCell<HashMap<u64, View>>> = Rc::new(RefCell::new(HashMap::new()));
    let mut primary = false;
    let mut secondary = false;
    let mut last_frame = Instant::now();

    move |sched, ctx| {
        let now = Instant::now();
        let dt = now.duration_since(last_frame).as_secs_f32();
        last_frame = now;

        if shutdown.load(Ordering::Relaxed) {
            crate::finish_session(&mut emulator.borrow_mut(), game_id.as_deref());
            std::process::exit(0);
        }

        let focused = dbglib::windows::text_input_focused();
        let scale = sched.scale.max(0.0001);
        let pointer_delta = match (sched.pointer_pos_px, last_pointer) {
            (Some(cur), Some(prev)) => Vec2 {
                x: (cur.0 - prev.0) / scale,
                y: (cur.1 - prev.1) / scale,
            },
            _ => Vec2::default(),
        };
        last_pointer = sched.pointer_pos_px;

        for &key in sched.held_keys.difference(&held) {
            key_event(&mut ui, &mut input, &shared_render, key, true, focused);
        }
        for &key in held.difference(&sched.held_keys) {
            key_event(&mut ui, &mut input, &shared_render, key, false, focused);
        }
        held.clone_from(&sched.held_keys);

        if sched.mouse_primary != primary {
            primary = sched.mouse_primary;
            wiimote_button(&mut input, wiimote::BTN_A, primary);
        }
        if sched.mouse_secondary != secondary {
            secondary = sched.mouse_secondary;
            wiimote_button(&mut input, wiimote::BTN_B, secondary);
        }

        update_ir_pointer(sched, &mut input);

        if ui.freecam.enabled {
            request_frame();
        }
        let scroll_y = std::mem::take(&mut *scroll.borrow_mut());
        ui.freecam.update_input(FreecamInput {
            dt,
            pointer_delta,
            scroll_y,
            secondary_down: sched.mouse_secondary,
            keys: &sched.held_keys,
            pointer_free: !focused,
            keys_free: !focused,
        });

        {
            let mut emu = emulator.borrow_mut();
            emu.apply_host_input(&if ui.freecam.enabled { input.cleared() } else { input });
        }

        let queued: Vec<WindowAction> = std::mem::take(&mut *actions.borrow_mut());
        if !queued.is_empty() {
            let mut emu = emulator.borrow_mut();
            for action in queued {
                ui.apply(action, &mut *emu);
            }

            if let Some(action) = ui.fifo_action.take() {
                apply_fifo_action(&mut emu, &mut ui, action);
            }
        }

        {
            let mut emu = emulator.borrow_mut();
            ui.debugger.tick(&mut *emu);
        }

        if ui.debugger.state() == EmulatorState::Running {
            request_frame();
        }

        {
            let mut emu = emulator.borrow_mut();

            if let Some(sink) = shared_render.pending_sink.lock().unwrap().take() {
                emu.render_sink = Box::new(sink);
            }

            if let Some(open) = ui.dvd_cover_open.take() {
                if open {
                    emu.open_cover();
                } else {
                    emu.close_cover();
                }
            }

            if ui.is_open(WindowKind::Lua)
                && let Some(host) = &mut emu.hook_host
            {
                let logs = host.drain_logs();
                ui.lua_log.extend(logs);
            }

            if std::mem::take(&mut ui.lua_load_pending) {
                try_load_lua(&mut emu, &mut ui);
            }

            if std::mem::take(&mut ui.gx_invalidate_requested) {
                emu.gx.texture_hashes.clear();
                emu.render_sink.exec(recko::host::GxAction::InvalidateCaches);
            }

            if let Some((matrix, enabled)) = ui.freecam.take_action() {
                emu.render_sink
                    .exec(recko::host::GxAction::SetFreelook { matrix, enabled });
            }

            #[cfg(not(target_arch = "wasm32"))]
            if std::mem::take(&mut ui.gx_dump_requested) {
                emu.render_sink.exec(recko::host::GxAction::DumpTextures {
                    dir: std::path::PathBuf::from("textures"),
                });
            }

            if emu
                .gx
                .recorder
                .as_deref()
                .is_some_and(|r| r.state() == recko::flipper::gx::recorder::RecorderState::Done)
            {
                let rec = emu.gx.recorder.take().unwrap();
                let file = rec.into_file();
                let frame_count = file.frames.len();
                if frame_count == 0 {
                    ui.fifo_last_result = "no frames recorded, nothing saved".to_string();
                } else {
                    let path = std::path::PathBuf::from(ui.fifo_path_input.borrow().text.trim());
                    ui.fifo_last_result = match file.save(&path) {
                        Ok(()) => format!("saved {frame_count} frames to {}", path.display()),
                        Err(e) => format!("save failed: {e}"),
                    };
                }
            }

            if std::mem::take(&mut ui.save_state_requested) {
                ui.savestate_last_result = match emu.save_state_to_file(&ui.savestate_path) {
                    Ok(()) => format!("state saved to {}", ui.savestate_path.display()),
                    Err(err) => format!("state save failed: {err}"),
                };
            }

            if std::mem::take(&mut ui.load_state_requested) {
                ui.savestate_last_result = match emu.load_state_from_file(&ui.savestate_path) {
                    Ok(()) => format!("state loaded from {}", ui.savestate_path.display()),
                    Err(err) => format!("state load failed: {err}"),
                };
            }
        }

        {
            let emu = emulator.borrow();
            let mut views = HashMap::new();
            for &kind in WindowKind::ALL.iter() {
                if ui.is_open(kind) {
                    views.insert(kind.id(), build_window(kind, &mut ui, &emu, ctx, &actions));
                }
            }
            *snapshot.borrow_mut() = views;
        }

        {
            let mut wm = ui.windows.borrow_mut();
            for &kind in WindowKind::ALL.iter() {
                let open = ui.is_open(kind);
                let id = kind.id();
                if open {
                    let content: Rc<dyn Fn() -> View> = {
                        let snapshot = snapshot.clone();
                        Rc::new(move || {
                            snapshot
                                .borrow()
                                .get(&id)
                                .cloned()
                                .unwrap_or_else(|| ReposeBox(Modifier::new()))
                        })
                    };
                    if let Some(window) = wm.windows.iter_mut().find(|window| window.id == id) {
                        window.content = content;
                    } else {
                        let (x, y, w, h) = default_geometry(kind);
                        let close_actions = actions.clone();
                        wm.open(
                            FloatingWindow::new(id, kind.title(), content)
                                .position(Dp(x), Dp(y))
                                .size(Dp(w), Dp(h))
                                .min_size(Dp(200.0), Dp(120.0))
                                .on_close(Rc::new(move || {
                                    push_action(&close_actions, WindowAction::Close(kind));
                                })),
                        );
                    }
                } else {
                    wm.close(id);
                }
            }
        }

        let scroll_acc = scroll.clone();
        let game = ReposeBox(Modifier::new().fill_max_size().on_scroll(move |delta: Vec2| {
            *scroll_acc.borrow_mut() += delta.y;
            Vec2::default()
        }))
        .child(GameView::view(shared_render.clone()));

        let mut layers = vec![
            game,
            WindowHost(
                "debugger",
                Modifier::new().fill_max_size(),
                ui.windows.clone(),
                ReposeBox(Modifier::new()),
            ),
        ];

        let open_menu = *menu.borrow();
        if open_menu.is_some() {
            layers.push(menu_overlay(&menu));
        }
        layers.push(menu_bar(&menu));

        if let Some(open_menu) = open_menu {
            layers.push(menu_dropdown(open_menu, &ui, &menu, &actions));
        }

        if let Some(notice) = notice(&ui) {
            layers.push(notice);
        }

        ZStack(Modifier::new().fill_max_size()).child(layers)
    }
}

fn build_window<const SYSTEM: SystemId>(
    kind: WindowKind,
    ui: &mut DebuggerUi,
    emulator: &System<SYSTEM>,
    ctx: &RenderContext,
    actions: &ActionQueue,
) -> View {
    match kind {
        WindowKind::Cpu => dbglib::windows::cpu::cpu_window(
            &emulator.gekko,
            &emulator.mmio,
            ui.symbols.as_ref(),
            ui.debugger.breakpoints(),
        ),
        WindowKind::Callstack => {
            dbglib::windows::callstack::callstack_window(&emulator.gekko, &emulator.mmio, ui.symbols.as_ref())
        }
        WindowKind::Dsp => dbglib::windows::dsp::dsp_window(&emulator.dsp, actions),
        WindowKind::Gx => dbglib::windows::gx::gx_window(
            &emulator.gx,
            &emulator.mmio,
            &ui.freecam,
            ctx,
            &mut ui.gx_preview,
            actions,
        ),
        WindowKind::Memory => {
            dbglib::windows::mmio::mmio_window(ui.memory_base, &ui.memory_addr_input, &emulator.mmio, actions)
        }
        WindowKind::Dvd => dbglib::windows::dvd::dvd_window(&emulator.di),
        WindowKind::Exi => dbglib::windows::exi::exi_window(&emulator.exi),
        WindowKind::Irq => dbglib::windows::irq::irq_window(&emulator.gekko, &emulator.pi),
        WindowKind::Controls => dbglib::windows::controls::controls_window(
            ui.debugger.state(),
            &ui.run_until_addr_input,
            ui.debugger.is_tracing(),
            ui.debugger.is_dsp_tracing(),
            actions,
        ),
        WindowKind::Breakpoints => {
            dbglib::windows::breakpoints::breakpoints_window(&ui.debugger, &ui.breakpoint_addr_input, actions)
        }
        WindowKind::FifoRecorder => dbglib::windows::fifo::fifo_window(
            emulator.gx.recorder.as_deref(),
            &ui.fifo_path_input,
            &ui.fifo_last_result,
            actions,
        ),
        WindowKind::Lua => dbglib::windows::lua::lua_window(&ui.lua_source, &ui.lua_log, actions),
        WindowKind::About => dbglib::windows::about::about_window(),
    }
}

fn fixed(width: f32, child: View) -> View {
    ReposeBox(Modifier::new().width(Dp(width))).child(child)
}

fn default_geometry(kind: WindowKind) -> (f32, f32, f32, f32) {
    let index = WindowKind::ALL.iter().position(|k| *k == kind).unwrap_or(0) as f32;
    let (x, y) = match kind {
        WindowKind::Cpu => (16.0, 36.0),
        WindowKind::Controls => (16.0, 504.0),
        WindowKind::About => (250.0, 504.0),
        _ => (120.0 + index * 22.0, 64.0 + index * 16.0),
    };
    let (w, h) = match kind {
        WindowKind::Cpu => (860.0, 460.0),
        WindowKind::Callstack => (460.0, 380.0),
        WindowKind::Dsp => (720.0, 440.0),
        WindowKind::Gx => (640.0, 560.0),
        WindowKind::Memory => (600.0, 400.0),
        WindowKind::Dvd => (480.0, 420.0),
        WindowKind::Exi => (920.0, 440.0),
        WindowKind::Irq => (480.0, 520.0),
        WindowKind::Controls => (220.0, 200.0),
        WindowKind::Breakpoints => (380.0, 300.0),
        WindowKind::FifoRecorder => (320.0, 260.0),
        WindowKind::Lua => (680.0, 500.0),
        WindowKind::About => (320.0, 200.0),
    };
    (x, y, w, h)
}

fn try_load_lua<const SYSTEM: SystemId>(emulator: &mut System<SYSTEM>, ui: &mut DebuggerUi) {
    let source = ui.lua_source.borrow().text.clone();
    match scripting::LuaHost::from_source("editor", &source) {
        Ok(host) => {
            ui.lua_log.push("[lua] script loaded".to_string());
            emulator.set_hook_host(Box::new(host));
        }
        Err(err) => {
            ui.lua_log.push(format!("[lua] error: {err}"));
        }
    }
}

fn apply_fifo_action<const SYSTEM: SystemId>(
    emulator: &mut System<SYSTEM>,
    ui: &mut DebuggerUi,
    action: dbglib::windows::fifo::FifoRecorderAction,
) {
    use dbglib::windows::fifo::FifoRecorderAction;
    match action {
        FifoRecorderAction::Start => {
            emulator.gx.recorder = Some(Box::new(recko::flipper::gx::recorder::FifoRecorder::new()));
            ui.fifo_last_result = "recording until stopped".to_string();
        }
        FifoRecorderAction::Stop => {
            if let Some(rec) = emulator.gx.recorder.as_deref_mut() {
                rec.request_stop();
            }
        }
        FifoRecorderAction::Cancel => {
            emulator.gx.recorder = None;
            ui.fifo_last_result = "recording cancelled".to_string();
        }
    }
}

fn key_event(
    ui: &mut DebuggerUi,
    input: &mut HostInput,
    shared_render: &SharedRender,
    key: PhysicalKey,
    pressed: bool,
    focused: bool,
) {
    if pressed {
        match key {
            PhysicalKey::F5 => ui.save_state_requested = true,
            PhysicalKey::F7 => ui.load_state_requested = true,
            PhysicalKey::F11 => shared_render.request_capture(CAPTURE_FULL),
            PhysicalKey::F12 => shared_render.request_capture(CAPTURE_GAME),
            #[cfg(feature = "renderdoc-capture")]
            PhysicalKey::F10 => shared_render.request_capture(crate::render::CAPTURE_RENDERDOC),
            _ => {}
        }

        if !focused {
            match key {
                PhysicalKey::F8 | PhysicalKey::F9 => {
                    toggle_wii_option(input, key, ui);
                    return;
                }
                _ => {}
            }
        }
    }

    if focused && pressed {
        return;
    }

    match input {
        HostInput::Gc(pad) => update_pad(pad, key, pressed),
        HostInput::Wii {
            wiimote_buttons,
            wiimote_shake,
            nunchuk_buttons,
            nunchuk_stick_x,
            nunchuk_stick_y,
            ..
        } => {
            update_wiimote_keys(wiimote_buttons, key, pressed);
            update_wiimote_motion_keys(wiimote_shake, key, pressed);
            update_nunchuk_keys(nunchuk_buttons, nunchuk_stick_x, nunchuk_stick_y, key, pressed);
        }
    }
}

fn toggle_wii_option(input: &mut HostInput, key: PhysicalKey, ui: &mut DebuggerUi) {
    let HostInput::Wii {
        nunchuk_attached,
        sideways,
        ..
    } = input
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
    } else if *sideways {
        *sideways = false;
        "Wiimote upright"
    } else {
        *sideways = true;
        "Wiimote sideways"
    };

    ui.input_notice = Some((Instant::now(), message));
}

fn wiimote_button(input: &mut HostInput, mask: u16, pressed: bool) {
    let HostInput::Wii { wiimote_buttons, .. } = input else {
        return;
    };
    set_bit(wiimote_buttons, mask, pressed);
}

fn update_ir_pointer(sched: &Scheduler, input: &mut HostInput) {
    let Some((x, y)) = sched.pointer_pos_px else {
        if let HostInput::Wii { ir_pointer, .. } = input {
            *ir_pointer = None;
        }
        return;
    };
    let (width, height) = sched.size;
    if width == 0 || height == 0 {
        return;
    }

    const POINTER_SCALE_X: f64 = 0.44;
    const POINTER_SCALE_Y: f64 = 0.66;
    const POINTER_Y_OFFSET: f64 = 120.0;

    let aim_x = (x as f64 / width as f64).clamp(0.0, 1.0);
    let aim_y = (y as f64 / height as f64).clamp(0.0, 1.0);
    let span_x = wiimote::IR_CAMERA_WIDTH as f64 * POINTER_SCALE_X;
    let span_y = wiimote::IR_CAMERA_HEIGHT as f64 * POINTER_SCALE_Y;
    let base_x = (wiimote::IR_CAMERA_WIDTH as f64 - span_x) / 2.0;
    let base_y = (wiimote::IR_CAMERA_HEIGHT as f64 - span_y) / 2.0 + POINTER_Y_OFFSET;
    let ir_x = (base_x + (1.0 - aim_x) * span_x) as u16;
    let ir_y = (base_y + aim_y * span_y) as u16;

    if let HostInput::Wii { ir_pointer, .. } = input
        && *ir_pointer != Some((ir_x, ir_y))
    {
        *ir_pointer = Some((ir_x, ir_y));
    }
}

fn menu_bar(menu: &Rc<RefCell<Option<Menu>>>) -> View {
    let th = theme();

    let button = |label: &str, which: Menu| {
        let menu = menu.clone();
        let active = *menu.borrow() == Some(which);
        ReposeBox(
            Modifier::new()
                .padding_values(PaddingValues {
                    left: Dp(10.0),
                    right: Dp(10.0),
                    top: Dp(4.0),
                    bottom: Dp(4.0),
                })
                .background(if active {
                    th.surface_container_highest
                } else {
                    Color::TRANSPARENT
                })
                .border(Dp(0.0), Color::TRANSPARENT, Dp(3.0))
                .on_click(move || {
                    let mut state = menu.borrow_mut();
                    *state = if *state == Some(which) { None } else { Some(which) };
                    request_frame();
                }),
        )
        .child(Text(label.to_owned()).size(Sp(12.0)).color(th.on_surface))
    };

    Row(Modifier::new()
        .fill_max_width()
        .height(Dp(MENU_BAR_HEIGHT))
        .background(th.surface_container)
        .align_items(AlignItems::CENTER)
        .padding_values(PaddingValues {
            left: Dp(6.0),
            right: Dp(6.0),
            top: Dp(0.0),
            bottom: Dp(0.0),
        }))
    .child((
        button("Emulator", Menu::Emulator),
        button("Windows", Menu::Windows),
        button("Help", Menu::Help),
    ))
}

fn menu_overlay(menu: &Rc<RefCell<Option<Menu>>>) -> View {
    let menu = menu.clone();
    ReposeBox(Modifier::new().fill_max_size().on_pointer_down(move |_| {
        *menu.borrow_mut() = None;
        request_frame();
    }))
}

fn menu_item(
    label: &str,
    enabled: bool,
    checked: Option<bool>,
    menu: &Rc<RefCell<Option<Menu>>>,
    actions: &ActionQueue,
    action: WindowAction,
) -> View {
    let menu = menu.clone();
    let actions = actions.clone();
    let th = theme();

    Row(Modifier::new()
        .fill_max_width()
        .gap(Dp(6.0))
        .align_items(AlignItems::CENTER)
        .padding_values(PaddingValues {
            left: Dp(6.0),
            right: Dp(6.0),
            top: Dp(4.0),
            bottom: Dp(4.0),
        })
        .border(Dp(0.0), Color::TRANSPARENT, Dp(3.0))
        .enabled(enabled)
        .clickable()
        .on_click(move || {
            push_action(&actions, action.clone());
            *menu.borrow_mut() = None;
            request_frame();
        }))
    .child((
        match checked {
            Some(checked) => dbglib::windows::bit_indicator(checked),
            None => fixed(14.0, ReposeBox(Modifier::new())),
        },
        Text(label.to_owned())
            .size(Sp(12.0))
            .color(if enabled { th.on_surface } else { th.on_surface_variant }),
    ))
}

fn menu_dropdown(menu: Menu, ui: &DebuggerUi, menu_state: &Rc<RefCell<Option<Menu>>>, actions: &ActionQueue) -> View {
    let th = theme();
    let state = ui.debugger.state();
    let is_paused = state == EmulatorState::Paused;
    let is_running = state == EmulatorState::Running;

    let mut items: Vec<View> = Vec::new();
    match menu {
        Menu::Emulator => {
            items.push(menu_item(
                "Continue",
                is_paused,
                None,
                menu_state,
                actions,
                WindowAction::SetEmulatorState(EmulatorState::Running),
            ));
            items.push(menu_item(
                "Pause",
                is_running,
                None,
                menu_state,
                actions,
                WindowAction::SetEmulatorState(EmulatorState::Paused),
            ));
            items.push(menu_item(
                "Step CPU",
                is_paused,
                None,
                menu_state,
                actions,
                WindowAction::SetEmulatorState(EmulatorState::Step),
            ));
            items.push(menu_item(
                "Run Until VSync",
                true,
                None,
                menu_state,
                actions,
                WindowAction::SetEmulatorState(EmulatorState::RunUntilVsync),
            ));
            items.push(menu_item(
                "Run Until DSP",
                is_paused,
                None,
                menu_state,
                actions,
                WindowAction::SetEmulatorState(EmulatorState::RunUntilDsp),
            ));
            items.push(dbglib::windows::separator());
            items.push(menu_item(
                "Save State (F5)",
                true,
                None,
                menu_state,
                actions,
                WindowAction::SaveState,
            ));
            items.push(menu_item(
                "Load State (F7)",
                true,
                None,
                menu_state,
                actions,
                WindowAction::LoadState,
            ));
            if !ui.savestate_last_result.is_empty() {
                items.push(dbglib::windows::separator());
                items.push(Text(ui.savestate_last_result.clone()).size(Sp(11.0)));
            }
        }
        Menu::Windows => {
            for &kind in WindowKind::ALL.iter() {
                items.push(menu_item(
                    kind.title(),
                    true,
                    Some(ui.is_open(kind)),
                    menu_state,
                    actions,
                    WindowAction::Toggle(kind),
                ));
            }
        }
        Menu::Help => {
            items.push(menu_item(
                "About",
                true,
                Some(ui.is_open(WindowKind::About)),
                menu_state,
                actions,
                WindowAction::Toggle(WindowKind::About),
            ));
        }
    }

    let x = match menu {
        Menu::Emulator => 6.0,
        Menu::Windows => 82.0,
        Menu::Help => 156.0,
    };

    ReposeBox(
        Modifier::new()
            .absolute_offset(Dp(x), Dp(MENU_BAR_HEIGHT))
            .width(Dp(220.0))
            .background(th.surface_container_high)
            .border(Dp(1.0), th.outline_variant, Dp(4.0))
            .padding(Dp(4.0)),
    )
    .child(Column(Modifier::new().fill_max_width().gap(Dp(1.0))).child(items))
}

fn notice(ui: &DebuggerUi) -> Option<View> {
    let (at, message) = ui.input_notice?;
    if at.elapsed() >= Duration::from_secs(3) {
        return None;
    }

    let th = theme();
    Some(
        Column(
            Modifier::new()
                .fill_max_width()
                .padding_values(PaddingValues {
                    left: Dp(12.0),
                    right: Dp(12.0),
                    top: Dp(36.0),
                    bottom: Dp(12.0),
                })
                .align_items(AlignItems::CENTER)
                .justify_content(JustifyContent::START),
        )
        .child(
            ReposeBox(
                Modifier::new()
                    .background(th.surface_container_high)
                    .border(Dp(1.0), th.outline_variant, Dp(4.0))
                    .padding_values(PaddingValues {
                        left: Dp(12.0),
                        right: Dp(12.0),
                        top: Dp(6.0),
                        bottom: Dp(6.0),
                    }),
            )
            .child(Text(message.to_owned()).size(Sp(12.0)).color(th.on_surface)),
        ),
    )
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
        PhysicalKey::ArrowUp => pad.stick_y = if pressed { STICK_MAX } else { STICK_CENTER },
        PhysicalKey::ArrowDown => pad.stick_y = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowLeft => pad.stick_x = if pressed { STICK_MIN } else { STICK_CENTER },
        PhysicalKey::ArrowRight => pad.stick_x = if pressed { STICK_MAX } else { STICK_CENTER },

        PhysicalKey::KeyX => set_bit(&mut pad.buttons, pad::A, pressed),
        PhysicalKey::KeyZ => set_bit(&mut pad.buttons, pad::B, pressed),
        PhysicalKey::KeyC => set_bit(&mut pad.buttons, pad::X, pressed),
        PhysicalKey::KeyV => set_bit(&mut pad.buttons, pad::Y, pressed),
        PhysicalKey::Enter => set_bit(&mut pad.buttons, pad::START, pressed),

        PhysicalKey::KeyA => {
            set_bit(&mut pad.buttons, pad::L, pressed);
            pad.trigger_left = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyS => {
            set_bit(&mut pad.buttons, pad::R, pressed);
            pad.trigger_right = if pressed { TRIGGER_MAX } else { TRIGGER_MIN };
        }
        PhysicalKey::KeyD => set_bit(&mut pad.buttons, pad::Z, pressed),

        PhysicalKey::KeyI => set_bit(&mut pad.buttons, pad::DPAD_UP, pressed),
        PhysicalKey::KeyK => set_bit(&mut pad.buttons, pad::DPAD_DOWN, pressed),
        PhysicalKey::KeyJ => set_bit(&mut pad.buttons, pad::DPAD_LEFT, pressed),
        PhysicalKey::KeyL => set_bit(&mut pad.buttons, pad::DPAD_RIGHT, pressed),
        _ => {}
    }
}

fn update_wiimote_keys(buttons: &mut u16, key: PhysicalKey, pressed: bool) {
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
    set_bit(buttons, mask, pressed);
}

fn update_wiimote_motion_keys(shake: &mut bool, key: PhysicalKey, pressed: bool) {
    if let PhysicalKey::ShiftLeft = key {
        *shake = pressed;
    }
}

fn update_nunchuk_keys(buttons: &mut u8, stick_x: &mut u8, stick_y: &mut u8, key: PhysicalKey, pressed: bool) {
    use wiimote::{NUNCHUK_STICK_CENTER as C, NUNCHUK_STICK_MAX as MAX, NUNCHUK_STICK_MIN as MIN};
    match key {
        PhysicalKey::KeyW => *stick_y = if pressed { MAX } else { C },
        PhysicalKey::KeyS => *stick_y = if pressed { MIN } else { C },
        PhysicalKey::KeyA => *stick_x = if pressed { MIN } else { C },
        PhysicalKey::KeyD => *stick_x = if pressed { MAX } else { C },
        PhysicalKey::KeyQ => set_bit(buttons, wiimote::NUNCHUK_BTN_Z, pressed),
        PhysicalKey::KeyE => set_bit(buttons, wiimote::NUNCHUK_BTN_C, pressed),
        _ => {}
    }
}
