use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use dbglib::windows::gx::{Freecam, FreecamInput, TexturePreviewCache};
use dbglib::windows::{ActionQueue, WindowAction, WindowKind, action_queue, push_action};
use dbglib::{Debugger, EmulatorState};
use image::symbols::SymbolTable;
use recko::system::{System, SystemId};
use repose_core::input::PhysicalKey;
use repose_core::locals::theme;
use repose_core::{AlignItems, Dp, Modifier, PaddingValues, RenderContext, Sp, Vec2, View};
use repose_ui::scroll::{ScrollArea, remember_scroll_state};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextFieldState, TextStyle, ViewExt};

const DEBUG_WINDOWS: [WindowKind; 10] = [
    WindowKind::Cpu,
    WindowKind::Callstack,
    WindowKind::Dsp,
    WindowKind::Gx,
    WindowKind::Memory,
    WindowKind::Dvd,
    WindowKind::Exi,
    WindowKind::Irq,
    WindowKind::Controls,
    WindowKind::Breakpoints,
];

pub struct DebugState {
    pub debugger: Debugger,
    pub symbols: Option<SymbolTable>,
    open: [bool; DEBUG_WINDOWS.len()],
    memory_base: u32,
    memory_addr_input: Rc<RefCell<TextFieldState>>,
    run_until_addr_input: Rc<RefCell<TextFieldState>>,
    breakpoint_addr_input: Rc<RefCell<TextFieldState>>,
    gx_invalidate_requested: bool,
    gx_dump_requested: bool,
    gx_preview: TexturePreviewCache,
    pub freecam: Freecam,
    actions: ActionQueue,
}

impl Default for DebugState {
    fn default() -> Self {
        let mut debugger = Debugger::new();
        debugger.set_state(EmulatorState::Running);

        let mut open = [false; DEBUG_WINDOWS.len()];
        open[DEBUG_WINDOWS
            .iter()
            .position(|kind| *kind == WindowKind::Controls)
            .unwrap()] = true;

        DebugState {
            debugger,
            symbols: None,
            open,
            memory_base: 0x8000_0000,
            memory_addr_input: text_field("80000000"),
            run_until_addr_input: text_field(""),
            breakpoint_addr_input: text_field(""),
            gx_invalidate_requested: false,
            gx_dump_requested: false,
            gx_preview: TexturePreviewCache::default(),
            freecam: Freecam::default(),
            actions: action_queue(),
        }
    }
}

fn text_field(text: &str) -> Rc<RefCell<TextFieldState>> {
    let mut state = TextFieldState::new();
    state.text = text.to_owned();
    state.selection = text.len()..text.len();
    Rc::new(RefCell::new(state))
}

impl DebugState {
    fn is_open(&self, kind: WindowKind) -> bool {
        DEBUG_WINDOWS
            .iter()
            .position(|candidate| *candidate == kind)
            .is_some_and(|index| self.open[index])
    }

    fn set_open(&mut self, kind: WindowKind, value: bool) {
        if let Some(index) = DEBUG_WINDOWS.iter().position(|candidate| *candidate == kind) {
            self.open[index] = value;
        }
    }

    pub fn update_freecam(
        &mut self,
        dt: f32,
        pointer_delta: Vec2,
        scroll_y: f32,
        secondary_down: bool,
        keys: &HashSet<PhysicalKey>,
        text_focused: bool,
    ) {
        self.freecam.update_input(FreecamInput {
            dt,
            pointer_delta,
            scroll_y,
            secondary_down,
            keys,
            pointer_free: !text_focused,
            keys_free: !text_focused,
        });
    }

    pub fn process_actions<const S: SystemId>(&mut self, emulator: &mut System<S>) {
        let actions = std::mem::take(&mut *self.actions.borrow_mut());
        for action in actions {
            self.apply(action, emulator);
        }

        if std::mem::take(&mut self.gx_invalidate_requested) {
            emulator.gx.texture_hashes.clear();
            emulator.render_sink.exec(recko::host::GxAction::InvalidateCaches);
        }

        // Dump action is for desktop only.
        self.gx_dump_requested = false;

        if let Some((matrix, enabled)) = self.freecam.take_action() {
            emulator
                .render_sink
                .exec(recko::host::GxAction::SetFreelook { matrix, enabled });
        }
    }

    pub fn tick<const S: SystemId>(&mut self, emulator: &mut System<S>) {
        self.process_actions(emulator);
        self.debugger.tick(emulator);
    }

    fn apply<const S: SystemId>(&mut self, action: WindowAction, emulator: &mut System<S>) {
        match action {
            WindowAction::Close(kind) => self.set_open(kind, false),
            WindowAction::Toggle(kind) => {
                let open = !self.is_open(kind);
                self.set_open(kind, open);
            }
            WindowAction::SetEmulatorState(state) => self.debugger.set_state(state),
            WindowAction::SetDvdCover(open) => {
                if let Some(open) = open {
                    if open {
                        emulator.open_cover();
                    } else {
                        emulator.close_cover();
                    }
                }
            }
            WindowAction::AddBreakpoint(addr) => {
                self.debugger.add_breakpoint(addr);
                let mut input = self.breakpoint_addr_input.borrow_mut();
                input.text.clear();
                input.selection = 0..0;
            }
            WindowAction::ToggleBreakpoint(index) => self.debugger.toggle_breakpoint(index),
            WindowAction::RemoveBreakpoint(index) => self.debugger.remove_breakpoint(index),
            WindowAction::SetMemoryBase(base) => {
                self.memory_base = base;
                let mut input = self.memory_addr_input.borrow_mut();
                input.text = format!("{:08X}", base);
                input.selection = input.text.len()..input.text.len();
            }
            WindowAction::InvalidateGxCaches => self.gx_invalidate_requested = true,
            WindowAction::DumpGxTextures => self.gx_dump_requested = true,
            WindowAction::SetFreecamEnabled(enabled) => self.freecam.enabled = enabled,
            WindowAction::SetFreecamSpeed(speed) => self.freecam.speed = speed,
            WindowAction::ResetFreecam => self.freecam.reset(),
            _ => {}
        }
    }

    pub fn view<const S: SystemId>(&mut self, emulator: &System<S>, ctx: &RenderContext) -> View {
        let mut toggle_rows = Vec::new();
        for chunk in DEBUG_WINDOWS.chunks(5) {
            let toggles = chunk
                .iter()
                .map(|&kind| {
                    let actions = self.actions.clone();
                    toggle(kind.title(), self.is_open(kind), move || {
                        push_action(&actions, WindowAction::Toggle(kind));
                    })
                })
                .collect::<Vec<_>>();
            toggle_rows.push(Row(Modifier::new().gap(Dp(10.0)).align_items(AlignItems::CENTER)).child(toggles));
        }

        let mut windows = Vec::new();
        for &kind in DEBUG_WINDOWS.iter() {
            if self.is_open(kind) {
                windows.push(panel(kind.title(), self.window(kind, emulator, ctx)));
            }
        }

        let scroll = remember_scroll_state("web:debug:windows");
        let list = Column(Modifier::new().fill_max_width().gap(Dp(6.0))).child(windows);
        let body = if self.freecam.enabled {
            list
        } else {
            ScrollArea(Modifier::new().fill_max_size(), scroll, list)
        };

        Column(
            Modifier::new()
                .fill_max_size()
                .padding(Dp(8.0))
                .gap(Dp(6.0))
                .align_items(AlignItems::START),
        )
        .child(panel(
            "",
            Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child(toggle_rows),
        ))
        .child(ReposeBox(Modifier::new().fill_max_width().weight(1.0).min_height(Dp(0.0))).child(body))
    }

    fn window<const S: SystemId>(&mut self, kind: WindowKind, emulator: &System<S>, ctx: &RenderContext) -> View {
        let actions = &self.actions;
        match kind {
            WindowKind::Cpu => dbglib::windows::cpu::cpu_window(
                &emulator.gekko,
                &emulator.mmio,
                self.symbols.as_ref(),
                self.debugger.breakpoints(),
            ),
            WindowKind::Callstack => {
                dbglib::windows::callstack::callstack_window(&emulator.gekko, &emulator.mmio, self.symbols.as_ref())
            }
            WindowKind::Dsp => dbglib::windows::dsp::dsp_window(&emulator.dsp, actions),
            WindowKind::Gx => dbglib::windows::gx::gx_window(
                &emulator.gx,
                &emulator.mmio,
                &self.freecam,
                ctx,
                &mut self.gx_preview,
                actions,
            ),
            WindowKind::Memory => {
                dbglib::windows::mmio::mmio_window(self.memory_base, &self.memory_addr_input, &emulator.mmio, actions)
            }
            WindowKind::Dvd => dbglib::windows::dvd::dvd_window(&emulator.di),
            WindowKind::Exi => dbglib::windows::exi::exi_window(&emulator.exi),
            WindowKind::Irq => dbglib::windows::irq::irq_window(&emulator.gekko, &emulator.pi),
            WindowKind::Controls => dbglib::windows::controls::controls_window(
                self.debugger.state(),
                &self.run_until_addr_input,
                self.debugger.is_tracing(),
                self.debugger.is_dsp_tracing(),
                actions,
            ),
            WindowKind::Breakpoints => {
                dbglib::windows::breakpoints::breakpoints_window(&self.debugger, &self.breakpoint_addr_input, actions)
            }
            WindowKind::FifoRecorder | WindowKind::Lua => ReposeBox(Modifier::new()),
            WindowKind::About => dbglib::windows::about::about_window(),
        }
    }
}

fn toggle(label: &str, checked: bool, on_toggle: impl Fn() + 'static) -> View {
    let th = theme();
    let inner = if checked {
        ReposeBox(Modifier::new().size(Dp(8.0), Dp(8.0)).background(th.primary))
    } else {
        ReposeBox(Modifier::new())
    };

    Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
        ReposeBox(
            Modifier::new()
                .size(Dp(14.0), Dp(14.0))
                .border(Dp(1.0), th.outline, Dp(2.0))
                .align_items(AlignItems::CENTER)
                .justify_content(repose_core::JustifyContent::CENTER)
                .on_click(on_toggle),
        )
        .child(inner),
        Text(label.to_owned()).size(Sp(12.0)),
    ))
}

fn panel(title: &str, content: View) -> View {
    let th = theme();
    let body = if title.is_empty() {
        content
    } else {
        Column(Modifier::new().fill_max_width().gap(Dp(4.0)))
            .child((Text(title.to_owned()).size(Sp(13.0)).color(th.primary), content))
    };

    ReposeBox(
        Modifier::new()
            .fill_max_width()
            .background(th.surface_container)
            .border(Dp(1.0), th.outline_variant, Dp(4.0))
            .padding_values(PaddingValues {
                left: Dp(6.0),
                right: Dp(6.0),
                top: Dp(4.0),
                bottom: Dp(4.0),
            }),
    )
    .child(body)
}
