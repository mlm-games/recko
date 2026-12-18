pub mod about;
pub mod breakpoints;
pub mod callstack;
pub mod controls;
pub mod cpu;
pub mod dsp;
pub mod dvd;
pub mod exi;
pub mod fifo;
pub mod gx;
pub mod irq;
pub mod lua;
pub mod mmio;

use std::cell::RefCell;
use std::rc::Rc;

use disasm::tokenizer::AsmToken;
use repose_core::locals::theme;
use repose_core::{
    AlignItems, Color, Dp, FontWeight, JustifyContent, Modifier, PaddingValues, Sp, View, request_frame,
};
use repose_ui::{
    BasicTextField, Box as ReposeBox, Column, IntoChildren, Row, Text, TextFieldConfig, TextFieldState, TextStyle,
    ViewExt,
};

use crate::EmulatorState;
use crate::windows::fifo::FifoRecorderAction;

pub const ACCENT_BLUE: Color = Color(100, 180, 255, 255);
pub const ACCENT_YELLOW: Color = Color(255, 200, 100, 255);
pub const ACCENT_GREEN: Color = Color(150, 220, 150, 255);
pub const ACCENT_RED: Color = Color(255, 150, 150, 255);
pub const ACCENT_ORANGE: Color = Color(255, 180, 60, 255);
pub const SYMBOL_GOLD: Color = Color(220, 180, 80, 255);
pub const DIM: Color = Color(100, 100, 100, 255);
pub const LOG: Color = Color(200, 200, 200, 255);
pub const OK_GREEN: Color = Color(100, 220, 100, 255);
pub const OFF_GRAY: Color = Color(70, 70, 70, 255);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowKind {
    Cpu,
    Callstack,
    Dsp,
    Gx,
    Memory,
    Dvd,
    Exi,
    Irq,
    Controls,
    Breakpoints,
    FifoRecorder,
    Lua,
    About,
}

impl WindowKind {
    pub const ALL: [WindowKind; 13] = [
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
        WindowKind::FifoRecorder,
        WindowKind::Lua,
        WindowKind::About,
    ];

    pub fn title(self) -> &'static str {
        match self {
            WindowKind::Cpu => "CPU",
            WindowKind::Callstack => "Call Stack",
            WindowKind::Dsp => "DSP",
            WindowKind::Gx => "GX",
            WindowKind::Memory => "Memory",
            WindowKind::Dvd => "DVD",
            WindowKind::Exi => "EXI",
            WindowKind::Irq => "IRQ",
            WindowKind::Controls => "Controls",
            WindowKind::Breakpoints => "Breakpoints",
            WindowKind::FifoRecorder => "FIFO Recorder",
            WindowKind::Lua => "Lua",
            WindowKind::About => "About",
        }
    }

    pub fn id(self) -> u64 {
        self as u64 + 1
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum WindowAction {
    Close(WindowKind),
    Toggle(WindowKind),
    SetEmulatorState(EmulatorState),
    SetDvdCover(Option<bool>),
    StartCpuTrace,
    StopCpuTrace,
    StartDspTrace,
    StopDspTrace,
    DumpDsp,
    AddBreakpoint(u32),
    ToggleBreakpoint(usize),
    RemoveBreakpoint(usize),
    SetMemoryBase(u32),
    InvalidateGxCaches,
    DumpGxTextures,
    SetFreecamEnabled(bool),
    SetFreecamSpeed(f32),
    ResetFreecam,
    FifoRecorder(FifoRecorderAction),
    LoadLua,
    ClearLuaLog,
    SaveState,
    LoadState,
}

pub type ActionQueue = Rc<RefCell<Vec<WindowAction>>>;

pub fn action_queue() -> ActionQueue {
    Rc::new(RefCell::new(Vec::new()))
}

pub fn push_action(actions: &ActionQueue, action: WindowAction) {
    actions.borrow_mut().push(action);
    request_frame();
}

pub(crate) fn mono(text: impl Into<String>) -> View {
    Text(text.into()).font_family("monospace").size(Sp(12.0))
}

pub(crate) fn mono_colored(text: impl Into<String>, color: Color) -> View {
    mono(text).color(color)
}

pub(crate) fn caption(text: impl Into<String>) -> View {
    Text(text.into()).size(Sp(11.0)).color(theme().on_surface_variant)
}

pub(crate) fn section(text: &str) -> View {
    Text(text.to_owned())
        .size(Sp(13.0))
        .font_weight(FontWeight::SEMI_BOLD)
        .color(theme().primary)
}

pub fn separator() -> View {
    ReposeBox(
        Modifier::new()
            .fill_max_width()
            .height(Dp(1.0))
            .background(theme().outline_variant),
    )
}

pub(crate) fn table_row(cells: impl IntoChildren) -> View {
    Row(Modifier::new()
        .fill_max_width()
        .gap(Dp(4.0))
        .align_items(AlignItems::CENTER))
    .child(cells)
}

pub(crate) fn fixed(width: f32, child: View) -> View {
    ReposeBox(Modifier::new().width(Dp(width))).child(child)
}

pub(crate) fn kv(label: &str, value: impl Into<String>) -> View {
    Row(Modifier::new().gap(Dp(8.0)).align_items(AlignItems::CENTER)).child((
        Text(label.to_owned()).size(Sp(12.0)).color(theme().on_surface_variant),
        mono(value),
    ))
}

pub(crate) fn button(label: impl Into<String>, enabled: bool, on_click: impl Fn() + 'static) -> View {
    button_with(Modifier::new(), label, enabled, on_click)
}

pub(crate) fn wide_button(label: impl Into<String>, enabled: bool, on_click: impl Fn() + 'static) -> View {
    button_with(Modifier::new().fill_max_width(), label, enabled, on_click)
}

fn button_with(modifier: Modifier, label: impl Into<String>, enabled: bool, on_click: impl Fn() + 'static) -> View {
    let th = theme();
    let bg = if enabled {
        th.button_bg
    } else {
        th.surface_container_high
    };
    let fg = if enabled { th.on_primary } else { th.on_surface_variant };

    ReposeBox(
        modifier
            .padding_values(PaddingValues {
                left: Dp(8.0),
                right: Dp(8.0),
                top: Dp(4.0),
                bottom: Dp(4.0),
            })
            .background(bg)
            .border(Dp(1.0), th.outline_variant, Dp(4.0))
            .align_items(AlignItems::CENTER)
            .justify_content(JustifyContent::CENTER)
            .enabled(enabled)
            .on_click(on_click),
    )
    .child(Text(label.into()).size(Sp(12.0)).color(fg))
}

pub(crate) fn checkbox(checked: bool, on_toggle: impl Fn() + 'static) -> View {
    let th = theme();
    let inner = if checked {
        ReposeBox(Modifier::new().size(Dp(8.0), Dp(8.0)).background(th.primary))
    } else {
        ReposeBox(Modifier::new())
    };

    ReposeBox(
        Modifier::new()
            .size(Dp(14.0), Dp(14.0))
            .border(Dp(1.0), th.outline, Dp(2.0))
            .align_items(AlignItems::CENTER)
            .justify_content(JustifyContent::CENTER)
            .on_click(on_toggle),
    )
    .child(inner)
}

pub(crate) fn labeled_checkbox(label: &str, checked: bool, on_toggle: impl Fn() + 'static) -> View {
    Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER))
        .child((checkbox(checked, on_toggle), Text(label.to_owned()).size(Sp(12.0))))
}

pub(crate) fn flag(val: bool) -> View {
    let color = if val { OK_GREEN } else { OFF_GRAY };
    ReposeBox(
        Modifier::new()
            .size(Dp(10.0), Dp(10.0))
            .background(color)
            .border(Dp(0.0), Color::TRANSPARENT, Dp(5.0)),
    )
}

pub fn bit_indicator(val: bool) -> View {
    let th = theme();
    let inner = if val {
        ReposeBox(Modifier::new().size(Dp(8.0), Dp(8.0)).background(th.primary))
    } else {
        ReposeBox(Modifier::new())
    };

    ReposeBox(
        Modifier::new()
            .size(Dp(14.0), Dp(14.0))
            .border(Dp(1.0), th.outline, Dp(2.0))
            .align_items(AlignItems::CENTER)
            .justify_content(JustifyContent::CENTER),
    )
    .child(inner)
}

pub(crate) fn vseparator() -> View {
    ReposeBox(
        Modifier::new()
            .fill_max_height()
            .width(Dp(1.0))
            .background(theme().outline_variant),
    )
}

pub(crate) fn empty() -> View {
    ReposeBox(Modifier::new())
}

pub(crate) fn text_input(state: &Rc<RefCell<TextFieldState>>, width: f32) -> View {
    let th = theme();
    BasicTextField(
        state.clone(),
        Modifier::new()
            .width(Dp(width))
            .height(Dp(24.0))
            .padding_values(PaddingValues {
                left: Dp(6.0),
                right: Dp(4.0),
                top: Dp(3.0),
                bottom: Dp(2.0),
            })
            .background(th.surface_container_highest)
            .border(Dp(1.0), th.outline_variant, Dp(3.0)),
        "",
        TextFieldConfig {
            text_style: repose_core::TextStyle {
                font_size: Sp(12.0),
                font_family: Some("monospace"),
                ..Default::default()
            },
            line_limits: repose_core::TextFieldLineLimits::SingleLine,
            focus_tracker: Some(text_focus_tracker(Rc::as_ptr(state) as u64)),
            ..Default::default()
        },
    )
}

thread_local! {
    static TEXT_FOCUS_TRACKERS: RefCell<Vec<std::rc::Weak<std::cell::Cell<bool>>>> = const {
        RefCell::new(Vec::new())
    };
}

pub(crate) fn text_focus_tracker(key: u64) -> Rc<std::cell::Cell<bool>> {
    let tracker: Rc<std::cell::Cell<bool>> =
        repose_core::remember_with_key(format!("text-focus:{key}"), || std::cell::Cell::new(false));
    TEXT_FOCUS_TRACKERS.with(|list| {
        let mut list = list.borrow_mut();
        list.retain(|weak| weak.strong_count() > 0);
        if !list.iter().any(|weak| weak.as_ptr() == Rc::as_ptr(&tracker)) {
            list.push(Rc::downgrade(&tracker));
        }
    });
    tracker
}

/// Whether a text input currently holds focus, so shells can keep typing from
/// leaking into gamepad-style key bindings.
pub fn text_input_focused() -> bool {
    TEXT_FOCUS_TRACKERS.with(|list| {
        list.borrow()
            .iter()
            .any(|weak| weak.upgrade().is_some_and(|cell| cell.get()))
    })
}

pub(crate) fn vscroll(key: &str, content: View) -> View {
    vscroll_mod(
        key,
        Modifier::new().fill_max_width().weight(1.0).min_height(Dp(0.0)),
        content,
    )
}

pub(crate) fn vscroll_fill(key: &str, content: View) -> View {
    vscroll_mod(key, Modifier::new().fill_max_size(), content)
}

fn vscroll_mod(key: &str, modifier: Modifier, content: View) -> View {
    let state = repose_ui::scroll::remember_scroll_state(key);
    repose_ui::scroll::ScrollArea(modifier, state, content)
}

pub(crate) fn collapsible(key: &str, title: impl Into<String>, content: impl FnOnce() -> View) -> View {
    let open = repose_core::remember_mutable_with_key(format!("collapse:{key}"), || false);
    let expanded = *open.get();
    let toggle = open.clone();
    let th = theme();

    let header = Row(Modifier::new()
        .fill_max_width()
        .gap(Dp(6.0))
        .align_items(AlignItems::CENTER)
        .padding_values(PaddingValues {
            left: Dp(4.0),
            right: Dp(4.0),
            top: Dp(2.0),
            bottom: Dp(2.0),
        })
        .background(th.surface_container)
        .on_click(move || {
            let next = !*toggle.get();
            toggle.set(next);
            request_frame();
        }))
    .child((
        Text(if expanded { "v" } else { ">" }.to_owned())
            .font_family("monospace")
            .size(Sp(11.0)),
        Text(title.into()).size(Sp(12.0)),
    ));

    Column(Modifier::new().fill_max_width()).child((header, if expanded { content() } else { empty() }))
}

pub(crate) fn token_spans(text: &str) -> View {
    let tokens = disasm::tokenizer::tokenize(text);
    Row(Modifier::new().gap(Dp(0.0)).align_items(AlignItems::CENTER)).child(
        tokens
            .iter()
            .map(|token| {
                let mut span = Text(token.to_string()).font_family("monospace").size(Sp(12.0));
                if let Some(color) = token_color(token) {
                    span = span.color(color);
                }
                span
            })
            .collect::<Vec<_>>(),
    )
}

pub(crate) fn token_color(token: &AsmToken<'_>) -> Option<Color> {
    match token {
        AsmToken::Mnemonic(_) => Some(ACCENT_BLUE),
        AsmToken::Gpr(_) | AsmToken::Fpr(_) | AsmToken::CrField(_) | AsmToken::Spr(_) => Some(ACCENT_YELLOW),
        AsmToken::ImmSigned(_)
        | AsmToken::ImmUnsigned(_)
        | AsmToken::ImmHex(_)
        | AsmToken::Displacement(_)
        | AsmToken::AddrPrefix
        | AsmToken::ImmPrefix => Some(ACCENT_GREEN),
        AsmToken::BranchTarget(_) => Some(ACCENT_RED),
        AsmToken::Punct(_) | AsmToken::Text(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use recko::gekko::Gekko;
    use recko::mmio::Mmio;
    use repose_ui::Interactions;

    use super::*;
    use crate::{Breakpoint, Debugger};

    fn layout(build: impl FnOnce() -> View, size: (u32, u32)) {
        let guard = repose_core::ComposeGuard::begin();
        let view = build();
        let (scene, _, _) = repose_ui::layout_and_paint(&view, size, &HashMap::new(), &Interactions::default(), None);
        assert!(!scene.nodes.is_empty());
        drop(guard);
        repose_core::runtime::shutdown_composition();
    }

    #[test]
    fn about_window_composes() {
        layout(about::about_window, (640, 480));
    }

    #[test]
    fn cpu_window_composes() {
        layout(
            || {
                let cpu = Gekko::new(0x8000_3100);
                let mmio = Mmio::<{ recko::GC }>::new();
                cpu::cpu_window(
                    &cpu,
                    &mmio,
                    None,
                    &[Breakpoint {
                        addr: 0x8000_3100,
                        enabled: true,
                    }],
                )
            },
            (900, 560),
        );
    }

    #[test]
    fn callstack_window_composes() {
        layout(
            || {
                let cpu = Gekko::new(0x8000_3100);
                let mmio = Mmio::<{ recko::GC }>::new();
                callstack::callstack_window(&cpu, &mmio, None)
            },
            (460, 380),
        );
    }

    #[test]
    fn controls_window_composes() {
        layout(
            || {
                let input = Rc::new(RefCell::new(TextFieldState::new()));
                let actions = action_queue();
                controls::controls_window(crate::EmulatorState::Paused, &input, false, false, &actions)
            },
            (300, 600),
        );
    }

    #[test]
    fn memory_window_composes() {
        layout(
            || {
                let input = Rc::new(RefCell::new(TextFieldState::new()));
                let actions = action_queue();
                let mmio = Mmio::<{ recko::GC }>::new();
                mmio::mmio_window(0x8000_0000, &input, &mmio, &actions)
            },
            (620, 420),
        );
    }

    #[test]
    fn fifo_and_lua_windows_compose() {
        layout(
            || {
                let input = Rc::new(RefCell::new(TextFieldState::new()));
                let actions = action_queue();
                Column(Modifier::new().fill_max_size()).child((
                    fifo::fifo_window(None, &input, "", &actions),
                    lua::lua_window(&input, &["[lua] hello".to_string()], &actions),
                ))
            },
            (640, 500),
        );
    }

    #[test]
    fn collapsible_composes() {
        layout(
            || collapsible("test", "Section", || Text("body".to_owned())),
            (300, 200),
        );
    }

    #[test]
    fn breakpoints_window_composes() {
        layout(
            || {
                let input = Rc::new(RefCell::new(TextFieldState::new()));
                let actions = action_queue();
                let mut debugger = Debugger::new();
                debugger.add_breakpoint(0x8000_3100);
                breakpoints::breakpoints_window(&debugger, &input, &actions)
            },
            (400, 300),
        );
    }
}
