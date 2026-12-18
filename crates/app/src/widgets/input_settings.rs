use hostinput::mapping::{GcProfile, WiiProfile};
use hostinput::{Button, InputConfig};
use recko::flipper::si::pad;
use recko::hollywood::starlet::hle::usb;

use crate::keybinds::{self, KeyTarget, KeyboardConfig, Keymap};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputTab {
    #[default]
    Gc,
    Wii,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KeyboardTab {
    #[default]
    Gc,
    Wii,
    Hotkeys,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindTarget {
    GcA,
    GcB,
    GcX,
    GcY,
    GcStart,
    GcZ,
    WiiA,
    WiiB,
    WiiOne,
    WiiTwo,
    WiiPlus,
    WiiMinus,
    WiiHome,
    NunchukC,
    NunchukZ,
    Shake,
    Recenter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvertTarget {
    GcStickX,
    GcStickY,
    GcCstickX,
    GcCstickY,
    NunchukX,
    NunchukY,
    StickDpadX,
    StickDpadY,
    PointerX,
    PointerY,
}

const GC_TARGETS: [(BindTarget, &str); 6] = [
    (BindTarget::GcA, "A"),
    (BindTarget::GcB, "B"),
    (BindTarget::GcX, "X"),
    (BindTarget::GcY, "Y"),
    (BindTarget::GcStart, "Start"),
    (BindTarget::GcZ, "Z"),
];

const WII_TARGETS: [(BindTarget, &str); 11] = [
    (BindTarget::WiiA, "A"),
    (BindTarget::WiiB, "B"),
    (BindTarget::WiiOne, "1"),
    (BindTarget::WiiTwo, "2"),
    (BindTarget::WiiPlus, "Plus"),
    (BindTarget::WiiMinus, "Minus"),
    (BindTarget::WiiHome, "Home"),
    (BindTarget::NunchukC, "Nunchuk C"),
    (BindTarget::NunchukZ, "Nunchuk Z"),
    (BindTarget::Shake, "Shake"),
    (BindTarget::Recenter, "Recenter"),
];

const POINTER_SOURCES: [&str; 5] = ["auto", "gyro", "stick", "touchpad", "mouse"];

pub fn field(config: &mut InputConfig, target: BindTarget) -> &mut Option<String> {
    match target {
        BindTarget::GcA => &mut config.gc.a,
        BindTarget::GcB => &mut config.gc.b,
        BindTarget::GcX => &mut config.gc.x,
        BindTarget::GcY => &mut config.gc.y,
        BindTarget::GcStart => &mut config.gc.start,
        BindTarget::GcZ => &mut config.gc.z,
        BindTarget::WiiA => &mut config.wii.a,
        BindTarget::WiiB => &mut config.wii.b,
        BindTarget::WiiOne => &mut config.wii.one,
        BindTarget::WiiTwo => &mut config.wii.two,
        BindTarget::WiiPlus => &mut config.wii.plus,
        BindTarget::WiiMinus => &mut config.wii.minus,
        BindTarget::WiiHome => &mut config.wii.home,
        BindTarget::NunchukC => &mut config.wii.nunchuk_c,
        BindTarget::NunchukZ => &mut config.wii.nunchuk_z,
        BindTarget::Shake => &mut config.wii.shake,
        BindTarget::Recenter => &mut config.wii.recenter,
    }
}

pub fn invert_field(config: &mut InputConfig, target: InvertTarget) -> &mut Option<bool> {
    match target {
        InvertTarget::GcStickX => &mut config.gc.invert_stick_x,
        InvertTarget::GcStickY => &mut config.gc.invert_stick_y,
        InvertTarget::GcCstickX => &mut config.gc.invert_cstick_x,
        InvertTarget::GcCstickY => &mut config.gc.invert_cstick_y,
        InvertTarget::NunchukX => &mut config.wii.invert_nunchuk_x,
        InvertTarget::NunchukY => &mut config.wii.invert_nunchuk_y,
        InvertTarget::StickDpadX => &mut config.wii.invert_stick_dpad_x,
        InvertTarget::StickDpadY => &mut config.wii.invert_stick_dpad_y,
        InvertTarget::PointerX => &mut config.wii.invert_pointer_x,
        InvertTarget::PointerY => &mut config.wii.invert_pointer_y,
    }
}

fn invert_value(config: &InputConfig, target: InvertTarget) -> bool {
    let field = match target {
        InvertTarget::GcStickX => &config.gc.invert_stick_x,
        InvertTarget::GcStickY => &config.gc.invert_stick_y,
        InvertTarget::GcCstickX => &config.gc.invert_cstick_x,
        InvertTarget::GcCstickY => &config.gc.invert_cstick_y,
        InvertTarget::NunchukX => &config.wii.invert_nunchuk_x,
        InvertTarget::NunchukY => &config.wii.invert_nunchuk_y,
        InvertTarget::StickDpadX => &config.wii.invert_stick_dpad_x,
        InvertTarget::StickDpadY => &config.wii.invert_stick_dpad_y,
        InvertTarget::PointerX => &config.wii.invert_pointer_x,
        InvertTarget::PointerY => &config.wii.invert_pointer_y,
    };

    field.unwrap_or(false)
}

fn display_name(button: Button) -> &'static str {
    match button {
        Button::South => "South",
        Button::East => "East",
        Button::West => "West",
        Button::North => "North",
        Button::L1 => "L1",
        Button::R1 => "R1",
        Button::L2 => "L2",
        Button::R2 => "R2",
        Button::L3 => "L3",
        Button::R3 => "R3",
        Button::Start => "Start",
        Button::Select => "Select",
        Button::Guide => "Guide",
        Button::DpadUp => "D-Pad Up",
        Button::DpadDown => "D-Pad Down",
        Button::DpadLeft => "D-Pad Left",
        Button::DpadRight => "D-Pad Right",
        Button::TouchpadClick => "Touchpad",
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();

    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn bound(buttons: &[(Button, u16)], mask: u16) -> String {
    buttons
        .iter()
        .find(|(_, m)| *m == mask)
        .map(|(b, _)| self::display_name(*b).to_owned())
        .unwrap_or_else(|| "Unbound".to_owned())
}

fn effective(gc: &GcProfile, wii: &WiiProfile, target: BindTarget) -> String {
    match target {
        BindTarget::GcA => self::bound(&gc.buttons, pad::A),
        BindTarget::GcB => self::bound(&gc.buttons, pad::B),
        BindTarget::GcX => self::bound(&gc.buttons, pad::X),
        BindTarget::GcY => self::bound(&gc.buttons, pad::Y),
        BindTarget::GcStart => self::bound(&gc.buttons, pad::START),
        BindTarget::GcZ => self::bound(&gc.buttons, pad::Z),
        BindTarget::WiiA => self::bound(&wii.buttons, usb::BTN_A),
        BindTarget::WiiB => self::bound(&wii.buttons, usb::BTN_B),
        BindTarget::WiiOne => self::bound(&wii.buttons, usb::BTN_ONE),
        BindTarget::WiiTwo => self::bound(&wii.buttons, usb::BTN_TWO),
        BindTarget::WiiPlus => self::bound(&wii.buttons, usb::BTN_PLUS),
        BindTarget::WiiMinus => self::bound(&wii.buttons, usb::BTN_MINUS),
        BindTarget::WiiHome => self::bound(&wii.buttons, usb::BTN_HOME),
        BindTarget::NunchukC => self::display_name(wii.nunchuk_c).to_owned(),
        BindTarget::NunchukZ => self::display_name(wii.nunchuk_z).to_owned(),
        BindTarget::Shake => wii
            .shake
            .map(|b| self::display_name(b).to_owned())
            .unwrap_or_else(|| "None".to_owned()),
        BindTarget::Recenter => self::display_name(wii.recenter).to_owned(),
    }
}

pub fn pressed_button(fresh: u32) -> Option<Button> {
    Button::ALL.iter().copied().find(|b| fresh & b.mask() != 0)
}

use repose_core::{
    AlignItems, Modifier, PaddingValues, RenderContext as _RenderContext, ScrollAxisBinding, UnitExt, View,
};
use repose_ui::{Box, Column, Row, Text, TextStyle, ViewExt};

use crate::config::WiiPresetId;
use crate::keybinds::{GC_KEY_TARGETS, HOTKEY_TARGETS, WII_KEY_TARGETS};
use crate::launcher::{Action, Actions, Launcher};
use crate::theme::Palette;

fn chip(palette: &Palette, label: &str, selected: bool, action: Action, actions: &Actions) -> View {
    let background = if selected { palette.accent } else { palette.surface_2 };
    let foreground = if selected {
        palette.on_accent()
    } else {
        palette.text_dim
    };
    let actions = actions.clone();
    Box(Modifier::new()
        .padding_values(PaddingValues {
            left: 10.dp(),
            right: 10.dp(),
            top: 4.dp(),
            bottom: 4.dp(),
        })
        .background(background)
        .clip_rounded(5.dp())
        .on_pointer_up(move |_| actions.borrow_mut().push(action.clone())))
    .child(Text(label.to_owned()).size(12.sp()).color(foreground))
}

fn bind_row(palette: &Palette, label: &str, value: &str, target: BindTarget, armed: bool, actions: &Actions) -> View {
    let actions = actions.clone();
    Row(Modifier::new()
        .fill_max_width()
        .gap(8.dp())
        .align_items(AlignItems::CENTER)
        .on_pointer_up(move |_| actions.borrow_mut().push(Action::CaptureBind(target))))
    .child(vec![
        Box(Modifier::new().width(130.dp())).child(Text(label.to_owned()).size(12.sp()).color(palette.text)),
        Text(if armed {
            "press a button...".to_owned()
        } else {
            value.to_owned()
        })
        .size(12.sp())
        .color(if armed { palette.accent } else { palette.text_mute }),
    ])
}

fn invert_row(palette: &Palette, label: &str, target: InvertTarget, on: bool, actions: &Actions) -> View {
    let actions = actions.clone();
    Row(Modifier::new().gap(8.dp()).align_items(AlignItems::CENTER)).child(vec![
        Box(Modifier::new().width(130.dp())).child(Text(label.to_owned()).size(12.sp()).color(palette.text)),
        Box(Modifier::new()
            .padding_values(PaddingValues {
                left: 8.dp(),
                right: 8.dp(),
                top: 2.dp(),
                bottom: 2.dp(),
            })
            .background(if on { palette.accent } else { palette.surface_2 })
            .clip_rounded(4.dp())
            .on_pointer_up(move |_| actions.borrow_mut().push(Action::ToggleInvert(target))))
        .child(
            Text(if on { "on" } else { "off" }.to_owned())
                .size(11.sp())
                .color(palette.text_dim),
        ),
    ])
}

fn key_row(
    palette: &Palette,
    label: &str,
    binding: String,
    target: KeyTarget,
    capturing: bool,
    actions: &Actions,
) -> View {
    let actions = actions.clone();
    Box(Modifier::new()
        .fill_max_width()
        .padding_values(PaddingValues {
            left: 6.dp(),
            right: 6.dp(),
            top: 3.dp(),
            bottom: 3.dp(),
        })
        .clip_rounded(4.dp())
        .on_pointer_up(move |_| actions.borrow_mut().push(Action::CaptureKey(target))))
    .child(
        Row(Modifier::new().fill_max_width().align_items(AlignItems::CENTER)).child(vec![
            Box(Modifier::new().width(130.dp())).child(Text(label.to_owned()).size(12.sp()).color(palette.text)),
            Text(if capturing {
                "press a key...".to_owned()
            } else {
                binding
            })
            .size(12.sp())
            .color(if capturing { palette.accent } else { palette.text_mute }),
        ]),
    )
}

fn preset_section(palette: &Palette, launcher: &Launcher, actions: &Actions) -> View {
    let active = launcher.config.active_wii_preset();
    let chips = Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
        chip(
            palette,
            "Upright",
            active == WiiPresetId::Upright,
            Action::WiiPreset(WiiPresetId::Upright),
            actions,
        ),
        chip(
            palette,
            "Sideways",
            active == WiiPresetId::Sideways,
            Action::WiiPreset(WiiPresetId::Sideways),
            actions,
        ),
        chip(palette, "Reset preset", false, Action::WiiPresetReset, actions),
    ]);

    Column(Modifier::new().gap(4.dp())).child(vec![
        Text("Preset".to_owned()).size(13.sp()).color(palette.text_dim),
        chips,
    ])
}

fn toggles_section(palette: &Palette, config: &InputConfig, actions: &Actions) -> View {
    let nunchuk = config.wii.nunchuk_attached.unwrap_or(true);
    let left_stick = config.wii.left_stick_dpad.unwrap_or(false);
    let stick = config.wii.stick_dpad.unwrap_or(false);

    Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
        chip(palette, "Nunchuk", nunchuk, Action::ToggleNunchuk, actions),
        chip(
            palette,
            "Left stick D-pad",
            left_stick,
            Action::ToggleLeftStickDpad,
            actions,
        ),
        chip(palette, "Stick D-pad", stick, Action::ToggleStickDpad, actions),
    ])
}

fn pointer_section(palette: &Palette, config: &InputConfig, actions: &Actions) -> View {
    let current = config.wii.pointer.as_deref().unwrap_or("auto");
    let sources = Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(
        POINTER_SOURCES
            .iter()
            .map(|name| chip(palette, name, current == *name, Action::SetPointerSource(name), actions))
            .collect::<Vec<_>>(),
    );

    let sensitivity = config.wii.pointer_sensitivity.unwrap_or(1.0);
    let step = |label: &str, delta: f32| {
        let actions = actions.clone();
        Box(Modifier::new()
            .padding_values(PaddingValues {
                left: 8.dp(),
                right: 8.dp(),
                top: 2.dp(),
                bottom: 2.dp(),
            })
            .background(palette.surface_2)
            .clip_rounded(4.dp())
            .on_pointer_up(move |_| actions.borrow_mut().push(Action::AdjustSensitivity(delta))))
        .child(Text(label.to_owned()).size(12.sp()).color(palette.text_dim))
    };

    Column(Modifier::new().gap(4.dp())).child(vec![
        Text("Pointer".to_owned()).size(13.sp()).color(palette.text_dim),
        sources,
        Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
            Box(Modifier::new().width(130.dp()))
                .child(Text("Sensitivity".to_owned()).size(12.sp()).color(palette.text)),
            step("-", -0.1),
            Text(format!("{sensitivity:.1}")).size(12.sp()).color(palette.text_mute),
            step("+", 0.1),
        ]),
    ])
}

fn keyboard_section(palette: &Palette, launcher: &Launcher, actions: &Actions) -> View {
    let tab = launcher.keyboard_tab;
    let keymap = launcher.config.keyboard.resolve();
    let chips = Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
        chip(
            palette,
            "Pad",
            tab == KeyboardTab::Gc,
            Action::KeyboardTab(KeyboardTab::Gc),
            actions,
        ),
        chip(
            palette,
            "Wii",
            tab == KeyboardTab::Wii,
            Action::KeyboardTab(KeyboardTab::Wii),
            actions,
        ),
        chip(
            palette,
            "Hotkeys",
            tab == KeyboardTab::Hotkeys,
            Action::KeyboardTab(KeyboardTab::Hotkeys),
            actions,
        ),
    ]);

    let targets: &[(KeyTarget, &str)] = match tab {
        KeyboardTab::Gc => GC_KEY_TARGETS,
        KeyboardTab::Wii => WII_KEY_TARGETS,
        KeyboardTab::Hotkeys => HOTKEY_TARGETS,
    };
    let rows = Column(Modifier::new().gap(2.dp())).child(
        targets
            .iter()
            .map(|(target, label)| {
                key_row(
                    palette,
                    label,
                    keybinds::key_label(keymap.code(*target)),
                    *target,
                    launcher.capture == Some(*target),
                    actions,
                )
            })
            .collect::<Vec<_>>(),
    );

    Column(Modifier::new().gap(6.dp())).child(vec![
        Text("Keyboard".to_owned()).size(13.sp()).color(palette.text_dim),
        chips,
        Box(Modifier::new()
            .height(180.dp())
            .fill_max_width()
            .vertical_scroll(ScrollAxisBinding {
                show_scrollbar: true,
                ..Default::default()
            }))
        .child(rows),
    ])
}

/// The input settings panel: controller tabs and the bindings the config
/// resolves for the selected tab, plus the invert toggles.
pub fn settings(palette: &Palette, launcher: &Launcher, actions: &Actions) -> View {
    let config = &launcher.config.input;
    let gc = config.gc_profile();
    let wii = config.wii_profile();
    let tab = launcher.input_tab;

    let tabs = Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
        chip(
            palette,
            "GameCube",
            tab == InputTab::Gc,
            Action::InputTab(InputTab::Gc),
            actions,
        ),
        chip(
            palette,
            "Wii",
            tab == InputTab::Wii,
            Action::InputTab(InputTab::Wii),
            actions,
        ),
    ]);

    let targets: &[(BindTarget, &str)] = match tab {
        InputTab::Gc => &GC_TARGETS,
        InputTab::Wii => &WII_TARGETS,
    };
    let binds = Column(Modifier::new().gap(4.dp())).child(
        targets
            .iter()
            .map(|(target, label)| {
                bind_row(
                    palette,
                    label,
                    &effective(&gc, &wii, *target),
                    *target,
                    launcher.pad_capture == Some(*target),
                    actions,
                )
            })
            .collect::<Vec<_>>(),
    );

    let inverts: Vec<(InvertTarget, &str)> = match tab {
        InputTab::Gc => vec![
            (InvertTarget::GcStickX, "Stick X"),
            (InvertTarget::GcStickY, "Stick Y"),
            (InvertTarget::GcCstickX, "C-Stick X"),
            (InvertTarget::GcCstickY, "C-Stick Y"),
        ],
        InputTab::Wii => vec![
            (InvertTarget::NunchukX, "Nunchuk X"),
            (InvertTarget::NunchukY, "Nunchuk Y"),
            (InvertTarget::StickDpadX, "Stick D-pad X"),
            (InvertTarget::StickDpadY, "Stick D-pad Y"),
            (InvertTarget::PointerX, "Pointer X"),
            (InvertTarget::PointerY, "Pointer Y"),
        ],
    };
    let invert_rows = Column(Modifier::new().gap(4.dp())).child(
        inverts
            .into_iter()
            .map(|(target, label)| invert_row(palette, label, target, invert_value(config, target), actions))
            .collect::<Vec<_>>(),
    );

    Column(Modifier::new().fill_max_size().padding(12.dp()).gap(10.dp())).child(vec![
        tabs,
        Box(Modifier::new()
            .weight(1.0)
            .fill_max_width()
            .vertical_scroll(ScrollAxisBinding {
                show_scrollbar: true,
                ..Default::default()
            }))
        .child(binds),
        invert_rows,
        if tab == InputTab::Wii {
            Column(Modifier::new().gap(8.dp())).child(vec![
                preset_section(palette, launcher, actions),
                toggles_section(palette, config, actions),
                pointer_section(palette, config, actions),
            ])
        } else {
            Box(Modifier::new())
        },
        keyboard_section(palette, launcher, actions),
    ])
}
