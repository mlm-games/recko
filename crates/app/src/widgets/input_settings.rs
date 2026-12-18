use hostinput::mapping::{GcProfile, WiiProfile};
use hostinput::{Button, InputConfig};
use recko::flipper::si::pad;
use recko::hollywood::starlet::hle::usb;

use crate::keybinds::{self, KeyTarget, KeyboardConfig, Keymap};
use crate::theme::Palette;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputTab {
    Gc,
    Wii,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyboardTab {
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
