use std::cell::RefCell;
use std::rc::Rc;

use recko::SystemId;
use recko::mmio::Mmio;
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Column, Row, Text, TextFieldState, TextStyle, ViewExt};

use super::{ActionQueue, WindowAction, fixed, mono, push_action, separator, table_row, text_input_submit, vscroll};

pub fn mmio_window<const SYSTEM: SystemId>(
    base: u32,
    addr_input: &Rc<RefCell<TextFieldState>>,
    mmio: &Mmio<SYSTEM>,
    actions: &ActionQueue,
) -> View {
    let go_action = {
        let go_actions = actions.clone();
        let go_input = addr_input.clone();
        move || {
            let text = go_input.borrow().text.clone();
            let s = text.trim().trim_start_matches("0x").trim_start_matches("0X");
            if let Ok(addr) = u32::from_str_radix(s, 16) {
                push_action(&go_actions, WindowAction::SetMemoryBase(addr & !0xF));
            }
        }
    };
    let prev_actions = actions.clone();
    let next_actions = actions.clone();

    let go = super::button("Go", true, go_action.clone());

    let row = |addr: u32| {
        let mut hex = String::with_capacity(16 * 3 + 1);
        let mut ascii = String::with_capacity(16);

        for col in 0u32..16 {
            if col == 8 {
                hex.push(' ');
            }
            let byte = mmio.virt_read_u8(addr.wrapping_add(col));
            hex.push_str(&format!("{:02X}", byte));
            if col < 15 {
                hex.push(' ');
            }
            ascii.push(if byte.is_ascii_graphic() { byte as char } else { '.' });
        }

        table_row((
            fixed(74.0, mono(format!("{:08X}", addr))),
            fixed(370.0, mono(hex)),
            mono(ascii),
        ))
    };

    Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
        Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
            Text("Address:".to_owned()).size(Sp(12.0)),
            text_input_submit(addr_input, 90.0, go_action),
            go,
            super::button("<", true, move || {
                push_action(&prev_actions, WindowAction::SetMemoryBase(base.saturating_sub(256)));
            }),
            super::button(">", true, move || {
                push_action(&next_actions, WindowAction::SetMemoryBase(base.saturating_add(256)));
            }),
        )),
        separator(),
        vscroll(
            "memory:hex",
            Column(Modifier::new().fill_max_width().gap(Dp(1.0)))
                .child((0u32..16).map(|r| row(base.wrapping_add(r * 16))).collect::<Vec<_>>()),
        ),
    ))
}
