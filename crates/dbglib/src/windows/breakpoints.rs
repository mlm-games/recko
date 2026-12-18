use std::cell::RefCell;
use std::rc::Rc;

use repose_core::{AlignItems, Dp, Modifier, View};
use repose_ui::{Column, Row, TextFieldState, ViewExt};

use super::{
    ActionQueue, WindowAction, caption, checkbox, fixed, mono, push_action, separator, text_input_hint, vscroll,
};
use crate::Debugger;

pub fn breakpoints_window(
    debugger: &Debugger,
    addr_input: &Rc<RefCell<TextFieldState>>,
    actions: &ActionQueue,
) -> View {
    let add_actions = actions.clone();
    let add_input = addr_input.clone();

    let add = super::button("Add", true, move || {
        let text = add_input.borrow().text.clone();
        let s = text.trim().trim_start_matches("0x");
        if let Ok(addr) = u32::from_str_radix(s, 16) {
            push_action(&add_actions, WindowAction::AddBreakpoint(addr));
        }
    });

    let list = if debugger.breakpoints().is_empty() {
        caption("No breakpoints.")
    } else {
        vscroll(
            "breakpoints:list",
            Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child(
                debugger
                    .breakpoints()
                    .iter()
                    .enumerate()
                    .map(|(i, bp)| {
                        let toggle_actions = actions.clone();
                        let remove_actions = actions.clone();
                        Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                            checkbox(bp.enabled, move || {
                                push_action(&toggle_actions, WindowAction::ToggleBreakpoint(i))
                            }),
                            fixed(90.0, mono(format!("{:#010X}", bp.addr))),
                            super::button("Remove", true, move || {
                                push_action(&remove_actions, WindowAction::RemoveBreakpoint(i))
                            }),
                        ))
                    })
                    .collect::<Vec<_>>(),
            ),
        )
    };

    Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
        Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER))
            .child((text_input_hint(addr_input, 100.0, "address"), add)),
        separator(),
        list,
    ))
}
