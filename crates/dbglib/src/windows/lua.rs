use std::cell::RefCell;
use std::rc::Rc;

use repose_core::locals::theme;
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{BasicTextField, Box as ReposeBox, Column, Row, TextFieldConfig, TextFieldState, ViewExt};

use super::{ActionQueue, LOG, WindowAction, mono_colored, push_action, separator, vscroll};

fn editor(source: &Rc<RefCell<TextFieldState>>) -> View {
    let th = theme();
    BasicTextField(
        source.clone(),
        Modifier::new()
            .fill_max_size()
            .padding(Dp(6.0))
            .background(th.surface_container_lowest)
            .border(Dp(1.0), th.outline_variant, Dp(3.0)),
        "lua source",
        TextFieldConfig {
            text_style: repose_core::TextStyle {
                font_size: Sp(12.0),
                font_family: Some("monospace"),
                ..Default::default()
            },
            line_limits: repose_core::TextFieldLineLimits::MultiLine {
                min_height_in_lines: 4,
                max_height_in_lines: usize::MAX,
            },
            focus_tracker: Some(super::text_focus_tracker(Rc::as_ptr(source) as u64)),
            ..Default::default()
        },
    )
}

pub fn lua_window(source: &Rc<RefCell<TextFieldState>>, logs: &[String], actions: &ActionQueue) -> View {
    let load_actions = actions.clone();
    let clear_actions = actions.clone();

    Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
        Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
            super::button("Load", true, move || push_action(&load_actions, WindowAction::LoadLua)),
            super::button("Clear Log", true, move || {
                push_action(&clear_actions, WindowAction::ClearLuaLog)
            }),
        )),
        separator(),
        ReposeBox(Modifier::new().fill_max_width().weight(3.0)).child(editor(source)),
        separator(),
        ReposeBox(Modifier::new().fill_max_width().weight(2.0)).child(vscroll(
            "lua:logs",
            Column(Modifier::new().fill_max_width().gap(Dp(1.0))).child(
                logs.iter()
                    .map(|line| mono_colored(line.clone(), LOG))
                    .collect::<Vec<_>>(),
            ),
        )),
    ))
}
