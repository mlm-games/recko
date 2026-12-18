use std::cell::RefCell;
use std::rc::Rc;

use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Column, Row, Text, TextFieldState, TextStyle, ViewExt};

use super::{ActionQueue, WindowAction, push_action, separator, text_input, vscroll_fill, wide_button};
use crate::EmulatorState;

#[allow(clippy::too_many_arguments)]
pub fn controls_window(
    state: EmulatorState,
    run_until_addr_input: &Rc<RefCell<TextFieldState>>,
    tracing: bool,
    dsp_tracing: bool,
    actions: &ActionQueue,
) -> View {
    let is_paused = state == EmulatorState::Paused;
    let is_running = state == EmulatorState::Running;

    let action = {
        let actions = actions.clone();
        move |a: WindowAction| {
            let actions = actions.clone();
            move || push_action(&actions, a.clone())
        }
    };

    let run_until = {
        let actions = actions.clone();
        let input = run_until_addr_input.clone();
        move || {
            let text = input.borrow().text.clone();
            let s = text.trim().trim_start_matches("0x");
            if let Ok(addr) = u32::from_str_radix(s, 16) {
                push_action(
                    &actions,
                    WindowAction::SetEmulatorState(EmulatorState::RunUntilAddress(addr)),
                );
            }
        }
    };

    vscroll_fill(
        "controls:body",
        Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child(vec![
            wide_button(
                "Continue",
                is_paused,
                action(WindowAction::SetEmulatorState(EmulatorState::Running)),
            ),
            wide_button(
                "Pause",
                is_running,
                action(WindowAction::SetEmulatorState(EmulatorState::Paused)),
            ),
            wide_button(
                "Step CPU",
                is_paused,
                action(WindowAction::SetEmulatorState(EmulatorState::Step)),
            ),
            wide_button(
                "Run Until VSync",
                true,
                action(WindowAction::SetEmulatorState(EmulatorState::RunUntilVsync)),
            ),
            wide_button(
                "Run Until DSP",
                is_paused,
                action(WindowAction::SetEmulatorState(EmulatorState::RunUntilDsp)),
            ),
            separator(),
            Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
                text_input(run_until_addr_input, 90.0),
                super::button("Run", true, run_until),
            )),
            separator(),
            wide_button("Open Cover", true, action(WindowAction::SetDvdCover(Some(true)))),
            wide_button("Close Cover", true, action(WindowAction::SetDvdCover(Some(false)))),
            separator(),
            if tracing {
                wide_button("Stop CPU Trace", true, action(WindowAction::StopCpuTrace))
            } else {
                wide_button("Start CPU Trace", true, action(WindowAction::StartCpuTrace))
            },
            if dsp_tracing {
                wide_button("Stop DSP Trace", true, action(WindowAction::StopDspTrace))
            } else {
                wide_button("Start DSP Trace", true, action(WindowAction::StartDspTrace))
            },
            Text("F5 save state  F7 load state".to_owned())
                .size(Sp(10.0))
                .color(super::DIM),
        ]),
    )
}
