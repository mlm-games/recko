use std::cell::RefCell;
use std::rc::Rc;

use recko::flipper::gx::recorder::{FifoRecorder, RecorderState};
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Column, Row, Text, TextFieldState, TextStyle, ViewExt};

use super::{ActionQueue, WindowAction, caption, mono, push_action, separator, text_input, wide_button};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FifoRecorderAction {
    Start,
    Stop,
    Cancel,
}

fn human_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn fifo_window(
    recorder: Option<&FifoRecorder>,
    path_input: &Rc<RefCell<TextFieldState>>,
    last_result: &str,
    actions: &ActionQueue,
) -> View {
    let body = match recorder {
        None => {
            let can_record = !path_input.borrow().text.trim().is_empty();
            let record_actions = actions.clone();

            Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
                Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER))
                    .child((Text("Output:".to_owned()).size(Sp(12.0)), text_input(path_input, 160.0))),
                wide_button("Record", can_record, move || {
                    push_action(&record_actions, WindowAction::FifoRecorder(FifoRecorderAction::Start))
                }),
                caption("Starts at the next presented frame"),
            ))
        }
        Some(rec) => {
            let state_label = match rec.state() {
                RecorderState::Waiting => "waiting for a frame",
                RecorderState::Recording => "recording",
                RecorderState::Done => "finishing",
            };
            let stop_actions = actions.clone();
            let cancel_actions = actions.clone();

            Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
                Text(state_label.to_owned()).size(Sp(12.0)).color(super::OK_GREEN),
                mono(format!("frames: {}", rec.frames_recorded())),
                mono(format!("stream: {}", human_bytes(rec.fifo_bytes()))),
                mono(format!("memory: {}", human_bytes(rec.update_bytes()))),
                separator(),
                wide_button("Stop & Save", true, move || {
                    push_action(&stop_actions, WindowAction::FifoRecorder(FifoRecorderAction::Stop))
                }),
                wide_button("Cancel", true, move || {
                    push_action(&cancel_actions, WindowAction::FifoRecorder(FifoRecorderAction::Cancel))
                }),
            ))
        }
    };

    Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
        body,
        if last_result.is_empty() {
            super::empty()
        } else {
            Column(Modifier::new().gap(Dp(4.0))).child((separator(), caption(last_result.to_owned())))
        },
    ))
}
