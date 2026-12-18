use repose_core::{AlignItems, Modifier, PaddingValues, UnitExt, View};
use repose_ui::{Box, Row, Text, TextStyle, ViewExt};

use crate::game::CpuMode;
use crate::launcher::UpdateState;
use crate::theme::Palette;

pub fn statusbar(palette: &Palette, cpu: CpuMode, count: usize, scanning: bool, update: &UpdateState) -> View {
    let led_color = match cpu {
        CpuMode::Jit => palette.accent,
        CpuMode::Interpreter => palette.text_mute,
    };

    let led = Box(Modifier::new()
        .size(6.dp(), 6.dp())
        .background(led_color)
        .clip_rounded(3.dp()));

    let left = Row(Modifier::new().gap(8.dp()).align_items(AlignItems::CENTER)).child(vec![
        led,
        Text(cpu.label().to_owned())
            .size(11.sp())
            .color(palette.text_dim)
            .single_line()
            .overflow_ellipsize(),
    ]);

    let count_label = if count == 1 {
        "1 game".to_owned()
    } else {
        format!("{count} games")
    };
    let count_text = if scanning {
        format!("Scanning...  ·  {count_label}")
    } else {
        count_label
    };
    let count_color = if scanning { palette.accent } else { palette.text_dim };
    let right = Text(count_text)
        .size(11.sp())
        .color(count_color)
        .single_line()
        .overflow_ellipsize();

    let content = Row(Modifier::new().fill_max_width().align_items(AlignItems::CENTER)).child(vec![
        left,
        Box(Modifier::new().fill_max_width()),
        self::update_center(palette, update),
        Box(Modifier::new().fill_max_width()),
        right,
    ]);

    Box(Modifier::new()
        .fill_max_width()
        .height(28.dp())
        .padding_values(PaddingValues {
            left: 12.dp(),
            right: 12.dp(),
            top: 0.dp(),
            bottom: 0.dp(),
        })
        .background(palette.bg_2)
        .border(1.dp(), palette.border, 0.dp()))
    .child(content)
}

fn update_center(palette: &Palette, update: &UpdateState) -> View {
    let muted = |label: &str| Text(label.to_owned()).size(11.sp()).color(palette.text_mute);

    match update {
        UpdateState::Idle => Box(Modifier::new()),
        UpdateState::Checking => muted("Checking for updates..."),
        UpdateState::UpToDate => muted("Up to date"),
        UpdateState::Unpublished => muted("Development build"),
        UpdateState::Failed => muted("Update check failed"),
        UpdateState::Available(_) => Text("Update available".to_owned()).size(11.sp()).color(palette.accent),
    }
}
