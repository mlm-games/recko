use repose_core::{AlignItems, Color, Modifier, PaddingValues, UnitExt, View};
use repose_ui::{Box, Row, Text, TextStyle, ViewExt};

use crate::game::{Format, Platform, Region};
use crate::theme::Palette;

pub fn region_badge(palette: &Palette, region: Region) -> View {
    let color = palette.accent;
    Row(Modifier::new().gap(6.dp()).align_items(AlignItems::CENTER)).child(vec![
        self::dot_marker(color),
        Text(region.short().to_owned()).size(11.sp()).color(color),
    ])
}

pub fn platform_badge(palette: &Palette, platform: Platform) -> View {
    let (text_color, bg_color) = match platform {
        Platform::Gcn => {
            let tinted = Color(palette.purple.0, palette.purple.1, palette.purple.2, 51);
            (palette.purple, tinted)
        }
        Platform::Wii => (Color(26, 26, 31, 255), Color(255, 255, 255, 255)),
    };
    self::pill(platform.short(), text_color, bg_color)
}

pub fn format_badge(palette: &Palette, format: Format) -> View {
    Text(format.short().to_owned()).size(11.sp()).color(palette.text_mute)
}

fn pill(label: &str, text_color: Color, bg_color: Color) -> View {
    Box(Modifier::new()
        .padding_values(PaddingValues {
            left: 7.dp(),
            right: 7.dp(),
            top: 2.dp(),
            bottom: 2.dp(),
        })
        .background(bg_color)
        .clip_rounded(4.dp()))
    .child(Text(label.to_owned()).size(10.sp()).color(text_color))
}

fn dot_marker(color: Color) -> View {
    Box(Modifier::new()
        .size(6.dp(), 6.dp())
        .background(color)
        .clip_rounded(3.dp()))
}
