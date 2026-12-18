use repose_core::{AlignItems, Color, JustifyContent, Modifier, UnitExt, View};
use repose_ui::{Box, ViewExt, ZStack};

use crate::theme::Palette;

pub fn modal(palette: &Palette, width: f32, padding: f32, on_close: impl Fn() + 'static, content: View) -> View {
    let backdrop_color = if palette.is_dark {
        Color(0, 0, 0, 115)
    } else {
        Color(palette.text.0, palette.text.1, palette.text.2, 115)
    };

    let backdrop = Box(Modifier::new()
        .fill_max_size()
        .background(backdrop_color)
        .on_pointer_up(move |_| on_close()));

    let card = Box(Modifier::new()
        .width(width.dp())
        .max_width_frac(0.92)
        .max_height(640.dp())
        .padding(padding.dp())
        .background(palette.bg)
        .border(1.dp(), palette.border_2, 12.dp()))
    .child(content);

    let centered = Box(Modifier::new()
        .fill_max_size()
        .padding(24.dp())
        .align_items(AlignItems::CENTER)
        .justify_content(JustifyContent::CENTER))
    .child(card);

    ZStack(Modifier::new().fill_max_size()).child(vec![backdrop, centered])
}
