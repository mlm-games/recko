use repose_core::{AlignItems, ImageFit, JustifyContent, Modifier, RenderContext, UnitExt, View};
use repose_ui::{Box, Image, ImageExt, Text, TextStyle, ViewExt};

use crate::game::Game;
use crate::theme::Palette;

const COVER_WIDTH: f32 = 96.0;
const COVER_HEIGHT: f32 = 32.0;

pub fn cover(palette: &Palette, game: &Game, ctx: &RenderContext) -> View {
    if let Some(handle) = game.banner_handle(ctx) {
        return Image(
            Modifier::new().width(COVER_WIDTH.dp()).height(COVER_HEIGHT.dp()),
            handle,
        )
        .image_fit(ImageFit::Contain);
    }

    let letter = game
        .title
        .chars()
        .find(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .unwrap_or('?')
        .to_string();

    Box(Modifier::new()
        .width(COVER_WIDTH.dp())
        .height(COVER_HEIGHT.dp())
        .background(palette.surface)
        .border(1.dp(), palette.border, 6.dp())
        .align_items(AlignItems::CENTER)
        .justify_content(JustifyContent::CENTER))
    .child(Text(letter).size(18.sp()).color(palette.text_dim))
}
