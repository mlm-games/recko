use repose_core::{AlignItems, Color, JustifyContent, Modifier, PaddingValues, RenderContext, UnitExt, View};
use repose_ui::{Box, Column, Row, Text, TextStyle, ViewExt};

use crate::game::Game;
use crate::launcher::Actions;
use crate::theme::Palette;
use crate::widgets::{badge, cover};

const REGION_COL_WIDTH: f32 = 80.0;
const PLATFORM_COL_WIDTH: f32 = 48.0;
const FORMAT_COL_WIDTH: f32 = 40.0;

pub fn game_row(
    palette: &Palette,
    index: usize,
    game: &Game,
    selected: bool,
    ctx: &RenderContext,
    actions: &Actions,
) -> View {
    let disc_marker = if game.disc_id > 0 {
        format!("  ·  disc {}", game.disc_id + 1)
    } else {
        String::new()
    };
    let meta = format!(
        "{} / {}{}  ·  {}",
        game.game_id, game.maker_code, disc_marker, game.file_name
    );

    let info = Column(Modifier::new().gap(3.dp())).child(vec![
        Text(game.title.clone())
            .size(16.sp())
            .color(palette.text)
            .single_line()
            .overflow_ellipsize(),
        Text(meta)
            .size(11.sp())
            .color(palette.text_mute)
            .single_line()
            .overflow_ellipsize(),
    ]);

    let centered =
        |width: f32, child: View| Box(Modifier::new().width(width.dp()).align_items(AlignItems::CENTER)).child(child);

    let body = Row(Modifier::new().gap(16.dp()).align_items(AlignItems::CENTER)).child(vec![
        cover::cover(palette, game, ctx),
        Box(Modifier::new().weight(1.0)).child(info),
        centered(REGION_COL_WIDTH, badge::region_badge(palette, game.region)),
        centered(PLATFORM_COL_WIDTH, badge::platform_badge(palette, game.platform)),
        centered(FORMAT_COL_WIDTH, badge::format_badge(palette, game.format)),
    ]);

    let clicked = actions.clone();
    Box(Modifier::new()
        .fill_max_width()
        .background(if selected { palette.surface } else { Color(0, 0, 0, 0) })
        .padding_values(PaddingValues {
            left: 12.dp(),
            right: 12.dp(),
            top: 10.dp(),
            bottom: 10.dp(),
        })
        .on_pointer_up(move |_| {
            clicked.borrow_mut().push(crate::launcher::Action::GameClicked(index));
        }))
    .child(body)
}

pub fn empty_state(palette: &Palette, msg: &str, hint: &str) -> View {
    Box(Modifier::new()
        .fill_max_size()
        .align_items(AlignItems::CENTER)
        .justify_content(JustifyContent::CENTER)
        .padding(48.dp()))
    .child(
        Column(Modifier::new().gap(8.dp()).align_items(AlignItems::CENTER)).child(vec![
            Text(msg.to_owned()).size(20.sp()).color(palette.text_dim),
            Text(hint.to_owned()).size(12.sp()).color(palette.text_mute),
        ]),
    )
}
