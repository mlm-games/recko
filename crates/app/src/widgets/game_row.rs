use repose_core::{AlignItems, JustifyContent, Modifier, RenderContext, UnitExt, View};
use repose_material::material3;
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

    let badges = Row(Modifier::new().gap(8.dp()).align_items(AlignItems::CENTER)).child(vec![
        badge::region_badge(palette, game.region),
        badge::platform_badge(palette, game.platform),
        badge::format_badge(palette, game.format),
    ]);

    let clicked = actions.clone();
    material3::SelectableListItem(
        game.title.clone(),
        selected,
        Some(meta),
        None,
        Some(cover::cover(palette, game, ctx)),
        Some(badges),
        Some(std::rc::Rc::new(move || {
            clicked.borrow_mut().push(crate::launcher::Action::GameClicked(index));
        })),
        material3::ListItemConfig::default(),
    )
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
