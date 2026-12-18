use repose_core::{AlignItems, Modifier, PaddingValues, UnitExt, View};
use repose_ui::{Box, Row, Text, TextStyle, ViewExt};

use crate::launcher::{Action, Actions, Menu};
use crate::theme::Palette;

pub fn menubar(palette: &Palette, actions: &Actions) -> View {
    let item = |label: &str, menu: Menu| {
        let actions = actions.clone();
        Box(Modifier::new()
            .padding_values(PaddingValues {
                left: 10.dp(),
                right: 10.dp(),
                top: 4.dp(),
                bottom: 4.dp(),
            })
            .on_pointer_up(move |_| actions.borrow_mut().push(Action::ToggleMenu(menu))))
        .child(Text(label.to_owned()).size(12.sp()).color(palette.text_dim))
    };

    Row(Modifier::new().gap(4.dp()).align_items(AlignItems::CENTER)).child(vec![
        item("File", Menu::File),
        item("Settings", Menu::Settings),
        item("Help", Menu::Help),
    ])
}
