use repose_core::{AlignItems, Modifier, PaddingValues, UnitExt, View};
use repose_ui::{Box, Column, Row, Text, TextStyle, ViewExt};

use crate::launcher::{Action, Actions, Launcher, Menu, MenuRow};
use crate::theme::Palette;

pub fn menubar(palette: &Palette, launcher: &Launcher, actions: &Actions) -> View {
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

    let bar = Row(Modifier::new().gap(4.dp()).align_items(AlignItems::CENTER)).child(vec![
        item("File", Menu::File),
        item("Settings", Menu::Settings),
        item("Help", Menu::Help),
    ]);

    let bar = Box(Modifier::new()
        .fill_max_width()
        .height(30.dp())
        .padding_values(PaddingValues {
            left: 6.dp(),
            right: 6.dp(),
            top: 0.dp(),
            bottom: 0.dp(),
        })
        .background(palette.bg_2))
    .child(bar);

    Column(Modifier::new().fill_max_width()).child(match launcher.open_menu {
        Some(menu) => vec![bar, menu_panel(palette, menu, &launcher.menu_rows(menu), actions)],
        None => vec![bar],
    })
}

fn menu_panel(palette: &Palette, menu: Menu, rows: &[MenuRow], actions: &Actions) -> View {
    let rows = rows
        .iter()
        .map(|row| match row {
            MenuRow::Entry { label, checked, action } => {
                let mark = match checked {
                    Some(true) => "✓",
                    _ => " ",
                };
                let actions = actions.clone();
                let action = action.clone();
                Box(Modifier::new()
                    .fill_max_width()
                    .padding_values(PaddingValues {
                        left: 10.dp(),
                        right: 14.dp(),
                        top: 6.dp(),
                        bottom: 6.dp(),
                    })
                    .on_pointer_up(move |_| {
                        let mut queue = actions.borrow_mut();
                        queue.push(Action::ToggleMenu(menu));
                        queue.push(action.clone());
                    }))
                .child(Row(Modifier::new().gap(4.dp()).align_items(AlignItems::CENTER)).child(
                    vec![
                        Text(mark.to_owned()).size(13.sp()).color(palette.accent),
                        Text((*label).to_owned())
                            .size(13.sp())
                            .color(palette.text)
                            .single_line()
                            .overflow_ellipsize(),
                    ],
                ))
            }
            MenuRow::Separator => Box(Modifier::new()
                .fill_max_width()
                .height(1.dp())
                .background(palette.border)),
            MenuRow::Header(label) => Box(Modifier::new().padding_values(PaddingValues {
                left: 14.dp(),
                right: 14.dp(),
                top: 6.dp(),
                bottom: 2.dp(),
            }))
            .child(Text((*label).to_owned()).size(10.sp()).color(palette.text_mute)),
        })
        .collect::<Vec<_>>();

    Box(Modifier::new()
        .width(240.dp())
        .padding(4.dp())
        .background(palette.surface)
        .border(1.dp(), palette.border_2, 8.dp()))
    .child(Column(Modifier::new().gap(1.dp())).child(rows))
}
