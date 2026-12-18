use std::rc::Rc;

use repose_core::{AlignItems, Modifier, PaddingValues, UnitExt, View};
use repose_material::material3::{
    ButtonConfig, DropdownMenu, DropdownMenuConfig, DropdownMenuEntry, DropdownMenuItem, MenuState, TextButton,
};
use repose_ui::{Box, Row, Text, ViewExt};

use crate::launcher::{Actions, Launcher, Menu, MenuRow};
use crate::theme::Palette;

pub fn menubar(palette: &Palette, launcher: &Launcher, actions: &Actions) -> View {
    let bar = Row(Modifier::new().gap(4.dp()).align_items(AlignItems::CENTER)).child(vec![
        menu_button(palette, launcher, actions, "File", Menu::File),
        menu_button(palette, launcher, actions, "Settings", Menu::Settings),
        menu_button(palette, launcher, actions, "Help", Menu::Help),
    ]);

    Box(Modifier::new()
        .fill_max_width()
        .height(30.dp())
        .padding_values(PaddingValues {
            left: 6.dp(),
            right: 6.dp(),
            top: 0.dp(),
            bottom: 0.dp(),
        })
        .background(palette.bg_2))
    .child(bar)
}

fn menu_button(palette: &Palette, launcher: &Launcher, actions: &Actions, label: &'static str, menu: Menu) -> View {
    let state: Rc<MenuState> = repose_core::remember_with_key(format!("menubar_{label}"), MenuState::new);

    let entries = launcher
        .menu_rows(menu)
        .into_iter()
        .map(|row| match row {
            MenuRow::Entry { label, checked, action } => {
                let state = state.clone();
                let actions = actions.clone();
                let action = action.clone();
                DropdownMenuEntry::Item(
                    DropdownMenuItem::new(label, move || {
                        state.dismiss();
                        actions.borrow_mut().push(action.clone());
                    })
                    .selected(checked == Some(true)),
                )
            }
            MenuRow::Separator => DropdownMenuEntry::Divider,
            MenuRow::Header(text) => DropdownMenuEntry::Item(DropdownMenuItem::new(text, || {}).disabled()),
        })
        .collect();

    let trigger_state = state.clone();
    DropdownMenu(
        state,
        Modifier::new(),
        TextButton(
            Modifier::new(),
            move || trigger_state.open(),
            ButtonConfig {
                content_color: Some(palette.text_dim),
                ..ButtonConfig::default()
            },
            move || Text(label.to_owned()),
        ),
        entries,
        DropdownMenuConfig {
            container_color: palette.surface,
            item_text_color: palette.text,
            divider_color: palette.border,
            ..DropdownMenuConfig::default()
        },
    )
}
