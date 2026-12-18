use std::cell::RefCell;
use std::rc::Rc;

use repose_core::{Modifier, PaddingValues, TextFieldLineLimits, UnitExt, View};
use repose_ui::{BasicTextField, Box, TextFieldConfig, TextFieldState, ViewExt};

use crate::theme::Palette;

pub fn search_bar(palette: &Palette, state: &Rc<RefCell<TextFieldState>>) -> View {
    let input = BasicTextField(
        state.clone(),
        Modifier::new()
            .fill_max_width()
            .padding_values(PaddingValues {
                left: 12.dp(),
                right: 12.dp(),
                top: 8.dp(),
                bottom: 8.dp(),
            })
            .background(palette.surface)
            .border(1.dp(), palette.border, 8.dp()),
        "Search games",
        TextFieldConfig {
            line_limits: TextFieldLineLimits::SingleLine,
            ..TextFieldConfig::default()
        },
    );

    Box(Modifier::new().fill_max_width().padding(10.dp())).child(input)
}
