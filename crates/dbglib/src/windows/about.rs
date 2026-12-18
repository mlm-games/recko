use repose_core::locals::theme;
use repose_core::{AlignItems, Dp, JustifyContent, Modifier, Sp, View};
use repose_ui::{Column, Text, TextStyle, ViewExt};

use super::vscroll_fill;

const REPO_URL: &str = "https://github.com/ioncodes/recko";

fn line(text: &str) -> View {
    Text(text.to_owned()).size(Sp(13.0))
}

pub fn about_window() -> View {
    let th = theme();

    vscroll_fill(
        "about:body",
        Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child(vec![
            Column(
                Modifier::new()
                    .fill_max_width()
                    .gap(Dp(4.0))
                    .align_items(AlignItems::CENTER)
                    .justify_content(JustifyContent::CENTER),
            )
            .child((
                Text("Recko".to_owned()).size(Sp(20.0)).color(th.on_surface),
                line("GameCube / Wii emulator"),
                Text(REPO_URL.to_owned()).size(Sp(12.0)).color(th.primary).url(REPO_URL),
            )),
            super::separator(),
            Text("Author".to_owned()).size(Sp(13.0)).color(th.on_surface),
            line("Layle"),
            Text("Acknowledgements".to_owned()).size(Sp(13.0)).color(th.on_surface),
            line("zayd"),
            line("vxpm"),
            line("hazelwiss"),
            line("Dolphin team"),
        ]),
    )
}
