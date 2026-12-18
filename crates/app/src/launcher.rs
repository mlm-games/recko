use std::cell::RefCell;
use std::rc::Rc;

use repose_core::{Modifier, RenderContext, UnitExt, View};
use repose_ui::{Box, Column, Scroll, TextFieldState, ViewExt};

use crate::game::{CpuMode, Game};
use crate::theme::{Mode, Palette};
use crate::widgets::{game_row, menubar, search_bar, statusbar};

/// Top-level menus the menubar can open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Menu {
    File,
    Settings,
    Help,
}

/// UI actions the Repose views queue while building; the root drains them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    GameClicked(usize),
    ToggleMenu(Menu),
}

pub type Actions = Rc<RefCell<Vec<Action>>>;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum UpdateState {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available(String),
    Unpublished,
    Failed,
}

/// Launcher state the Repose view reads each frame.
#[derive(Default)]
pub struct Launcher {
    pub games: Vec<Game>,
    pub query: String,
    pub selected: usize,
    pub scanning: bool,
    pub cpu: CpuMode,
    pub update: UpdateState,
    pub theme: Mode,
    pub search: Rc<RefCell<TextFieldState>>,
    pub open_menu: Option<Menu>,
}

impl Launcher {
    pub fn palette(&self) -> Palette {
        Palette::for_mode(self.theme)
    }

    /// Games matching the current search, with their library indices.
    pub fn filtered(&self) -> Vec<(usize, &Game)> {
        let query = self.query.to_lowercase();
        self.games
            .iter()
            .enumerate()
            .filter(|(_, game)| game.matches_lc(&query))
            .collect()
    }

    /// Open `menu`, or close it when it is already open.
    pub fn toggle_menu(&mut self, menu: Menu) {
        self.open_menu = if self.open_menu == Some(menu) { None } else { Some(menu) };
    }

    /// The text field owns the query; mirror it before filtering.
    pub fn sync_query(&mut self) {
        self.query = self.search.borrow().text.clone();
    }

    /// The whole launcher as one Repose view tree.
    pub fn view(&self, ctx: &RenderContext, actions: &Actions) -> View {
        let palette = self.palette();
        let games = self.filtered();

        let list = Column(Modifier::new().gap(2.dp()).fill_max_width()).child(
            games
                .iter()
                .map(|(index, game)| game_row::game_row(&palette, *index, game, ctx, actions))
                .collect::<Vec<_>>(),
        );

        let body = if games.is_empty() {
            game_row::empty_state(&palette, "No games found", "Add a game folder from the menu")
        } else {
            Scroll(Modifier::new().fill_max_size()).child(list)
        };

        Column(Modifier::new().fill_max_size().background(palette.bg)).child(vec![
            search_bar::search_bar(&palette, &self.search),
            Box(Modifier::new().weight(1.0)).child(body),
            statusbar::statusbar(&palette, self.cpu, self.games.len(), self.scanning, &self.update),
        ])
    }
}
