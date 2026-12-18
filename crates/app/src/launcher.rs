use std::cell::RefCell;
use std::rc::Rc;

use crate::game::{CpuMode, Game};
use crate::theme::{Mode, Palette};

/// UI actions the Repose views queue while building; the root drains them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    GameClicked(usize),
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
}

impl Launcher {
    pub fn palette(&self) -> Palette {
        Palette::for_mode(self.theme)
    }

    /// Games matching the current search, in library order.
    pub fn filtered(&self) -> Vec<&Game> {
        let query = self.query.to_lowercase();
        self.games.iter().filter(|game| game.matches_lc(&query)).collect()
    }
}
