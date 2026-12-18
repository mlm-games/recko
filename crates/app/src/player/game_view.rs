use std::collections::HashSet;

use repose_core::input::{PhysicalKey, PointerButton};
use repose_core::runtime::Scheduler;

use crate::keybinds::Hotkey;
use crate::player::state::PlayerState;

/// Edge-detected keyboard and mouse input for the emulator, read from
/// Repose's per-frame scheduler state instead of iced subscription events.
#[derive(Default)]
pub struct GameInput {
    held: HashSet<PhysicalKey>,
    primary: bool,
    secondary: bool,
}

impl GameInput {
    /// Feed this frame's held keys and pointer buttons to the player. Hotkeys
    /// are handed to `on_hotkey`; everything else drives the emulated pad.
    pub fn sync(&mut self, state: &PlayerState, sched: &Scheduler, mut on_hotkey: impl FnMut(Hotkey)) {
        for &key in sched.held_keys.difference(&self.held) {
            match state.hotkey(key) {
                Some(hotkey) => on_hotkey(hotkey),
                None => state.handle_keyboard(key, true),
            }
        }
        for &key in self.held.difference(&sched.held_keys) {
            state.handle_keyboard(key, false);
        }
        self.held.clone_from(&sched.held_keys);

        if sched.mouse_primary != self.primary {
            self.primary = sched.mouse_primary;
            state.handle_mouse_button(PointerButton::Primary, self.primary);
        }
        if sched.mouse_secondary != self.secondary {
            self.secondary = sched.mouse_secondary;
            state.handle_mouse_button(PointerButton::Secondary, self.secondary);
        }
    }
}
