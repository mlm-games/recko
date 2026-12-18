use repose_core::CursorGrabMode;
use repose_core::runtime::Scheduler;

/// Pointer capture for the emulator window.
///
/// Repose owns the window, so capture is declared per frame through the
/// scheduler (`cursor_grab`/`cursor_override`) instead of grabbing the pointer
/// on the platform window ourselves: `Locked` hides the pointer and reports
/// relative motion, and the runner releases it the frame the app stops asking.
#[derive(Default)]
pub struct MouseCapture {
    active: bool,
}

impl MouseCapture {
    pub const RECLIP_ON_MOVE: bool = cfg!(target_os = "windows");

    /// Ask for the pointer this frame when `capture` is set. Call it every
    /// captured frame: the scheduler's request is cleared after each one.
    pub fn set(&mut self, sched: &mut Scheduler, capture: bool) {
        if capture {
            sched.cursor_grab = CursorGrabMode::Locked;
            sched.cursor_override = Some(repose_core::CursorIcon::Hidden);
        }
        self.active = capture;
    }

    /// Whether the last [`MouseCapture::set`] asked for capture.
    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn poll(&mut self) {}
}
