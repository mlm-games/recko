use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use dbglib::Debugger;
use dbglib::windows::WindowAction;
use dbglib::windows::WindowKind;
use dbglib::windows::fifo::FifoRecorderAction;
use dbglib::windows::gx::{Freecam, TexturePreviewCache};
use image::symbols::SymbolTable;
use recko::system::{System, SystemId};
use repose_ui::TextFieldState;
use repose_ui::windowing::WindowManagerState;

const CPU_TRACE_FILENAME: &str = "cpu_trace.log";
const DSP_TRACE_FILENAME: &str = "dsp_trace.log";
const DEFAULT_LUA_SCRIPT: &str = include_str!("../../../scripts/ipl_state_dump.lua");

pub struct DebuggerUi {
    pub debugger: Debugger,
    pub symbols: Option<SymbolTable>,
    pub open: HashMap<WindowKind, bool>,
    pub windows: Rc<RefCell<WindowManagerState>>,
    pub memory_base: u32,
    pub memory_addr_input: Rc<RefCell<TextFieldState>>,
    pub run_until_addr_input: Rc<RefCell<TextFieldState>>,
    pub breakpoint_addr_input: Rc<RefCell<TextFieldState>>,
    pub dvd_cover_open: Option<bool>,
    pub lua_source: Rc<RefCell<TextFieldState>>,
    pub lua_log: Vec<String>,
    pub lua_load_pending: bool,
    pub gx_invalidate_requested: bool,
    pub gx_dump_requested: bool,
    pub gx_preview: TexturePreviewCache,
    pub fifo_path_input: Rc<RefCell<TextFieldState>>,
    pub fifo_last_result: String,
    pub fifo_action: Option<FifoRecorderAction>,
    pub freecam: Freecam,
    pub savestate_path: PathBuf,
    pub save_state_requested: bool,
    pub load_state_requested: bool,
    pub savestate_last_result: String,
    pub input_notice: Option<(Instant, &'static str)>,
}

fn text_field(text: &str) -> Rc<RefCell<TextFieldState>> {
    let mut state = TextFieldState::new();
    state.text = text.to_owned();
    state.selection = text.len()..text.len();
    Rc::new(RefCell::new(state))
}

impl Default for DebuggerUi {
    fn default() -> Self {
        let mut open = HashMap::new();
        open.insert(WindowKind::Cpu, true);
        open.insert(WindowKind::Controls, true);
        open.insert(WindowKind::About, true);

        DebuggerUi {
            debugger: Debugger::new(),
            symbols: None,
            open,
            windows: Rc::new(RefCell::new(WindowManagerState::new())),
            memory_base: 0x8000_0000,
            memory_addr_input: text_field("80000000"),
            run_until_addr_input: text_field(""),
            breakpoint_addr_input: text_field(""),
            dvd_cover_open: None,
            lua_source: text_field(DEFAULT_LUA_SCRIPT),
            lua_log: Vec::new(),
            lua_load_pending: false,
            gx_invalidate_requested: false,
            gx_dump_requested: false,
            gx_preview: TexturePreviewCache::default(),
            fifo_path_input: text_field("fifo_dump.dff"),
            fifo_last_result: String::new(),
            fifo_action: None,
            freecam: Freecam::default(),
            savestate_path: recko::savestate::state_path(None),
            save_state_requested: false,
            load_state_requested: false,
            savestate_last_result: String::new(),
            input_notice: None,
        }
    }
}

impl DebuggerUi {
    pub fn is_open(&self, kind: WindowKind) -> bool {
        self.open.get(&kind).copied().unwrap_or(false)
    }

    pub fn set_open(&mut self, kind: WindowKind, open: bool) {
        self.open.insert(kind, open);
    }

    pub fn toggle(&mut self, kind: WindowKind) {
        let open = !self.is_open(kind);
        self.set_open(kind, open);
    }

    pub fn start_trace(&mut self) {
        let file = File::create(CPU_TRACE_FILENAME).expect("failed to create CPU trace file");
        self.debugger.start_trace(Box::new(BufWriter::new(file)));
    }

    pub fn stop_trace(&mut self) {
        self.debugger.stop_trace();
    }

    pub fn start_dsp_trace(&mut self) {
        let file = File::create(DSP_TRACE_FILENAME).expect("failed to create DSP trace file");
        self.debugger.start_dsp_trace(Box::new(BufWriter::new(file)));
    }

    pub fn stop_dsp_trace(&mut self) {
        self.debugger.stop_dsp_trace();
    }

    pub fn apply<const SYSTEM: SystemId>(&mut self, action: WindowAction, emulator: &mut System<SYSTEM>) {
        match action {
            WindowAction::Close(kind) => self.set_open(kind, false),
            WindowAction::Toggle(kind) => self.toggle(kind),
            WindowAction::SetEmulatorState(state) => self.debugger.set_state(state),
            WindowAction::SetDvdCover(open) => self.dvd_cover_open = open,
            WindowAction::StartCpuTrace => self.start_trace(),
            WindowAction::StopCpuTrace => self.stop_trace(),
            WindowAction::StartDspTrace => self.start_dsp_trace(),
            WindowAction::StopDspTrace => self.stop_dsp_trace(),
            WindowAction::DumpDsp => dump_dsp(emulator),
            WindowAction::AddBreakpoint(addr) => {
                self.debugger.add_breakpoint(addr);
                let mut input = self.breakpoint_addr_input.borrow_mut();
                input.text.clear();
                input.selection = 0..0;
            }
            WindowAction::ToggleBreakpoint(index) => self.debugger.toggle_breakpoint(index),
            WindowAction::RemoveBreakpoint(index) => self.debugger.remove_breakpoint(index),
            WindowAction::SetMemoryBase(base) => {
                self.memory_base = base;
                let mut input = self.memory_addr_input.borrow_mut();
                input.text = format!("{:08X}", base);
                input.selection = input.text.len()..input.text.len();
            }
            WindowAction::InvalidateGxCaches => self.gx_invalidate_requested = true,
            WindowAction::DumpGxTextures => self.gx_dump_requested = true,
            WindowAction::SetFreecamEnabled(enabled) => self.freecam.enabled = enabled,
            WindowAction::SetFreecamSpeed(speed) => self.freecam.speed = speed,
            WindowAction::ResetFreecam => self.freecam.reset(),
            WindowAction::FifoRecorder(action) => self.fifo_action = Some(action),
            WindowAction::LoadLua => self.lua_load_pending = true,
            WindowAction::ClearLuaLog => self.lua_log.clear(),
            WindowAction::SaveState => self.save_state_requested = true,
            WindowAction::LoadState => self.load_state_requested = true,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dump_dsp<const SYSTEM: SystemId>(emulator: &mut System<SYSTEM>) {
    let dsp = &emulator.dsp;
    let mut dump = Vec::new();
    dump.extend_from_slice(&dsp.iram[..]);
    dump.extend_from_slice(&dsp.irom[..]);
    dump.extend_from_slice(&dsp.dram[..]);
    dump.extend_from_slice(&dsp.coef[..]);
    dump.extend_from_slice(&dsp.ifx[..]);
    std::fs::write("dsp_dump.bin", dump).expect("Failed to write DSP dump");
}

#[cfg(target_arch = "wasm32")]
fn dump_dsp<const SYSTEM: SystemId>(_emulator: &mut System<SYSTEM>) {}
