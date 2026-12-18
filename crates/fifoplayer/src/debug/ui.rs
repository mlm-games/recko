use super::depth_view::{DepthCell, DepthView};
use super::slice::CmdKind;
use super::{DebugSession, RunState, disasm};
use crate::playback::PlayerSink;
use backend_wgpu::GxRenderer;
use backend_wgpu::sink::InlineSink;
use recko::flipper::gx::constants::{BP_GEN_MODE, BP_PE_ALPHA_COMPARE, BP_PE_CMODE0, BP_PE_ZMODE};
use recko::flipper::gx::regs::{AlphaCompare, BlendMode, GenMode, ZMode};
use recko::system::SystemId;
use repose_core::input::PhysicalKey;
use repose_core::{
    Color, CursorIcon, Dp, ExternalTexturePayload, ImageFit, Modifier, PaddingValues, RenderContext,
    Scheduler, ScrollAxisBinding, ScrollBinding, ScrollState, Sp, TextDecoration, TextFieldLineLimits,
    View, request_frame,
};
use repose_render_wgpu::ExternalTexturePayload as WgpuExternalTexture;
use repose_ui::{
    BasicTextField, Box as UxBox, Column, FlowRow, Image, ImageExt, Row, Text, TextFieldConfig,
    TextFieldState, TextStyle as TextExt, ViewExt,
};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

#[derive(Copy, Clone, PartialEq, Eq)]
enum ViewMode {
    Auto,
    Efb,
    Xfb,
    Depth,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Tab {
    Disasm,
    Registers,
    Hex,
    Breakpoints,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Selection {
    None,
    Cmd(usize),
    Child(usize, usize),
}

#[derive(Clone)]
enum Row {
    Cmd(usize),
    DlChild { parent: usize, child: usize },
    Update(usize),
    FrameEnd,
}

enum UiAction {
    SelectDraw(usize),
    CaptureDepth,
    StepCmd,
    StepDraw,
    StepFrame,
    RunPause,
    RunToSelection,
    Restart,
    RestartFrame,
    JumpTo(usize, usize),
    ToggleDisabled(usize),
    ToggleRowBp(usize),
    ToggleExpand(usize),
    ApplyHex(usize, Vec<u8>),
    Revert(usize),
    Save,
}

const ROW_H: f32 = 18.0;
const MONO: f32 = 12.0;

const TEXT: Color = Color(220, 220, 225, 255);
const WEAK: Color = Color(140, 140, 148, 255);
const DIM: Color = Color(110, 110, 110, 255);
const CURRENT: Color = Color(255, 220, 120, 255);
const DRAW: Color = Color(140, 200, 255, 255);
const WARN: Color = Color(235, 160, 80, 255);
const EDIT: Color = Color(230, 180, 80, 255);
const ERROR: Color = Color(235, 80, 80, 255);
const SELECTED_BG: Color = Color(45, 70, 110, 255);
const PANEL_BG: Color = Color(24, 24, 28, 255);
const BUTTON_BG: Color = Color(58, 58, 66, 255);
const BUTTON_OFF: Color = Color(38, 38, 42, 255);
const BORDER: Color = Color(80, 80, 90, 255);
const ACCENT: Color = Color(64, 110, 170, 255);

struct Boot {
    file: console_formats::gc::dff::DffFile,
    path: PathBuf,
    start: usize,
    end: usize,
}

struct DebugApp<const SYSTEM: SystemId> {
    boot: Option<Boot>,
    debug: Option<DebugSession<SYSTEM>>,
    gx: Option<Arc<Mutex<GxRenderer>>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,

    held: HashSet<PhysicalKey>,
    view_mode: ViewMode,
    inspector_tab: Tab,
    selection: Selection,
    expanded: HashSet<usize>,
    rows: Vec<Row>,
    cmd_flat: Vec<usize>,
    rows_key: (usize, u64, u64),
    expanded_version: u64,
    scroll_to_current: bool,
    hex_for: Option<usize>,
    status_msg: String,
    geometry_subdraw: usize,
    depth_capture_for: Option<(usize, usize)>,
    depth_view: DepthCell,
    collapsed: HashSet<&'static str>,

    efb_image: Option<u64>,
    xfb_image: Option<u64>,
    seen_presents: u64,

    frames_scroll: ScrollState,
    commands_scroll: ScrollState,
    inspector_scroll: ScrollState,
    hex_state: Rc<RefCell<TextFieldState>>,
    bp_state: Rc<RefCell<TextFieldState>>,
    hex_focus: Rc<Cell<bool>>,
    bp_focus: Rc<Cell<bool>>,
}

impl<const SYSTEM: SystemId> DebugApp<SYSTEM> {
    fn new(file: console_formats::gc::dff::DffFile, path: PathBuf, start: usize, end: usize) -> Self {
        Self {
            boot: Some(Boot {
                file,
                path,
                start,
                end,
            }),
            debug: None,
            gx: None,
            device: None,
            queue: None,

            held: HashSet::new(),
            view_mode: ViewMode::Auto,
            inspector_tab: Tab::Disasm,
            selection: Selection::None,
            expanded: HashSet::new(),
            rows: Vec::new(),
            cmd_flat: Vec::new(),
            rows_key: (usize::MAX, 0, 0),
            expanded_version: 0,
            scroll_to_current: false,
            hex_for: None,
            status_msg: String::new(),
            geometry_subdraw: 0,
            depth_capture_for: None,
            depth_view: Rc::new(RefCell::new(DepthView::default())),
            collapsed: HashSet::new(),

            efb_image: None,
            xfb_image: None,
            seen_presents: 0,

            frames_scroll: {
                let scroll = ScrollState::new();
                scroll.set_show_scrollbar(true);
                scroll
            },
            commands_scroll: {
                let scroll = ScrollState::new();
                scroll.set_show_scrollbar(true);
                scroll
            },
            inspector_scroll: {
                let scroll = ScrollState::new();
                scroll.set_show_scrollbar(true);
                scroll
            },
            hex_state: Rc::new(RefCell::new(TextFieldState::new())),
            bp_state: Rc::new(RefCell::new(TextFieldState::new())),
            hex_focus: Rc::new(Cell::new(false)),
            bp_focus: Rc::new(Cell::new(false)),
        }
    }

    fn ensure_session(&mut self) -> bool {
        if self.debug.is_some() {
            return true;
        }

        let Some((device, queue, format)) = repose_render_wgpu::current_device() else {
            return false;
        };

        let Some(boot) = self.boot.take() else {
            return false;
        };

        let (gx, sink) = InlineSink::new(device.clone(), queue.clone(), format);
        let sink = PlayerSink::new(Box::new(sink));
        let session = DebugSession::<SYSTEM>::new(boot.file, boot.path, boot.start, boot.end, sink);

        self.gx = Some(gx);
        self.device = Some(device);
        self.queue = Some(queue);
        self.debug = Some(session);

        true
    }

    fn session(&self) -> &DebugSession<SYSTEM> {
        self.debug.as_ref().unwrap()
    }

    fn session_mut(&mut self) -> &mut DebugSession<SYSTEM> {
        self.debug.as_mut().unwrap()
    }

    fn flush_gx(&self) {
        let (Some(gx), Some(device), Some(queue)) = (&self.gx, &self.device, &self.queue) else {
            return;
        };

        gx.lock().unwrap().debug_flush(device, queue);
    }

    fn update_images(&mut self, rc: &RenderContext) {
        if self.debug.is_none() {
            return;
        }

        let Some(gx) = &self.gx else {
            return;
        };
        let gx = gx.lock().unwrap();

        if self.efb_image.is_none() {
            let handle = rc.alloc_image_handle();
            rc.set_image_external_texture(
                handle,
                ExternalTexturePayload(Arc::new(WgpuExternalTexture {
                    texture: gx.efb_texture().clone(),
                })),
                recko::flipper::gx::constants::EFB_WIDTH,
                recko::flipper::gx::constants::EFB_HEIGHT,
            );
            self.efb_image = Some(handle);
        }

        let presents = self.session().presents;
        if self.seen_presents != presents || self.xfb_image.is_none() {
            self.seen_presents = presents;

            let size = gx.xfb_texture.size();

            let handle = match self.xfb_image {
                Some(handle) => handle,
                None => rc.alloc_image_handle(),
            };
            rc.set_image_external_texture(
                handle,
                ExternalTexturePayload(Arc::new(WgpuExternalTexture {
                    texture: gx.xfb_texture.clone(),
                })),
                size.width,
                size.height,
            );
            self.xfb_image = Some(handle);
        }
    }

    fn rebuild_rows(&mut self) {
        let key = (self.session().frame_idx, self.session().index_version, self.expanded_version);
        if self.rows_key == key {
            return;
        }
        self.rows_key = key;

        let cmds = &self.session().index.commands;
        let updates = &self.session().cur.updates;
        let mut rows = Vec::with_capacity(cmds.len() + updates.len() + 1);
        let mut cmd_flat = vec![0usize; cmds.len() + 1];
        let mut u = 0usize;

        for (i, cmd) in cmds.iter().enumerate() {
            while u < updates.len() && (updates[u].fifo_position as usize) < cmd.end() {
                rows.push(Row::Update(u));
                u += 1;
            }

            cmd_flat[i] = rows.len();
            rows.push(Row::Cmd(i));

            if let CmdKind::CallDl { children, .. } = &cmd.kind
                && self.expanded.contains(&cmd.offset)
            {
                for j in 0..children.len() {
                    rows.push(Row::DlChild { parent: i, child: j });
                }
            }
        }
        while u < updates.len() {
            rows.push(Row::Update(u));
            u += 1;
        }
        cmd_flat[cmds.len()] = rows.len();
        rows.push(Row::FrameEnd);

        self.rows = rows;
        self.cmd_flat = cmd_flat;
    }

    fn selected_command(&self) -> Option<&super::slice::Command> {
        match self.selection {
            Selection::None => None,
            Selection::Cmd(i) => self.session().index.commands.get(i),
            Selection::Child(p, c) => match &self.session().index.commands.get(p)?.kind {
                CmdKind::CallDl { children, .. } => children.get(c),
                _ => None,
            },
        }
    }

    fn select_row(&mut self, row: usize) {
        self.selection = Selection::Cmd(row);
        self.geometry_subdraw = 0;
        self.depth_capture_for = None;
    }

    fn selected_draws(&self) -> Option<&[Arc<super::geometry::Geometry>]> {
        let Selection::Cmd(row) = self.selection else {
            return None;
        };

        let cmd = self.session().index.commands.get(row)?;

        self.session()
            .sink
            .inspection
            .as_ref()?
            .draws
            .get(&cmd.offset)
            .map(Vec::as_slice)
    }

    fn selected_geometry(&self) -> Option<Arc<super::geometry::Geometry>> {
        let draws = self.selected_draws()?;
        let idx = self.geometry_subdraw.min(draws.len().saturating_sub(1));

        draws.get(idx).cloned()
    }

    fn apply_action(&mut self, action: UiAction) {
        let mut stepped = true;
        match action {
            UiAction::CaptureDepth => {
                if let Some(draw) = self.selected_geometry() {
                    self.session_mut().sink.depth_request = Some((draw.location, draw.subdraw));
                    self.session_mut().rerender();
                    self.session_mut().sink.depth_request = None;
                }
            }
            UiAction::SelectDraw(row) => {
                self.select_row(row);

                let eligible = self.session().index.commands.get(row).is_some_and(|cmd| {
                    matches!(cmd.kind, CmdKind::Draw { .. } | CmdKind::CallDl { .. })
                        && !self.session().cur.disabled.contains(&cmd.offset)
                });

                if !eligible {
                    stepped = false;
                } else if self.selected_geometry().is_some() {
                    self.session_mut().pause();
                    stepped = false;
                } else {
                    let frame = self.session().frame_idx;
                    let ahead = !self.session().finished && row + 1 >= self.session().row;

                    self.session_mut().jump_to(frame, row + 1);

                    if ahead {
                        rerender_if_in_frame(self.session_mut(), frame);
                    }
                }
            }
            UiAction::StepCmd => {
                let f0 = self.session().frame_idx;
                self.session_mut().step_command();
                rerender_if_in_frame(self.session_mut(), f0);
            }
            UiAction::StepDraw => {
                let f0 = self.session().frame_idx;
                self.session_mut().step_draw();
                rerender_if_in_frame(self.session_mut(), f0);
            }
            UiAction::StepFrame => self.session_mut().step_frame(),
            UiAction::RunPause => {
                stepped = false;

                if self.session().run_state == RunState::Paused {
                    if self.session().finished {
                        self.session_mut().restart();
                        stepped = true;
                    }

                    self.session_mut().resume(RunState::Running);
                } else {
                    self.session_mut().pause();
                }
            }
            UiAction::RunToSelection => {
                if let Selection::Cmd(i) = self.selection {
                    let frame = self.session().frame_idx;

                    if i >= self.session().row {
                        self.session_mut().resume(RunState::RunTo { frame, row: i });
                        stepped = false;
                    } else {
                        self.session_mut().jump_to(frame, i);
                    }
                }
            }
            UiAction::Restart => self.session_mut().restart(),
            UiAction::RestartFrame => self.session_mut().restart_frame(),
            UiAction::JumpTo(frame, row) => {
                self.session_mut().jump_to(frame, row);

                if self.view_mode == ViewMode::Depth {
                    self.apply_action(UiAction::SelectDraw(row));
                } else {
                    self.select_row(row);
                }
            }
            UiAction::ToggleDisabled(off) => self.session_mut().toggle_disabled(off),
            UiAction::ToggleRowBp(row) => {
                stepped = false;

                let key = (self.session().frame_idx, row);
                if !self.session_mut().breakpoints.rows.remove(&key) {
                    self.session_mut().breakpoints.rows.insert(key);
                }
            }
            UiAction::ToggleExpand(off) => {
                stepped = false;

                if !self.expanded.remove(&off) {
                    self.expanded.insert(off);
                }

                self.expanded_version += 1;
            }
            UiAction::ApplyHex(off, bytes) => {
                self.session_mut().replace_command(off, bytes);

                self.hex_for = None;
                self.status_msg = "edit applied".into();
            }
            UiAction::Revert(off) => {
                self.session_mut().revert_command(off);
                self.hex_for = None;
            }
            UiAction::Save => {
                stepped = false;

                match self.session().save_dff() {
                    Ok(path) => self.status_msg = format!("saved {}", path.display()),
                    Err(err) => self.status_msg = format!("save failed: {err:?}"),
                }
            }
        }

        if stepped {
            self.flush_gx();
            self.scroll_to_current = true;
        }
    }
}

fn rerender_if_in_frame<const SYSTEM: SystemId>(session: &mut DebugSession<SYSTEM>, prev_frame: usize) {
    if !session.finished && session.frame_idx == prev_frame {
        session.rerender();
    }
}

fn parse_hex(text: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = text.chars().filter(|c| !c.is_whitespace()).collect();

    if cleaned.is_empty() {
        return Err("empty".into());
    }
    if cleaned.len() % 2 != 0 {
        return Err("odd number of hex digits".into());
    }
    if !cleaned.is_ascii() {
        return Err("invalid hex".into());
    }

    (0..cleaned.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&cleaned[i..i + 2], 16).map_err(|_| "invalid hex".to_string()))
        .collect()
}

fn mono(text: impl Into<String>) -> View {
    Text(text).size(Sp(MONO)).font_family("monospace")
}

fn mono_colored(text: impl Into<String>, color: Color) -> View {
    mono(text).color(color)
}

fn label(text: impl Into<String>) -> View {
    Text(text).size(Sp(12.0)).color(TEXT)
}

fn weak(text: impl Into<String>) -> View {
    Text(text).size(Sp(12.0)).color(WEAK)
}

fn heading(text: impl Into<String>) -> View {
    Text(text)
        .size(Sp(13.0))
        .color(Color::WHITE)
        .font_weight(repose_core::FontWeight(700))
}

fn separator() -> View {
    UxBox(Modifier::new().height(Dp(1.0)).fill_max_width().background(Color(60, 60, 68, 255)))
}

fn vertical_separator() -> View {
    UxBox(Modifier::new().width(Dp(1.0)).height(Dp(18.0)).background(Color(60, 60, 68, 255)))
}

fn button(label: impl Into<String>, enabled: bool, on_click: impl Fn() + 'static) -> View {
    let mut modifier = Modifier::new()
        .padding_values(PaddingValues {
            left: Dp(6.0),
            right: Dp(6.0),
            top: Dp(3.0),
            bottom: Dp(3.0),
        })
        .background(if enabled { BUTTON_BG } else { BUTTON_OFF })
        .border(Dp(1.0), BORDER, Dp(3.0))
        .clip_rounded(Dp(3.0));

    if enabled {
        modifier = modifier.clickable().cursor(CursorIcon::Pointer).on_click(on_click);
    }

    UxBox(modifier).child(
        Text(label.into())
            .size(Sp(12.0))
            .color(if enabled { Color::WHITE } else { DIM }),
    )
}

fn toggle(label: impl Into<String>, active: bool, on_click: impl Fn() + 'static) -> View {
    UxBox(
        Modifier::new()
            .padding_values(PaddingValues {
                left: Dp(6.0),
                right: Dp(6.0),
                top: Dp(3.0),
                bottom: Dp(3.0),
            })
            .background(if active { ACCENT } else { BUTTON_OFF })
            .border(Dp(1.0), BORDER, Dp(3.0))
            .clip_rounded(Dp(3.0))
            .clickable()
            .cursor(CursorIcon::Pointer)
            .on_click(on_click),
    )
    .child(
        Text(label.into())
            .size(Sp(12.0))
            .color(if active { Color::WHITE } else { WEAK }),
    )
}

fn checkbox_row(label: impl Into<String>, checked: bool, on_change: impl Fn(bool) + 'static) -> View {
    let mark = if checked { "[x]" } else { "[ ]" };

    UxBox(
        Modifier::new()
            .clickable()
            .cursor(CursorIcon::Pointer)
            .on_click(move || on_change(!checked)),
    )
    .child(Text(format!("{mark} {}", label.into())).size(Sp(12.0)).color(TEXT))
}

fn text_field(
    state: &Rc<RefCell<TextFieldState>>,
    focus: &Rc<Cell<bool>>,
    hint: &str,
    multiline: bool,
) -> View {
    let config = TextFieldConfig {
        text_style: repose_core::TextStyle {
            font_family: Some("monospace"),
            font_size: Sp(MONO),
            ..Default::default()
        },
        line_limits: if multiline {
            TextFieldLineLimits::MultiLine {
                min_height_in_lines: 3,
                max_height_in_lines: 12,
            }
        } else {
            TextFieldLineLimits::SingleLine
        },
        focus_tracker: Some(focus.clone()),
        ..Default::default()
    };

    UxBox(
        Modifier::new()
            .fill_max_width()
            .padding(Dp(4.0))
            .background(Color(16, 16, 18, 255))
            .border(Dp(1.0), BORDER, Dp(3.0))
            .clip_rounded(Dp(3.0)),
    )
    .child(BasicTextField(state.clone(), Modifier::new().fill_max_width(), hint, config))
}

fn axis_binding(scroll: &ScrollState) -> ScrollAxisBinding {
    match scroll.to_binding() {
        ScrollBinding::Vertical(binding) => binding,
        _ => unreachable!("vertical scroll state"),
    }
}

fn visible_range(scroll: &ScrollState, row_height: f32, total: usize) -> (usize, usize) {
    let offset = scroll.get().max(0.0);
    let viewport = scroll.viewport_height().max(row_height);

    let first = ((offset / row_height).floor() as usize).min(total);
    let count = (viewport / row_height).ceil() as usize + 2;

    (first, (first + count).min(total))
}

fn spacer(height: f32) -> View {
    UxBox(Modifier::new().height(Dp(height)))
}

fn sorted<T: Copy + Ord>(mut items: Vec<T>) -> Vec<T> {
    items.sort();
    items
}

fn click<const SYSTEM: SystemId>(
    me: &Rc<RefCell<DebugApp<SYSTEM>>>,
    apply: impl Fn(&mut DebugApp<SYSTEM>) + 'static,
) -> impl Fn() + 'static {
    let me = me.clone();

    move || {
        apply(&mut me.borrow_mut());
        request_frame();
    }
}

impl<const SYSTEM: SystemId> DebugApp<SYSTEM> {
    fn toolbar(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let running = self.session().run_state != RunState::Paused;
        let mut items: Vec<View> = Vec::new();

        items.push(button("Restart", true, click(me, |app| app.apply_action(UiAction::Restart))));
        items.push(button("Frame", true, click(me, |app| app.apply_action(UiAction::RestartFrame))));
        items.push(vertical_separator());

        items.push(button(
            if running { "Pause" } else { "Run" },
            true,
            click(me, |app| app.apply_action(UiAction::RunPause)),
        ));
        items.push(button("Step", !running, click(me, |app| app.apply_action(UiAction::StepCmd))));
        items.push(button("Draw", !running, click(me, |app| app.apply_action(UiAction::StepDraw))));
        items.push(button("Frame", !running, click(me, |app| app.apply_action(UiAction::StepFrame))));

        let has_selection = matches!(self.selection, Selection::Cmd(_));
        items.push(button(
            "To selection",
            !running && has_selection,
            click(me, |app| app.apply_action(UiAction::RunToSelection)),
        ));

        items.push(vertical_separator());

        for (mode, name) in [
            (ViewMode::Auto, "Auto"),
            (ViewMode::Efb, "EFB"),
            (ViewMode::Xfb, "XFB"),
            (ViewMode::Depth, "Depth"),
        ] {
            let me = me.clone();
            items.push(toggle(name, self.view_mode == mode, move || {
                let mut app = me.borrow_mut();
                app.view_mode = mode;

                if mode == ViewMode::Depth
                    && let Selection::Cmd(row) = app.selection
                {
                    app.apply_action(UiAction::SelectDraw(row));
                }
                request_frame();
            }));
        }

        items.push(vertical_separator());

        let dirty = self.session().edits.any();
        items.push(button("Save .dff", dirty, click(me, |app| app.apply_action(UiAction::Save))));

        let s = self.session();
        let state = if s.finished {
            "finished"
        } else if running {
            "running"
        } else {
            "paused"
        };
        let status = format!(
            "{state}  frame {}/{}  cmd {}/{}  presents {}",
            s.frame_idx,
            s.frame_count().saturating_sub(1),
            s.row,
            s.index.commands.len(),
            s.presents,
        );

        items.push(Text(status).size(Sp(12.0)).font_family("monospace").color(WEAK));

        if !self.status_msg.is_empty() {
            items.push(Text(self.status_msg.clone()).size(Sp(12.0)).color(WARN));
        }

        FlowRow(
            Modifier::new()
                .fill_max_width()
                .padding(Dp(6.0))
                .gap(Dp(4.0))
                .background(PANEL_BG),
            Default::default(),
        )
        .child(items)
    }

    fn frame_panel(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let total = self.session().frame_count();
        let current = self.session().frame_idx;
        let (start, end) = (self.session().start, self.session().end);

        if self.scroll_to_current {
            let target = (current as f32 * ROW_H - self.frames_scroll.viewport_height() * 0.4).max(0.0);
            self.frames_scroll.set_offset(target);
        }

        let (first, last) = visible_range(&self.frames_scroll, ROW_H, total);
        let entries: Vec<(usize, bool, bool)> = (first..last)
            .map(|f| (f, f == current, self.session().edits.frame(f).is_some()))
            .collect();

        let mut rows: Vec<View> = Vec::new();
        rows.push(heading("Frames"));
        rows.push(separator());

        if first > 0 {
            rows.push(spacer(first as f32 * ROW_H));
        }

        for (f, is_current, edited) in entries {
            let in_range = (start..=end).contains(&f);
            let color = if edited {
                EDIT
            } else if in_range {
                TEXT
            } else {
                DIM
            };

            let background = if is_current { SELECTED_BG } else { Color::TRANSPARENT };
            let mut modifier = Modifier::new().fill_max_width().height(Dp(ROW_H)).background(background);

            if in_range {
                let me = me.clone();
                modifier = modifier.clickable().cursor(CursorIcon::Pointer).on_click(move || {
                    me.borrow_mut().apply_action(UiAction::JumpTo(f, 0));
                    request_frame();
                });
            }

            rows.push(UxBox(modifier).child(mono_colored(format!("{f:5}"), color)));
        }

        if last < total {
            rows.push(spacer((total - last) as f32 * ROW_H));
        }

        Column(Modifier::new().width(Dp(110.0)).fill_max_height().background(PANEL_BG)).child(
            Column(
                Modifier::new()
                    .fill_max_width()
                    .fill_max_height()
                    .vertical_scroll(axis_binding(&self.frames_scroll)),
            )
            .child(rows),
        )
    }

    fn command_panel(&mut self, me: &Rc<RefCell<Self>>) -> View {
        self.rebuild_rows();

        let total = self.rows.len();

        if self.scroll_to_current {
            let flat = self
                .cmd_flat
                .get(self.session().row)
                .copied()
                .unwrap_or(total.saturating_sub(1));
            let target = (flat as f32 * ROW_H - self.commands_scroll.viewport_height() * 0.4).max(0.0);
            self.commands_scroll.set_offset(target);
            self.scroll_to_current = false;
        }

        let (first, last) = visible_range(&self.commands_scroll, ROW_H, total);

        let mut rows: Vec<View> = Vec::new();
        rows.push(heading(format!("Frame {} commands", self.session().frame_idx)));

        if self.session().index.truncated {
            rows.push(Text("! stream ends mid-command").size(Sp(12.0)).color(WARN));
        }
        rows.push(separator());

        if first > 0 {
            rows.push(spacer(first as f32 * ROW_H));
        }

        for i in first..last {
            let row = self.rows[i].clone();
            rows.push(self.command_row(me, &row));
        }

        if last < total {
            rows.push(spacer((total - last) as f32 * ROW_H));
        }

        Column(Modifier::new().width(Dp(480.0)).fill_max_height().background(PANEL_BG)).child(
            Column(
                Modifier::new()
                    .fill_max_width()
                    .fill_max_height()
                    .vertical_scroll(axis_binding(&self.commands_scroll)),
            )
            .child(rows),
        )
    }

    fn command_row(&mut self, me: &Rc<RefCell<Self>>, row: &Row) -> View {
        match row.clone() {
            Row::Update(u) => {
                let update = &self.session().cur.updates[u];
                let applied = u < self.session().applied_updates();

                let text = format!(
                    "       [mem] {:?} @{:08X} ({} bytes)",
                    update.kind,
                    update.address,
                    update.data.len()
                );

                UxBox(Modifier::new().height(Dp(ROW_H)))
                    .child(mono_colored(text, if applied { DIM } else { WEAK }))
            }
            Row::FrameEnd => {
                let current = self.session().at_frame_end();

                UxBox(Modifier::new().height(Dp(ROW_H))).child(mono_colored(
                    "-- frame end (present) --",
                    if current { CURRENT } else { WEAK },
                ))
            }
            Row::DlChild { parent, child } => {
                let CmdKind::CallDl {
                    children, phys_addr, ..
                } = &self.session().index.commands[parent].kind
                else {
                    return UxBox(Modifier::new());
                };

                let cmd = &children[child];
                let selected = self.selection == Selection::Child(parent, child);
                let text = format!(
                    "    {:08X}  {}",
                    (phys_addr & 0x3FFF_FFFF) as usize + cmd.offset,
                    disasm::summary(cmd)
                );

                let me = me.clone();
                UxBox(
                    Modifier::new()
                        .fill_max_width()
                        .min_height(Dp(ROW_H))
                        .background(if selected { SELECTED_BG } else { Color::TRANSPARENT })
                        .clickable()
                        .cursor(CursorIcon::Pointer)
                        .on_click(move || {
                            me.borrow_mut().selection = Selection::Child(parent, child);
                            request_frame();
                        }),
                )
                .child(mono_colored(text, WEAK))
            }
            Row::Cmd(i) => {
                let (off, summary, disabled, current, executed, has_bp, is_edited, is_draw) = {
                    let s = self.session();
                    let cmd = &s.index.commands[i];
                    let off = cmd.offset;

                    let is_edited = s
                        .cur
                        .pristine_offset(off)
                        .map(|orig| {
                            s.edits
                                .frame(s.frame_idx)
                                .is_some_and(|fe| fe.replacements.contains_key(&orig))
                        })
                        .unwrap_or(false);

                    (
                        off,
                        disasm::summary(cmd),
                        s.cur.disabled.contains(&off),
                        i == s.row && !s.finished,
                        i < s.row,
                        s.breakpoints.rows.contains(&(s.frame_idx, i)),
                        is_edited,
                        matches!(cmd.kind, CmdKind::Draw { .. }),
                    )
                };

                let selected = self.selection == Selection::Cmd(i);

                let text_color = if current {
                    CURRENT
                } else if disabled {
                    DIM
                } else if executed {
                    WEAK
                } else if is_draw {
                    DRAW
                } else {
                    TEXT
                };

                let mut text = mono_colored(
                    format!("{off:06X}  {summary}{}", if is_edited { " *" } else { "" }),
                    text_color,
                );

                if disabled {
                    text = text.text_decoration(TextDecoration {
                        strikethrough: true,
                        ..Default::default()
                    });
                }

                let bp_color = if has_bp { ERROR } else { Color(60, 60, 60, 255) };
                let bp = {
                    let me = me.clone();
                    UxBox(
                        Modifier::new()
                            .padding_values(PaddingValues {
                                left: Dp(4.0),
                                right: Dp(4.0),
                                top: Dp(0.0),
                                bottom: Dp(0.0),
                            })
                            .clickable()
                            .cursor(CursorIcon::Pointer)
                            .on_click(move || {
                                me.borrow_mut().apply_action(UiAction::ToggleRowBp(i));
                                request_frame();
                            }),
                    )
                    .child(mono_colored("o", bp_color))
                };

                let enabled = {
                    let me = me.clone();
                    checkbox_row("", !disabled, move |_| {
                        me.borrow_mut().apply_action(UiAction::ToggleDisabled(off));
                        request_frame();
                    })
                };

                let expand = {
                    let has_children = matches!(&self.session().index.commands[i].kind, CmdKind::CallDl { children, .. } if !children.is_empty());

                    if has_children {
                        let expanded = self.expanded.contains(&off);
                        let me = me.clone();
                        button(if expanded { "v" } else { ">" }, true, move || {
                            me.borrow_mut().apply_action(UiAction::ToggleExpand(off));
                            request_frame();
                        })
                    } else {
                        UxBox(Modifier::new().width(Dp(22.0)))
                    }
                };

                let me_select = me.clone();
                let background = if selected { SELECTED_BG } else { Color::TRANSPARENT };

                let mut label_modifier = Modifier::new().flex_grow(1.0).clip_rounded(Dp(0.0));
                label_modifier = label_modifier.clickable().cursor(CursorIcon::Pointer).on_click(move || {
                    let mut app = me_select.borrow_mut();

                    if app.view_mode == ViewMode::Depth {
                        app.apply_action(UiAction::SelectDraw(i));
                    } else {
                        app.selection = Selection::Cmd(i);
                        app.geometry_subdraw = 0;
                    }
                    request_frame();
                });

                UxBox(
                    Modifier::new()
                        .fill_max_width()
                        .min_height(Dp(ROW_H))
                        .background(background),
                )
                .child(
                    Row(Modifier::new().fill_max_width().gap(Dp(2.0)))
                        .child((bp, enabled, expand, UxBox(label_modifier).child(text))),
                )
            }
        }
    }

    fn inspector_panel(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let mut tabs: Vec<View> = Vec::new();

        for (tab, name) in [
            (Tab::Disasm, "Disasm"),
            (Tab::Registers, "Registers"),
            (Tab::Hex, "Hex"),
            (Tab::Breakpoints, "Breakpoints"),
        ] {
            let me = me.clone();
            tabs.push(toggle(name, self.inspector_tab == tab, move || {
                me.borrow_mut().inspector_tab = tab;
                request_frame();
            }));
        }

        let content = match self.inspector_tab {
            Tab::Disasm => self.disasm_tab(),
            Tab::Registers => self.registers_tab(me),
            Tab::Hex => self.hex_tab(me),
            Tab::Breakpoints => self.breakpoints_tab(me),
        };

        Column(Modifier::new().width(Dp(380.0)).fill_max_height().background(PANEL_BG)).child((
            FlowRow(
                Modifier::new().fill_max_width().padding(Dp(4.0)).gap(Dp(4.0)),
                Default::default(),
            )
            .child(tabs),
            separator(),
            Column(
                Modifier::new()
                    .fill_max_width()
                    .flex_grow(1.0)
                    .vertical_scroll(axis_binding(&self.inspector_scroll))
                    .padding(Dp(4.0)),
            )
            .child(content),
        ))
    }

    fn disasm_tab(&self) -> View {
        let Some(cmd) = self.selected_command() else {
            return weak("select a command");
        };

        let mut items = vec![mono(disasm::detail(cmd))];

        if matches!(self.selection, Selection::Child(..)) {
            items.push(separator());
            items.push(weak(
                "display list commands live in RAM and cannot be edited or stepped individually",
            ));
        }

        Column(Modifier::new().fill_max_width()).child(items)
    }

    fn section(&mut self, me: &Rc<RefCell<Self>>, title: &'static str, content: Vec<View>) -> View {
        let open = !self.collapsed.contains(title);
        let mark = if open { "v" } else { ">" };
        let mut children = vec![
            UxBox(
                Modifier::new()
                    .clickable()
                    .cursor(CursorIcon::Pointer)
                    .on_click({
                        let me = me.clone();
                        move || {
                            let mut app = me.borrow_mut();
                            if !app.collapsed.remove(title) {
                                app.collapsed.insert(title);
                            }
                            request_frame();
                        }
                    }),
            )
            .child(heading(format!("{mark} {title}"))),
        ];

        if open {
            children.extend(content);
        }

        Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child(children)
    }

    fn registers_tab(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let (pipeline, textures, cp, bp, xf) = {
            let gx = &self.session().playback.gx;

            let genmode = GenMode::from_raw(gx.bp_regs[BP_GEN_MODE]);
            let z = ZMode::from_raw(gx.bp_regs[BP_PE_ZMODE]);
            let blend = BlendMode::from_raw(gx.bp_regs[BP_PE_CMODE0]);
            let alpha = AlphaCompare::from_raw(gx.bp_regs[BP_PE_ALPHA_COMPARE]);

            let pipeline = vec![mono(format!("{genmode:#?}\n{z:#?}\n{blend:#?}\n{alpha:#?}"))];

            let textures = gx
                .cur_textures
                .iter()
                .enumerate()
                .map(|(i, desc)| match desc {
                    Some(d) => mono(format!(
                        "{i}: {}x{} {:?} @{:08X}",
                        d.width, d.height, d.format, d.ram_addr
                    )),
                    None => mono_colored(format!("{i}: -"), DIM),
                })
                .collect();

            let cp = gx
                .cp_regs
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0)
                .map(|(i, v)| mono(format!("{:18} {v:08X}", disasm::cp_reg_name(i as u8))))
                .collect();

            let bp = gx
                .bp_regs
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0)
                .map(|(i, v)| mono(format!("{:18} {v:06X}", disasm::bp_reg_name(i as u8))))
                .collect();

            let xf = gx
                .xf_mem
                .iter()
                .enumerate()
                .skip(0x1000)
                .filter(|(_, v)| **v != 0)
                .map(|(i, v)| mono(format!("{:18} {v:08X}", disasm::xf_addr_name(i as u16))))
                .collect();

            (pipeline, textures, cp, bp, xf)
        };

        let pipeline = self.section(me, "Pipeline state", pipeline);
        let textures = self.section(me, "Textures", textures);
        let cp = self.section(me, "CP registers", cp);
        let bp = self.section(me, "BP registers", bp);
        let xf = self.section(me, "XF registers", xf);

        Column(Modifier::new().fill_max_width()).child((pipeline, textures, cp, bp, xf))
    }

    fn hex_tab(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let Selection::Cmd(i) = self.selection else {
            return weak("select a top-level command");
        };

        let Some((off, end, len)) = self
            .session()
            .index
            .commands
            .get(i)
            .map(|cmd| (cmd.offset, cmd.end(), cmd.len))
        else {
            return UxBox(Modifier::new());
        };

        let editable = self.session().cur.pristine_offset(off).is_some();

        if self.hex_for != Some(off) {
            self.hex_for = Some(off);
            let text = self.session().cur.fifo[off..end]
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect::<Vec<_>>()
                .join(" ");
            self.hex_state.borrow_mut().text = text;
        }

        let hex_text = self.hex_state.borrow().text.clone();
        let parsed = parse_hex(&hex_text);

        let mut items = Vec::new();
        items.push(mono(format!("command bytes @ {off:06X} ({len} bytes)")));
        items.push(text_field(&self.hex_state, &self.hex_focus, "AA BB CC", true));

        let mut status_row: Vec<View> = Vec::new();
        match &parsed {
            Ok(bytes) => status_row.push(weak(format!("{} bytes", bytes.len()))),
            Err(err) => status_row.push(Text(err.clone()).size(Sp(12.0)).color(ERROR)),
        }

        let apply = {
            let me = me.clone();
            let bytes = parsed.clone().ok();
            button("Apply", editable && bytes.is_some(), move || {
                if let Some(bytes) = bytes.clone() {
                    me.borrow_mut().apply_action(UiAction::ApplyHex(off, bytes));
                    request_frame();
                }
            })
        };

        let revert = {
            let me = me.clone();
            button("Revert", editable, move || {
                me.borrow_mut().apply_action(UiAction::Revert(off));
                request_frame();
            })
        };

        status_row.push(apply);
        status_row.push(revert);
        items.push(Row(Modifier::new().gap(Dp(6.0))).child(status_row));

        if !editable {
            items.push(weak(
                "this command cannot be mapped back to a pristine boundary, editing disabled",
            ));
        }

        items.push(weak(
            "size changes are allowed: later offsets shift and memory update positions are remapped",
        ));

        Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child(items)
    }

    fn breakpoints_tab(&mut self, me: &Rc<RefCell<Self>>) -> View {
        let mut items: Vec<View> = Vec::new();

        items.push(heading("Break on command kind"));

        for (name, flag) in [
            ("draw", BreakFlag::Draw),
            ("display list call", BreakFlag::CallDl),
            ("EFB copy execute", BreakFlag::EfbCopy),
            ("any CP write", BreakFlag::Cp),
            ("any BP write", BreakFlag::Bp),
            ("any XF write", BreakFlag::Xf),
        ] {
            let checked = flag.get(&self.session().breakpoints);
            let me = me.clone();
            items.push(checkbox_row(name, checked, move |_| {
                let mut app = me.borrow_mut();
                flag.toggle(&mut app.session_mut().breakpoints);
                request_frame();
            }));
        }

        items.push(separator());
        items.push(heading("Add breakpoint"));
        items.push(weak("cmd <hex offset> (current frame)\ncp <hex> | bp <hex> | xf <hex>"));

        let add = {
            let me = me.clone();
            let state = self.bp_state.clone();

            button("Add", true, move || {
                let text = state.borrow().text.clone();
                let frame = me.borrow().session().frame_idx;

                let added = match super::parse_breakpoint(&text) {
                    Ok(super::BreakpointSpec::Cp(v)) => {
                        me.borrow_mut().session_mut().breakpoints.cp_regs.insert(v);
                        Ok(())
                    }
                    Ok(super::BreakpointSpec::Bp(v)) => {
                        me.borrow_mut().session_mut().breakpoints.bp_regs.insert(v);
                        Ok(())
                    }
                    Ok(super::BreakpointSpec::Xf(v)) => {
                        me.borrow_mut().session_mut().breakpoints.xf_addrs.insert(v);
                        Ok(())
                    }
                    Ok(super::BreakpointSpec::Command(offset)) => {
                        let row = me
                            .borrow()
                            .session()
                            .index
                            .commands
                            .iter()
                            .position(|c| c.offset == offset);

                        match row {
                            Some(row) => {
                                me.borrow_mut().status_msg = format!("Breakpoint: frame {frame} / {offset:06X}");
                                me.borrow_mut().session_mut().breakpoints.rows.insert((frame, row));
                                Ok(())
                            }
                            None => Err(format!("{offset:06X} is not within boundary in this frame")),
                        }
                    }
                    Err(err) => Err(err.to_string()),
                };

                match added {
                    Ok(()) => state.borrow_mut().text.clear(),
                    Err(msg) => me.borrow_mut().status_msg = msg,
                }
                request_frame();
            })
        };

        items.push(
            Row(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
                UxBox(Modifier::new().flex_grow(1.0)).child(text_field(
                    &self.bp_state,
                    &self.bp_focus,
                    "cmd 0186A3",
                    false,
                )),
                add,
            )),
        );

        let cp_regs = sorted(self.session().breakpoints.cp_regs.iter().copied().collect());
        for reg in cp_regs {
            let remove = {
                let me = me.clone();
                button("Del", true, move || {
                    me.borrow_mut().session_mut().breakpoints.cp_regs.remove(&reg);
                    request_frame();
                })
            };
            items.push(entry_row(format!("CP {}", disasm::cp_reg_name(reg)), remove));
        }

        let bp_regs = sorted(self.session().breakpoints.bp_regs.iter().copied().collect());
        for reg in bp_regs {
            let remove = {
                let me = me.clone();
                button("Del", true, move || {
                    me.borrow_mut().session_mut().breakpoints.bp_regs.remove(&reg);
                    request_frame();
                })
            };
            items.push(entry_row(format!("BP {}", disasm::bp_reg_name(reg)), remove));
        }

        let xf_addrs = sorted(self.session().breakpoints.xf_addrs.iter().copied().collect());
        for addr in xf_addrs {
            let remove = {
                let me = me.clone();
                button("Del", true, move || {
                    me.borrow_mut().session_mut().breakpoints.xf_addrs.remove(&addr);
                    request_frame();
                })
            };
            items.push(entry_row(format!("XF {}", disasm::xf_addr_name(addr)), remove));
        }

        if !self.session().breakpoints.rows.is_empty() {
            items.push(separator());
            items.push(heading("Command breakpoints"));

            let mut rows: Vec<_> = self.session().breakpoints.rows.iter().copied().collect();
            rows.sort();

            for (frame, row) in rows {
                let text = self
                    .session()
                    .index
                    .commands
                    .get(row)
                    .filter(|_| frame == self.session().frame_idx)
                    .map(|c| format!("frame {frame} / {:06X}", c.offset))
                    .unwrap_or_else(|| format!("frame {frame} cmd {row}"));

                let go = {
                    let me = me.clone();
                    button("Go", true, move || {
                        me.borrow_mut().apply_action(UiAction::JumpTo(frame, row));
                        request_frame();
                    })
                };
                let remove = {
                    let me = me.clone();
                    button("Del", true, move || {
                        me.borrow_mut().session_mut().breakpoints.rows.remove(&(frame, row));
                        request_frame();
                    })
                };

                items.push(Row(Modifier::new().gap(Dp(4.0))).child((mono(text), go, remove)));
            }
        }

        Column(Modifier::new().fill_max_width().gap(Dp(3.0))).child(items)
    }

    fn game_panel(&mut self, me: &Rc<RefCell<Self>>, rc: &RenderContext) -> View {
        if self.view_mode == ViewMode::Depth {
            let num_draws = self.selected_draws().map_or(0, |draws| draws.len());
            let mut items: Vec<View> = Vec::new();

            if num_draws > 1 {
                let subdraw = self.geometry_subdraw;
                let me_prev = me.clone();
                let me_next = me.clone();

                items.push(
                    Row(Modifier::new().gap(Dp(4.0))).child((
                        label("Draw"),
                        button("-", true, move || {
                            let mut app = me_prev.borrow_mut();
                            app.geometry_subdraw = app.geometry_subdraw.saturating_sub(1);
                            request_frame();
                        }),
                        mono(format!("{subdraw} / {}", num_draws - 1)),
                        button("+", true, move || {
                            let mut app = me_next.borrow_mut();
                            app.geometry_subdraw = (app.geometry_subdraw + 1).min(num_draws - 1);
                            request_frame();
                        }),
                    )),
                );
            }

            let capture = self.session().sink.inspection.clone().unwrap_or_default();
            let selected = self.selected_geometry();
            let cell = self.depth_view.clone();

            let output = {
                let mut view = cell.borrow_mut();
                view.show(&cell, rc, &capture, selected.as_ref())
            };

            if output.capture_depth
                && self.session().run_state == RunState::Paused
                && let Some(draw) = selected
            {
                let key = (draw.location.offset, draw.subdraw);
                if self.depth_capture_for != Some(key) {
                    self.depth_capture_for = Some(key);
                    self.apply_action(UiAction::CaptureDepth);
                    request_frame();
                }
            }

            items.push(output.view);

            return Column(
                Modifier::new()
                    .fill_max_size()
                    .padding(Dp(4.0))
                    .gap(Dp(4.0))
                    .background(Color(12, 12, 14, 255)),
            )
            .child(items);
        }

        let show_xfb = match self.view_mode {
            ViewMode::Xfb => true,
            ViewMode::Efb | ViewMode::Depth => false,
            ViewMode::Auto => {
                (self.session().row == 0 || self.session().finished) && self.session().presents > 0
            }
        };

        let (handle, name) = if show_xfb {
            (self.xfb_image, "XFB")
        } else {
            (self.efb_image, "EFB")
        };

        let content = match handle {
            Some(handle) => Image(Modifier::new().fill_max_width().flex_grow(1.0), handle).image_fit(ImageFit::Contain),
            None => UxBox(Modifier::new().fill_max_width().flex_grow(1.0)),
        };

        Column(
            Modifier::new()
                .fill_max_size()
                .padding(Dp(4.0))
                .gap(Dp(4.0))
                .background(Color(12, 12, 14, 255)),
        )
        .child((weak(name), content))
    }
}

enum BreakFlag {
    Draw,
    CallDl,
    EfbCopy,
    Cp,
    Bp,
    Xf,
}

impl BreakFlag {
    fn get(&self, bp: &super::Breakpoints) -> bool {
        match self {
            BreakFlag::Draw => bp.on_draw,
            BreakFlag::CallDl => bp.on_calldl,
            BreakFlag::EfbCopy => bp.on_efb_copy,
            BreakFlag::Cp => bp.on_cp,
            BreakFlag::Bp => bp.on_bp,
            BreakFlag::Xf => bp.on_xf,
        }
    }

    fn toggle(&self, bp: &mut super::Breakpoints) {
        let flag = match self {
            BreakFlag::Draw => &mut bp.on_draw,
            BreakFlag::CallDl => &mut bp.on_calldl,
            BreakFlag::EfbCopy => &mut bp.on_efb_copy,
            BreakFlag::Cp => &mut bp.on_cp,
            BreakFlag::Bp => &mut bp.on_bp,
            BreakFlag::Xf => &mut bp.on_xf,
        };
        *flag = !*flag;
    }
}

fn entry_row(text: String, remove: View) -> View {
    Row(Modifier::new().fill_max_width().gap(Dp(4.0))).child((mono(text), remove))
}

pub fn run_debug<const SYSTEM: SystemId>(file: console_formats::gc::dff::DffFile, path: PathBuf, start: usize, end: usize) {
    let state: Rc<RefCell<DebugApp<SYSTEM>>> = Rc::new(RefCell::new(DebugApp::new(file, path, start, end)));

    let config = repose_platform::AppConfig {
        common: Default::default(),
        window_title: "Recko - FIFO Debugger".into(),
        window_size: (1760, 990),
        fullscreen: false,
        enable_inspector: false,
    };

    let root_state = state.clone();
    crate::run_repose_app(move |sched, rc| root(&root_state, sched, rc), config);
}

pub fn run_headless<const SYSTEM: SystemId>(
    file: console_formats::gc::dff::DffFile,
    path: PathBuf,
    start: usize,
    end: usize,
    out: &std::path::Path,
    aspect: backend_wgpu::sink::TargetAspect,
) {
    let (_instance, _adapter, device, queue) = crate::init_wgpu();

    let (gx, sink) = InlineSink::new(device.clone(), queue.clone(), wgpu::TextureFormat::Rgba8Unorm);
    let sink = PlayerSink::new(Box::new(sink));
    let mut session = DebugSession::<SYSTEM>::new(file, path, start, end, sink);

    session.resume(RunState::Running);

    while !session.finished {
        session.run_tick();
    }

    eprintln!("debug-stepped frames {start}..={end}, {} presents", session.presents);

    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    let g = gx.lock().unwrap();
    let captured = backend_wgpu::capture::capture_texture(&device, &queue, &g.xfb_texture)
        .expect("XFB capture failed")
        .with_aspect(aspect);
    backend_wgpu::capture::write_png(out, captured, true).expect("failed to write PNG");
    eprintln!("wrote {}", out.display());
}

fn root<const SYSTEM: SystemId>(
    state: &Rc<RefCell<DebugApp<SYSTEM>>>,
    sched: &mut Scheduler,
    rc: &RenderContext,
) -> View {
    let mut app = state.borrow_mut();

    if !app.ensure_session() {
        request_frame();
        return UxBox(Modifier::new().fill_max_size().background(Color::BLACK));
    }

    let mut pressed: Vec<PhysicalKey> = Vec::new();
    for &key in sched.held_keys.difference(&app.held) {
        pressed.push(key);
    }
    app.held.clone_from(&sched.held_keys);

    let typing = app.hex_focus.get() || app.bp_focus.get();
    if !typing {
        for key in pressed {
            match key {
                PhysicalKey::F5 => app.apply_action(UiAction::RunPause),
                PhysicalKey::F10 => app.apply_action(UiAction::StepCmd),
                PhysicalKey::F11 => app.apply_action(UiAction::StepDraw),
                PhysicalKey::F8 => app.apply_action(UiAction::StepFrame),
                _ => {}
            }
        }
    }

    if app.session().run_state != RunState::Paused {
        app.session_mut().run_tick();

        if app.session().run_state == RunState::Paused && !app.session().finished {
            let row = app.session().row;
            app.select_row(row);
        }

        app.flush_gx();
        app.scroll_to_current = true;
        request_frame();
    }

    app.update_images(rc);

    let me = state.clone();
    let toolbar = app.toolbar(&me);
    let frames = app.frame_panel(&me);
    let commands = app.command_panel(&me);
    let inspector = app.inspector_panel(&me);
    let game = app.game_panel(&me, rc);

    Column(Modifier::new().fill_max_size().background(Color(16, 16, 18, 255))).child((
        toolbar,
        Row(Modifier::new().fill_max_width().flex_grow(1.0)).child((frames, commands, inspector, game)),
    ))
}
