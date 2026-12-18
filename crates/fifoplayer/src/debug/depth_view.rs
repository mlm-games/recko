use super::geometry::{Geometry, GeometryCapture, ProjectedVertex, clip_polygon};
use glam::{Mat3, Vec3};
use recko::flipper::gx::constants::{DEPTH_24_BIT_MAX, EFB_HEIGHT, EFB_WIDTH};
use recko::flipper::gx::depth::DepthPlane;
use recko::flipper::gx::regs::CompareFunc;
use repose_core::{
    BlendMode, Brush, Color, CursorIcon, Dp, ImageAlignment, ImageFilter, ImageFit, ImageHandle,
    ImagePaintStyle, Modifier, PaintDesc, PaddingValues, PointerButton, PointerEventKind, Px, Rect,
    RenderContext, Scene, SceneNode, Sp, TextAlign, TextPaintStyle, Vec2, VectorMeshData, VectorVertex,
    View, request_frame,
};
use repose_ui::TextStyle as TextExt;
use repose_ui::{Box as UxBox, Column, FlowRow, Text, ViewExt};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

const OWN: Color = Color(70, 220, 255, 255);
const FROZEN: Color = Color(120, 240, 160, 255);
const REFERENCE: Color = Color(255, 215, 0, 255);
const SCENE: Color = Color(135, 155, 185, 255);
const GRAY: Color = Color(128, 128, 128, 255);

const TEXT_SIZE: f32 = 12.0;

pub type DepthCell = Rc<RefCell<DepthView>>;

pub struct DepthViewOutput {
    pub view: View,
    pub capture_depth: bool,
}

pub struct DepthView {
    yaw: f32,
    pitch: f32,
    zoom: f32,
    pan: Vec2,
    expand_far: bool,
    stretch: f32,
    show_own: bool,
    show_frozen: bool,
    show_plane: bool,
    show_scene: bool,
    writers_only: bool,
    show_textures: bool,
    pub show_test: bool,
    options_open: bool,
    hover: Option<Vec2>,
    drag: Option<Drag>,
    cached_draws: Vec<Arc<Geometry>>,
    polygons: Vec<Polygon>,
    thumbnail: Option<ImageHandle>,
    thumbnail_source: Option<usize>,
}

struct Drag {
    last: Vec2,
    pan: bool,
}

struct Polygon {
    draw: usize,
    points: Vec<ProjectedVertex>,
}

impl Default for DepthView {
    fn default() -> Self {
        Self {
            yaw: -0.85,
            pitch: 0.25,
            zoom: 1.0,
            pan: Vec2::ZERO,
            expand_far: true,
            stretch: 1.0,
            show_own: true,
            show_frozen: true,
            show_plane: true,
            show_scene: true,
            writers_only: false,
            show_textures: true,
            show_test: true,
            options_open: false,
            hover: None,
            drag: None,
            cached_draws: Vec::new(),
            polygons: Vec::new(),
            thumbnail: None,
            thumbnail_source: None,
        }
    }
}

fn v2(x: f32, y: f32) -> Vec2 {
    Vec2 { x, y }
}

fn scaled(v: Vec2, s: f32) -> Vec2 {
    v2(v.x * s, v.y * s)
}

fn depth_fraction(z: f32, expand_far: bool) -> f32 {
    let z = (z / DEPTH_24_BIT_MAX).clamp(0.0, 1.0);

    if expand_far {
        (65537.0 / (1.0 + (1.0 - z) * 65536.0)).ln() / 65537.0_f32.ln()
    } else {
        z
    }
}

fn on_plane(p: Vec3, plane: DepthPlane) -> Vec3 {
    Vec3::new(p.x, p.y, plane.eval(p.x, p.y))
}

fn depth_passes(func: CompareFunc, incoming: u32, stored: u32) -> bool {
    match func {
        CompareFunc::Never => false,
        CompareFunc::Less => incoming < stored,
        CompareFunc::Equal => incoming == stored,
        CompareFunc::LessEqual => incoming <= stored,
        CompareFunc::Greater => incoming > stored,
        CompareFunc::NotEqual => incoming != stored,
        CompareFunc::GreaterEqual => incoming >= stored,
        CompareFunc::Always => true,
    }
}

fn compare_symbol(func: CompareFunc) -> &'static str {
    match func {
        CompareFunc::Never => "never",
        CompareFunc::Less => "<",
        CompareFunc::Equal => "=",
        CompareFunc::LessEqual => "<=",
        CompareFunc::Greater => ">",
        CompareFunc::NotEqual => "!=",
        CompareFunc::GreaterEqual => ">=",
        CompareFunc::Always => "always",
    }
}

fn probe_point(pointer: Vec2, xy: [Vec2; 3], vertices: [Vec3; 3]) -> Option<Vec3> {
    let matrix = Mat3::from_cols_array_2d(&xy.map(|p| [p.x, p.y, 1.0]));

    if matrix.determinant().abs() < 1e-6 {
        return None;
    }

    let weights = matrix.inverse() * Vec3::new(pointer.x, pointer.y, 1.0);

    if !weights.is_finite() || weights.min_element() < -1e-5 {
        return None;
    }

    let p = Mat3::from_cols(vertices[0], vertices[1], vertices[2]) * weights;
    let (x, y) = (p.x.floor(), p.y.floor());

    if !(0.0..EFB_WIDTH as f32).contains(&x) || !(0.0..EFB_HEIGHT as f32).contains(&y) {
        return None;
    }

    let plane = DepthPlane::from_points(vertices)?;

    Some(self::on_plane(Vec3::new(x + 0.5, y + 0.5, 0.0), plane))
}

fn clip_efb(polygon: Vec<ProjectedVertex>) -> Vec<ProjectedVertex> {
    let bounds = [
        (0, 0.0, 1.0),
        (0, EFB_WIDTH as f32, -1.0),
        (1, 0.0, 1.0),
        (1, EFB_HEIGHT as f32, -1.0),
    ];

    clip_polygon(
        polygon,
        bounds,
        |p, (axis, boundary, sign)| (p.screen[axis] - boundary) * sign,
        ProjectedVertex::lerp,
    )
}

fn fade(color: Color, factor: f32) -> Color {
    color.with_alpha_f32((color.3 as f32 / 255.0) * factor)
}

fn vertex(p: Vec2, color: Color) -> VectorVertex {
    let [r, g, b, a] = color.to_linear();

    VectorVertex {
        pos: [p.x, p.y],
        color: [r * a, g * a, b * a, a],
        uv: [0.0, 0.0],
    }
}

fn fill_mesh(points: &[Vec2], color: Color) -> Arc<VectorMeshData> {
    let vertices: Arc<[VectorVertex]> = points.iter().map(|&p| vertex(p, color)).collect();
    let mut indices = Vec::with_capacity(points.len().saturating_sub(2) * 3);

    for i in 1..points.len().saturating_sub(1) {
        indices.extend([0, i as u32, (i + 1) as u32]);
    }

    Arc::new(VectorMeshData {
        vertices,
        indices: indices.into(),
    })
}

fn line_quad(a: Vec2, b: Vec2, width: f32, color: Color) -> Option<(Vec<VectorVertex>, Vec<u32>)> {
    let d = b - a;
    let len = (d.x * d.x + d.y * d.y).sqrt();

    if len < 1e-6 {
        return None;
    }

    let n = v2(-d.y / len * width * 0.5, d.x / len * width * 0.5);

    Some((
        vec![
            vertex(a + n, color),
            vertex(b + n, color),
            vertex(b - n, color),
            vertex(a - n, color),
        ],
        vec![0, 1, 2, 0, 2, 3],
    ))
}

fn polyline_mesh(points: &[Vec2], closed: bool, width: f32, color: Color) -> Option<Arc<VectorMeshData>> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let edges = if closed { points.len() } else { points.len().saturating_sub(1) };

    for i in 0..edges {
        let a = points[i];
        let b = points[(i + 1) % points.len()];

        if let Some((quad, idx)) = line_quad(a, b, width, color) {
            let base = vertices.len() as u32;
            vertices.extend(quad);
            indices.extend(idx.into_iter().map(|i| i + base));
        }
    }

    (!indices.is_empty()).then(|| {
        Arc::new(VectorMeshData {
            vertices: vertices.into(),
            indices: indices.into(),
        })
    })
}

fn dashed_mesh(a: Vec2, b: Vec2, width: f32, color: Color, dash: f32, gap: f32) -> Option<Arc<VectorMeshData>> {
    let d = b - a;
    let len = (d.x * d.x + d.y * d.y).sqrt();

    if len < 1e-6 {
        return None;
    }

    let dir = v2(d.x / len, d.y / len);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut t = 0.0;

    while t < len {
        let end = (t + dash).min(len);
        let p0 = a + v2(dir.x * t, dir.y * t);
        let p1 = a + v2(dir.x * end, dir.y * end);

        if let Some((quad, idx)) = line_quad(p0, p1, width, color) {
            let base = vertices.len() as u32;
            vertices.extend(quad);
            indices.extend(idx.into_iter().map(|i| i + base));
        }

        t = end + gap;
    }

    (!indices.is_empty()).then(|| {
        Arc::new(VectorMeshData {
            vertices: vertices.into(),
            indices: indices.into(),
        })
    })
}

fn text_width(text: &str, size: f32) -> f32 {
    text.chars().count() as f32 * size * 0.6
}

struct Painter<'a> {
    scene: &'a mut Scene,
    origin: Vec2,
    clip: Rect,
}

impl<'a> Painter<'a> {
    fn new(scene: &'a mut Scene, rect: Rect) -> Self {
        scene.nodes.push(SceneNode::PushClip {
            rect,
            radius: [Px(4.0); 4],
            op: repose_core::ClipOp::Intersect,
        });

        Self {
            scene,
            origin: v2(rect.x, rect.y),
            clip: rect,
        }
    }

    fn rect(&self, rect: Rect) -> Rect {
        Rect {
            x: rect.x + self.origin.x,
            y: rect.y + self.origin.y,
            w: rect.w,
            h: rect.h,
        }
    }

    fn local_rect(&self) -> Rect {
        Rect {
            x: 0.0,
            y: 0.0,
            w: self.clip.w,
            h: self.clip.h,
        }
    }

    fn rect_filled(&mut self, rect: Rect, color: Color, radius: f32) {
        self.scene.nodes.push(SceneNode::Rect {
            rect: self.rect(rect),
            brush: Brush::Solid(color),
            radius: [Px(radius); 4],
        });
    }

    fn mesh(&mut self, mesh: Arc<VectorMeshData>) {
        if mesh.indices.is_empty() {
            return;
        }

        let origin = self.origin;
        let shifted = Arc::new(VectorMeshData {
            vertices: mesh
                .vertices
                .iter()
                .map(|v| VectorVertex {
                    pos: [v.pos[0] + origin.x, v.pos[1] + origin.y],
                    color: v.color,
                    uv: v.uv,
                })
                .collect::<Vec<_>>()
                .into(),
            indices: mesh.indices.clone(),
        });

        self.scene.nodes.push(SceneNode::VectorMesh {
            mesh: shifted,
            transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            paint: PaintDesc::Solid,
            clip: None,
            blend: BlendMode::Alpha,
        });
    }

    fn line(&mut self, a: Vec2, b: Vec2, width: f32, color: Color) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        if let Some((quad, idx)) = line_quad(a, b, width, color) {
            vertices.extend(quad);
            indices.extend(idx);
        }

        if !indices.is_empty() {
            self.mesh(Arc::new(VectorMeshData {
                vertices: vertices.into(),
                indices: indices.into(),
            }));
        }
    }

    fn dashed(&mut self, a: Vec2, b: Vec2, width: f32, color: Color, dash: f32, gap: f32) {
        if let Some(mesh) = dashed_mesh(a, b, width, color, dash, gap) {
            self.mesh(mesh);
        }
    }

    fn polygon_stroke(&mut self, points: &[Vec2], width: f32, color: Color) {
        if let Some(mesh) = polyline_mesh(points, true, width, color) {
            self.mesh(mesh);
        }
    }

    fn circle(&mut self, center: Vec2, radius: f32, filled: bool, width: f32, color: Color) {
        let rect = self.rect(Rect {
            x: center.x - radius,
            y: center.y - radius,
            w: radius * 2.0,
            h: radius * 2.0,
        });
        let brush = Brush::Solid(color);

        if filled {
            self.scene.nodes.push(SceneNode::Ellipse { rect, brush });
        } else {
            self.scene.nodes.push(SceneNode::EllipseBorder {
                rect,
                brush,
                width: Px(width),
            });
        }
    }

    fn text(&mut self, position: Vec2, anchor_bottom: bool, text: impl Into<String>, size: f32, color: Color) {
        let rect = self.rect(Rect {
            x: position.x,
            y: if anchor_bottom { position.y - size } else { position.y },
            w: (self.clip.x + self.clip.w - self.origin.x - position.x).max(1.0),
            h: size * 1.4,
        });

        self.scene.nodes.push(SceneNode::Text {
            rect,
            text: text.into().into(),
            color,
            size: Px(size),
            style: TextPaintStyle {
                font_family: Some("monospace"),
                text_align: TextAlign::Start,
                ..Default::default()
            },
        });
    }

    fn finish(self) {
        self.scene.nodes.push(SceneNode::PopClip);
    }
}

struct Camera {
    center: Vec2,
    scale: f32,
    rotation: Mat3,
    stretch: f32,
    expand_far: bool,
}

impl Camera {
    fn new(view: &DepthView, rect: Rect) -> Self {
        Self {
            center: v2(rect.w * 0.5, rect.h * 0.5) + view.pan,
            scale: rect.w.min(rect.h) * 0.65 * view.zoom,
            rotation: Mat3::from_rotation_x(view.pitch) * Mat3::from_rotation_y(view.yaw),
            stretch: view.stretch,
            expand_far: view.expand_far,
        }
    }

    fn project(&self, p: Vec3) -> (Vec2, f32) {
        let x = p.x / EFB_WIDTH as f32 - 0.5;
        let y = (p.y - EFB_HEIGHT as f32 * 0.5) / EFB_WIDTH as f32;
        let z = (self::depth_fraction(p.z, self.expand_far) - 0.5) * self.stretch;

        let p = self.rotation * Vec3::new(x, y, z);

        (self.center + scaled(v2(p.x, p.y), self.scale), p.z)
    }
}

#[derive(Clone, Copy, Default)]
struct Bounds {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    any: bool,
}

impl Bounds {
    fn extend(&mut self, p: Vec2) {
        if !self.any {
            self.min_x = p.x;
            self.min_y = p.y;
            self.max_x = p.x;
            self.max_y = p.y;
            self.any = true;
        } else {
            self.min_x = self.min_x.min(p.x);
            self.min_y = self.min_y.min(p.y);
            self.max_x = self.max_x.max(p.x);
            self.max_y = self.max_y.max(p.y);
        }
    }

    fn is_finite(&self) -> bool {
        self.any
            && self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

    fn center_x(&self) -> f32 {
        (self.min_x + self.max_x) * 0.5
    }
}

impl DepthView {
    fn scene_is_current(&self, capture: &GeometryCapture) -> bool {
        let total: usize = capture.draws.values().map(Vec::len).sum();

        if total != self.cached_draws.len() {
            return false;
        }

        self.cached_draws.iter().all(|draw| {
            capture
                .draws
                .get(&draw.location.offset)
                .and_then(|draws| draws.get(draw.subdraw))
                .is_some_and(|current| Arc::ptr_eq(current, draw))
        })
    }

    fn update_scene(&mut self, capture: &GeometryCapture) {
        if self.scene_is_current(capture) {
            return;
        }

        let mut draws: Vec<_> = capture.draws.values().flatten().cloned().collect();
        draws.sort_by_key(|d| (d.location.row, d.subdraw));

        self.polygons.clear();

        for (index, draw) in draws.iter().enumerate() {
            for &triangle in &draw.triangles {
                let points = clip_efb(draw.projected_vertices(triangle));

                if points.len() >= 3 && points.iter().all(|p| p.screen.is_finite()) {
                    self.polygons.push(Polygon { draw: index, points });
                }
            }
        }

        self.cached_draws = draws;
    }

    fn update_thumbnail(&mut self, rc: &RenderContext, selected: Option<&Arc<Geometry>>) {
        let texture = selected.and_then(|d| d.texture.clone());

        let Some(texture) = texture else {
            if self.thumbnail_source.take().is_some()
                && let Some(handle) = self.thumbnail.take()
            {
                rc.remove_image(handle);
            }
            return;
        };

        let source = Arc::as_ptr(&texture) as usize;
        if self.thumbnail_source == Some(source) {
            return;
        }

        if let Some(handle) = self.thumbnail.take() {
            rc.remove_image(handle);
        }

        let handle = rc.alloc_image_handle();
        rc.set_image_rgba8(
            handle,
            texture.size[0] as u32,
            texture.size[1] as u32,
            texture.rgba.clone(),
            false,
        );

        self.thumbnail = Some(handle);
        self.thumbnail_source = Some(source);
    }

    fn toolbar(&mut self, cell: &DepthCell, selected: Option<&Arc<Geometry>>) -> View {
        let mut children: Vec<View> = Vec::new();

        for (label, yaw, pitch) in [
            ("Front", 0.0, 0.0),
            ("Side", -std::f32::consts::FRAC_PI_2, 0.0),
            ("Reset", -0.85, 0.25),
        ] {
            children.push(button(cell, label, true, move |view| {
                view.yaw = yaw;
                view.pitch = pitch;
                view.pan = Vec2::ZERO;
                view.zoom = 1.0;
            }));
        }

        children.push(checkbox(cell, "Textures", true, self.show_textures, Color::WHITE, |view| {
            view.show_textures = !view.show_textures;
        }));
        children.push(checkbox(cell, "Original", true, self.show_own, OWN, |view| {
            view.show_own = !view.show_own;
        }));
        let frozen_available = selected.is_some_and(|d| d.frozen);
        children.push(checkbox(cell, "Frozen", frozen_available, self.show_frozen, FROZEN, |view| {
            view.show_frozen = !view.show_frozen;
        }));
        children.push(checkbox(cell, "Plane", true, self.show_plane, REFERENCE, |view| {
            view.show_plane = !view.show_plane;
        }));
        children.push(checkbox(cell, "Depth test", true, self.show_test, Color::WHITE, |view| {
            view.show_test = !view.show_test;
        }));

        children.push(button(cell, "Options", true, |view| {
            view.options_open = !view.options_open;
        }));

        if self.options_open {
            children.push(checkbox(cell, "Scene geometry", true, self.show_scene, Color::WHITE, |view| {
                view.show_scene = !view.show_scene;
            }));
            children.push(checkbox(cell, "Depth writers only", true, self.writers_only, Color::WHITE, |view| {
                view.writers_only = !view.writers_only;
            }));
            children.push(checkbox(cell, "Log depth", true, self.expand_far, Color::WHITE, |view| {
                view.expand_far = !view.expand_far;
            }));

            children.push(Text(format!("Z scale {:.2}", self.stretch)).size(Sp(12.0)).color(Color::WHITE));

            for (label, value) in [("-", (self.stretch - 0.2).max(0.2)), ("+", (self.stretch + 0.2).min(4.0))] {
                children.push(button(cell, label, true, move |view| {
                    view.stretch = value;
                }));
            }
        }

        FlowRow(Modifier::new().fill_max_width().gap(Dp(4.0)), Default::default()).child(children)
    }

    pub fn show(
        &mut self,
        cell: &DepthCell,
        rc: &RenderContext,
        capture: &GeometryCapture,
        selected: Option<&Arc<Geometry>>,
    ) -> DepthViewOutput {
        self.update_scene(capture);
        self.update_thumbnail(rc, selected);

        let toolbar = self.toolbar(cell, selected);

        let selected_for_paint = selected.cloned();
        let painter_cell = cell.clone();

        let canvas = UxBox(
            Modifier::new()
                .fill_max_width()
                .flex_grow(1.0)
                .min_height(Dp(1.0))
                .draw_with_content(move |scene: &mut Scene, rect: Rect, _density: f32| {
                    painter_cell
                        .borrow_mut()
                        .paint(scene, rect, selected_for_paint.as_ref());
                })
                .on_pointer_down({
                    let cell = cell.clone();
                    move |pe| {
                        if let PointerEventKind::Down(button) = pe.event {
                            cell.borrow_mut().drag = Some(Drag {
                                last: pe.position,
                                pan: pe.modifiers.shift || button == PointerButton::Secondary,
                            });
                        }
                    }
                })
                .on_pointer_move({
                    let cell = cell.clone();
                    move |pe| {
                        let mut view = cell.borrow_mut();
                        view.hover = Some(pe.position);

                        if let Some(drag) = &mut view.drag {
                            let delta = pe.position - drag.last;
                            drag.last = pe.position;

                            if drag.pan {
                                view.pan = view.pan + delta;
                            } else {
                                view.yaw += delta.x * 0.008;
                                view.pitch = (view.pitch - delta.y * 0.008).clamp(-1.5, 1.5);
                            }
                        }

                        request_frame();
                    }
                })
                .on_pointer_up({
                    let cell = cell.clone();
                    move |_pe| {
                        cell.borrow_mut().drag = None;
                    }
                })
                .on_pointer_leave({
                    let cell = cell.clone();
                    move |_pe| {
                        let mut view = cell.borrow_mut();
                        view.hover = None;
                        view.drag = None;
                    }
                })
                .on_scroll_with_source({
                    let cell = cell.clone();
                    move |delta, _source| {
                        let mut view = cell.borrow_mut();
                        view.zoom = (view.zoom * (delta.y * 0.002).exp()).clamp(0.1, 20.0);
                        request_frame();
                        Vec2::ZERO
                    }
                }),
        );

        let capture_depth = self.show_test && selected.is_some_and(|d| d.depth_before.get().is_none());

        DepthViewOutput {
            view: Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((toolbar, canvas)),
            capture_depth,
        }
    }

    fn paint(&mut self, scene: &mut Scene, rect: Rect, selected: Option<&Arc<Geometry>>) {
        let mut painter = Painter::new(scene, rect);
        let local = painter.local_rect();

        painter.rect_filled(local, Color(16, 20, 26, 255), 4.0);

        let camera = Camera::new(self, local);

        self::draw_bounds(&mut painter, &camera);

        let mut surfaces: Vec<(f32, Vec<Arc<VectorMeshData>>)> = Vec::new();
        let mut selected_bounds = [Bounds::default(); 2];
        let mut hover: Option<(&Arc<Geometry>, bool, Vec3)> = None;
        let mut probe: Option<(Vec3, f32)> = None;
        let pointer = self.hover;
        let mut nearest = 6.0_f32;

        for polygon in &self.polygons {
            let draw = &self.cached_draws[polygon.draw];
            let is_selected = selected.is_some_and(|s| Arc::ptr_eq(s, draw));

            let variants: &[(bool, Color)] = if is_selected {
                &[(false, OWN), (true, FROZEN)]
            } else {
                &[(draw.frozen, SCENE)]
            };

            for &(frozen, color) in variants {
                let hidden = if is_selected {
                    (!frozen && !self.show_own) || (frozen && (!draw.frozen || !self.show_frozen))
                } else {
                    !self.show_scene
                        || (self.writers_only && !(draw.zmode.enable() && draw.zmode.update_enable()))
                };

                if hidden {
                    continue;
                }

                let plane = match (frozen, &draw.reference) {
                    (false, _) => None,
                    (true, Some(reference)) => Some(reference.plane),
                    (true, None) => continue,
                };

                let place = |p: Vec3| plane.map_or(p, |plane| self::on_plane(p, plane));

                let points: Vec<_> = polygon.points.iter().map(|p| place(p.screen)).collect();

                let mut depth = 0.0;
                let xy: Vec<_> = points
                    .iter()
                    .map(|&p| {
                        let (xy, z) = camera.project(p);
                        depth += z;
                        xy
                    })
                    .collect();
                let depth = depth / xy.len() as f32;

                if is_selected {
                    for &p in &xy {
                        selected_bounds[frozen as usize].extend(p);
                    }
                }

                let (width, fade_factor, opacity) = if is_selected {
                    (2.0, 1.0, 45)
                } else if draw.texture.is_some() {
                    (0.6, 0.12, 6)
                } else {
                    (0.6, 0.35, 6)
                };

                let stroke = fade(color, fade_factor);
                let fill = Color(color.0, color.1, color.2, opacity);

                let mut meshes = vec![fill_mesh(&xy, fill)];
                if let Some(stroke_mesh) = polyline_mesh(&xy, true, width, stroke) {
                    meshes.push(stroke_mesh);
                }
                surfaces.push((depth, meshes));

                let Some(pointer) = pointer else {
                    continue;
                };

                if self.show_test && is_selected && self.drag.is_none() {
                    for i in 1..xy.len() - 1 {
                        let indices = [0, i, i + 1];

                        let Some(p) = self::probe_point(
                            pointer,
                            indices.map(|j| xy[j]),
                            indices.map(|j| polygon.points[j].screen),
                        ) else {
                            continue;
                        };

                        let z = camera.project(place(p)).1;

                        if probe.is_none_or(|(_, nearest)| z < nearest) {
                            probe = Some((p, z));
                        }
                    }
                }

                for i in 0..xy.len() {
                    let j = (i + 1) % xy.len();
                    let segment = xy[j] - xy[i];
                    let len_sq = segment.x * segment.x + segment.y * segment.y;
                    let diff = pointer - xy[i];
                    let t = ((diff.x * segment.x + diff.y * segment.y) / len_sq.max(1e-12)).clamp(0.0, 1.0);

                    let closest = xy[i] + v2(segment.x * t, segment.y * t);
                    let d = closest - pointer;
                    let distance = (d.x * d.x + d.y * d.y).sqrt();

                    if distance < nearest {
                        nearest = distance;
                        let lerped = points[i].lerp(points[j], t);
                        hover = Some((draw, frozen, lerped));
                    }
                }
            }
        }

        surfaces.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, meshes) in surfaces {
            for mesh in meshes {
                painter.mesh(mesh);
            }
        }

        if self.show_plane
            && let Some(draw) = selected
        {
            self::draw_reference(&mut painter, &camera, draw);
        }

        self::draw_bound_labels(&mut painter, local, selected_bounds);

        let status = if let Some((point, _)) = probe
            && let Some(draw) = selected
        {
            self::draw_probe(&mut painter, &camera, draw, point)
        } else if let Some((draw, frozen, p)) = hover {
            format!(
                "{:06X} - {} - depth {:.0}",
                draw.location.offset,
                if frozen { "frozen" } else { "original" },
                p.z,
            )
        } else {
            String::new()
        };

        if !status.is_empty() {
            let position = v2(8.0, local.h - 8.0 - TEXT_SIZE);
            status_label(&mut painter, position, &status, TEXT_SIZE, Color(200, 200, 200, 255));
        }

        if let Some(handle) = self.thumbnail
            && self.show_textures
        {
            painter.scene.nodes.push(SceneNode::Image {
                rect: painter.rect(Rect {
                    x: local.w - 132.0,
                    y: 8.0,
                    w: 128.0,
                    h: 128.0,
                }),
                handle,
                tint: Color::WHITE,
                style: ImagePaintStyle {
                    fit: ImageFit::Contain,
                    filter: ImageFilter::Nearest,
                    source_rect: None,
                    alignment: ImageAlignment::Center,
                },
            });
        }

        painter.finish();
    }
}

fn draw_bounds(painter: &mut Painter, camera: &Camera) {
    let (w, h) = (EFB_WIDTH as f32, EFB_HEIGHT as f32);
    let corners = [
        Vec3::ZERO,
        Vec3::new(w, 0.0, 0.0),
        Vec3::new(w, h, 0.0),
        Vec3::new(0.0, h, 0.0),
    ];

    for z in [0.0, DEPTH_24_BIT_MAX] {
        let points = corners.map(|p| camera.project(p.with_z(z)).0);

        painter.polygon_stroke(&points, 1.0, Color(65, 65, 65, 255));
    }

    for p in corners {
        let near = camera.project(p).0;
        let far = camera.project(p.with_z(DEPTH_24_BIT_MAX)).0;

        painter.line(near, far, 1.0, Color(50, 50, 50, 255));
    }

    for (z, label) in [(0.0, "Z = 0 (near)"), (DEPTH_24_BIT_MAX, "Z = 1 (far)")] {
        let p = camera.project(Vec3::new(0.0, h, z)).0;

        painter.text(p + v2(0.0, 10.0), false, label, TEXT_SIZE, Color(200, 200, 200, 255));
    }
}

fn draw_reference(painter: &mut Painter, camera: &Camera, draw: &Arc<Geometry>) {
    let reference = match (&draw.reference, draw.last_plane) {
        (Some(r), _) => (&*r.draw, r.triangle, r.plane),
        (None, Some((triangle, plane))) if !draw.frozen => (&**draw, triangle, plane),
        _ => return,
    };

    let (source, triangle, plane) = reference;
    let (w, h) = (EFB_WIDTH as f32, EFB_HEIGHT as f32);
    let grid_stroke = fade(REFERENCE, 0.35);

    for i in 0..=8 {
        let x = w * i as f32 / 8.0;
        let y = h * i as f32 / 8.0;

        for segment in [
            [Vec3::new(x, 0.0, 0.0), Vec3::new(x, h, 0.0)],
            [Vec3::new(0.0, y, 0.0), Vec3::new(w, y, 0.0)],
        ] {
            let line = segment.map(|p| camera.project(self::on_plane(p, plane)).0);
            painter.line(line[0], line[1], 0.8, grid_stroke);
        }
    }

    let xy: Vec<_> = source
        .projected_vertices(triangle)
        .iter()
        .map(|p| camera.project(p.screen).0)
        .collect();

    if xy.is_empty() {
        return;
    }

    painter.polygon_stroke(&xy, 2.0, REFERENCE);

    let sum = xy.iter().fold(Vec2::ZERO, |sum, p| sum + *p);
    let center = v2(sum.x / xy.len() as f32, sum.y / xy.len() as f32);
    let label = center + v2(20.0, 26.0);

    painter.circle(center, 6.0, false, 1.5, REFERENCE);
    painter.line(center, label, 1.0, REFERENCE);
    painter.text(label, false, format!("Reference {:06X}", source.location.offset), TEXT_SIZE, REFERENCE);
}

fn draw_bound_labels(painter: &mut Painter, rect: Rect, selected_bounds: [Bounds; 2]) {
    let area = Rect {
        x: rect.x + 6.0,
        y: rect.y + 6.0,
        w: (rect.w - 12.0).max(1.0),
        h: (rect.h - 12.0).max(1.0),
    };

    for (bounds, text, color) in [
        (selected_bounds[0], "Original depth", OWN),
        (selected_bounds[1], "Frozen depth", FROZEN),
    ] {
        if !bounds.is_finite() {
            continue;
        }

        let width = text_width(text, TEXT_SIZE);
        let x = bounds.center_x() - width * 0.5;
        let y = bounds.min_y - TEXT_SIZE - 8.0;

        let position = v2(
            x.clamp(area.x, (area.x + area.w - width).max(area.x)),
            y.clamp(area.y, (area.y + area.h - TEXT_SIZE).max(area.y)),
        );

        status_label(painter, position, text, TEXT_SIZE, color);
    }
}

fn status_label(painter: &mut Painter, position: Vec2, text: &str, size: f32, color: Color) {
    let width = text_width(text, size);

    painter.rect_filled(
        Rect {
            x: position.x - 3.0,
            y: position.y - 1.0,
            w: width + 6.0,
            h: size * 1.2 + 2.0,
        },
        Color(0, 0, 0, 200),
        2.0,
    );
    painter.text(position, false, text, size, color);
}

fn draw_probe(painter: &mut Painter, camera: &Camera, draw: &Geometry, original: Vec3) -> String {
    let incoming = if draw.frozen {
        let Some(reference) = &draw.reference else {
            return "Reference plane unavailable".into();
        };

        let incoming = self::on_plane(original, reference.plane);

        let original_xy = camera.project(original).0;
        let incoming_xy = camera.project(incoming).0;

        painter.dashed(original_xy, incoming_xy, 1.5, OWN, 5.0, 4.0);
        painter.circle(original_xy, 4.0, false, 1.5, OWN);

        incoming
    } else {
        original
    };

    let incoming_z = incoming.z.clamp(0.0, DEPTH_24_BIT_MAX) as u32;
    let incoming_xy = camera.project(incoming).0;

    let Some(depth) = draw.depth_before.get().and_then(Option::as_ref) else {
        painter.circle(incoming_xy, 4.0, false, 1.5, GRAY);
        return "Depth snapshot unavailable".into();
    };

    let (x, y) = (original.x as usize, original.y as usize);

    let Some(&stored_z) = depth.get(y * EFB_WIDTH as usize + x) else {
        return "Outside depth snapshot".into();
    };

    let func = draw.zmode.func();

    let (result, color, status) = if !draw.zmode.enable() {
        ("TEST OFF", GRAY, "Depth test off".to_string())
    } else if draw.z_texture {
        ("Z-TEXTURE", GRAY, "Z-texture: comparison unavailable".to_string())
    } else {
        let (result, color) = if self::depth_passes(func, incoming_z, stored_z) {
            ("PASS", Color(144, 238, 144, 255))
        } else {
            ("FAIL", Color(255, 99, 71, 255))
        };

        let status = match func {
            CompareFunc::Never | CompareFunc::Always => format!("{result} ({})", self::compare_symbol(func)),
            _ => format!(
                "{result} (incoming {incoming_z} {} stored {stored_z})",
                self::compare_symbol(func)
            ),
        };

        (result, color, status)
    };

    let stored_xy = camera.project(Vec3::new(original.x, original.y, stored_z as f32)).0;

    painter.line(incoming_xy, stored_xy, 2.5, Color::BLACK);
    painter.line(incoming_xy, stored_xy, 1.5, color);
    painter.circle(incoming_xy, 4.0, true, 0.0, color);
    painter.circle(stored_xy, 5.0, false, 2.0, color);

    painter.text(incoming_xy + v2(10.0, -10.0), true, result, TEXT_SIZE, color);
    painter.text(stored_xy + v2(10.0, 10.0), false, "Stored", TEXT_SIZE, color);

    status
}

fn button(cell: &DepthCell, label: &str, enabled: bool, apply: impl Fn(&mut DepthView) + 'static) -> View {
    let cell = cell.clone();

    let mut modifier = Modifier::new()
        .padding_values(PaddingValues {
            left: Dp(6.0),
            right: Dp(6.0),
            top: Dp(3.0),
            bottom: Dp(3.0),
        })
        .background(Color(60, 60, 68, 255))
        .border(Dp(1.0), Color(90, 90, 100, 255), Dp(3.0))
        .clip_rounded(Dp(3.0));

    if enabled {
        modifier = modifier
            .clickable()
            .cursor(CursorIcon::Pointer)
            .on_click(move || {
                apply(&mut cell.borrow_mut());
                request_frame();
            });
    }

    UxBox(modifier).child(Text(label.to_owned()).size(Sp(12.0)).color(if enabled {
        Color::WHITE
    } else {
        Color(120, 120, 120, 255)
    }))
}

fn checkbox(
    cell: &DepthCell,
    label: &str,
    enabled: bool,
    checked: bool,
    color: Color,
    apply: impl Fn(&mut DepthView) + 'static,
) -> View {
    let cell = cell.clone();
    let mark = if checked { "[x]" } else { "[ ]" };

    let mut modifier = Modifier::new();

    if enabled {
        modifier = modifier
            .clickable()
            .cursor(CursorIcon::Pointer)
            .on_click(move || {
                apply(&mut cell.borrow_mut());
                request_frame();
            });
    }

    UxBox(modifier).child(
        Text(format!("{mark} {label}"))
            .size(Sp(12.0))
            .color(if enabled { color } else { GRAY }),
    )
}
