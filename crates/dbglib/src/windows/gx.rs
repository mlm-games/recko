use std::cell::Cell;
use std::collections::HashMap;
use std::collections::HashSet;
use std::rc::Rc;

use glam::{Mat3, Mat4, Vec3};
use recko::SystemId;
use recko::flipper::gx::GraphicsProcessor;
use recko::flipper::gx::draw::{TextureDescriptor, TlutRef};
use recko::mmio::Mmio;
use repose_core::input::PhysicalKey;
use repose_core::locals::theme;
use repose_core::{AlignItems, Color, Dp, ImageHandle, Modifier, RenderContext, Sp, Vec2, View};
use repose_ui::{Box as ReposeBox, Column, Image, Row, Text, TextStyle, ViewExt};

use super::{ActionQueue, WindowAction, caption, collapsible, fixed, mono, push_action, separator, vscroll_fill};

pub struct Freecam {
    pub enabled: bool,
    pub speed: f32,
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    sent_disable: bool,
}

impl Default for Freecam {
    fn default() -> Self {
        Freecam {
            enabled: false,
            speed: 50.0,
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            sent_disable: true,
        }
    }
}

pub struct FreecamInput<'a> {
    pub dt: f32,
    pub pointer_delta: Vec2,
    pub scroll_y: f32,
    pub secondary_down: bool,
    pub keys: &'a HashSet<PhysicalKey>,
    pub pointer_free: bool,
    pub keys_free: bool,
}

impl Freecam {
    pub fn reset(&mut self) {
        self.pos = Vec3::ZERO;
        self.yaw = 0.0;
        self.pitch = 0.0;
    }

    pub fn update_input(&mut self, input: FreecamInput<'_>) {
        if !self.enabled {
            return;
        }

        if input.pointer_free && input.secondary_down {
            self.yaw -= input.pointer_delta.x * 0.005;
            self.pitch = (self.pitch - input.pointer_delta.y * 0.005).clamp(-1.55, 1.55);
        }

        if input.pointer_free && input.scroll_y != 0.0 {
            self.speed = (self.speed * 1.2f32.powf(input.scroll_y / 40.0)).clamp(0.01, 1e6);
        }

        if !input.keys_free {
            return;
        }

        let mut dir = Vec3::ZERO;
        if input.keys.contains(&PhysicalKey::KeyW) {
            dir.z -= 1.0;
        }
        if input.keys.contains(&PhysicalKey::KeyS) {
            dir.z += 1.0;
        }
        if input.keys.contains(&PhysicalKey::KeyA) {
            dir.x -= 1.0;
        }
        if input.keys.contains(&PhysicalKey::KeyD) {
            dir.x += 1.0;
        }
        if input.keys.contains(&PhysicalKey::KeyQ) {
            dir.y -= 1.0;
        }
        if input.keys.contains(&PhysicalKey::KeyE) {
            dir.y += 1.0;
        }
        if dir == Vec3::ZERO {
            return;
        }

        let boost = if input.keys.contains(&PhysicalKey::ShiftLeft) {
            5.0
        } else {
            1.0
        };
        let dt = input.dt.min(0.1);
        self.pos += self.rotation() * dir.normalize() * self.speed * boost * dt;
    }

    pub fn take_action(&mut self) -> Option<([[f32; 4]; 4], bool)> {
        if self.enabled {
            self.sent_disable = false;

            let view = Mat4::from_mat3(self.rotation().transpose()) * Mat4::from_translation(-self.pos);
            Some((view.to_cols_array_2d(), true))
        } else if !self.sent_disable {
            self.sent_disable = true;
            Some((Mat4::IDENTITY.to_cols_array_2d(), false))
        } else {
            None
        }
    }

    fn rotation(&self) -> Mat3 {
        Mat3::from_rotation_y(self.yaw) * Mat3::from_rotation_x(self.pitch)
    }
}

type PreviewKey = (usize, u32, u32, u16);

#[derive(Default)]
pub struct TexturePreviewCache {
    entries: HashMap<usize, (PreviewKey, ImageHandle)>,
}

impl TexturePreviewCache {
    #[allow(clippy::too_many_arguments)]
    fn image(
        &mut self,
        ctx: &RenderContext,
        slot: usize,
        key: PreviewKey,
        tex: &TextureDescriptor,
        ram: &[u8],
        palette: &[u16],
        tlut: TlutRef,
    ) -> ImageHandle {
        if let Some((cached_key, handle)) = self.entries.get(&slot)
            && *cached_key == key
        {
            return *handle;
        }

        let rgba =
            recko::flipper::gx::texture::decode_to_rgba(ram, tex.width, tex.height, tex.format, palette, tlut.format);

        let handle = if let Some((_, old)) = self.entries.remove(&slot) {
            ctx.set_image_rgba8(old, tex.width, tex.height, rgba, true);
            old
        } else {
            let handle = ctx.alloc_image_handle();
            ctx.set_image_rgba8(handle, tex.width, tex.height, rgba, true);
            handle
        };
        self.entries.insert(slot, (key, handle));
        handle
    }
}

fn texture_preview(
    ctx: &RenderContext,
    cache: &mut TexturePreviewCache,
    slot: usize,
    tex: &TextureDescriptor,
    ram: &[u8],
    palette: &[u16],
    tlut: TlutRef,
) -> View {
    let key = (tex.ram_addr, tex.width, tex.height, tlut.tmem_offset);
    let handle = cache.image(ctx, slot, key, tex, ram, palette, tlut);

    let scale = 256.0 / tex.width.max(tex.height).max(1) as f32;

    Column(Modifier::new().gap(Dp(2.0))).child((
        Image(
            Modifier::new()
                .width(Dp(tex.width as f32 * scale))
                .height(Dp(tex.height as f32 * scale)),
            handle,
        ),
        separator(),
        mono(format!("RAM: 0x{:08X}", tex.ram_addr)),
        mono(format!("Wrap S: {:?}  T: {:?}", tex.wrap_s, tex.wrap_t)),
        mono(format!("Mag: {:?}  Min: {:?}", tex.mag_filter, tex.min_filter)),
    ))
}

fn matrix_grid(m: [[f32; 4]; 4]) -> View {
    Column(Modifier::new().gap(Dp(1.0))).child(
        (0..4)
            .map(|row| {
                Row(Modifier::new().gap(Dp(6.0))).child(
                    (0..4)
                        .map(|col| fixed(80.0, mono(format!("{:+9.4}", m[col][row]))))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>(),
    )
}

fn speed_slider(speed: f32, actions: &ActionQueue) -> View {
    const MIN: f32 = 0.01;
    const MAX: f32 = 1_000_000.0;
    const WIDTH: f32 = 120.0;

    let th = theme();
    let actions = actions.clone();
    let current = Rc::new(Cell::new(speed));
    let frac = ((speed.clamp(MIN, MAX).log10() - MIN.log10()) / (MAX.log10() - MIN.log10())).clamp(0.0, 1.0);

    let track = ReposeBox(
        Modifier::new()
            .width(Dp(WIDTH))
            .height(Dp(10.0))
            .background(th.surface_container_highest)
            .border(Dp(1.0), th.outline, Dp(5.0))
            .draggable(move |delta: Vec2| {
                let next = (current.get() * 1.01f32.powf(delta.x)).clamp(MIN, MAX);
                if next != current.get() {
                    current.set(next);
                    push_action(&actions, WindowAction::SetFreecamSpeed(next));
                }
            }),
    )
    .child(ReposeBox(
        Modifier::new()
            .absolute_offset(Dp((WIDTH - 10.0) * frac), Dp(-1.0))
            .size(Dp(8.0), Dp(10.0))
            .background(th.primary)
            .border(Dp(0.0), Color::TRANSPARENT, Dp(4.0)),
    ));

    Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((track, mono(format!("{speed:.1}"))))
}

pub fn gx_window<const SYSTEM: SystemId>(
    gx: &GraphicsProcessor,
    mmio: &Mmio<SYSTEM>,
    freecam: &Freecam,
    ctx: &RenderContext,
    cache: &mut TexturePreviewCache,
    actions: &ActionQueue,
) -> View {
    let invalidate_actions = actions.clone();
    let reset_actions = actions.clone();
    let enabled_actions = actions.clone();
    let speed_actions = actions.clone();

    let freecam_enabled = freecam.enabled;
    let freecam_speed = freecam.speed;

    let freecam_section = Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
        super::labeled_checkbox("Unlock camera", freecam_enabled, move || {
            push_action(&enabled_actions, WindowAction::SetFreecamEnabled(!freecam_enabled));
        }),
        Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
            Text("Speed".to_owned()).size(Sp(12.0)),
            speed_slider(freecam_speed, &speed_actions),
        )),
        super::button("Reset view", true, move || {
            push_action(&reset_actions, WindowAction::ResetFreecam);
        }),
        caption("Hold RMB to look, WASD + QE to fly, Shift boosts, scroll tunes speed"),
    ));

    let vp = &gx.cur_viewport;
    let sc = &gx.cur_scissor;
    let bm = gx.cur_blend_mode;
    let zm = gx.cur_zmode;
    let ac = gx.cur_alpha_compare;

    let mut tev_stages = Vec::new();
    for stage in 0..gx.cur_num_tev_stages as usize {
        let color = gx.cur_tev_color_env[stage];
        let alpha = gx.cur_tev_alpha_env[stage];
        let rows = [
            ("Color A", format!("{}", color.a())),
            ("Color B", format!("{}", color.b())),
            ("Color C", format!("{}", color.c())),
            ("Color D", format!("{}", color.d())),
            ("Color Dest", format!("{}", color.dest())),
            ("Alpha A", format!("{}", alpha.a())),
            ("Alpha B", format!("{}", alpha.b())),
            ("Alpha C", format!("{}", alpha.c())),
            ("Alpha D", format!("{}", alpha.d())),
            ("Alpha Dest", format!("{}", alpha.dest())),
        ];
        tev_stages.push(collapsible(
            &format!("gx:tev:{stage}"),
            format!("Stage {stage}"),
            || {
                Column(Modifier::new().gap(Dp(1.0))).child(
                    rows.into_iter()
                        .map(|(name, value)| {
                            Row(Modifier::new().gap(Dp(8.0)))
                                .child((fixed(90.0, Text(name.to_owned()).size(Sp(12.0))), mono(value)))
                        })
                        .collect::<Vec<_>>(),
                )
            },
        ));
    }

    let mut textures = Vec::new();
    for (slot, tex) in gx.cur_textures.iter().enumerate() {
        if let Some(tex) = tex {
            let heading = format!(
                "Slot {slot}: {:?} {}x{} @ 0x{:08X}",
                tex.format, tex.width, tex.height, tex.ram_addr
            );
            let tlut = gx.cur_tluts[slot];
            let base = (tlut.tmem_offset as usize) * 256;
            let palette = gx.tmem.get(base..).unwrap_or(&[]);
            let tex = *tex;
            textures.push(collapsible(&format!("gx:tex:{slot}"), heading, || {
                texture_preview(ctx, cache, slot, &tex, &mmio.ram, palette, tlut)
            }));
        }
    }

    let mut top_buttons = vec![super::button("Invalidate Caches", true, move || {
        push_action(&invalidate_actions, WindowAction::InvalidateGxCaches)
    })];
    #[cfg(not(target_arch = "wasm32"))]
    {
        let dump_actions = actions.clone();
        top_buttons.push(super::button("Dump Textures", true, move || {
            push_action(&dump_actions, WindowAction::DumpGxTextures)
        }));
    }
    top_buttons.push(caption(format!("{} cached", gx.texture_hashes.len())));

    vscroll_fill(
        "gx:body",
        Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child((
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child(top_buttons),
            separator(),
            collapsible("gx:freecam", "Freecam", || freecam_section),
            collapsible("gx:projection", "Projection", || matrix_grid(gx.projection.0)),
            collapsible("gx:viewport", "Viewport / Scissor", || {
                Column(Modifier::new().gap(Dp(2.0))).child((
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Viewport".to_owned()).size(Sp(12.0))),
                        mono(format!(
                            "({:.0}, {:.0}) {}x{} depth [{:.2}, {:.2}]",
                            vp.x, vp.y, vp.w, vp.h, vp.min_depth, vp.max_depth
                        )),
                    )),
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Scissor".to_owned()).size(Sp(12.0))),
                        mono(format!("({}, {}) {}x{}", sc.x, sc.y, sc.w, sc.h)),
                    )),
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Scissor Offset".to_owned()).size(Sp(12.0))),
                        mono(format!("({}, {})", gx.cur_scissor_offset_x, gx.cur_scissor_offset_y)),
                    )),
                ))
            }),
            collapsible("gx:pe", "Output (PE)", || {
                Column(Modifier::new().gap(Dp(2.0))).child((
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Blend".to_owned()).size(Sp(12.0))),
                        if bm.blend_enable() {
                            mono(format!(
                                "{:?} -> {:?}{}",
                                bm.src_factor(),
                                bm.dst_factor(),
                                if bm.subtract() { " (sub)" } else { "" },
                            ))
                        } else {
                            caption("disabled")
                        },
                    )),
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Depth".to_owned()).size(Sp(12.0))),
                        if zm.enable() {
                            mono(format!("{:?} write={}", zm.func(), zm.update_enable()))
                        } else {
                            caption("disabled")
                        },
                    )),
                    Row(Modifier::new().gap(Dp(8.0))).child((
                        fixed(90.0, Text("Alpha Compare".to_owned()).size(Sp(12.0))),
                        mono(format!("{:?} / {:?}", ac.comp0(), ac.comp1())),
                    )),
                ))
            }),
            collapsible("gx:tev", format!("TEV ({} stages)", gx.cur_num_tev_stages), || {
                Column(Modifier::new().gap(Dp(2.0))).child(tev_stages)
            }),
            collapsible("gx:textures", "Textures", || {
                Column(Modifier::new().gap(Dp(4.0))).child(textures)
            }),
        )),
    )
}
