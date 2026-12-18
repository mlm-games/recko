use crate::common::Address;
use crate::flipper::gx::draw::{Primitive, Scissor, TextureFormat, Viewport};
use crate::flipper::gx::regs::{
    AlphaCompare, BlendMode, ChanCtrl, CopyFilter0, CopyFilter1, CullMode, MagFilter, MinFilter, PeCopyCmd, WrapMode,
    ZMode,
};
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

/// Renderer-side texture cache key. Identifies one unique decoded RGBA
/// texture: same `ram_addr` sampled through different palettes must occupy
/// distinct cache slots, otherwise alternating palette uploads (FFCC fade /
/// settle animations swap palette content at a fixed `tmem_offset` each
/// frame) silently overwrite each other and bind groups built lazily at
/// render-pass time all resolve to whichever decode landed last.
///
/// `variant` combines mip count and mipmap enablement with a 32-bit hash of
/// `(palette content, tlut.format, tmem_offset)` for paletted textures.
/// Single-level, non-paletted RAM textures use `0`. Preloaded textures also
/// mix in their odd-bank TMEM address.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureKey {
    pub ram_addr: Address,
    pub variant: u32,
}

impl TextureKey {
    pub const fn non_paletted(ram_addr: Address) -> Self {
        Self { ram_addr, variant: 0 }
    }
}

/// Component format of a scalar vertex attribute.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ScalarFormat {
    #[default]
    U8,
    S8,
    U16,
    S16,
    F32,
}

impl ScalarFormat {
    pub fn size(self) -> u32 {
        match self {
            ScalarFormat::U8 | ScalarFormat::S8 => 1,
            ScalarFormat::U16 | ScalarFormat::S16 => 2,
            ScalarFormat::F32 => 4,
        }
    }
}

/// Component format of a color attribute.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ColorFormat {
    #[default]
    Rgba8,
    Rgb565,
    Rgba4,
    Rgb8,
    Rgba6,
    Rgbx8,
}

impl ColorFormat {
    pub fn size(self) -> u32 {
        match self {
            ColorFormat::Rgba8 | ColorFormat::Rgbx8 => 4,
            ColorFormat::Rgb8 | ColorFormat::Rgba6 => 3,
            ColorFormat::Rgb565 | ColorFormat::Rgba4 => 2,
        }
    }
}

/// Where an attribute's data comes from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum AttributeSource {
    #[default]
    Direct,
    Index8,
    Index16,
}

impl AttributeSource {
    pub fn index_size(self) -> u32 {
        match self {
            AttributeSource::Direct => 0,
            AttributeSource::Index8 => 1,
            AttributeSource::Index16 => 2,
        }
    }

    pub fn is_indexed(self) -> bool {
        self != AttributeSource::Direct
    }
}

/// One scalar attribute (position, normal, texcoord or matrix index) inside a
/// vertex.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Attribute {
    pub offset: u32,
    pub count: u8,
    pub format: ScalarFormat,
    pub shift: u8,
    pub source: AttributeSource,
    pub array_base: u32,
    pub array_stride: u32,
    pub little_endian: bool,
}

/// A color attribute inside a vertex.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ColorAttribute {
    pub offset: u32,
    pub format: ColorFormat,
    pub source: AttributeSource,
    pub array_base: u32,
    pub array_stride: u32,
    pub little_endian: bool,
}

/// Description of one GX vertex format, sufficient to decode it on the GPU.
/// The CPU interpreter is the fallback for keys the GPU path cannot express.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VertexDecodeKey {
    pub stride: u32,
    pub pos: Attribute,
    pub nrm: Attribute,
    pub clr0: Option<ColorAttribute>,
    pub clr1: Option<ColorAttribute>,
    pub tex: [Attribute; 8],
    pub pnmtxidx: Attribute,
    pub tex_mtxidx: [Attribute; 8],
    pub nrm_index3: bool,
    pub ram_base: u32,
    pub num_texgens: u8,
}

impl VertexDecodeKey {
    /// The subset that shapes the generated shader. Per-draw addresses
    /// (array base/stride, RAM base) are uniforms instead, so they do not
    /// multiply shader variants.
    pub fn shader_key(&self) -> Self {
        let strip = |attr: &Attribute| Attribute {
            array_base: 0,
            array_stride: 0,
            ..*attr
        };
        Self {
            pos: strip(&self.pos),
            nrm: strip(&self.nrm),
            clr0: self.clr0.map(|color| ColorAttribute {
                array_base: 0,
                array_stride: 0,
                ..color
            }),
            clr1: self.clr1.map(|color| ColorAttribute {
                array_base: 0,
                array_stride: 0,
                ..color
            }),
            tex: self.tex.map(|tex| strip(&tex)),
            pnmtxidx: strip(&self.pnmtxidx),
            tex_mtxidx: self.tex_mtxidx.map(|tex| strip(&tex)),
            ram_base: 0,
            ..*self
        }
    }

    /// Array base address of attribute slot `slot` (0 position, 1 normal,
    /// 2 color0, 3 color1, 4-11 texcoords).
    pub fn slot_base(&self, slot: usize) -> u32 {
        match slot {
            0 => self.pos.array_base,
            1 => self.nrm.array_base,
            2 => self.clr0.map_or(0, |color| color.array_base),
            3 => self.clr1.map_or(0, |color| color.array_base),
            n => self.tex.get(n - 4).map_or(0, |tex| tex.array_base),
        }
    }

    /// Array stride of attribute slot `slot`.
    pub fn slot_stride(&self, slot: usize) -> u32 {
        match slot {
            0 => self.pos.array_stride,
            1 => self.nrm.array_stride,
            2 => self.clr0.map_or(0, |color| color.array_stride),
            3 => self.clr1.map_or(0, |color| color.array_stride),
            n => self.tex.get(n - 4).map_or(0, |tex| tex.array_stride),
        }
    }

    pub fn supported(&self) -> bool {
        self.stride != 0
            && self.pos.count == 3
            && self.tex.iter().all(|t| t.count == 0 || t.count == 2)
            && (self.nrm.count == 0 || self.nrm.count == 3 || self.nrm.count == 9)
            && (self.pnmtxidx.count == 0 || (self.pnmtxidx.count == 1 && self.pnmtxidx.format == ScalarFormat::U8))
            && self
                .tex_mtxidx
                .iter()
                .all(|t| t.count == 0 || (t.count == 1 && t.format == ScalarFormat::U8))
            && !self.nrm_index3
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CopyFilter {
    pub rows: [u32; 3],
    /// The seven individual taps: two different filters can share the same
    /// row sums.
    pub weights: [u32; 7],
    pub clamp_top: bool,
    pub clamp_bottom: bool,
}

impl CopyFilter {
    pub const IDENTITY: Self = Self {
        rows: [0, 64, 0],
        weights: [0, 0, 0, 64, 0, 0, 0],
        clamp_top: false,
        clamp_bottom: false,
    };

    pub fn from_registers(first: CopyFilter0, second: CopyFilter1, command: PeCopyCmd) -> Self {
        Self {
            rows: [
                first.weight0() + first.weight1(),
                first.weight2() + first.weight3() + second.weight4(),
                second.weight5() + second.weight6(),
            ],
            weights: [
                first.weight0(),
                first.weight1(),
                first.weight2(),
                first.weight3(),
                second.weight4(),
                second.weight5(),
                second.weight6(),
            ],
            clamp_top: command.clamp_top(),
            clamp_bottom: command.clamp_bottom(),
        }
    }

    pub fn is_identity(self) -> bool {
        self.weights == Self::IDENTITY.weights
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TextureLod {
    pub min: u8,
    pub max: u8,
    pub bias: i8,
    pub aniso: u8,
}

#[derive(Debug)]
pub enum GxAction {
    // XF
    SetProjection {
        matrix: [[f32; 4]; 4],
        is_perspective: bool,
    },
    SetViewport(Viewport),

    /// Debug action: extra free-look view transform composed with the
    /// projection on perspective draws (freecam). Disabled restores normal
    /// rendering.
    SetFreelook {
        matrix: [[f32; 4]; 4],
        enabled: bool,
    },

    // BP
    SetScissor(Scissor),
    SetDepthMode(ZMode),
    SetBlendMode(BlendMode),
    SetAlphaCompare(AlphaCompare),
    SetCullMode(CullMode),

    /// Decode and upload a snapshot of GX texture bytes and palette. Emitted
    /// when texture content at a given address changes (detected by hash).
    LoadTexture {
        id: TextureKey,
        width: u32,
        height: u32,
        fmt: TextureFormat,
        mip_levels: u32,
        /// `None` references an existing GPU EFB copy without uploading RAM.
        data: Option<crate::flipper::gx::texture::EncodedTexture>,
    },

    LoadEfbPalette {
        id: TextureKey,
        width: u32,
        height: u32,
        palette: Box<[[u8; 4]; 256]>,
    },

    /// Drop textures, EFB copies and bind groups derived from emulated memory
    /// after restoring a state. Immutable GPU pipelines remain valid.
    InvalidateStateCaches,

    /// Debug action: Drop every cached pipeline, bind group, and texture on
    /// the renderer side. Used by the GX debug window to force fresh decodes.
    InvalidateCaches,

    /// Debug action: Dump every currently cached texture to `dir` as a PNG,
    /// filename including the GX format. Native only.
    #[cfg(not(target_arch = "wasm32"))]
    DumpTextures {
        dir: PathBuf,
    },

    /// Bind a previously loaded texture to a TEV texture slot. `id` matches
    /// the cache key used in [`Self::LoadTexture`].
    SetTexture {
        slot: usize,
        id: TextureKey,
        wrap_s: WrapMode,
        wrap_t: WrapMode,
        mag_filter: MagFilter,
        min_filter: MinFilter,
        lod: TextureLod,
    },

    /// Issue a draw call. The renderer uses its tracked state (projection,
    /// viewport, scissor, depth, blend, alpha, textures) plus the per-draw
    /// TEV/lighting snapshot carried here.
    Draw(Box<DrawData>),

    /// Copy the EFB source region to a persistent texture keyed by `id` (the
    /// guest XFB address). [`PresentXfb`] composites the latest snapshots.
    CopyXfb {
        filter: CopyFilter,
        id: Address,
        src_x: u32,
        src_y: u32,
        src_w: u32,
        src_h: u32,
        dst_h: u32,
        gamma: f32,
        clear: bool,
        clear_color: [f32; 4],
        clear_z: f32,
        color_update: bool,
        alpha_update: bool,
        z_update: bool,
        alpha_supported: bool,
    },

    /// Composite the scanned buffer's XFB regions into the output
    /// framebuffer. Emitted by `present_xfb()` at the end of each field's
    /// active video. Later parts win overlapping rows.
    PresentXfb {
        width: u32,
        height: u32,
        parts: Vec<XfbPart>,
    },

    /// Present a CPU-drawn external framebuffer read straight from guest RAM
    /// (e.g. consoletest, or a movie decoder overwriting a GX copy).
    PresentRawXfb {
        width: u32,
        height: u32,
        pixels: Vec<u32>,
    },

    BeginOffscreen { width: u32, height: u32 },

    EndOffscreen,

    RequestDepthSnapshot,

    FlushFrame,

    InvalidateEfbCopies {
        dest_addr: Address,
    },

    InvalidateTexRegion {
        addr: Address,
        len: u32,
    },

    /// Copy an EFB region back into system RAM, encoded in a GX texture
    /// format. The renderer does a GPU readback, converts the pixels to
    /// `copy_format`, and ships the encoded bytes back over the writeback
    /// channel. The emu side spits them into `Mmio::ram` synchronously so
    /// subsequent texture loads see fresh data.
    ///
    /// Per Dolphin (`BPFunctions::ClearScreen`), the `clear` bit on BP 0x52
    /// only affects channels whose write mask is enabled. We carry the
    /// current `color_update`/`alpha_update`/`z_update` so the backend can
    /// gate the post-copy clear correctly; when color writes are off, the
    /// clear must be a no-op for color?
    CopyEfbToTexture {
        filter: CopyFilter,
        dest_addr: Address,
        src_x: u32,
        src_y: u32,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        copy_format: u8,
        mipmap: bool,
        stride: u32,
        clear: bool,
        clear_color: [f32; 4],
        clear_z: f32,
        color_update: bool,
        alpha_update: bool,
        z_update: bool,
        alpha_supported: bool,
        depth_copy: bool,
        is_intensity: bool,
    },
}

/// Identifies one tile in a composited XFB frame. The `id` matches the
/// `CopyXfb::id` that produced the source texture; `offset_x`/`offset_y`
/// are the pixel coordinates in the output framebuffer.
#[derive(Debug, Clone, Copy)]
pub struct XfbPart {
    pub id: Address,
    pub offset_x: u32,
    pub offset_y: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct DrawSegment {
    pub primitive: Primitive,
    pub base_vertex: u32,
    pub vertex_count: u32,
    pub uncullable: bool,
}

/// Raw GX vertex stream plus the state needed to decode it on the GPU.
#[derive(Debug, Clone, Default)]
pub struct RawVertexDraw {
    pub key: VertexDecodeKey,
    pub data: Vec<u8>,
    pub ram: Vec<u8>,
    pub xf: Vec<u32>,
}

impl RawVertexDraw {
    /// Refills a recycled entry, keeping the allocations of its buffers.
    pub fn fill(&mut self, key: VertexDecodeKey, data: &[u8], ram: &[u8], xf: &[u32]) {
        self.key = key;
        self.data.clear();
        self.data.extend_from_slice(data);
        self.ram.clear();
        self.ram.extend_from_slice(ram);
        self.xf.clear();
        self.xf.extend_from_slice(xf);
    }
}

#[derive(Debug, Default)]
pub struct DrawData {
    pub segments: Vec<DrawSegment>,
    /// Present only when GX frame state changed since the preceding draw.
    /// Renderers retain the last snapshot across draw-buffer flushes.
    pub state: Option<DrawState>,
    /// When set, the vertices are still a raw GX stream and must be decoded
    /// by the renderer instead of being read from the vertex scratch.
    pub raw: Option<Box<RawVertexDraw>>,
}

#[derive(Debug, Clone, Default)]
pub struct DrawState {
    pub dst_alpha: Option<u8>,
    pub active_texcoords: u8,
    pub texgen_types: u32,
    pub texcoord_scales: [u32; 16],
    pub zfreeze: Option<crate::flipper::gx::depth::DepthPlane>,
    // TEV combiner state
    pub tev_color_env: [u32; 16],
    pub tev_alpha_env: [u32; 16],
    pub tev_orders: [u32; 16],
    pub tev_ksel: [u32; 8],
    pub tev_color_regs: [[f32; 4]; 4],
    pub tev_konst_colors: [[f32; 4]; 16],
    pub num_tev_stages: u8,
    // Indirect texturing state. `indirect_matrices` is 6 rows (2 per
    // matrix, matrix N at rows 2*N and 2*N+1) with .xyz holding the
    // 11-bit signed elements and .w holding `17 - scale_exponent`.
    // `tev_indirect` holds the raw IND_CMD per TEV stage (16 entries).
    pub indirect_matrices: [[i32; 4]; 6],
    pub indirect_scales: [[u32; 4]; 2],
    pub indirect_refs: u32,
    pub num_indirect_stages: u8,
    pub bump_imask: u32,
    pub tev_indirect: [u32; 16],
    // Lighting state (2 channels: COLOR0/ALPHA0 and COLOR1/ALPHA1)
    pub color_ctrl: [ChanCtrl; 2],
    pub alpha_ctrl: [ChanCtrl; 2],
    pub ambient_color: [[f32; 4]; 2],
    pub material_color: [[f32; 4]; 2],
    pub lights: [LightData; 8],
    // Z-texture state (BP ZTEX1/ZTEX2). `ztex_op` is 0 (disabled) / 1 (add) /
    // 2 (replace); already collapsed to 0 when the PE runs early-Z, since the
    // hardware only applies the Z texture on the late-Z path.
    pub ztex_bias: u32,
    pub ztex_type: u8,
    pub ztex_op: u8,
    pub fog_color: [f32; 4],
    pub fog_a: f32,
    pub fog_b: f32,
    pub fog_c: f32,
    pub fog_type: u32,
    pub fog_range_center_ndc: f32,
    pub fog_range_k: [f32; 10],
    pub fog_range_enabled: bool,
}

/// Per-vertex data after decode, ready for the renderer. Field order
/// matches `backend_wgpu::GpuVertex` and the wgpu vertex attribute layout
/// in `backend_wgpu::pipeline`, so a slice of `DrawVertex` can be uploaded
/// directly via `bytemuck::cast_slice` without any field-shuffle copy.
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct DrawVertex {
    pub position: [f32; 3],
    pub color0: [f32; 4],
    pub color1: [f32; 4],
    pub normal: [f32; 3],
    pub pos_view: [f32; 3],
    pub texcoords: [[f32; 3]; 8],
}

/// Per-light snapshot for the draw call.
#[derive(Debug, Clone, Copy, Default)]
pub struct LightData {
    pub color: [f32; 4],
    pub cosatt: [f32; 4],
    pub distatt: [f32; 4],
    pub position: [f32; 4],
    pub direction: [f32; 4],
}

/// Cumulative renderer-side profiling counters. Backends that do not expose
/// profiling data return the all-zero default through [`RenderSink`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub actions_sent: u64,
    pub batches_sent: u64,
    pub channel_len: usize,
    pub channel_cap: usize,
    pub channel_high_water: usize,
    pub queue_wait_ns: u64,
    pub efb_drain_wait_ns: u64,
    pub efb_drain_requests: u64,
    pub efb_drain_nonempty: u64,
    pub efb_writebacks: u64,
    pub efb_writeback_cpu_ns: u64,
    pub worker_batch_cpu_ns: u64,
    pub draws_encoded: u64,
    pub draw_render_passes: u64,
    pub pipeline_changes: u64,
    pub pipelines_created: u64,
    pub pipeline_create_cpu_ns: u64,
    pub shader_modules_created: u64,
    pub shader_create_cpu_ns: u64,
    pub bind_group_sets: u64,
    pub bind_groups_created: u64,
    pub bind_group_key_changes: u64,
    pub frame_uniform_changes: u64,
    pub draw_uniform_changes: u64,
    pub vertex_stride_changes: u64,
    pub potential_merged_draws: u64,
    pub viewport_changes: u64,
    pub scissor_changes: u64,
    pub draw_pass_encode_ns: u64,
    pub queue_submits: u64,
    pub command_buffers_submitted: u64,
    pub queue_submit_cpu_ns: u64,
}

/// One-way sink for GX actions. The emulator pushes actions here.
pub trait RenderSink: Send {
    /// Submit a single action.
    fn exec(&mut self, action: GxAction);

    fn peek_efb_depth(&mut self, _x: u32, _y: u32) -> u32 {
        0x00FF_FFFF
    }

    fn capture_efb_depth(&mut self) -> Option<Vec<u32>> {
        None
    }

    fn request_efb_depth_snapshot(&mut self) {
        self.exec(GxAction::RequestDepthSnapshot);
    }

    fn peek_efb_depth_snapshot(&mut self, _x: u32, _y: u32) -> u32 {
        0
    }

    fn flush_frame(&mut self) {
        self.exec(GxAction::FlushFrame);
    }

    fn exec_draw(&mut self, segment: DrawSegment, state: Option<DrawState>) {
        let mut draw = self.take_draw_data();
        draw.segments.clear();
        draw.segments.push(segment);
        draw.state = state;
        self.exec(GxAction::Draw(draw));
    }

    fn exec_draw_batch(&mut self, segments: &[DrawSegment], mut state: Option<DrawState>) {
        for &segment in segments {
            self.exec_draw(segment, state.take());
        }
    }

    fn vertex_scratch(&mut self) -> &mut Vec<DrawVertex>;

    /// Whether the sink can decode raw GX vertex streams on the GPU.
    fn wants_raw_vertices(&self) -> bool {
        false
    }

    /// Whether `key` can be decoded by this sink. Only queried when
    /// [`Self::wants_raw_vertices`] is true, and must agree with
    /// [`Self::exec_raw_draw_batch`].
    fn accepts_raw_vertices(&self, _key: &VertexDecodeKey) -> bool {
        false
    }

    /// Decode `raw` into vertices and submit the draw, skipping the CPU
    /// interpreter. `ram` is guest memory for indexed attributes. Returns
    /// false when the draw was not submitted and the CPU path must run.
    fn exec_raw_draw_batch(
        &mut self,
        _key: &VertexDecodeKey,
        _raw: &[u8],
        _ram: &crate::mmio::RamView<'_>,
        _xf: &[u32],
        _segments: &[DrawSegment],
        _state: Option<DrawState>,
    ) -> bool {
        false
    }

    fn inspect_draws(&mut self, _gx: &crate::flipper::gx::GraphicsProcessor, _segments: &[DrawSegment]) {}

    fn has_pending_efb_texture(&self, _addr: u32, _width: u32, _height: u32, _fmt: TextureFormat) -> bool {
        false
    }

    fn flush_efb_copies(&mut self, ram: &mut crate::mmio::RamViewMut<'_>) {
        let _ = ram;
    }

    /// Clear the embedded framebuffer back to a fresh (empty) state.
    fn reset_efb(&mut self) {}

    /// Acquire a `DrawData` box for the next draw call. The default impl
    /// allocates fresh. Real renderers override to recycle boxes that come
    /// back through [`Self::exec`] as `GxAction::Draw(box)`. The caller
    /// overwrites every field before issuing the action, so pool entries
    /// don't need to be reset.
    fn take_draw_data(&mut self) -> Box<DrawData> {
        Box::default()
    }

    /// Return a cheap, non-blocking snapshot of cumulative renderer metrics.
    fn render_stats(&self) -> RenderStats {
        RenderStats::default()
    }
}

/// Swallows every action. Used by headless runners (tinybench, tinytracer)
/// and as the default when no renderer is installed.
#[derive(Debug, Default)]
pub struct EmptyRenderSink {
    scratch: Vec<DrawVertex>,
}

impl RenderSink for EmptyRenderSink {
    fn exec(&mut self, _action: GxAction) {
        #[cfg(feature = "rendersink-blackbox")]
        std::hint::black_box(&_action);
        self.scratch.clear();
    }

    fn vertex_scratch(&mut self) -> &mut Vec<DrawVertex> {
        &mut self.scratch
    }
}
