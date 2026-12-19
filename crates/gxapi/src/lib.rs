//! Source-level GX API shim: packs hardware FIFO packets for recko's
//! `GraphicsProcessor`, mirroring the packing the C++ reference layer
//! emits (BP/XF/CP register writes, immediate-mode vertex streams).
//!
//! The shim owns the processor and a MEM1/MEM2-backed `Mmio`. Texture
//! and vertex-array addresses are physical addresses into that memory.
//! Callers drive frames with [`Gx::flush`], handing the packed FIFO to
//! the processor and any `RenderSink`.

use recko::flipper::gx::GraphicsProcessor;
use recko::flipper::gx::aurora::{CopyDst, Object, Packet, Palette, Texture};
use recko::host::RenderSink;
use recko::mmio::Mmio;
use recko::system::GC;

pub mod cabi;

pub use cabi::{
    recko_gx_copy_efb_to_texture, recko_gx_display_texture, recko_gx_efb_texture, recko_gx_has_external_device,
    recko_gx_require_external_device, recko_gx_set_efb_scale, recko_gx_set_external_device, recko_gx_set_output_size,
    recko_gx_set_viewport_fit_override, recko_gx_viewport_fit,
};

pub mod gx {
    pub const PERSPECTIVE: u32 = 0;
    pub const ORTHOGRAPHIC: u32 = 1;

    pub const NEVER: u32 = 0;
    pub const LESS: u32 = 1;
    pub const EQUAL: u32 = 2;
    pub const LEQUAL: u32 = 3;
    pub const GREATER: u32 = 4;
    pub const NEQUAL: u32 = 5;
    pub const GEQUAL: u32 = 6;
    pub const ALWAYS: u32 = 7;

    pub const AOP_AND: u32 = 0;
    pub const AOP_OR: u32 = 1;
    pub const AOP_XOR: u32 = 2;
    pub const AOP_XNOR: u32 = 3;

    pub const ZC_LINEAR: u32 = 0;
    pub const ZC_NEAR: u32 = 1;
    pub const ZC_MID: u32 = 2;
    pub const ZC_FAR: u32 = 3;

    pub const PF_RGB8_Z24: u32 = 0;
    pub const PF_RGBA6_Z24: u32 = 1;
    pub const PF_RGB565_Z16: u32 = 2;
    pub const PF_Z24: u32 = 3;
    pub const PF_Y8: u32 = 4;
    pub const PF_U8: u32 = 5;
    pub const PF_V8: u32 = 6;
    pub const PF_YUV420: u32 = 7;

    pub const QUADS: u32 = 0x80;
    pub const TRIANGLES: u32 = 0x90;
    pub const TRIANGLE_STRIP: u32 = 0x98;
    pub const TRIANGLE_FAN: u32 = 0xA0;
    pub const LINES: u32 = 0xA8;
    pub const LINE_STRIP: u32 = 0xB0;
    pub const POINTS: u32 = 0xB8;

    pub const VA_PNMTXIDX: u32 = 0;
    pub const VA_TEX0MTXIDX: u32 = 1;
    pub const VA_POS: u32 = 9;
    pub const VA_NRM: u32 = 10;
    pub const VA_CLR0: u32 = 11;
    pub const VA_CLR1: u32 = 12;
    pub const VA_TEX0: u32 = 13;
    pub const VA_NBT: u32 = 25;
    pub const VA_NULL: u32 = 0xFF;

    pub const NONE: u32 = 0;
    pub const DIRECT: u32 = 1;
    pub const INDEX8: u32 = 2;
    pub const INDEX16: u32 = 3;

    pub const POS_XY: u32 = 0;
    pub const POS_XYZ: u32 = 1;
    pub const NRM_XYZ: u32 = 0;
    pub const NRM_NBT: u32 = 1;
    pub const NRM_NBT3: u32 = 2;
    pub const CLR_RGB: u32 = 0;
    pub const CLR_RGBA: u32 = 1;
    pub const TEX_S: u32 = 0;
    pub const TEX_ST: u32 = 1;

    pub const U8: u32 = 0;
    pub const S8: u32 = 1;
    pub const U16: u32 = 2;
    pub const S16: u32 = 3;
    pub const F32: u32 = 4;
    pub const RGB565: u32 = 0;
    pub const RGB8: u32 = 1;
    pub const RGBX8: u32 = 2;
    pub const RGBA4: u32 = 3;
    pub const RGBA6: u32 = 4;
    pub const RGBA8: u32 = 5;

    pub const TF_I4: u32 = 0x0;
    pub const TF_I8: u32 = 0x1;
    pub const TF_IA4: u32 = 0x2;
    pub const TF_IA8: u32 = 0x3;
    pub const TF_RGB565: u32 = 0x4;
    pub const TF_RGB5A3: u32 = 0x5;
    pub const TF_RGBA8: u32 = 0x6;
    pub const TF_C4: u32 = 0x8;
    pub const TF_C8: u32 = 0x9;
    pub const TF_C14X2: u32 = 0xA;
    pub const TF_CMPR: u32 = 0xE;

    pub const CLAMP: u32 = 0;
    pub const REPEAT: u32 = 1;
    pub const MIRROR: u32 = 2;

    pub const NEAR: u32 = 0;
    pub const LINEAR: u32 = 1;
    pub const NEAR_MIP_NEAR: u32 = 2;
    pub const LIN_MIP_NEAR: u32 = 3;
    pub const NEAR_MIP_LIN: u32 = 4;
    pub const LIN_MIP_LIN: u32 = 5;

    pub const ANISO_1: u32 = 0;
    pub const ANISO_2: u32 = 1;
    pub const ANISO_4: u32 = 2;

    pub const TEXMAP_NULL: u32 = 0xFF;
    pub const TEX_DISABLE: u32 = 0x100;
    pub const TEXCOORD_NULL: u32 = 0xFF;

    pub const MODULATE: u32 = 0;
    pub const DECAL: u32 = 1;
    pub const BLEND: u32 = 2;
    pub const REPLACE: u32 = 3;
    pub const PASSCLR: u32 = 4;

    pub const MTX3X4: u32 = 0;
    pub const MTX2X4: u32 = 1;

    pub const TG_MTX3X4: u32 = 0;
    pub const TG_MTX2X4: u32 = 1;
    pub const TG_BUMP0: u32 = 2;
    pub const TG_SRTG: u32 = 10;

    pub const COLOR0: u32 = 0;
    pub const COLOR1: u32 = 1;
    pub const ALPHA0: u32 = 2;
    pub const ALPHA1: u32 = 3;
    pub const COLOR0A0: u32 = 4;
    pub const COLOR1A1: u32 = 5;
    pub const COLOR_ZERO: u32 = 6;
    pub const COLOR_NULL: u32 = 0xFF;
    pub const ALPHA_BUMP: u32 = 7;
    pub const ALPHA_BUMPN: u32 = 8;

    pub const TG_POS: u32 = 0;
    pub const TG_NRM: u32 = 1;
    pub const TG_BINRM: u32 = 2;
    pub const TG_TANGENT: u32 = 3;
    pub const TG_TEX0: u32 = 4;
    pub const TG_COLOR0: u32 = 19;
    pub const TG_COLOR1: u32 = 20;

    pub const BM_NONE: u32 = 0;
    pub const BM_BLEND: u32 = 1;
    pub const BM_LOGIC: u32 = 2;
    pub const BM_SUBTRACT: u32 = 3;

    pub const BL_ZERO: u32 = 0;
    pub const BL_ONE: u32 = 1;
    pub const BL_SRCCLR: u32 = 2;
    pub const BL_INVSRCCLR: u32 = 3;
    pub const BL_SRCALPHA: u32 = 4;
    pub const BL_INVSRCALPHA: u32 = 5;
    pub const BL_DSTALPHA: u32 = 6;
    pub const BL_INVDSTALPHA: u32 = 7;

    pub const LO_CLEAR: u32 = 0;
    pub const LO_AND: u32 = 1;
    pub const LO_COPY: u32 = 3;
    pub const LO_SET: u32 = 15;

    pub const TEVPREV: u32 = 0;
    pub const TEVREG0: u32 = 1;
    pub const TEVREG1: u32 = 2;
    pub const TEVREG2: u32 = 3;

    pub const DF_NONE: u32 = 0;
    pub const DF_SIGN: u32 = 1;
    pub const DF_CLAMP: u32 = 2;

    pub const SRC_REG: u32 = 0;
    pub const SRC_VTX: u32 = 1;

    pub const AF_SPEC: u32 = 0;
    pub const AF_SPOT: u32 = 1;
    pub const AF_NONE: u32 = 2;

    pub const SP_OFF: u32 = 0;
    pub const SP_FLAT: u32 = 1;
    pub const SP_COS: u32 = 2;
    pub const SP_COS2: u32 = 3;
    pub const SP_SHARP: u32 = 4;
    pub const SP_RING1: u32 = 5;
    pub const SP_RING2: u32 = 6;

    pub const DA_OFF: u32 = 0;
    pub const DA_GENTLE: u32 = 1;
    pub const DA_MEDIUM: u32 = 2;
    pub const DA_STEEP: u32 = 3;

    pub const CULL_NONE: u32 = 0;
    pub const CULL_FRONT: u32 = 1;
    pub const CULL_BACK: u32 = 2;
    pub const CULL_ALL: u32 = 3;

    pub const CH_RED: u32 = 0;
    pub const CH_GREEN: u32 = 1;
    pub const CH_BLUE: u32 = 2;
    pub const CH_ALPHA: u32 = 3;

    pub const FOG_NONE: u32 = 0;
    pub const FOG_PERSP_LIN: u32 = 2;
    pub const FOG_PERSP_EXP: u32 = 4;
    pub const FOG_PERSP_EXP2: u32 = 5;
    pub const FOG_PERSP_REVEXP: u32 = 6;
    pub const FOG_PERSP_REVEXP2: u32 = 7;
    pub const FOG_ORTHO_LIN: u32 = 10;
    pub const FOG_ORTHO_EXP: u32 = 12;
    pub const FOG_ORTHO_EXP2: u32 = 13;
    pub const FOG_ORTHO_REVEXP: u32 = 14;
    pub const FOG_ORTHO_REVEXP2: u32 = 15;

    pub const CC_CPREV: u32 = 0;
    pub const CC_APREV: u32 = 1;
    pub const CC_C0: u32 = 2;
    pub const CC_A0: u32 = 3;
    pub const CC_C1: u32 = 4;
    pub const CC_A1: u32 = 5;
    pub const CC_C2: u32 = 6;
    pub const CC_A2: u32 = 7;
    pub const CC_TEXC: u32 = 8;
    pub const CC_TEXA: u32 = 9;
    pub const CC_RASC: u32 = 10;
    pub const CC_RASA: u32 = 11;
    pub const CC_ONE: u32 = 12;
    pub const CC_HALF: u32 = 13;
    pub const CC_KONST: u32 = 14;
    pub const CC_ZERO: u32 = 15;

    pub const CA_APREV: u32 = 0;
    pub const CA_A0: u32 = 1;
    pub const CA_A1: u32 = 2;
    pub const CA_A2: u32 = 3;
    pub const CA_TEXA: u32 = 4;
    pub const CA_RASA: u32 = 5;
    pub const CA_KONST: u32 = 6;
    pub const CA_ZERO: u32 = 7;

    pub const TEV_ADD: u32 = 0;
    pub const TEV_SUB: u32 = 1;
    pub const TEV_COMP_R8_GT: u32 = 8;
    pub const TEV_COMP_R8_EQ: u32 = 9;
    pub const TEV_COMP_GR16_GT: u32 = 10;
    pub const TEV_COMP_GR16_EQ: u32 = 11;
    pub const TEV_COMP_BGR24_GT: u32 = 12;
    pub const TEV_COMP_BGR24_EQ: u32 = 13;
    pub const TEV_COMP_RGB8_GT: u32 = 14;
    pub const TEV_COMP_RGB8_EQ: u32 = 15;

    pub const TB_ZERO: u32 = 0;
    pub const TB_ADDHALF: u32 = 1;
    pub const TB_SUBHALF: u32 = 2;

    pub const CS_SCALE_1: u32 = 0;
    pub const CS_SCALE_2: u32 = 1;
    pub const CS_SCALE_4: u32 = 2;
    pub const CS_DIVIDE_2: u32 = 3;

    pub const KCSEL_8_8: u32 = 0x00;
    pub const KCSEL_7_8: u32 = 0x01;
    pub const KCSEL_6_8: u32 = 0x02;
    pub const KCSEL_5_8: u32 = 0x03;
    pub const KCSEL_4_8: u32 = 0x04;
    pub const KCSEL_3_8: u32 = 0x05;
    pub const KCSEL_2_8: u32 = 0x06;
    pub const KCSEL_1_8: u32 = 0x07;
    pub const KCSEL_K0: u32 = 0x0C;
    pub const KCSEL_K1: u32 = 0x0D;
    pub const KCSEL_K2: u32 = 0x0E;
    pub const KCSEL_K3: u32 = 0x0F;
    pub const KCSEL_K0_R: u32 = 0x10;
    pub const KCSEL_K0_G: u32 = 0x14;
    pub const KCSEL_K0_B: u32 = 0x18;
    pub const KCSEL_K0_A: u32 = 0x1C;

    pub const ITF_8: u32 = 0;
    pub const ITF_5: u32 = 1;
    pub const ITF_4: u32 = 2;
    pub const ITF_3: u32 = 3;

    pub const ITB_NONE: u32 = 0;
    pub const ITB_S: u32 = 1;
    pub const ITB_T: u32 = 2;
    pub const ITB_ST: u32 = 3;
    pub const ITB_U: u32 = 4;
    pub const ITB_SU: u32 = 5;
    pub const ITB_TU: u32 = 6;
    pub const ITB_STU: u32 = 7;

    pub const ITBA_OFF: u32 = 0;
    pub const ITBA_S: u32 = 1;
    pub const ITBA_T: u32 = 2;
    pub const ITBA_U: u32 = 3;

    pub const ITM_OFF: u32 = 0;
    pub const ITM_0: u32 = 1;
    pub const ITM_1: u32 = 2;
    pub const ITM_2: u32 = 3;
    pub const ITM_S0: u32 = 5;
    pub const ITM_T0: u32 = 9;

    pub const ITW_OFF: u32 = 0;
    pub const ITW_256: u32 = 1;
    pub const ITW_128: u32 = 2;
    pub const ITW_64: u32 = 3;
    pub const ITW_32: u32 = 4;
    pub const ITW_16: u32 = 5;
    pub const ITW_0: u32 = 6;

    pub const AUTO: u16 = 0xFFFF;
}

fn setf(reg: &mut u32, shift: u32, bits: u32, val: u32) {
    let mask = ((1u32 << bits) - 1) << shift;
    *reg = (*reg & !mask) | ((val << shift) & mask);
}

const TEX_MODE0_IDS: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0xA0, 0xA1, 0xA2, 0xA3];
const TEX_MODE1_IDS: [u8; 8] = [0x84, 0x85, 0x86, 0x87, 0xA4, 0xA5, 0xA6, 0xA7];
const TEX_IMAGE0_IDS: [u8; 8] = [0x88, 0x89, 0x8A, 0x8B, 0xA8, 0xA9, 0xAA, 0xAB];
const TEX_IMAGE1_IDS: [u8; 8] = [0x8C, 0x8D, 0x8E, 0x8F, 0xAC, 0xAD, 0xAE, 0xAF];
const TEX_IMAGE2_IDS: [u8; 8] = [0x90, 0x91, 0x92, 0x93, 0xB0, 0xB1, 0xB2, 0xB3];
const TEX_IMAGE3_IDS: [u8; 8] = [0x94, 0x95, 0x96, 0x97, 0xB4, 0xB5, 0xB6, 0xB7];
const TEX_TLUT_IDS: [u8; 8] = [0x98, 0x99, 0x9A, 0x9B, 0xB8, 0xB9, 0xBA, 0xBB];
const FILT_CONV: [u32; 6] = [0x00, 0x04, 0x01, 0x05, 0x02, 0x06];

#[derive(Clone, Copy, Default)]
#[repr(C, packed(4))]
pub struct TexObj {
    mode0: u32,
    mode1: u32,
    image0: u32,
    image3: u32,
    user_data: usize,
    data: usize,
    width: u32,
    height: u32,
    format: u32,
    tlut: u32,
    object: Object,
    flags: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C, packed(4))]
pub struct TlutObj {
    tlut: u32,
    load_tlut0: u32,
    num_entries: u16,
    #[cfg(target_pointer_width = "64")]
    padding: [u8; 6],
    data: usize,
    format: u32,
    object: Object,
    flags: u32,
}

const _: () = assert!(size_of::<TexObj>() <= 64 && size_of::<TlutObj>() <= 40);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct LightObj {
    pub color: [u8; 4],
    pub a0: f32,
    pub a1: f32,
    pub a2: f32,
    pub k0: f32,
    pub k1: f32,
    pub k2: f32,
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
}

impl Default for LightObj {
    fn default() -> Self {
        Self {
            px: 0.0,
            py: 0.0,
            pz: 0.0,
            nx: 0.0,
            ny: 0.0,
            nz: 0.0,
            color: [0, 0, 0, 255],
            a0: 1.0,
            a1: 0.0,
            a2: 0.0,
            k0: 1.0,
            k1: 0.0,
            k2: 0.0,
        }
    }
}

#[derive(Clone)]
struct Registers {
    bp: [u32; 256],
    proj_vec: [f32; 6],
    proj_type: u32,
    vp: [f32; 6],
    scissor: (u32, u32, u32, u32),
    mat_idx_a: u32,
    mat_idx_b: u32,
    vcd_lo: u32,
    vcd_hi: u32,
    has_nrms: bool,
    has_bi_nrms: bool,
    nrm_type: u32,
    vat: [[u32; 3]; 8],
    cp_shadow: [u32; 256],
    manual_scale: u8,
    scale_dirty: bool,
    tev_maps: [u8; 16],
    texture_sizes: [[u32; 2]; 8],
    save_context: bool,
}

impl Default for Registers {
    fn default() -> Self {
        Self {
            bp: [0; 256],
            proj_vec: [0.0; 6],
            proj_type: 0,
            vp: [0.0; 6],
            scissor: (0, 0, 0, 0),
            mat_idx_a: 0,
            mat_idx_b: 0,
            vcd_lo: 0,
            vcd_hi: 0,
            has_nrms: false,
            has_bi_nrms: false,
            nrm_type: 0,
            vat: [[1 << 30, 1 << 31, 0]; 8],
            cp_shadow: [0; 256],
            manual_scale: 0,
            scale_dirty: false,
            tev_maps: [0xFF; 16],
            texture_sizes: [[1; 2]; 8],
            save_context: true,
        }
    }
}

pub struct Gx {
    gp: GraphicsProcessor,
    mmio: Mmio<GC>,
    fifo: Vec<u8>,
    state: Registers,
    saved_state: Option<Box<Registers>>,
    begin_auto: Option<(usize, u8)>,
    draw_done_cb: Option<extern "C" fn()>,
    draw_sync_cb: Option<extern "C" fn(u16)>,
    capture: Option<Vec<u8>>,
    capture_ptr: usize,
    capture_capacity: usize,
    aliased_base: usize,
    copy_clamp: u32,
    restore_backend: bool,
    next_object_id: u32,
}

impl Gx {
    pub fn new() -> Self {
        let mut gx = Self::uninitialized();
        gx.initialize();
        gx
    }

    fn uninitialized() -> Self {
        Self {
            gp: GraphicsProcessor::new_hosted(),
            mmio: Mmio::new(),
            fifo: Vec::new(),
            state: Registers::default(),
            saved_state: None,
            begin_auto: None,
            draw_done_cb: None,
            draw_sync_cb: None,
            capture: None,
            capture_ptr: 0,
            capture_capacity: 0,
            aliased_base: 0,
            copy_clamp: 0,
            restore_backend: false,
            next_object_id: 1,
        }
    }

    fn initialize(&mut self) {
        self.state = Registers::default();
        self.saved_state = None;
        self.capture = None;
        self.begin_auto = None;
        for i in 0..8 {
            self.cp(0x80 + i, 1 << 31);
        }
        self.xf_reg(0x1000, 0x3f);
        self.xf_reg(0x1012, 1);
        self.bp_write_reg(0x58, 0xf);
        self.set_copy_clear([64, 64, 64, 255], 0xffffff);
        for i in 0..8 {
            self.set_tex_coord_gen(i, gx::TG_MTX2X4, gx::TG_TEX0 + i, 60);
            self.enable_tex_offsets(i, false, false);
        }
        self.set_num_tex_gens(1);
        self.clear_vtx_desc();
        self.invalidate_vtx_cache();
        self.set_line_width(6, 0);
        self.set_point_size(6, 0);
        let identity = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
        self.load_pos_mtx_imm(&identity, 0);
        self.load_nrm_mtx_imm(&identity, 0);
        self.set_current_mtx(0);
        self.load_tex_mtx_imm(&identity, 60, gx::MTX3X4);
        self.load_tex_mtx_imm(&identity, 125, gx::MTX3X4);
        self.set_viewport(0., 0., 640., 480., 0., 1.);
        self.set_co_planar(false);
        self.set_cull_mode(gx::CULL_BACK);
        self.set_clip_mode(0);
        self.set_scissor(0, 0, 640, 480);
        self.set_num_chans(0);
        for chan in [gx::COLOR0A0, gx::COLOR1A1] {
            self.set_chan_ctrl(chan, false, gx::SRC_REG, gx::SRC_VTX, 0, gx::DF_NONE, gx::AF_NONE);
            self.set_chan_amb_color(chan, [0; 4]);
            self.set_chan_mat_color(chan, [255; 4]);
        }
        self.set_num_tev_stages(1);
        self.set_tev_op(0, gx::REPLACE);
        self.set_alpha_compare(gx::ALWAYS, 0, gx::AOP_AND, gx::ALWAYS, 0);
        for stage in 0..16 {
            if stage < 8 {
                self.set_tev_order(stage, stage, stage, gx::COLOR0A0);
            } else {
                self.set_tev_order(stage, gx::TEXCOORD_NULL, gx::TEXMAP_NULL, gx::COLOR_NULL);
            }
            self.set_tev_k_color_sel(stage, gx::KCSEL_2_8);
            self.set_tev_k_alpha_sel(stage, gx::KCSEL_8_8);
            self.set_tev_swap_mode(stage, 0, 0);
            self.set_tev_direct(stage);
        }
        self.set_tev_swap_mode_table(0, 0, 1, 2, 3);
        for i in 0..3 {
            self.set_tev_swap_mode_table(i + 1, i, i, i, 3);
        }
        self.set_num_ind_stages(0);
        for i in 0..4 {
            self.set_ind_tex_coord_scale(i, 0, 0);
        }
        self.set_fog(gx::FOG_NONE, 0., 1., 0.1, 1., [0; 4]);
        self.set_fog_range_adj(false, 0, &[0; 10]);
        self.set_blend_mode(gx::BM_NONE, gx::BL_SRCALPHA, gx::BL_INVSRCALPHA, gx::LO_CLEAR);
        self.set_color_update(true);
        self.set_alpha_update(true);
        self.set_z_mode(true, gx::LEQUAL, true);
        self.set_z_comp_loc(true);
        self.set_dither(true);
        self.set_dst_alpha(false, 0);
        self.set_pixel_fmt(gx::PF_RGB8_Z24, 0);
        self.set_field_mask(true, true);
        self.set_field_mode(false, false);
        self.flush_tex_scales();
    }

    pub fn alias_mem1(&mut self, base: *mut u8, size: usize) {
        self.mmio.alias_mem1(base, size);
        self.aliased_base = base as usize;
    }

    pub fn reset_for_new_backend(&mut self) {
        self.gp.invalidate_all_textures();
        self.restore_backend = true;
    }

    pub fn set_line_width(&mut self, width: u8, offs: u32) {
        let reg = &mut self.state.bp[0x22];
        setf(reg, 0, 8, width as u32);
        setf(reg, 16, 3, offs);
        self.bp(0x22);
    }

    pub fn set_point_size(&mut self, point_size: u8, tex_offsets: u32) {
        let reg = &mut self.state.bp[0x22];
        setf(reg, 8, 8, point_size as u32);
        setf(reg, 19, 3, tex_offsets);
        self.bp(0x22);
    }

    pub fn enable_tex_offsets(&mut self, coord: u32, line_enable: bool, point_enable: bool) {
        let reg = (0x30 + coord * 2) as u8;
        let r = &mut self.state.bp[reg as usize];
        setf(r, 18, 1, line_enable as u32);
        setf(r, 19, 1, point_enable as u32);
        self.bp(reg);
    }

    pub fn mmio(&mut self) -> &mut Mmio<GC> {
        &mut self.mmio
    }

    /// Raw XF register memory, for GPU-side vertex processing tests.
    pub fn xf_memory(&self) -> &[u32] {
        self.gp.xf_memory()
    }

    pub fn flush(&mut self, sink: &mut dyn RenderSink) {
        if self.restore_backend {
            self.gp.restore_render_state(sink);
            self.restore_backend = false;
        }
        self.flush_fifo();
        self.gp.drain_fifo::<GC>(&mut self.mmio, sink);
    }

    fn out(&mut self) -> &mut Vec<u8> {
        if self.capture.is_some() {
            self.capture.as_mut().unwrap()
        } else {
            &mut self.fifo
        }
    }

    pub fn begin_display_list(&mut self) {
        self.begin_display_list_to(0, 0);
    }

    pub fn begin_display_list_to(&mut self, ptr: usize, capacity: usize) {
        self.flush_tex_scales();
        self.saved_state = self.state.save_context.then(|| Box::new(self.state.clone()));
        self.capture_ptr = ptr;
        self.capture_capacity = capacity;
        self.capture = Some(Vec::new());
    }

    pub fn end_display_list(&mut self) -> Vec<u8> {
        self.flush_tex_scales();
        let mut bytes = self.capture.take().unwrap_or_default();
        if let Some(state) = self.saved_state.take() {
            self.state = *state;
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        if self.capture_ptr != 0 {
            if bytes.len() > self.capture_capacity {
                bytes.clear();
            } else {
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.capture_ptr as *mut u8, bytes.len()) };
            }
            self.capture_ptr = 0;
            self.capture_capacity = 0;
        }
        bytes
    }

    fn w8(&mut self, v: u8) {
        self.out().push(v);
    }

    fn w16(&mut self, v: u16) {
        let b = v.to_be_bytes();
        self.out().extend_from_slice(&b);
    }

    fn w32(&mut self, v: u32) {
        let b = v.to_be_bytes();
        self.out().extend_from_slice(&b);
    }

    fn wf(&mut self, v: f32) {
        self.w32(v.to_bits());
    }

    fn bp(&mut self, reg: u8) {
        let val = self.state.bp[reg as usize];
        self.w8(0x61);
        self.w8(reg);
        let b = val.to_be_bytes();
        self.out().extend_from_slice(&b[1..]);
    }

    fn bp_field(&mut self, reg: u8, shift: u32, bits: u32, val: u32) {
        let cur = self.state.bp[reg as usize];
        let mut next = cur;
        setf(&mut next, shift, bits, val);
        self.state.bp[reg as usize] = next;
        self.bp(reg);
    }

    fn cp(&mut self, reg: u8, val: u32) {
        self.state.cp_shadow[reg as usize] = val;
        self.w8(0x08);
        self.w8(reg);
        self.w32(val);
    }

    fn xf(&mut self, addr: u16, values: &[u32]) {
        self.w8(0x10);
        self.w16((values.len() - 1) as u16);
        self.w16(addr);
        for v in values {
            self.w32(*v);
        }
    }

    fn xf_f(&mut self, addr: u16, values: &[f32]) {
        self.w8(0x10);
        self.w16((values.len() - 1) as u16);
        self.w16(addr);
        for v in values {
            self.wf(*v);
        }
    }

    fn xf_reg(&mut self, addr: u16, val: u32) {
        self.xf(addr, &[val]);
    }

    fn write_gen_mode(&mut self) {
        self.state.scale_dirty = true;
        self.bp(0x00);
    }

    fn write_mat_idx(&mut self) {
        self.xf_reg(0x1018, self.state.mat_idx_a);
        self.xf_reg(0x1019, self.state.mat_idx_b);
    }

    pub fn set_projection(&mut self, mtx: &[[f32; 4]; 4], proj_type: u32) {
        let ortho = proj_type == gx::ORTHOGRAPHIC;
        self.state.proj_vec = [
            mtx[0][0],
            if ortho { mtx[0][3] } else { mtx[0][2] },
            mtx[1][1],
            if ortho { mtx[1][3] } else { mtx[1][2] },
            mtx[2][2],
            mtx[2][3],
        ];
        self.state.proj_type = proj_type;
        let mut vals: Vec<u32> = self.state.proj_vec.iter().map(|v| v.to_bits()).collect();
        vals.push(proj_type);
        self.xf(0x1020, &vals);
    }

    pub fn set_projectionv(&mut self, p: &[f32; 7]) {
        self.state.proj_type = if p[0] == 0.0 { gx::PERSPECTIVE } else { gx::ORTHOGRAPHIC };
        self.state.proj_vec = [p[1], p[2], p[3], p[4], p[5], p[6]];
        let mut vals: Vec<u32> = self.state.proj_vec.iter().map(|v| v.to_bits()).collect();
        vals.push(self.state.proj_type);
        self.xf(0x1020, &vals);
    }

    pub fn get_projectionv(&self, p: &mut [f32; 7]) {
        p[0] = if self.state.proj_type == gx::PERSPECTIVE { 0.0 } else { 1.0 };
        p[1..7].copy_from_slice(&self.state.proj_vec);
    }

    pub fn load_pos_mtx_imm(&mut self, mtx: &[f32; 12], id: u32) {
        self.xf_f((id * 4) as u16, mtx);
    }

    pub fn load_nrm_mtx_imm(&mut self, mtx: &[f32; 12], id: u32) {
        let vals = [mtx[0], mtx[1], mtx[2], mtx[4], mtx[5], mtx[6], mtx[8], mtx[9], mtx[10]];
        self.xf_f((0x400 + id * 3) as u16, &vals);
    }

    pub fn load_tex_mtx_imm(&mut self, mtx: &[f32; 12], id: u32, mtx_type: u32) {
        let (addr, count): (u16, usize) = if id >= 64 {
            (((id - 64) * 4 + 0x500) as u16, 12)
        } else if mtx_type == gx::MTX2X4 {
            ((id * 4) as u16, 8)
        } else {
            ((id * 4) as u16, 12)
        };
        self.xf_f(addr, &mtx[..count]);
    }

    pub fn set_current_mtx(&mut self, id: u32) {
        setf(&mut self.state.mat_idx_a, 0, 6, id);
        self.write_mat_idx();
    }

    pub fn load_indx(&mut self, cmd: u8, index: u16, descriptor: u16) {
        self.w8(cmd);
        self.w16(index);
        self.w16(descriptor);
    }

    pub fn load_nrm_mtx_indx(&mut self, index: u16, id: u32) {
        self.load_indx(0x28, index, 0x8000 | (id as u16 * 3));
    }

    pub fn load_tex_mtx_indx(&mut self, index: u16, id: u32) {
        let addr = if id >= 64 { 0x500 + (id - 64) * 4 } else { id * 4 };
        self.load_indx(0x30, index, 0xb000 | addr as u16);
    }

    pub fn set_viewport(&mut self, left: f32, top: f32, width: f32, height: f32, near: f32, far: f32) {
        self.state.vp = [left, top, width, height, near, far];
        let sx = width / 2.0;
        let sy = -height / 2.0;
        let sz = 1.6777215e7 * (far - near);
        let ox = 342.0 + left + width / 2.0;
        let oy = 342.0 + top + height / 2.0;
        let oz = 1.6777215e7 * far;
        self.xf_f(0x101A, &[sx, sy, sz, ox, oy, oz]);
    }

    pub fn set_viewport_jitter(
        &mut self,
        left: f32,
        top: f32,
        width: f32,
        height: f32,
        near: f32,
        far: f32,
        field: u32,
    ) {
        let top = if field == 0 { top - 0.5 } else { top };
        self.set_viewport(left, top, width, height, near, far);
    }

    pub fn get_viewportv(&self, vp: &mut [f32; 6]) {
        vp.copy_from_slice(&self.state.vp);
    }

    pub fn set_scissor(&mut self, left: u32, top: u32, width: u32, height: u32) {
        self.state.scissor = (left, top, width, height);
        let tp = top + 342;
        let lf = left + 342;
        let bm = tp + height.saturating_sub(1);
        let rt = lf + width.saturating_sub(1);
        let mut r0 = 0u32;
        setf(&mut r0, 0, 11, tp);
        setf(&mut r0, 12, 11, lf);
        self.state.bp[0x20] = r0;
        let mut r1 = 0u32;
        setf(&mut r1, 0, 11, bm);
        setf(&mut r1, 12, 11, rt);
        self.state.bp[0x21] = r1;
        self.bp(0x20);
        self.bp(0x21);
    }

    pub fn get_scissor(&self) -> (u32, u32, u32, u32) {
        self.state.scissor
    }

    pub fn set_clip_mode(&mut self, mode: u32) {
        self.xf_reg(0x1005, mode);
    }

    pub fn set_num_chans(&mut self, num: u8) {
        setf(&mut self.state.bp[0x00], 4, 3, num as u32);
        self.write_gen_mode();
        self.xf_reg(0x1009, num as u32);
    }

    pub fn set_num_tex_gens(&mut self, num: u8) {
        setf(&mut self.state.bp[0x00], 0, 4, num as u32);
        self.write_gen_mode();
        self.xf_reg(0x103F, num as u32);
    }

    pub fn set_num_tev_stages(&mut self, num: u8) {
        setf(&mut self.state.bp[0x00], 10, 4, num.saturating_sub(1) as u32);
        self.write_gen_mode();
    }

    pub fn set_num_ind_stages(&mut self, num: u8) {
        setf(&mut self.state.bp[0x00], 16, 3, num as u32);
        self.write_gen_mode();
    }

    pub fn set_cull_mode(&mut self, mode: u32) {
        let hw = match mode {
            gx::CULL_FRONT => gx::CULL_BACK,
            gx::CULL_BACK => gx::CULL_FRONT,
            other => other,
        };
        setf(&mut self.state.bp[0x00], 14, 2, hw);
        self.write_gen_mode();
    }

    pub fn set_co_planar(&mut self, enable: bool) {
        setf(&mut self.state.bp[0x00], 19, 1, enable as u32);
        self.write_gen_mode();
    }

    pub fn set_chan_amb_color(&mut self, id: u32, color: [u8; 4]) {
        let packed = pack_color(color);
        if id == gx::COLOR0A0 || id == gx::COLOR1A1 {
            let base = if id == gx::COLOR0A0 { 0x100A } else { 0x100B };
            self.xf_reg(base, packed);
            return;
        }
        let addr = if id == gx::COLOR0 || id == gx::ALPHA0 {
            0x100A
        } else {
            0x100B
        };
        self.xf_reg(addr, packed);
    }

    pub fn set_chan_mat_color(&mut self, id: u32, color: [u8; 4]) {
        let packed = pack_color(color);
        if id == gx::COLOR0A0 || id == gx::COLOR1A1 {
            let base = if id == gx::COLOR0A0 { 0x100C } else { 0x100D };
            self.xf_reg(base, packed);
            return;
        }
        let addr = if id == gx::COLOR0 || id == gx::ALPHA0 {
            0x100C
        } else {
            0x100D
        };
        self.xf_reg(addr, packed);
    }

    pub fn set_chan_ctrl(
        &mut self,
        id: u32,
        lighting: bool,
        amb_src: u32,
        mat_src: u32,
        light_state: u32,
        diff_fn: u32,
        attn_fn: u32,
    ) {
        if id == gx::COLOR0A0 || id == gx::COLOR1A1 {
            let (a, b) = if id == gx::COLOR0A0 {
                (gx::COLOR0, gx::ALPHA0)
            } else {
                (gx::COLOR1, gx::ALPHA1)
            };
            self.set_chan_ctrl(a, lighting, amb_src, mat_src, light_state, diff_fn, attn_fn);
            self.set_chan_ctrl(b, lighting, amb_src, mat_src, light_state, diff_fn, attn_fn);
            return;
        }
        let mut reg = 0u32;
        setf(&mut reg, 0, 1, mat_src);
        setf(&mut reg, 1, 1, lighting as u32);
        setf(&mut reg, 2, 4, light_state & 0xF);
        setf(&mut reg, 6, 1, amb_src);
        setf(
            &mut reg,
            7,
            2,
            if attn_fn == gx::AF_SPEC { gx::DF_NONE } else { diff_fn },
        );
        setf(&mut reg, 9, 1, (attn_fn != gx::AF_NONE) as u32);
        setf(&mut reg, 10, 1, (attn_fn != gx::AF_SPEC) as u32);
        setf(&mut reg, 11, 4, (light_state >> 4) & 0xF);
        self.xf_reg((0x100E + id) as u16, reg);
    }

    pub fn init_light_attn(&self, light: &mut LightObj, a0: f32, a1: f32, a2: f32, k0: f32, k1: f32, k2: f32) {
        light.a0 = a0;
        light.a1 = a1;
        light.a2 = a2;
        light.k0 = k0;
        light.k1 = k1;
        light.k2 = k2;
    }

    pub fn init_light_attn_a(&self, light: &mut LightObj, a0: f32, a1: f32, a2: f32) {
        light.a0 = a0;
        light.a1 = a1;
        light.a2 = a2;
    }

    pub fn init_light_attn_k(&self, light: &mut LightObj, k0: f32, k1: f32, k2: f32) {
        light.k0 = k0;
        light.k1 = k1;
        light.k2 = k2;
    }

    pub fn init_light_spot(&self, light: &mut LightObj, cutoff: f32, spot_fn: u32) {
        let spot_fn = if cutoff <= 0.0 || cutoff > 90.0 {
            gx::SP_OFF
        } else {
            spot_fn
        };
        let cr = (cutoff * std::f32::consts::PI / 180.0).cos();
        let (a0, a1, a2) = match spot_fn {
            gx::SP_FLAT => (-1000.0 * cr, 1000.0, 0.0),
            gx::SP_COS => {
                let d = 1.0 - cr;
                (-cr / d, 1.0 / d, 0.0)
            }
            gx::SP_COS2 => {
                let d = 1.0 - cr;
                (0.0, 1.0 / d, 1.0 / d)
            }
            gx::SP_SHARP => {
                let d = (1.0 - cr) * (1.0 - cr);
                (cr * (cr - 2.0), 2.0 / d, -1.0 / d)
            }
            gx::SP_RING1 => {
                let d = (1.0 - cr) * (1.0 - cr);
                (4.0 * cr / d, 4.0 * (1.0 + cr) / d, -4.0 / d)
            }
            gx::SP_RING2 => {
                let d = (1.0 - cr) * (1.0 - cr);
                (1.0 - 2.0 * cr * cr / d, 4.0 * (1.0 + cr) / d, -4.0 / d)
            }
            _ => (1.0, 0.0, 0.0),
        };
        light.a0 = a0;
        light.a1 = a1;
        light.a2 = a2;
    }

    pub fn init_light_dist_attn(&self, light: &mut LightObj, ref_dist: f32, ref_bright: f32, dist_fn: u32) {
        let dist_fn = if ref_dist < 0.0 || ref_bright < 0.0 || ref_bright >= 1.0 {
            gx::DA_OFF
        } else {
            dist_fn
        };
        let (k0, k1, k2) = match dist_fn {
            gx::DA_GENTLE => (1.0, (1.0 - ref_bright) / (ref_bright * ref_dist), 0.0),
            gx::DA_MEDIUM => {
                let v = (1.0 - ref_bright) / (ref_bright * ref_dist);
                (1.0, 0.5 * v, 0.5 * v / ref_dist)
            }
            gx::DA_STEEP => (1.0, 0.0, (1.0 - ref_bright) / (ref_bright * ref_dist * ref_dist)),
            _ => (1.0, 0.0, 0.0),
        };
        light.k0 = k0;
        light.k1 = k1;
        light.k2 = k2;
    }

    pub fn init_light_pos(&self, light: &mut LightObj, x: f32, y: f32, z: f32) {
        light.px = x;
        light.py = y;
        light.pz = z;
    }

    pub fn init_light_dir(&self, light: &mut LightObj, nx: f32, ny: f32, nz: f32) {
        light.nx = -nx;
        light.ny = -ny;
        light.nz = -nz;
    }

    pub fn init_light_color(&self, light: &mut LightObj, color: [u8; 4]) {
        light.color = color;
    }

    pub fn init_specular_dir(&self, light: &mut LightObj, nx: f32, ny: f32, nz: f32) {
        const LARGE: f32 = 100000.0;
        let (hx, hy, hz) = (-nx, -ny, -nz + 1.0);
        let sq = hx * hx + hy * hy + hz * hz;
        let mag = if sq != 0.0 { 1.0 / sq.sqrt() } else { 0.0 };
        light.px = nx * LARGE;
        light.py = ny * LARGE;
        light.pz = nz * LARGE;
        light.nx = hx * mag;
        light.ny = hy * mag;
        light.nz = hz * mag;
    }

    pub fn init_specular_dir_ha(&self, light: &mut LightObj, nx: f32, ny: f32, nz: f32, hx: f32, hy: f32, hz: f32) {
        const LARGE: f32 = 100000.0;
        light.px = nx * LARGE;
        light.py = ny * LARGE;
        light.pz = nz * LARGE;
        light.nx = hx;
        light.ny = hy;
        light.nz = hz;
    }

    pub fn load_light_obj_imm(&mut self, light: &LightObj, id: u32) {
        let idx = id.trailing_zeros();
        let addr = (0x600 + idx * 0x10) as u16;
        self.xf(
            addr,
            &[
                0,
                0,
                0,
                pack_color(light.color),
                light.a0.to_bits(),
                light.a1.to_bits(),
                light.a2.to_bits(),
                light.k0.to_bits(),
                light.k1.to_bits(),
                light.k2.to_bits(),
                light.px.to_bits(),
                light.py.to_bits(),
                light.pz.to_bits(),
                light.nx.to_bits(),
                light.ny.to_bits(),
                light.nz.to_bits(),
            ],
        );
    }

    pub fn set_blend_mode(&mut self, mode: u32, src: u32, dst: u32, op: u32) {
        let reg = &mut self.state.bp[0x41];
        setf(reg, 0, 1, (mode == gx::BM_BLEND || mode == gx::BM_SUBTRACT) as u32);
        setf(reg, 11, 1, (mode == gx::BM_SUBTRACT) as u32);
        setf(reg, 1, 1, (mode == gx::BM_LOGIC) as u32);
        setf(reg, 12, 4, op);
        setf(reg, 8, 3, src);
        setf(reg, 5, 3, dst);
        self.bp(0x41);
    }

    pub fn set_color_update(&mut self, enabled: bool) {
        self.bp_field(0x41, 3, 1, enabled as u32);
    }

    pub fn set_alpha_update(&mut self, enabled: bool) {
        self.bp_field(0x41, 4, 1, enabled as u32);
    }

    pub fn set_dither(&mut self, enabled: bool) {
        self.bp_field(0x41, 2, 1, enabled as u32);
    }

    pub fn set_z_mode(&mut self, compare_enable: bool, func: u32, update_enable: bool) {
        let reg = &mut self.state.bp[0x40];
        setf(reg, 0, 1, compare_enable as u32);
        setf(reg, 1, 3, func);
        setf(reg, 4, 1, update_enable as u32);
        self.bp(0x40);
    }

    pub fn set_z_comp_loc(&mut self, before_tex: bool) {
        self.bp_field(0x43, 6, 1, before_tex as u32);
    }

    pub fn set_pixel_fmt(&mut self, pix_fmt: u32, z_fmt: u32) {
        let hw = match pix_fmt {
            gx::PF_RGB8_Z24 => 0,
            gx::PF_RGBA6_Z24 => 1,
            gx::PF_RGB565_Z16 => 2,
            gx::PF_Z24 => 3,
            gx::PF_Y8 | gx::PF_U8 | gx::PF_V8 => 4,
            _ => 5,
        };
        let reg = &mut self.state.bp[0x43];
        setf(reg, 0, 3, hw);
        setf(reg, 3, 3, z_fmt);
        self.bp(0x43);
        setf(&mut self.state.bp[0x00], 9, 1, (pix_fmt == gx::PF_RGB565_Z16) as u32);
        self.write_gen_mode();
        if hw == 4 {
            self.bp_field(0x42, 9, 2, (pix_fmt.wrapping_sub(gx::PF_Y8)) & 0x3);
        }
    }

    pub fn set_dst_alpha(&mut self, enabled: bool, value: u8) {
        let reg = &mut self.state.bp[0x42];
        setf(reg, 0, 8, value as u32);
        setf(reg, 8, 1, enabled as u32);
        self.bp(0x42);
    }

    pub fn set_field_mask(&mut self, odd_mask: bool, even_mask: bool) {
        let mut reg = 0u32;
        setf(&mut reg, 0, 1, even_mask as u32);
        setf(&mut reg, 1, 1, odd_mask as u32);
        self.state.bp[0x44] = reg;
        self.bp(0x44);
    }

    pub fn set_field_mode(&mut self, field_mode: bool, half_aspect: bool) {
        setf(&mut self.state.bp[0x00], 22, 1, half_aspect as u32);
        self.write_gen_mode();
        self.state.bp[0x68] = field_mode as u32;
        self.bp(0x68);
    }

    pub fn set_alpha_compare(&mut self, comp0: u32, ref0: u8, op: u32, comp1: u32, ref1: u8) {
        let mut reg = 0u32;
        setf(&mut reg, 0, 8, ref0 as u32);
        setf(&mut reg, 8, 8, ref1 as u32);
        setf(&mut reg, 16, 3, comp0);
        setf(&mut reg, 19, 3, comp1);
        setf(&mut reg, 22, 2, op);
        self.state.bp[0xF3] = reg;
        self.bp(0xF3);
    }

    pub fn set_fog(&mut self, fog_type: u32, start_z: f32, end_z: f32, near_z: f32, far_z: f32, color: [u8; 4]) {
        let ortho = fog_type & 0x08 != 0;
        let (a, b_raw, b_scale, c) = if ortho {
            if far_z == near_z || end_z == start_z {
                (0.0, 0, 0, 0.0)
            } else {
                let s = 1.0 / (end_z - start_z);
                (s * (far_z - near_z), 0, 0, s * (start_z - near_z))
            }
        } else {
            let (a_coeff, b_coeff, c_coeff) = if far_z == near_z || end_z == start_z {
                (0.0, 0.5, 0.0)
            } else {
                (
                    (far_z * near_z) / ((far_z - near_z) * (end_z - start_z)),
                    far_z / (far_z - near_z),
                    start_z / (end_z - start_z),
                )
            };
            let mut mantissa = b_coeff;
            let mut exp: i32 = 0;
            while mantissa > 1.0 {
                mantissa *= 0.5;
                exp += 1;
            }
            while mantissa > 0.0 && mantissa < 0.5 {
                mantissa *= 2.0;
                exp -= 1;
            }
            (
                a_coeff / ((1u32 << (exp + 1)) as f32),
                (8.388638e6 * mantissa) as u32,
                (exp + 1) as u32,
                c_coeff,
            )
        };
        let a_hex = a.to_bits();
        let c_hex = c.to_bits();
        let mut fog0 = 0u32;
        setf(&mut fog0, 0, 11, (a_hex >> 12) & 0x7FF);
        setf(&mut fog0, 11, 8, (a_hex >> 23) & 0xFF);
        setf(&mut fog0, 19, 1, a_hex >> 31);
        setf(&mut fog0, 24, 8, 0xEE);
        let mut fog1 = 0u32;
        setf(&mut fog1, 0, 24, b_raw);
        setf(&mut fog1, 24, 8, 0xEF);
        let mut fog2 = 0u32;
        setf(&mut fog2, 0, 5, b_scale);
        setf(&mut fog2, 24, 8, 0xF0);
        let mut fog3 = 0u32;
        setf(&mut fog3, 0, 11, (c_hex >> 12) & 0x7FF);
        setf(&mut fog3, 11, 8, (c_hex >> 23) & 0xFF);
        setf(&mut fog3, 19, 1, c_hex >> 31);
        setf(&mut fog3, 20, 1, ortho as u32);
        setf(&mut fog3, 21, 3, fog_type & 0x07);
        setf(&mut fog3, 24, 8, 0xF1);
        self.bp_write_raw(fog0);
        self.bp_write_raw(fog1);
        self.bp_write_raw(fog2);
        self.bp_write_raw(fog3);
        self.bp_write_raw(0xF2_00_0000 | ((color[0] as u32) << 16) | ((color[1] as u32) << 8) | color[2] as u32);
    }

    fn bp_write_raw(&mut self, value_with_idx: u32) {
        let reg = (value_with_idx >> 24) as u8;
        self.state.bp[reg as usize] = value_with_idx & 0x00FF_FFFF;
        self.w8(0x61);
        let b = value_with_idx.to_be_bytes();
        self.out().extend_from_slice(&b);
    }

    pub fn set_fog_color(&mut self, color: [u8; 4]) {
        self.bp_write_raw(0xF2_00_0000 | ((color[0] as u32) << 16) | ((color[1] as u32) << 8) | color[2] as u32);
    }

    pub fn set_fog_range_adj(&mut self, enable: bool, center: u16, table: &[u16; 10]) {
        if enable {
            for i in (0..10).step_by(2) {
                let mut reg = 0u32;
                setf(&mut reg, 0, 12, table[i] as u32);
                setf(&mut reg, 12, 12, table[i + 1] as u32);
                setf(&mut reg, 24, 8, ((i >> 1) as u32) + 0xE9);
                self.bp_write_raw(reg);
            }
        }
        let mut reg = 0u32;
        setf(&mut reg, 0, 10, (center as u32) + 342);
        setf(&mut reg, 10, 1, enable as u32);
        setf(&mut reg, 24, 8, 0xE8);
        self.bp_write_raw(reg);
    }

    pub fn set_tev_color_in(&mut self, stage: u32, a: u32, b: u32, c: u32, d: u32) {
        let reg = 0xC0 + stage * 2;
        let Some(r) = self.state.bp.get_mut(reg as usize) else {
            return;
        };
        setf(r, 12, 4, a);
        setf(r, 8, 4, b);
        setf(r, 4, 4, c);
        setf(r, 0, 4, d);
        self.bp(reg as u8);
    }

    pub fn set_tev_alpha_in(&mut self, stage: u32, a: u32, b: u32, c: u32, d: u32) {
        let reg = 0xC1 + stage * 2;
        let Some(r) = self.state.bp.get_mut(reg as usize) else {
            return;
        };
        setf(r, 13, 3, a);
        setf(r, 10, 3, b);
        setf(r, 7, 3, c);
        setf(r, 4, 3, d);
        self.bp(reg as u8);
    }

    fn tev_op(&mut self, stage: u32, alpha: bool, op: u32, bias: u32, scale: u32, clamp: bool, out: u32) {
        let reg = if alpha { 0xC1 + stage * 2 } else { 0xC0 + stage * 2 };
        let Some(r) = self.state.bp.get_mut(reg as usize) else {
            return;
        };
        setf(r, 18, 1, op & 1);
        if op <= 1 {
            setf(r, 20, 2, scale);
            setf(r, 16, 2, bias);
        } else {
            setf(r, 20, 2, (op >> 1) & 3);
            setf(r, 16, 2, 3);
        }
        setf(r, 19, 1, clamp as u32);
        setf(r, 22, 2, out);
        self.bp(reg as u8);
    }

    pub fn set_tev_color_op(&mut self, stage: u32, op: u32, bias: u32, scale: u32, clamp: bool, out: u32) {
        self.tev_op(stage, false, op, bias, scale, clamp, out);
    }

    pub fn set_tev_alpha_op(&mut self, stage: u32, op: u32, bias: u32, scale: u32, clamp: bool, out: u32) {
        self.tev_op(stage, true, op, bias, scale, clamp, out);
    }

    pub fn set_tev_op(&mut self, stage: u32, mode: u32) {
        let (ic, ia) = if stage == 0 {
            (gx::CC_RASC, gx::CA_RASA)
        } else {
            (gx::CC_CPREV, gx::CA_APREV)
        };
        match mode {
            gx::MODULATE => {
                self.set_tev_color_in(stage, gx::CC_ZERO, gx::CC_TEXC, ic, gx::CC_ZERO);
                self.set_tev_alpha_in(stage, gx::CA_ZERO, gx::CA_TEXA, ia, gx::CA_ZERO);
            }
            gx::DECAL => {
                self.set_tev_color_in(stage, ic, gx::CC_TEXC, gx::CC_TEXA, gx::CC_ZERO);
                self.set_tev_alpha_in(stage, gx::CA_ZERO, gx::CA_ZERO, gx::CA_ZERO, ia);
            }
            gx::BLEND => {
                self.set_tev_color_in(stage, ic, gx::CC_ONE, gx::CC_TEXC, gx::CC_ZERO);
                self.set_tev_alpha_in(stage, gx::CA_ZERO, gx::CA_TEXA, ia, gx::CA_ZERO);
            }
            gx::REPLACE => {
                self.set_tev_color_in(stage, gx::CC_ZERO, gx::CC_ZERO, gx::CC_ZERO, gx::CC_TEXC);
                self.set_tev_alpha_in(stage, gx::CA_ZERO, gx::CA_ZERO, gx::CA_ZERO, gx::CA_TEXA);
            }
            _ => {
                self.set_tev_color_in(stage, gx::CC_ZERO, gx::CC_ZERO, gx::CC_ZERO, ic);
                self.set_tev_alpha_in(stage, gx::CA_ZERO, gx::CA_ZERO, gx::CA_ZERO, ia);
            }
        }
        self.set_tev_color_op(stage, gx::TEV_ADD, gx::TB_ZERO, gx::CS_SCALE_1, true, gx::TEVPREV);
        self.set_tev_alpha_op(stage, gx::TEV_ADD, gx::TB_ZERO, gx::CS_SCALE_1, true, gx::TEVPREV);
    }

    pub fn set_tev_color(&mut self, id: u32, color: [u16; 4]) {
        let mut ra = 0u32;
        setf(&mut ra, 0, 11, color[0] as u32);
        setf(&mut ra, 12, 11, color[3] as u32);
        let Some(slot) = self.state.bp.get_mut(0xE0 + id as usize * 2) else {
            return;
        };
        *slot = ra;
        self.bp((0xE0 + id * 2) as u8);
        let mut bg = 0u32;
        setf(&mut bg, 0, 11, color[2] as u32);
        setf(&mut bg, 12, 11, color[1] as u32);
        self.state.bp[0xE1 + id as usize * 2] = bg;
        self.bp((0xE1 + id * 2) as u8);
    }

    pub fn set_tev_color_s10(&mut self, id: u32, color: [i16; 4]) {
        self.set_tev_color(
            id,
            [
                (color[0] & 0x7FF) as u16,
                (color[1] & 0x7FF) as u16,
                (color[2] & 0x7FF) as u16,
                (color[3] & 0x7FF) as u16,
            ],
        );
    }

    pub fn set_tev_k_color(&mut self, id: u32, color: [u8; 4]) {
        let mut ra = 0u32;
        setf(&mut ra, 0, 8, color[0] as u32);
        setf(&mut ra, 12, 8, color[3] as u32);
        setf(&mut ra, 20, 4, 8);
        let Some(slot) = self.state.bp.get_mut(0xE0 + id as usize * 2) else {
            return;
        };
        *slot = ra;
        self.bp((0xE0 + id * 2) as u8);
        let mut bg = 0u32;
        setf(&mut bg, 0, 8, color[2] as u32);
        setf(&mut bg, 12, 8, color[1] as u32);
        setf(&mut bg, 20, 4, 8);
        self.state.bp[0xE1 + id as usize * 2] = bg;
        self.bp((0xE1 + id * 2) as u8);
    }

    pub fn set_tev_k_color_sel(&mut self, stage: u32, sel: u32) {
        let reg = 0xF6 + (stage / 2);
        if stage & 1 == 1 {
            self.bp_field(reg as u8, 14, 5, sel);
        } else {
            self.bp_field(reg as u8, 4, 5, sel);
        }
    }

    pub fn set_tev_k_alpha_sel(&mut self, stage: u32, sel: u32) {
        let reg = 0xF6 + (stage / 2);
        if stage & 1 == 1 {
            self.bp_field(reg as u8, 19, 5, sel);
        } else {
            self.bp_field(reg as u8, 9, 5, sel);
        }
    }

    pub fn set_tev_swap_mode(&mut self, stage: u32, ras_sel: u32, tex_sel: u32) {
        let reg = 0xC1 + stage * 2;
        let Some(r) = self.state.bp.get_mut(reg as usize) else {
            return;
        };
        setf(r, 0, 2, ras_sel);
        setf(r, 2, 2, tex_sel);
        self.bp(reg as u8);
    }

    pub fn set_tev_swap_mode_table(&mut self, id: u32, red: u32, green: u32, blue: u32, alpha: u32) {
        let r0 = (0xF6 + id * 2) as u8;
        let Some(reg) = self.state.bp.get_mut(r0 as usize) else {
            return;
        };
        setf(reg, 0, 2, red);
        setf(reg, 2, 2, green);
        self.bp(r0);
        let r1 = r0 + 1;
        let reg = &mut self.state.bp[r1 as usize];
        setf(reg, 0, 2, blue);
        setf(reg, 2, 2, alpha);
        self.bp(r1);
    }

    pub fn set_tev_order(&mut self, stage: u32, coord: u32, map: u32, chan: u32) {
        const C2R: [u32; 9] = [0, 1, 0, 1, 0, 1, 7, 5, 6];
        let Some(map_slot) = self.state.tev_maps.get_mut(stage as usize) else {
            return;
        };
        *map_slot = map as u8;
        self.state.scale_dirty = true;
        let tmap = if map & !0x100 >= 8 { 0 } else { map & !0x100 };
        let tcoord = if coord >= 8 { 0 } else { coord };
        let chan_hw = if chan == gx::COLOR_NULL {
            7
        } else {
            C2R.get(chan as usize).copied().unwrap_or(0)
        };
        let reg = (0x28 + stage / 2) as u8;
        let tenable = (map != gx::TEXMAP_NULL && (map & 0x100) == 0) as u32;
        let r = &mut self.state.bp[reg as usize];
        if stage & 1 == 1 {
            setf(r, 12, 3, tmap);
            setf(r, 15, 3, tcoord);
            setf(r, 19, 3, chan_hw);
            setf(r, 18, 1, tenable);
        } else {
            setf(r, 0, 3, tmap);
            setf(r, 3, 3, tcoord);
            setf(r, 7, 3, chan_hw);
            setf(r, 6, 1, tenable);
        }
        self.bp(reg);
    }

    pub fn set_tev_indirect(
        &mut self,
        tev_stage: u32,
        ind_stage: u32,
        fmt: u32,
        bias_sel: u32,
        alpha_sel: u32,
        matrix_sel: u32,
        wrap_s: u32,
        wrap_t: u32,
        ind_lod: bool,
        add_prev: bool,
    ) {
        let reg = (0x10 + tev_stage) as u8;
        let r = &mut self.state.bp[reg as usize];
        setf(r, 0, 2, ind_stage);
        setf(r, 2, 2, fmt);
        setf(r, 4, 3, bias_sel);
        setf(r, 7, 3, alpha_sel);
        setf(r, 9, 4, matrix_sel);
        setf(r, 13, 3, wrap_s);
        setf(r, 16, 3, wrap_t);
        setf(r, 19, 1, ind_lod as u32);
        setf(r, 20, 1, add_prev as u32);
        self.bp(reg);
    }

    pub fn set_tev_direct(&mut self, stage: u32) {
        self.set_tev_indirect(
            stage,
            0,
            gx::ITF_8,
            gx::ITB_NONE,
            gx::ITBA_OFF,
            gx::ITM_OFF,
            gx::ITW_OFF,
            gx::ITW_OFF,
            false,
            false,
        );
    }

    pub fn set_ind_tex_order(&mut self, ind_stage: u32, coord: u32, map: u32) {
        self.state.scale_dirty = true;
        let reg = 0x27u8;
        let base = ind_stage * 6;
        let r = &mut self.state.bp[reg as usize];
        setf(r, base, 3, map);
        setf(r, base + 3, 3, coord);
        self.bp(reg);
    }

    pub fn set_ind_tex_coord_scale(&mut self, ind_stage: u32, scale_s: u32, scale_t: u32) {
        let reg = if ind_stage < 2 { 0x25u8 } else { 0x26u8 };
        let base = (ind_stage % 2) * 8;
        let r = &mut self.state.bp[reg as usize];
        setf(r, base, 4, scale_s);
        setf(r, base + 4, 4, scale_t);
        self.bp(reg);
    }

    pub fn set_ind_tex_mtx(&mut self, id: u32, mtx: &[f32; 6], scale_exp: i32) {
        let adj = scale_exp + 17;
        let idx = id.saturating_sub(1);
        let cols: [(usize, usize, u32); 3] = [
            (0, 3, (adj & 3) as u32),
            (1, 4, ((adj >> 2) & 3) as u32),
            (2, 5, ((adj >> 4) & 3) as u32),
        ];
        for (i, (a, b, sh)) in cols.iter().enumerate() {
            let reg = (0x06 + idx * 3 + i as u32) as u8;
            let mut r = 0u32;
            setf(&mut r, 0, 11, ((mtx[*a] * 1024.0) as i32 & 0x7FF) as u32);
            setf(&mut r, 11, 11, ((mtx[*b] * 1024.0) as i32 & 0x7FF) as u32);
            setf(&mut r, 22, 2, *sh);
            self.state.bp[reg as usize] = r;
            self.bp(reg);
        }
    }

    pub fn set_z_texture(&mut self, _op: u32, _fmt: u32, _bias: u32) {}

    pub fn set_tex_coord_gen(&mut self, dst: u32, func: u32, src: u32, mtx: u32) {
        self.set_tex_coord_gen2(dst, func, src, mtx, false, 125);
    }

    pub fn set_tex_coord_gen2(&mut self, dst: u32, func: u32, src: u32, mtx: u32, normalize: bool, post_mtx: u32) {
        let (row, form) = match src {
            gx::TG_POS => (0, 1),
            gx::TG_NRM => (1, 1),
            gx::TG_BINRM => (3, 1),
            gx::TG_TANGENT => (4, 1),
            gx::TG_COLOR0 | gx::TG_COLOR1 => (2, 0),
            s if (4..=11).contains(&s) => (5 + (s - 4), 0),
            _ => (5, 0),
        };
        let mut reg = 0u32;
        match func {
            gx::TG_MTX2X4 => {
                setf(&mut reg, 2, 1, form);
                setf(&mut reg, 7, 5, row);
            }
            gx::TG_MTX3X4 => {
                setf(&mut reg, 1, 1, 1);
                setf(&mut reg, 2, 1, form);
                setf(&mut reg, 7, 5, row);
            }
            gx::TG_SRTG => {
                setf(&mut reg, 2, 1, form);
                setf(&mut reg, 4, 3, if src == gx::TG_COLOR0 { 2 } else { 3 });
                setf(&mut reg, 7, 5, 2);
            }
            2..=9 => {
                setf(&mut reg, 2, 1, form);
                setf(&mut reg, 4, 3, 1);
                setf(&mut reg, 7, 5, row);
                setf(&mut reg, 12, 3, src.saturating_sub(12));
                setf(&mut reg, 15, 3, func - 2);
            }
            _ => {}
        }
        self.xf_reg((0x1040 + dst) as u16, reg);
        let mut post = 0u32;
        setf(&mut post, 0, 6, post_mtx.saturating_sub(64));
        setf(&mut post, 8, 1, normalize as u32);
        self.xf_reg((0x1050 + dst) as u16, post);
        match dst {
            0 => setf(&mut self.state.mat_idx_a, 6, 6, mtx),
            1 => setf(&mut self.state.mat_idx_a, 12, 6, mtx),
            2 => setf(&mut self.state.mat_idx_a, 18, 6, mtx),
            3 => setf(&mut self.state.mat_idx_a, 24, 6, mtx),
            4 => setf(&mut self.state.mat_idx_b, 0, 6, mtx),
            5 => setf(&mut self.state.mat_idx_b, 6, 6, mtx),
            6 => setf(&mut self.state.mat_idx_b, 12, 6, mtx),
            _ => setf(&mut self.state.mat_idx_b, 18, 6, mtx),
        }
        self.write_mat_idx();
    }

    fn mem1_ptr(&self, offset: u32) -> usize {
        self.mmio.ram.as_ptr().wrapping_add(offset as usize) as usize
    }

    fn next_object(&mut self) -> Object {
        let id = self.next_object_id;
        self.next_object_id = id.wrapping_add(1).max(1);
        Object { id, version: 1 }
    }

    fn texobj_common(
        &mut self,
        data: usize,
        width: u16,
        height: u16,
        format: u32,
        wrap_s: u32,
        wrap_t: u32,
        mipmap: bool,
        tlut: Option<u32>,
    ) -> TexObj {
        let mut obj = TexObj {
            data,
            width: width.into(),
            height: height.into(),
            format,
            tlut: tlut.unwrap_or(0),
            object: self.next_object(),
            flags: if tlut.is_some() { 0 } else { 2 },
            ..Default::default()
        };
        setf(&mut obj.mode0, 0, 2, wrap_s);
        setf(&mut obj.mode0, 2, 2, wrap_t);
        setf(&mut obj.mode0, 4, 1, 1);
        if mipmap {
            obj.flags |= 1;
            obj.mode0 = (obj.mode0 & !0xE0) | 0xC0;
            let max_dim = width.max(height).max(1) as u32;
            let lmax = 16 * (31 - max_dim.leading_zeros());
            setf(&mut obj.mode1, 8, 8, lmax);
        } else {
            obj.mode0 = (obj.mode0 & !0xE0) | 0x80;
        }
        setf(&mut obj.image0, 0, 10, width.wrapping_sub(1) as u32);
        setf(&mut obj.image0, 10, 10, height.wrapping_sub(1) as u32);
        setf(&mut obj.image0, 20, 4, format & 0xF);
        obj
    }

    pub fn init_tex_obj(
        &mut self,
        obj: &mut TexObj,
        addr: u32,
        width: u16,
        height: u16,
        format: u32,
        wrap_s: u32,
        wrap_t: u32,
        mipmap: bool,
    ) {
        *obj = self.texobj_common(self.mem1_ptr(addr), width, height, format, wrap_s, wrap_t, mipmap, None);
    }

    pub fn init_tex_obj_ci(
        &mut self,
        obj: &mut TexObj,
        addr: u32,
        width: u16,
        height: u16,
        format: u32,
        wrap_s: u32,
        wrap_t: u32,
        mipmap: bool,
        tlut: u32,
    ) {
        *obj = self.texobj_common(self.mem1_ptr(addr), width, height, format, wrap_s, wrap_t, mipmap, Some(tlut));
    }

    pub fn init_tex_obj_lod(
        &mut self,
        obj: &mut TexObj,
        min_filt: u32,
        mag_filt: u32,
        min_lod: f32,
        max_lod: f32,
        lod_bias: f32,
        bias_clamp: bool,
        edge_lod: bool,
        max_aniso: u32,
    ) {
        let bias = ((lod_bias.clamp(-4.0, 3.99) * 32.0) as i32) as u8;
        setf(&mut obj.mode0, 9, 8, bias as u32);
        setf(&mut obj.mode0, 4, 1, (mag_filt == gx::LINEAR) as u32);
        setf(&mut obj.mode0, 5, 3, FILT_CONV[(min_filt.min(5)) as usize]);
        setf(&mut obj.mode0, 8, 1, (!edge_lod) as u32);
        obj.mode0 &= !0x0002_0000;
        obj.mode0 &= !0x0004_0000;
        setf(&mut obj.mode0, 19, 2, max_aniso);
        setf(&mut obj.mode0, 21, 1, bias_clamp as u32);
        setf(&mut obj.mode1, 0, 8, (min_lod.clamp(0.0, 10.0) * 16.0) as u32);
        setf(&mut obj.mode1, 8, 8, (max_lod.clamp(0.0, 10.0) * 16.0) as u32);
    }

    pub fn init_tex_obj_data(&mut self, obj: &mut TexObj, addr: u32) {
        obj.data = self.mem1_ptr(addr);
        obj.object.version = obj.object.version.wrapping_add(1);
    }

    pub fn init_tex_obj_wrap_mode(&mut self, obj: &mut TexObj, wrap_s: u32, wrap_t: u32) {
        setf(&mut obj.mode0, 0, 2, wrap_s);
        setf(&mut obj.mode0, 2, 2, wrap_t);
    }

    pub fn init_tex_obj_tlut(&mut self, obj: &mut TexObj, tlut: u32) {
        obj.tlut = tlut;
    }

    pub fn init_tex_obj_filter(&mut self, obj: &mut TexObj, min_filt: u32, mag_filt: u32) {
        setf(&mut obj.mode0, 5, 3, FILT_CONV[(min_filt.min(5)) as usize]);
        setf(&mut obj.mode0, 4, 1, (mag_filt == gx::LINEAR) as u32);
    }

    pub fn init_tex_obj_max_lod(&mut self, obj: &mut TexObj, max_lod: f32) {
        setf(&mut obj.mode1, 8, 8, (max_lod.clamp(0.0, 10.0) * 16.0) as u32);
    }

    pub fn init_tex_obj_min_lod(&mut self, obj: &mut TexObj, min_lod: f32) {
        setf(&mut obj.mode1, 0, 8, (min_lod.clamp(0.0, 10.0) * 16.0) as u32);
    }

    pub fn init_tex_obj_lod_bias(&mut self, obj: &mut TexObj, lod_bias: f32) {
        setf(&mut obj.mode0, 9, 8, (((lod_bias.clamp(-4.0, 3.99) * 32.0) as i32) as u8) as u32);
    }

    pub fn init_tex_obj_bias_clamp(&mut self, obj: &mut TexObj, bias_clamp: bool) {
        setf(&mut obj.mode0, 21, 1, bias_clamp as u32);
    }

    pub fn init_tex_obj_edge_lod(&mut self, obj: &mut TexObj, edge_lod: bool) {
        setf(&mut obj.mode0, 8, 1, (!edge_lod) as u32);
    }

    pub fn init_tex_obj_max_aniso(&mut self, obj: &mut TexObj, max_aniso: u32) {
        setf(&mut obj.mode0, 19, 2, max_aniso);
    }

    pub fn load_tex_obj(&mut self, obj: &TexObj, map: u32) {
        let map = (map.min(7)) as usize;
        self.state.texture_sizes[map] = [obj.width, obj.height];
        self.bp_write_reg(TEX_MODE0_IDS[map], obj.mode0);
        self.bp_write_reg(TEX_MODE1_IDS[map], obj.mode1);
        self.bp_write_reg(TEX_IMAGE0_IDS[map], obj.image0);
        self.bp_write_reg(TEX_IMAGE1_IDS[map], 0);
        self.bp_write_reg(TEX_IMAGE2_IDS[map], 0);
        self.bp_write_reg(TEX_IMAGE3_IDS[map], obj.image3);
        if obj.flags & 2 == 0 {
            self.bp_write_reg(TEX_TLUT_IDS[map], obj.tlut & 0x3ff);
        }
        self.state.scale_dirty = true;
        Packet::LoadTexture(map as u8, Texture {
            data: obj.data as u64,
            width: obj.width,
            height: obj.height,
            format: obj.format,
            tlut: obj.tlut,
            mipmap: obj.flags & 1 != 0,
            object: obj.object,
        }).write(self.out());
    }

    fn bp_write_reg(&mut self, reg: u8, val24: u32) {
        self.state.bp[reg as usize] = val24 & 0x00FF_FFFF;
        self.w8(0x61);
        self.w8(reg);
        let b = (val24 & 0xFF_FFFF).to_be_bytes();
        self.out().extend_from_slice(&b[1..]);
    }

    pub fn get_tex_obj_width(&self, obj: &TexObj) -> u16 {
        obj.width as u16
    }

    pub fn get_tex_obj_height(&self, obj: &TexObj) -> u16 {
        obj.height as u16
    }

    pub fn get_tex_obj_wrap_s(&self, obj: &TexObj) -> u32 {
        obj.mode0 & 3
    }

    pub fn get_tex_obj_wrap_t(&self, obj: &TexObj) -> u32 {
        (obj.mode0 >> 2) & 3
    }

    pub fn get_tex_obj_tlut(&self, obj: &TexObj) -> u32 {
        obj.tlut
    }

    pub fn destroy_tex_obj(&mut self, obj: &mut TexObj) {
        if obj.object.id != 0 {
            Packet::DestroyTexture(std::mem::take(&mut obj.object.id)).write(self.out());
        }
    }

    pub fn get_tex_buffer_size(width_in: u16, height_in: u16, fmt: u32, mips: bool, max_lod_in: u8) -> u32 {
        let (shift_x, shift_y): (i32, i32) = match fmt {
            0x00 | 0x08 | 0x0E | 0x20 | 0x30 => (3, 3),
            0x01 | 0x02 | 0x09 | 0x11 | 0x22 | 0x27 | 0x28 | 0x29 | 0x2A | 0x39 | 0x3A => (3, 2),
            _ => (2, 2),
        };
        let bit_size: u32 = if fmt == gx::TF_RGBA8 || fmt == 0x16 { 64 } else { 32 };
        let mut width = width_in as u32;
        let mut height = height_in as u32;
        let mut buf_len = 0u32;
        for _ in 0..if mips { max_lod_in } else { 1 } {
            let tile_x = (width + (1 << shift_x) - 1) >> shift_x;
            let tile_y = (height + (1 << shift_y) - 1) >> shift_y;
            buf_len += bit_size * tile_x * tile_y;
            if width == 1 && height == 1 {
                break;
            }
            width = (width / 2).max(1);
            height = (height / 2).max(1);
        }
        buf_len
    }

    pub fn init_tlut_obj(&mut self, obj: &mut TlutObj, addr: u32, format: u32, entries: u16) {
        *obj = self.tlut_obj(self.mem1_ptr(addr), format, entries);
    }

    fn tlut_obj(&mut self, data: usize, format: u32, entries: u16) -> TlutObj {
        TlutObj {
            tlut: (format & 3) << 10,
            load_tlut0: 0x6400_0000,
            data,
            format,
            num_entries: entries,
            object: self.next_object(),
            ..Default::default()
        }
    }

    pub fn init_tlut_obj_data(&mut self, obj: &mut TlutObj, addr: u32) {
        obj.data = self.mem1_ptr(addr);
        obj.object.version = obj.object.version.wrapping_add(1);
    }

    pub fn load_tlut(&mut self, obj: &TlutObj, idx: u32) {
        self.bp_write_reg(0x64, obj.load_tlut0);
        self.bp_write_reg(0x65, (idx & 0x3ff) | (((obj.num_entries.wrapping_sub(1) as u32) & 0x3ff) << 10));
        Packet::LoadPalette(idx as u8, Palette {
            data: obj.data as u64,
            format: obj.format,
            entries: obj.num_entries,
            object: obj.object,
        }).write(self.out());
    }

    pub fn destroy_tlut_obj(&mut self, obj: &mut TlutObj) {
        if obj.object.id != 0 {
            Packet::DestroyPalette(std::mem::take(&mut obj.object.id)).write(self.out());
        }
    }

    pub fn invalidate_all_textures_only(&mut self) {
        self.gp.invalidate_texture_hashes();
    }

    pub fn invalidate_tex_all(&mut self, sink: &mut dyn RenderSink) {
        self.flush(sink);
        self.gp.invalidate_texture_hashes();
    }

    pub fn invalidate_tex_region(&mut self, addr: u32, size: u32, sink: &mut dyn RenderSink) {
        self.flush(sink);
        let end = addr.saturating_add(size.max(1));
        let overlaps = |start: u32, len: u64| (start as u64) < end as u64 && (addr as u64) < start as u64 + len;
        for (slot, tex) in self.gp.cur_textures.iter().enumerate() {
            if let Some(tex) = tex {
                let len = (tex.width as u64) * (tex.height as u64) * 4;
                if overlaps(tex.ram_addr as u32, len) {
                    self.gp.tex_dirty |= 1 << slot;
                }
            }
        }
        self.gp.texture_hashes.retain(|key, hash| {
            let (w, h, fmt, levels) = hash.layout;
            let len = recko::flipper::gx::texture::mip_data_size(w, h, fmt, levels) as u64;
            !overlaps(key.ram_addr, len)
        });
        sink.exec(recko::host::GxAction::InvalidateTexRegion { addr, len: size.max(1) });
    }

    pub fn set_tex_coord_scale_manually(&mut self, coord: u32, enable: bool, ss: u16, ts: u16) {
        if coord >= 8 {
            return;
        }
        if enable {
            self.state.manual_scale |= 1 << coord;
            let r0 = (0x30 + coord * 2) as u8;
            self.bp_field(r0, 0, 16, ss.wrapping_sub(1) as u32);
            self.bp_field(r0 + 1, 0, 16, ts.wrapping_sub(1) as u32);
        } else {
            self.state.manual_scale &= !(1 << coord);
            self.state.scale_dirty = true;
        }
    }

    fn set_tex_coord_flags(&mut self, coord: u32, bit: u32, s: bool, t: bool) {
        if coord >= 8 {
            return;
        }
        for (axis, flag) in [s, t].into_iter().enumerate() {
            let reg = 0x30 + coord as usize * 2 + axis;
            setf(&mut self.state.bp[reg], bit, 1, flag as u32);
            if self.state.manual_scale & (1 << coord) != 0 {
                self.bp(reg as u8);
            }
        }
    }

    fn flush_tex_scales(&mut self) {
        if !std::mem::take(&mut self.state.scale_dirty) || self.state.manual_scale == 0xff {
            return;
        }
        let gen_mode = self.state.bp[0];
        let mut maps = [None; 8];
        for i in 0..((gen_mode >> 16) & 7).min(4) {
            let order = self.state.bp[0x27] >> (6 * i);
            maps[((order >> 3) & 7) as usize] = Some((order & 7) as usize);
        }
        for i in 0..=((gen_mode as usize >> 10) & 15) {
            let map = self.state.tev_maps[i];
            if map < 8 {
                let order = self.state.bp[0x28 + i / 2] >> ((i % 2) * 12);
                maps[((order >> 3) & 7) as usize] = Some(map as usize);
            }
        }
        for (coord, map) in maps.into_iter().enumerate() {
            let Some(map) = map else { continue };
            if self.state.manual_scale & (1 << coord) != 0 {
                continue;
            }
            let mode = self.state.bp[TEX_MODE0_IDS[map] as usize];
            for axis in 0..2 {
                let size = self.state.texture_sizes[map][axis].saturating_sub(1);
                let bias = ((mode >> (axis * 2)) & 3 == 1) as u32;
                self.bp_field((0x30 + coord * 2 + axis) as u8, 0, 17, size | (bias << 16));
            }
        }
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) {
        self.out().extend_from_slice(bytes);
    }

    pub fn tex_coord_2s8(&mut self, s: i8, t: i8) {
        self.w8(s as u8);
        self.w8(t as u8);
    }

    pub fn set_copy_filter(&mut self, aa: u8, pattern: *const u8, vf: u8, filter: *const u8) {
        if aa != 0 && !pattern.is_null() {
            let p = unsafe { std::slice::from_raw_parts(pattern, 24) };
            for i in 0..4u8 {
                let mut v = 0u32;
                for j in 0..6 {
                    v |= ((p[i as usize * 6 + j] as u32) & 0xF) << (j * 4);
                }
                self.bp_write_reg(1 + i, v);
            }
        } else {
            for i in 0..4u8 {
                self.bp_write_reg(1 + i, 0x666666);
            }
        }
        let (coeff0, coeff1) = if vf != 0 && !filter.is_null() {
            let f = unsafe { std::slice::from_raw_parts(filter, 7) };
            (
                (f[0] as u32 & 0x3F)
                    | ((f[1] as u32 & 0x3F) << 6)
                    | ((f[2] as u32 & 0x3F) << 12)
                    | ((f[3] as u32 & 0x3F) << 18),
                (f[4] as u32 & 0x3F) | ((f[5] as u32 & 0x3F) << 6) | ((f[6] as u32 & 0x3F) << 12),
            )
        } else {
            ((21u32 << 12) | (22u32 << 18), 21u32)
        };
        self.bp_write_reg(0x53, coeff0);
        self.bp_write_reg(0x54, coeff1);
    }

    pub fn set_copy_clear(&mut self, color: [u8; 4], clear_z: u32) {
        self.bp_write_reg(0x4F, color[0] as u32 | ((color[3] as u32) << 8));
        self.bp_write_reg(0x50, color[2] as u32 | ((color[1] as u32) << 8));
        self.bp_write_reg(0x51, clear_z & 0xFF_FFFF);
    }

    pub fn set_tex_copy_src(&mut self, left: u16, top: u16, wd: u16, ht: u16) {
        Packet::CopySrc([left.into(), top.into(), wd.into(), ht.into()]).write(self.out());
    }

    pub fn set_tex_copy_dst(&mut self, wd: u16, ht: u16, format: u32, mipmap: bool) {
        Packet::CopyDst(CopyDst { width: wd.into(), height: ht.into(), format, mipmap }).write(self.out());
    }

    pub fn set_copy_clamp(&mut self, clamp: u32) {
        self.copy_clamp = clamp & 3;
    }

    pub fn copy_tex(&mut self, dest: u32, clear: bool) {
        self.copy_tex_host(self.mem1_ptr(dest), clear);
    }

    fn copy_tex_host(&mut self, dest: usize, clear: bool) {
        Packet::CopyDest(dest as u64).write(self.out());
        self.bp_write_reg(0x52, ((clear as u32) << 11) | self.copy_clamp);
    }

    pub fn copy_disp(&mut self, _dest: u32, _clear: bool) {}

    pub fn set_vtx_desc(&mut self, attr: u32, attr_type: u32) {
        self.vcd_set(attr, attr_type);
        let nrm = if self.state.has_nrms || self.state.has_bi_nrms {
            self.state.nrm_type
        } else {
            0
        };
        setf(&mut self.state.vcd_lo, 11, 2, nrm);
        self.cp(0x50, self.state.vcd_lo);
        self.cp(0x60, self.state.vcd_hi);
    }

    fn vcd_set(&mut self, attr: u32, attr_type: u32) {
        match attr {
            0..=8 => setf(&mut self.state.vcd_lo, attr, 1, attr_type),
            gx::VA_POS => setf(&mut self.state.vcd_lo, 9, 2, attr_type),
            gx::VA_NRM => {
                self.state.has_nrms = attr_type != 0;
                if attr_type != gx::NONE {
                    self.state.nrm_type = attr_type;
                }
            }
            gx::VA_NBT => {
                self.state.has_bi_nrms = attr_type != 0;
                if attr_type != gx::NONE {
                    self.state.nrm_type = attr_type;
                }
            }
            gx::VA_CLR0 => setf(&mut self.state.vcd_lo, 13, 2, attr_type),
            gx::VA_CLR1 => setf(&mut self.state.vcd_lo, 15, 2, attr_type),
            13..=20 => {
                let i = attr - gx::VA_TEX0;
                setf(&mut self.state.vcd_hi, i * 2, 2, attr_type);
            }
            _ => {}
        }
    }

    pub fn clear_vtx_desc(&mut self) {
        self.state.vcd_lo = gx::DIRECT << 9;
        self.state.vcd_hi = 0;
        self.state.has_nrms = false;
        self.state.has_bi_nrms = false;
        self.cp(0x50, self.state.vcd_lo);
        self.cp(0x60, 0);
    }

    pub fn set_vtx_attr_fmt(&mut self, fmt: u32, attr: u32, cnt: u32, comp_type: u32, frac: u8) {
        let f = fmt.min(7) as usize;
        let mut a = self.state.vat[f][0];
        let mut b = self.state.vat[f][1];
        let mut c = self.state.vat[f][2];
        match attr {
            gx::VA_POS => {
                setf(&mut a, 0, 1, cnt);
                setf(&mut a, 1, 3, comp_type);
                setf(&mut a, 4, 5, frac as u32);
            }
            gx::VA_NRM | gx::VA_NBT => {
                setf(&mut a, 10, 3, comp_type);
                if cnt == gx::NRM_NBT3 {
                    setf(&mut a, 9, 1, 1);
                    setf(&mut a, 31, 1, 1);
                } else {
                    setf(&mut a, 9, 1, cnt);
                    setf(&mut a, 31, 1, 0);
                }
            }
            gx::VA_CLR0 => {
                setf(&mut a, 13, 1, cnt);
                setf(&mut a, 14, 3, comp_type);
            }
            gx::VA_CLR1 => {
                setf(&mut a, 17, 1, cnt);
                setf(&mut a, 18, 3, comp_type);
            }
            gx::VA_TEX0 => {
                setf(&mut a, 21, 1, cnt);
                setf(&mut a, 22, 3, comp_type);
                setf(&mut a, 25, 5, frac as u32);
            }
            14 => {
                setf(&mut b, 0, 1, cnt);
                setf(&mut b, 1, 3, comp_type);
                setf(&mut b, 4, 5, frac as u32);
            }
            15 => {
                setf(&mut b, 9, 1, cnt);
                setf(&mut b, 10, 3, comp_type);
                setf(&mut b, 13, 5, frac as u32);
            }
            16 => {
                setf(&mut b, 18, 1, cnt);
                setf(&mut b, 19, 3, comp_type);
                setf(&mut b, 22, 5, frac as u32);
            }
            17 => {
                setf(&mut b, 27, 1, cnt);
                setf(&mut b, 28, 3, comp_type);
                setf(&mut c, 0, 5, frac as u32);
            }
            18 => {
                setf(&mut c, 5, 1, cnt);
                setf(&mut c, 6, 3, comp_type);
                setf(&mut c, 9, 5, frac as u32);
            }
            19 => {
                setf(&mut c, 14, 1, cnt);
                setf(&mut c, 15, 3, comp_type);
                setf(&mut c, 18, 5, frac as u32);
            }
            20 => {
                setf(&mut c, 23, 1, cnt);
                setf(&mut c, 24, 3, comp_type);
                setf(&mut c, 27, 5, frac as u32);
            }
            _ => {}
        }
        self.state.vat[f] = [a, b, c];
        self.cp((0x70 + f) as u8, a);
        self.cp((0x80 + f) as u8, b);
        self.cp((0x90 + f) as u8, c);
    }

    pub fn get_vtx_desc(&self, attr: u32) -> u32 {
        let lo = self.state.vcd_lo;
        match attr {
            0 => lo & 1,
            1..=8 => (lo >> attr) & 1,
            gx::VA_POS => (lo >> 9) & 3,
            gx::VA_NRM => {
                if self.state.has_nrms || self.state.has_bi_nrms {
                    self.state.nrm_type
                } else {
                    (lo >> 11) & 3
                }
            }
            gx::VA_CLR0 => (lo >> 13) & 3,
            gx::VA_CLR1 => (lo >> 15) & 3,
            13..=20 => (self.state.vcd_hi >> ((attr - 13) * 2)) & 3,
            gx::VA_NBT => {
                if self.state.has_bi_nrms {
                    self.state.nrm_type
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    pub fn get_vtx_attr_fmt(&self, fmt: u32, attr: u32) -> (u32, u32, u8) {
        let [a, b, c] = self.state.vat[(fmt.min(7)) as usize];
        let field = |reg: u32, shift: u32, bits: u32| (reg >> shift) & ((1 << bits) - 1);
        match attr {
            gx::VA_POS => (field(a, 0, 1), field(a, 1, 3), field(a, 4, 5) as u8),
            gx::VA_NRM | gx::VA_NBT => (
                if a >> 31 & 1 != 0 {
                    gx::NRM_NBT3
                } else {
                    field(a, 9, 1)
                },
                field(a, 10, 3),
                0,
            ),
            gx::VA_CLR0 => (field(a, 13, 1), field(a, 14, 3), 0),
            gx::VA_CLR1 => (field(a, 17, 1), field(a, 18, 3), 0),
            gx::VA_TEX0 => (field(a, 21, 1), field(a, 22, 3), field(a, 25, 5) as u8),
            14 => (field(b, 0, 1), field(b, 1, 3), field(b, 4, 5) as u8),
            15 => (field(b, 9, 1), field(b, 10, 3), field(b, 13, 5) as u8),
            16 => (field(b, 18, 1), field(b, 19, 3), field(b, 22, 5) as u8),
            17 => (field(b, 27, 1), field(b, 28, 3), field(c, 0, 5) as u8),
            18 => (field(c, 5, 1), field(c, 6, 3), field(c, 9, 5) as u8),
            19 => (field(c, 14, 1), field(c, 15, 3), field(c, 18, 5) as u8),
            20 => (field(c, 23, 1), field(c, 24, 3), field(c, 27, 5) as u8),
            _ => (0, 0, 0),
        }
    }

    pub fn set_tex_coord_scale_manually_all(&mut self, enable: bool) {
        self.state.manual_scale = if enable { 0xff } else { 0 };
        self.state.scale_dirty = true;
    }

    pub fn set_array(&mut self, attr: u32, host_addr: u64, size: u32, stride: u32, little_endian: bool) {
        let attr = if attr == gx::VA_NBT { gx::VA_NRM } else { attr };
        let cp_idx = (attr.saturating_sub(gx::VA_POS)) as u8;
        self.w8(0x50);
        self.w16(0x10 + cp_idx as u16);
        self.out().extend_from_slice(&host_addr.to_be_bytes());
        self.w32(size);
        self.w8(little_endian as u8);
        self.cp((0xB0 + cp_idx) as u8, stride);
    }

    pub fn set_array_host(&mut self, attr: u32, raw: usize, size: u32, stride: u32, little_endian: bool) {
        self.set_array(attr, raw as u64, size, stride, little_endian);
    }

    pub fn create_frame_buffer(&mut self, width: u32, height: u32) {
        self.w8(0x50);
        self.w16(0x0039);
        self.w32(width);
        self.w32(height);
    }

    pub fn restore_frame_buffer(&mut self) {
        self.w8(0x50);
        self.w16(0x003A);
    }

    pub fn destroy_copy_tex(&mut self, raw: usize) {
        Packet::DestroyCopy(raw as u64).write(self.out());
    }

    pub fn begin(&mut self, primitive: u32, fmt: u32, nverts: u16) {
        self.flush_tex_scales();
        let cmd = (primitive as u8) | (fmt as u8);
        self.w8(cmd);
        let count_offset = self.out().len();
        self.w16(nverts);
        self.begin_auto = if nverts == gx::AUTO {
            Some((count_offset, fmt.min(7) as u8))
        } else {
            None
        };
    }

    pub fn end(&mut self) {
        if let Some((offset, fmt)) = self.begin_auto.take() {
            let stride = recko::flipper::gx::vertex_stride_from_cp(&self.state.cp_shadow, fmt as usize);
            let data_start = offset + 2;
            let bytes = self.out().len() - data_start;
            let count = if stride > 0 { (bytes / stride) as u16 } else { 0 };
            let b = count.to_be_bytes();
            let out = self.out();
            if offset + 2 <= out.len() {
                out[offset..offset + 2].copy_from_slice(&b);
            }
        }
    }

    pub fn position_3f32(&mut self, x: f32, y: f32, z: f32) {
        self.wf(x);
        self.wf(y);
        self.wf(z);
    }

    pub fn position_2f32(&mut self, x: f32, y: f32) {
        self.wf(x);
        self.wf(y);
    }

    pub fn position_3s16(&mut self, x: i16, y: i16, z: i16) {
        self.w16(x as u16);
        self.w16(y as u16);
        self.w16(z as u16);
    }

    pub fn position_2s16(&mut self, x: i16, y: i16) {
        self.w16(x as u16);
        self.w16(y as u16);
    }

    pub fn position_3u16(&mut self, x: u16, y: u16, z: u16) {
        self.w16(x);
        self.w16(y);
        self.w16(z);
    }

    pub fn position_2u16(&mut self, x: u16, y: u16) {
        self.w16(x);
        self.w16(y);
    }

    pub fn position_3s8(&mut self, x: i8, y: i8, z: i8) {
        self.w8(x as u8);
        self.w8(y as u8);
        self.w8(z as u8);
    }

    pub fn position_2s8(&mut self, x: i8, y: i8) {
        self.w8(x as u8);
        self.w8(y as u8);
    }

    pub fn position_3u8(&mut self, x: u8, y: u8, z: u8) {
        self.w8(x);
        self.w8(y);
        self.w8(z);
    }

    pub fn position_2u8(&mut self, x: u8, y: u8) {
        self.w8(x);
        self.w8(y);
    }

    pub fn position_1x16(&mut self, idx: u16) {
        self.w16(idx);
    }

    pub fn position_1x8(&mut self, idx: u8) {
        self.w8(idx);
    }

    pub fn normal_3f32(&mut self, x: f32, y: f32, z: f32) {
        self.wf(x);
        self.wf(y);
        self.wf(z);
    }

    pub fn normal_3s16(&mut self, x: i16, y: i16, z: i16) {
        self.w16(x as u16);
        self.w16(y as u16);
        self.w16(z as u16);
    }

    pub fn normal_3s8(&mut self, x: i8, y: i8, z: i8) {
        self.w8(x as u8);
        self.w8(y as u8);
        self.w8(z as u8);
    }

    pub fn normal_1x16(&mut self, idx: u16) {
        self.w16(idx);
    }

    pub fn normal_1x8(&mut self, idx: u8) {
        self.w8(idx);
    }

    pub fn color_4u8(&mut self, r: u8, g: u8, b: u8, a: u8) {
        self.w8(r);
        self.w8(g);
        self.w8(b);
        self.w8(a);
    }

    pub fn color_3u8(&mut self, r: u8, g: u8, b: u8) {
        self.w8(r);
        self.w8(g);
        self.w8(b);
    }

    pub fn color_4f32(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.color_4u8(
            (r * 255.0) as u8,
            (g * 255.0) as u8,
            (b * 255.0) as u8,
            (a * 255.0) as u8,
        );
    }

    pub fn color_1u32(&mut self, clr: u32) {
        self.w32(clr);
    }

    pub fn color_1u16(&mut self, clr: u16) {
        self.w16(clr);
    }

    pub fn tex_coord_2f32(&mut self, s: f32, t: f32) {
        self.wf(s);
        self.wf(t);
    }

    pub fn tex_coord_1f32(&mut self, s: f32) {
        self.wf(s);
    }

    pub fn tex_coord_2s16(&mut self, s: i16, t: i16) {
        self.w16(s as u16);
        self.w16(t as u16);
    }

    pub fn tex_coord_1s16(&mut self, s: i16) {
        self.w16(s as u16);
    }

    pub fn tex_coord_2u16(&mut self, s: u16, t: u16) {
        self.w16(s);
        self.w16(t);
    }

    pub fn tex_coord_2u8(&mut self, s: u8, t: u8) {
        self.w8(s);
        self.w8(t);
    }

    pub fn tex_coord_1x16(&mut self, idx: u16) {
        self.w16(idx);
    }

    pub fn tex_coord_1x8(&mut self, idx: u8) {
        self.w8(idx);
    }

    pub fn call_display_list(&mut self, addr: u32, size: u32) {
        self.flush_tex_scales();
        self.w8(0x40);
        self.w32(addr);
        self.w32(size);
    }

    pub fn flush_fifo(&mut self) {
        if self.begin_auto.is_some() {
            return;
        }
        self.flush_tex_scales();
        if self.capture.is_none() && !self.fifo.is_empty() {
            self.gp.fifo.append(&mut self.fifo);
        }
    }

    pub fn draw_done_reg(&mut self) {
        self.bp_write_reg(0x45, 2);
    }

    pub fn draw_done(&mut self, sink: &mut dyn RenderSink) {
        self.draw_done_reg();
        self.flush(sink);
        if let Some(cb) = self.draw_done_cb {
            cb();
        }
    }

    pub fn push_debug_group(&mut self, label: &str) {
        self.w8(0x50);
        self.w16(0x0020);
        self.w16(label.len().min(u16::MAX as usize) as u16);
        self.out().extend_from_slice(label.as_bytes());
    }

    pub fn pop_debug_group(&mut self) {
        self.w8(0x50);
        self.w16(0x0021);
    }

    pub fn draw_done_no_backend(&mut self) {
        self.draw_done_reg();
        self.flush_fifo();
        if let Some(cb) = self.draw_done_cb {
            cb();
        }
    }

    pub fn set_draw_done_callback(&mut self, cb: Option<extern "C" fn()>) -> Option<extern "C" fn()> {
        std::mem::replace(&mut self.draw_done_cb, cb)
    }

    pub fn set_draw_sync_callback(&mut self, cb: Option<extern "C" fn(u16)>) -> Option<extern "C" fn(u16)> {
        std::mem::replace(&mut self.draw_sync_cb, cb)
    }

    pub fn set_draw_sync(&mut self, token: u16) {
        self.bp_write_reg(0x47, token as u32);
    }

    pub fn draw_sync(&mut self, token: u16) {
        if let Some(cb) = self.draw_sync_cb {
            cb(token);
        }
    }

    pub fn pix_mode_sync(&mut self) {
        self.bp(0x43);
    }

    pub fn tex_mode_sync(&mut self) {
        self.bp_write_reg(0x63, 0);
    }

    pub fn wait_draw_done(&mut self, sink: &mut dyn RenderSink) {
        self.draw_done(sink);
    }

    pub fn flush_prim(&mut self, sink: &mut dyn RenderSink) {
        self.flush(sink);
    }

    pub fn get_y_scale_factor(&self, efb_height: u16, xfb_height: u16) -> f32 {
        if xfb_height == 0 {
            1.0
        } else {
            efb_height as f32 / xfb_height as f32
        }
    }

    pub fn get_num_xfb_lines(&self, efb_height: u16, y_scale: f32) -> u16 {
        (efb_height as f32 * y_scale) as u16
    }

    pub fn project(&self, x: f32, y: f32, z: f32, mtx: &[f32; 12], pm: &[f32; 7], vp: &[f32; 6]) -> (f32, f32, f32) {
        let ex = mtx[3] + mtx[2] * z + mtx[0] * x + mtx[1] * y;
        let ey = mtx[7] + mtx[6] * z + mtx[4] * x + mtx[5] * y;
        let ez = mtx[11] + mtx[10] * z + mtx[8] * x + mtx[9] * y;
        let (xc, yc, zc, wc) = if pm[0] == 0.0 {
            (
                ex * pm[1] + ez * pm[2],
                ey * pm[3] + ez * pm[4],
                pm[6] + ez * pm[5],
                1.0 / -ez,
            )
        } else {
            (pm[2] + ex * pm[1], pm[4] + ey * pm[3], pm[6] + ez * pm[5], 1.0)
        };
        (
            vp[2] / 2.0 + vp[0] + wc * (xc * vp[2] / 2.0),
            vp[3] / 2.0 + vp[1] + wc * (-yc * vp[3] / 2.0),
            vp[5] + wc * (zc * (vp[5] - vp[4])),
        )
    }

    pub fn clear_vcache_metric(&mut self) {}
    pub fn set_vcache_metric(&mut self, _a: u32) {}
    pub fn read_vcache_metric(&self) -> u32 {
        0
    }
    pub fn clear_gp_metric(&mut self) {}
    pub fn set_gp_metric(&mut self, _a: u32, _b: u32) {}
    pub fn read_gp_metric(&self) -> u32 {
        0
    }
    pub fn clear_mem_metric(&mut self) {}
    pub fn set_mem_metric(&mut self, _a: u32, _b: u32, _c: u32, _d: u32, _e: u32, _f: u32) {}
    pub fn read_mem_metric(&self) -> u32 {
        0
    }
    pub fn clear_pix_metric(&mut self) {}
    pub fn set_pix_metric(&mut self, _a: u32, _b: u32, _c: u32, _d: u32, _e: u32, _f: u32) {}
    pub fn read_pix_metric(&self) -> u32 {
        0
    }
    pub fn read_xf_ras_metric(&self) -> u32 {
        0
    }

    pub fn abort_frame(&mut self) {
        self.out().clear();
        self.begin_auto = None;
    }
    pub fn reset_write_gather_pipe(&mut self) {}
    pub fn set_verify_level(&mut self, _level: u32) {}
    pub fn set_verify_callback(&mut self, _cb: Option<fn()>) {}
    pub fn invalidate_vtx_cache(&mut self) {
        self.w8(0x48);
    }
    pub fn draw_sphere(&mut self, _num_major: u8, _num_minor: u8) {}
    pub fn draw_cylinder(&mut self, _num_segments: u8) {}
}

impl Default for Gx {
    fn default() -> Self {
        Self::new()
    }
}

const NORMAL_ODATA: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

const NORMAL_ONDEX: [[u8; 3]; 8] = [
    [0, 4, 2],
    [1, 2, 4],
    [0, 3, 4],
    [1, 4, 3],
    [0, 2, 5],
    [1, 5, 2],
    [0, 5, 3],
    [1, 3, 5],
];

fn normalize3(v: &mut [f32; 3]) {
    let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if d != 0.0 {
        v[0] /= d;
        v[1] /= d;
        v[2] /= d;
    }
}

fn add_normal(table: *mut f32, count: &mut u32, n: [f32; 3]) {
    for i in 0..*count {
        let base = (i * 3) as isize;
        if unsafe { [*table.offset(base), *table.offset(base + 1), *table.offset(base + 2)] } == n {
            return;
        }
    }
    let base = (*count * 3) as isize;
    unsafe {
        *table.offset(base) = n[0];
        *table.offset(base + 1) = n[1];
        *table.offset(base + 2) = n[2];
    }
    *count += 1;
}

fn subdivide_nrm(depth: u8, v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], table: *mut f32, count: &mut u32) {
    if depth == 0 {
        add_normal(table, count, v0);
        add_normal(table, count, v1);
        add_normal(table, count, v2);
        return;
    }
    let mid = |a: [f32; 3], b: [f32; 3]| {
        let mut m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        normalize3(&mut m);
        m
    };
    let v01 = mid(v0, v1);
    let v12 = mid(v1, v2);
    let v20 = mid(v2, v0);
    subdivide_nrm(depth - 1, v0, v01, v20, table, count);
    subdivide_nrm(depth - 1, v1, v12, v01, table, count);
    subdivide_nrm(depth - 1, v2, v20, v12, table, count);
    subdivide_nrm(depth - 1, v01, v12, v20, table, count);
}

pub fn gen_normal_table(depth: u8, table: *mut f32) -> u32 {
    if table.is_null() {
        return 0;
    }
    let mut count = 0u32;
    for i in (0..8).rev() {
        let [a, b, c] = NORMAL_ONDEX[i];
        subdivide_nrm(depth, NORMAL_ODATA[a as usize], NORMAL_ODATA[b as usize], NORMAL_ODATA[c as usize], table, &mut count);
    }
    count
}

fn pack_color(c: [u8; 4]) -> u32 {
    ((c[0] as u32) << 24) | ((c[1] as u32) << 16) | ((c[2] as u32) << 8) | c[3] as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use recko::host::{DrawVertex, GxAction};

    #[derive(Default)]
    struct CountingSink {
        draws: usize,
        verts: usize,
        textures: usize,
        scratch: Vec<DrawVertex>,
    }

    impl RenderSink for CountingSink {
        fn exec(&mut self, action: GxAction) {
            match action {
                GxAction::Draw(draw) => {
                    self.draws += 1;
                    for seg in &draw.segments {
                        self.verts += seg.vertex_count as usize;
                    }
                }
                GxAction::LoadTexture { .. } => self.textures += 1,
                _ => {}
            }
        }

        fn vertex_scratch(&mut self) -> &mut Vec<DrawVertex> {
            &mut self.scratch
        }
    }

    #[test]
    fn display_list_capture_writes_back() {
        let mut gx = Gx::new();
        let mut buf = vec![0u8; 64];
        gx.begin_display_list_to(buf.as_mut_ptr() as usize, buf.len());
        gx.begin(gx::TRIANGLES, 0, 3);
        gx.position_3f32(0.0, 0.0, -1.0);
        gx.end();
        let len = gx.end_display_list().len();
        assert!(len > 3 && len <= buf.len());
        assert_eq!(buf[0], 0x90, "first byte should be the draw command");
        assert_eq!(u16::from_be_bytes([buf[1], buf[2]]), 3);
    }

    #[test]
    fn textured_triangle_reaches_sink() {
        let mut gx = Gx::new();
        let mut sink = CountingSink::default();

        gx.set_projection(
            &[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, -2.0],
                [0.0, 0.0, -1.0, 0.0],
            ],
            gx::PERSPECTIVE,
        );
        gx.set_viewport(0.0, 0.0, 640.0, 480.0, 0.0, 1.0);
        let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        gx.load_pos_mtx_imm(&ident, 0);
        gx.set_current_mtx(0);
        gx.set_num_chans(1);
        gx.set_num_tex_gens(1);
        gx.set_tex_coord_gen(0, gx::TG_MTX3X4, gx::TG_TEX0, 30);
        gx.set_num_tev_stages(1);
        gx.set_tev_order(0, 0, 0, gx::COLOR0);
        gx.set_tev_op(0, gx::MODULATE);
        gx.set_blend_mode(gx::BM_NONE, gx::BL_ONE, gx::BL_ZERO, gx::LO_COPY);
        gx.set_z_mode(true, gx::LESS, true);
        gx.set_cull_mode(gx::CULL_NONE);

        gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
        gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::F32, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);

        let mut tex = TexObj::default();
        gx.init_tex_obj(&mut tex, 0x1000, 4, 4, gx::TF_RGBA8, gx::CLAMP, gx::CLAMP, false);
        gx.load_tex_obj(&tex, 0);

        gx.begin(gx::TRIANGLES, 0, 3);
        for &(x, y, s, t) in &[
            (-0.5f32, -0.5f32, 0.0f32, 0.0f32),
            (0.5, -0.5, 1.0, 0.0),
            (0.0, 0.5, 0.5, 1.0),
        ] {
            gx.position_3f32(x, y, -1.0);
            gx.normal_3f32(0.0, 0.0, 1.0);
            gx.color_1u32(0xFFFF_FFFF);
            gx.tex_coord_2f32(s, t);
        }
        gx.end();
        gx.flush(&mut sink);

        assert_eq!(
            sink.draws, 1,
            "expected one draw action, fifo staging may be incomplete"
        );
        assert_eq!(sink.verts, 3);
        assert!(
            sink.textures >= 1,
            "expected the texobj to upload, got {} texture actions",
            sink.textures
        );
    }

    #[test]
    fn init_defaults_and_palette_format() {
        let mut gx = Gx::new();
        let mut sink = CountingSink::default();
        gx.flush(&mut sink);
        assert_eq!(gx.state.bp[0] & 0xf, 1);
        assert_eq!((gx.state.bp[0] >> 10) & 0xf, 0);

        let mut pal = TlutObj::default();
        gx.init_tlut_obj(&mut pal, 0x2000, 1, 16);
        gx.load_tlut(&pal, 0);
        let mut tex = TexObj::default();
        gx.init_tex_obj_ci(&mut tex, 0x1000, 4, 4, gx::TF_C8, gx::CLAMP, gx::CLAMP, false, 0);
        gx.load_tex_obj(&tex, 0);
        gx.flush(&mut sink);

        let state = gx.gp.aurora_state().unwrap();
        assert_eq!(state.palettes[0].as_ref().unwrap().0.format, 1);
        assert_eq!(state.textures[0].unwrap().0.tlut, 0);
    }

    fn gpu_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    use backend_wgpu::vertex_decode::{
        Attribute, ColorAttribute, ColorFormat, ScalarFormat, VertexDecodeKey,
    };

    fn attr(offset: u32, count: u8, format: ScalarFormat, shift: u8) -> Attribute {
        Attribute {
            offset,
            count,
            format,
            shift,
            ..Default::default()
        }
    }

    fn common_setup(gx: &mut Gx) {
        gx.set_projection(
            &[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, -2.0],
                [0.0, 0.0, -1.0, 0.0],
            ],
            gx::PERSPECTIVE,
        );
        gx.set_viewport(0.0, 0.0, 640.0, 480.0, 0.0, 1.0);
        gx.set_num_chans(1);
        gx.set_num_tex_gens(0);
        gx.set_num_tev_stages(1);
        gx.set_tev_order(0, 0, 0, gx::COLOR0);
        gx.set_tev_op(0, gx::MODULATE);
        gx.set_blend_mode(gx::BM_NONE, gx::BL_ONE, gx::BL_ZERO, gx::LO_COPY);
        gx.set_z_mode(true, gx::LESS, true);
        gx.set_cull_mode(gx::CULL_NONE);
    }

    const POS_MTX: [f32; 12] = [0.5, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 2.0, 0.0, 0.0, 0.5, 3.0];
    const NRM_MTX: [f32; 12] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
    }

    fn assert_vertices_match(gpu: &[DrawVertex], cpu: &[DrawVertex]) {
        assert_eq!(gpu.len(), cpu.len());
        for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
            for k in 0..3 {
                assert!(
                    close(g.position[k], c.position[k]),
                    "v{i} position[{k}] {} != {}",
                    g.position[k],
                    c.position[k]
                );
                assert!(
                    close(g.normal[k], c.normal[k]),
                    "v{i} normal[{k}] {} != {}",
                    g.normal[k],
                    c.normal[k]
                );
                assert!(
                    close(g.pos_view[k], c.pos_view[k]),
                    "v{i} pos_view[{k}] {} != {}",
                    g.pos_view[k],
                    c.pos_view[k]
                );
            }
            for k in 0..4 {
                assert!(
                    close(g.color0[k], c.color0[k]),
                    "v{i} color0[{k}] {} != {}",
                    g.color0[k],
                    c.color0[k]
                );
                assert!(
                    close(g.color1[k], c.color1[k]),
                    "v{i} color1[{k}] {} != {}",
                    g.color1[k],
                    c.color1[k]
                );
            }
            for tc in 0..8 {
                for k in 0..3 {
                    assert!(
                        close(g.texcoords[tc][k], c.texcoords[tc][k]),
                        "v{i} tex{tc}[{k}] {} != {} (gpu {:?} cpu {:?})",
                        g.texcoords[tc][k],
                        c.texcoords[tc][k],
                        g.texcoords,
                        c.texcoords
                    );
                }
            }
        }
    }

    fn run_gpu_decode_case(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        setup: impl Fn(&mut Gx),
        emit: impl Fn(&mut Gx),
        key: VertexDecodeKey,
        ram: &[u8],
    ) {
        let mut capture_gx = Gx::new();
        setup(&mut capture_gx);
        let mut dl = vec![0u8; 256];
        capture_gx.begin_display_list_to(dl.as_mut_ptr() as usize, dl.len());
        emit(&mut capture_gx);
        let captured = capture_gx.end_display_list();
        assert_eq!(captured[0] & 0xF8, 0x90, "expected a GX_TRIANGLES draw command");
        let count = u16::from_be_bytes([captured[1], captured[2]]);
        let stride = key.stride as usize;
        let raw = &captured[3..3 + count as usize * stride];

        let mut cpu_gx = Gx::new();
        setup(&mut cpu_gx);
        let mut sink = CountingSink::default();
        emit(&mut cpu_gx);
        cpu_gx.flush(&mut sink);
        assert_eq!(sink.verts, count as usize);

        let gpu = pollster::block_on(backend_wgpu::vertex_decode::decode_vertices_gpu(
            device,
            queue,
            &key,
            raw,
            ram,
            cpu_gx.xf_memory(),
            count as u32,
        ))
        .expect("gpu decode unsupported");
        assert_vertices_match(&gpu, &sink.scratch);
    }

    #[test]
    fn gpu_vertex_decode_matches_cpu_f32() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let setup = |gx: &mut Gx| {
            common_setup(gx);
            gx.load_pos_mtx_imm(&POS_MTX, 0);
            gx.load_nrm_mtx_imm(&NRM_MTX, 0);
            gx.set_current_mtx(0);
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for &(x, y, z, s, t) in &[
                (1.0f32, 2.0f32, 3.0f32, 0.25f32, 0.5f32),
                (-1.0, 0.5, 2.0, -2.0, 3.5),
                (0.0, -4.0, 1.5, 7.0, -0.125),
            ] {
                gx.position_3f32(x, y, z);
                gx.normal_3f32(0.6, 0.8, 0.0);
                gx.color_1u32(0xFF804020);
                gx.tex_coord_2f32(s, t);
            }
            gx.end();
        };
        let key = VertexDecodeKey {
            stride: 36,
            pos: attr(0, 3, ScalarFormat::F32, 0),
            nrm: attr(12, 3, ScalarFormat::F32, 0),
            clr0: Some(ColorAttribute {
                offset: 24,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            tex: std::array::from_fn(|i| {
                if i == 0 { attr(28, 2, ScalarFormat::F32, 0) } else { Attribute::default() }
            }),
            ..Default::default()
        };
        run_gpu_decode_case(&device, &queue, setup, emit, key, &[]);
    }

    #[test]
    fn gpu_vertex_decode_matches_cpu_fixed() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let setup = |gx: &mut Gx| {
            common_setup(gx);
            gx.load_pos_mtx_imm(&POS_MTX, 0);
            gx.load_nrm_mtx_imm(&NRM_MTX, 0);
            gx.set_current_mtx(0);
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::U16, 2);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::S16, 14);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::S16, 8);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for &(x, y, z, s, t) in &[
                (1024u16, 2048u16, 512u16, 128i16, -256i16),
                (64, 32, 16, 1024, 2048),
                (30000, 1, 4096, -16384, 8192),
            ] {
                gx.position_3u16(x, y, z);
                gx.normal_3s16(16384, -8192, 4096);
                gx.color_1u32(0x336699CC);
                gx.tex_coord_2u16(s as u16, t as u16);
            }
            gx.end();
        };
        let key = VertexDecodeKey {
            stride: 20,
            pos: attr(0, 3, ScalarFormat::U16, 2),
            nrm: attr(6, 3, ScalarFormat::S16, 14),
            clr0: Some(ColorAttribute {
                offset: 12,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            tex: std::array::from_fn(|i| {
                if i == 0 { attr(16, 2, ScalarFormat::S16, 8) } else { Attribute::default() }
            }),
            ..Default::default()
        };
        run_gpu_decode_case(&device, &queue, setup, emit, key, &[]);
    }

    fn indexed_case(le: bool) -> (impl Fn(&mut Gx), impl Fn(&mut Gx), VertexDecodeKey, Vec<u8>) {
        const RAM_BASE: u32 = 0x1000;
        const POS_ARRAY: u32 = 0x1000;
        const NRM_ARRAY: u32 = 0x2000;
        const TEX_ARRAY: u32 = 0x3000;
        const RAM_LEN: usize = 0x2018;

        let pos_entries: [[u16; 3]; 3] = [[1024, 2048, 512], [64, 32, 16], [30000, 1, 4096]];
        let nrm_entries: [[i16; 3]; 3] = [[16384, -8192, 4096], [-16384, 8192, -4096], [0, 16384, 0]];
        let tex_entries: [[f32; 2]; 3] = [[0.25, 0.5], [-2.0, 3.5], [7.0, -0.125]];

        let mut ram = vec![0u8; RAM_LEN];
        for (i, e) in pos_entries.iter().enumerate() {
            let off = (POS_ARRAY - RAM_BASE) as usize + i * 8;
            for (c, v) in e.iter().enumerate() {
                let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
                ram[off + c * 2..off + c * 2 + 2].copy_from_slice(&bytes);
            }
        }
        for (i, e) in nrm_entries.iter().enumerate() {
            let off = (NRM_ARRAY - RAM_BASE) as usize + i * 6;
            for (c, v) in e.iter().enumerate() {
                let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
                ram[off + c * 2..off + c * 2 + 2].copy_from_slice(&bytes);
            }
        }
        for (i, e) in tex_entries.iter().enumerate() {
            let off = (TEX_ARRAY - RAM_BASE) as usize + i * 8;
            for (c, v) in e.iter().enumerate() {
                let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
                ram[off + c * 4..off + c * 4 + 4].copy_from_slice(&bytes);
            }
        }
        let ram_for_setup = ram.clone();

        let setup = move |gx: &mut Gx| {
            common_setup(gx);
            gx.load_pos_mtx_imm(&POS_MTX, 0);
            gx.load_nrm_mtx_imm(&NRM_MTX, 0);
            gx.set_current_mtx(0);
            for (i, b) in ram_for_setup.iter().enumerate() {
                gx.mmio().ram_write_u8(RAM_BASE + i as u32, *b);
            }
            let ram_ptr = gx.mmio().ram_view().mem1.as_ptr() as u64;
            gx.set_array(gx::VA_POS, ram_ptr + POS_ARRAY as u64, 0x100, 8, le);
            gx.set_array(gx::VA_NRM, ram_ptr + NRM_ARRAY as u64, 0x100, 6, le);
            gx.set_array(gx::VA_TEX0, ram_ptr + TEX_ARRAY as u64, 0x100, 8, le);
            gx.set_vtx_desc(gx::VA_POS, gx::INDEX8);
            gx.set_vtx_desc(gx::VA_NRM, gx::INDEX8);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0, gx::INDEX16);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::U16, 2);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::S16, 14);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for i in 0..3u8 {
                gx.position_1x8(i);
                gx.normal_1x8(2 - i);
                gx.color_1u32(0xFF804020);
                gx.tex_coord_1x16([0u16, 2, 1][i as usize]);
            }
            gx.end();
        };
        let key = VertexDecodeKey {
            stride: 8,
            pos: Attribute {
                little_endian: le,
                source: backend_wgpu::vertex_decode::AttributeSource::Index8,
                array_base: POS_ARRAY,
                array_stride: 8,
                ..attr(0, 3, ScalarFormat::U16, 2)
            },
            nrm: Attribute {
                little_endian: le,
                source: backend_wgpu::vertex_decode::AttributeSource::Index8,
                array_base: NRM_ARRAY,
                array_stride: 6,
                ..attr(1, 3, ScalarFormat::S16, 14)
            },
            clr0: Some(ColorAttribute {
                offset: 2,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            tex: std::array::from_fn(|i| {
                if i == 0 {
                    Attribute {
                        little_endian: le,
                        source: backend_wgpu::vertex_decode::AttributeSource::Index16,
                        array_base: TEX_ARRAY,
                        array_stride: 8,
                        ..attr(6, 2, ScalarFormat::F32, 0)
                    }
                } else {
                    Attribute::default()
                }
            }),
            ram_base: RAM_BASE,
            ..Default::default()
        };
        (setup, emit, key, ram)
    }

    #[test]
    fn gpu_vertex_decode_matches_cpu_indexed() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let (setup, emit, key, ram) = indexed_case(false);
        run_gpu_decode_case(&device, &queue, setup, emit, key, &ram);
    }

    #[test]
    fn gpu_vertex_decode_matches_cpu_indexed_le() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let (setup, emit, key, ram) = indexed_case(true);
        run_gpu_decode_case(&device, &queue, setup, emit, key, &ram);
    }

    #[test]
    fn gpu_vertex_decode_matches_cpu_nbt() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let setup = |gx: &mut Gx| {
            common_setup(gx);
            gx.load_pos_mtx_imm(&POS_MTX, 0);
            gx.load_nrm_mtx_imm(&NRM_MTX, 0);
            gx.set_current_mtx(0);
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_num_tex_gens(2);
            gx.set_tex_coord_gen2(0, gx::TG_MTX2X4, gx::TG_BINRM, 0, false, 125);
            gx.set_tex_coord_gen2(1, gx::TG_MTX2X4, gx::TG_TANGENT, 1, false, 125);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_NBT, gx::S16, 14);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for &(x, y, z) in &[(1.0f32, 2.0f32, 3.0f32), (-1.0, 0.5, 2.0), (0.0, -4.0, 1.5)] {
                gx.position_3f32(x, y, z);
                gx.normal_3s16(16384, 8192, 4096);
                gx.normal_3s16(-8192, 16384, 0);
                gx.normal_3s16(4096, 0, 16384);
                gx.color_1u32(0xFF804020);
            }
            gx.end();
        };
        let key = VertexDecodeKey {
            stride: 34,
            pos: attr(0, 3, ScalarFormat::F32, 0),
            nrm: attr(12, 9, ScalarFormat::S16, 14),
            clr0: Some(ColorAttribute {
                offset: 30,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            clr1: None,
            tex: [Attribute::default(); 8],
            pnmtxidx: Attribute::default(),
            tex_mtxidx: [Attribute::default(); 8],
            nrm_index3: false,
            ram_base: 0,
            num_texgens: 2,
        };
        run_gpu_decode_case(&device, &queue, setup, emit, key, &[]);
    }

    const TEX_MTX0: [f32; 12] = [0.5, 0.1, 0.0, 1.0, -0.2, 0.4, 0.0, 2.0, 0.0, 0.0, 0.25, 3.0];
    const TEX_MTX1: [f32; 12] = [0.3, 0.0, 0.2, -1.0, 0.0, 0.6, 0.1, 0.5, 0.1, 0.0, 0.4, -2.0];
    const POST_MTX: [f32; 12] = [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.25];

    #[test]
    fn gpu_vertex_decode_matches_cpu_texgen() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping gpu vertex decode test");
            return;
        };
        let setup = |gx: &mut Gx| {
            common_setup(gx);
            gx.load_pos_mtx_imm(&POS_MTX, 0);
            gx.load_nrm_mtx_imm(&NRM_MTX, 0);
            gx.set_current_mtx(0);
            gx.load_tex_mtx_imm(&TEX_MTX0, 0, gx::MTX3X4);
            gx.load_tex_mtx_imm(&TEX_MTX1, 1, gx::MTX3X4);
            gx.load_tex_mtx_imm(&POST_MTX, 64, gx::MTX3X4);
            gx.set_num_tex_gens(3);
            gx.set_tex_coord_gen2(0, gx::TG_MTX3X4, gx::TG_POS, 0, false, 125);
            gx.set_tex_coord_gen2(1, gx::TG_MTX3X4, gx::TG_TEX0, 1, true, 64);
            gx.set_tex_coord_gen2(2, gx::TG_BUMP0, gx::TG_TEX0, 2, false, 125);
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0 + 1, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0 + 2, gx::DIRECT);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0 + 1, gx::TEX_ST, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0 + 2, gx::TEX_ST, gx::F32, 0);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for &(x, y, z, s, t) in &[
                (1.0f32, 2.0f32, 3.0f32, 0.25f32, 0.5f32),
                (-1.0, 0.5, 2.0, -2.0, 3.5),
                (0.0, -4.0, 1.5, 7.0, -0.125),
            ] {
                gx.position_3f32(x, y, z);
                gx.normal_3f32(0.6, 0.8, 0.0);
                gx.color_1u32(0xFF804020);
                gx.tex_coord_2f32(s, t);
                gx.tex_coord_2f32(s * 2.0, t * 0.5);
                gx.tex_coord_2f32(t, s);
            }
            gx.end();
        };
        let key = VertexDecodeKey {
            stride: 52,
            pos: attr(0, 3, ScalarFormat::F32, 0),
            nrm: attr(12, 3, ScalarFormat::F32, 0),
            clr0: Some(ColorAttribute {
                offset: 24,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            clr1: None,
            tex: std::array::from_fn(|i| match i {
                0 => attr(28, 2, ScalarFormat::F32, 0),
                1 => attr(36, 2, ScalarFormat::F32, 0),
                2 => attr(44, 2, ScalarFormat::F32, 0),
                _ => Attribute::default(),
            }),
            pnmtxidx: Attribute::default(),
            tex_mtxidx: [Attribute::default(); 8],
            nrm_index3: false,
            ram_base: 0,
            num_texgens: 3,
        };
        run_gpu_decode_case(&device, &queue, setup, emit, key, &[]);
    }

    struct GpuDecodeSink {
        device: wgpu::Device,
        queue: wgpu::Queue,
        raw_draws: usize,
        decoded: Vec<DrawVertex>,
        scratch: Vec<DrawVertex>,
    }

    impl RenderSink for GpuDecodeSink {
        fn exec(&mut self, _action: recko::host::GxAction) {}

        fn vertex_scratch(&mut self) -> &mut Vec<DrawVertex> {
            &mut self.scratch
        }

        fn wants_raw_vertices(&self) -> bool {
            true
        }

        fn accepts_raw_vertices(&self, key: &VertexDecodeKey) -> bool {
            key.supported()
        }

        fn exec_raw_draw_batch(
            &mut self,
            key: &VertexDecodeKey,
            raw: &[u8],
            ram: &recko::mmio::RamView<'_>,
            xf: &[u32],
            _segments: &[recko::host::DrawSegment],
            _state: Option<recko::host::DrawState>,
        ) -> bool {
            let (start, end) = backend_wgpu::vertex_decode::ram_window(key);
            let window = ram.slice(start as usize, (end - start) as usize).unwrap_or(&[]);
            let mut key = *key;
            key.ram_base = start;
            let count = (raw.len() / key.stride as usize) as u32;
            let Some(vertices) = pollster::block_on(backend_wgpu::vertex_decode::decode_vertices_gpu(
                &self.device,
                &self.queue,
                &key,
                raw,
                window,
                xf,
                count,
            )) else {
                return false;
            };
            self.raw_draws += 1;
            self.decoded.extend(vertices);
            true
        }
    }

    #[test]
    fn raw_vertex_seam_feeds_gpu_decode() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex seam test");
            return;
        };
        let (setup, emit, _, _) = indexed_case(false);

        let mut cpu_gx = Gx::new();
        setup(&mut cpu_gx);
        let mut cpu_sink = CountingSink::default();
        emit(&mut cpu_gx);
        cpu_gx.flush(&mut cpu_sink);

        let mut gpu_gx = Gx::new();
        setup(&mut gpu_gx);
        let mut gpu_sink = GpuDecodeSink {
            device,
            queue,
            raw_draws: 0,
            decoded: Vec::new(),
            scratch: Vec::new(),
        };
        emit(&mut gpu_gx);
        gpu_gx.flush(&mut gpu_sink);

        assert_eq!(gpu_sink.raw_draws, 1, "the interpreter should emit one raw draw");
        assert!(gpu_sink.scratch.is_empty(), "the CPU decode must be skipped");
        assert_vertices_match(&gpu_sink.decoded, &cpu_sink.scratch);
    }

    fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
        let size = texture.size();
        let bytes_per_row = size.width * 4;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("render_readback"),
            size: (bytes_per_row * size.height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap().to_vec();
        buffer.unmap();
        data
    }

    fn render_scene(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: bool,
        texture_addr: u32,
        setup: impl Fn(&mut Gx),
        emit: impl Fn(&mut Gx),
    ) -> (Vec<u8>, u64) {
        render_scenes(device, queue, raw, texture_addr, &[(&setup, &emit)])
    }

    fn render_scenes(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: bool,
        texture_addr: u32,
        scenes: &[(&dyn Fn(&mut Gx), &dyn Fn(&mut Gx))],
    ) -> (Vec<u8>, u64) {
        let (_renderer, mut sink) = backend_wgpu::sink::InlineSink::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        sink.set_raw_vertex_decode(raw);

        let mut gx = Gx::new();
        gx.set_projection(
            &[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, -2.0],
                [0.0, 0.0, -1.0, 0.0],
            ],
            gx::PERSPECTIVE,
        );
        gx.set_viewport(0.0, 0.0, 640.0, 480.0, 0.0, 1.0);
        let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        gx.load_pos_mtx_imm(&ident, 0);
        gx.load_nrm_mtx_imm(&ident, 0);
        gx.set_current_mtx(0);
        gx.set_num_chans(1);
        gx.set_num_tex_gens(1);
        gx.set_tex_coord_gen(0, gx::TG_MTX3X4, gx::TG_TEX0, 30);
        gx.set_num_tev_stages(1);
        gx.set_tev_order(0, 0, 0, gx::COLOR0);
        gx.set_tev_op(0, gx::MODULATE);
        gx.set_blend_mode(gx::BM_NONE, gx::BL_ONE, gx::BL_ZERO, gx::LO_COPY);
        gx.set_z_mode(true, gx::LESS, true);
        gx.set_cull_mode(gx::CULL_NONE);

        for i in 0..64u32 {
            let byte = match i % 4 {
                0 | 3 => 0xFF,
                _ => 0x00,
            };
            gx.mmio().ram_write_u8(texture_addr + i, byte);
        }
        let mut tex = TexObj::default();
        gx.init_tex_obj(&mut tex, texture_addr, 4, 4, gx::TF_RGBA8, gx::CLAMP, gx::CLAMP, false);
        gx.load_tex_obj(&tex, 0);

        for (setup, emit) in scenes {
            setup(&mut gx);
            emit(&mut gx);
        }
        gx.flush(&mut sink);

        let raw_draws = sink.raw_draws();
        let frame = sink.present_frame(backend_wgpu::EFB_WIDTH, backend_wgpu::EFB_HEIGHT, None);
        (read_texture(device, queue, &frame), raw_draws)
    }

    fn assert_frames_match(cpu_pixels: &[u8], cpu_raw: u64, raw_pixels: &[u8], raw_raw: u64) {
        if std::env::var("DUMP_FRAMES").is_ok() {
            std::fs::write("/tmp/opencode/cpu_frame.rgba", cpu_pixels).unwrap();
            std::fs::write("/tmp/opencode/gpu_frame.rgba", raw_pixels).unwrap();
        }
        assert_eq!(cpu_raw, 0, "CPU render must not use the raw path");
        assert!(raw_raw > 0, "raw render must decode at least one draw on the GPU");
        let distinct: std::collections::HashSet<&[u8]> = cpu_pixels.chunks(4).collect();
        assert!(
            distinct.len() > 2,
            "expected a non-trivial rendered image, got {} colors",
            distinct.len()
        );
        if cpu_pixels != raw_pixels {
            let idx = cpu_pixels
                .iter()
                .zip(raw_pixels)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            panic!(
                "GPU-decoded frame differs at pixel {}: cpu {:?} gpu {:?}",
                idx / 4,
                &cpu_pixels[idx..(idx + 4).min(cpu_pixels.len())],
                &raw_pixels[idx..(idx + 4).min(raw_pixels.len())]
            );
        }
    }

    #[test]
    fn raw_vertex_render_matches_cpu() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex render test");
            return;
        };
        let (cpu_pixels, cpu_raw) = render_scene(&device, &queue, false, 0x1000, direct_setup, direct_emit);
        let (raw_pixels, raw_raw) = render_scene(&device, &queue, true, 0x1000, direct_setup, direct_emit);
        assert_frames_match(&cpu_pixels, cpu_raw, &raw_pixels, raw_raw);
    }

    #[test]
    fn raw_vertex_render_matches_cpu_mixed() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex render test");
            return;
        };
        let scenes: Vec<(&dyn Fn(&mut Gx), &dyn Fn(&mut Gx))> =
            vec![(&direct_setup, &direct_emit), (&texgen_setup, &texgen_emit)];
        let (cpu_pixels, cpu_raw) = render_scenes(&device, &queue, false, 0x1000, &scenes);
        let (raw_pixels, raw_raw) = render_scenes(&device, &queue, true, 0x1000, &scenes);
        assert_eq!(raw_raw, 2, "both draws of the mixed frame must decode on the GPU");
        assert_frames_match(&cpu_pixels, cpu_raw, &raw_pixels, raw_raw);
    }

    #[test]
    fn raw_vertex_render_matches_cpu_indexed() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex render test");
            return;
        };
        const RAM_BASE: u32 = 0x1000;
        const POS_ARRAY: u32 = 0x1000;
        const NRM_ARRAY: u32 = 0x2000;
        const TEX_ARRAY: u32 = 0x3000;
        const RAM_LEN: usize = 0x2018;

        let pos_entries: [[i16; 3]; 3] = [[-13107, -13107, -16384], [13107, -13107, -16384], [0, 13107, -16384]];
        let nrm_entries: [[i16; 3]; 3] = [[0, 0, 16384]; 3];
        let tex_entries: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];

        let mut ram = vec![0u8; RAM_LEN];
        for (i, e) in pos_entries.iter().enumerate() {
            let off = (POS_ARRAY - RAM_BASE) as usize + i * 6;
            for (c, v) in e.iter().enumerate() {
                let bytes = v.to_be_bytes();
                ram[off + c * 2..off + c * 2 + 2].copy_from_slice(&bytes);
            }
        }
        for (i, e) in nrm_entries.iter().enumerate() {
            let off = (NRM_ARRAY - RAM_BASE) as usize + i * 6;
            for (c, v) in e.iter().enumerate() {
                let bytes = v.to_be_bytes();
                ram[off + c * 2..off + c * 2 + 2].copy_from_slice(&bytes);
            }
        }
        for (i, e) in tex_entries.iter().enumerate() {
            let off = (TEX_ARRAY - RAM_BASE) as usize + i * 8;
            for (c, v) in e.iter().enumerate() {
                let bytes = v.to_be_bytes();
                ram[off + c * 4..off + c * 4 + 4].copy_from_slice(&bytes);
            }
        }
        let ram = std::rc::Rc::new(ram);

        let setup = {
            let ram = ram.clone();
            move |gx: &mut Gx| {
                for (i, b) in ram.iter().enumerate() {
                    gx.mmio().ram_write_u8(RAM_BASE + i as u32, *b);
                }
                let ram_ptr = gx.mmio().ram_view().mem1.as_ptr() as u64;
                gx.set_array(gx::VA_POS, ram_ptr + POS_ARRAY as u64, 0x100, 6, false);
                gx.set_array(gx::VA_NRM, ram_ptr + NRM_ARRAY as u64, 0x100, 6, false);
                gx.set_array(gx::VA_TEX0, ram_ptr + TEX_ARRAY as u64, 0x100, 8, false);
                gx.set_vtx_desc(gx::VA_POS, gx::INDEX8);
                gx.set_vtx_desc(gx::VA_NRM, gx::INDEX8);
                gx.set_vtx_desc(gx::VA_TEX0, gx::INDEX16);
                gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::S16, 14);
                gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::S16, 14);
                gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
            }
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for i in 0..3u8 {
                gx.position_1x8(i);
                gx.normal_1x8(i);
                gx.tex_coord_1x16(i as u16);
            }
            gx.end();
        };
        let (cpu_pixels, cpu_raw) = render_scene(&device, &queue, false, 0x4000, &setup, emit);
        let (raw_pixels, raw_raw) = render_scene(&device, &queue, true, 0x4000, &setup, emit);
        assert_frames_match(&cpu_pixels, cpu_raw, &raw_pixels, raw_raw);
    }

    const TEX_MTX_SANE0: [f32; 12] = [0.5, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0];
    const TEX_MTX_SANE1: [f32; 12] = [0.25, 0.0, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.0, 1.0, 0.0];
    const POST_MTX_IDENT: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    #[test]
    fn raw_vertex_render_matches_cpu_texgen() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex render test");
            return;
        };
        let (cpu_pixels, cpu_raw) = render_scene(&device, &queue, false, 0x1000, texgen_setup, texgen_emit);
        let (raw_pixels, raw_raw) = render_scene(&device, &queue, true, 0x1000, texgen_setup, texgen_emit);
        assert_frames_match(&cpu_pixels, cpu_raw, &raw_pixels, raw_raw);
    }

    fn texgen_setup(gx: &mut Gx) {
        gx.set_num_tex_gens(2);
            gx.load_tex_mtx_imm(&TEX_MTX_SANE0, 0, gx::MTX3X4);
            gx.load_tex_mtx_imm(&TEX_MTX_SANE1, 1, gx::MTX3X4);
            gx.set_tex_coord_gen2(0, gx::TG_MTX2X4, gx::TG_TEX0, 0, false, 125);
            gx.set_tex_coord_gen2(1, gx::TG_MTX2X4, gx::TG_TEX0, 1, false, 125);
            let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            gx.load_pos_mtx_imm(&ident, 0);
            gx.load_nrm_mtx_imm(&ident, 0);
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
            gx.set_vtx_desc(gx::VA_TEX0 + 1, gx::DIRECT);
            gx.set_vtx_attr_fmt(0, gx::VA_TEX0 + 1, gx::TEX_ST, gx::F32, 0);
    }

    fn texgen_emit(gx: &mut Gx) {
        gx.begin(gx::TRIANGLES, 0, 3);
        for &(x, y, s, t, c) in &[
            (-0.8f32, -0.8f32, 0.0f32, 0.0f32, 0xFF0000FFu32),
            (0.8, -0.8, 1.0, 0.0, 0xFF00FF00),
            (0.0, 0.8, 0.5, 1.0, 0xFFFF0000),
        ] {
            gx.position_3f32(x, y, -1.0);
            gx.normal_3f32(0.6, 0.8, 0.0);
            gx.color_1u32(c);
            gx.tex_coord_2f32(s, t);
            gx.tex_coord_2f32(t, s);
        }
        gx.end();
    }

    #[test]
    fn raw_vertex_render_matches_cpu_nbt() {
        let Some((device, queue)) = gpu_device() else {
            eprintln!("no wgpu adapter; skipping raw vertex render test");
            return;
        };
        let setup = |gx: &mut Gx| {
            gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
            gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
            gx.set_num_tex_gens(2);
            gx.set_tex_coord_gen2(0, gx::TG_MTX2X4, gx::TG_BINRM, 0, false, 125);
            gx.set_tex_coord_gen2(1, gx::TG_MTX2X4, gx::TG_TANGENT, 1, false, 125);
            gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_NBT, gx::F32, 0);
            gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
        };
        let emit = |gx: &mut Gx| {
            gx.begin(gx::TRIANGLES, 0, 3);
            for &(x, y, c) in &[
                (-0.8f32, -0.8f32, 0xFF0000FFu32),
                (0.8, -0.8, 0xFF00FF00),
                (0.0, 0.8, 0xFFFF0000),
            ] {
                gx.position_3f32(x, y, -1.0);
                gx.normal_3f32(0.6, 0.8, 0.0);
                gx.normal_3f32(0.0, 1.0, 0.0);
                gx.normal_3f32(1.0, 0.0, 0.0);
                gx.color_1u32(c);
            }
            gx.end();
        };
        let (cpu_pixels, cpu_raw) = render_scene(&device, &queue, false, 0x1000, setup, emit);
        let (raw_pixels, raw_raw) = render_scene(&device, &queue, true, 0x1000, setup, emit);
        assert_frames_match(&cpu_pixels, cpu_raw, &raw_pixels, raw_raw);
    }

    fn direct_setup(gx: &mut Gx) {
        gx.set_vtx_desc(gx::VA_POS, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_NRM, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_CLR0, gx::DIRECT);
        gx.set_vtx_desc(gx::VA_TEX0, gx::DIRECT);
        gx.set_vtx_attr_fmt(0, gx::VA_POS, gx::POS_XYZ, gx::F32, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_NRM, gx::NRM_XYZ, gx::F32, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_CLR0, gx::CLR_RGBA, gx::RGBA8, 0);
        gx.set_vtx_attr_fmt(0, gx::VA_TEX0, gx::TEX_ST, gx::F32, 0);
    }

    fn direct_emit(gx: &mut Gx) {
        gx.begin(gx::TRIANGLES, 0, 3);
        for &(x, y, s, t, c) in &[
            (-0.8f32, -0.8f32, 0.0f32, 0.0f32, 0xFF0000FFu32),
            (0.8, -0.8, 1.0, 0.0, 0xFF00FF00),
            (0.0, 0.8, 0.5, 1.0, 0xFFFF0000),
        ] {
            gx.position_3f32(x, y, -1.0);
            gx.normal_3f32(0.0, 0.0, 1.0);
            gx.color_1u32(c);
            gx.tex_coord_2f32(s, t);
        }
        gx.end();
    }
}
