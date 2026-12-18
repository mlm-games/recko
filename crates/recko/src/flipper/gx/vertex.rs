use super::constants::*;
use super::math::{Vec3, unpack_rgba};
use super::regs::{self, *};
use super::{GraphicsProcessor, draw};
use crate::host::{
    Attribute, AttributeSource, ColorAttribute, ColorFormat, DrawSegment, DrawState, DrawVertex, RenderSink,
    ScalarFormat, VertexDecodeKey,
};
use crate::mmio::{Mmio, RamView};
#[cfg(all(
    feature = "jit",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")
))]
use crate::system::ExecutionMode;
use crate::system::SystemId;
use std::io::{Cursor, Read};

#[cfg(all(
    feature = "jit",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")
))]
use super::jit;

#[derive(Default)]
struct VertexMatrixCache {
    index: Option<u8>,
    normal: [f32; 9],
    position: [f32; 12],
}

impl VertexMatrixCache {
    fn get(&mut self, index: u8, pos_base: usize, nrm_base: usize, xf: &[u32]) -> ([f32; 9], [f32; 12]) {
        if self.index != Some(index) {
            self.index = Some(index);
            self.normal = std::array::from_fn(|i| f32::from_bits(xf[nrm_base + i]));
            self.position = std::array::from_fn(|i| f32::from_bits(xf[pos_base + i]));
        }
        (self.normal, self.position)
    }
}

fn transform_3x4(m: &[f32; 12], v: [f32; 3]) -> Vec3 {
    Vec3(
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[3],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2] + m[7],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2] + m[11],
    )
}

#[derive(Clone, Copy)]
pub(super) struct DrawBatchEntry {
    pub cmd: u8,
    pub vertex_count: usize,
    pub expanded: bool,
}

fn filter_skipped_vertices(
    data: &[u8],
    entries: &[DrawBatchEntry],
    vcd: VcdLo,
    stride: usize,
    out_data: &mut Vec<u8>,
    out_entries: &mut Vec<DrawBatchEntry>,
) -> bool {
    let position = vcd.position();
    if !matches!(position, AttributeType::Index8 | AttributeType::Index16) {
        return false;
    }

    let first = vcd.mtx_idx_count();
    let last = first + position.size() - 1;
    let skipped = |vertex: &[u8]| vertex[first] == 0xff && vertex[last] == 0xff;
    if !data.chunks_exact(stride).any(skipped) {
        return false;
    }

    out_data.clear();
    out_data.reserve(data.len());
    out_entries.clear();

    let mut start = 0;
    for entry in entries {
        let end = start + entry.vertex_count * stride;
        let mut vertex_count = 0;

        for vertex in data[start..end].chunks_exact(stride) {
            if !skipped(vertex) {
                out_data.extend_from_slice(vertex);
                vertex_count += 1;
            }
        }

        out_entries.push(DrawBatchEntry {
            cmd: entry.cmd,
            vertex_count,
            expanded: false,
        });
        start = end;
    }

    true
}

/// Parsed vertex format descriptor from CP/VAT registers.
struct VertexFormat {
    vat_a: VatA,
    pos_base: usize,
    pos_stride: usize,
    pos_data_size: usize,
    nrm_base_addr: usize,
    nrm_stride: usize,
    nrm_data_size: usize,
    tex_attrs: [AttributeType; 8],
    tex_data_sizes: [usize; 8],
    tex_fmts: [ComponentFormat; 8],
    tex_shifts: [u8; 8],
    tex_cnts: [TexCount; 8],
    tex_bases: [usize; 8],
    tex_strides: [usize; 8],
    vertex_stride: usize,
    has_pnmtxidx: bool,
    has_tex_mtx_idx: [bool; 8],
    default_pos_mtx_idx: u8,
    default_tex_mtx_idx: [u8; 8],
    pos_attr: AttributeType,
    nrm_attr: AttributeType,
    clr0_attr: AttributeType,
    clr0_base: usize,
    clr0_stride: usize,
    clr0_data_size: usize,
    clr1_attr: AttributeType,
    clr1_base: usize,
    clr1_stride: usize,
    clr1_data_size: usize,
    pos_le: bool,
    nrm_le: bool,
    clr0_le: bool,
    clr1_le: bool,
    tex_le: [bool; 8],
}

impl GraphicsProcessor {
    #[cfg_attr(feature = "hotpath", hotpath::measure)]
    pub(super) fn create_draw_batch<const SYSTEM: SystemId>(
        &mut self,
        mmio: &mut Mmio<SYSTEM>,
        renderer: &mut dyn RenderSink,
        data: &[u8],
        entries: &[DrawBatchEntry],
    ) {
        #[cfg(feature = "gx-stats")]
        let _gx_stats_t0 = std::time::Instant::now();

        let Some(first) = entries.first() else {
            return;
        };

        let cmd = first.cmd;

        let vertex_format_index = (cmd & 0b111) as usize;
        let vertex_stride = super::fifo::vertex_stride_from_cp(&self.cp_regs, vertex_format_index);

        if vertex_stride == 0 {
            tracing::warn!("draw call with zero vertex stride, skipping");
            return;
        }

        let vertex_count: usize = entries.iter().map(|entry| entry.vertex_count).sum();
        debug_assert_eq!(data.len(), vertex_count * vertex_stride);
        debug_assert!(entries.iter().all(|entry| (entry.cmd & 7) == (cmd & 7)));

        // Resolve any texture slots whose descriptor regs changed since the
        // last draw. Done lazily here (not at BP write time) because games
        // write SETMODE0/SETIMAGE0-3 in arbitrary order; only at draw time is
        // the descriptor guaranteed consistent. Runs before the recorder so
        // recorded draws reference the resolved textures.
        if self.tex_dirty != 0 {
            self.defer_pending_efb_writebacks(mmio);

            if self.dirty_texture_overlaps_efb_writeback(mmio, renderer) {
                renderer.flush_efb_copies(&mut mmio.ram_view_mut());
                mmio.clear_deferred_efb_writebacks();
            }

            self.snapshot_dirty_textures(renderer, &mmio.ram_view());
        }

        if self.recorder.as_ref().is_some_and(|rec| rec.is_recording()) {
            let vf = self.build_vertex_format(cmd);
            let view = mmio.ram_view();
            let mip_levels: [u32; 8] = std::array::from_fn(|slot| self.texture_mip_levels(slot));
            let preloaded: [bool; 8] = std::array::from_fn(|slot| self.texture_is_preloaded(slot));
            let rec = self.recorder.as_deref_mut().unwrap();
            let mut offset = 0;

            for entry in entries {
                let len = entry.vertex_count * vertex_stride;
                self::record_draw_arrays(rec, &view, &vf, &data[offset..offset + len], entry.vertex_count);
                offset += len;
            }

            for (slot, desc) in self.cur_textures.iter().enumerate() {
                if preloaded[slot] {
                    continue;
                }
                let Some(desc) = desc else {
                    continue;
                };
                let len = super::texture::mip_data_size(desc.width, desc.height, desc.format, mip_levels[slot]);
                rec.use_draw_texture(&view, desc.ram_addr as u32, len);
            }
        }

        #[cfg(feature = "gx-stats")]
        {
            self.stats.draw_calls += entries.len() as u64;
            self.stats.vertices += vertex_count as u64;
            self.stats.fifo_bytes += data.len() as u64;

            for entry in entries {
                if let Some(primitive) = draw::Primitive::from_cmd(entry.cmd) {
                    self.stats.draws_by_primitive[(primitive as usize) & 0x7] += 1;
                }
            }
        }

        let mut skip_data = std::mem::take(&mut self.skip_filter_data);
        let mut skip_entries = std::mem::take(&mut self.skip_filter_entries);
        let vcd = VcdLo::from_raw(self.cp_regs[VCD_LO_REG]);
        let (data, entries) =
            if self::filter_skipped_vertices(data, entries, vcd, vertex_stride, &mut skip_data, &mut skip_entries) {
                (skip_data.as_slice(), skip_entries.as_slice())
            } else {
                (data, entries)
            };

        let decoded_count = data.len() / vertex_stride;
        if decoded_count == 0 {
            self.skip_filter_data = skip_data;
            self.skip_filter_entries = skip_entries;

            return;
        }

        let zfreeze = GenMode::from_raw(self.bp_regs[BP_GEN_MODE]).z_freeze();

        let triangles_only = entries.iter().all(|e| {
            matches!(
                draw::Primitive::from_cmd(e.cmd),
                Some(draw::Primitive::Triangles | draw::Primitive::TriangleStrip | draw::Primitive::TriangleFan)
            )
        });
        if !zfreeze && triangles_only && renderer.wants_raw_vertices() {
            let vf = self.build_vertex_format(cmd);
            let key = self.gpu_decode_key(&vf);
            if key.supported() && renderer.accepts_raw_vertices(&key) {
                self.draw_segments_scratch.clear();
                let mut segment_base = 0u32;
                for entry in entries {
                    if let Some(primitive) = draw::Primitive::from_cmd(entry.cmd) {
                        self.draw_segments_scratch.push(DrawSegment {
                            primitive,
                            base_vertex: segment_base,
                            vertex_count: entry.vertex_count as u32,
                            uncullable: entry.expanded,
                        });
                    }
                    segment_base += entry.vertex_count as u32;
                }
                let state = self.take_draw_state(zfreeze);
                let accepted = {
                    let ram = mmio.ram_view();
                    renderer.exec_raw_draw_batch(
                        &key,
                        data,
                        &ram,
                        &self.xf_mem,
                        &self.draw_segments_scratch,
                        state.clone(),
                    )
                };
                if accepted {
                    return;
                }
                if state.is_some() {
                    self.frame_state_dirty = true;
                }
            }
        }

        // Decode directly into the renderer's vertex scratch. No
        // intermediate `draw_vertices_scratch`, no append memcpy. The
        // interpreter pushes into `verts`, and the vertex JIT writes
        // through `verts.as_mut_ptr().add(base)` then sets the new length.
        let verts = renderer.vertex_scratch();
        let base_vertex = verts.len() as u32;
        verts.reserve(decoded_count);
        self::dispatch_decode(self, mmio, cmd, data, decoded_count, verts);

        if !zfreeze {
            self.update_depth_plane(entries, &verts[base_vertex as usize..]);
        }

        let mut expanded_entries_storage: Vec<DrawBatchEntry> = Vec::new();
        let entries: &[DrawBatchEntry] = if entries.iter().any(|e| {
            matches!(
                draw::Primitive::from_cmd(e.cmd),
                Some(draw::Primitive::Lines | draw::Primitive::LineStrip | draw::Primitive::Points)
            )
        }) {
            let pm = self.projection.0;
            let vp_w = self.cur_viewport.w.max(1.0);
            let vp_h = self.cur_viewport.h.max(1.0);
            let lp = self.bp_regs[0x22];
            let line_half_px = ((lp & 0xFF) as f32) / 12.0;
            let point_half_px = (((lp >> 8) & 0xFF) as f32) / 12.0;
            let tex_offset = |field: u32| -> f32 {
                match field & 7 {
                    1 => 1.0 / 16.0,
                    2 => 1.0 / 8.0,
                    3 => 1.0 / 4.0,
                    4 => 1.0 / 2.0,
                    5 => 1.0,
                    _ => 0.0,
                }
            };
            let line_tex_offset = tex_offset((lp >> 16) & 7);
            let point_tex_offset = tex_offset((lp >> 19) & 7);
            let (line_mask, point_mask) = (0..8).fold((0u32, 0u32), |(lines, points), i| {
                let scale_reg = self.bp_regs[BP_SU_SSIZE0 + i * 2];
                (
                    lines | (((scale_reg >> 18) & 1) << i),
                    points | (((scale_reg >> 19) & 1) << i),
                )
            });
            let clip_of = |v: &DrawVertex| -> [f32; 4] {
                let vv = [v.pos_view[0], v.pos_view[1], v.pos_view[2], 1.0];
                std::array::from_fn(|row| pm[0][row] * vv[0] + pm[1][row] * vv[1] + pm[2][row] * vv[2] + pm[3][row] * vv[3])
            };
            let offset_vert = |v: &DrawVertex, off_ndc: [f32; 2]| -> DrawVertex {
                let clip = clip_of(v);
                let mut out = *v;
                if pm[0][0] != 0.0 {
                    out.pos_view[0] += off_ndc[0] * clip[3] / pm[0][0];
                }
                if pm[1][1] != 0.0 {
                    out.pos_view[1] += off_ndc[1] * clip[3] / pm[1][1];
                }
                out
            };
            let mut expanded = std::mem::take(&mut self.line_expand_scratch);
            expanded.clear();
            let mut src_off = base_vertex as usize;
            for entry in entries {
                let seg_len = entry.vertex_count;
                let seg_start = src_off;
                src_off += seg_len;
                match draw::Primitive::from_cmd(entry.cmd) {
                    Some(draw::Primitive::Lines) | Some(draw::Primitive::LineStrip) => {
                        let start = expanded.len();
                        let is_lines = matches!(draw::Primitive::from_cmd(entry.cmd), Some(draw::Primitive::Lines));
                        let pair_count = if is_lines { seg_len / 2 } else { seg_len.saturating_sub(1) };
                        for p in 0..pair_count {
                            let (ia, ib) = if is_lines {
                                (seg_start + 2 * p, seg_start + 2 * p + 1)
                            } else {
                                (seg_start + p, seg_start + p + 1)
                            };
                            let (a, b) = (&verts[ia], &verts[ib]);
                            let (ca, cb) = (clip_of(a), clip_of(b));
                            let ndc = |c: [f32; 4]| -> [f32; 2] {
                                if c[3].abs() > 1e-12 { [c[0] / c[3], c[1] / c[3]] } else { [0.0, 0.0] }
                            };
                            let (na, nb) = (ndc(ca), ndc(cb));
                            let delta_px = [(nb[0] - na[0]) * vp_w * 0.5, (nb[1] - na[1]) * vp_h * 0.5];
                            let len2 = delta_px[0] * delta_px[0] + delta_px[1] * delta_px[1];
                            let dir = if len2 > 1e-10 {
                                let inv = 1.0 / len2.sqrt();
                                [delta_px[0] * inv, delta_px[1] * inv]
                            } else {
                                [1.0, 0.0]
                            };
                            let perp = [-dir[1], dir[0]];
                            let off = [perp[0] * line_half_px * 2.0 / vp_w, perp[1] * line_half_px * 2.0 / vp_h];
                            let neg = [-off[0], -off[1]];
                            let a_neg = offset_vert(a, neg);
                            let mut a_pos = offset_vert(a, off);
                            let b_neg = offset_vert(b, neg);
                            let mut b_pos = offset_vert(b, off);
                            for v in [&mut a_pos, &mut b_pos] {
                                for (tc_idx, tc) in v.texcoords.iter_mut().enumerate() {
                                    if (line_mask >> tc_idx) & 1 == 1 {
                                        tc[1] += line_tex_offset;
                                    }
                                }
                            }
                            expanded.extend_from_slice(&[a_neg, b_neg, a_pos, b_neg, b_pos, a_pos]);
                        }
                        expanded_entries_storage.push(DrawBatchEntry {
                            cmd: DRAW_TRIANGLES_CMD,
                            vertex_count: expanded.len() - start,
                            expanded: true,
                        });
                    }
                    Some(draw::Primitive::Points) => {
                        let start = expanded.len();
                        for vi in seg_start..seg_start + seg_len {
                            let a = &verts[vi];
                            let off = [point_half_px * 2.0 / vp_w, point_half_px * 2.0 / vp_h];
                            let corners = [
                                offset_vert(a, [-off[0], -off[1]]),
                                offset_vert(a, [off[0], -off[1]]),
                                offset_vert(a, [-off[0], off[1]]),
                                offset_vert(a, [off[0], off[1]]),
                            ];
                            let mut corners = corners;
                            for (ci, v) in corners.iter_mut().enumerate() {
                                for (tc_idx, tc) in v.texcoords.iter_mut().enumerate() {
                                    if (point_mask >> tc_idx) & 1 == 0 {
                                        continue;
                                    }
                                    if ci & 1 == 1 {
                                        tc[0] += point_tex_offset;
                                    }
                                    if ci & 2 == 2 {
                                        tc[1] += point_tex_offset;
                                    }
                                }
                            }
                            expanded.extend_from_slice(&[corners[0], corners[1], corners[2], corners[1], corners[3], corners[2]]);
                        }
                        expanded_entries_storage.push(DrawBatchEntry {
                            cmd: DRAW_TRIANGLES_CMD,
                            vertex_count: expanded.len() - start,
                            expanded: true,
                        });
                    }
                    _ => {
                        let start = expanded.len();
                        expanded.extend_from_slice(&verts[seg_start..seg_start + seg_len]);
                        expanded_entries_storage.push(DrawBatchEntry {
                            cmd: entry.cmd,
                            vertex_count: expanded.len() - start,
                            expanded: false,
                        });
                    }
                }
            }
            verts.truncate(base_vertex as usize);
            verts.extend_from_slice(&expanded);
            self.line_expand_scratch = expanded;
            &expanded_entries_storage[..]
        } else {
            entries
        };

        let state = self.take_draw_state(zfreeze);
        self.draw_segments_scratch.clear();
        let mut segment_base = base_vertex;

        for entry in entries {
            let Some(primitive) = draw::Primitive::from_cmd(entry.cmd) else {
                tracing::error!(cmd = entry.cmd, "goofy draw command");
                segment_base = segment_base.wrapping_add(entry.vertex_count as u32);

                continue;
            };

            self.draw_segments_scratch.push(DrawSegment {
                primitive,
                base_vertex: segment_base,
                vertex_count: entry.vertex_count as u32,
                uncullable: entry.expanded,
            });
            segment_base = segment_base.wrapping_add(entry.vertex_count as u32);
        }

        self.skip_filter_data = skip_data;
        self.skip_filter_entries = skip_entries;

        renderer.inspect_draws(self, &self.draw_segments_scratch);

        renderer.exec_draw_batch(&self.draw_segments_scratch, state);

        #[cfg(feature = "gx-stats")]
        {
            self.stats.create_draw_call_ns += _gx_stats_t0.elapsed().as_nanos() as u64;
        }
    }

    fn take_draw_state(&mut self, zfreeze: bool) -> Option<DrawState> {
        let state = self.frame_state_dirty.then(|| {

            let tev_color_regs = self.resolve_tev_color_regs();
            let tev_orders = self.resolve_tev_orders();

            self.rebuild_lighting_cache_if_dirty();

            if self.konst_dirty {
                self.resolve_konst_colors();
                self.konst_dirty = false;
            }

            let mut indirect_matrices = [[0i32; 4]; 6];
            for (m, rows) in indirect_matrices.chunks_exact_mut(2).enumerate() {
                let mtx = &self.cur_indirect_matrices[m];
                let exp = mtx.scale_exponent();
                let r0 = mtx.row0();
                let r1 = mtx.row1();
                rows[0] = [r0[0], r0[1], r0[2], exp];
                rows[1] = [r1[0], r1[1], r1[2], exp];
            }

            let indirect_scales = [
                [
                    self.cur_indirect_scales[0].ss0() as u32,
                    self.cur_indirect_scales[0].ts0() as u32,
                    self.cur_indirect_scales[0].ss1() as u32,
                    self.cur_indirect_scales[0].ts1() as u32,
                ],
                [
                    self.cur_indirect_scales[1].ss0() as u32,
                    self.cur_indirect_scales[1].ts0() as u32,
                    self.cur_indirect_scales[1].ss1() as u32,
                    self.cur_indirect_scales[1].ts1() as u32,
                ],
            ];

            let ztex2 = TevZtex2::from_raw(self.bp_regs[BP_TEV_ZTEX2]);

            let dst_alpha = DstAlpha::from_raw(self.bp_regs[BP_PE_CMODE1]);
            DrawState {
                dst_alpha: (dst_alpha.enable() && self.cur_pe_control.pixel_format().has_alpha())
                    .then_some(dst_alpha.alpha()),
                fog_color: self.fog_color,
                fog_a: self.fog_a,
                fog_b: self.fog_b,
                fog_c: self.fog_c,
                fog_type: self.fog_type,
                fog_range_center_ndc: {
                    let w = self.cur_viewport.w.max(1.0);
                    self.fog_range_center as f32 * 2.0 / w - 1.0
                },
                fog_range_k: std::array::from_fn(|i| {
                    let src = (i & !1) | (1 - (i & 1));
                    self.fog_range_k[src] as f32 / 64.0
                }),
                fog_range_enabled: self.fog_range_enabled,
                zfreeze: zfreeze.then_some(self.zfreeze_plane),
                tev_color_env: std::array::from_fn(|i| self.cur_tev_color_env[i].raw()),
                tev_alpha_env: std::array::from_fn(|i| self.cur_tev_alpha_env[i].raw()),
                tev_orders: std::array::from_fn(|i| tev_orders[i].raw()),
                tev_ksel: std::array::from_fn(|i| self.bp_regs[BP_TEV_KSEL_0 + i]),
                tev_color_regs,
                tev_konst_colors: self.cur_tev_konst_colors,
                num_tev_stages: self.cur_num_tev_stages,
                indirect_matrices,
                indirect_scales,
                indirect_refs: self.cur_indirect_refs.raw(),
                num_indirect_stages: self.cur_num_indirect_stages,
                bump_imask: self.cur_bump_imask,
                tev_indirect: std::array::from_fn(|i| self.cur_tev_indirect[i].raw()),
                color_ctrl: self.cached_color_ctrl,
                alpha_ctrl: self.cached_alpha_ctrl,
                ambient_color: self.cached_ambient_color,
                material_color: self.cached_material_color,
                lights: self.cached_lights,
                active_texcoords: (self.xf_mem[crate::flipper::gx::constants::XF_NUM_TEXGENS] as u8).min(8),
                texgen_types: (0..8).fold(0, |types, i| {
                    types | ((TexGenReg::from_raw(self.xf_mem[XF_TEXGEN_BASE + i]).texgen_type() as u32) << (i * 3))
                }),
                texcoord_scales: std::array::from_fn(|i| (self.bp_regs[BP_SU_SSIZE0 + i] & 0xffff) + 1),
                ztex_bias: TevZtex1::from_raw(self.bp_regs[BP_TEV_ZTEX1]).bias(),
                ztex_type: ztex2.tex_type(),
                ztex_op: self.effective_ztex_op(),
            }
        });
        self.frame_state_dirty = false;
        state
    }

    fn build_vertex_format(&self, cmd: u8) -> VertexFormat {
        let fmt = (cmd & 0b111) as usize;
        let vcd_lo = VcdLo::from_raw(self.cp_regs[VCD_LO_REG]);
        let vcd_hi = VcdHi::from_raw(self.cp_regs[VCD_HI_REG]);
        let vat_a = VatA::from_raw(self.cp_regs[VATA_REG + fmt]);
        let vat_b = VatB::from_raw(self.cp_regs[VATB_REG + fmt]);
        let vat_c = VatC::from_raw(self.cp_regs[VATC_REG + fmt]);

        let attr_stream_size = |attr: AttributeType, direct_size: usize| -> usize {
            match attr {
                AttributeType::Direct => direct_size,
                AttributeType::Index8 => 1,
                AttributeType::Index16 => 2,
                AttributeType::None => 0,
            }
        };

        let pos_attr = vcd_lo.position();
        let nrm_attr = vcd_lo.normal();
        let clr0_attr = vcd_lo.color0();
        let pos_data_size = vat_a.pos_data_size();
        let nrm_data_size = vat_a.nrm_data_size();
        let clr0_data_size = vat_a.clr0_data_size();

        let mtx_idx_size = vcd_lo.mtx_idx_count();
        let pos_stream_size = attr_stream_size(pos_attr, pos_data_size);
        let nrm_stream_size = vat_a.nrm_stream_size(nrm_attr);
        let clr0_stream_size = attr_stream_size(clr0_attr, clr0_data_size);
        let clr1_attr = vcd_lo.color1();
        let clr1_data_size = vat_a.clr1_data_size();
        let clr1_stream_size = attr_stream_size(clr1_attr, clr1_data_size);

        let tex_attrs = [
            vcd_hi.tex0(),
            vcd_hi.tex1(),
            vcd_hi.tex2(),
            vcd_hi.tex3(),
            vcd_hi.tex4(),
            vcd_hi.tex5(),
            vcd_hi.tex6(),
            vcd_hi.tex7(),
        ];
        let tex_data_sizes = [
            vat_a.tex0_data_size(),
            vat_b.tex1_data_size(),
            vat_b.tex2_data_size(),
            vat_b.tex3_data_size(),
            vat_b.tex4_data_size(),
            vat_c.tex5_data_size(),
            vat_c.tex6_data_size(),
            vat_c.tex7_data_size(),
        ];
        let tex_fmts = [
            vat_a.tex0_fmt(),
            vat_b.tex1_fmt(),
            vat_b.tex2_fmt(),
            vat_b.tex3_fmt(),
            vat_b.tex4_fmt(),
            vat_c.tex5_fmt(),
            vat_c.tex6_fmt(),
            vat_c.tex7_fmt(),
        ];
        let tex_shifts = [
            vat_a.tex0_shift(),
            vat_b.tex1_shift(),
            vat_b.tex2_shift(),
            vat_b.tex3_shift(),
            vat_c.tex4_shift(),
            vat_c.tex5_shift(),
            vat_c.tex6_shift(),
            vat_c.tex7_shift(),
        ];
        let tex_cnts = [
            vat_a.tex0_cnt(),
            vat_b.tex1_cnt(),
            vat_b.tex2_cnt(),
            vat_b.tex3_cnt(),
            vat_b.tex4_cnt(),
            vat_c.tex5_cnt(),
            vat_c.tex6_cnt(),
            vat_c.tex7_cnt(),
        ];
        let tex_stream_sizes: [usize; 8] = std::array::from_fn(|i| attr_stream_size(tex_attrs[i], tex_data_sizes[i]));
        let tex_bases: [usize; 8] = std::array::from_fn(|i| self.cp_regs[ARRAY_BASE_REG + ARRAY_TEX0 + i] as usize);
        let tex_strides: [usize; 8] = std::array::from_fn(|i| self.cp_regs[ARRAY_STRIDE_REG + ARRAY_TEX0 + i] as usize);

        let has_pnmtxidx = vcd_lo.pos_nrm_mtx_idx();
        let has_tex_mtx_idx = [
            vcd_lo.tex0_mtx_idx(),
            vcd_lo.tex1_mtx_idx(),
            vcd_lo.tex2_mtx_idx(),
            vcd_lo.tex3_mtx_idx(),
            vcd_lo.tex4_mtx_idx(),
            vcd_lo.tex5_mtx_idx(),
            vcd_lo.tex6_mtx_idx(),
            vcd_lo.tex7_mtx_idx(),
        ];

        let mtx_index_a = MatrixIndex0::from_raw(self.xf_mem[XF_MATRIX_INDEX_A]);
        let mtx_index_b = MatrixIndex1::from_raw(self.xf_mem[XF_MATRIX_INDEX_B]);
        let default_pos_mtx_idx = mtx_index_a.pos_mtx_idx();
        let default_tex_mtx_idx = [
            mtx_index_a.tex_mtx_idx(0),
            mtx_index_a.tex_mtx_idx(1),
            mtx_index_a.tex_mtx_idx(2),
            mtx_index_a.tex_mtx_idx(3),
            mtx_index_b.tex_mtx_idx(4),
            mtx_index_b.tex_mtx_idx(5),
            mtx_index_b.tex_mtx_idx(6),
            mtx_index_b.tex_mtx_idx(7),
        ];

        let vertex_stride = mtx_idx_size
            + pos_stream_size
            + nrm_stream_size
            + clr0_stream_size
            + clr1_stream_size
            + tex_stream_sizes.iter().sum::<usize>();

        VertexFormat {
            vat_a,
            pos_base: self.cp_regs[ARRAY_BASE_REG + ARRAY_POS] as usize,
            pos_stride: self.cp_regs[ARRAY_STRIDE_REG + ARRAY_POS] as usize,
            pos_data_size,
            clr0_base: self.cp_regs[ARRAY_BASE_REG + ARRAY_CLR0] as usize,
            clr0_stride: self.cp_regs[ARRAY_STRIDE_REG + ARRAY_CLR0] as usize,
            clr0_data_size,
            nrm_base_addr: self.cp_regs[ARRAY_BASE_REG + ARRAY_NRM] as usize,
            nrm_stride: self.cp_regs[ARRAY_STRIDE_REG + ARRAY_NRM] as usize,
            nrm_data_size,
            tex_attrs,
            tex_data_sizes,
            tex_fmts,
            tex_shifts,
            tex_cnts,
            tex_bases,
            tex_strides,
            vertex_stride,
            has_pnmtxidx,
            has_tex_mtx_idx,
            default_pos_mtx_idx,
            default_tex_mtx_idx,
            pos_attr,
            nrm_attr,
            clr0_attr,
            clr1_attr,
            clr1_base: self.cp_regs[ARRAY_BASE_REG + ARRAY_CLR1] as usize,
            clr1_stride: self.cp_regs[ARRAY_STRIDE_REG + ARRAY_CLR1] as usize,
            clr1_data_size,
            pos_le: self.array_le_mask & (1 << ARRAY_POS) != 0,
            nrm_le: self.array_le_mask & (1 << ARRAY_NRM) != 0,
            clr0_le: self.array_le_mask & (1 << ARRAY_CLR0) != 0,
            clr1_le: self.array_le_mask & (1 << ARRAY_CLR1) != 0,
            tex_le: std::array::from_fn(|i| self.array_le_mask & (1 << (ARRAY_TEX0 + i)) != 0),
        }
    }

    fn decode_vertex(&self, cur: &mut Cursor<&[u8]>, data: &[u8], ram: &RamView<'_>, vf: &VertexFormat, matrices: &mut VertexMatrixCache) -> DrawVertex {
        // Resolve an indexed vertex attribute (positions, normals, colors,
        // texcoords) to a slice in whichever bank holds it. If the address
        // falls outside both MEM1 and MEM2, fall back to a zero-filled
        // buffer.
        fn fetch<'a>(
            view: &'a RamView<'_>,
            addr: usize,
            len: usize,
            scratch: &'a mut [u8],
            le: bool,
            chunk: usize,
        ) -> &'a [u8] {
            if let Some(s) = view.slice(addr, len) {
                if le && chunk > 1 && len <= scratch.len() {
                    scratch[..len].copy_from_slice(s);
                    for c in scratch[..len].chunks_mut(chunk) {
                        c.reverse();
                    }
                    &scratch[..len]
                } else {
                    s
                }
            } else {
                tracing::warn!(
                    addr = format!("{addr:#010X}"),
                    len,
                    "vertex attribute fetch unmapped, using zeros"
                );
                let n = len.min(scratch.len());
                scratch[..n].fill(0);
                &scratch[..n]
            }
        }

        let mut scratch = [0u8; 32];
        // Read per-vertex position/normal matrix index, or use register default
        let pos_mtx_idx = if vf.has_pnmtxidx {
            let mut buf = [0u8; 1];
            // A truncated FIFO must not panic the emulator.
            if cur.read_exact(&mut buf).is_err() {
                return DrawVertex::default();
            }
            buf[0] & 0x3F
        } else {
            vf.default_pos_mtx_idx
        };

        // Read per-vertex texture matrix indices, or use register defaults
        let mut tex_mtx_idx = vf.default_tex_mtx_idx;
        for i in 0..8 {
            if vf.has_tex_mtx_idx[i] {
                let mut buf = [0u8; 1];
                if cur.read_exact(&mut buf).is_err() {
                    return DrawVertex::default();
                }
                tex_mtx_idx[i] = buf[0];
            }
        }

        // Derive per-vertex position and normal matrix bases
        let pos_mtx_base = pos_mtx_idx as usize * XF_POS_MTX_STRIDE;
        let nrm_mtx_idx = (pos_mtx_idx as usize) & 31;
        let nrm_mtx_base = XF_NRM_MTX_BASE + nrm_mtx_idx * 3;
        let (nrm_mtx, pos_mtx) = matrices.get(pos_mtx_idx, pos_mtx_base, nrm_mtx_base, &self.xf_mem);

        // Read position
        let position = if vf.pos_attr == AttributeType::Direct {
            let start = cur.position() as usize;
            cur.set_position(cur.position() + vf.pos_data_size as u64);
            decode_position(&data[start..start + vf.pos_data_size], &vf.vat_a)
        } else {
            let pos_index = read_index(cur, vf.pos_attr);
            let pos_addr = vf.pos_base + pos_index * vf.pos_stride;
            decode_position(
                fetch(ram, pos_addr, vf.pos_data_size, &mut scratch, vf.pos_le, vf.vat_a.pos_fmt().size()),
                &vf.vat_a,
            )
        };

        let (normal, binormal, tangent) = if vf.nrm_attr == AttributeType::Direct {
            let start = cur.position() as usize;
            cur.set_position(cur.position() + vf.nrm_data_size as u64);
            decode_nbt(&data[start..start + vf.nrm_data_size], &vf.vat_a)
        } else if vf.nrm_attr != AttributeType::None {
            let nrm_index = read_index(cur, vf.nrm_attr);
            if vf.vat_a.nrm_index3() && vf.vat_a.nrm_cnt() == regs::NrmCount::Nbt {
                let bin_index = read_index(cur, vf.nrm_attr);
                let tan_index = read_index(cur, vf.nrm_attr);
                let triple = vf.vat_a.nrm_fmt().size() * 3;
                let normal = decode_normal(
                    fetch(ram, vf.nrm_base_addr + nrm_index * vf.nrm_stride, triple, &mut scratch, vf.nrm_le, vf.vat_a.nrm_fmt().size()),
                    &vf.vat_a,
                );
                let binormal = decode_normal(
                    fetch(ram, vf.nrm_base_addr + bin_index * vf.nrm_stride, triple, &mut scratch, vf.nrm_le, vf.vat_a.nrm_fmt().size()),
                    &vf.vat_a,
                );
                let tangent = decode_normal(
                    fetch(ram, vf.nrm_base_addr + tan_index * vf.nrm_stride, triple, &mut scratch, vf.nrm_le, vf.vat_a.nrm_fmt().size()),
                    &vf.vat_a,
                );
                (normal, binormal, tangent)
            } else {
                let nrm_addr = vf.nrm_base_addr + nrm_index * vf.nrm_stride;
                decode_nbt(
                    fetch(ram, nrm_addr, vf.nrm_data_size, &mut scratch, vf.nrm_le, vf.vat_a.nrm_fmt().size()),
                    &vf.vat_a,
                )
            }
        } else {
            ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        };

        // Read color0
        let color0 = if vf.clr0_attr == AttributeType::None {
            [1.0, 1.0, 1.0, 1.0]
        } else if vf.clr0_attr == AttributeType::Direct {
            let start = cur.position() as usize;
            cur.set_position(cur.position() + vf.clr0_data_size as u64);
            decode_color(&data[start..start + vf.clr0_data_size], vf.vat_a.clr0_fmt())
        } else {
            let clr0_index = read_index(cur, vf.clr0_attr);
            let clr0_addr = vf.clr0_base + clr0_index * vf.clr0_stride;
            decode_color(
                fetch(
                    ram,
                    clr0_addr,
                    vf.clr0_data_size,
                    &mut scratch,
                    vf.clr0_le,
                    color_chunk_size(vf.vat_a.clr0_fmt()),
                ),
                vf.vat_a.clr0_fmt(),
            )
        };

        // Read color1
        let color1 = if vf.clr1_attr == AttributeType::None {
            [1.0, 1.0, 1.0, 1.0]
        } else if vf.clr1_attr == AttributeType::Direct {
            let start = cur.position() as usize;
            cur.set_position(cur.position() + vf.clr1_data_size as u64);
            decode_color(&data[start..start + vf.clr1_data_size], vf.vat_a.clr1_fmt())
        } else {
            let clr1_index = read_index(cur, vf.clr1_attr);
            let clr1_addr = vf.clr1_base + clr1_index * vf.clr1_stride;
            decode_color(
                fetch(
                    ram,
                    clr1_addr,
                    vf.clr1_data_size,
                    &mut scratch,
                    vf.clr1_le,
                    color_chunk_size(vf.vat_a.clr1_fmt()),
                ),
                vf.vat_a.clr1_fmt(),
            )
        };

        // Read all texcoords (tex0-tex7)
        let mut raw_texcoords: [Option<[f32; 2]>; 8] = [None; 8];
        for tc in 0..8 {
            let tc_attr = vf.tex_attrs[tc];
            let tc_data_size = vf.tex_data_sizes[tc];
            if tc_attr == AttributeType::None {
                continue;
            }
            raw_texcoords[tc] = Some(if tc_attr == AttributeType::Direct {
                let start = cur.position() as usize;
                cur.set_position(cur.position() + tc_data_size as u64);
                decode_texcoord(
                    &data[start..start + tc_data_size],
                    vf.tex_fmts[tc],
                    vf.tex_shifts[tc],
                    vf.tex_cnts[tc],
                )
            } else {
                let tc_index = read_index(cur, tc_attr);
                let tc_addr = vf.tex_bases[tc] + tc_index * vf.tex_strides[tc];
                decode_texcoord(
                    fetch(
                        ram,
                        tc_addr,
                        tc_data_size,
                        &mut scratch,
                        vf.tex_le[tc],
                        vf.tex_fmts[tc].size(),
                    ),
                    vf.tex_fmts[tc],
                    vf.tex_shifts[tc],
                    vf.tex_cnts[tc],
                )
            });
        }

        // Transform position and normal to view space (per-vertex matrix dependent)
        let normal_view = Vec3::from(normal).transform(&nrm_mtx).normalize();
        let pos_view = transform_3x4(&pos_mtx, position);
        let binormal_view = Vec3::from(binormal).transform(&nrm_mtx);
        let tangent_view = Vec3::from(tangent).transform(&nrm_mtx);

        let mut texcoords: [[f32; 3]; 8] = [[0.0, 0.0, 1.0]; 8];
        self.apply_all_texgens(
            position,
            normal,
            tangent,
            binormal,
            [pos_view.0, pos_view.1, pos_view.2],
            [tangent_view.0, tangent_view.1, tangent_view.2],
            [binormal_view.0, binormal_view.1, binormal_view.2],
            &raw_texcoords,
            &tex_mtx_idx,
            &mut texcoords,
        );

        DrawVertex {
            position,
            color0,
            color1,
            normal: [normal_view.0, normal_view.1, normal_view.2],
            pos_view: [pos_view.0, pos_view.1, pos_view.2],
            texcoords,
        }
    }

    fn rebuild_lighting_cache_if_dirty(&mut self) {
        if !self.lighting_dirty {
            return;
        }

        self.cached_color_ctrl = [
            regs::ChanCtrl::from_raw(self.xf_mem[XF_COLOR_CTRL0]),
            regs::ChanCtrl::from_raw(self.xf_mem[XF_COLOR_CTRL1]),
        ];

        self.cached_alpha_ctrl = [
            regs::ChanCtrl::from_raw(self.xf_mem[XF_ALPHA_CTRL0]),
            regs::ChanCtrl::from_raw(self.xf_mem[XF_ALPHA_CTRL1]),
        ];

        self.cached_ambient_color = [
            unpack_rgba(self.xf_mem[XF_AMBIENT_COLOR0]),
            unpack_rgba(self.xf_mem[XF_AMBIENT_COLOR1]),
        ];

        self.cached_material_color = [
            unpack_rgba(self.xf_mem[XF_MATERIAL_COLOR0]),
            unpack_rgba(self.xf_mem[XF_MATERIAL_COLOR1]),
        ];

        for i in 0..8 {
            let base = XF_LIGHT_BASE + i * XF_LIGHT_STRIDE;

            self.cached_lights[i].color = unpack_rgba(self.xf_mem[base + XF_LIGHT_COLOR]);

            self.cached_lights[i].cosatt = [
                f32::from_bits(self.xf_mem[base + XF_LIGHT_A0]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_A0 + 1]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_A0 + 2]),
                0.0,
            ];

            self.cached_lights[i].distatt = [
                f32::from_bits(self.xf_mem[base + XF_LIGHT_K0]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_K0 + 1]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_K0 + 2]),
                0.0,
            ];

            self.cached_lights[i].position = [
                f32::from_bits(self.xf_mem[base + XF_LIGHT_PX]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_PX + 1]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_PX + 2]),
                0.0,
            ];

            self.cached_lights[i].direction = [
                f32::from_bits(self.xf_mem[base + XF_LIGHT_NX]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_NX + 1]),
                f32::from_bits(self.xf_mem[base + XF_LIGHT_NX + 2]),
                0.0,
            ];
        }

        self.lighting_dirty = false;
    }
}

fn record_draw_arrays(
    rec: &mut super::recorder::FifoRecorder,
    ram: &RamView<'_>,
    vf: &VertexFormat,
    data: &[u8],
    vertex_count: usize,
) {
    let attr_stream_size = |attr: AttributeType, direct_size: usize| -> usize {
        match attr {
            AttributeType::Direct => direct_size,
            AttributeType::Index8 => 1,
            AttributeType::Index16 => 2,
            AttributeType::None => 0,
        }
    };

    let mut offset = 0usize;
    offset += vf.has_pnmtxidx as usize;
    for has in vf.has_tex_mtx_idx {
        offset += has as usize;
    }

    let mut scan = |offset: usize, attr: AttributeType, base: usize, stride: usize, data_size: usize| {
        self::scan_indexed_component(
            rec,
            ram,
            data,
            vf.vertex_stride,
            vertex_count,
            offset,
            attr,
            base,
            stride,
            data_size,
        );
    };

    scan(offset, vf.pos_attr, vf.pos_base, vf.pos_stride, vf.pos_data_size);
    offset += attr_stream_size(vf.pos_attr, vf.pos_data_size);

    scan(offset, vf.nrm_attr, vf.nrm_base_addr, vf.nrm_stride, vf.nrm_data_size);
    offset += vf.vat_a.nrm_stream_size(vf.nrm_attr);

    scan(offset, vf.clr0_attr, vf.clr0_base, vf.clr0_stride, vf.clr0_data_size);
    offset += attr_stream_size(vf.clr0_attr, vf.clr0_data_size);

    scan(offset, vf.clr1_attr, vf.clr1_base, vf.clr1_stride, vf.clr1_data_size);
    offset += attr_stream_size(vf.clr1_attr, vf.clr1_data_size);

    for tc in 0..8 {
        scan(
            offset,
            vf.tex_attrs[tc],
            vf.tex_bases[tc],
            vf.tex_strides[tc],
            vf.tex_data_sizes[tc],
        );
        offset += attr_stream_size(vf.tex_attrs[tc], vf.tex_data_sizes[tc]);
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_indexed_component(
    rec: &mut super::recorder::FifoRecorder,
    ram: &RamView<'_>,
    data: &[u8],
    vertex_stride: usize,
    vertex_count: usize,
    offset: usize,
    attr: AttributeType,
    base: usize,
    stride: usize,
    data_size: usize,
) {
    let idx_size = match attr {
        AttributeType::Index8 => 1,
        AttributeType::Index16 => 2,
        _ => return,
    };

    // All-ones indices skip the vertex on real hardware.
    let mut max_index: Option<usize> = None;
    for v in 0..vertex_count {
        let p = v * vertex_stride + offset;
        if p + idx_size > data.len() {
            break;
        }
        let index = if idx_size == 1 {
            match data[p] {
                0xFF => continue,
                i => i as usize,
            }
        } else {
            match u16::from_be_bytes([data[p], data[p + 1]]) {
                0xFFFF => continue,
                i => i as usize,
            }
        };
        if max_index.is_none_or(|m| index > m) {
            max_index = Some(index);
        }
    }

    if let Some(max) = max_index {
        let len = stride * max + data_size;
        rec.use_memory(ram, base as u32, len, super::recorder::MemoryUpdateType::VertexStream);
    }
}

fn read_index(cur: &mut Cursor<&[u8]>, attr: AttributeType) -> usize {
    match attr {
        AttributeType::Index8 => {
            let mut buf = [0u8; 1];
            if cur.read_exact(&mut buf).is_err() {
                return 0;
            }
            buf[0] as usize
        }
        AttributeType::Index16 => {
            let mut buf = [0u8; 2];
            if cur.read_exact(&mut buf).is_err() {
                return 0;
            }
            u16::from_be_bytes(buf) as usize
        }
        _ => 0,
    }
}

#[inline(always)]
fn decode_position(data: &[u8], vat: &VatA) -> [f32; 3] {
    let num = vat.pos_cnt().components();
    let recip = 1.0f32 / ((1u32 << vat.pos_shift()) as f32);
    self::decode_components::<3>(data, num, vat.pos_fmt(), recip)
}

#[inline(always)]
fn decode_nbt(data: &[u8], vat: &VatA) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let normal = decode_normal(data, vat);
    if vat.nrm_cnt() != regs::NrmCount::Nbt {
        return (normal, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
    }
    let step = vat.nrm_fmt().size() * 3;
    let read = |i: usize| {
        data.get(i * step..(i + 1) * step)
            .map_or([0.0; 3], |slice| decode_normal(slice, vat))
    };
    (normal, read(1), read(2))
}

#[inline(always)]
fn decode_normal(data: &[u8], vat: &VatA) -> [f32; 3] {
    let cnt = vat.nrm_cnt().components().min(3);
    let fmt = vat.nrm_fmt();
    let recip = match fmt {
        ComponentFormat::U8 | ComponentFormat::S8 => 1.0f32 / 64.0,
        ComponentFormat::U16 | ComponentFormat::S16 => 1.0f32 / 16384.0,
        ComponentFormat::F32 => 1.0f32,
    };
    self::decode_components::<3>(data, cnt, fmt, recip)
}

#[inline(always)]
fn decode_texcoord(data: &[u8], fmt: ComponentFormat, shift: u8, cnt: TexCount) -> [f32; 2] {
    let num = cnt.components();
    let recip = 1.0f32 / ((1u32 << shift) as f32);
    let r3 = self::decode_components::<3>(data, num, fmt, recip);
    [r3[0], r3[1]]
}

#[inline(always)]
fn decode_components<const N: usize>(data: &[u8], num: usize, fmt: ComponentFormat, recip: f32) -> [f32; N] {
    let mut result = [0.0f32; N];

    match fmt {
        ComponentFormat::U8 => {
            for i in 0..num {
                result[i] = data[i] as f32 * recip;
            }
        }
        ComponentFormat::S8 => {
            for i in 0..num {
                result[i] = (data[i] as i8) as f32 * recip;
            }
        }
        ComponentFormat::U16 => {
            for i in 0..num {
                let off = i * 2;
                result[i] = u16::from_be_bytes([data[off], data[off + 1]]) as f32 * recip;
            }
        }
        ComponentFormat::S16 => {
            for i in 0..num {
                let off = i * 2;
                result[i] = i16::from_be_bytes([data[off], data[off + 1]]) as f32 * recip;
            }
        }
        ComponentFormat::F32 => {
            for i in 0..num {
                let off = i * 4;
                result[i] = f32::from_bits(u32::from_be_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                ]));
            }
        }
    }

    result
}

fn color_chunk_size(fmt: regs::ColorFormat) -> usize {
    match fmt {
        regs::ColorFormat::Rgb565 | regs::ColorFormat::Rgba4 => 2,
        regs::ColorFormat::Rgba6 => 3,
        _ => 1,
    }
}

fn decode_color(data: &[u8], fmt: regs::ColorFormat) -> [f32; 4] {
    match fmt {
        regs::ColorFormat::Rgb565 => {
            let raw = u16::from_be_bytes([data[0], data[1]]);
            let r = ((raw >> 11) & 0x1F) as f32 / 31.0;
            let g = ((raw >> 5) & 0x3F) as f32 / 63.0;
            let b = (raw & 0x1F) as f32 / 31.0;
            [r, g, b, 1.0]
        }
        regs::ColorFormat::Rgb8 => [
            data[0] as f32 / 255.0,
            data[1] as f32 / 255.0,
            data[2] as f32 / 255.0,
            1.0,
        ],
        regs::ColorFormat::Rgbx8 => [
            data[0] as f32 / 255.0,
            data[1] as f32 / 255.0,
            data[2] as f32 / 255.0,
            1.0,
        ],
        regs::ColorFormat::Rgba4 => {
            let raw = u16::from_be_bytes([data[0], data[1]]);
            let r = ((raw >> 12) & 0xF) as f32 / 15.0;
            let g = ((raw >> 8) & 0xF) as f32 / 15.0;
            let b = ((raw >> 4) & 0xF) as f32 / 15.0;
            let a = (raw & 0xF) as f32 / 15.0;
            [r, g, b, a]
        }
        regs::ColorFormat::Rgba6 => {
            let raw = u32::from_be_bytes([0, data[0], data[1], data[2]]);
            let r = ((raw >> 18) & 0x3F) as f32 / 63.0;
            let g = ((raw >> 12) & 0x3F) as f32 / 63.0;
            let b = ((raw >> 6) & 0x3F) as f32 / 63.0;
            let a = (raw & 0x3F) as f32 / 63.0;
            [r, g, b, a]
        }
        regs::ColorFormat::Rgba8 => {
            let r = data[0] as f32 / 255.0;
            let g = data[1] as f32 / 255.0;
            let b = data[2] as f32 / 255.0;
            let a = data[3] as f32 / 255.0;
            [r, g, b, a]
        }
    }
}

#[cfg_attr(feature = "hotpath", hotpath::measure)]
fn dispatch_decode<const SYSTEM: SystemId>(
    gp: &mut GraphicsProcessor,
    mmio: &mut Mmio<SYSTEM>,
    #[cfg_attr(
        not(all(
            feature = "jit",
            any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")
        )),
        allow(unused_variables)
    )]
    cmd: u8,
    data: &[u8],
    vertex_count: usize,
    verts: &mut Vec<DrawVertex>,
) {
    #[cfg(all(
        feature = "jit",
        any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")
    ))]
    if gp.execution_mode == ExecutionMode::Jit {
        let vat_index = (cmd & 0b111) as usize;
        let key = jit::VtxKey::from_cp_regs(&gp.cp_regs, vat_index, gp.array_le_mask & 0xFFF);
        let mut arrays_regs = [0u32; 24];
        arrays_regs[..12].copy_from_slice(&gp.cp_regs[ARRAY_BASE_REG..ARRAY_BASE_REG + 12]);
        arrays_regs[12..].copy_from_slice(&gp.cp_regs[ARRAY_STRIDE_REG..ARRAY_STRIDE_REG + 12]);
        let arrays_ok = if gp.jit_vtx_arrays_key == Some(key) && gp.jit_vtx_arrays_regs == arrays_regs {
            gp.jit_vtx_arrays_ok
        } else {
            let view = mmio.ram_view();
            let ok = jit::resolve_arrays_for_draw(&gp.cp_regs, &key, view.mem1, view.mem2, &mut gp.jit_vtx_arrays);
            gp.jit_vtx_arrays_key = Some(key);
            gp.jit_vtx_arrays_regs = arrays_regs;
            gp.jit_vtx_arrays_ok = ok;
            ok
        };
        if arrays_ok {
            #[cfg(feature = "vtx-jit-validate")]
            let base = verts.len();

            let parser = jit::ParserKey::new(key, &gp.xf_mem);
            gp.jit_vtx
                .decode(parser, &gp.xf_mem, &gp.jit_vtx_arrays, data, vertex_count, verts);

            #[cfg(feature = "vtx-jit-validate")]
            {
                let vf = gp.build_vertex_format(cmd);
                self::run_validator(gp, mmio, cmd, key, data, vertex_count, &vf, verts, base);
            }
            return;
        }
    }

    let vf = gp.build_vertex_format(cmd);
    self::run_interpreter(gp, mmio, data, vertex_count, &vf, verts);
}

#[cfg_attr(feature = "hotpath", hotpath::measure(label = "vtx_run_interpreter"))]
fn run_interpreter<const SYSTEM: SystemId>(
    gp: &mut GraphicsProcessor,
    mmio: &mut Mmio<SYSTEM>,
    data: &[u8],
    vertex_count: usize,
    vf: &VertexFormat,
    verts: &mut Vec<DrawVertex>,
) {
    self::decode_vertices(gp, mmio, data, vertex_count, vf, verts);
}

fn decode_vertices<const SYSTEM: SystemId>(
    gp: &mut GraphicsProcessor,
    mmio: &mut Mmio<SYSTEM>,
    data: &[u8],
    vertex_count: usize,
    vf: &VertexFormat,
    dest: &mut Vec<DrawVertex>,
) {
    let view = mmio.ram_view();
    let mut cur = Cursor::new(data);
    let mut matrices = VertexMatrixCache::default();
    for _ in 0..vertex_count {
        let v = gp.decode_vertex(&mut cur, data, &view, vf, &mut matrices);
        dest.push(v);
    }
}

#[cfg(feature = "vtx-jit-validate")]
fn run_validator<const SYSTEM: SystemId>(
    gp: &mut GraphicsProcessor,
    mmio: &mut Mmio<SYSTEM>,
    cmd: u8,
    key: jit::VtxKey,
    data: &[u8],
    vertex_count: usize,
    vf: &VertexFormat,
    verts: &[DrawVertex],
    base: usize,
) {
    let mut interp_buf = std::mem::take(&mut gp.jit_vtx_validator.interp_scratch);
    interp_buf.clear();
    interp_buf.reserve(vertex_count);

    self::decode_vertices(gp, mmio, data, vertex_count, vf, &mut interp_buf);

    let ctx = jit::validate::CompareCtx {
        key,
        draw_cmd: cmd,
        vertex_count: vertex_count as u32,
    };
    let jit_slice = &verts[base..base + vertex_count];
    let mismatches = jit::validate::compare_draw_vertices(jit_slice, &interp_buf, &ctx);
    gp.jit_vtx_validator.record(&ctx, &mismatches);

    gp.jit_vtx_validator.interp_scratch = interp_buf;
}

fn attribute_source(attr: AttributeType) -> AttributeSource {
    match attr {
        AttributeType::Direct => AttributeSource::Direct,
        AttributeType::Index8 => AttributeSource::Index8,
        AttributeType::Index16 => AttributeSource::Index16,
        AttributeType::None => AttributeSource::Direct,
    }
}

fn scalar_format(fmt: ComponentFormat) -> ScalarFormat {
    match fmt {
        ComponentFormat::U8 => ScalarFormat::U8,
        ComponentFormat::S8 => ScalarFormat::S8,
        ComponentFormat::U16 => ScalarFormat::U16,
        ComponentFormat::S16 => ScalarFormat::S16,
        ComponentFormat::F32 => ScalarFormat::F32,
    }
}

fn color_format(fmt: regs::ColorFormat) -> ColorFormat {
    match fmt {
        regs::ColorFormat::Rgb565 => ColorFormat::Rgb565,
        regs::ColorFormat::Rgba4 => ColorFormat::Rgba4,
        regs::ColorFormat::Rgb8 => ColorFormat::Rgb8,
        regs::ColorFormat::Rgba6 => ColorFormat::Rgba6,
        regs::ColorFormat::Rgbx8 => ColorFormat::Rgbx8,
        regs::ColorFormat::Rgba8 => ColorFormat::Rgba8,
    }
}

fn normal_shift(fmt: ComponentFormat) -> u8 {
    match fmt {
        ComponentFormat::U8 | ComponentFormat::S8 => 6,
        ComponentFormat::U16 | ComponentFormat::S16 => 14,
        ComponentFormat::F32 => 0,
    }
}

impl GraphicsProcessor {
    fn gpu_decode_key(&self, vf: &VertexFormat) -> VertexDecodeKey {
        let mut offset = 0u32;
        let mut pnmtxidx = Attribute::default();
        if vf.has_pnmtxidx {
            pnmtxidx = Attribute {
                offset,
                count: 1,
                format: ScalarFormat::U8,
                ..Default::default()
            };
            offset += 1;
        }
        let mut tex_mtxidx = [Attribute::default(); 8];
        for (slot, attr) in tex_mtxidx.iter_mut().enumerate() {
            if vf.has_tex_mtx_idx[slot] {
                *attr = Attribute {
                    offset,
                    count: 1,
                    format: ScalarFormat::U8,
                    ..Default::default()
                };
                offset += 1;
            }
        }

        let stream = |attr: AttributeType, direct: usize| -> u32 {
            match attr {
                AttributeType::Direct => direct as u32,
                AttributeType::Index8 => 1,
                AttributeType::Index16 => 2,
                AttributeType::None => 0,
            }
        };
        let scalar_attr = |offset: u32, count: u8, fmt: ComponentFormat, shift: u8, source: AttributeType, base: usize, stride: usize, little_endian: bool| {
            Attribute {
                offset,
                count,
                format: scalar_format(fmt),
                shift,
                source: attribute_source(source),
                array_base: base as u32,
                array_stride: stride as u32,
                little_endian,
            }
        };

        let pos_offset = offset;
        offset += stream(vf.pos_attr, vf.pos_data_size);
        let nrm_offset = offset;
        offset += vf.vat_a.nrm_stream_size(vf.nrm_attr) as u32;
        let clr0_offset = offset;
        offset += stream(vf.clr0_attr, vf.clr0_data_size);
        let clr1_offset = offset;
        offset += stream(vf.clr1_attr, vf.clr1_data_size);
        let tex_offsets: [u32; 8] = std::array::from_fn(|i| {
            let here = offset;
            offset += stream(vf.tex_attrs[i], vf.tex_data_sizes[i]);
            here
        });

        VertexDecodeKey {
            stride: vf.vertex_stride as u32,
            pos: scalar_attr(
                pos_offset,
                if vf.pos_attr == AttributeType::None {
                    0
                } else {
                    vf.vat_a.pos_cnt().components() as u8
                },
                vf.vat_a.pos_fmt(),
                vf.vat_a.pos_shift(),
                vf.pos_attr,
                vf.pos_base,
                vf.pos_stride,
                vf.pos_le,
            ),
            nrm: scalar_attr(
                nrm_offset,
                if vf.nrm_attr == AttributeType::None {
                    0
                } else {
                    vf.vat_a.nrm_cnt().components() as u8
                },
                vf.vat_a.nrm_fmt(),
                normal_shift(vf.vat_a.nrm_fmt()),
                vf.nrm_attr,
                vf.nrm_base_addr,
                vf.nrm_stride,
                vf.nrm_le,
            ),
            clr0: (vf.clr0_attr != AttributeType::None).then_some(ColorAttribute {
                offset: clr0_offset,
                format: color_format(vf.vat_a.clr0_fmt()),
                source: attribute_source(vf.clr0_attr),
                array_base: vf.clr0_base as u32,
                array_stride: vf.clr0_stride as u32,
                little_endian: vf.clr0_le,
            }),
            clr1: (vf.clr1_attr != AttributeType::None).then_some(ColorAttribute {
                offset: clr1_offset,
                format: color_format(vf.vat_a.clr1_fmt()),
                source: attribute_source(vf.clr1_attr),
                array_base: vf.clr1_base as u32,
                array_stride: vf.clr1_stride as u32,
                little_endian: vf.clr1_le,
            }),
            tex: std::array::from_fn(|i| {
                scalar_attr(
                    tex_offsets[i],
                    if vf.tex_attrs[i] == AttributeType::None {
                        0
                    } else {
                        vf.tex_cnts[i].components() as u8
                    },
                    vf.tex_fmts[i],
                    vf.tex_shifts[i],
                    vf.tex_attrs[i],
                    vf.tex_bases[i],
                    vf.tex_strides[i],
                    vf.tex_le[i],
                )
            }),
            pnmtxidx,
            tex_mtxidx,
            nrm_index3: vf.vat_a.nrm_index3() && vf.vat_a.nrm_cnt() == regs::NrmCount::Nbt,
            ram_base: 0,
            num_texgens: (self.xf_mem[XF_NUM_TEXGENS] as u8).min(8),
        }
    }
}
