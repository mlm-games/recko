use super::constants::*;
use super::regs::*;
use crate::flipper::gx::GraphicsProcessor;
use crate::host::RenderSink;
use crate::mmio::Mmio;
use crate::system::SystemId;

impl GraphicsProcessor {
    #[cfg_attr(feature = "hotpath", hotpath::measure)]
    pub fn drain_fifo<const SYSTEM: SystemId>(&mut self, mmio: &mut Mmio<SYSTEM>, renderer: &mut dyn RenderSink) {
        self.drain_fifo_inner(mmio, renderer, false);
    }

    /// Like `drain_fifo`, but yields after a PE token interrupt command to let
    /// the CPU run. The rest stays buffered until the next scheduled pump.
    pub fn drain_fifo_until_token<const SYSTEM: SystemId>(
        &mut self,
        mmio: &mut Mmio<SYSTEM>,
        renderer: &mut dyn RenderSink,
    ) {
        self.drain_fifo_inner(mmio, renderer, true);
    }

    fn drain_fifo_inner<const SYSTEM: SystemId>(
        &mut self,
        mmio: &mut Mmio<SYSTEM>,
        renderer: &mut dyn RenderSink,
        stop_on_token: bool,
    ) {
        let mut fifo = std::mem::take(&mut self.fifo);

        #[cfg(feature = "jit")]
        fifo.reserve(crate::flipper::gx::jit::VEC_OVERREAD_BYTES);

        let pos = self::drain_buf::<SYSTEM>(self, mmio, renderer, &fifo, stop_on_token);
        if pos > 0 {
            fifo.drain(..pos);
        }

        self.fifo = fifo;
    }
}

#[cfg_attr(feature = "hotpath", hotpath::measure)]
fn drain_buf<const SYSTEM: SystemId>(
    gp: &mut GraphicsProcessor,
    mmio: &mut Mmio<SYSTEM>,
    renderer: &mut dyn RenderSink,
    fifo: &[u8],
    stop_on_token: bool,
) -> usize {
    let mut pos = 0usize;
    loop {
        let remaining = fifo.len() - pos;
        if remaining == 0 {
            break;
        }

        let cmd = fifo[pos];
        let cmd_start = pos;

        match cmd {
            NOP_CMD | INV_VTX_CACHE_CMD => {
                pos += 1;
            }
            CP_CMD => {
                if remaining < 6 {
                    break;
                }

                let mut data = [0u8; 5];
                data.copy_from_slice(&fifo[pos + 1..pos + 6]);

                pos += 6;

                gp.load_cp(&data);
            }
            XF_CMD => {
                if remaining < 5 {
                    break;
                }

                let length = u16::from_be_bytes([fifo[pos + 1], fifo[pos + 2]]) as usize;
                let n = length + 1;
                let total = 5 + n * 4;
                if remaining < total {
                    break;
                }

                let data = &fifo[pos + 1..pos + total];

                gp.load_xf(renderer, data);

                pos += total;
            }
            BP_CMD => {
                if remaining < 5 {
                    break;
                }

                let mut data = [0u8; 4];
                data.copy_from_slice(&fifo[pos + 1..pos + 5]);

                pos += 5;

                let mut view = mmio.ram_view_mut();
                gp.load_bp(renderer, &mut view, &data);

                if stop_on_token && gp.raise_token_interrupt {
                    if let Some(rec) = gp.recorder.as_deref_mut() {
                        rec.record_command(&fifo[cmd_start..pos]);
                    }
                    break;
                }
            }
            LOAD_INDX_A_CMD | LOAD_INDX_B_CMD | LOAD_INDX_C_CMD | LOAD_INDX_D_CMD => {
                if remaining < 5 {
                    break;
                }

                let payload: [u8; 4] = fifo[pos + 1..pos + 5].try_into().unwrap();
                pos += 5;

                let index = u16::from_be_bytes([payload[0], payload[1]]);
                let descriptor = u16::from_be_bytes([payload[2], payload[3]]);
                let xf_addr = descriptor & 0x0FFF;
                let xf_count = ((descriptor >> 12) & 0xF) as u8 + 1;

                let cp_array_index = match cmd {
                    LOAD_INDX_A_CMD => ARRAY_POS_NRM_MTX,
                    LOAD_INDX_B_CMD => ARRAY_NRM_MTX,
                    LOAD_INDX_C_CMD => ARRAY_POST_MTX,
                    LOAD_INDX_D_CMD => ARRAY_LIGHT,
                    _ => unreachable!(),
                } as u8;

                let view = mmio.ram_view();
                gp.load_indexed_xf(renderer, &view, cp_array_index, index, xf_addr, xf_count);
            }
            CALL_DL_CMD => {
                if remaining < 9 {
                    break;
                }

                let phys_addr = u32::from_be_bytes(fifo[pos + 1..pos + 5].try_into().unwrap());
                let nbytes = u32::from_be_bytes(fifo[pos + 5..pos + 9].try_into().unwrap());
                pos += 9;

                let addr = (phys_addr & 0x3FFFFFFF) as usize;
                let len = nbytes as usize;
                let dl_buf: Vec<u8> = match mmio.ram_view().slice(addr, len) {
                    Some(slice) => {
                        let mut buf = std::mem::take(&mut gp.dl_scratch);
                        buf.clear();
                        buf.extend_from_slice(slice);

                        #[cfg(feature = "jit")]
                        buf.reserve(crate::flipper::gx::jit::VEC_OVERREAD_BYTES);

                        buf
                    }
                    None => {
                        tracing::warn!(
                            addr = format_args!("{addr:#010X}").to_string(),
                            len,
                            "CallDisplayList: source not mapped"
                        );
                        continue;
                    }
                };

                let _ = self::drain_buf::<SYSTEM>(gp, mmio, renderer, &dl_buf, false);
                gp.dl_scratch = dl_buf;
            }
            GX_AURORA_CMD => {
                if remaining < 3 {
                    break;
                }
                let sub = u16::from_be_bytes([fifo[pos + 1], fifo[pos + 2]]);
                let be32 = |o: usize| u32::from_be_bytes([fifo[o], fifo[o + 1], fifo[o + 2], fifo[o + 3]]);
                let bef = |o: usize| f32::from_bits(be32(o));
                let ram_base = mmio.ram_view().mem1.as_ptr() as u64;
                match sub {
                    0x0001 => {
                        if remaining < 27 {
                            break;
                        }
                        let v: [f32; 6] = std::array::from_fn(|i| bef(pos + 3 + i * 4));
                        let xf = [
                            v[2] / 2.0,
                            -v[3] / 2.0,
                            (v[5] - v[4]) * 1.6777215e7,
                            342.0 + v[0] + v[2] / 2.0,
                            342.0 + v[1] + v[3] / 2.0,
                            v[5] * 1.6777215e7,
                        ];
                        for (i, f) in xf.iter().enumerate() {
                            gp.xf_mem[XF_VIEWPORT_BASE + i] = f.to_bits();
                        }
                        gp.rebuild_viewport();
                        renderer.exec(crate::host::GxAction::SetViewport(gp.cur_viewport));
                        pos += 27;
                    }
                    0x0002 => {
                        if remaining < 19 {
                            break;
                        }
                        let (left, top, wd, ht) = (be32(pos + 3), be32(pos + 7), be32(pos + 11), be32(pos + 15));
                        gp.bp_regs[BP_SU_SCIS_TL] = (top + 342) | ((left + 342) << 12);
                        gp.bp_regs[BP_SU_SCIS_BR] =
                            (top + ht.saturating_sub(1) + 342) | ((left + wd.saturating_sub(1) + 342) << 12);
                        gp.recompute_scissor();
                        renderer.exec(crate::host::GxAction::SetScissor(gp.cur_scissor));
                        pos += 19;
                    }
                    0x0003 => {
                        if remaining < 67 {
                            break;
                        }
                        let m: [f32; 16] = std::array::from_fn(|i| bef(pos + 3 + i * 4));
                        let perspective = m[14] == -1.0;
                        let ty: u32 = if perspective { 0 } else { 1 };
                        let pm = if perspective {
                            [m[0], m[2], m[5], m[6], m[10], m[11]]
                        } else {
                            [m[0], m[3], m[5], m[7], m[10], m[11]]
                        };
                        for (i, f) in pm.iter().enumerate() {
                            gp.xf_mem[XF_PROJECTION_BASE + i] = f.to_bits();
                        }
                        gp.xf_mem[XF_PROJECTION_END] = ty;
                        gp.rebuild_projection();
                        renderer.exec(crate::host::GxAction::SetProjection {
                            matrix: gp.projection.0,
                            is_perspective: ty == 0,
                        });
                        pos += 67;
                    }
                    0x0010..=0x001F => {
                        if remaining < 16 {
                            break;
                        }
                        let idx = (sub & 0xF) as usize;
                        let addr = u64::from_be_bytes([
                            fifo[pos + 3],
                            fifo[pos + 4],
                            fifo[pos + 5],
                            fifo[pos + 6],
                            fifo[pos + 7],
                            fifo[pos + 8],
                            fifo[pos + 9],
                            fifo[pos + 10],
                        ]);
                        let view = mmio.ram_view();
                        let mem_len = view.mem1.len() as u64;
                        let phys = if addr >= ram_base && addr < ram_base + mem_len {
                            (addr - ram_base) as u32
                        } else if let Some(tag) = view.external_tag(addr as usize) {
                            tag
                        } else {
                            gp.synth_copy_addr(addr)
                        };
                        gp.cp_regs[ARRAY_BASE_REG + idx] = phys;
                        if fifo[pos + 15] != 0 {
                            gp.array_le_mask |= 1 << idx;
                        } else {
                            gp.array_le_mask &= !(1 << idx);
                        }
                        pos += 16;
                    }
                    0x0020 | 0x0022 => {
                        if remaining < 5 {
                            break;
                        }
                        let len = u16::from_be_bytes([fifo[pos + 3], fifo[pos + 4]]) as usize;
                        if remaining < 5 + len {
                            break;
                        }
                        pos += 5 + len;
                    }
                    0x0021 => {
                        pos += 3;
                    }
                    0x0030 => {
                        if remaining < 37 {
                            break;
                        }
                        pos += 37;
                    }
                    0x0031 => {
                        if remaining < 26 {
                            break;
                        }
                        pos += 26;
                    }
                    0x0032 | 0x0033 => {
                        if remaining < 7 {
                            break;
                        }
                        pos += 7;
                    }
                    0x0034 => {
                        if remaining < 11 {
                            break;
                        }
                        pos += 11;
                    }
                    0x0034 => {
                        if remaining < 11 {
                            break;
                        }
                        let addr = u64::from_be_bytes([
                            fifo[pos + 3],
                            fifo[pos + 4],
                            fifo[pos + 5],
                            fifo[pos + 6],
                            fifo[pos + 7],
                            fifo[pos + 8],
                            fifo[pos + 9],
                            fifo[pos + 10],
                        ]);
                        let mem_len = mmio.ram_view().mem1.len() as u64;
                        let phys = if addr >= ram_base && addr < ram_base + mem_len {
                            (addr - ram_base) as u32
                        } else {
                            gp.copy_addr_for(addr).unwrap_or(0)
                        };
                        gp.forget_copy_addr(addr);
                        if phys != 0 || (addr >= ram_base && addr < ram_base + mem_len) {
                            renderer.exec(crate::host::GxAction::InvalidateEfbCopies { dest_addr: phys });
                        }
                        pos += 11;
                    }
                    0x0035 => {
                        if remaining < 19 {
                            break;
                        }
                        let (left, top, wd, ht) = (be32(pos + 3), be32(pos + 7), be32(pos + 11), be32(pos + 15));
                        gp.bp_regs[BP_PE_COPY_SRC] = left | (top << 10);
                        gp.bp_regs[BP_PE_COPY_DIMS] =
                            wd.saturating_sub(1) | (ht.saturating_sub(1) << 10);
                        pos += 19;
                    }
                    0x0036 => {
                        if remaining < 16 {
                            break;
                        }
                        let (wd, ht, _fmt) = (be32(pos + 3), be32(pos + 7), be32(pos + 11));
                        gp.tex_copy_dst_w = wd;
                        gp.tex_copy_dst_h = ht;
                        pos += 16;
                    }
                    0x0037 => {
                        if remaining < 11 {
                            break;
                        }
                        let addr = u64::from_be_bytes([
                            fifo[pos + 3],
                            fifo[pos + 4],
                            fifo[pos + 5],
                            fifo[pos + 6],
                            fifo[pos + 7],
                            fifo[pos + 8],
                            fifo[pos + 9],
                            fifo[pos + 10],
                        ]);
                        let mem_len = mmio.ram_view().mem1.len() as u64;
                        let phys = if addr >= ram_base && addr < ram_base + mem_len {
                            (addr - ram_base) as u32
                        } else {
                            gp.synth_copy_addr(addr)
                        };
                        gp.bp_regs[BP_PE_COPY_DST] = (phys >> 5) & 0xFF_FFFF;
                        pos += 11;
                    }
                    0x0038 => {
                        renderer.request_efb_depth_snapshot();
                        pos += 3;
                    }
                    0x0039 => {
                        if remaining < 11 {
                            break;
                        }
                        let width = be32(pos + 3);
                        let height = be32(pos + 7);
                        if width > 0 && height > 0 {
                            renderer.exec(crate::host::GxAction::BeginOffscreen { width, height });
                        }
                        pos += 11;
                    }
                    0x003A => {
                        renderer.exec(crate::host::GxAction::EndOffscreen);
                        pos += 3;
                    }
                    0x1000 => {
                        if remaining < 23 {
                            break;
                        }
                        pos += 23;
                    }
                    0x0040 => {
                        if remaining < 8 {
                            break;
                        }
                        let draw_cmd = fifo[pos + 3];
                        let byte_len = be32(pos + 4) as usize;
                        if remaining < 8 + byte_len {
                            break;
                        }
                        let fmt = (draw_cmd & 0b111) as usize;
                        let stride = gp.vertex_stride(fmt);
                        if stride > 0 && byte_len % stride == 0 {
                            let entry = [super::vertex::DrawBatchEntry {
                                cmd: draw_cmd,
                                vertex_count: byte_len / stride,
                                expanded: false,
                            }];
                            let data = &fifo[pos + 8..pos + 8 + byte_len];
                            gp.create_draw_batch(mmio, renderer, data, &entry);
                        }
                        pos += 8 + byte_len;
                    }
                    0x0041 => {
                        if remaining < 10 {
                            break;
                        }
                        let draw_cmd = fifo[pos + 3];
                        let vtx_count = u16::from_be_bytes([fifo[pos + 4], fifo[pos + 5]]) as usize;
                        let index_count = be32(pos + 6) as usize;
                        let fmt = (draw_cmd & 0b111) as usize;
                        let stride = gp.vertex_stride(fmt);
                        let total = 10 + index_count * 2 + vtx_count * stride;
                        if remaining < total {
                            break;
                        }
                        if stride > 0 {
                            let verts = &fifo[pos + 10 + index_count * 2..pos + total];
                            let idx_base = pos + 10;
                            let mut expanded = Vec::with_capacity(index_count * stride);
                            for i in 0..index_count {
                                let vi = u16::from_le_bytes([fifo[idx_base + i * 2], fifo[idx_base + i * 2 + 1]]) as usize;
                                if vi < vtx_count {
                                    expanded.extend_from_slice(&verts[vi * stride..(vi + 1) * stride]);
                                } else {
                                    expanded.extend_from_slice(&verts[..stride]);
                                }
                            }
                            #[cfg(feature = "jit")]
                            expanded.reserve(crate::flipper::gx::jit::VEC_OVERREAD_BYTES);
                            let entry = [super::vertex::DrawBatchEntry {
                                cmd: draw_cmd,
                                vertex_count: index_count,
                                expanded: false,
                            }];
                            gp.create_draw_batch(mmio, renderer, &expanded, &entry);
                        }
                        pos += total;
                    }
                    _ => {
                        static AURORA_UNKNOWN_LOGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        let n = AURORA_UNKNOWN_LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 8 {
                            eprintln!("recko-gx: unknown GX_AURORA subcommand {sub:#06x} at fifo pos {pos}");
                        }
                        return pos;
                    }
                }
            }
            DRAW_COMMANDS_START..=DRAW_COMMANDS_END => {
                if remaining < 3 {
                    break;
                }

                let count = u16::from_be_bytes([fifo[pos + 1], fifo[pos + 2]]) as usize;
                let vertex_format_index = (cmd & 0b111) as usize;
                let vertex_data_len = count * gp.vertex_stride(vertex_format_index);
                if count > 20_000 {
                    static ABSURD_LOGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let n = ABSURD_LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 8 {
                        eprintln!(
                            "recko-gx: absurd draw cmd={cmd:#04x} fmt={vertex_format_index} count={count} stride={} vcdlo={:#010x} vcdhi={:#010x} vatA={:#010x} vatB={:#010x} vatC={:#010x} pos={:#010x}",
                            gp.vertex_stride(vertex_format_index),
                            gp.cp_regs[super::constants::VCD_LO_REG],
                            gp.cp_regs[super::constants::VCD_HI_REG],
                            gp.cp_regs[super::constants::VATA_REG + vertex_format_index],
                            gp.cp_regs[super::constants::VATB_REG + vertex_format_index],
                            gp.cp_regs[super::constants::VATC_REG + vertex_format_index],
                            pos,
                        );
                        let lo = pos.saturating_sub(24);
                        let hi = (pos + 16).min(fifo.len());
                        let ctx: Vec<String> = fifo[lo..hi].iter().map(|b| format!("{b:02x}")).collect();
                        eprintln!("recko-gx: absurd context bytes[{lo}..{hi}] = {}", ctx.join(" "));
                    }
                }
                let total = 3 + vertex_data_len;
                if remaining < total {
                    break;
                }

                let batch_enabled = !gp.recorder.as_ref().is_some_and(|rec| rec.is_recording());

                if batch_enabled && vertex_data_len != 0 {
                    let stride = vertex_data_len / count.max(1);
                    let mut batch_data = std::mem::take(&mut gp.draw_batch_data);
                    let mut batch_entries = std::mem::take(&mut gp.draw_batch_entries);
                    batch_data.clear();
                    batch_entries.clear();

                    let mut scan = pos;

                    loop {
                        let scan_remaining = fifo.len() - scan;

                        if scan_remaining < 3 {
                            break;
                        }

                        let scan_cmd = fifo[scan];

                        if !matches!(scan_cmd, DRAW_COMMANDS_START..=DRAW_COMMANDS_END)
                            || (scan_cmd & 7) as usize != vertex_format_index
                        {
                            break;
                        }

                        let scan_count = u16::from_be_bytes([fifo[scan + 1], fifo[scan + 2]]) as usize;
                        let Some(scan_data_len) = scan_count.checked_mul(stride) else {
                            break;
                        };

                        let scan_total = 3 + scan_data_len;

                        if scan_remaining < scan_total {
                            break;
                        }

                        batch_entries.push(super::vertex::DrawBatchEntry {
                            cmd: scan_cmd,
                            vertex_count: scan_count,
                            expanded: false,
                        });
                        batch_data.extend_from_slice(&fifo[scan + 3..scan + scan_total]);
                        scan += scan_total;
                    }

                    #[cfg(feature = "jit")]
                    batch_data.reserve(crate::flipper::gx::jit::VEC_OVERREAD_BYTES);

                    gp.create_draw_batch(mmio, renderer, &batch_data, &batch_entries);
                    gp.draw_batch_data = batch_data;
                    gp.draw_batch_entries = batch_entries;
                    pos = scan;
                } else {
                    let vertex_data = &fifo[pos + 3..pos + total];
                    let entry = [super::vertex::DrawBatchEntry {
                        cmd,
                        vertex_count: count,
                        expanded: false,
                    }];
                    gp.create_draw_batch(mmio, renderer, vertex_data, &entry);
                    pos += total;
                }
            }
            _ => {
                static UNKNOWN_LOGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = UNKNOWN_LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 8 {
                    eprintln!("recko-gx: unknown FIFO command {cmd:#04x} at fifo pos {pos}");
                }
                break;
            }
        }

        if let Some(rec) = gp.recorder.as_deref_mut()
            && cmd != CALL_DL_CMD
        {
            rec.record_command(&fifo[cmd_start..pos]);
        }
    }

    pos
}

impl GraphicsProcessor {
    fn vertex_stride(&self, vertex_format_index: usize) -> usize {
        self::vertex_stride_from_cp(&self.cp_regs, vertex_format_index)
    }
}

pub fn vertex_stride_from_cp(cp_regs: &[u32], vertex_format_index: usize) -> usize {
    let vcd_lo = VcdLo::from_raw(cp_regs[VCD_LO_REG]);
    let vcd_hi = VcdHi::from_raw(cp_regs[VCD_HI_REG]);
    let vat_a = VatA::from_raw(cp_regs[VATA_REG + vertex_format_index]);
    let vat_b = VatB::from_raw(cp_regs[VATB_REG + vertex_format_index]);
    let vat_c = VatC::from_raw(cp_regs[VATC_REG + vertex_format_index]);

    let attr_size = |attr: AttributeType, direct_size: usize| -> usize {
        match attr {
            AttributeType::Direct => direct_size,
            AttributeType::Index8 => 1,
            AttributeType::Index16 => 2,
            AttributeType::None => 0,
        }
    };

    vcd_lo.mtx_idx_count()
        + attr_size(vcd_lo.position(), vat_a.pos_data_size())
        + vat_a.nrm_stream_size(vcd_lo.normal())
        + attr_size(vcd_lo.color0(), vat_a.clr0_data_size())
        + attr_size(vcd_lo.color1(), vat_a.clr1_data_size())
        + attr_size(vcd_hi.tex0(), vat_a.tex0_data_size())
        + attr_size(vcd_hi.tex1(), vat_b.tex1_data_size())
        + attr_size(vcd_hi.tex2(), vat_b.tex2_data_size())
        + attr_size(vcd_hi.tex3(), vat_b.tex3_data_size())
        + attr_size(vcd_hi.tex4(), vat_b.tex4_data_size())
        + attr_size(vcd_hi.tex5(), vat_c.tex5_data_size())
        + attr_size(vcd_hi.tex6(), vat_c.tex6_data_size())
        + attr_size(vcd_hi.tex7(), vat_c.tex7_data_size())
}
