use super::GraphicsProcessor;
use super::constants::*;
use super::regs::*;

impl GraphicsProcessor {
    pub fn apply_all_texgens(
        &self,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        binormal: [f32; 3],
        pos_view: [f32; 3],
        tangent_view: [f32; 3],
        binormal_view: [f32; 3],
        raw_texcoords: &[Option<[f32; 2]>; 8],
        tex_mtx_indices: &[u8; 8],
        out_texcoords: &mut [[f32; 3]; 8],
    ) {
        let num_texgens = (self.xf_mem[XF_NUM_TEXGENS] as usize).min(8);

        for tg in 0..num_texgens {
            out_texcoords[tg] = self.compute_texgen(
                tg,
                position,
                normal,
                tangent,
                binormal,
                pos_view,
                tangent_view,
                binormal_view,
                raw_texcoords,
                tex_mtx_indices,
            );
        }

        for tg in num_texgens..8 {
            out_texcoords[tg] = match raw_texcoords[tg] {
                Some(st) => [st[0], st[1], 1.0],
                None => [0.0, 0.0, 1.0],
            };
        }
    }

    pub fn compute_texgen(
        &self,
        texgen_idx: usize,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        binormal: [f32; 3],
        pos_view: [f32; 3],
        tangent_view: [f32; 3],
        binormal_view: [f32; 3],
        raw_texcoords: &[Option<[f32; 2]>; 8],
        tex_mtx_indices: &[u8; 8],
    ) -> [f32; 3] {
        let tg = TexGenReg::from_raw(self.xf_mem[XF_TEXGEN_BASE + texgen_idx]);

        if tg.texgen_type() == super::regs::TexGenType::EmbossMap {
            let light_base = XF_LIGHT_BASE + tg.emboss_light() as usize * XF_LIGHT_STRIDE;
            let light_pos: [f32; 3] = [XF_LIGHT_PX, XF_LIGHT_PX + 1, XF_LIGHT_PX + 2]
                .map(|i| f32::from_bits(self.xf_mem[light_base + i]));
            let ldir = [light_pos[0] - pos_view[0], light_pos[1] - pos_view[1], light_pos[2] - pos_view[2]];
            let len = (ldir[0] * ldir[0] + ldir[1] * ldir[1] + ldir[2] * ldir[2]).sqrt();
            let ldir = if len > 1e-10 { [ldir[0] / len, ldir[1] / len, ldir[2] / len] } else { [0.0; 3] };
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let src_tc = raw_texcoords[tg.emboss_source() as usize].unwrap_or([0.0, 0.0]);
            return [src_tc[0] + dot(ldir, tangent_view), src_tc[1] + dot(ldir, binormal_view), 1.0];
        }

        let src = self.select_texgen_source(&tg, position, normal, tangent, binormal, raw_texcoords);

        let input = match tg.input_form() {
            super::regs::TexGenInputForm::Ab11 => [src[0], src[1], 1.0, 1.0],
            super::regs::TexGenInputForm::Abc1 => [src[0], src[1], src[2], 1.0],
        };

        let tex_mtx_base = tex_mtx_indices[texgen_idx] as usize * XF_POS_MTX_STRIDE;

        let (s, t, q) = self.apply_tex_matrix(&tg, tex_mtx_base, &input);

        let (s, t, q) = if self.xf_mem[XF_DUAL_TEX_ENABLE] != 0 {
            let dt = DualTexGenReg::from_raw(self.xf_mem[XF_DUALTEX_BASE + texgen_idx]);
            self.apply_dual_texgen(s, t, q, &dt)
        } else {
            (s, t, q)
        };

        // Return (s, t, q) as a 3-component vector. The perspective divide
        // (s/q, t/q) is deferred to the fragment shader so the rasterizer
        // can perform correct perspective-correct interpolation.
        //
        // When q is 0, the GameCube uses a special path (Dolphin
        // VertexShaderGen.cpp): clamp(xy / 2, -1, 1) with q set to 0.
        // The fragment shader checks for q~=0 and uses xy directly.
        if q.abs() < f32::EPSILON {
            [(s / 2.0).clamp(-1.0, 1.0), (t / 2.0).clamp(-1.0, 1.0), 0.0]
        } else {
            [s, t, q]
        }
    }

    fn select_texgen_source(
        &self,
        tg: &TexGenReg,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        binormal: [f32; 3],
        raw_texcoords: &[Option<[f32; 2]>; 8],
    ) -> [f32; 3] {
        match tg.source_row() {
            super::regs::TexGenSrc::Pos => position,
            super::regs::TexGenSrc::Nrm => normal,
            super::regs::TexGenSrc::BinNrm => binormal,
            super::regs::TexGenSrc::Tangent => tangent,
            super::regs::TexGenSrc::Tex0 => {
                let t = raw_texcoords[0].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex1 => {
                let t = raw_texcoords[1].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex2 => {
                let t = raw_texcoords[2].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex3 => {
                let t = raw_texcoords[3].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex4 => {
                let t = raw_texcoords[4].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex5 => {
                let t = raw_texcoords[5].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex6 => {
                let t = raw_texcoords[6].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            super::regs::TexGenSrc::Tex7 => {
                let t = raw_texcoords[7].unwrap_or([0.0, 0.0]);
                [t[0], t[1], 1.0]
            }
            // TODO: ???
            _ => [0.0, 0.0, 1.0],
        }
    }

    #[inline(always)]
    fn apply_tex_matrix(&self, tg: &TexGenReg, tex_mtx_base: usize, input: &[f32; 4]) -> (f32, f32, f32) {
        let m: [f32; 12] = std::array::from_fn(|i| f32::from_bits(self.xf_mem[tex_mtx_base + i]));
        let s = m[0] * input[0] + m[1] * input[1] + m[2] * input[2] + m[3] * input[3];
        let t = m[4] * input[0] + m[5] * input[1] + m[6] * input[2] + m[7] * input[3];

        match tg.projection() {
            super::regs::TexGenProjection::St => (s, t, 1.0),
            super::regs::TexGenProjection::Stq => {
                let q = m[8] * input[0] + m[9] * input[1] + m[10] * input[2] + m[11] * input[3];
                (s, t, q)
            }
        }
    }

    #[inline(always)]
    fn apply_dual_texgen(&self, s: f32, t: f32, q: f32, dt: &DualTexGenReg) -> (f32, f32, f32) {
        let post_base = XF_POST_MTX_BASE + dt.post_mtx_idx() as usize * 4;
        let (ns, nt, nq) = if dt.normalize() {
            let inv_q = if q.abs() > f32::EPSILON { 1.0 / q } else { 1.0 };
            (s * inv_q, t * inv_q, inv_q)
        } else {
            (s, t, q)
        };

        let m: [f32; 12] = std::array::from_fn(|i| f32::from_bits(self.xf_mem[post_base + i]));

        let ps = m[0] * ns + m[1] * nt + m[2] * nq + m[3];
        let pt = m[4] * ns + m[5] * nt + m[6] * nq + m[7];
        let pq = m[8] * ns + m[9] * nt + m[10] * nq + m[11];

        (ps, pt, pq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binrm_source_uses_binormal() {
        let mut gp = GraphicsProcessor::new();
        gp.xf_mem[XF_NUM_TEXGENS] = 1;
        gp.xf_mem[XF_TEXGEN_BASE] = 3 << 7;
        for base in [0, XF_POST_MTX_BASE] {
            for i in 0..12 {
                gp.xf_mem[base + i] = if i % 5 == 0 { 1.0f32.to_bits() } else { 0 };
            }
        }
        let out = gp.compute_texgen(
            0,
            [0.0; 3],
            [0.0; 3],
            [9.0; 3],
            [0.25, 0.5, 0.75],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            &[None; 8],
            &[0; 8],
        );
        assert_eq!(out, [0.25, 0.5, 1.0]);
    }
}
