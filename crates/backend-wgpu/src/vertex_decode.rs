//! GPU-side decoding of GX vertex streams into the canonical `DrawVertex`
//! layout.
//!
//! The CPU interpreter in `recko` decodes each vertex attribute in Rust and
//! applies the XF transforms before handing vertices to the render sink. This
//! module describes the same work as a small data-driven key so a compute
//! shader can do it on the GPU instead, which is how the original Aurora GX
//! implementation avoids per-vertex CPU cost. The CPU path stays as the
//! fallback for formats the key cannot express.

pub use recko::host::{Attribute, AttributeSource, ColorAttribute, ColorFormat, ScalarFormat, VertexDecodeKey};

/// Guest RAM window `[start, end)` a sink must provide to decode `key`.
pub fn ram_window(key: &VertexDecodeKey) -> (u32, u32) {
    let mut start = u32::MAX;
    let mut end = 0u32;
    let mut consider = |attr: &Attribute, read: u32| {
        if attr.source.is_indexed() {
            start = start.min(attr.array_base);
            end = end.max(attr.array_base + 256 * attr.array_stride + read);
        }
    };
    let read = |attr: &Attribute| attr.count as u32 * attr.format.size() + 4;
    consider(&key.pos, read(&key.pos));
    consider(&key.nrm, read(&key.nrm));
    for tex in &key.tex {
        consider(tex, read(tex));
    }
    for color in key.clr0.iter().chain(key.clr1.iter()) {
        if color.source.is_indexed() {
            let read = color.format.size() + 4;
            start = start.min(color.array_base);
            end = end.max(color.array_base + 256 * color.array_stride + read);
        }
    }
    if start == u32::MAX {
        (0, 4)
    } else {
        (start & !3, (end + 3) & !3)
    }
}

/// Number of `f32` lanes in a decoded vertex, matching `DrawVertex`'s layout:
/// position(3) color0(4) color1(4) normal(3) pos_view(3) texcoords(8*3).
pub const VERTEX_FLOATS: u32 = 41;

const TEXCOORD_BASE: u32 = 17;

const COLOR_UNPACK_WGSL: &str = r#"
fn unpack_rgba8(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 24u) & 0xFFu), f32((v >> 16u) & 0xFFu), f32((v >> 8u) & 0xFFu), f32(v & 0xFFu)) / 255.0;
}
fn unpack_rgb8(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 24u) & 0xFFu) / 255.0, f32((v >> 16u) & 0xFFu) / 255.0, f32((v >> 8u) & 0xFFu) / 255.0, 1.0);
}
fn unpack_rgbx8(v: u32) -> vec4<f32> { return unpack_rgb8(v); }
fn unpack_rgb565(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 11u) & 0x1Fu) / 31.0, f32((v >> 5u) & 0x3Fu) / 63.0, f32(v & 0x1Fu) / 31.0, 1.0);
}
fn unpack_rgba4(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 12u) & 0xFu) / 15.0, f32((v >> 8u) & 0xFu) / 15.0, f32((v >> 4u) & 0xFu) / 15.0, f32(v & 0xFu) / 15.0);
}
fn unpack_rgba6(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 18u) & 0x3Fu) / 63.0, f32((v >> 12u) & 0x3Fu) / 63.0, f32((v >> 6u) & 0x3Fu) / 63.0, f32(v & 0x3Fu) / 63.0);
}
"#;

fn wgsl_f32(value: f32) -> String {
    format!("{value:.10}")
}

fn scalar_expr(buf: &str, offset: &str, le: bool, format: ScalarFormat, recip: f32) -> String {
    let recip = wgsl_f32(recip);
    match format {
        ScalarFormat::U8 => format!("f32(u8_at_{buf}({offset}, {le})) * {recip}"),
        ScalarFormat::S8 => format!("f32(s8_at_{buf}({offset}, {le})) * {recip}"),
        ScalarFormat::U16 => format!("f32(u16_at_{buf}({offset}, {le})) * {recip}"),
        ScalarFormat::S16 => format!("f32(s16_at_{buf}({offset}, {le})) * {recip}"),
        ScalarFormat::F32 => format!("f32_at_{buf}({offset}, {le})"),
    }
}

/// Resolves an attribute to `(byte offset expression, buffer expression)`.
fn address_expr(
    vidx: &str,
    stride: u32,
    attr: &Attribute,
    ram_base: u32,
    slot: usize,
    uniform_arrays: bool,
) -> (String, &'static str) {
    let vbase = format!("{vidx} * {stride}u + {}u", attr.offset);
    if !attr.source.is_indexed() {
        return (vbase, "src");
    }
    let index = match attr.source {
        AttributeSource::Index8 => format!("u8_at_src({vbase}, false)"),
        AttributeSource::Index16 => format!("u16_at_src({vbase}, false)"),
        AttributeSource::Direct => unreachable!(),
    };
    if uniform_arrays {
        let row = slot / 4;
        let col = slot % 4;
        return (
            format!(
                "(draw.raw_array_base[{row}u][{col}u] + {index} * draw.raw_array_stride[{row}u][{col}u]) - draw.raw_ram_base"
            ),
            "ram",
        );
    }
    (
        format!(
            "({}u + {index} * {}u) - {}u",
            attr.array_base, attr.array_stride, ram_base
        ),
        "ram",
    )
}

fn color_address_expr(
    vidx: &str,
    stride: u32,
    attr: &ColorAttribute,
    ram_base: u32,
    slot: usize,
    uniform_arrays: bool,
) -> (String, &'static str) {
    let vbase = format!("{vidx} * {stride}u + {}u", attr.offset);
    if !attr.source.is_indexed() {
        return (vbase, "src");
    }
    let index = match attr.source {
        AttributeSource::Index8 => format!("u8_at_src({vbase}, false)"),
        AttributeSource::Index16 => format!("u16_at_src({vbase}, false)"),
        AttributeSource::Direct => unreachable!(),
    };
    if uniform_arrays {
        let row = slot / 4;
        let col = slot % 4;
        return (
            format!(
                "(draw.raw_array_base[{row}u][{col}u] + {index} * draw.raw_array_stride[{row}u][{col}u]) - draw.raw_ram_base"
            ),
            "ram",
        );
    }
    (
        format!(
            "({}u + {index} * {}u) - {}u",
            attr.array_base, attr.array_stride, ram_base
        ),
        "ram",
    )
}

fn attr_fn(
    name: &str,
    attr: &Attribute,
    stride: u32,
    ram_base: u32,
    default: &str,
    recip: f32,
    slot: usize,
    uniform_arrays: bool,
) -> String {
    let count = attr.count as usize;
    if count == 0 {
        return format!("fn fetch_{name}(vidx: u32) -> vec3<f32> {{ return {default}; }}\n");
    }
    let (base, buf) = address_expr("vidx", stride, attr, ram_base, slot, uniform_arrays);
    let size = attr.format.size();
    let components: Vec<String> = (0..count)
        .map(|i| {
            scalar_expr(
                buf,
                &format!("base + {}u", i as u32 * size),
                attr.little_endian,
                attr.format,
                recip,
            )
        })
        .collect();
    format!(
        "fn fetch_{name}(vidx: u32) -> vec{count}<f32> {{\n    let base = {base};\n    return vec{count}<f32>({});\n}}\n",
        components.join(", ")
    )
}

fn nbt_slice_fn(
    name: &str,
    attr: &Attribute,
    stride: u32,
    ram_base: u32,
    slice: u32,
    uniform_arrays: bool,
    recip: f32,
) -> String {
    let (base, buf) = address_expr("vidx", stride, attr, ram_base, 1, uniform_arrays);
    let size = attr.format.size();
    let components: Vec<String> = (0..3)
        .map(|i| {
            scalar_expr(
                buf,
                &format!("base + {}u", (slice * 3 + i) * size),
                attr.little_endian,
                attr.format,
                recip,
            )
        })
        .collect();
    format!(
        "fn fetch_{name}(vidx: u32) -> vec3<f32> {{\n    let base = {base};\n    return vec3<f32>({});\n}}\n",
        components.join(", ")
    )
}

fn texcoord_fn(slot: usize, attr: &Attribute, stride: u32, ram_base: u32, uniform_arrays: bool) -> String {
    let name = format!("fetch_tex{slot}");
    if attr.count == 0 {
        return format!("fn {name}(vidx: u32) -> vec2<f32> {{ return vec2<f32>(0.0, 0.0); }}\n");
    }
    let (base, buf) = address_expr("vidx", stride, attr, ram_base, 4 + slot, uniform_arrays);
    let size = attr.format.size();
    let recip = 1.0f32 / ((1u32 << attr.shift) as f32);
    let components: Vec<String> = (0..2)
        .map(|i| {
            scalar_expr(
                buf,
                &format!("base + {}u", i as u32 * size),
                attr.little_endian,
                attr.format,
                recip,
            )
        })
        .collect();
    format!(
        "fn {name}(vidx: u32) -> vec2<f32> {{\n    let base = {base};\n    return vec2<f32>({});\n}}\n",
        components.join(", ")
    )
}

fn byte_attr_expr(attr: &Attribute, stride: u32, ram_base: u32, uniform_arrays: bool) -> String {
    let (base, buf) = address_expr("vidx", stride, attr, ram_base, 0, uniform_arrays);
    format!("u8_at_{buf}({base}, false)")
}

fn color_expr(buf: &str, offset: &str, le: bool, format: ColorFormat) -> String {
    match format {
        ColorFormat::Rgba8 => format!("unpack_rgba8(load_u32_{buf}({offset}, false))"),
        ColorFormat::Rgb8 => format!("unpack_rgb8(load_u32_{buf}({offset}, false))"),
        ColorFormat::Rgbx8 => format!("unpack_rgbx8(load_u32_{buf}({offset}, false))"),
        ColorFormat::Rgb565 => format!("unpack_rgb565(load_u16_{buf}({offset}, {le}))"),
        ColorFormat::Rgba4 => format!("unpack_rgba4(load_u16_{buf}({offset}, {le}))"),
        ColorFormat::Rgba6 => format!("unpack_rgba6(load_u24_{buf}({offset}, {le}))"),
    }
}

fn color_fn(name: &str, attr: &ColorAttribute, stride: u32, ram_base: u32, slot: usize, uniform_arrays: bool) -> String {
    let (base, buf) = color_address_expr("vidx", stride, attr, ram_base, slot, uniform_arrays);
    format!(
        "fn {name}(vidx: u32) -> vec4<f32> {{\n    let base = {base};\n    return {};\n}}\n",
        color_expr(buf, "base", attr.little_endian, attr.format)
    )
}

fn buffer_helpers(name: &str, base: &str) -> String {
    format!(
        r#"
fn load_word_{name}(idx: u32) -> u32 {{
    let i = idx{base};
    if (i < arrayLength(&{name})) {{
        return {name}[i];
    }}
    return 0u;
}}

fn load_u32_{name}(off: u32, le: bool) -> u32 {{
    let word = off / 4u;
    let shift = (off & 3u) * 8u;
    let lo = load_word_{name}(word);
    var v = lo;
    if (shift != 0u) {{
        let hi = load_word_{name}(word + 1u);
        v = (lo >> shift) | (hi << (32u - shift));
    }}
    if (!le) {{
        v = ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);
    }}
    return v;
}}

fn u8_at_{name}(off: u32, le: bool) -> u32 {{
    let v = load_u32_{name}(off, le);
    return select(v >> 24u, v & 0xFFu, le);
}}
fn s8_at_{name}(off: u32, le: bool) -> i32 {{
    let v = select(load_u32_{name}(off, false) >> 24u, load_u32_{name}(off, true) & 0xFFu, le);
    return bitcast<i32>(v << 24u) >> 24;
}}
fn u16_at_{name}(off: u32, le: bool) -> u32 {{
    let v = load_u32_{name}(off, le);
    return select(v >> 16u, v & 0xFFFFu, le);
}}
fn s16_at_{name}(off: u32, le: bool) -> i32 {{
    let v = select(load_u32_{name}(off, false) >> 16u, load_u32_{name}(off, true) & 0xFFFFu, le);
    return bitcast<i32>(v << 16u) >> 16;
}}
fn load_u16_{name}(off: u32, le: bool) -> u32 {{
    let v = load_u32_{name}(off, false) >> 16u;
    return select(v, ((v & 0xFFu) << 8u) | (v >> 8u), le);
}}
fn load_u24_{name}(off: u32, le: bool) -> u32 {{
    let v = load_u32_{name}(off, false) >> 8u;
    return select(v, ((v & 0xFFu) << 16u) | (v & 0xFF00u) | (v >> 16u), le);
}}
fn f32_at_{name}(off: u32, le: bool) -> f32 {{
    return bitcast<f32>(load_u32_{name}(off, le));
}}
"#
    )
}

fn xf_helpers(base: &str) -> String {
    r#"
fn load_word_xf(idx: u32) -> u32 {
    let i = idx{base};
    if (i < arrayLength(&xf)) {
        return xf[i];
    }
    return 0u;
}

fn xf_f32(idx: u32) -> f32 { return bitcast<f32>(load_word_xf(idx)); }

fn texgen_source(row: u32, position: vec3<f32>, normal: vec3<f32>, tangent: vec3<f32>, binormal: vec3<f32>, raw: array<vec2<f32>, 8>) -> vec3<f32> {
    switch row {
        case 0u: { return position; }
        case 1u: { return normal; }
        case 3u: { return binormal; }
        case 4u: { return tangent; }
        case 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u: { let t = raw[row - 5u]; return vec3<f32>(t.x, t.y, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, 1.0); }
    }
}
"#
    .replace("{base}", base)
}

fn texgen_block(tg: usize, key: &VertexDecodeKey, uniform_arrays: bool) -> String {
    let stride = key.stride;
    let ram_base = key.ram_base;
    let r = format!("tg{tg}");
    let mtx_idx = if key.tex_mtxidx[tg].count > 0 {
        byte_attr_expr(&key.tex_mtxidx[tg], stride, ram_base, uniform_arrays)
    } else if tg < 4 {
        format!("(load_word_xf(0x1018u) >> {}u) & 0x3Fu", 6 + tg * 6)
    } else {
        format!("(load_word_xf(0x1019u) >> {}u) & 0x3Fu", (tg - 4) * 6)
    };
    format!(
        r#"    if ({tg}u < num_texgens) {{
        let {r} = load_word_xf({reg}u);
        if ((({r} >> 4u) & 7u) == 1u) {{
            let light_base = 0x600u + (({r} >> 15u) & 7u) * 16u;
            let light_pos = vec3<f32>(xf_f32(light_base + 10u), xf_f32(light_base + 11u), xf_f32(light_base + 12u));
            let ldir_v = light_pos - pos_view;
            let ldir_len = length(ldir_v);
            let ldir = select(vec3<f32>(0.0), ldir_v / ldir_len, ldir_len > 1e-10);
            let src_tc = raw_tc[({r} >> 12u) & 7u];
            texcoords[{tg}] = vec3<f32>(src_tc.x + dot(ldir, t3), src_tc.y + dot(ldir, b3), 1.0);
        }} else {{
            let src = texgen_source(({r} >> 7u) & 31u, position, normal_in, tangent_in, binormal_in, raw_tc);
            let input = select(vec4<f32>(src.x, src.y, 1.0, 1.0), vec4<f32>(src.x, src.y, src.z, 1.0), (({r} >> 2u) & 1u) == 1u);
            let mtx = ({mtx_idx}) * 4u;
            let s = xf_f32(mtx) * input.x + xf_f32(mtx + 1u) * input.y + xf_f32(mtx + 2u) * input.z + xf_f32(mtx + 3u) * input.w;
            let t = xf_f32(mtx + 4u) * input.x + xf_f32(mtx + 5u) * input.y + xf_f32(mtx + 6u) * input.z + xf_f32(mtx + 7u) * input.w;
            var stq = vec3<f32>(s, t, 1.0);
            if ((({r} >> 1u) & 1u) == 1u) {{
                let q = xf_f32(mtx + 8u) * input.x + xf_f32(mtx + 9u) * input.y + xf_f32(mtx + 10u) * input.z + xf_f32(mtx + 11u) * input.w;
                stq = vec3<f32>(s, t, q);
            }}
            if (load_word_xf(0x1012u) != 0u) {{
                let dt = load_word_xf(0x1050u + {tg}u);
                if (((dt >> 8u) & 1u) == 1u) {{
                    let inv_q = select(1.0, 1.0 / stq.z, abs(stq.z) > 1.1920929e-7);
                    stq = vec3<f32>(stq.x * inv_q, stq.y * inv_q, inv_q);
                }}
                let post = 0x500u + (dt & 0x3Fu) * 4u;
                stq = vec3<f32>(
                    xf_f32(post) * stq.x + xf_f32(post + 1u) * stq.y + xf_f32(post + 2u) * stq.z + xf_f32(post + 3u),
                    xf_f32(post + 4u) * stq.x + xf_f32(post + 5u) * stq.y + xf_f32(post + 6u) * stq.z + xf_f32(post + 7u),
                    xf_f32(post + 8u) * stq.x + xf_f32(post + 9u) * stq.y + xf_f32(post + 10u) * stq.z + xf_f32(post + 11u));
            }}
            if (abs(stq.z) < 1.1920929e-7) {{
                texcoords[{tg}] = vec3<f32>(clamp(stq.x / 2.0, -1.0, 1.0), clamp(stq.y / 2.0, -1.0, 1.0), 0.0);
            }} else {{
                texcoords[{tg}] = stq;
            }}
        }}
    }} else {{
        texcoords[{tg}] = vec3<f32>(raw_tc[{tg}], 1.0);
    }}
"#,
        reg = 0x1040 + tg,
    )
}

/// Generates the compute shader that decodes `key`'s vertex stream.
///
/// Bindings: 0 = raw vertex bytes (`array<u32>`), 1 = decoded floats
/// (`array<f32>`, `VERTEX_FLOATS` per vertex), 2 = XF memory
/// (`array<u32>`), 3 = guest RAM window starting at `key.ram_base`
/// (`array<u32>`).
pub fn decode_shader(key: &VertexDecodeKey, packed: bool) -> String {
    let out_stride = if packed {
        VERTEX_FLOATS - 3 * (8 - key.num_texgens as u32)
    } else {
        VERTEX_FLOATS
    };
    let stored_texcoords = if packed { key.num_texgens as usize } else { 8 };
    let stride = key.stride;
    let ram_base = key.ram_base;
    let helpers = format!(
        "{}{}{}",
        buffer_helpers("src", ""),
        buffer_helpers("ram", ""),
        xf_helpers("")
    );
    let unpack = COLOR_UNPACK_WGSL;

    let mut attrs = String::new();
    let pos_recip = 1.0f32 / ((1u32 << key.pos.shift) as f32);
    let nrm_recip = 1.0f32 / ((1u32 << key.nrm.shift) as f32);
    attrs.push_str(&attr_fn("pos", &key.pos, stride, ram_base, "vec3<f32>(0.0)", pos_recip, 0, false));
    let mut nrm = key.nrm;
    if nrm.count == 9 {
        nrm.count = 3;
    }
    attrs.push_str(&attr_fn(
        "nrm",
        &nrm,
        stride,
        ram_base,
        "vec3<f32>(0.0, 0.0, 1.0)",
        nrm_recip,
        1,
        false,
    ));
    for (slot, tex) in key.tex.iter().enumerate() {
        attrs.push_str(&texcoord_fn(slot, tex, stride, ram_base, false));
    }
    let nbt = key.nrm.count == 9;
    if nbt {
        attrs.push_str(&nbt_slice_fn("nrm_b", &key.nrm, stride, ram_base, 1, false, nrm_recip));
        attrs.push_str(&nbt_slice_fn("nrm_t", &key.nrm, stride, ram_base, 2, false, nrm_recip));
    }
    let (binormal_in, tangent_in) = if nbt {
        ("fetch_nrm_b(vidx)", "fetch_nrm_t(vidx)")
    } else {
        ("vec3<f32>(0.0, 1.0, 0.0)", "vec3<f32>(1.0, 0.0, 0.0)")
    };

    let color0_let = match key.clr0 {
        Some(color) => {
            attrs.push_str(&color_fn("fetch_color0", &color, stride, ram_base, 2, false));
            "    let color0 = fetch_color0(vidx);\n"
        }
        None => "    let color0 = vec4<f32>(1.0);\n",
    };
    let color1_let = match key.clr1 {
        Some(color) => {
            attrs.push_str(&color_fn("fetch_color1", &color, stride, ram_base, 3, false));
            "    let color1 = fetch_color1(vidx);\n"
        }
        None => "    let color1 = vec4<f32>(1.0);\n",
    };

    let pnmtxidx = if key.pnmtxidx.count > 0 {
        format!(
            "let pnmtxidx = {} & 0x3Fu;",
            byte_attr_expr(&key.pnmtxidx, stride, ram_base, false)
        )
    } else {
        "let pnmtxidx = load_word_xf(0x1018u) & 0x3Fu;".to_string()
    };

    let mut stores = String::new();
    stores.push_str(
        "    dst[base + 0u] = position.x;\n    dst[base + 1u] = position.y;\n    dst[base + 2u] = position.z;\n",
    );
    for i in 0..4 {
        stores.push_str(&format!("    dst[base + {}u] = color0[{i}];\n", 3 + i));
    }
    for i in 0..4 {
        stores.push_str(&format!("    dst[base + {}u] = color1[{i}];\n", 7 + i));
    }
    for i in 0..3 {
        stores.push_str(&format!("    dst[base + {}u] = normal[{i}];\n", 11 + i));
    }
    for i in 0..3 {
        stores.push_str(&format!("    dst[base + {}u] = pos_view[{i}];\n", 14 + i));
    }
    for slot in 0..stored_texcoords {
        stores.push_str(&format!(
            "    dst[base + {}u] = texcoords[{slot}].x;\n    dst[base + {}u] = texcoords[{slot}].y;\n    dst[base + {}u] = texcoords[{slot}].z;\n",
            TEXCOORD_BASE + slot as u32 * 3,
            TEXCOORD_BASE + slot as u32 * 3 + 1,
            TEXCOORD_BASE + slot as u32 * 3 + 2
        ));
    }
    let raw_lets: String = (0..8)
        .map(|slot| format!("    raw_tc[{slot}] = fetch_tex{slot}(vidx);\n"))
        .collect();
    let texgen_blocks: String = (0..8).map(|tg| texgen_block(tg, key, false)).collect();

    format!(
        r#"@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> xf: array<u32>;
@group(0) @binding(3) var<storage, read> ram: array<u32>;

{helpers}

{unpack}

{attrs}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let vidx = gid.x;
    let base = vidx * {out_stride}u;
    {pnmtxidx}

    let position = fetch_pos(vidx);
    let normal_in = fetch_nrm(vidx);
{color0_let}{color1_let}
    let pos_base = pnmtxidx * 4u;
    let p4 = vec4<f32>(position, 1.0);
    let pos_view = vec3<f32>(
        xf_f32(pos_base) * p4.x + xf_f32(pos_base + 1u) * p4.y + xf_f32(pos_base + 2u) * p4.z + xf_f32(pos_base + 3u),
        xf_f32(pos_base + 4u) * p4.x + xf_f32(pos_base + 5u) * p4.y + xf_f32(pos_base + 6u) * p4.z + xf_f32(pos_base + 7u),
        xf_f32(pos_base + 8u) * p4.x + xf_f32(pos_base + 9u) * p4.y + xf_f32(pos_base + 10u) * p4.z + xf_f32(pos_base + 11u));

    let nrm_base = 0x400u + (pnmtxidx & 31u) * 3u;
    let n3 = vec3<f32>(
        xf_f32(nrm_base) * normal_in.x + xf_f32(nrm_base + 1u) * normal_in.y + xf_f32(nrm_base + 2u) * normal_in.z,
        xf_f32(nrm_base + 3u) * normal_in.x + xf_f32(nrm_base + 4u) * normal_in.y + xf_f32(nrm_base + 5u) * normal_in.z,
        xf_f32(nrm_base + 6u) * normal_in.x + xf_f32(nrm_base + 7u) * normal_in.y + xf_f32(nrm_base + 8u) * normal_in.z);
    let n_len = length(n3);
    let normal = select(vec3<f32>(0.0), n3 / n_len, n_len >= 1e-10);

    var binormal_in = {binormal_in};
    var tangent_in = {tangent_in};
    let b3 = vec3<f32>(
        xf_f32(nrm_base) * binormal_in.x + xf_f32(nrm_base + 1u) * binormal_in.y + xf_f32(nrm_base + 2u) * binormal_in.z,
        xf_f32(nrm_base + 3u) * binormal_in.x + xf_f32(nrm_base + 4u) * binormal_in.y + xf_f32(nrm_base + 5u) * binormal_in.z,
        xf_f32(nrm_base + 6u) * binormal_in.x + xf_f32(nrm_base + 7u) * binormal_in.y + xf_f32(nrm_base + 8u) * binormal_in.z);
    let t3 = vec3<f32>(
        xf_f32(nrm_base) * tangent_in.x + xf_f32(nrm_base + 1u) * tangent_in.y + xf_f32(nrm_base + 2u) * tangent_in.z,
        xf_f32(nrm_base + 3u) * tangent_in.x + xf_f32(nrm_base + 4u) * tangent_in.y + xf_f32(nrm_base + 5u) * tangent_in.z,
        xf_f32(nrm_base + 6u) * tangent_in.x + xf_f32(nrm_base + 7u) * tangent_in.y + xf_f32(nrm_base + 8u) * tangent_in.z);

    var raw_tc: array<vec2<f32>, 8>;
{raw_lets}
    let num_texgens = min(load_word_xf(0x103Fu), 8u);
    var texcoords: array<vec3<f32>, 8>;
{texgen_blocks}
{stores}}}
"#
    )
}

/// Decodes `vertex_count` vertices of `raw` on the GPU and returns them in the
/// canonical `DrawVertex` layout. `ram` is the guest memory window starting at
/// `key.ram_base`, `xf` is XF register memory. Returns `None` when the key is
/// unsupported.
pub async fn decode_vertices_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key: &VertexDecodeKey,
    raw: &[u8],
    ram: &[u8],
    xf: &[u32],
    vertex_count: u32,
) -> Option<Vec<recko::host::DrawVertex>> {
    if !key.supported() || vertex_count == 0 {
        return None;
    }

    let to_words = |bytes: &[u8]| {
        let mut words = vec![0u32; bytes.len().div_ceil(4)];
        for (i, chunk) in bytes.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            words[i] = u32::from_le_bytes(word);
        }
        words
    };
    let src_data = to_words(raw);
    let ram_data = to_words(ram);

    let groups = vertex_count.div_ceil(64);
    let capacity = groups * 64;
    let out_bytes = (capacity * VERTEX_FLOATS * 4) as u64;

    let make_buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        })
    };

    let src = make_buffer(
        "gpu_vertex_src",
        (src_data.len() * 4) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&src, 0, bytemuck::cast_slice(&src_data));

    let xf_words = if xf.is_empty() { vec![0u32] } else { xf.to_vec() };
    let xf_buf = make_buffer(
        "gpu_vertex_xf",
        (xf_words.len() * 4) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&xf_buf, 0, bytemuck::cast_slice(&xf_words));

    let ram_buf = make_buffer(
        "gpu_vertex_ram",
        (ram_data.len() * 4) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&ram_buf, 0, bytemuck::cast_slice(&ram_data));

    let dst = make_buffer(
        "gpu_vertex_dst",
        out_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let staging = make_buffer(
        "gpu_vertex_staging",
        out_bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu_vertex_decode"),
        source: wgpu::ShaderSource::Wgsl(decode_shader(key, false).into()),
    });

    let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpu_vertex_decode_layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, true),
            storage_entry(3, true),
        ],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu_vertex_decode_bind_group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: src.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dst.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: xf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: ram_buf.as_entire_binding(),
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gpu_vertex_decode_pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gpu_vertex_decode_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_vertex_decode_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_vertex_decode_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&dst, 0, &staging, 0, out_bytes);
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().ok()?.ok()?;

    let data = staging.slice(..).get_mapped_range().ok()?;
    let floats: &[f32] = bytemuck::cast_slice(&data);
    let vertices = (0..vertex_count as usize)
        .map(|i| {
            let v = &floats[i * VERTEX_FLOATS as usize..(i + 1) * VERTEX_FLOATS as usize];
            let mut texcoords = [[0.0f32; 3]; 8];
            for (slot, tc) in texcoords.iter_mut().enumerate() {
                tc.copy_from_slice(&v[TEXCOORD_BASE as usize + slot * 3..TEXCOORD_BASE as usize + slot * 3 + 3]);
            }
            recko::host::DrawVertex {
                position: [v[0], v[1], v[2]],
                color0: [v[3], v[4], v[5], v[6]],
                color1: [v[7], v[8], v[9], v[10]],
                normal: [v[11], v[12], v[13]],
                pos_view: [v[14], v[15], v[16]],
                texcoords,
            }
        })
        .collect();
    drop(data);
    staging.unmap();
    Some(vertices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_shader_reads_array_addresses_from_uniforms() {
        let key = VertexDecodeKey {
            stride: 12,
            pos: Attribute {
                offset: 0,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
                source: AttributeSource::Index8,
                array_base: 0x1234,
                array_stride: 12,
                ..Default::default()
            },
            num_texgens: 0,
            ..Default::default()
        };
        let decode = decode_vs(&key, key.num_texgens);
        assert!(decode.helpers.contains("draw.raw_array_base[0u][0u]"));
        assert!(decode.helpers.contains("draw.raw_array_stride[0u][0u]"));
        assert!(!decode.helpers.contains("4660u"));
        assert!(!decode.helpers.contains("12u * "));
    }

    #[test]
    fn ram_window_covers_nbt_slices() {
        let key = VertexDecodeKey {
            stride: 34,
            nrm: Attribute {
                offset: 12,
                count: 9,
                format: ScalarFormat::F32,
                shift: 0,
                source: AttributeSource::Index8,
                array_base: 0x1000,
                array_stride: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        let (start, end) = ram_window(&key);
        assert_eq!(start, 0x1000);
        assert!(end - start >= 256 * 4 + 9 * 4 + 4);
    }

    #[test]
    fn shader_key_ignores_per_draw_addresses() {
        let mut key = VertexDecodeKey {
            stride: 12,
            pos: Attribute {
                offset: 0,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
                source: AttributeSource::Index8,
                array_base: 0x1000,
                array_stride: 12,
                ..Default::default()
            },
            ram_base: 0x1000,
            ..Default::default()
        };
        let mut other = key;
        other.pos.array_base = 0x2000;
        other.pos.array_stride = 16;
        other.ram_base = 0x0400;
        assert_eq!(key.shader_key(), other.shader_key());

        key.pos.count = 2;
        assert_ne!(key.shader_key(), other.shader_key());
    }

    #[test]
    fn rejects_unsupported_keys() {
        let mut key = VertexDecodeKey {
            stride: 36,
            pos: Attribute {
                offset: 0,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
                ..Default::default()
            },
            nrm: Attribute {
                offset: 12,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
                ..Default::default()
            },
            tex: [Attribute {
                offset: 28,
                count: 2,
                format: ScalarFormat::F32,
                shift: 0,
                ..Default::default()
            }; 8],
            ..Default::default()
        };
        assert!(key.supported());
        key.num_texgens = 1;
        assert!(key.supported());
        key.num_texgens = 0;
        key.nrm_index3 = true;
        assert!(!key.supported());
        key.nrm_index3 = false;
        key.pos.count = 2;
        assert!(!key.supported());
    }
}

#[cfg(test)]
mod shader_validation {
    use super::*;

    fn sample_key() -> VertexDecodeKey {
        VertexDecodeKey {
            stride: 36,
            pos: Attribute {
                offset: 0,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
                ..Default::default()
            },
            nrm: Attribute {
                offset: 12,
                count: 3,
                format: ScalarFormat::U16,
                shift: 14,
                ..Default::default()
            },
            clr0: Some(ColorAttribute {
                offset: 24,
                format: ColorFormat::Rgba8,
                ..Default::default()
            }),
            clr1: None,
            tex: std::array::from_fn(|i| Attribute {
                offset: 28 + i as u32 * 8,
                count: 2,
                format: ScalarFormat::S16,
                shift: 4,
                ..Default::default()
            }),
            pnmtxidx: Attribute {
                offset: 92,
                count: 1,
                format: ScalarFormat::U8,
                ..Default::default()
            },
            tex_mtxidx: std::array::from_fn(|i| Attribute {
                offset: 96 + i as u32,
                count: 1,
                format: ScalarFormat::U8,
                ..Default::default()
            }),
            nrm_index3: false,
            ram_base: 0x1000,
            num_texgens: 8,
        }
    }

    fn validate(key: &VertexDecodeKey) {
        let source = decode_shader(key, false);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|err| panic!("wgsl parse error: {}", err.emit_to_string(&source)));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("wgsl validation error: {err:?}"));
    }

    #[test]
    fn generated_shader_is_valid() {
        validate(&sample_key());

        let formats = [
            ScalarFormat::F32,
            ScalarFormat::U16,
            ScalarFormat::S16,
            ScalarFormat::U8,
            ScalarFormat::S8,
        ];
        for format in formats {
            for indexed in [false, true] {
                let source = if indexed {
                    AttributeSource::Index16
                } else {
                    AttributeSource::Direct
                };
                let attr = |offset, count, shift| Attribute {
                    offset,
                    count,
                    format,
                    shift,
                    source,
                    array_base: 0x800,
                    array_stride: 16,
                    ..Default::default()
                };
                let mut key = sample_key();
                key.pos = attr(0, 3, 2);
                key.nrm = attr(12, 3, 14);
                key.tex = std::array::from_fn(|i| attr(28 + i as u32 * 8, 2, 1));
                key.clr0 = None;
                key.clr1 = Some(ColorAttribute {
                    offset: 96,
                    format: ColorFormat::Rgb565,
                    source,
                    ..Default::default()
                });
                key.pnmtxidx = Attribute::default();
                validate(&key);
            }
        }
    }
}

/// WGSL for the raw-vertex variant of the backend vertex shader: helper
/// declarations to inject at module scope and the body of `raw_decode`.
pub struct VsDecode {
    pub helpers: String,
    pub body: String,
}

fn texgen_loop_uniform(key: &VertexDecodeKey, active_texcoords: u8) -> String {
    let active = active_texcoords.min(8);
    let b3 = nbt_transform("binormal_in");
    let t3 = nbt_transform("tangent_in");
    format!(
        r#"    let texgen_limit = min(num_texgens, {active}u);
    for (var tg = 0u; tg < texgen_limit; tg = tg + 1u) {{
        let reg = draw.texgen[tg].reg;
        if (((reg >> 4u) & 7u) == 1u) {{
            let b3 = {b3};
            let t3 = {t3};
            let light_base = 0x600u + ((reg >> 15u) & 7u) * 16u;
            let light_pos = vec3<f32>(xf_f32(light_base + 10u), xf_f32(light_base + 11u), xf_f32(light_base + 12u));
            let ldir_v = light_pos - pos_view;
            let ldir_len = length(ldir_v);
            let ldir = select(vec3<f32>(0.0), ldir_v / ldir_len, ldir_len > 1e-10);
            let src_tc = raw_tc[(reg >> 12u) & 7u];
            texcoords[tg] = vec3<f32>(src_tc.x + dot(ldir, t3), src_tc.y + dot(ldir, b3), 1.0);
        }} else {{
            let row = (reg >> 7u) & 31u;
            var src: vec3<f32>;
            switch row {{
                case 0u: {{ src = vec3<f32>(position.x, position.y, position.z); }}
                case 1u: {{ src = vec3<f32>(normal_in.x, normal_in.y, normal_in.z); }}
                case 3u: {{ src = vec3<f32>(binormal_in.x, binormal_in.y, binormal_in.z); }}
                case 4u: {{ src = vec3<f32>(tangent_in.x, tangent_in.y, tangent_in.z); }}
                case 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u: {{
                    let t = raw_tc[row - 5u];
                    src = vec3<f32>(t.x, t.y, 1.0);
                }}
                default: {{ src = vec3<f32>(0.0, 0.0, 1.0); }}
            }}
            let input = select(vec4<f32>(src.x, src.y, 1.0, 1.0), vec4<f32>(src.x, src.y, src.z, 1.0), ((reg >> 2u) & 1u) == 1u);
            let m0 = draw.texgen[tg].mtx[0];
            let m1 = draw.texgen[tg].mtx[1];
            let m2 = draw.texgen[tg].mtx[2];
            let s = m0.x * input.x + m0.y * input.y + m0.z * input.z + m0.w * input.w;
            let t = m1.x * input.x + m1.y * input.y + m1.z * input.z + m1.w * input.w;
            var stq = vec3<f32>(s, t, 1.0);
            if (((reg >> 1u) & 1u) == 1u) {{
                let q = m2.x * input.x + m2.y * input.y + m2.z * input.z + m2.w * input.w;
                stq = vec3<f32>(s, t, q);
            }}
            let dt = draw.texgen[tg].dual;
            if ((dt & 0x80000000u) != 0u) {{
                if (((dt >> 8u) & 1u) == 1u) {{
                    let inv_q = select(1.0, 1.0 / stq.z, abs(stq.z) > 1.1920929e-7);
                    stq = vec3<f32>(stq.x * inv_q, stq.y * inv_q, inv_q);
                }}
                let p0 = draw.texgen[tg].post[0];
                let p1 = draw.texgen[tg].post[1];
                let p2 = draw.texgen[tg].post[2];
                stq = vec3<f32>(
                    p0.x * stq.x + p0.y * stq.y + p0.z * stq.z + p0.w,
                    p1.x * stq.x + p1.y * stq.y + p1.z * stq.z + p1.w,
                    p2.x * stq.x + p2.y * stq.y + p2.z * stq.z + p2.w);
            }}
            if (abs(stq.z) < 1.1920929e-7) {{
                texcoords[tg] = vec3<f32>(clamp(stq.x / 2.0, -1.0, 1.0), clamp(stq.y / 2.0, -1.0, 1.0), 0.0);
            }} else {{
                texcoords[tg] = stq;
            }}
        }}
    }}
    for (var tg = num_texgens; tg < 8u; tg = tg + 1u) {{
        texcoords[tg] = vec3<f32>(raw_tc[tg], 1.0);
    }}
"#
    )
}

fn nbt_transform(name: &str) -> String {
    let row = |r: u32| {
        format!(
            "xf_f32(nrm_base + {r}u) * {name}.x + xf_f32(nrm_base + {}u) * {name}.y + xf_f32(nrm_base + {}u) * {name}.z",
            r + 1,
            r + 2
        )
    };
    format!("vec3<f32>({}, {}, {})", row(0), row(3), row(6))
}

fn texgen_loop(key: &VertexDecodeKey, active_texcoords: u8) -> String {
    let active = active_texcoords.min(8);
    let mut mtx_idx = String::new();
    if key.tex_mtxidx.iter().any(|attr| attr.count > 0) {
        let offsets: Vec<String> = key
            .tex_mtxidx
            .iter()
            .map(|attr| format!("{}u", attr.offset))
            .collect();
        let present: Vec<String> = key
            .tex_mtxidx
            .iter()
            .map(|attr| (if attr.count > 0 { "true" } else { "false" }).to_string())
            .collect();
        mtx_idx.push_str(&format!(
            "            let tex_off = array<u32, 8>({});\n            let tex_has = array<bool, 8>({});\n",
            offsets.join(", "),
            present.join(", ")
        ));
        mtx_idx.push_str(
            "            let tex_idx = select(select((load_word_xf(0x1019u) >> ((tg & 3u) * 6u)) & 0x3Fu, (load_word_xf(0x1018u) >> (6u + (tg & 3u) * 6u)) & 0x3Fu, tg < 4u), u8_at_src(vidx * STRIDE + tex_off[tg], false), tex_has[tg]);\n"
                .replace("STRIDE", &format!("{}u", key.stride))
                .as_str(),
        );
    } else {
        mtx_idx.push_str(
            "            let tex_idx = select((load_word_xf(0x1019u) >> ((tg & 3u) * 6u)) & 0x3Fu, (load_word_xf(0x1018u) >> (6u + (tg & 3u) * 6u)) & 0x3Fu, tg < 4u);\n",
        );
    }

    let b3 = nbt_transform("binormal_in");
    let t3 = nbt_transform("tangent_in");
    format!(
        r#"    let texgen_limit = min(num_texgens, {active}u);
    for (var tg = 0u; tg < texgen_limit; tg = tg + 1u) {{
        let reg = load_word_xf(0x1040u + tg);
        if (((reg >> 4u) & 7u) == 1u) {{
            let b3 = {b3};
            let t3 = {t3};
            let light_base = 0x600u + ((reg >> 15u) & 7u) * 16u;
            let light_pos = vec3<f32>(xf_f32(light_base + 10u), xf_f32(light_base + 11u), xf_f32(light_base + 12u));
            let ldir_v = light_pos - pos_view;
            let ldir_len = length(ldir_v);
            let ldir = select(vec3<f32>(0.0), ldir_v / ldir_len, ldir_len > 1e-10);
            let src_tc = raw_tc[(reg >> 12u) & 7u];
            texcoords[tg] = vec3<f32>(src_tc.x + dot(ldir, t3), src_tc.y + dot(ldir, b3), 1.0);
        }} else {{
            let row = (reg >> 7u) & 31u;
            var src: vec3<f32>;
            switch row {{
                case 0u: {{ src = vec3<f32>(position.x, position.y, position.z); }}
                case 1u: {{ src = vec3<f32>(normal_in.x, normal_in.y, normal_in.z); }}
                case 3u: {{ src = {b3}; }}
                case 4u: {{ src = {t3}; }}
                case 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u: {{
                    let t = raw_tc[row - 5u];
                    src = vec3<f32>(t.x, t.y, 1.0);
                }}
                default: {{ src = vec3<f32>(0.0, 0.0, 1.0); }}
            }}
{mtx_idx}            let input = select(vec4<f32>(src.x, src.y, 1.0, 1.0), vec4<f32>(src.x, src.y, src.z, 1.0), ((reg >> 2u) & 1u) == 1u);
            let mtx = tex_idx * 4u;
            let s = xf_f32(mtx) * input.x + xf_f32(mtx + 1u) * input.y + xf_f32(mtx + 2u) * input.z + xf_f32(mtx + 3u) * input.w;
            let t = xf_f32(mtx + 4u) * input.x + xf_f32(mtx + 5u) * input.y + xf_f32(mtx + 6u) * input.z + xf_f32(mtx + 7u) * input.w;
            var stq = vec3<f32>(s, t, 1.0);
            if (((reg >> 1u) & 1u) == 1u) {{
                let q = xf_f32(mtx + 8u) * input.x + xf_f32(mtx + 9u) * input.y + xf_f32(mtx + 10u) * input.z + xf_f32(mtx + 11u) * input.w;
                stq = vec3<f32>(s, t, q);
            }}
            if (load_word_xf(0x1012u) != 0u) {{
                let dt = load_word_xf(0x1050u + tg);
                if (((dt >> 8u) & 1u) == 1u) {{
                    let inv_q = select(1.0, 1.0 / stq.z, abs(stq.z) > 1.1920929e-7);
                    stq = vec3<f32>(stq.x * inv_q, stq.y * inv_q, inv_q);
                }}
                let post = 0x500u + (dt & 0x3Fu) * 4u;
                stq = vec3<f32>(
                    xf_f32(post) * stq.x + xf_f32(post + 1u) * stq.y + xf_f32(post + 2u) * stq.z + xf_f32(post + 3u),
                    xf_f32(post + 4u) * stq.x + xf_f32(post + 5u) * stq.y + xf_f32(post + 6u) * stq.z + xf_f32(post + 7u),
                    xf_f32(post + 8u) * stq.x + xf_f32(post + 9u) * stq.y + xf_f32(post + 10u) * stq.z + xf_f32(post + 11u));
            }}
            if (abs(stq.z) < 1.1920929e-7) {{
                texcoords[tg] = vec3<f32>(clamp(stq.x / 2.0, -1.0, 1.0), clamp(stq.y / 2.0, -1.0, 1.0), 0.0);
            }} else {{
                texcoords[tg] = stq;
            }}
        }}
    }}
    for (var tg = num_texgens; tg < 8u; tg = tg + 1u) {{
        texcoords[tg] = vec3<f32>(raw_tc[tg], 1.0);
    }}
"#
    )
}

/// Generates the vertex-shader decode for `key`. The helpers expect XF
/// memory, the raw vertex stream and a guest RAM window bound at group 0
/// bindings 18-20, with their word offsets in `draw.raw_*_offset`.
pub fn decode_vs(key: &VertexDecodeKey, active_texcoords: u8) -> VsDecode {
    let stride = key.stride;
    let ram_base = key.ram_base;

    let mut attrs = String::new();
    let pos_recip = 1.0f32 / ((1u32 << key.pos.shift) as f32);
    let nrm_recip = 1.0f32 / ((1u32 << key.nrm.shift) as f32);
    attrs.push_str(&attr_fn("pos", &key.pos, stride, ram_base, "vec3<f32>(0.0)", pos_recip, 0, true));
    let mut nrm = key.nrm;
    if nrm.count == 9 {
        nrm.count = 3;
    }
    attrs.push_str(&attr_fn(
        "nrm",
        &nrm,
        stride,
        ram_base,
        "vec3<f32>(0.0, 0.0, 1.0)",
        nrm_recip,
        1,
        true,
    ));
    let nbt = key.nrm.count == 9;
    if nbt {
        attrs.push_str(&nbt_slice_fn("nrm_b", &key.nrm, stride, ram_base, 1, true, nrm_recip));
        attrs.push_str(&nbt_slice_fn("nrm_t", &key.nrm, stride, ram_base, 2, true, nrm_recip));
    }
    let (binormal_in, tangent_in) = if nbt {
        ("fetch_nrm_b(vidx)", "fetch_nrm_t(vidx)")
    } else {
        ("vec3<f32>(0.0, 1.0, 0.0)", "vec3<f32>(1.0, 0.0, 0.0)")
    };
    for (slot, tex) in key.tex.iter().enumerate() {
        attrs.push_str(&texcoord_fn(slot, tex, stride, ram_base, true));
    }
    let color0_let = match key.clr0 {
        Some(color) => {
            attrs.push_str(&color_fn("fetch_color0", &color, stride, ram_base, 2, true));
            "    let color0 = fetch_color0(vidx);\n"
        }
        None => "    let color0 = vec4<f32>(1.0);\n",
    };
    let color1_let = match key.clr1 {
        Some(color) => {
            attrs.push_str(&color_fn("fetch_color1", &color, stride, ram_base, 3, true));
            "    let color1 = fetch_color1(vidx);\n"
        }
        None => "    let color1 = vec4<f32>(1.0);\n",
    };
    let pnmtxidx = if key.pnmtxidx.count > 0 {
        format!(
            "let pnmtxidx = {} & 0x3Fu;",
            byte_attr_expr(&key.pnmtxidx, stride, ram_base, true)
        )
    } else {
        "let pnmtxidx = load_word_xf(0x1018u) & 0x3Fu;".to_string()
    };
    let active = active_texcoords.min(8) as usize;
    let raw_lets: String = (0..active)
        .map(|slot| format!("    raw_tc[{slot}] = fetch_tex{slot}(vidx);\n"))
        .collect();
    let texgen_blocks: String = if key.tex_mtxidx.iter().any(|attr| attr.count > 0) {
        texgen_loop(key, active_texcoords)
    } else {
        texgen_loop_uniform(key, active_texcoords)
    };
    let tex_assigns: String = (0..key.num_texgens.min(active_texcoords).min(8) as usize)
        .map(|slot| format!("    v.tex{slot} = texcoords[{slot}];\n"))
        .collect();

    let helpers = format!(
        "@group(0) @binding(18) var<storage, read> src: array<u32>;\n\
         @group(0) @binding(19) var<storage, read> xf: array<u32>;\n\
         @group(0) @binding(20) var<storage, read> ram: array<u32>;\n{}{}{}{}\n{attrs}\n",
        buffer_helpers("src", " + draw.raw_src_offset"),
        buffer_helpers("ram", " + draw.raw_ram_offset"),
        xf_helpers(" + draw.raw_xf_offset"),
        COLOR_UNPACK_WGSL,
    );

    let tc_slots = active_texcoords.min(8).max(1) as usize;
    let matrices = if key.pnmtxidx.count == 0 {
        r#"    let p4 = vec4<f32>(position, 1.0);
    let pm0 = draw.pos_mtx[0];
    let pm1 = draw.pos_mtx[1];
    let pm2 = draw.pos_mtx[2];
    let pos_view = vec3<f32>(
        pm0.x * p4.x + pm0.y * p4.y + pm0.z * p4.z + pm0.w,
        pm1.x * p4.x + pm1.y * p4.y + pm1.z * p4.z + pm1.w,
        pm2.x * p4.x + pm2.y * p4.y + pm2.z * p4.z + pm2.w);

    let nrm_base = 0x400u + (pnmtxidx & 31u) * 3u;
    let nm0 = draw.nrm_mtx[0];
    let nm1 = draw.nrm_mtx[1];
    let nm2 = draw.nrm_mtx[2];
    let n3 = vec3<f32>(
        nm0.x * normal_in.x + nm0.y * normal_in.y + nm0.z * normal_in.z,
        nm1.x * normal_in.x + nm1.y * normal_in.y + nm1.z * normal_in.z,
        nm2.x * normal_in.x + nm2.y * normal_in.y + nm2.z * normal_in.z);
    let n_len = length(n3);
    let normal = select(vec3<f32>(0.0), n3 / n_len, n_len >= 1e-10);
"#
    } else {
        r#"    let pos_base = pnmtxidx * 4u;
    let p4 = vec4<f32>(position, 1.0);
    let pos_view = vec3<f32>(
        xf_f32(pos_base) * p4.x + xf_f32(pos_base + 1u) * p4.y + xf_f32(pos_base + 2u) * p4.z + xf_f32(pos_base + 3u),
        xf_f32(pos_base + 4u) * p4.x + xf_f32(pos_base + 5u) * p4.y + xf_f32(pos_base + 6u) * p4.z + xf_f32(pos_base + 7u),
        xf_f32(pos_base + 8u) * p4.x + xf_f32(pos_base + 9u) * p4.y + xf_f32(pos_base + 10u) * p4.z + xf_f32(pos_base + 11u));

    let nrm_base = 0x400u + (pnmtxidx & 31u) * 3u;
    let n3 = vec3<f32>(
        xf_f32(nrm_base) * normal_in.x + xf_f32(nrm_base + 1u) * normal_in.y + xf_f32(nrm_base + 2u) * normal_in.z,
        xf_f32(nrm_base + 3u) * normal_in.x + xf_f32(nrm_base + 4u) * normal_in.y + xf_f32(nrm_base + 5u) * normal_in.z,
        xf_f32(nrm_base + 6u) * normal_in.x + xf_f32(nrm_base + 7u) * normal_in.y + xf_f32(nrm_base + 8u) * normal_in.z);
    let n_len = length(n3);
    let normal = select(vec3<f32>(0.0), n3 / n_len, n_len >= 1e-10);
"#
    };
    let body = format!(
        r#"    {pnmtxidx}
    let position = fetch_pos(vidx);
    let normal_in = fetch_nrm(vidx);
{color0_let}{color1_let}
{matrices}
    var binormal_in = {binormal_in};
    var tangent_in = {tangent_in};

    var raw_tc: array<vec2<f32>, 8>;
{raw_lets}
    let num_texgens = min(load_word_xf(0x103Fu), 8u);
    var texcoords: array<vec3<f32>, {tc_slots}>;
{texgen_blocks}
    v.position = position;
    v.color = color0;
    v.color1 = color1;
    v.normal = normal;
    v.pos_view = pos_view;
{tex_assigns}"#
    );

    VsDecode { helpers, body }
}
