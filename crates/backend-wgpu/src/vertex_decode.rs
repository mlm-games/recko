//! GPU-side decoding of GX vertex streams into the canonical `DrawVertex`
//! layout.
//!
//! The CPU interpreter in `recko` decodes each vertex attribute in Rust and
//! applies the XF transforms before handing vertices to the render sink. This
//! module describes the same work as a small data-driven key so a compute
//! shader can do it on the GPU instead, which is how the original Aurora GX
//! implementation avoids per-vertex CPU cost. The CPU path stays as the
//! fallback for formats the key cannot express.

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

/// One scalar attribute (position, normal or a texcoord) inside a vertex.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Attribute {
    /// Byte offset from the start of the vertex.
    pub offset: u32,
    /// Number of components; 0 means the attribute is absent.
    pub count: u8,
    pub format: ScalarFormat,
    /// Fixed-point fraction bits.
    pub shift: u8,
}

/// A color attribute inside a vertex.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ColorAttribute {
    pub offset: u32,
    pub format: ColorFormat,
}

/// Everything the GPU decoder needs to know about one GX vertex format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct VertexDecodeKey {
    /// Size of one vertex in bytes.
    pub stride: u32,
    pub pos: Attribute,
    /// Normal; `count == 0` means GX_VA_NRM is not present.
    pub nrm: Attribute,
    pub clr0: Option<ColorAttribute>,
    pub clr1: Option<ColorAttribute>,
    /// Texcoords 0-7; `count == 0` means the texcoord is not present.
    pub tex: [Attribute; 8],
    /// Attribute data is little-endian (GX `array_le_mask`).
    pub little_endian: bool,
    /// Any per-vertex matrix index attribute is present.
    pub has_mtx_idx: bool,
    /// Number of active texgens; the GPU path only handles raw texcoords.
    pub num_texgens: u8,
}

impl VertexDecodeKey {
    /// Whether the GPU decoder can produce this format. Everything else has
    /// to fall back to the CPU interpreter.
    pub fn supported(&self) -> bool {
        self.stride != 0
            && !self.little_endian
            && !self.has_mtx_idx
            && self.num_texgens == 0
            && self.pos.count == 3
            && (self.nrm.count == 0 || self.nrm.count == 3)
            && self.tex.iter().all(|t| t.count == 0 || t.count == 2)
    }
}

/// Number of `f32` lanes in a decoded vertex, matching `DrawVertex`'s layout:
/// position(3) color0(4) color1(4) normal(3) pos_view(3) texcoords(8*3).
pub const VERTEX_FLOATS: u32 = 41;

const TEXCOORD_BASE: u32 = 17;

fn wgsl_f32(value: f32) -> String {
    format!("{value:.10}")
}

fn scalar_expr(offset: &str, format: ScalarFormat, recip: f32) -> String {
    let recip = wgsl_f32(recip);
    match format {
        ScalarFormat::U8 => format!("f32(u8_at({offset})) * {recip}"),
        ScalarFormat::S8 => format!("f32(s8_at({offset})) * {recip}"),
        ScalarFormat::U16 => format!("f32(u16_at({offset})) * {recip}"),
        ScalarFormat::S16 => format!("f32(s16_at({offset})) * {recip}"),
        ScalarFormat::F32 => format!("f32_at({offset})"),
    }
}

fn color_expr(offset: u32, format: ColorFormat) -> String {
    match format {
        ColorFormat::Rgba8 => format!("unpack_rgba8(load_u32({offset}u))"),
        ColorFormat::Rgb565 => format!("unpack_rgb565(load_u16({offset}u))"),
        ColorFormat::Rgba4 => format!("unpack_rgba4(load_u16({offset}u))"),
        ColorFormat::Rgb8 => format!("unpack_rgb8(load_u32({offset}u))"),
        ColorFormat::Rgbx8 => format!("unpack_rgbx8(load_u32({offset}u))"),
        ColorFormat::Rgba6 => format!("unpack_rgba6(load_u24({offset}u))"),
    }
}

fn attr_fn(name: &str, attr: &Attribute, stride: u32, default: &str, recip: f32) -> String {
    let count = attr.count as usize;
    if count == 0 {
        return format!("fn fetch_{name}(vidx: u32) -> vec3<f32> {{ return {default}; }}\n");
    }
    let base = format!("vidx * {stride}u + {}u", attr.offset);
    let size = attr.format.size();
    let components: Vec<String> = (0..count)
        .map(|i| scalar_expr(&format!("base + {}u", i as u32 * size), attr.format, recip))
        .collect();
    format!(
        "fn fetch_{name}(vidx: u32) -> vec{count}<f32> {{\n    let base = {base};\n    return vec{count}<f32>({});\n}}\n",
        components.join(", ")
    )
}

fn texcoord_fn(slot: usize, attr: &Attribute, stride: u32) -> String {
    let name = format!("fetch_tex{slot}");
    if attr.count == 0 {
        return format!("fn {name}(vidx: u32) -> vec2<f32> {{ return vec2<f32>(0.0, 0.0); }}\n");
    }
    let base = format!("vidx * {stride}u + {}u", attr.offset);
    let size = attr.format.size();
    let recip = 1.0f32 / ((1u32 << attr.shift) as f32);
    let components: Vec<String> = (0..2)
        .map(|i| scalar_expr(&format!("base + {}u", i as u32 * size), attr.format, recip))
        .collect();
    format!(
        "fn {name}(vidx: u32) -> vec2<f32> {{\n    let base = {base};\n    return vec2<f32>({});\n}}\n",
        components.join(", ")
    )
}

/// Generates the compute shader that decodes `key`'s vertex stream.
///
/// Bindings: 0 = raw vertex bytes (`array<u32>`), 1 = decoded floats
/// (`array<f32>`, `VERTEX_FLOATS` per vertex), 2 = uniform rows
/// (`array<vec4<f32>, 6>`: position matrix rows 0-2 then normal matrix rows
/// 0-2).
pub fn decode_shader(key: &VertexDecodeKey) -> String {
    let stride = key.stride;
    let nrm_recip = 1.0f32 / ((1u32 << key.nrm.shift) as f32);

    let mut attrs = String::new();
    let pos_recip = 1.0f32 / ((1u32 << key.pos.shift) as f32);
    attrs.push_str(&attr_fn("pos", &key.pos, stride, "vec3<f32>(0.0)", pos_recip));
    attrs.push_str(&attr_fn("nrm", &key.nrm, stride, "vec3<f32>(0.0, 0.0, 1.0)", nrm_recip));
    for (slot, tex) in key.tex.iter().enumerate() {
        attrs.push_str(&texcoord_fn(slot, tex, stride));
    }

    let color0 = key
        .clr0
        .map(|c| color_expr(c.offset, c.format))
        .unwrap_or_else(|| "vec4<f32>(1.0)".into());
    let color1 = key
        .clr1
        .map(|c| color_expr(c.offset, c.format))
        .unwrap_or_else(|| "vec4<f32>(1.0)".into());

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
    for slot in 0..8 {
        stores.push_str(&format!(
            "    dst[base + {}u] = tc{slot}.x;\n    dst[base + {}u] = tc{slot}.y;\n    dst[base + {}u] = 1.0;\n",
            TEXCOORD_BASE + slot as u32 * 3,
            TEXCOORD_BASE + slot as u32 * 3 + 1,
            TEXCOORD_BASE + slot as u32 * 3 + 2
        ));
    }
    let texcoord_lets: String = (0..8)
        .map(|slot| format!("    let tc{slot} = fetch_tex{slot}(vidx);\n"))
        .collect();

    format!(
        r#"@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> mtx: array<vec4<f32>, 6>;

fn load_word(idx: u32) -> u32 {{
    if (idx < arrayLength(&src)) {{
        return src[idx];
    }}
    return 0u;
}}

fn load_u32(off: u32) -> u32 {{
    let w = load_word(off / 4u);
    let shift = (off & 3u) * 8u;
    var v = w >> shift;
    if (shift != 0u) {{
        v = v | (w << (32u - shift));
    }}
    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);
}}

fn load_u16(off: u32) -> u32 {{ return load_u32(off) >> 16u; }}
fn load_u24(off: u32) -> u32 {{ return load_u32(off) >> 8u; }}
fn u8_at(off: u32) -> u32 {{ return load_u32(off) >> 24u; }}
fn s8_at(off: u32) -> i32 {{ return bitcast<i32>(load_u32(off)) >> 24; }}
fn u16_at(off: u32) -> u32 {{ return load_u16(off); }}
fn s16_at(off: u32) -> i32 {{ return bitcast<i32>(load_u16(off) << 16u) >> 16; }}
fn f32_at(off: u32) -> f32 {{ return bitcast<f32>(load_u32(off)); }}

fn unpack_rgba8(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32((v >> 24u) & 0xFFu), f32((v >> 16u) & 0xFFu), f32((v >> 8u) & 0xFFu), f32(v & 0xFFu)) / 255.0;
}}
fn unpack_rgb8(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32((v >> 24u) & 0xFFu) / 255.0, f32((v >> 16u) & 0xFFu) / 255.0, f32((v >> 8u) & 0xFFu) / 255.0, 1.0);
}}
fn unpack_rgbx8(v: u32) -> vec4<f32> {{ return unpack_rgb8(v); }}
fn unpack_rgb565(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32((v >> 11u) & 0x1Fu) / 31.0, f32((v >> 5u) & 0x3Fu) / 63.0, f32(v & 0x1Fu) / 31.0, 1.0);
}}
fn unpack_rgba4(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32((v >> 12u) & 0xFu) / 15.0, f32((v >> 8u) & 0xFu) / 15.0, f32((v >> 4u) & 0xFu) / 15.0, f32(v & 0xFu) / 15.0);
}}
fn unpack_rgba6(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32((v >> 18u) & 0x3Fu) / 63.0, f32((v >> 12u) & 0x3Fu) / 63.0, f32((v >> 6u) & 0x3Fu) / 63.0, f32(v & 0x3Fu) / 63.0);
}}

{attrs}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let vidx = gid.x;
    let base = vidx * {VERTEX_FLOATS}u;

    let position = fetch_pos(vidx);
    let normal_in = fetch_nrm(vidx);
    let color0 = {color0};
    let color1 = {color1};

    let p4 = vec4<f32>(position, 1.0);
    let pos_view = vec3<f32>(dot(mtx[0], p4), dot(mtx[1], p4), dot(mtx[2], p4));

    let n3 = vec3<f32>(dot(mtx[3].xyz, normal_in), dot(mtx[4].xyz, normal_in), dot(mtx[5].xyz, normal_in));
    let n_len = length(n3);
    let normal = select(vec3<f32>(0.0), n3 / n_len, n_len >= 1e-10);

{texcoord_lets}
{stores}}}
"#,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_keys() {
        let mut key = VertexDecodeKey {
            stride: 36,
            pos: Attribute {
                offset: 0,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
            },
            nrm: Attribute {
                offset: 12,
                count: 3,
                format: ScalarFormat::F32,
                shift: 0,
            },
            tex: [Attribute {
                offset: 28,
                count: 2,
                format: ScalarFormat::F32,
                shift: 0,
            }; 8],
            ..Default::default()
        };
        assert!(key.supported());
        key.num_texgens = 1;
        assert!(!key.supported());
        key.num_texgens = 0;
        key.has_mtx_idx = true;
        assert!(!key.supported());
        key.has_mtx_idx = false;
        key.little_endian = true;
        assert!(!key.supported());
        key.little_endian = false;
        key.pos.count = 2;
        assert!(!key.supported());
    }
}

/// Position and normal matrix rows for the default matrix index, as
/// `[row][component]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeMatrices {
    pub pos: [[f32; 4]; 3],
    pub nrm: [[f32; 4]; 3],
}

/// Decodes `vertex_count` vertices of `raw` on the GPU and returns them in the
/// canonical `DrawVertex` layout. Returns `None` when the key is unsupported.
pub async fn decode_vertices_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key: &VertexDecodeKey,
    raw: &[u8],
    matrices: &DecodeMatrices,
    vertex_count: u32,
) -> Option<Vec<recko::host::DrawVertex>> {
    if !key.supported() || vertex_count == 0 {
        return None;
    }

    let words = raw.len().div_ceil(4);
    let mut src_data = vec![0u32; words];
    for (i, chunk) in raw.chunks(4).enumerate() {
        let mut bytes = [0u8; 4];
        bytes[..chunk.len()].copy_from_slice(chunk);
        src_data[i] = u32::from_le_bytes(bytes);
    }

    let groups = vertex_count.div_ceil(64);
    let capacity = groups * 64;
    let out_bytes = (capacity * VERTEX_FLOATS * 4) as u64;

    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_vertex_src"),
        size: (words * 4).max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&src, 0, bytemuck::cast_slice(&src_data));

    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_vertex_dst"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_vertex_staging"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut uniform_data = [0f32; 24];
    for row in 0..3 {
        uniform_data[row * 4..row * 4 + 4].copy_from_slice(&matrices.pos[row]);
        uniform_data[12 + row * 4..12 + row * 4 + 4].copy_from_slice(&matrices.nrm[row]);
    }
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_vertex_mtx"),
        size: 96,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniform_data));

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu_vertex_decode"),
        source: wgpu::ShaderSource::Wgsl(decode_shader(key).into()),
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpu_vertex_decode_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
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
                resource: uniform.as_entire_binding(),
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
    device.poll(wgpu::PollType::Wait {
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
