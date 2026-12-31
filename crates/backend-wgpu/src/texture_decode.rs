use crate::{GxRenderer, align_up};
use recko::flipper::gx::draw::TextureFormat;
use recko::flipper::gx::texture::{EncodedTexture, block_dims, mip_dimensions, raw_data_size};
use std::num::NonZeroU64;

const PARAMS_SIZE: u64 = size_of::<DecodeParams>() as u64;

pub(crate) struct TextureDecoder {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    offset_alignment: u64,
    max_binding_size: u64,
}

impl TextureDecoder {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gx_texture_decode"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/texture_decode.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gx_texture_decode"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(PARAMS_SIZE + 4),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gx_texture_decode"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gx_texture_decode"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("decode"),
            compilation_options: Default::default(),
            cache: None,
        });
        let limits = device.limits();

        Self {
            layout,
            pipeline,
            offset_alignment: u64::from(limits.min_storage_buffer_offset_alignment),
            max_binding_size: u64::from(limits.max_storage_buffer_binding_size),
        }
    }

    fn bind_group(
        layout: &wgpu::BindGroupLayout,
        device: &wgpu::Device,
        buffer: &wgpu::Buffer,
        offset: u64,
        end: u64,
        texture: &wgpu::Texture,
        level: u32,
    ) -> wgpu::BindGroup {
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("gx_texture_decode_mip"),
            base_mip_level: level,
            mip_level_count: Some(1),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });

        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gx_texture_decode"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset,
                        size: NonZeroU64::new(end - offset),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecodeParams {
    width: u32,
    height: u32,
    format: u32,
    tlut_format: u32,
    tile_w: u32,
    tile_h: u32,
    tile_bytes: u32,
    data_offset: u32,
    palette_offset: u32,
    palette_len: u32,
}

struct DecodeUpload {
    start: u64,
    header_stride: u64,
    bytes_start: u64,
    palette_start: u64,
    end: u64,
}

impl DecodeUpload {
    fn new(offset: u64, alignment: u64, levels: u32, data: &EncodedTexture) -> Self {
        let start = align_up(offset, alignment);
        let header_stride = align_up(PARAMS_SIZE, alignment);
        let bytes_start = start + header_stride * u64::from(levels);
        let palette_start = align_up(bytes_start + data.bytes.len() as u64, 4);

        Self {
            start,
            header_stride,
            bytes_start,
            palette_start,
            end: palette_start + data.palette.len() as u64 * 4,
        }
    }
}

impl GxRenderer {
    pub(crate) fn decode_texture_levels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        format: TextureFormat,
        data: &EncodedTexture,
    ) {
        if self.texture_decoder.is_some() {
            self.decode_texture_levels_gpu(device, queue, texture, format, data);
        } else {
            self.decode_texture_levels_cpu(device, queue, texture, format, data);
        }
    }

    fn decode_texture_levels_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        format: TextureFormat,
        data: &EncodedTexture,
    ) {
        let decoder = self.texture_decoder.as_ref().expect("gpu texture decoder");
        let alignment = decoder.offset_alignment;
        let max_binding_size = decoder.max_binding_size;
        let pipeline = decoder.pipeline.clone();
        let layout = decoder.layout.clone();
        let levels = texture.mip_level_count();

        let mut upload = DecodeUpload::new(self.texture_staging_scratch.len() as u64, alignment, levels, data);
        if upload.end > self.texture_staging_capacity {
            let _ = self.submit_pending(queue);
            self.grow_texture_staging(device, upload.end);
            upload = DecodeUpload::new(0, alignment, levels, data);
        }
        assert!(upload.end <= self.texture_staging_capacity);
        assert!(upload.end - upload.start <= max_binding_size);

        let scratch = &mut self.texture_staging_scratch;
        scratch.resize(upload.bytes_start as usize, 0);
        scratch.extend_from_slice(&data.bytes);
        scratch.resize(upload.palette_start as usize, 0);
        scratch.extend(data.palette.iter().flat_map(|&entry| u32::from(entry).to_le_bytes()));

        let mut encoder = self.take_or_create_encoder(device);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gx_texture_decode"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);

        let tile = block_dims(format);
        let mut raw_offset = 0;
        for (level, (width, height)) in mip_dimensions(texture.width(), texture.height(), levels).enumerate() {
            let header = upload.start + level as u64 * upload.header_stride;
            let words_start = header + PARAMS_SIZE;
            let params = DecodeParams {
                width,
                height,
                format: format as u32,
                tlut_format: data.tlut_format as u32,
                tile_w: tile.tile_w,
                tile_h: tile.tile_h,
                tile_bytes: tile.bytes_per_tile,
                data_offset: (upload.bytes_start + raw_offset - words_start) as u32,
                palette_offset: ((upload.palette_start - words_start) / 4) as u32,
                palette_len: data.palette.len() as u32,
            };
            self.texture_staging_scratch[header as usize..words_start as usize]
                .copy_from_slice(bytemuck::bytes_of(&params));

            let bind_group = TextureDecoder::bind_group(
                &layout,
                device,
                &self.texture_staging_buffer,
                header,
                upload.end,
                texture,
                level as u32,
            );
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);

            raw_offset += raw_data_size(width, height, format) as u64;
        }

        drop(pass);
        self.current_encoder = Some(encoder);
    }

    /// Decode each mip level on the CPU and stage the RGBA8 pixels through the
    /// shared staging buffer. Used on devices without compute shaders (WebGL2).
    fn decode_texture_levels_cpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        format: TextureFormat,
        data: &EncodedTexture,
    ) {
        let levels = texture.mip_level_count();
        let mut raw_offset = 0usize;
        for (level, (width, height)) in mip_dimensions(texture.width(), texture.height(), levels).enumerate() {
            let raw_size = raw_data_size(width, height, format);
            let raw = data
                .bytes
                .get(raw_offset..raw_offset.saturating_add(raw_size))
                .unwrap_or(&[]);
            raw_offset = raw_offset.saturating_add(raw_size);
            let rgba = recko::flipper::gx::texture::decode_to_rgba(
                raw,
                width,
                height,
                format,
                &data.palette,
                data.tlut_format,
            );
            self.stage_texture_upload(device, queue, texture, level as u32, &rgba, width, height);
        }
    }

    fn stage_texture_upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dest: &wgpu::Texture,
        mip_level: u32,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) {
        const ROW_ALIGNMENT: u64 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
        let row_bytes = u64::from(width) * 4;
        let padded_row_bytes = align_up(row_bytes, ROW_ALIGNMENT);
        let upload_size = padded_row_bytes * u64::from(height);
        let start_offset = align_up(
            self.texture_staging_scratch.len() as u64,
            wgpu::COPY_BUFFER_ALIGNMENT as u64,
        );
        if start_offset + upload_size > self.texture_staging_capacity {
            let _ = self.submit_pending(queue);
            if upload_size > self.texture_staging_capacity {
                self.grow_texture_staging(device, upload_size);
            }
        }
        let offset = align_up(
            self.texture_staging_scratch.len() as u64,
            wgpu::COPY_BUFFER_ALIGNMENT as u64,
        );
        debug_assert!(offset + upload_size <= self.texture_staging_capacity);

        let pad = (padded_row_bytes - row_bytes) as usize;
        self.texture_staging_scratch.resize(offset as usize, 0);
        for row in 0..height as usize {
            let row_start = row * row_bytes as usize;
            let row_end = row_start + row_bytes as usize;
            self.texture_staging_scratch
                .extend_from_slice(&rgba[row_start..row_end]);
            if pad > 0 {
                let new_len = self.texture_staging_scratch.len() + pad;
                self.texture_staging_scratch.resize(new_len, 0);
            }
        }

        let mut encoder = self.take_or_create_encoder(device);
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.texture_staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(padded_row_bytes as u32),
                    rows_per_image: None,
                },
            },
            wgpu::TexelCopyTextureInfo {
                mip_level,
                ..dest.as_image_copy()
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.current_encoder = Some(encoder);
    }
}
