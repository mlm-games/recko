use crate::{GxRenderer, PendingWriteback, align_up, compute_draw_buffer_layout};
use recko::common::Address;
use recko::flipper::gx::texture::{self, CopyFormat};
use recko::host::{CopyFilter, XfbPart};

#[repr(u32)]
#[derive(Clone, Copy)]
enum CopySampleMode {
    Direct = 0,
    Half = 1,
    Linear = 2,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct XfbCopyUniforms {
    src_rect: [f32; 4],
    dst_size: [f32; 2],
    gamma: f32,
    filter_mode: u32,
    force_opaque: u32,
    native_pixel_size: f32,
    clamp_y: [f32; 2],
    filter_rows: [u32; 3],
    _pad: u32,
}

impl GxRenderer {
    fn copy_uniforms(
        &self,
        [x, y, width, height]: [u32; 4],
        [dst_w, dst_h]: [u32; 2],
        filter: CopyFilter,
        mode: CopySampleMode,
    ) -> XfbCopyUniforms {
        let src_rect = self.scaled_src_rect(x, y, width, height);
        let pixel_size = self.efb_scale as f32;

        let clamp_top = if filter.clamp_top {
            src_rect[1] + pixel_size * 0.5
        } else {
            f32::MIN
        };

        let clamp_bottom = if filter.clamp_bottom {
            src_rect[1] + src_rect[3] - pixel_size * 0.5
        } else {
            f32::MAX
        };

        XfbCopyUniforms {
            src_rect,
            dst_size: [dst_w as f32, dst_h as f32],
            gamma: 1.0,
            filter_mode: mode as u32,
            force_opaque: 0,
            native_pixel_size: pixel_size,
            clamp_y: [clamp_top, clamp_bottom],
            filter_rows: filter.rows,
            _pad: 0,
        }
    }
}

pub(crate) struct EfbPackPipelines {
    pub(crate) rgba8: wgpu::RenderPipeline,
    pub(crate) rgba8_intensity: wgpu::RenderPipeline,
    pub(crate) i8: wgpu::RenderPipeline,
    pub(crate) i4: wgpu::RenderPipeline,
    pub(crate) ia8: wgpu::RenderPipeline,
    pub(crate) ia4: wgpu::RenderPipeline,
    pub(crate) rgb565: wgpu::RenderPipeline,
    pub(crate) rgb565_intensity: wgpu::RenderPipeline,
    pub(crate) rgb5a3: wgpu::RenderPipeline,
    pub(crate) rgb5a3_intensity: wgpu::RenderPipeline,
    pub(crate) a8: wgpu::RenderPipeline,
    pub(crate) r8: wgpu::RenderPipeline,
    pub(crate) rg8: wgpu::RenderPipeline,
}

impl EfbPackPipelines {
    pub(crate) fn for_color(&self, fmt: CopyFormat, intensity: bool) -> Option<&wgpu::RenderPipeline> {
        Some(match (fmt, intensity) {
            (CopyFormat::RGBA8, false) => &self.rgba8,
            (CopyFormat::RGBA8, true) => &self.rgba8_intensity,
            (CopyFormat::RGB565, false) => &self.rgb565,
            (CopyFormat::RGB565, true) => &self.rgb565_intensity,
            (CopyFormat::RGB5A3, false) => &self.rgb5a3,
            (CopyFormat::RGB5A3, true) => &self.rgb5a3_intensity,
            (CopyFormat::I8, _) => &self.i8,
            (CopyFormat::I4, _) => &self.i4,
            (CopyFormat::IA8, _) => &self.ia8,
            (CopyFormat::IA4, _) => &self.ia4,
            (CopyFormat::A8, _) => &self.a8,
            (CopyFormat::R8, _) => &self.r8,
            (CopyFormat::RG8, _) => &self.rg8,
            (CopyFormat::Z24X8, _) => return None,
        })
    }
}

pub(crate) struct EfbDepthPackPipelines {
    pub(crate) z24x8: wgpu::RenderPipeline,
    pub(crate) i8: wgpu::RenderPipeline,
    pub(crate) i4: wgpu::RenderPipeline,
    pub(crate) ia8: wgpu::RenderPipeline,
    pub(crate) ia4: wgpu::RenderPipeline,
    pub(crate) rgb565: wgpu::RenderPipeline,
    pub(crate) rgb5a3: wgpu::RenderPipeline,
    pub(crate) a8: wgpu::RenderPipeline,
    pub(crate) r8: wgpu::RenderPipeline,
    pub(crate) rg8: wgpu::RenderPipeline,
}

#[derive(Clone, Copy)]
enum EfbCopySource {
    Color { intensity: bool, alpha_supported: bool },
    Depth,
}

impl EfbDepthPackPipelines {
    pub(crate) fn for_format(&self, fmt: CopyFormat) -> &wgpu::RenderPipeline {
        match fmt {
            CopyFormat::RGBA8 | CopyFormat::Z24X8 => &self.z24x8,
            CopyFormat::I8 => &self.i8,
            CopyFormat::I4 => &self.i4,
            CopyFormat::IA8 => &self.ia8,
            CopyFormat::IA4 => &self.ia4,
            CopyFormat::RGB565 => &self.rgb565,
            CopyFormat::RGB5A3 => &self.rgb5a3,
            CopyFormat::A8 => &self.a8,
            CopyFormat::R8 => &self.r8,
            CopyFormat::RG8 => &self.rg8,
        }
    }
}

impl GxRenderer {
    pub(crate) fn upload_buffers(&mut self, device: &wgpu::Device, frame_uniform_bytes: &[u8]) {
        let num_draws = self.scratch_draws.len();
        self.ensure_draw_capacity(num_draws);

        // Total packed vertex bytes = sum of per-draw (vertex_count * stride).
        // Variable per draw because stride depends on `active_texcoords`.
        let vertex_used: u64 = self
            .scratch_draws
            .iter()
            .map(|d| u64::from(d.vertex_count) * u64::from(d.packed_vertex_stride))
            .sum::<u64>()
            .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let frame_used = frame_uniform_bytes.len() as u64;
        let draw_used = self.scratch_uniform_bytes.len() as u64;
        let index_used = (self.scratch_indices.len() * std::mem::size_of::<u32>()) as u64;

        let layout = self.draw_buffer_layout;
        let needs_grow = frame_used > layout.frame_capacity
            || draw_used > layout.draw_capacity
            || vertex_used > layout.vertex_capacity
            || index_used > layout.index_capacity;
        if needs_grow {
            let frame_cap = grow_capacity(layout.frame_capacity, frame_used);
            let draw_cap = grow_capacity(layout.draw_capacity, draw_used);
            let vertex_cap = grow_capacity(layout.vertex_capacity, vertex_used);
            let index_cap = grow_capacity(layout.index_capacity, index_used);
            self.draw_buffer_layout =
                compute_draw_buffer_layout(self.uniform_alignment, frame_cap, draw_cap, vertex_cap, index_cap);
            self.draw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gx_draw_buffer"),
                size: self.draw_buffer_layout.total_size,
                usage: wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            });
            // Bind groups embed BufferBinding pointers to the now-stale buffer.
            self.bind_group_cache.clear();
        }

        let layout = self.draw_buffer_layout;
        let mut encoder = self.take_or_create_encoder(device);
        let belt = &mut self.upload_belt;
        crate::stage_buffer_write(
            belt,
            &mut encoder,
            &self.draw_buffer,
            layout.frame_offset,
            frame_uniform_bytes,
        );
        crate::stage_buffer_write(
            belt,
            &mut encoder,
            &self.draw_buffer,
            layout.draw_offset,
            &self.scratch_uniform_bytes,
        );

        self.scratch_vertex_bytes.resize(vertex_used as usize, 0);
        for draw in &self.scratch_draws {
            let stride = draw.packed_vertex_stride as usize;
            let mut cursor = draw.packed_vertex_byte_offset as usize;
            let src_base = draw.src_vertex_index as usize;
            let src_end = src_base + draw.vertex_count as usize;
            for src_v in &self.scratch_vertices[src_base..src_end] {
                self.scratch_vertex_bytes[cursor..cursor + stride]
                    .copy_from_slice(&bytemuck::bytes_of(src_v)[..stride]);
                cursor += stride;
            }
        }
        crate::stage_buffer_write(
            belt,
            &mut encoder,
            &self.draw_buffer,
            layout.vertex_offset,
            &self.scratch_vertex_bytes,
        );
        crate::stage_buffer_write(
            belt,
            &mut encoder,
            &self.draw_buffer,
            layout.index_offset,
            bytemuck::cast_slice(&self.scratch_indices),
        );
        if !self.raw_vertex_jobs.is_empty() {
            let jobs = std::mem::take(&mut self.raw_vertex_jobs);
            for job in &jobs {
                run_raw_vertex_job(
                    device,
                    &mut encoder,
                    &self.draw_buffer,
                    layout.vertex_offset,
                    &mut self.raw_decode_pipelines,
                    job,
                );
            }
        }
        self.current_encoder = Some(encoder);
    }

    pub(crate) fn efb_copy_entry(
        &self,
        dest_addr: Address,
        fmt: recko::flipper::gx::draw::TextureFormat,
        width: u32,
        height: u32,
    ) -> Option<&crate::EfbCopyEntry> {
        self.efb_copy_cache
            .iter()
            .find(|(key, entry)| {
                key.dest_addr == dest_addr && key.width == width && key.height == height && entry.matches(fmt, width, height)
            })
            .map(|(_, entry)| entry)
    }

    pub(crate) fn efb_copy_entry_for(&self, dest_addr: Address, width: u32, height: u32) -> Option<&crate::EfbCopyEntry> {
        self.efb_copy_cache
            .iter()
            .find(|(key, _)| key.dest_addr == dest_addr && key.width == width && key.height == height)
            .map(|(_, entry)| entry)
    }

    pub(crate) fn efb_palette_entry(&self, dest_addr: Address, width: u32, height: u32) -> Option<&crate::EfbCopyEntry> {
        self.efb_copy_cache
            .iter()
            .find(|(key, entry)| {
                key.dest_addr == dest_addr
                    && key.width == width
                    && key.height == height
                    && entry.palette_source.is_some()
            })
            .map(|(_, entry)| entry)
    }

    pub(crate) fn source_key(&self) -> crate::CopySourceKey {
        match &self.current_offscreen {
            Some(offscreen) => crate::CopySourceKey::Offscreen(offscreen.guest_w, offscreen.guest_h),
            None => crate::CopySourceKey::Efb,
        }
    }

    pub(crate) fn source_guest_size(&self) -> (u32, u32) {
        match &self.current_offscreen {
            Some(offscreen) => (offscreen.guest_w, offscreen.guest_h),
            None => (crate::EFB_WIDTH, crate::EFB_HEIGHT),
        }
    }

    pub(crate) fn source_resolved_texture(&self) -> wgpu::Texture {
        match &self.current_offscreen {
            Some(offscreen) => offscreen.color.clone(),
            None => self.efb_texture.clone(),
        }
    }

    pub(crate) fn source_color_view(&self) -> wgpu::TextureView {
        match &self.current_offscreen {
            Some(offscreen) => offscreen.color_view.clone(),
            None => self.efb_view.clone(),
        }
    }

    pub(crate) fn source_depth_view(&self) -> wgpu::TextureView {
        match &self.current_offscreen {
            Some(offscreen) => offscreen.depth_view.clone(),
            None => self.efb_depth_view.clone(),
        }
    }

    fn xfb_copy_bind_group_for(&mut self, device: &wgpu::Device) -> wgpu::BindGroup {
        let key = self.source_key();
        if key == crate::CopySourceKey::Efb {
            return self.xfb_copy_bind_group.clone();
        }
        if let Some(bind_group) = self.xfb_copy_bgs.get(&key) {
            return bind_group.clone();
        }
        let view = self.source_color_view();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xfb_copy_bg_offscreen"),
            layout: &self.xfb_copy_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.xfb_copy_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.xfb_copy_sampler),
                },
            ],
        });
        self.xfb_copy_bgs.insert(key, bind_group.clone());
        bind_group
    }

    fn efb_readback_bind_group_for(&mut self, device: &wgpu::Device) -> wgpu::BindGroup {
        let key = self.source_key();
        if key == crate::CopySourceKey::Efb {
            return self.efb_color_readback_bind_group.clone();
        }
        if let Some(bind_group) = self.efb_readback_bgs.get(&key) {
            return bind_group.clone();
        }
        let view = self.source_color_view();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("efb_color_readback_bg_offscreen"),
            layout: &self.xfb_copy_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.efb_color_readback_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.xfb_copy_sampler),
                },
            ],
        });
        self.efb_readback_bgs.insert(key, bind_group.clone());
        bind_group
    }

    fn depth_bind_group_for(
        &mut self,
        device: &wgpu::Device,
        cache: &mut rustc_hash::FxHashMap<crate::CopySourceKey, wgpu::BindGroup>,
        uniform_buffer: &wgpu::Buffer,
        is_resolve: bool,
        label: &'static str,
    ) -> wgpu::BindGroup {
        let key = self.source_key();
        if key == crate::CopySourceKey::Efb {
            return if is_resolve {
                self.efb_depth_resolve_bind_group.clone()
            } else {
                self.efb_depth_cache_bind_group.clone()
            };
        }
        if let Some(bind_group) = cache.get(&key) {
            return bind_group.clone();
        }
        let view = self.source_depth_view();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.efb_depth_resolve_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        cache.insert(key, bind_group.clone());
        bind_group
    }

    pub(crate) fn begin_offscreen(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        if self.scaled(width) > max_dim || self.scaled(height) > max_dim {
            tracing::warn!(width, height, "offscreen target exceeds texture limits; ignoring");
            return;
        }
        let key = (width, height);
        if !self.offscreen_cache.contains_key(&key) {
            let scaled_w = self.scaled(width).max(1);
            let scaled_h = self.scaled(height).max(1);
            let color = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen_color"),
                size: wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surface_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let color_view = color.create_view(&Default::default());
            let color_msaa_view = Self::color_attachment(device, &color);
            let depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen_depth"),
                size: wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: crate::EFB_SAMPLE_COUNT,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth.create_view(&Default::default());
            self.offscreen_cache.insert(
                key,
                crate::OffscreenTarget {
                    guest_w: width,
                    guest_h: height,
                    color_msaa_view,
                    color,
                    color_view,
                    _depth: depth,
                    depth_view,
                    needs_clear: true,
                },
            );
        }
        let mut target = self.offscreen_cache.get(&key).unwrap().clone();
        target.needs_clear = true;
        if self.current_offscreen.is_none() {
            self.suspended_viewport = Some(self.current_viewport);
            self.suspended_scissor = Some(self.current_scissor);
        }
        self.current_viewport = recko::flipper::gx::draw::Viewport {
            x: 0.0,
            y: 0.0,
            w: width as f32,
            h: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        self.current_scissor = recko::flipper::gx::draw::Scissor {
            x: 0,
            y: 0,
            w: width,
            h: height,
        };
        self.current_offscreen = Some(target);
    }

    pub(crate) fn end_offscreen(&mut self) {
        if self.current_offscreen.is_none() {
            return;
        }
        self.current_offscreen = None;
        if let Some(viewport) = self.suspended_viewport.take() {
            self.current_viewport = viewport;
        }
        if let Some(scissor) = self.suspended_scissor.take() {
            self.current_scissor = scissor;
        }
    }

    pub(crate) fn flush_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        #[cfg(feature = "gx-stats")]
        let ft0 = std::time::Instant::now();
        self.flush_pending_draws(device);
        #[cfg(feature = "gx-stats")]
        let ft1 = ft0.elapsed().as_nanos() as u64;
        #[cfg(feature = "gx-stats")]
        let ft1t = std::time::Instant::now();
        self.encode_depth_snapshot_if_requested(device, queue);
        #[cfg(feature = "gx-stats")]
        let ft2 = ft1t.elapsed().as_nanos() as u64;
        #[cfg(feature = "gx-stats")]
        let ft2t = std::time::Instant::now();
        let _ = self.submit_pending(queue);
        #[cfg(feature = "gx-stats")]
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static FFLUSH_NS: AtomicU64 = AtomicU64::new(0);
            static FSNAP_NS: AtomicU64 = AtomicU64::new(0);
            static FSUB_NS: AtomicU64 = AtomicU64::new(0);
            static FN: AtomicU64 = AtomicU64::new(0);
            FFLUSH_NS.fetch_add(ft1, Ordering::Relaxed);
            FSNAP_NS.fetch_add(ft2, Ordering::Relaxed);
            FSUB_NS.fetch_add(ft2t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if FN.fetch_add(1, Ordering::Relaxed) % 60 == 59 {
                eprintln!(
                    "recko-perf flushframe flush_ms={:.2} snap_ms={:.2} sub_ms={:.2}",
                    FFLUSH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / 60.0,
                    FSNAP_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / 60.0,
                    FSUB_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / 60.0,
                );
            }
        }
        self.poll_depth_snapshot(device);
    }

    pub(crate) fn request_depth_snapshot(&mut self) {
        self.depth_snapshot_requested = true;
    }

    pub(crate) fn peek_depth_snapshot(&mut self, device: &wgpu::Device, x: u32, y: u32) -> u32 {
        self.poll_depth_snapshot(device);
        match &self.depth_snapshot_latest {
            Some((width, _, data)) if x < *width => {
                let index = (y as usize) * (*width as usize) + x as usize;
                data.get(index).copied().unwrap_or(0) & 0x00FF_FFFF
            }
            _ => 0,
        }
    }

    pub(crate) fn poll_depth_snapshot(&mut self, device: &wgpu::Device) {
        let Some(pending) = &self.depth_snapshot_pending else {
            return;
        };
        let _ = device.poll(wgpu::PollType::Poll);
        let Ok(result) = pending.rx.try_recv() else {
            return;
        };
        let pending = self.depth_snapshot_pending.take().unwrap();
        if result.is_ok() {
            let mut data = Vec::with_capacity((pending.width * pending.height) as usize);
            if let Ok(mapped) = pending.buffer.slice(..pending.size).get_mapped_range() {
                let stride = pending.stride as usize;
                for row in mapped.chunks_exact(stride) {
                    for pixel in row[..pending.width as usize * 4].chunks_exact(4) {
                        data.push(((pixel[0] as u32) << 16) | ((pixel[1] as u32) << 8) | pixel[2] as u32);
                    }
                }
            }
            pending.buffer.unmap();
            if !data.is_empty() {
                self.depth_snapshot_latest = Some((pending.width, pending.height, data));
            }
        } else {
            pending.buffer.unmap();
        }
        self.return_readback_staging(pending.buffer, pending.capacity);
    }

    fn encode_depth_snapshot_if_requested(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.depth_snapshot_requested || self.depth_snapshot_pending.is_some() {
            return;
        }
        let now = std::time::Instant::now();
        if now < self.next_depth_snapshot {
            return;
        }
        self.depth_snapshot_requested = false;
        self.next_depth_snapshot = now + std::time::Duration::from_millis(100);
        self.flush_pending_draws(device);
        let (source_w, source_h) = self.source_guest_size();
        let rect = [0, 0, source_w, source_h];
        let encoded = [source_w, source_h];
        let (staging, capacity, stride) = self.encode_depth_readback(device, CopyFilter::IDENTITY, rect, encoded);
        let submission_index = self.submit_pending(queue);
        let _ = submission_index;
        let size = stride * encoded[1] as u64;
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.depth_snapshot_pending = Some(crate::PendingDepthSnapshot {
            buffer: staging,
            capacity,
            size,
            stride,
            width: encoded[0],
            height: encoded[1],
            rx,
        });
    }

    pub(crate) fn evict_efb_copies_for(&mut self, dest_addr: Address) {
        let keys: Vec<crate::EfbCopyKey> = self
            .efb_copy_cache
            .keys()
            .filter(|key| key.dest_addr == dest_addr)
            .copied()
            .collect();
        let mut removed_textures = Vec::new();
        for key in keys {
            if let Some(entry) = self.efb_copy_cache.remove(&key) {
                removed_textures.push(entry.texture.clone());
                self.return_to_pool(entry.texture, entry.view);
            }
        }
        if !removed_textures.is_empty() {
            self.texture_cache
                .retain(|_, cached| !removed_textures.iter().any(|tex| *tex == cached.texture));
            self.bind_group_cache
                .retain(|key, _| !key.tex_keys.iter().flatten().any(|tid| tid.ram_addr == dest_addr));
        }
    }

    pub(crate) fn invalidate_tex_region(&mut self, addr: Address, len: u32) {
        let end = addr.saturating_add(len.max(1));
        let overlaps = |start: Address, size: u64| -> bool {
            let start = start as u64;
            start < end as u64 && (addr as u64) < start + size
        };
        let copy_keys: Vec<crate::EfbCopyKey> = self
            .efb_copy_cache
            .keys()
            .filter(|key| {
                let bytes = (texture::encoded_row_bytes(key.width, key.format)
                    * texture::encoded_row_count(key.height, key.format)) as u64;
                overlaps(key.dest_addr, bytes)
            })
            .copied()
            .collect();
        let mut removed_textures = Vec::new();
        for key in copy_keys {
            let dest_addr = key.dest_addr;
            if let Some(entry) = self.efb_copy_cache.remove(&key) {
                removed_textures.push(entry.texture.clone());
                self.return_to_pool(entry.texture, entry.view);
                let _ = dest_addr;
            }
        }
        let tex_keys: Vec<recko::host::TextureKey> = self
            .texture_cache
            .keys()
            .filter(|key| key.ram_addr >= addr && key.ram_addr < end)
            .copied()
            .collect();
        for key in tex_keys {
            if let Some(cached) = self.texture_cache.remove(&key) {
                removed_textures.push(cached.texture.clone());
                self.return_load_texture_to_pool(cached.texture);
            }
        }
        if !removed_textures.is_empty() {
            self.bind_group_cache.clear();
        }
    }

    pub(crate) fn execute_copy_xfb(
        &mut self,
        device: &wgpu::Device,
        filter: CopyFilter,
        id: u32,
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
    ) {
        let (source_w, source_h) = self.source_guest_size();
        let width = src_w.min(source_w.saturating_sub(src_x));
        let height = src_h.min(source_h.saturating_sub(src_y));
        let dst_h = dst_h.max(1);
        if width == 0 || height == 0 {
            tracing::warn!(
                src_x,
                src_y,
                src_w,
                src_h,
                "efb_copy: zero-area region after clamping, skipping"
            );
            return;
        }

        let scaled_src_x = self.scaled(src_x);
        let scaled_src_y = self.scaled(src_y);
        let scaled_w = self.scaled(width);
        let scaled_h = self.scaled(height);
        let scaled_dst_h = self.scaled(dst_h);

        let needs_shader_copy = !filter.is_identity() || dst_h != height || (gamma - 1.0).abs() > f32::EPSILON;
        let uniforms = XfbCopyUniforms {
            gamma,
            ..self.copy_uniforms(
                [src_x, src_y, width, height],
                [scaled_w, scaled_dst_h],
                filter,
                CopySampleMode::Linear,
            )
        };

        let mut encoder = self.take_or_create_encoder(device);
        let copy_bg = self.xfb_copy_bind_group_for(device);
        let source_texture = self.source_resolved_texture();

        let entry = self.xfb_copies.entry(id).or_insert_with(|| {
            let texture_label = format!("xfb_copy_tmp id={id} size={scaled_w}x{scaled_dst_h}");
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&texture_label),
                size: wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_dst_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surface_format,
                usage: wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        });

        // Recreate if size changed.
        let existing_size = entry.0.size();
        if existing_size.width != scaled_w || existing_size.height != scaled_dst_h {
            let texture_label = format!("xfb_copy_tmp id={id} size={scaled_w}x{scaled_dst_h}");
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&texture_label),
                size: wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_dst_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surface_format,
                usage: wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });

            let view = tex.create_view(&Default::default());
            *entry = (tex, view);
        }

        let group_label = format!(
            "CopyXfb id={id} src=({src_x},{src_y} {width}x{height}) dst_h={dst_h} gamma={gamma:.3} clear={clear}"
        );
        encoder.push_debug_group(&group_label);
        if needs_shader_copy {
            encoder.insert_debug_marker("CopyXfb path: shader copy for filter/scale/gamma");
            crate::stage_buffer_write(
                &mut self.upload_belt,
                &mut encoder,
                &self.xfb_copy_uniform_buffer,
                0,
                bytemuck::bytes_of(&uniforms),
            );

            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("xfb_copy"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &entry.1,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.xfb_copy_pipeline);
                rpass.set_bind_group(0, &copy_bg, &[]);
                let marker = format!(
                    "XFB shader uniforms: src=({src_x},{src_y} {width}x{height}) dst={width}x{dst_h} gamma={gamma:.3}"
                );
                rpass.insert_debug_marker(&marker);
                rpass.draw(0..3, 0..1);
            }
        } else {
            // Keep exact 1:1 XFB copies on the raw copy path. Running them
            // through the shader would sample with filtering and can soften
            // the image even when no scaling or gamma is requested.
            encoder.insert_debug_marker("CopyXfb path: raw texture copy");
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &source_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: scaled_src_x,
                        y: scaled_src_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::default(),
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &entry.0,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::default(),
                },
                wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_h,
                    depth_or_array_layers: 1,
                },
            );
        }
        encoder.pop_debug_group();

        self.current_encoder = Some(encoder);

        // Region-scoped EFB clear after copy (if requested).
        if clear {
            self.clear_efb_region(
                device,
                src_x,
                src_y,
                src_w,
                src_h,
                clear_color,
                clear_z,
                color_update,
                alpha_update && alpha_supported,
                z_update,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_efb_copy(
        &mut self,
        device: &wgpu::Device,
        filter: CopyFilter,
        dest_addr: Address,
        src_x: u32,
        src_y: u32,
        width: u32,
        height: u32,
        dst_w: u32,
        dst_h: u32,
        half: bool,
        copy_format: CopyFormat,
        source: EfbCopySource,
        palette_source: Option<wgpu::Texture>,
    ) {
        if let EfbCopySource::Color { intensity, .. } = source {
            debug_assert!(
                self.efb_pack_pipelines.for_color(copy_format, intensity).is_some(),
                "cache_efb_copy called with depth-only copy format {copy_format:?}",
            );
        }

        let dst_w = dst_w.max(1);
        let dst_h = dst_h.max(1);
        let scaled_dst_w = self.scaled(dst_w);
        let scaled_dst_h = self.scaled(dst_h);
        let (tex, view) =
            self.acquire_efb_copy_target(device, dest_addr, dst_w, dst_h, scaled_dst_w, scaled_dst_h, copy_format);

        #[cfg(feature = "gx-stats")]
        {
            self.stats.pack_copies.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.stats
                .pack_pixels
                .fetch_add(scaled_dst_w as u64 * scaled_dst_h as u64, std::sync::atomic::Ordering::Relaxed);
        }

        let (mode, force_opaque) = match source {
            EfbCopySource::Color { alpha_supported, .. } if half => (CopySampleMode::Half, !alpha_supported),
            EfbCopySource::Color { alpha_supported, .. } => (CopySampleMode::Direct, !alpha_supported),
            EfbCopySource::Depth => (CopySampleMode::Direct, false),
        };

        if matches!(source, EfbCopySource::Color { .. })
            && matches!(mode, CopySampleMode::Direct)
            && !force_opaque
            && copy_format == CopyFormat::RGBA8
            && filter.is_identity()
        {
            let src_tex = self.source_resolved_texture();
            let mut encoder = self.take_or_create_encoder(device);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &src_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: self.scaled(src_x),
                        y: self.scaled(src_y),
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: scaled_dst_w,
                    height: scaled_dst_h,
                    depth_or_array_layers: 1,
                },
            );
            self.current_encoder = Some(encoder);
            self.efb_copy_cache.insert(
                crate::EfbCopyKey {
                    dest_addr,
                    width: dst_w,
                    height: dst_h,
                    format: copy_format,
                },
                crate::EfbCopyEntry {
                    format: copy_format,
                    native_w: dst_w,
                    native_h: dst_h,
                    texture: tex,
                    view,
                    palette_source,
                },
            );
            return;
        }

        let uniforms = XfbCopyUniforms {
            force_opaque: u32::from(force_opaque),
            ..self.copy_uniforms(
                [src_x, src_y, width, height],
                [scaled_dst_w, scaled_dst_h],
                filter,
                mode,
            )
        };
        let mut encoder = self.take_or_create_encoder(device);
        let uniform_buffer = match source {
            EfbCopySource::Color { .. } => &self.xfb_copy_uniform_buffer,
            EfbCopySource::Depth => &self.efb_depth_cache_uniform_buffer,
        };
        crate::stage_buffer_write(
            &mut self.upload_belt,
            &mut encoder,
            uniform_buffer,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        let kind = match source {
            EfbCopySource::Color { .. } => "CopyEfbToTexture",
            EfbCopySource::Depth => "CopyEfbDepthToTexture",
        };
        let group_label = format!(
            "{kind} addr={dest_addr:#010x} src=({src_x},{src_y} {width}x{height}) dst={dst_w}x{dst_h} fmt={copy_format:?}"
        );
        encoder.push_debug_group(&group_label);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("efb_pack"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            let (pipeline, bind_group) = match source {
                EfbCopySource::Color { intensity, .. } => {
                    let bind_group = self.xfb_copy_bind_group_for(device);
                    (self.efb_pack_pipelines.for_color(copy_format, intensity).unwrap(), bind_group)
                }
                EfbCopySource::Depth => {
                    let uniform_buffer = self.efb_depth_cache_uniform_buffer.clone();
                    let mut cache = std::mem::take(&mut self.depth_cache_bgs);
                    let bind_group = self.depth_bind_group_for(device, &mut cache, &uniform_buffer, false, "efb_depth_cache_bg");
                    self.depth_cache_bgs = cache;
                    (self.efb_depth_pack_pipelines.for_format(copy_format), bind_group)
                }
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &bind_group, &[]);
            rpass.insert_debug_marker("EFB copy: per-format pack into cache");
            rpass.draw(0..3, 0..1);
        }
        encoder.pop_debug_group();
        self.current_encoder = Some(encoder);

        self.efb_copy_cache.insert(
            crate::EfbCopyKey {
                dest_addr,
                width: dst_w,
                height: dst_h,
                format: copy_format,
            },
            crate::EfbCopyEntry {
                format: copy_format,
                native_w: dst_w,
                native_h: dst_h,
                texture: tex,
                view,
                palette_source,
            },
        );
    }

    fn acquire_efb_copy_target(
        &mut self,
        device: &wgpu::Device,
        dest_addr: Address,
        native_w: u32,
        native_h: u32,
        width: u32,
        height: u32,
        copy_format: CopyFormat,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        if let Some(entry) = self.efb_copy_cache.iter().find_map(|(key, entry)| {
            (key.dest_addr == dest_addr
                && key.width == native_w
                && key.height == native_h
                && key.format == copy_format
                && entry.texture.width() == width
                && entry.texture.height() == height)
                .then_some(entry)
        }) {
            return (entry.texture.clone(), entry.view.clone());
        }
        let stale: Vec<crate::EfbCopyKey> = self
            .efb_copy_cache
            .keys()
            .filter(|key| {
                key.dest_addr == dest_addr
                    && key.width == native_w
                    && key.height == native_h
                    && key.format == copy_format
            })
            .copied()
            .collect();
        for key in stale {
            self.efb_copy_cache.remove(&key);
        }
        self.bind_group_cache
            .retain(|key, _| !key.tex_keys.iter().any(|k| k.map(|t| t.ram_addr) == Some(dest_addr)));

        self.efb_copy_pool
            .get_mut(&(width, height))
            .and_then(Vec::pop)
            .unwrap_or_else(|| {
                let label = format!("efb_copy addr={dest_addr:#010x} size={width}x{height} fmt={copy_format:?}");
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            })
    }

    pub(crate) fn return_to_pool(&mut self, tex: wgpu::Texture, view: wgpu::TextureView) {
        const PER_BUCKET_CAP: usize = 8;
        let size = tex.size();
        let bucket = self.efb_copy_pool.entry((size.width, size.height)).or_default();
        if bucket.len() < PER_BUCKET_CAP {
            bucket.push((tex, view));
        }
    }

    pub(crate) fn return_load_texture_to_pool(&mut self, tex: wgpu::Texture) {
        const PER_BUCKET_CAP: usize = 8;

        // Pack textures are immutable and may be shared by several guest keys.
        if !tex.usage().contains(crate::LOAD_TEXTURE_USAGE) {
            return;
        }

        debug_assert_eq!(tex.format(), wgpu::TextureFormat::Rgba8Unorm);
        debug_assert_eq!(tex.sample_count(), 1);
        debug_assert_eq!(tex.dimension(), wgpu::TextureDimension::D2);

        let size = tex.size();
        let bucket = self
            .texture_pool
            .entry((size.width, size.height, tex.mip_level_count()))
            .or_default();
        if bucket.len() < PER_BUCKET_CAP {
            bucket.push(tex);
        }
    }

    fn ensure_xfb_texture(&mut self, device: &wgpu::Device, width: u32, height: u32, label_prefix: &str) {
        let cur = self.xfb_texture.size();
        if cur.width == width && cur.height == height {
            return;
        }

        let texture_label = format!("{label_prefix} size={width}x{height}");
        self.xfb_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&texture_label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.xfb_view = self.xfb_texture.create_view(&Default::default());
    }

    pub(crate) fn execute_present_xfb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        parts: &[XfbPart],
    ) {
        let width = self.scaled(width.max(1));
        let height = self.scaled(height.max(1));

        self.ensure_xfb_texture(device, width, height, "xfb_accum");

        let group_label = format!("PresentXfb size={width}x{height} parts={}", parts.len());
        let mut encoder = self.take_or_create_encoder(device);
        encoder.push_debug_group(&group_label);

        // Don't clear the XFB: let previous content persist so partial
        // frames show the last valid content instead of a black flash.

        let xfb_size = self.xfb_texture.size();

        for part in parts {
            let Some((tex, _)) = self.xfb_copies.get(&part.id) else {
                // Expected when the VI scans a buffer we've never snapshotted
                // (e.g. before the first copy to it); the previous frame is held.
                tracing::debug!(id = part.id, "present_xfb: XFB copy not found in cache, skipping part");
                let marker = format!("PresentXfb skip: missing part id={}", part.id);
                encoder.insert_debug_marker(&marker);
                continue;
            };

            let src_size = tex.size();
            let offset_x = self.scaled(part.offset_x);
            let offset_y = self.scaled(part.offset_y);
            let width = src_size.width.min(xfb_size.width.saturating_sub(offset_x));
            let height = src_size.height.min(xfb_size.height.saturating_sub(offset_y));
            if width == 0 || height == 0 {
                tracing::warn!(id = part.id, "present_xfb: zero-area XFB part after clamping, skipping");
                let marker = format!("PresentXfb skip: zero-area part id={}", part.id);
                encoder.insert_debug_marker(&marker);
                continue;
            }

            let marker = format!(
                "XFB part id={} dst=({},{} {}x{})",
                part.id, offset_x, offset_y, width, height
            );
            encoder.insert_debug_marker(&marker);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::default(),
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.xfb_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: offset_x,
                        y: offset_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::default(),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        encoder.pop_debug_group();
        self.current_encoder = Some(encoder);
        let _ = self.submit_pending(queue);
        self.xfb_has_content = true;
    }

    pub(crate) fn execute_present_raw_xfb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        pixels: &[u32],
    ) {
        let width = width.max(1);
        let height = height.max(1);

        if (pixels.len() as u64) < width as u64 * height as u64 {
            tracing::warn!(
                width,
                height,
                len = pixels.len(),
                "present_raw_xfb: pixel buffer too small, skipping"
            );
            return;
        }

        // The raw path never upscales: these pixels are the final image.
        self.ensure_xfb_texture(device, width, height, "xfb_raw");

        queue.write_texture(
            self.xfb_texture.as_image_copy(),
            bytemuck::cast_slice(&pixels[..(width as usize * height as usize)]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let _ = self.submit_pending(queue);
        self.xfb_has_content = true;
    }

    /// Queue an EFB region readback into `pending_writebacks`. The actual
    /// map+encode+ship happens at the next frame boundary via
    /// `drain_pending_writebacks`.
    pub(crate) fn execute_copy_efb_to_texture(
        &mut self,
        device: &wgpu::Device,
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
        depth_copy: bool,
        is_intensity: bool,
        alpha_supported: bool,
    ) {
        tracing::debug!(
            dest_addr = format!("{dest_addr:#010X}"),
            src_x,
            src_y,
            src_w,
            src_h,
            copy_format,
            mipmap,
            depth_copy,
            "efb_to_texture copy"
        );
        // Clamp the source to EFB bounds (mirrors execute_copy_xfb).
        let (source_w, source_h) = self.source_guest_size();
        let width = src_w.min(source_w.saturating_sub(src_x));
        let height = src_h.min(source_h.saturating_sub(src_y));
        if width == 0 || height == 0 {
            tracing::warn!(
                src_x,
                src_y,
                src_w,
                src_h,
                "efb_to_texture: zero-area region after clamping, skipping"
            );
            return;
        }

        let copy_format_option = if depth_copy {
            texture::CopyFormat::from_u8_depth(copy_format)
        } else {
            texture::CopyFormat::from_u8_color(copy_format)
        };
        let Some(copy_format_enum) = copy_format_option else {
            tracing::warn!(
                copy_format = format!("{copy_format:#x}"),
                "efb_to_texture: unsupported copy format, skipping readback"
            );
            return;
        };

        let readback_width = if dst_w > 0 {
            dst_w
        } else if mipmap {
            (width / 2).max(1)
        } else {
            width
        };
        let readback_height = if dst_h > 0 {
            dst_h
        } else if mipmap {
            (height / 2).max(1)
        } else {
            height
        };

        if depth_copy {
            if self.efb_writeback_enabled {
                self.execute_depth_writeback(
                    device,
                    filter,
                    dest_addr,
                    src_x,
                    src_y,
                    width,
                    height,
                    readback_width,
                    readback_height,
                    stride,
                    copy_format_enum,
                );
            } else {
                self.encode_depth_to_writeback_target(
                    device,
                    filter,
                    [src_x, src_y, width, height],
                    [readback_width, readback_height],
                );
            }

            let mut encoder = self.take_or_create_encoder(device);
            let palette_source = self.snapshot_palette_source(
                device,
                &mut encoder,
                dest_addr,
                copy_format_enum,
                self.efb_depth_writeback_target.as_ref().unwrap().0.as_image_copy(),
                readback_width,
                readback_height,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            self.current_encoder = Some(encoder);

            self.cache_efb_copy(
                device,
                filter,
                dest_addr,
                src_x,
                src_y,
                width,
                height,
                readback_width,
                readback_height,
                mipmap,
                copy_format_enum,
                EfbCopySource::Depth,
                palette_source,
            );
            return;
        }

        if self.efb_writeback_enabled {
            self.discard_superseded_writebacks(dest_addr, readback_width, readback_height, copy_format_enum, stride);
        }

        let (mut staging, staging_capacity, bytes_per_row, staging_size) = if self.efb_writeback_enabled {
            let bytes_per_row = align_up(readback_width as u64 * 4, 256);
            let staging_size = bytes_per_row * readback_height as u64;
            let (staging, staging_capacity) = self.acquire_readback_staging(device, staging_size);
            (Some(staging), staging_capacity, bytes_per_row, staging_size)
        } else {
            (None, 0, 0, 0)
        };

        let group_label = format!(
            "CopyEfbToTexture addr={dest_addr:#010x} src=({src_x},{src_y} {width}x{height}) fmt={copy_format_enum:?} mip={mipmap} stride={stride} depth={depth_copy}"
        );

        let shader_readback =
            self.efb_scale > 1 || mipmap || !filter.is_identity() || readback_width != width || readback_height != height;
        if shader_readback {
            Self::ensure_writeback_target(
                device,
                &mut self.efb_color_readback_target,
                readback_width,
                readback_height,
                self.surface_format,
                "efb_color_readback_target",
            );

            let mode = if mipmap {
                CopySampleMode::Half
            } else {
                CopySampleMode::Direct
            };

            let uniforms = self.copy_uniforms(
                [src_x, src_y, width, height],
                [readback_width, readback_height],
                filter,
                mode,
            );

            let mut encoder = self.take_or_create_encoder(device);
            crate::stage_buffer_write(
                &mut self.upload_belt,
                &mut encoder,
                &self.efb_color_readback_uniform_buffer,
                0,
                bytemuck::bytes_of(&uniforms),
            );
            self.current_encoder = Some(encoder);
        }

        let mut encoder = self.take_or_create_encoder(device);
        encoder.push_debug_group(&group_label);

        let (src_texture, src_origin) = if !shader_readback {
            (
                self.source_resolved_texture(),
                wgpu::Origin3d {
                    x: self.scaled(src_x),
                    y: self.scaled(src_y),
                    z: 0,
                },
            )
        } else {
            let readback_bg = self.efb_readback_bind_group_for(device);
            let (readback_tex, readback_view) = self.efb_color_readback_target.as_ref().unwrap();
            let readback_tex = readback_tex.clone();
            let readback_view = readback_view.clone();

            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("efb_color_readback_downsample"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &readback_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                rpass.set_viewport(0.0, 0.0, readback_width as f32, readback_height as f32, 0.0, 1.0);
                rpass.set_scissor_rect(0, 0, readback_width, readback_height);
                rpass.set_pipeline(&self.xfb_copy_pipeline);
                rpass.set_bind_group(0, &readback_bg, &[]);
                rpass.draw(0..3, 0..1);
            }

            (readback_tex, wgpu::Origin3d::ZERO)
        };

        let src = wgpu::TexelCopyTextureInfo {
            texture: &src_texture,
            mip_level: 0,
            origin: src_origin,
            aspect: wgpu::TextureAspect::All,
        };
        let palette_source = self.snapshot_palette_source(
            device,
            &mut encoder,
            dest_addr,
            copy_format_enum,
            src,
            readback_width,
            readback_height,
            self.surface_format.remove_srgb_suffix(),
        );

        if self.efb_writeback_enabled
            && let Some(staging_buffer) = staging.as_ref()
        {
            encoder.copy_texture_to_buffer(
                src,
                wgpu::TexelCopyBufferInfo {
                    buffer: staging_buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row as u32),
                        rows_per_image: Some(readback_height),
                    },
                },
                wgpu::Extent3d {
                    width: readback_width,
                    height: readback_height,
                    depth_or_array_layers: 1,
                },
            );
        }
        encoder.pop_debug_group();
        self.current_encoder = Some(encoder);

        let swap_bgra = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        if self.efb_writeback_enabled && let Some(staging_buffer) = staging.take() {
            self.pending_writebacks.push(PendingWriteback {
                dest_addr,
                staging: staging_buffer,
                staging_capacity,
                bytes_per_row,
                staging_size,
                width: readback_width,
                height: readback_height,
                copy_format: copy_format_enum,
                stride,
                swap_bgra,
                force_opaque: !alpha_supported,
            });
        }

        self.cache_efb_copy(
            device,
            filter,
            dest_addr,
            src_x,
            src_y,
            width,
            height,
            readback_width,
            readback_height,
            mipmap,
            copy_format_enum,
            EfbCopySource::Color {
                intensity: is_intensity,
                alpha_supported,
            },
            palette_source,
        );
    }

    fn execute_depth_writeback(
        &mut self,
        device: &wgpu::Device,
        filter: CopyFilter,
        dest_addr: Address,
        src_x: u32,
        src_y: u32,
        width: u32,
        height: u32,
        encode_w: u32,
        encode_h: u32,
        stride: u32,
        copy_format_enum: texture::CopyFormat,
    ) {
        let encode_w = encode_w.max(1);
        let encode_h = encode_h.max(1);
        self.discard_superseded_writebacks(dest_addr, encode_w, encode_h, copy_format_enum, stride);

        let (staging, staging_capacity, bytes_per_row) =
            self.encode_depth_readback(device, filter, [src_x, src_y, width, height], [encode_w, encode_h]);
        let staging_size = bytes_per_row * encode_h as u64;

        self.pending_writebacks.push(PendingWriteback {
            dest_addr,
            staging,
            staging_capacity,
            bytes_per_row,
            staging_size,
            width: encode_w,
            height: encode_h,
            copy_format: copy_format_enum,
            stride,
            swap_bgra: false,
            force_opaque: false,
        });
    }

    fn snapshot_palette_source(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dest_addr: Address,
        copy_format: CopyFormat,
        src: wgpu::TexelCopyTextureInfo<'_>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Option<wgpu::Texture> {
        if !copy_format.is_palette_index() {
            return None;
        }

        let texture = self
            .efb_copy_entry_for(dest_addr, width, height)
            .and_then(|entry| entry.palette_source.as_ref())
            .filter(|texture| texture.width() == width && texture.height() == height && texture.format() == format)
            .cloned()
            .unwrap_or_else(|| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("efb_native_palette_source"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            });
        encoder.copy_texture_to_texture(src, texture.as_image_copy(), texture.size());
        Some(texture)
    }

    fn encode_depth_to_writeback_target(
        &mut self,
        device: &wgpu::Device,
        filter: CopyFilter,
        [src_x, src_y, width, height]: [u32; 4],
        [encode_w, encode_h]: [u32; 2],
    ) {
        Self::ensure_writeback_target(
            device,
            &mut self.efb_depth_writeback_target,
            encode_w,
            encode_h,
            wgpu::TextureFormat::Rgba8Unorm,
            "efb_depth_writeback_target",
        );

        let uniforms = self.copy_uniforms(
            [src_x, src_y, width, height],
            [encode_w, encode_h],
            filter,
            CopySampleMode::Direct,
        );

        let uniform_buffer = self.efb_depth_resolve_uniform_buffer.clone();
        let mut cache = std::mem::take(&mut self.depth_resolve_bgs);
        let bind_group = self.depth_bind_group_for(device, &mut cache, &uniform_buffer, true, "efb_depth_resolve_bg");
        self.depth_resolve_bgs = cache;

        let mut encoder = self.take_or_create_encoder(device);
        crate::stage_buffer_write(
            &mut self.upload_belt,
            &mut encoder,
            &self.efb_depth_resolve_uniform_buffer,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        let (writeback_tex, writeback_view) = self.efb_depth_writeback_target.as_ref().unwrap();
        let _ = writeback_tex;
        encoder.push_debug_group(&format!(
            "EfbDepth src=({src_x},{src_y} {width}x{height}) dst={encode_w}x{encode_h}"
        ));
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("efb_depth_writeback_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &writeback_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rpass.set_viewport(0.0, 0.0, encode_w as f32, encode_h as f32, 0.0, 1.0);
            rpass.set_scissor_rect(0, 0, encode_w, encode_h);
            rpass.set_pipeline(self.efb_depth_pack_pipelines.for_format(CopyFormat::Z24X8));
            rpass.set_bind_group(0, &bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }
        encoder.pop_debug_group();
        self.current_encoder = Some(encoder);
    }

    fn encode_depth_readback(
        &mut self,
        device: &wgpu::Device,
        filter: CopyFilter,
        rect: [u32; 4],
        [encode_w, encode_h]: [u32; 2],
    ) -> (wgpu::Buffer, u64, u64) {
        self.encode_depth_to_writeback_target(device, filter, rect, [encode_w, encode_h]);

        let bytes_per_row = align_up(encode_w as u64 * 4, 256);
        let staging_size = bytes_per_row * encode_h as u64;
        let (staging, staging_capacity) = self.acquire_readback_staging(device, staging_size);

        let mut encoder = self.current_encoder.take().unwrap_or_else(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gx_frame_encoder"),
            })
        });
        let (writeback_tex, _) = self.efb_depth_writeback_target.as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: writeback_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::default(),
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(encode_h),
                },
            },
            wgpu::Extent3d {
                width: encode_w,
                height: encode_h,
                depth_or_array_layers: 1,
            },
        );
        self.pending_command_buffers.push(encoder.finish());

        (staging, staging_capacity, bytes_per_row)
    }

    pub fn peek_efb_depth(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, x: u32, y: u32) -> u32 {
        if x >= crate::EFB_WIDTH || y >= crate::EFB_HEIGHT {
            return 0x00FF_FFFF;
        }

        // Serve repeated peeks of the same point from a short-lived cache
        // (the game raycasts the same ground point every frame). The
        // synchronous readback drains the submission queue, which keeps
        // the Adreno driver from timing out under submission backlog.
        let now = std::time::Instant::now();
        if let Some((cx, cy, value, at)) = self.depth_peek_cache {
            if cx == x && cy == y && now.duration_since(at) < std::time::Duration::from_millis(100) {
                return value;
            }
        }
        let value = self
            .read_efb_depth(device, queue, [x, y, 1, 1])
            .and_then(|v| v.first().copied())
            .unwrap_or(0x00FF_FFFF);
        self.depth_peek_cache = Some((x, y, value, now));
        value
    }

    pub(crate) fn capture_efb_depth(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Vec<u32>> {
        self.read_efb_depth(device, queue, [0, 0, crate::EFB_WIDTH, crate::EFB_HEIGHT])
    }

    fn read_efb_depth(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, rect: [u32; 4]) -> Option<Vec<u32>> {
        let [_, _, width, height] = rect;
        if width == 0 || height == 0 {
            return None;
        }

        self.flush_pending_draws(device);

        let (staging, capacity, stride) =
            self.encode_depth_readback(device, CopyFilter::IDENTITY, rect, [width, height]);

        let submission_index = self.submit_pending(queue);
        let size = stride * height as u64;

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..size).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        let poll = device.poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(std::time::Duration::from_secs(5)),
        });

        let result = if poll.is_ok() && matches!(rx.try_recv(), Ok(Ok(()))) {
            let mapped = match staging.slice(..size).get_mapped_range() {
                Ok(m) => m,
                Err(_) => {
                    staging.unmap();
                    self.return_readback_staging(staging, capacity);
                    return None;
                }
            };

            Some(
                mapped
                    .chunks_exact(stride as usize)
                    .flat_map(|row| {
                        row[..width as usize * 4]
                            .chunks_exact(4)
                            .map(|p| ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32)
                    })
                    .collect(),
            )
        } else {
            tracing::warn!(?poll, "EFB depth snapshot failed");
            None
        };

        staging.unmap();
        self.return_readback_staging(staging, capacity);

        result
    }

    pub(crate) fn ensure_writeback_target(
        device: &wgpu::Device,
        slot: &mut Option<(wgpu::Texture, wgpu::TextureView)>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        label: &str,
    ) {
        let (target_w, target_h) = slot
            .as_ref()
            .map(|(t, _)| (t.size().width, t.size().height))
            .unwrap_or((0, 0));
        if slot.is_some() && width <= target_w && height <= target_h {
            return;
        }

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: target_w.max(width).max(64),
                height: target_h.max(height).max(64),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        *slot = Some((tex, view));
    }

    pub(crate) fn acquire_readback_staging(&mut self, device: &wgpu::Device, staging_size: u64) -> (wgpu::Buffer, u64) {
        let capacity = staging_size.next_power_of_two().max(4096);
        if let Some(bucket) = self.efb_readback_staging_pool.get_mut(&capacity) {
            if let Some(buf) = bucket.pop() {
                return (buf, capacity);
            }
        }

        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("efb_readback_staging"),
            size: capacity,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        (buf, capacity)
    }

    fn discard_superseded_writebacks(
        &mut self,
        dest_addr: Address,
        width: u32,
        height: u32,
        copy_format: texture::CopyFormat,
        stride: u32,
    ) {
        let mut i = 0;

        while i < self.pending_writebacks.len() {
            let pending = &self.pending_writebacks[i];

            if pending.dest_addr == dest_addr
                && pending.width == width
                && pending.height == height
                && pending.copy_format == copy_format
                && pending.stride == stride
            {
                let old = self.pending_writebacks.remove(i);
                self.return_readback_staging(old.staging, old.staging_capacity);
            } else {
                i += 1;
            }
        }
    }

    pub(crate) fn return_readback_staging(&mut self, buf: wgpu::Buffer, capacity: u64) {
        const MAX_PER_BUCKET: usize = 8;
        let bucket = self.efb_readback_staging_pool.entry(capacity).or_default();
        if bucket.len() < MAX_PER_BUCKET {
            bucket.push(buf);
        }
    }

    pub fn set_efb_writeback_enabled(&mut self, enabled: bool) {
        self.efb_writeback_enabled = enabled;
    }

    pub(crate) fn drain_pending_writebacks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ram: &mut recko::mmio::RamViewMut<'_>,
    ) {
        if self.pending_writebacks.is_empty() {
            return;
        }
        if !self.efb_writeback_enabled {
            self.pending_writebacks.clear();
            return;
        }

        let submission_index = self.submit_pending(queue);

        for pending in &self.pending_writebacks {
            pending
                .staging
                .slice(..pending.staging_size)
                .map_async(wgpu::MapMode::Read, |_| {});
        }

        if let Err(err) = device.poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(std::time::Duration::from_secs(5)),
        }) {
            tracing::warn!(?err, "efb writeback drain: device poll failed");
            // Best-effort: drop the buffers back into the pool so we don't leak.
            let pending: Vec<PendingWriteback> = self.pending_writebacks.drain(..).collect();
            for w in pending {
                self.return_readback_staging(w.staging, w.staging_capacity);
            }
            return;
        }

        let pending: Vec<PendingWriteback> = self.pending_writebacks.drain(..).collect();
        for w in pending {
            let mut rgba = vec![0u8; (w.width * w.height * 4) as usize];
            {
                let slice = w.staging.slice(..w.staging_size);
                let mapped = match slice.get_mapped_range() {
                    Ok(m) => m,
                    Err(_) => {
                        w.staging.unmap();
                        continue;
                    }
                };
                let row_bytes = (w.width * 4) as usize;
                let src_row_bytes = w.bytes_per_row as usize;

                for y in 0..w.height as usize {
                    let src_row = &mapped[y * src_row_bytes..y * src_row_bytes + row_bytes];
                    let dst_row = &mut rgba[y * row_bytes..y * row_bytes + row_bytes];

                    if w.swap_bgra {
                        for i in 0..w.width as usize {
                            dst_row[i * 4] = src_row[i * 4 + 2];
                            dst_row[i * 4 + 1] = src_row[i * 4 + 1];
                            dst_row[i * 4 + 2] = src_row[i * 4];
                            dst_row[i * 4 + 3] = src_row[i * 4 + 3];
                        }
                    } else {
                        dst_row.copy_from_slice(src_row);
                    }
                }
            }
            w.staging.unmap();

            if w.force_opaque {
                for pixel in rgba.chunks_exact_mut(4) {
                    pixel[3] = 255;
                }
            }

            let encoded = texture::encode_from_rgba(&rgba, w.width as usize, w.height as usize, w.copy_format);
            let row_bytes = texture::encoded_row_bytes(w.width, w.copy_format);
            let row_count = texture::encoded_row_count(w.height, w.copy_format);
            let dest_stride_bytes = w.stride as usize;

            texture::write_strided_copy_to_ram(ram, w.dest_addr, &encoded, row_bytes, row_count, dest_stride_bytes);

            self.return_readback_staging(w.staging, w.staging_capacity);
        }
    }

    fn ensure_draw_capacity(&mut self, count: usize) {
        if count <= self.draw_uniform_capacity {
            return;
        }
        self.draw_uniform_capacity = count.next_power_of_two();
    }
}

pub(crate) fn grow_capacity(current: u64, needed: u64) -> u64 {
    if needed <= current {
        current
    } else {
        needed.next_power_of_two().max(needed).max(current)
    }
}

fn run_raw_vertex_job(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    draw_buffer: &wgpu::Buffer,
    vertex_section_offset: u64,
    pipelines: &mut rustc_hash::FxHashMap<recko::host::VertexDecodeKey, (wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
    job: &crate::RawVertexJob,
) {
    let (pipeline, layout) = pipelines.entry(job.raw.key).or_insert_with(|| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raw_vertex_decode"),
            source: wgpu::ShaderSource::Wgsl(
                crate::vertex_decode::decode_shader(&job.raw.key, true).into(),
            ),
        });
        let entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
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
            label: Some("raw_vertex_decode_layout"),
            entries: &[entry(0, true), entry(1, false), entry(2, true), entry(3, true)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raw_vertex_decode_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raw_vertex_decode_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        (pipeline, layout)
    });

    let host_buffer = |label: &str, bytes: &[u8]| {
        let mut data = bytes.to_vec();
        data.resize(data.len().next_multiple_of(4).max(4), 0);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("map raw vertex buffer")
            .copy_from_slice(&data);
        buffer.unmap();
        buffer
    };

    let src = host_buffer("raw_vertex_src", &job.raw.data);
    let xf = host_buffer("raw_vertex_xf", bytemuck::cast_slice(&job.raw.xf));
    let ram = host_buffer("raw_vertex_ram", &job.raw.ram);
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raw_vertex_dst"),
        size: job.byte_len as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raw_vertex_decode_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: xf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: ram.as_entire_binding() },
        ],
    });

    let bytes_per_vertex = job.stride_floats * 4;
    let vertex_count = job.byte_len / bytes_per_vertex;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raw_vertex_decode_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(vertex_count.div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&dst, 0, draw_buffer, vertex_section_offset + job.packed_offset as u64, job.byte_len as u64);
}
