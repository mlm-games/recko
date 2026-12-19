use std::fs::{self, File};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::align_up;
use crate::sink::TargetAspect;

pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl CapturedFrame {
    pub fn with_aspect(self, aspect: TargetAspect) -> Self {
        let TargetAspect::Ratio(ratio) = aspect else {
            return self;
        };
        let width = (self.height as f32 * ratio).round() as u32;
        if width == self.width {
            return self;
        }

        let scale = self.width as f32 / width as f32;
        let max_x = self.width as usize - 1;
        let samples: Vec<_> = (0..width)
            .map(|x| {
                let src = ((x as f32 + 0.5) * scale - 0.5).clamp(0.0, max_x as f32);
                let left = src.floor() as usize;
                (left * 4, (left + 1).min(max_x) * 4, src.fract())
            })
            .collect();

        let mut rgba = vec![0; width as usize * self.height as usize * 4];
        for (src, dst) in self
            .rgba
            .chunks_exact(self.width as usize * 4)
            .zip(rgba.chunks_exact_mut(width as usize * 4))
        {
            for (pixel, &(left, right, weight)) in dst.chunks_exact_mut(4).zip(&samples) {
                for channel in 0..4 {
                    pixel[channel] = (src[left + channel] as f32 * (1.0 - weight)
                        + src[right + channel] as f32 * weight)
                        .round() as u8;
                }
            }
        }

        Self {
            width,
            height: self.height,
            rgba,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureRequest {
    None,
    FullWindow,
    GameOnly,
}

pub struct ScreenshotControl {
    pending: CaptureRequest,
}

impl ScreenshotControl {
    pub fn new() -> Self {
        Self {
            pending: CaptureRequest::None,
        }
    }

    pub fn request(&mut self, req: CaptureRequest) {
        if req != CaptureRequest::None {
            self.pending = req;
        }
    }

    pub fn take_pending(&mut self) -> CaptureRequest {
        std::mem::replace(&mut self.pending, CaptureRequest::None)
    }
}

impl Default for ScreenshotControl {
    fn default() -> Self {
        Self::new()
    }
}

/// Non-blocking variant of `capture_texture`: one capture in flight at a
/// time, polled with a zero timeout. `begin` submits the copy, `poll_ready`
/// returns the frame once the map callback has fired. Lets present loops
/// show the last completed frame instead of stalling on GPU readback.
pub struct AsyncCapture {
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    width: u32,
    height: u32,
    swap: bool,
    ready: Option<Arc<AtomicBool>>,
    in_flight: bool,
}

impl AsyncCapture {
    pub const fn new() -> Self {
        Self {
            buffer: None,
            capacity: 0,
            width: 0,
            height: 0,
            swap: false,
            ready: None,
            in_flight: false,
        }
    }

    pub fn begin(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> bool {
        if self.in_flight {
            return false;
        }
        let size = texture.size();
        let (width, height) = (size.width, size.height);
        if width == 0 || height == 0 {
            return false;
        }
        let swap = match texture.format() {
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
            _ => return false,
        };
        let bytes_per_row = align_up(width as u64 * 4, 256);
        let staging_size = bytes_per_row * height as u64;
        if self.buffer.is_none() || self.capacity < staging_size {
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("async_capture_staging"),
                size: staging_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.capacity = staging_size;
        }
        let buffer = self.buffer.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_capture_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::default(),
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let ready = Arc::new(AtomicBool::new(false));
        let ready_cb = ready.clone();
        buffer
            .slice(..staging_size)
            .map_async(wgpu::MapMode::Read, move |_| {
                ready_cb.store(true, Ordering::SeqCst);
            });
        self.ready = Some(ready);
        self.width = width;
        self.height = height;
        self.swap = swap;
        self.in_flight = true;
        true
    }

    pub fn poll_ready(&mut self, device: &wgpu::Device) -> Option<CapturedFrame> {
        if !self.in_flight {
            return None;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        if !self.ready.as_ref().is_some_and(|r| r.load(Ordering::SeqCst)) {
            return None;
        }
        let (width, height, swap) = (self.width, self.height, self.swap);
        let bytes_per_row = align_up(width as u64 * 4, 256) as usize;
        let staging_size = bytes_per_row * height as usize;
        let mut rgba = vec![0u8; (width * height * 4) as usize];

        let decoded = {
            let Some(buffer) = self.buffer.as_ref() else {
                self.in_flight = false;
                self.ready = None;
                return None;
            };

            let decoded = match buffer.slice(..staging_size as u64).get_mapped_range() {
                Ok(mapped) => {
                    let row_bytes = (width * 4) as usize;
                    for y in 0..height as usize {
                        let src_row = &mapped[y * bytes_per_row..y * bytes_per_row + row_bytes];
                        let dst_row = &mut rgba[y * row_bytes..y * row_bytes + row_bytes];
                        if swap {
                            for i in 0..width as usize {
                                dst_row[i * 4] = src_row[i * 4 + 2];
                                dst_row[i * 4 + 1] = src_row[i * 4 + 1];
                                dst_row[i * 4 + 2] = src_row[i * 4];
                                dst_row[i * 4 + 3] = src_row[i * 4 + 3];
                            }
                        } else {
                            dst_row.copy_from_slice(src_row);
                        }
                    }
                    true
                }
                Err(_) => false,
            };
            buffer.unmap();
            decoded
        };

        self.in_flight = false;
        self.ready = None;
        if !decoded {
            tracing::warn!("async capture: mapped range unavailable, dropping frame");
            return None;
        }
        Some(CapturedFrame { width, height, rgba })
    }
}

impl Default for AsyncCapture {
    fn default() -> Self {
        Self::new()
    }
}

pub fn capture_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Option<CapturedFrame> {
    let size = texture.size();
    let width = size.width;
    let height = size.height;
    if width == 0 || height == 0 {
        return None;
    }

    let format = texture.format();
    let swap = match format {
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
        _ => {
            tracing::warn!(?format, "capture_texture: unsupported texture format");
            return None;
        }
    };

    let bytes_per_row = align_up(width as u64 * 4, 256);
    let staging_size = bytes_per_row * height as u64;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot_staging"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("screenshot_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::default(),
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row as u32),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..staging_size);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    match device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_secs(5)),
    }) {
        Ok(status) if status.wait_finished() => {}
        Ok(status) => {
            tracing::warn!(?status, "capture_texture: device poll did not finish");
            return None;
        }
        Err(err) => {
            tracing::warn!(?err, "capture_texture: device poll failed");
            return None;
        }
    }

    let mut rgba = vec![0u8; (width * height * 4) as usize];
    {
        let Ok(mapped) = slice.get_mapped_range() else {
            tracing::warn!("capture_texture: staging range unavailable");
            return None;
        };
        let row_bytes = (width * 4) as usize;
        let src_row_bytes = bytes_per_row as usize;
        for y in 0..height as usize {
            let src_row = &mapped[y * src_row_bytes..y * src_row_bytes + row_bytes];
            let dst_row = &mut rgba[y * row_bytes..y * row_bytes + row_bytes];
            if swap {
                for i in 0..width as usize {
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
    staging.unmap();

    Some(CapturedFrame { width, height, rgba })
}

pub fn save_png_async(path: PathBuf, frame: CapturedFrame, force_opaque: bool) {
    std::thread::Builder::new()
        .name("screenshot-encode".into())
        .spawn(move || match self::write_png(&path, frame, force_opaque) {
            Ok(()) => tracing::info!(path = %path.display(), "saved screenshot"),
            Err(err) => tracing::error!(path = %path.display(), ?err, "screenshot save failed"),
        })
        .ok();
}

pub fn write_png(path: &Path, mut frame: CapturedFrame, force_opaque: bool) -> std::io::Result<()> {
    if force_opaque {
        for px in frame.rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, frame.width, frame.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);

    let mut png_writer = encoder.write_header().map_err(std::io::Error::other)?;
    png_writer
        .write_image_data(&frame.rgba)
        .map_err(std::io::Error::other)?;

    Ok(())
}

pub fn timestamped_path(prefix: &str) -> PathBuf {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    recko::paths::resolve("screenshots").join(format!("{prefix}_{millis}.png"))
}
