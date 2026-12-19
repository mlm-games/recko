use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use backend_wgpu::GxRenderer;
use backend_wgpu::sink::InlineSink;
use recko::host::RenderSink;

use super::{Gx, LightObj, TexObj, TlutObj};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GXColorS10 {
    r: i16,
    g: i16,
    b: i16,
    a: i16,
}

#[repr(C)]
pub struct GXVtxDescList {
    attr: u32,
    ty: u32,
}

#[repr(C)]
pub struct GXVtxAttrFmtList {
    attr: u32,
    cnt: u32,
    ty: u32,
    frac: u8,
}

struct Backend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Arc<Mutex<GxRenderer>>,
    sink: InlineSink,
    efb_scale: u32,
}

static GX: OnceLock<Mutex<Gx>> = OnceLock::new();
static BACKEND: Mutex<Option<Backend>> = Mutex::new(None);
static FIFO_BASE: AtomicUsize = AtomicUsize::new(0);
static FIFO_HANDLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static FIFO_SIZE: AtomicUsize = AtomicUsize::new(0);
static SHARED_REQUIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static VIEWPORT_FIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static VIEWPORT_OVERRIDE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
static EFB_SCALE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

fn gx() -> std::sync::MutexGuard<'static, Gx> {
    let mut g = GX.get_or_init(|| {
        let mut g = Gx::uninitialized();
        unsafe { g.gp.enable_host_pointers() };
        Mutex::new(g)
    }).lock().unwrap();
    if let Some(provider) = MEM1_PROVIDER.get() {
        let info = provider();
        if info.base != 0 && info.size != 0 && (g.aliased_base != info.base || g.mmio.ram.len() != info.size) {
            g.alias_mem1(info.base as *mut u8, info.size);
        }
    }
    g
}

#[repr(C)]
pub struct Mem1Info {
    pub base: usize,
    pub size: usize,
}

pub type Mem1Provider = extern "C" fn() -> Mem1Info;

static MEM1_PROVIDER: OnceLock<Mem1Provider> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn recko_gx_set_mem1_provider(provider: Mem1Provider) {
    let _ = MEM1_PROVIDER.set(provider);
}

static EXTERNAL_DEVICE: Mutex<Option<(wgpu::Device, wgpu::Queue)>> = Mutex::new(None);
static DISPLAY: Mutex<Option<wgpu::Texture>> = Mutex::new(None);
static OUTPUT_SIZE: Mutex<(u32, u32)> = Mutex::new((0, 0));
static LOGICAL_SIZE: Mutex<(u32, u32)> = Mutex::new((640, 480));

pub fn recko_gx_set_output_size(width: u32, height: u32) {
    *OUTPUT_SIZE.lock().unwrap() = (width, height);
}

pub fn recko_gx_display_texture() -> Option<wgpu::Texture> {
    DISPLAY.lock().unwrap().clone()
}

#[unsafe(no_mangle)]
static RAW_VERTICES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Opt into decoding raw GX vertex streams on the GPU. Applies to the
/// current backend and to any backend created later.
#[unsafe(no_mangle)]
pub extern "C" fn recko_gx_set_raw_vertices(enabled: bool) {
    RAW_VERTICES.store(enabled, std::sync::atomic::Ordering::Relaxed);
    if let Some(backend) = BACKEND.lock().unwrap().as_mut() {
        backend.sink.set_raw_vertex_decode(enabled);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn recko_gx_present(width: u32, height: u32) {
    if width == 0 || height == 0 {
        return;
    }
    *LOGICAL_SIZE.lock().unwrap() = (width, height);
    let mut g = gx();
    #[cfg(feature = "gx-stats")]
    let fifo_t0 = std::time::Instant::now();
    with_sink(|backend| {
        g.flush(&mut backend.sink);
        #[cfg(feature = "gx-stats")]
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static FIFO_NS: AtomicU64 = AtomicU64::new(0);
            static FIFO_N: AtomicU64 = AtomicU64::new(0);
            FIFO_NS.fetch_add(fifo_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if FIFO_N.fetch_add(1, Ordering::Relaxed) % 60 == 59 {
                static GP_PREV: std::sync::Mutex<[u64; 5]> = std::sync::Mutex::new([0; 5]);
                let s = g.gp.gx_stats();
                let cur = [s.draw_calls, s.vertices, s.fifo_bytes, s.texture_loads, s.create_draw_call_ns];
                let mut prev = GP_PREV.lock().unwrap();
                eprintln!(
                    "recko-perf fifo_flush_ms={:.2} gp_draws={} gp_verts={} gp_fifoKB={} gp_texloads={} gp_avg_draw_us={:.2}",
                    FIFO_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / 60.0,
                    (cur[0] - prev[0]) / 60,
                    (cur[1] - prev[1]) / 60,
                    (cur[2] - prev[2]) / 1024 / 60,
                    (cur[3] - prev[3]) / 60,
                    (cur[4] - prev[4]) as f64 / (cur[0] - prev[0]).max(1) as f64 / 1000.0,
                );
                *prev = cur;
            }
        }
        let frame = backend.sink.present_frame(width, height, recko_gx_display_texture());
        *DISPLAY.lock().unwrap() = Some(frame);
        if backend.sink.wants_raw_vertices() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static PRESENTS: AtomicU64 = AtomicU64::new(0);
            if PRESENTS.fetch_add(1, Ordering::Relaxed) % 60 == 0 {
                log::info!("recko-gx: raw draws {}", backend.sink.raw_draws());
            }
        }
    });
    let scale = EFB_SCALE.load(Ordering::Relaxed);
    let mut backend = BACKEND.lock().unwrap();
    if backend.as_ref().is_some_and(|b| b.efb_scale != scale) {
        *backend = None;
        drop(backend);
        g.reset_for_new_backend();
        let _ = ensure_backend(scale);
    }
}

pub fn recko_gx_require_external_device() {
    SHARED_REQUIRED.store(true, Ordering::Relaxed);
}

pub fn recko_gx_has_external_device() -> bool {
    EXTERNAL_DEVICE.lock().unwrap().is_some()
}

pub fn recko_gx_viewport_fit() -> bool {
    match VIEWPORT_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => VIEWPORT_FIT.load(Ordering::Relaxed),
    }
}

pub fn recko_gx_set_viewport_fit_override(fit: Option<bool>) {
    VIEWPORT_OVERRIDE.store(
        match fit {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        },
        Ordering::Relaxed,
    );
}

pub fn recko_gx_set_efb_scale(scale: u32) {
    EFB_SCALE.store(scale.clamp(1, backend_wgpu::MAX_EFB_SCALE), Ordering::Relaxed);
}

pub fn recko_gx_set_external_device(device: wgpu::Device, queue: wgpu::Queue) {
    let unchanged = {
        let mut external = EXTERNAL_DEVICE.lock().unwrap();
        let unchanged = matches!(external.as_ref(), Some((existing_device, existing_queue)) if *existing_device == device && *existing_queue == queue);
        if !unchanged {
            *external = Some((device.clone(), queue.clone()));
        }
        unchanged
    };
    if unchanged {
        return;
    }
    let mut g = gx();
    {
        let mut backend = BACKEND.lock().unwrap();
        if let Some(existing) = backend.as_ref()
            && existing.device == device
            && existing.queue == queue
        {
            return;
        }
        *backend = None;
        *DISPLAY.lock().unwrap() = None;
    }
    g.reset_for_new_backend();
    let _ = ensure_backend(EFB_SCALE.load(Ordering::Relaxed));
}

/// The renderer's EFB color texture, for hosts sharing the device via
/// [`recko_gx_set_external_device`]. Dimensions are the scaled EFB size.
pub fn recko_gx_efb_texture() -> Option<(wgpu::Texture, u32, u32)> {
    if !has_backend() {
        let _ = ensure_backend(EFB_SCALE.load(Ordering::Relaxed));
    }
    let backend = BACKEND.lock().unwrap();
    let backend = backend.as_ref()?;
    let renderer = backend.renderer.lock().unwrap();
    let texture = renderer.efb_texture().clone();
    let size = texture.size();
    Some((texture, size.width, size.height))
}

pub fn recko_gx_offscreen_size() -> Option<(u32, u32)> {
    let backend = BACKEND.lock().unwrap();
    let backend = backend.as_ref()?;
    let renderer = backend.renderer.lock().unwrap();
    renderer.offscreen_guest_size()
}

/// GPU-side copy of the EFB color texture into `dst` (same device).
/// Copies the overlapping region at the origin; no CPU readback.
pub fn recko_gx_copy_efb_to_texture(dst: &wgpu::Texture) {
    let (device, queue, src) = {
        let backend = BACKEND.lock().unwrap();
        let Some(b) = backend.as_ref() else {
            return;
        };
        let renderer = b.renderer.lock().unwrap();
        (b.device.clone(), b.queue.clone(), renderer.efb_texture().clone())
    };
    let src_size = src.size();
    let dst_size = dst.size();
    let extent = wgpu::Extent3d {
        width: src_size.width.min(dst_size.width),
        height: src_size.height.min(dst_size.height),
        depth_or_array_layers: 1,
    };
    if extent.width == 0 || extent.height == 0 {
        return;
    }
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("recko-gx present copy"),
    });
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &src,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: dst,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        extent,
    );
    queue.submit(std::iter::once(encoder.finish()));
}

fn ensure_backend(efb_scale: u32) -> bool {
    if BACKEND.lock().unwrap().is_some() {
        return true;
    }
    let external = EXTERNAL_DEVICE.lock().unwrap().clone();
    if external.is_none() && SHARED_REQUIRED.load(Ordering::Relaxed) {
        return false;
    }
    let (device, queue) = match external {
        Some(pair) => pair,
        None => {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .expect("recko-gx: no adapter");
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("recko-gx: no device")
        }
    };
    device.on_uncaptured_error(std::sync::Arc::new(|err: wgpu::Error| {
        eprintln!("recko-gx: wgpu validation error (continuing): {err}");
    }));
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (renderer, mut sink) = InlineSink::new_with_scale(device.clone(), queue.clone(), format, efb_scale);
    let raw_vertices = RAW_VERTICES.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var_os("DUSK_RAW_VERTICES").is_some_and(|value| value != "0");
    if raw_vertices {
        sink.set_raw_vertex_decode(true);
    }
    renderer.lock().unwrap().set_efb_writeback_enabled(false);
    let mut backend = BACKEND.lock().unwrap();
    if backend.is_some() {
        return true;
    }
    *backend = Some(Backend {
        device,
        queue,
        renderer,
        sink,
        efb_scale,
    });
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn recko_gx_readback_rgba8(dst: *mut u8, capacity: u32, out_w: *mut u32, out_h: *mut u32) -> i32 {
    if !ensure_backend(EFB_SCALE.load(Ordering::Relaxed)) {
        return 0;
    }
    let (device, queue, renderer) = {
        let backend = BACKEND.lock().unwrap();
        let Some(b) = backend.as_ref() else {
            return 0;
        };
        (b.device.clone(), b.queue.clone(), b.renderer.clone())
    };
    let texture = {
        let renderer = renderer.lock().unwrap();
        renderer.efb_texture().clone()
    };
    static ASYNC_CAPTURE: std::sync::Mutex<backend_wgpu::capture::AsyncCapture> =
        std::sync::Mutex::new(backend_wgpu::capture::AsyncCapture::new());
    let mut ac = ASYNC_CAPTURE.lock().unwrap();
    if let Some(frame) = ac.poll_ready(&device) {
        let need = (frame.width * frame.height * 4) as usize;
        // Publish the size even when the caller's buffer is too small, so it
        // can learn what to allocate before retrying.
        unsafe {
            if !out_w.is_null() {
                *out_w = frame.width;
            }
            if !out_h.is_null() {
                *out_h = frame.height;
            }
        }
        if need <= capacity as usize && !dst.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(frame.rgba.as_ptr(), dst, need);
            }
            ac.begin(&device, &queue, &texture);
            return 1;
        }
    }
    ac.begin(&device, &queue, &texture);
    0
}

fn with_sink<F: FnOnce(&mut Backend)>(f: F) {
    let mut backend = BACKEND.lock().unwrap();
    if let Some(b) = backend.as_mut() {
        f(b);
    }
}

fn has_backend() -> bool {
    BACKEND.lock().unwrap().is_some()
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInit(base: *mut c_void, size: u32) {
    ensure_backend(EFB_SCALE.load(Ordering::Relaxed));
    let handle = GXGetCPUFifo();
    GXInitFifoBase(handle, base, size);
    gx().initialize();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitFifoBase(_fifo: *mut c_void, base: *mut c_void, size: u32) {
    FIFO_BASE.store(base as usize, Ordering::Relaxed);
    FIFO_SIZE.store(size as usize, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitFifoPtrs(_fifo: *mut c_void, _read: *mut c_void, _write: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetCPUFifo() -> *mut c_void {
    // A real writable object for the C side's opaque GXFifoObj, never freed.
    let addr = *FIFO_HANDLE.get_or_init(|| Box::leak(Box::new([0u8; 0x100])).as_mut_ptr() as usize);
    addr as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetFifoBase(_fifo: *const c_void) -> *mut c_void {
    FIFO_BASE.load(Ordering::Relaxed) as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetFifoSize(_fifo: *const c_void) -> u32 {
    FIFO_SIZE.load(Ordering::Relaxed) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn GXFlush() {
    if !has_backend() {
        let _ = ensure_backend(EFB_SCALE.load(Ordering::Relaxed));
    }
    if has_backend() {
        let mut g = gx();
        with_sink(|b| g.flush(&mut b.sink));
    } else {
        gx().flush_fifo();
    }
}

fn draw_done() {
    let ready = has_backend() || ensure_backend(EFB_SCALE.load(Ordering::Relaxed));
    let callback = {
        let mut g = gx();
        g.draw_done_reg();
        if ready {
            with_sink(|b| {
                g.flush(&mut b.sink);
                b.sink.flush_frame();
            });
        } else {
            g.flush_fifo();
        }
        g.draw_done_cb
    };
    if let Some(callback) = callback {
        callback();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawDone() {
    draw_done();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawDone() {
    draw_done();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXWaitDrawDone() {
    GXFlush();
}

type DrawDoneCb = Option<extern "C" fn()>;
type DrawSyncCb = Option<extern "C" fn(u16)>;

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawDoneCallback(cb: DrawDoneCb) -> DrawDoneCb {
    gx().set_draw_done_callback(cb)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawSyncCallback(cb: DrawSyncCb) -> DrawSyncCb {
    gx().set_draw_sync_callback(cb)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawSync(token: u16) {
    gx().set_draw_sync(token);
    GXFlush();
    let callback = gx().draw_sync_cb;
    if let Some(callback) = callback {
        callback(token);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadDrawSync() -> u16 {
    gx().gp.pending_token
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetMisc(token: u32, val: u32) {
    if token == 2 {
        gx().state.save_context = val != 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXAbortFrame() {
    gx().abort_frame();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPixModeSync() {
    gx().pix_mode_sync();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexModeSync() {
    gx().tex_mode_sync();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetProjection(mtx: *const f32, proj_type: u32) {
    if mtx.is_null() {
        return;
    }
    let m = unsafe { std::slice::from_raw_parts(mtx, 16) };
    let arr = [
        [m[0], m[1], m[2], m[3]],
        [m[4], m[5], m[6], m[7]],
        [m[8], m[9], m[10], m[11]],
        [m[12], m[13], m[14], m[15]],
    ];
    gx().set_projection(&arr, proj_type);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetProjectionv(ptr: *const f32) {
    if ptr.is_null() {
        return;
    }
    let p = unsafe { std::slice::from_raw_parts(ptr, 7) };
    let arr: &[f32; 7] = p.try_into().unwrap();
    gx().set_projectionv(arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetProjectionv(p: *mut f32) {
    if p.is_null() {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(p, 7) };
    let arr: &mut [f32; 7] = out.try_into().unwrap();
    gx().get_projectionv(arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadPosMtxImm(mtx: *const f32, id: u32) {
    if mtx.is_null() {
        return;
    }
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let arr: &[f32; 12] = m.try_into().unwrap();
    gx().load_pos_mtx_imm(arr, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadPosMtxIndx(index: u16, id: u32) {
    let mut g = gx();
    g.w8(0x20);
    g.w16(index);
    g.w16(0xb000 | (id as u16 * 4));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadNrmMtxImm(mtx: *const f32, id: u32) {
    if mtx.is_null() {
        return;
    }
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let arr: &[f32; 12] = m.try_into().unwrap();
    gx().load_nrm_mtx_imm(arr, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadNrmMtxIndx3x3(index: u16, id: u32) {
    gx().load_nrm_mtx_indx(index, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTexMtxIndx(index: u16, id: u32) {
    gx().load_tex_mtx_indx(index, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTexMtxImm(mtx: *const f32, id: u32, ty: u32) {
    if mtx.is_null() {
        return;
    }
    let len = if id < 64 && ty == super::gx::MTX2X4 { 8 } else { 12 };
    let mut values = [0.; 12];
    values[..len].copy_from_slice(unsafe { std::slice::from_raw_parts(mtx, len) });
    gx().load_tex_mtx_imm(&values, id, ty);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCurrentMtx(id: u32) {
    gx().set_current_mtx(id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetViewport(left: f32, top: f32, wd: f32, ht: f32, nearz: f32, farz: f32) {
    gx().set_viewport(left, top, wd, ht, nearz, farz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetViewportJitter(left: f32, top: f32, wd: f32, ht: f32, nearz: f32, farz: f32, field: u32) {
    gx().set_viewport_jitter(left, top, wd, ht, nearz, farz, field);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetViewportv(vp: *mut f32) {
    if vp.is_null() {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(vp, 6) };
    let arr: &mut [f32; 6] = out.try_into().unwrap();
    gx().get_viewportv(arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXProject(
    x: f32,
    y: f32,
    z: f32,
    mtx: *const f32,
    pm: *const f32,
    vp: *const f32,
    sx: *mut f32,
    sy: *mut f32,
    sz: *mut f32,
) {
    if mtx.is_null() || pm.is_null() || vp.is_null() || sx.is_null() || sy.is_null() || sz.is_null() {
        return;
    }
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let marr: &[f32; 12] = m.try_into().unwrap();
    let p = unsafe { std::slice::from_raw_parts(pm, 7) };
    let parr: &[f32; 7] = p.try_into().unwrap();
    let v = unsafe { std::slice::from_raw_parts(vp, 6) };
    let varr: &[f32; 6] = v.try_into().unwrap();
    let (ox, oy, oz) = gx().project(x, y, z, marr, parr, varr);
    unsafe {
        *sx = ox;
        *sy = oy;
        *sz = oz;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetScissor(left: u32, top: u32, wd: u32, ht: u32) {
    gx().set_scissor(left, top, wd, ht);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetScissor(left: *mut u32, top: *mut u32, wd: *mut u32, ht: *mut u32) {
    let (l, t, w, h) = gx().get_scissor();
    unsafe {
        if !left.is_null() {
            *left = l;
        }
        if !top.is_null() {
            *top = t;
        }
        if !wd.is_null() {
            *wd = w;
        }
        if !ht.is_null() {
            *ht = h;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetViewportRender(left: f32, top: f32, wd: f32, ht: f32, nearz: f32, farz: f32) {
    gx().set_viewport(left, top, wd, ht, nearz, farz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetScissorRender(left: u32, top: u32, wd: u32, ht: u32) {
    gx().set_scissor(left, top, wd, ht);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCullMode(mode: u32) {
    gx().set_cull_mode(mode);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetClipMode(mode: u32) {
    gx().set_clip_mode(mode);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCoPlanar(enable: u8) {
    gx().set_co_planar(enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetNumChans(n: u8) {
    gx().set_num_chans(n);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetNumTexGens(n: u8) {
    gx().set_num_tex_gens(n);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetNumTevStages(n: u8) {
    gx().set_num_tev_stages(n);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetNumIndStages(n: u8) {
    gx().set_num_ind_stages(n);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetChanCtrl(
    chan: u32,
    enable: u8,
    amb_src: u32,
    mat_src: u32,
    light_mask: u32,
    diff_fn: u32,
    attn_fn: u32,
) {
    gx().set_chan_ctrl(chan, enable != 0, amb_src, mat_src, light_mask, diff_fn, attn_fn);
}

fn color4(c: u32) -> [u8; 4] {
    c.to_le_bytes()
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetChanAmbColor(chan: u32, color: u32) {
    gx().set_chan_amb_color(chan, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetChanMatColor(chan: u32, color: u32) {
    gx().set_chan_mat_color(chan, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightAttn(light: *mut LightObj, a0: f32, a1: f32, a2: f32, k0: f32, k1: f32, k2: f32) {
    if light.is_null() {
        return;
    }
    gx().init_light_attn(unsafe { &mut *light }, a0, a1, a2, k0, k1, k2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightAttnA(light: *mut LightObj, a0: f32, a1: f32, a2: f32) {
    if light.is_null() {
        return;
    }
    gx().init_light_attn_a(unsafe { &mut *light }, a0, a1, a2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightAttnK(light: *mut LightObj, k0: f32, k1: f32, k2: f32) {
    if light.is_null() {
        return;
    }
    gx().init_light_attn_k(unsafe { &mut *light }, k0, k1, k2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightSpot(light: *mut LightObj, cutoff: f32, spot_fn: u32) {
    if light.is_null() {
        return;
    }
    gx().init_light_spot(unsafe { &mut *light }, cutoff, spot_fn);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightDistAttn(light: *mut LightObj, ref_distance: f32, ref_brightness: f32, dist_fn: u32) {
    if light.is_null() {
        return;
    }
    gx().init_light_dist_attn(unsafe { &mut *light }, ref_distance, ref_brightness, dist_fn);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightPos(light: *mut LightObj, x: f32, y: f32, z: f32) {
    if light.is_null() {
        return;
    }
    gx().init_light_pos(unsafe { &mut *light }, x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightDir(light: *mut LightObj, nx: f32, ny: f32, nz: f32) {
    if light.is_null() {
        return;
    }
    gx().init_light_dir(unsafe { &mut *light }, nx, ny, nz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightColor(light: *mut LightObj, color: u32) {
    if light.is_null() {
        return;
    }
    gx().init_light_color(unsafe { &mut *light }, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitSpecularDir(light: *mut LightObj, nx: f32, ny: f32, nz: f32) {
    if light.is_null() {
        return;
    }
    gx().init_specular_dir(unsafe { &mut *light }, nx, ny, nz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitSpecularDirHA(light: *mut LightObj, nx: f32, ny: f32, nz: f32, hx: f32, hy: f32, hz: f32) {
    if light.is_null() {
        return;
    }
    gx().init_specular_dir_ha(unsafe { &mut *light }, nx, ny, nz, hx, hy, hz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadLightObjImm(light: *const LightObj, id: u32) {
    gx().load_light_obj_imm(unsafe { &*light }, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadLightObjIndx(_light: *const LightObj, _id: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetBlendMode(mode: u32, src: u32, dst: u32, op: u32) {
    gx().set_blend_mode(mode, src, dst, op);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetColorUpdate(enable: u8) {
    gx().set_color_update(enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetAlphaUpdate(enable: u8) {
    gx().set_alpha_update(enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDither(enable: u8) {
    gx().set_dither(enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetZMode(compare_enable: u8, func: u32, update_enable: u8) {
    gx().set_z_mode(compare_enable != 0, func, update_enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetZCompLoc(before_tex: u8) {
    gx().set_z_comp_loc(before_tex != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetPixelFmt(pix_fmt: u32, z_fmt: u32) {
    gx().set_pixel_fmt(pix_fmt, z_fmt);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDstAlpha(enable: u8, value: u8) {
    gx().set_dst_alpha(enable != 0, value);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetFieldMask(odd_mask: u8, even_mask: u8) {
    gx().set_field_mask(odd_mask != 0, even_mask != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetFieldMode(field_mode: u8, half_aspect: u8) {
    gx().set_field_mode(field_mode != 0, half_aspect != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetAlphaCompare(comp0: u32, ref0: u8, op: u32, comp1: u32, ref1: u8) {
    gx().set_alpha_compare(comp0, ref0, op, comp1, ref1);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetFog(ty: u32, startz: f32, endz: f32, nearz: f32, farz: f32, color: u32) {
    gx().set_fog(ty, startz, endz, nearz, farz, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetFogColor(color: u32) {
    gx().set_fog_color(color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetFogRangeAdj(enable: u8, center: u16, table: *const u16) {
    let mut arr = [0u16; 10];
    if !table.is_null() {
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = unsafe { std::ptr::read_unaligned(table.add(i)) };
        }
    }
    gx().set_fog_range_adj(enable != 0, center, &arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevOrder(stage: u32, coord: u32, map: u32, chan: u32) {
    gx().set_tev_order(stage, coord, map, chan);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevColorIn(stage: u32, a: u32, b: u32, c: u32, d: u32) {
    gx().set_tev_color_in(stage, a, b, c, d);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevAlphaIn(stage: u32, a: u32, b: u32, c: u32, d: u32) {
    gx().set_tev_alpha_in(stage, a, b, c, d);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevColorOp(stage: u32, op: u32, bias: u32, scale: u32, clamp: u8, out: u32) {
    gx().set_tev_color_op(stage, op, bias, scale, clamp != 0, out);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevAlphaOp(stage: u32, op: u32, bias: u32, scale: u32, clamp: u8, out: u32) {
    gx().set_tev_alpha_op(stage, op, bias, scale, clamp != 0, out);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevOp(stage: u32, mode: u32) {
    gx().set_tev_op(stage, mode);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevColor(id: u32, color: u32) {
    let c = color4(color);
    gx().set_tev_color(id, [c[0] as u16, c[1] as u16, c[2] as u16, c[3] as u16]);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevColorS10(id: u32, color: GXColorS10) {
    gx().set_tev_color_s10(id, [color.r, color.g, color.b, color.a]);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevKColor(id: u32, color: u32) {
    gx().set_tev_k_color(id, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevKColorSel(stage: u32, sel: u32) {
    gx().set_tev_k_color_sel(stage, sel);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevKAlphaSel(stage: u32, sel: u32) {
    gx().set_tev_k_alpha_sel(stage, sel);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevSwapMode(stage: u32, ras_sel: u32, tex_sel: u32) {
    gx().set_tev_swap_mode(stage, ras_sel, tex_sel);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevSwapModeTable(id: u32, red: u32, green: u32, blue: u32, alpha: u32) {
    gx().set_tev_swap_mode_table(id, red, green, blue, alpha);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetZTexture(_op: u32, _fmt: u32, _bias: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetIndTexOrder(ind_stage: u32, coord: u32, map: u32) {
    gx().set_ind_tex_order(ind_stage, coord, map);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetIndTexCoordScale(stage: u32, scale_s: u32, scale_t: u32) {
    gx().set_ind_tex_coord_scale(stage, scale_s, scale_t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetIndTexMtx(id: u32, offset: *const f32, scale_exp: i8) {
    let m = unsafe { std::slice::from_raw_parts(offset, 6) };
    let arr: &[f32; 6] = m.try_into().unwrap();
    gx().set_ind_tex_mtx(id, arr, scale_exp as i32);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevIndirect(
    tev_stage: u32,
    ind_stage: u32,
    fmt: u32,
    bias_sel: u32,
    matrix_sel: u32,
    wrap_s: u32,
    wrap_t: u32,
    add_prev: u8,
    ind_lod: u8,
    alpha_sel: u32,
) {
    gx().set_tev_indirect(
        tev_stage,
        ind_stage,
        fmt,
        bias_sel,
        alpha_sel,
        matrix_sel,
        wrap_s,
        wrap_t,
        ind_lod != 0,
        add_prev != 0,
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTevDirect(stage: u32) {
    gx().set_tev_direct(stage);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordGen(dst: u32, func: u32, src: u32, mtx: u32) {
    gx().set_tex_coord_gen(dst, func, src, mtx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordGen2(dst: u32, func: u32, src: u32, mtx: u32, normalize: u8, post_mtx: u32) {
    gx().set_tex_coord_gen2(dst, func, src, mtx, normalize != 0, post_mtx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObj(
    obj: *mut TexObj,
    data: *const c_void,
    width: u16,
    height: u16,
    format: u32,
    wrap_s: u32,
    wrap_t: u32,
    mipmap: u8,
) {
    if obj.is_null() {
        return;
    }
    let texture = gx().texobj_common(data as usize, width, height, format, wrap_s, wrap_t, mipmap != 0, None);
    unsafe { obj.write(texture) };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjCI(
    obj: *mut TexObj,
    data: *const c_void,
    width: u16,
    height: u16,
    format: u32,
    wrap_s: u32,
    wrap_t: u32,
    mipmap: u8,
    tlut: u32,
) {
    if obj.is_null() {
        return;
    }
    let texture = gx().texobj_common(data as usize, width, height, format, wrap_s, wrap_t, mipmap != 0, Some(tlut));
    unsafe { obj.write(texture) };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjLOD(
    obj: *mut TexObj,
    min_filt: u32,
    mag_filt: u32,
    min_lod: f32,
    max_lod: f32,
    lod_bias: f32,
    bias_clamp: u8,
    edge_lod: u8,
    max_aniso: u32,
) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_lod(
        unsafe { &mut *obj },
        min_filt,
        mag_filt,
        min_lod,
        max_lod,
        lod_bias,
        bias_clamp != 0,
        edge_lod != 0,
        max_aniso,
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjData(obj: *mut TexObj, data: *const c_void) {
    if obj.is_null() {
        return;
    }
    let obj = unsafe { &mut *obj };
    obj.data = data as usize;
    obj.object.version = obj.object.version.wrapping_add(1);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjWrapMode(obj: *mut TexObj, wrap_s: u32, wrap_t: u32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_wrap_mode(unsafe { &mut *obj }, wrap_s, wrap_t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjTlut(obj: *mut TexObj, tlut: u32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_tlut(unsafe { &mut *obj }, tlut);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjFilter(obj: *mut TexObj, min_filt: u32, mag_filt: u32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_filter(unsafe { &mut *obj }, min_filt, mag_filt);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMaxLOD(obj: *mut TexObj, max_lod: f32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_max_lod(unsafe { &mut *obj }, max_lod);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMinLOD(obj: *mut TexObj, min_lod: f32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_min_lod(unsafe { &mut *obj }, min_lod);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjLODBias(obj: *mut TexObj, lod_bias: f32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_lod_bias(unsafe { &mut *obj }, lod_bias);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjBiasClamp(obj: *mut TexObj, bias_clamp: u8) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_bias_clamp(unsafe { &mut *obj }, bias_clamp != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjEdgeLod(obj: *mut TexObj, edge_lod: u8) {
    if obj.is_null() {
        return;
    }
    GXInitTexObjEdgeLOD(obj, edge_lod);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjEdgeLOD(obj: *mut TexObj, edge_lod: u8) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_edge_lod(unsafe { &mut *obj }, edge_lod != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMaxAniso(obj: *mut TexObj, max_aniso: u32) {
    if obj.is_null() {
        return;
    }
    gx().init_tex_obj_max_aniso(unsafe { &mut *obj }, max_aniso);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTexObj(obj: *const TexObj, map: u32) {
    gx().load_tex_obj(unsafe { &*obj }, map);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyTexObj(obj: *mut TexObj) {
    if obj.is_null() {
        return;
    }
    gx().destroy_tex_obj(unsafe { &mut *obj });
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjWidth(obj: *const TexObj) -> u16 {
    gx().get_tex_obj_width(unsafe { &*obj })
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjHeight(obj: *const TexObj) -> u16 {
    gx().get_tex_obj_height(unsafe { &*obj })
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjWrapS(obj: *const TexObj) -> u32 {
    gx().get_tex_obj_wrap_s(unsafe { &*obj })
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjWrapT(obj: *const TexObj) -> u32 {
    gx().get_tex_obj_wrap_t(unsafe { &*obj })
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjTlut(obj: *const TexObj) -> u32 {
    gx().get_tex_obj_tlut(unsafe { &*obj })
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjUserData(obj: *const TexObj) -> *mut c_void {
    unsafe { (*obj).user_data as *mut c_void }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjUserData(obj: *mut TexObj, data: *mut c_void) {
    if obj.is_null() {
        return;
    }
    unsafe { (*obj).user_data = data as usize };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexObjUserData(obj: *mut TexObj, data: *mut c_void) {
    if obj.is_null() {
        return;
    }
    GXInitTexObjUserData(obj, data);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjData(obj: *const TexObj) -> *mut c_void {
    unsafe { (*obj).data as *mut c_void }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjFmt(obj: *const TexObj) -> u32 {
    unsafe { (*obj).format }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexObjMipMap(obj: *const TexObj) -> u8 {
    unsafe { ((*obj).flags & 1) as u8 }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexBufferSize(width: u16, height: u16, fmt: u32, mips: u8, max_lod: u8) -> u32 {
    Gx::get_tex_buffer_size(width, height, fmt, mips != 0, max_lod)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTlutObj(obj: *mut TlutObj, data: *const c_void, format: u32, entries: u16) {
    if obj.is_null() {
        return;
    }
    let palette = gx().tlut_obj(data as usize, format, entries);
    unsafe { obj.write(palette) };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTlutObjData(obj: *mut TlutObj, data: *const c_void) {
    if obj.is_null() {
        return;
    }
    let obj = unsafe { &mut *obj };
    obj.data = data as usize;
    obj.object.version = obj.object.version.wrapping_add(1);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTlut(obj: *const TlutObj, idx: u32) {
    gx().load_tlut(unsafe { &*obj }, idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyTlutObj(obj: *mut TlutObj) {
    if obj.is_null() {
        return;
    }
    gx().destroy_tlut_obj(unsafe { &mut *obj });
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInvalidateTexAll() {
    if has_backend() {
        let mut g = gx();
        with_sink(|b| g.invalidate_tex_all(&mut b.sink));
    } else {
        gx().invalidate_all_textures_only();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInvalidateTexRegion(_region: *const c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexCacheRegion(_region: *mut c_void, _is_32b_mipmap: u8, _tmem_even: u32, _size_even: u32, _tmem_odd: u32, _size_odd: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTlutRegion(_region: *mut c_void, _base: u32, _size: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordScaleManually(coord: u32, enable: u8, ss: u16, ts: u16) {
    gx().set_tex_coord_scale_manually(coord, enable != 0, ss, ts);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordCylWrap(coord: u32, s: u8, t: u8) {
    gx().set_tex_coord_flags(coord, 17, s != 0, t != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordBias(coord: u32, s: u8, t: u8) {
    gx().set_tex_coord_flags(coord, 16, s != 0, t != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCopySrc(left: u16, top: u16, wd: u16, ht: u16) {
    gx().set_tex_copy_src(left, top, wd, ht);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCopyDst(wd: u16, ht: u16, fmt: u32, mipmap: u8) {
    gx().set_tex_copy_dst(wd, ht, fmt, mipmap != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCopyClamp(clamp: u32) {
    gx().set_copy_clamp(clamp);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCopyFilter(aa: u8, pattern: *const u8, vf: u8, filter: *const u8) {
    gx().set_copy_filter(aa, pattern, vf, filter);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCopyTex(dest: *mut c_void, clear: u8) {
    gx().copy_tex_host(dest as usize, clear != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCopyDisp(_dest: *mut c_void, _clear: u8) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyCopyTex(dest: *mut c_void) {
    if !dest.is_null() {
        gx().destroy_copy_tex(dest as usize);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDispCopyGamma(_gamma: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXCreateFrameBuffer(width: u32, height: u32) {
    gx().create_frame_buffer(width, height);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXRestoreFrameBuffer() {
    gx().restore_frame_buffer();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVtxDesc(attr: u32, ty: u32) {
    gx().set_vtx_desc(attr, ty);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVtxDescv(list: *const GXVtxDescList) {
    if list.is_null() {
        return;
    }
    let mut p = list;
    // VA_NULL terminates the list; the cap keeps a malformed one from
    // walking off the caller's buffer forever.
    for _ in 0..64 {
        let item = unsafe { &*p };
        if item.attr == crate::gx::VA_NULL {
            return;
        }
        gx().set_vtx_desc(item.attr, item.ty);
        p = unsafe { p.add(1) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXClearVtxDesc() {
    gx().clear_vtx_desc();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetVtxDesc(attr: u32, ty: *mut u32) {
    if ty.is_null() {
        return;
    }
    unsafe { *ty = gx().get_vtx_desc(attr) };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetVtxDescv(list: *mut GXVtxDescList) {
    if list.is_null() {
        return;
    }
    let mut p = list;
    for attr in [0u32, 1, 2, 3, 4, 5, 6, 7, 8, crate::gx::VA_POS, crate::gx::VA_NRM, crate::gx::VA_CLR0, crate::gx::VA_CLR1, 13, 14, 15, 16, 17, 18, 19, 20, crate::gx::VA_NBT] {
        unsafe {
            (*p).attr = attr;
            (*p).ty = gx().get_vtx_desc(attr);
            p = p.add(1);
        }
    }
    unsafe { (*p).attr = crate::gx::VA_NULL };
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetVtxAttrFmt(fmt: u32, attr: u32, cnt: *mut u32, ty: *mut u32, shift: *mut u8) {
    if cnt.is_null() || ty.is_null() || shift.is_null() {
        return;
    }
    let (c, t, s) = gx().get_vtx_attr_fmt(fmt, attr);
    unsafe {
        *cnt = c;
        *ty = t;
        *shift = s;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVtxAttrFmt(fmt: u32, attr: u32, cnt: u32, ty: u32, frac: u8) {
    gx().set_vtx_attr_fmt(fmt, attr, cnt, ty, frac);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVtxAttrFmtv(fmt: u32, list: *const GXVtxAttrFmtList) {
    if list.is_null() {
        return;
    }
    let mut p = list;
    for _ in 0..64 {
        let item = unsafe { &*p };
        if item.attr == crate::gx::VA_NULL {
            return;
        }
        gx().set_vtx_attr_fmt(fmt, item.attr, item.cnt, item.ty, item.frac);
        p = unsafe { p.add(1) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetArray(attr: u32, data: *const c_void, stride: u32) {
    // The SDK form carries no array length; the renderer walks at most 256
    // entries, so that is the extent an external array can be bound to.
    let size = (stride as usize).saturating_mul(256).min(u32::MAX as usize) as u32;
    gx().set_array_host(attr, data as usize, size, stride, false);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetArrayEx(attr: u32, data: *const c_void, size: u32, stride: u8, little_endian: u8) {
    gx().set_array_host(attr, data as usize, size, stride as u32, little_endian != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetLineWidth(width: u8, offs: u32) {
    gx().set_line_width(width, offs);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetPointSize(point_size: u8, offs: u32) {
    gx().set_point_size(point_size, offs);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXEnableTexOffsets(coord: u32, line_enable: u8, point_enable: u8) {
    gx().enable_tex_offsets(coord, line_enable != 0, point_enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXBegin(primitive: u32, fmt: u32, nverts: u16) {
    gx().begin(primitive, fmt, nverts);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXEnd() {
    gx().end();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXBeginDisplayList(list: *mut c_void, size: u32) {
    gx().begin_display_list_to(list as usize, size as usize);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXEndDisplayList() -> u32 {
    gx().end_display_list().len() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCallDisplayList(list: *const c_void, size: u32) {
    if !list.is_null() && size != 0 {
        let mut g = gx();
        g.flush_tex_scales();
        g.feed_bytes(unsafe { std::slice::from_raw_parts(list.cast(), size as usize) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition3f32(x: f32, y: f32, z: f32) {
    gx().position_3f32(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition2f32(x: f32, y: f32) {
    gx().position_2f32(x, y);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition3s16(x: i16, y: i16, z: i16) {
    gx().position_3s16(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition2s16(x: i16, y: i16) {
    gx().position_2s16(x, y);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition3u16(x: u16, y: u16, z: u16) {
    gx().position_3u16(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition2u16(x: u16, y: u16) {
    gx().position_2u16(x, y);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition3s8(x: i8, y: i8, z: i8) {
    gx().position_3s8(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition2s8(x: i8, y: i8) {
    gx().position_2s8(x, y);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition3u8(x: u8, y: u8, z: u8) {
    gx().position_3u8(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition2u8(x: u8, y: u8) {
    gx().position_2u8(x, y);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition1x16(idx: u16) {
    gx().position_1x16(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPosition1x8(idx: u8) {
    gx().position_1x8(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXNormal3f32(x: f32, y: f32, z: f32) {
    gx().normal_3f32(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXNormal3s16(x: i16, y: i16, z: i16) {
    gx().normal_3s16(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXNormal3s8(x: i8, y: i8, z: i8) {
    gx().normal_3s8(x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXNormal1x16(idx: u16) {
    gx().normal_1x16(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXNormal1x8(idx: u8) {
    gx().normal_1x8(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor4f32(r: f32, g: f32, b: f32, a: f32) {
    gx().color_4f32(r, g, b, a);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor4u8(r: u8, g: u8, b: u8, a: u8) {
    gx().color_4u8(r, g, b, a);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor3u8(r: u8, g: u8, b: u8) {
    gx().color_3u8(r, g, b);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor1u32(clr: u32) {
    gx().color_1u32(clr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor1u16(clr: u16) {
    gx().color_1u16(clr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord1f32(s: f32) {
    gx().tex_coord_1f32(s);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord2f32(s: f32, t: f32) {
    gx().tex_coord_2f32(s, t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord1s16(s: i16) {
    gx().tex_coord_1s16(s);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord2s16(s: i16, t: i16) {
    gx().tex_coord_2s16(s, t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord2u16(s: u16, t: u16) {
    gx().tex_coord_2u16(s, t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord2u8(s: u8, t: u8) {
    gx().tex_coord_2u8(s, t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord1x16(idx: u16) {
    gx().tex_coord_1x16(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord1x8(idx: u8) {
    gx().tex_coord_1x8(idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPeekZ(x: u16, y: u16, z: *mut u32) {
    let mut value = 0u32;
    with_sink(|b| {
        value = b.sink.peek_efb_depth_snapshot(x as u32, y as u32);
        b.sink.request_efb_depth_snapshot();
    });
    unsafe {
        if !z.is_null() {
            *z = value;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInvalidateVtxCache() {
    gx().invalidate_vtx_cache();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXResetWriteGatherPipe() {
    gx().reset_write_gather_pipe();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXClearGPMetric() {
    gx().clear_gp_metric();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetGPMetric(_perf0: u32, _perf1: u32) {
    gx().set_gp_metric(0, 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadGPMetric(cnt0: *mut u32, cnt1: *mut u32) {
    zero_out(cnt0);
    zero_out(cnt1);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadGP0Metric() -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadGP1Metric() -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn GXClearMemMetric() {
    gx().clear_mem_metric();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadMemMetric(
    cp_req: *mut u32,
    tc_req: *mut u32,
    cpu_rd_req: *mut u32,
    cpu_wr_req: *mut u32,
    dsp_req: *mut u32,
    io_req: *mut u32,
    vi_req: *mut u32,
    pe_req: *mut u32,
    rf_req: *mut u32,
    fi_req: *mut u32,
) {
    for p in [cp_req, tc_req, cpu_rd_req, cpu_wr_req, dsp_req, io_req, vi_req, pe_req, rf_req, fi_req] {
        zero_out(p);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXClearPixMetric() {
    gx().clear_pix_metric();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadPixMetric(
    top_in: *mut u32,
    top_out: *mut u32,
    bot_in: *mut u32,
    bot_out: *mut u32,
    clr_in: *mut u32,
    copy_clks: *mut u32,
) {
    for p in [top_in, top_out, bot_in, bot_out, clr_in, copy_clks] {
        zero_out(p);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXClearVCacheMetric() {
    gx().clear_vcache_metric();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVCacheMetric(_attr: u32) {
    gx().set_vcache_metric(0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadVCacheMetric(check: *mut u32, miss: *mut u32, stall: *mut u32) {
    zero_out(check);
    zero_out(miss);
    zero_out(stall);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitXfRasMetric() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadXfRasMetric(a: *mut u32, b: *mut u32, c: *mut u32, d: *mut u32) {
    for p in [a, b, c, d] {
        zero_out(p);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadClksPerVtx() -> u32 {
    0
}

fn zero_out(p: *mut u32) {
    unsafe {
        if !p.is_null() {
            *p = 0;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPushDebugGroup(label: *const std::ffi::c_char) {
    if label.is_null() {
        return;
    }
    let label = unsafe { std::ffi::CStr::from_ptr(label) };
    gx().push_debug_group(&label.to_string_lossy());
}

#[unsafe(no_mangle)]
pub extern "C" fn GXPopDebugGroup() {
    gx().pop_debug_group();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVerifyLevel(_level: u32) {
    gx().set_verify_level(0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVerifyCallback(_cb: *mut c_void) {
    gx().set_verify_callback(None);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetCurrentGXThread() -> *mut c_void {
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCurrentGXThread() -> *mut c_void {
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetNumXfbLines(efb_height: u16, y_scale: f32) -> u16 {
    gx().get_num_xfb_lines(efb_height, y_scale)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetYScaleFactor(efb_height: u16, xfb_height: u16) -> f32 {
    gx().get_y_scale_factor(efb_height, xfb_height)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawSphere(_num_major: u8, _num_minor: u8) {
    gx().draw_sphere(0, 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawCylinder(_num_segments: u8) {
    gx().draw_cylinder(0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawSphere1(_depth: u8) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawCube() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawCubeFace() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawDodeca() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawIcosahedron() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawOctahedron() {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawTorus(_rc: f32, _numc: u8, _numt: u8) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXGenNormalTable(depth: u8, table: *mut f32) -> u32 {
    super::gen_normal_table(depth, table)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCompressZ16(z24: u32, _zfmt: u32) -> u32 {
    z24 >> 8
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDecompressZ16(z16: u32, _zfmt: u32) -> u32 {
    z16 << 8
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexCoordScaleManuallyAll(enable: u8) {
    gx().set_tex_coord_scale_manually_all(enable != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn AuroraGXSync() {
    draw_done();
}

#[unsafe(no_mangle)]
pub extern "C" fn AuroraSetViewportPolicy(policy: u32) {
    VIEWPORT_FIT.store(policy == 0, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDispCopySrc(_left: u16, _top: u16, _wd: u16, _ht: u16) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXSaveCPUFifo(_fifo: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXRestoreCPUFifo(_fifo: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetGPStatus(overhi: *mut u8, underlow: *mut u8, read_idle: *mut u8, cmd_idle: *mut u8, brkpt: *mut u8) {
    for out in [overhi, underlow, read_idle, cmd_idle, brkpt] {
        if !out.is_null() {
            unsafe { *out = 1 };
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetGPStatus(_status: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXCmd1u8(x: u8) {
    gx().feed_bytes(&[x]);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCmd1u16(x: u16) {
    gx().feed_bytes(&x.to_be_bytes());
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCmd1u32(x: u32) {
    gx().feed_bytes(&x.to_be_bytes());
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCmd1u64(x: u64) {
    gx().feed_bytes(&x.to_be_bytes());
}

#[unsafe(no_mangle)]
pub extern "C" fn GXColor1x8(index: u8) {
    gx().feed_bytes(&[index]);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXTexCoord2s8(s: i8, t: i8) {
    gx().tex_coord_2s8(s, t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDispCopyDst(_wd: u16, _ht: u16) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDispCopyYScale(_vscale: f32) -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetCopyClear(color: u32, clear_z: u32) {
    gx().set_copy_clear(color4(color), clear_z);
}

#[unsafe(no_mangle)]
pub extern "C" fn AuroraGetRenderSize(width: *mut u32, height: *mut u32) {
    let (mut w, h) = *LOGICAL_SIZE.lock().unwrap();
    let (screen_w, screen_h) = *OUTPUT_SIZE.lock().unwrap();
    if !recko_gx_viewport_fit() && screen_w > 0 && screen_h > 0 {
        w = (h as f64 * screen_w as f64 / screen_h as f64).round().max(1.0) as u32;
    }
    unsafe {
        if !width.is_null() {
            *width = w;
        }
        if !height.is_null() {
            *height = h;
        }
    }
}
