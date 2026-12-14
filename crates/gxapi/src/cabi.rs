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
    sink: CountingSink,
}

struct CountingSink {
    inner: InlineSink,
    draws: usize,
    verts: usize,
}

impl RenderSink for CountingSink {
    fn exec(&mut self, action: recko::host::GxAction) {
        if let recko::host::GxAction::Draw(draw) = &action {
            self.draws += 1;
            for seg in &draw.segments {
                self.verts += seg.vertex_count as usize;
            }
        }
        self.inner.exec(action);
    }

    fn vertex_scratch(&mut self) -> &mut Vec<recko::host::DrawVertex> {
        self.inner.vertex_scratch()
    }

    fn peek_efb_depth(&mut self, x: u32, y: u32) -> u32 {
        self.inner.peek_efb_depth(x, y)
    }

    fn capture_efb_depth(&mut self) -> Option<Vec<u32>> {
        self.inner.capture_efb_depth()
    }

    fn flush_efb_copies(&mut self, ram: &mut recko::mmio::RamViewMut<'_>) {
        self.inner.flush_efb_copies(ram);
    }

    fn reset_efb(&mut self) {
        self.inner.reset_efb();
    }

    fn take_draw_data(&mut self) -> Box<recko::host::DrawData> {
        self.inner.take_draw_data()
    }

    fn has_pending_efb_texture(
        &self,
        addr: u32,
        width: u32,
        height: u32,
        fmt: recko::flipper::gx::draw::TextureFormat,
    ) -> bool {
        self.inner.has_pending_efb_texture(addr, width, height, fmt)
    }

    fn request_efb_depth_snapshot(&mut self) {
        self.inner.request_efb_depth_snapshot();
    }

    fn peek_efb_depth_snapshot(&mut self, x: u32, y: u32) -> u32 {
        self.inner.peek_efb_depth_snapshot(x, y)
    }

    fn flush_frame(&mut self) {
        self.inner.flush_frame();
    }
}

static GX: OnceLock<Mutex<Gx>> = OnceLock::new();
static BACKEND: Mutex<Option<Backend>> = Mutex::new(None);
static MEM1_BASE: AtomicUsize = AtomicUsize::new(0);
static FIFO_SIZE: AtomicUsize = AtomicUsize::new(0);
static SHARED_REQUIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static VIEWPORT_FIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn gx() -> std::sync::MutexGuard<'static, Gx> {
    GX.get_or_init(|| Mutex::new(Gx::new())).lock().unwrap()
}

fn phys(ptr: *const c_void) -> u32 {
    (ptr as usize).wrapping_sub(MEM1_BASE.load(Ordering::Relaxed)) as u32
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

pub fn recko_gx_require_external_device() {
    SHARED_REQUIRED.store(true, Ordering::Relaxed);
}

pub fn recko_gx_has_external_device() -> bool {
    EXTERNAL_DEVICE.lock().unwrap().is_some()
}

pub fn recko_gx_viewport_fit() -> bool {
    VIEWPORT_FIT.load(Ordering::Relaxed)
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
        let backend_matches = {
            let backend = BACKEND.lock().unwrap();
            match backend.as_ref() {
                Some(existing) => existing.device == device && existing.queue == queue,
                None => false,
            }
        };
        if backend_matches {
            return;
        }
        if !has_backend() {
            let _ = ensure_backend(1);
            return;
        }
    }
    {
        let mut backend = BACKEND.lock().unwrap();
        if let Some(existing) = backend.as_ref()
            && existing.device == device
            && existing.queue == queue
        {
            return;
        }
        *backend = None;
    }
    gx().reset_for_new_backend();
    let _ = ensure_backend(1);
}

/// The renderer's EFB color texture, for hosts sharing the device via
/// [`recko_gx_set_external_device`]. Dimensions are the scaled EFB size.
pub fn recko_gx_efb_texture() -> Option<(wgpu::Texture, u32, u32)> {
    if !has_backend() {
        let _ = ensure_backend(1);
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
    let (base, size) = match MEM1_PROVIDER.get() {
        Some(provider) => {
            let info = provider();
            (info.base, info.size)
        }
        None => (0, 0),
    };
    if base != 0 && MEM1_BASE.load(Ordering::Relaxed) != base {
        MEM1_BASE.store(base, Ordering::Relaxed);
        gx().alias_mem1(base as *mut u8, size);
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
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (renderer, sink) = InlineSink::new_with_scale(device.clone(), queue.clone(), format, efb_scale.max(1).min(4));
    renderer.lock().unwrap().set_efb_writeback_enabled(false);
    let mut backend = BACKEND.lock().unwrap();
    if backend.is_some() {
        return true;
    }
    *backend = Some(Backend {
        device,
        queue,
        renderer,
        sink: CountingSink {
            inner: sink,
            draws: 0,
            verts: 0,
        },
    });
    eprintln!("recko-gx: backend ready (mem1 base={base:#x} size={size})");
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn recko_gx_readback_rgba8(dst: *mut u8, capacity: u32, out_w: *mut u32, out_h: *mut u32) -> i32 {
    if !ensure_backend(1) {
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
    static PRESENT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static PRESENT_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static ASYNC_CAPTURE: std::sync::Mutex<backend_wgpu::capture::AsyncCapture> =
        std::sync::Mutex::new(backend_wgpu::capture::AsyncCapture::new());
    let mut ac = ASYNC_CAPTURE.lock().unwrap();
    if let Some(frame) = ac.poll_ready(&device) {
        let need = (frame.width * frame.height * 4) as usize;
        if need <= capacity as usize {
            unsafe {
                if !out_w.is_null() {
                    *out_w = frame.width;
                }
                if !out_h.is_null() {
                    *out_h = frame.height;
                }
                std::ptr::copy_nonoverlapping(frame.rgba.as_ptr(), dst, need);
            }
            ac.begin(&device, &queue, &texture);
            let n = PRESENT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n > 0 && n % 300 == 0 {
                let elapsed = PRESENT_T0.get().map(|t| t.elapsed()).unwrap_or_default();
                eprintln!(
                    "recko-gx: presents={n} fps={:.1}",
                    n as f64 / elapsed.as_secs_f64().max(0.001)
                );
            }
            return 1;
        }
    }
    let _ = PRESENT_T0.set(std::time::Instant::now());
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
pub extern "C" fn GXInit(_base: *mut c_void, size: u32) -> *mut c_void {
    ensure_backend(1);
    FIFO_SIZE.store(size as usize, Ordering::Relaxed);
    static mut DUMMY: u8 = 0;
    std::ptr::addr_of_mut!(DUMMY) as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitFifoBase(_fifo: *mut c_void, _base: *mut c_void, size: u32) {
    FIFO_SIZE.store(size as usize, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitFifoPtrs(_fifo: *mut c_void, _read: *mut c_void, _write: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetCPUFifo() -> *mut c_void {
    GXInit(std::ptr::null_mut(), 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetFifoBase(_fifo: *const c_void) -> *mut c_void {
    MEM1_BASE.load(Ordering::Relaxed) as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetFifoSize(_fifo: *const c_void) -> u32 {
    FIFO_SIZE.load(Ordering::Relaxed) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn GXFlush() {
    if !has_backend() {
        let _ = ensure_backend(1);
    }
    if has_backend() {
        let mut g = gx();
        with_sink(|b| g.flush(&mut b.sink));
    } else {
        gx().flush_fifo();
    }
}

fn draw_done() {
    if !has_backend() {
        let _ = ensure_backend(1);
    }
    if has_backend() {
        let mut g = gx();
        with_sink(|b| g.draw_done(&mut b.sink));
        with_sink(|b| b.sink.flush_frame());
    } else {
        gx().draw_done_no_backend();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDrawDone() {
    draw_done();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawDone() {
    gx().draw_done_reg();
}

#[unsafe(no_mangle)]
pub extern "C" fn GXWaitDrawDone() {
    draw_done();
}

type DrawDoneCb = fn();
type DrawSyncCb = fn(u16);

#[allow(improper_ctypes)]
#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawDoneCallback(cb: DrawDoneCb) -> DrawDoneCb {
    gx().set_draw_done_callback(Some(cb)).unwrap_or(|| {})
}

#[allow(improper_ctypes)]
#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawSyncCallback(cb: DrawSyncCb) -> DrawSyncCb {
    gx().set_draw_sync_callback(Some(cb)).unwrap_or(|_| {})
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetDrawSync(token: u16) {
    gx().set_draw_sync(token);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXReadDrawSync() -> u16 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetMisc(_token: u32, _val: u32) {}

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
    let p = unsafe { std::slice::from_raw_parts(ptr, 7) };
    let arr: &[f32; 7] = p.try_into().unwrap();
    gx().set_projectionv(arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetProjectionv(p: *mut f32) {
    let out = unsafe { std::slice::from_raw_parts_mut(p, 7) };
    let arr: &mut [f32; 7] = out.try_into().unwrap();
    gx().get_projectionv(arr);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadPosMtxImm(mtx: *const f32, id: u32) {
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let arr: &[f32; 12] = m.try_into().unwrap();
    gx().load_pos_mtx_imm(arr, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadNrmMtxImm(mtx: *const f32, id: u32) {
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let arr: &[f32; 12] = m.try_into().unwrap();
    gx().load_nrm_mtx_imm(arr, id);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTexMtxImm(mtx: *const f32, id: u32, ty: u32) {
    let m = unsafe { std::slice::from_raw_parts(mtx, 12) };
    let arr: &[f32; 12] = m.try_into().unwrap();
    gx().load_tex_mtx_imm(arr, id, ty);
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
    gx().init_light_attn(unsafe { &mut *light }, a0, a1, a2, k0, k1, k2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightAttnA(light: *mut LightObj, a0: f32, a1: f32, a2: f32) {
    gx().init_light_attn_a(unsafe { &mut *light }, a0, a1, a2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightAttnK(light: *mut LightObj, k0: f32, k1: f32, k2: f32) {
    gx().init_light_attn_k(unsafe { &mut *light }, k0, k1, k2);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightSpot(light: *mut LightObj, cutoff: f32, spot_fn: u32) {
    gx().init_light_spot(unsafe { &mut *light }, cutoff, spot_fn);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightDistAttn(light: *mut LightObj, ref_distance: f32, ref_brightness: f32, dist_fn: u32) {
    gx().init_light_dist_attn(unsafe { &mut *light }, ref_distance, ref_brightness, dist_fn);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightPos(light: *mut LightObj, x: f32, y: f32, z: f32) {
    gx().init_light_pos(unsafe { &mut *light }, x, y, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightDir(light: *mut LightObj, nx: f32, ny: f32, nz: f32) {
    gx().init_light_dir(unsafe { &mut *light }, nx, ny, nz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitLightColor(light: *mut LightObj, color: u32) {
    gx().init_light_color(unsafe { &mut *light }, color4(color));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitSpecularDir(light: *mut LightObj, nx: f32, ny: f32, nz: f32) {
    gx().init_specular_dir(unsafe { &mut *light }, nx, ny, nz);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitSpecularDirHA(light: *mut LightObj, nx: f32, ny: f32, nz: f32, hx: f32, hy: f32, hz: f32) {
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
    let t = unsafe { std::slice::from_raw_parts(table, 10) };
    let arr: &[u16; 10] = t.try_into().unwrap();
    gx().set_fog_range_adj(enable != 0, center, arr);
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
pub extern "C" fn GXSetTevColorS10(id: u32, color: u64) {
    gx().set_tev_color_s10(
        id,
        [
            (color & 0xFFFF) as u16 as i16,
            ((color >> 16) & 0xFFFF) as u16 as i16,
            ((color >> 32) & 0xFFFF) as u16 as i16,
            ((color >> 48) & 0xFFFF) as u16 as i16,
        ],
    );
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
    let guest = gx().guest_addr_for_ptr(data as usize);
    gx().init_tex_obj(
        unsafe { &mut *obj },
        guest,
        width,
        height,
        format,
        wrap_s,
        wrap_t,
        mipmap != 0,
    );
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
    let guest = gx().guest_addr_for_ptr(data as usize);
    gx().init_tex_obj_ci(
        unsafe { &mut *obj },
        guest,
        width,
        height,
        format,
        wrap_s,
        wrap_t,
        mipmap != 0,
        tlut,
    );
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
    let guest = gx().guest_addr_for_ptr(data as usize);
    gx().init_tex_obj_data(unsafe { &mut *obj }, guest);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjWrapMode(obj: *mut TexObj, wrap_s: u32, wrap_t: u32) {
    gx().init_tex_obj_wrap_mode(unsafe { &mut *obj }, wrap_s, wrap_t);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjTlut(obj: *mut TexObj, tlut: u32) {
    gx().init_tex_obj_tlut(unsafe { &mut *obj }, tlut);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjFilter(obj: *mut TexObj, min_filt: u32, mag_filt: u32) {
    gx().init_tex_obj_filter(unsafe { &mut *obj }, min_filt, mag_filt);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMaxLOD(obj: *mut TexObj, max_lod: f32) {
    gx().init_tex_obj_max_lod(unsafe { &mut *obj }, max_lod);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMinLOD(obj: *mut TexObj, min_lod: f32) {
    gx().init_tex_obj_min_lod(unsafe { &mut *obj }, min_lod);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjLODBias(obj: *mut TexObj, lod_bias: f32) {
    gx().init_tex_obj_lod_bias(unsafe { &mut *obj }, lod_bias);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjBiasClamp(obj: *mut TexObj, bias_clamp: u8) {
    gx().init_tex_obj_bias_clamp(unsafe { &mut *obj }, bias_clamp != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjEdgeLod(obj: *mut TexObj, edge_lod: u8) {
    gx().init_tex_obj_edge_lod(unsafe { &mut *obj }, edge_lod != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTexObjMaxAniso(obj: *mut TexObj, max_aniso: u32) {
    gx().init_tex_obj_max_aniso(unsafe { &mut *obj }, max_aniso);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTexObj(obj: *const TexObj, map: u32) {
    gx().load_tex_obj(unsafe { &*obj }, map);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyTexObj(obj: *mut TexObj) {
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
    let _ = obj;
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetTexObjUserData(_obj: *mut TexObj, _data: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXGetTexBufferSize(width: u16, height: u16, fmt: u32, mips: u8, max_lod: u8) -> u32 {
    Gx::get_tex_buffer_size(width, height, fmt, mips != 0, max_lod)
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTlutObj(obj: *mut TlutObj, data: *const c_void, format: u32, entries: u16) {
    gx().init_tlut_obj(unsafe { &mut *obj }, phys(data), format, entries);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXInitTlutObjData(obj: *mut TlutObj, data: *const c_void) {
    gx().init_tlut_obj_data(unsafe { &mut *obj }, phys(data));
}

#[unsafe(no_mangle)]
pub extern "C" fn GXLoadTlut(obj: *const TlutObj, idx: u32) {
    gx().load_tlut(unsafe { &*obj }, idx);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyTlutObj(obj: *mut TlutObj) {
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
pub extern "C" fn GXSetCopyFilter(_aa: u8, _pattern: *const u8, _vf: u8, _filter: *const u8) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXCopyTex(dest: *mut c_void, clear: u8) {
    let guest = gx().guest_addr_for_ptr(dest as usize);
    gx().copy_tex(guest, clear != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCopyDisp(_dest: *mut c_void, _clear: u8) {}

#[unsafe(no_mangle)]
pub extern "C" fn GXDestroyCopyTex(dest: *mut c_void) {
    if has_backend() {
        let mut g = gx();
        with_sink(|b| g.destroy_copy_tex(dest as usize, &mut b.sink));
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
    let mut p = list;
    loop {
        let item = unsafe { &*p };
        if item.attr == crate::gx::VA_NULL {
            break;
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
pub extern "C" fn GXSetVtxAttrFmt(fmt: u32, attr: u32, cnt: u32, ty: u32, frac: u8) {
    gx().set_vtx_attr_fmt(fmt, attr, cnt, ty, frac);
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetVtxAttrFmtv(fmt: u32, list: *const GXVtxAttrFmtList) {
    let mut p = list;
    loop {
        let item = unsafe { &*p };
        if item.attr == crate::gx::VA_NULL {
            break;
        }
        gx().set_vtx_attr_fmt(fmt, item.attr, item.cnt, item.ty, item.frac);
        p = unsafe { p.add(1) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn GXSetArray(attr: u32, data: *const c_void, size: u32, stride: u8, little_endian: u8) {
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
    let bytes = gx().end_display_list();
    let len = bytes.len() as u32;
    len
}

#[unsafe(no_mangle)]
pub extern "C" fn GXCallDisplayList(list: *const c_void, size: u32) {
    gx().call_display_list(phys(list), size);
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
pub extern "C" fn GXSetTexCoordScaleManuallyAll(_enable: u8) {}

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
    let (w, h) = recko_gx_offscreen_size().unwrap_or((640, 480));
    unsafe {
        if !width.is_null() {
            *width = w;
        }
        if !height.is_null() {
            *height = h;
        }
    }
}
