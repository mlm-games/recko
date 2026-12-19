use super::GraphicsProcessor;
use super::draw::{TextureFormat, TlutFormat, TlutRef};
use crate::host::{GxAction, RenderSink};
use crate::mmio::RamView;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Object {
    pub id: u32,
    pub version: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    pub data: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub tlut: u32,
    pub mipmap: bool,
    pub object: Object,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub data: u64,
    pub format: u32,
    pub entries: u16,
    pub object: Object,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyDst {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub mipmap: bool,
}

impl CopyDst {
    pub fn code(self) -> u8 {
        match self.format {
            8 => 0,
            9 => 1,
            fmt => (fmt & 15) as u8,
        }
    }

    pub fn depth(self) -> bool {
        self.format & 0x10 != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packet {
    LoadTexture(u8, Texture),
    LoadPalette(u8, Palette),
    DestroyTexture(u32),
    DestroyPalette(u32),
    DestroyCopy(u64),
    CopySrc([u32; 4]),
    CopyDst(CopyDst),
    CopyDest(u64),
}

impl Packet {
    pub fn write(self, out: &mut Vec<u8>) {
        use Packet::*;
        out.extend_from_slice(&[0x50, 0]);
        match self {
            LoadTexture(slot, tex) => {
                out.extend_from_slice(&[0x30, slot]);
                out.extend_from_slice(&tex.data.to_be_bytes());
                for word in [tex.width, tex.height, tex.format, tex.tlut] {
                    out.extend_from_slice(&word.to_be_bytes());
                }
                out.push(tex.mipmap as u8);
                out.extend_from_slice(&tex.object.id.to_be_bytes());
                out.extend_from_slice(&tex.object.version.to_be_bytes());
            }
            LoadPalette(slot, pal) => {
                out.extend_from_slice(&[0x31, slot]);
                out.extend_from_slice(&pal.data.to_be_bytes());
                out.extend_from_slice(&pal.format.to_be_bytes());
                out.extend_from_slice(&pal.entries.to_be_bytes());
                out.extend_from_slice(&pal.object.id.to_be_bytes());
                out.extend_from_slice(&pal.object.version.to_be_bytes());
            }
            DestroyTexture(id) | DestroyPalette(id) => {
                out.push(if matches!(self, DestroyTexture(_)) { 0x32 } else { 0x33 });
                out.extend_from_slice(&id.to_be_bytes());
            }
            DestroyCopy(data) | CopyDest(data) => {
                out.push(if matches!(self, DestroyCopy(_)) { 0x34 } else { 0x37 });
                out.extend_from_slice(&data.to_be_bytes());
            }
            CopySrc(rect) => {
                out.push(0x35);
                for word in rect {
                    out.extend_from_slice(&word.to_be_bytes());
                }
            }
            CopyDst(dst) => {
                out.push(0x36);
                for word in [dst.width, dst.height, dst.format] {
                    out.extend_from_slice(&word.to_be_bytes());
                }
                out.push(dst.mipmap as u8);
            }
        }
    }

    pub(super) fn read(command: u16, payload: &[u8]) -> Option<(Self, usize)> {
        let mut pos = 0usize;
        macro_rules! byte { () => {{ let v = *payload.get(pos)?; pos += 1; v }} }
        macro_rules! word { ($n:literal) => {{ let v: [u8; $n] = payload.get(pos..pos + $n)?.try_into().ok()?; pos += $n; v }} }
        macro_rules! u16v { () => { u16::from_be_bytes(word!(2)) } }
        macro_rules! u32v { () => { u32::from_be_bytes(word!(4)) } }
        macro_rules! u64v { () => { u64::from_be_bytes(word!(8)) } }
        let packet = match command {
            0x30 => Self::LoadTexture(byte!(), Texture {
                data: u64v!(), width: u32v!(), height: u32v!(), format: u32v!(), tlut: u32v!(),
                mipmap: byte!() != 0,
                object: Object { id: u32v!(), version: u32v!() },
            }),
            0x31 => Self::LoadPalette(byte!(), Palette {
                data: u64v!(), format: u32v!(), entries: u16v!(),
                object: Object { id: u32v!(), version: u32v!() },
            }),
            0x32 => Self::DestroyTexture(u32v!()),
            0x33 => Self::DestroyPalette(u32v!()),
            0x34 => Self::DestroyCopy(u64v!()),
            0x35 => Self::CopySrc([u32v!(), u32v!(), u32v!(), u32v!()]),
            0x36 => Self::CopyDst(CopyDst { width: u32v!(), height: u32v!(), format: u32v!(), mipmap: byte!() != 0 }),
            0x37 => Self::CopyDest(u64v!()),
            _ => return None,
        };
        Some((packet, pos))
    }
}

#[derive(Default)]
pub struct State {
    pub host_pointers: bool,
    pub textures: [Option<(Texture, u32)>; 8],
    pub palettes: [Option<(Palette, Vec<u16>)>; 20],
    pub copy_src: Option<[u32; 4]>,
    pub copy_dst: Option<CopyDst>,
    pub copy_dest: Option<u32>,
    addresses: FxHashMap<u64, u32>,
    opaque: FxHashSet<u64>,
}

impl State {
    fn address(&mut self, ram: &RamView<'_>, data: u64) -> u32 {
        let offset = data.wrapping_sub(ram.mem1.as_ptr() as u64);
        if offset < ram.mem1.len() as u64 {
            return offset as u32;
        }
        let next = 0x8000_0000 + self.addresses.len() as u32;
        *self.addresses.entry(data).or_insert(next)
    }

    pub fn bytes<'a>(&'a self, ram: &RamView<'a>, data: u64, len: usize) -> Option<&'a [u8]> {
        let offset = data.wrapping_sub(ram.mem1.as_ptr() as u64);
        if offset < ram.mem1.len() as u64 {
            return ram.mem1.get(offset as usize..(offset as usize).checked_add(len)?);
        }
        if !self.host_pointers || data < 0x10000 || self.opaque.contains(&data) || len > isize::MAX as usize {
            return None;
        }
        let ptr = usize::try_from(data).ok()?;
        ptr.checked_add(len)?;
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
    }
}

impl GraphicsProcessor {
    pub fn new_hosted() -> Self {
        let mut gp = Self::new();
        gp.aurora = Some(Box::default());
        gp.execution_mode = crate::system::ExecutionMode::Interpreter;
        gp
    }

    pub unsafe fn enable_host_pointers(&mut self) {
        self.aurora.as_mut().unwrap().host_pointers = true;
    }

    pub(super) fn execute_packet(&mut self, packet: Packet, ram: &RamView<'_>, renderer: &mut dyn RenderSink) {
        let Some(state) = self.aurora.as_mut() else { return };
        match packet {
            Packet::LoadTexture(slot, tex) => {
                let slot = slot as usize;
                if slot >= 8 || tex.width == 0 || tex.height == 0 || tex.width > 16384 || tex.height > 16384 {
                    return;
                }
                let addr = state.address(ram, tex.data);
                if state.textures[slot] != Some((tex, addr)) {
                    state.textures[slot] = Some((tex, addr));
                    self.tex_dirty |= 1 << slot;
                }
            }
            Packet::LoadPalette(slot, pal) => {
                let index = slot as usize;
                if index >= state.palettes.len() || pal.entries > 16384 {
                    return;
                }
                let Some(data) = state.bytes(ram, pal.data, pal.entries as usize * 2) else { return };
                let entries = data.chunks_exact(2).map(|v| u16::from_be_bytes([v[0], v[1]]));
                if let Some((old, values)) = &state.palettes[index]
                    && *old == pal && values.iter().copied().eq(entries.clone())
                {
                    return;
                }
                state.palettes[index] = Some((pal, entries.collect()));
                for (i, binding) in state.textures.iter().enumerate() {
                    if binding.is_some_and(|(tex, _)| tex.tlut == slot as u32 && matches!(tex.format, 8..=10)) {
                        self.tex_dirty |= 1 << i;
                    }
                }
            }
            Packet::DestroyTexture(id) => {
                for (i, binding) in state.textures.iter_mut().enumerate() {
                    if binding.is_some_and(|(tex, _)| tex.object.id == id) {
                        *binding = None;
                        self.cur_textures[i] = None;
                        self.tex_dirty &= !(1 << i);
                    }
                }
            }
            Packet::DestroyPalette(id) => {
                for binding in &mut state.palettes {
                    if binding.as_ref().is_some_and(|(pal, _)| pal.object.id == id) {
                        *binding = None;
                    }
                }
            }
            Packet::DestroyCopy(data) => {
                let dest_addr = state.address(ram, data);
                renderer.exec(GxAction::InvalidateEfbCopies { dest_addr });
            }
            Packet::CopySrc(rect) => state.copy_src = Some(rect),
            Packet::CopyDst(dst) => state.copy_dst = Some(dst),
            Packet::CopyDest(data) => {
                let addr = state.address(ram, data);
                if addr >= 0x8000_0000 {
                    state.opaque.insert(data);
                }
                state.copy_dest = Some(addr);
            }
        }
    }
}

impl GraphicsProcessor {
    pub fn aurora_state(&self) -> Option<&State> {
        self.aurora.as_deref()
    }
}

impl State {
    pub fn palette(&self, tex: Texture, format: TextureFormat) -> Option<(TlutRef, &[u16])> {
        if !format.is_paletted() {
            return None;
        }
        let (pal, entries) = self.palettes.get(tex.tlut as usize)?.as_ref()?;
        Some((TlutRef { tmem_offset: tex.tlut as u16, format: TlutFormat::from_raw(pal.format) }, entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_round_trip() {
        let tex = Texture {
            data: 0x1122_3344_5566_7788,
            width: 64,
            height: 32,
            format: 9,
            tlut: 3,
            mipmap: true,
            object: Object { id: 7, version: 2 },
        };
        let mut bytes = Vec::new();
        Packet::LoadTexture(2, tex).write(&mut bytes);
        Packet::CopyDst(CopyDst { width: 8, height: 4, format: 0x16, mipmap: true }).write(&mut bytes);
        let (first, used) = Packet::read(0x30, &bytes[3..]).unwrap();
        assert_eq!(first, Packet::LoadTexture(2, tex));
        let (second, used2) = Packet::read(0x36, &bytes[used + 6..]).unwrap();
        assert_eq!(second, Packet::CopyDst(CopyDst { width: 8, height: 4, format: 0x16, mipmap: true }));
        assert_eq!(used + used2 + 6, bytes.len());
    }
}
