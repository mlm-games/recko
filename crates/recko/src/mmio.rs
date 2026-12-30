pub mod bus;
pub mod constants;
pub(crate) mod data_cache;
pub mod fp;
pub(crate) mod instruction_cache;
pub mod macros;
pub mod traits;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) mod fastmem;

#[cfg(all(feature = "jit", target_family = "wasm"))]
#[path = "mmio/fastmem/wasm.rs"]
pub(crate) mod fastmem;

#[cfg(feature = "jit")]
pub use fastmem::Memory;

#[cfg(not(feature = "jit"))]
pub type Memory = Vec<u8>;

use crate::system::{SystemId, WII};
use constants::*;
use rustc_hash::FxHashSet;

// A page must fit the entire locked cache without mapping bytes beyond it.
pub const FASTMEM_LUT_PAGES: usize = 1 << 18;
/// Physical, cached and uncached EA bases of a RAM bank.
pub const RAM_ALIASES: [u32; 3] = [RAM_BASE, CACHED_ALIAS, UNCACHED_ALIAS];
pub const FASTMEM_PAGE_BYTES: usize = 1 << 14;
pub const FASTMEM_PAGE_MASK: u32 = (FASTMEM_PAGE_BYTES as u32) - 1;
pub const FASTMEM_PAGE_SHIFT: u32 = 14;

pub const CODE_LINE_BYTES: u32 = 32;
pub const CODE_LINE_SHIFT: u32 = 5;
pub const CODE_LINE_MASK: u32 = !(CODE_LINE_BYTES - 1);

pub const MEMORY_DIRTY_PAGE_SHIFT: u32 = 12;
pub const MEMORY_DIRTY_PAGE_BYTES: usize = 1 << MEMORY_DIRTY_PAGE_SHIFT;
pub(crate) const MEM1_DIRTY_PAGES: usize = RAM_SIZE.div_ceil(MEMORY_DIRTY_PAGE_BYTES);
const MEM2_DIRTY_PAGES: usize = MEM2_SIZE.div_ceil(MEMORY_DIRTY_PAGE_BYTES);

pub const PHYS_MASK: u32 = 0x3FFF_FFFF;

pub const MEM1_LINES: usize = RAM_SIZE >> CODE_LINE_SHIFT as usize;
pub const MEM2_LINES: usize = MEM2_SIZE >> CODE_LINE_SHIFT as usize;

pub enum RamStorage {
    Owned(Memory),
    Borrowed { ptr: *mut u8, len: usize },
}

unsafe impl Send for RamStorage {}
unsafe impl Sync for RamStorage {}

#[derive(Clone, Copy)]
pub struct ExternalRange {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for ExternalRange {}
unsafe impl Sync for ExternalRange {}

pub const EXTERNAL_TAG_BASE: usize = 0x6000_0000;
pub const EXTERNAL_TAG_STRIDE: usize = 0x0100_0000;
pub const EXTERNAL_TAG_MAX: usize = 16;

impl std::ops::Deref for RamStorage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            RamStorage::Owned(bytes) => bytes,
            RamStorage::Borrowed { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl std::ops::DerefMut for RamStorage {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            RamStorage::Owned(bytes) => bytes,
            RamStorage::Borrowed { ptr, len } => unsafe { std::slice::from_raw_parts_mut(*ptr, *len) },
        }
    }
}

#[repr(C)]
pub struct Mmio<const SYSTEM: SystemId> {
    pub fastmem_lut_ptr: usize,
    pub code_refcount_ptr: usize,
    #[cfg(feature = "jit")]
    pub jit_dirty: u8,
    pub(crate) data_cache: Option<data_cache::DataCache>,
    pub(crate) instruction_cache: instruction_cache::InstructionCache,
    #[cfg(feature = "jit")]
    pub(crate) jit_invalidate_all: bool,
    pub ram: RamStorage,
    pub external_ranges: Vec<ExternalRange>,
    pub efb: Vec<u8>,
    pub hwr: Vec<u8>,
    pub ipl: Vec<u8>,
    pub lcache: Memory,
    pub mem2: Memory,
    pub ram_ptr: usize,
    pub fastmem_lut: Vec<usize>,
    pub(crate) lcache_fastmem_ptr: usize,
    pub code_refcount: Box<[u8]>,
    pub(crate) memory_write_generation: u64,
    pub(crate) memory_page_generations: Box<[u64]>,
    efb_writeback_pages: FxHashSet<u32>,
    efb_writeback_ranges: Vec<std::ops::Range<u32>>,
    unmapped: [u8; 8],
    #[cfg(feature = "jit")]
    pub pending_icbi: FxHashSet<u32>,
    #[cfg(feature = "jit")]
    pub(crate) fastmem: Option<fastmem::Fastmem>,
    #[cfg(feature = "jit")]
    pub(crate) fastmem_base: usize,
}

/// Read-only view over MEM1 plus (on Wii) MEM2, addressed by physical
/// address. Lets GP code that doesn't care about the bank just pass the
/// view through and call `.slice(addr, len)` to resolve.
pub struct RamView<'a> {
    pub mem1: &'a [u8],
    pub mem2: &'a [u8],
    pub memory_page_generations: &'a [u64],
    pub externally_owned: bool,
    pub external: &'a [ExternalRange],
}

impl<'a> RamView<'a> {
    /// Resolve `[addr..addr+len]` to a slice in whichever bank holds it.
    /// Returns `None` when the range is outside both banks or crosses a
    /// bank boundary.
    #[inline(always)]
    pub fn slice(&self, addr: usize, len: usize) -> Option<&'a [u8]> {
        let end = addr.checked_add(len)?;
        if addr < self.mem1.len() {
            (end <= self.mem1.len()).then(|| &self.mem1[addr..end])
        } else if (EXTERNAL_TAG_BASE..EXTERNAL_TAG_BASE + EXTERNAL_TAG_MAX * EXTERNAL_TAG_STRIDE).contains(&addr) {
            let rel = addr - EXTERNAL_TAG_BASE;
            let range = self.external.get(rel / EXTERNAL_TAG_STRIDE)?;
            let off = rel % EXTERNAL_TAG_STRIDE;
            let range_end = off.checked_add(len)?;
            (range_end <= range.len).then(|| unsafe { std::slice::from_raw_parts(range.ptr.add(off), len) })
        } else if (MEM2_BASE as usize..).contains(&addr) {
            let off = addr - MEM2_BASE as usize;
            let end_off = off.checked_add(len)?;
            (end_off <= self.mem2.len()).then(|| &self.mem2[off..end_off])
        } else {
            None
        }
    }

    #[inline]
    pub fn range_generation(&self, addr: usize, len: usize) -> Option<u64> {
        if len == 0 {
            return Some(0);
        }

        let end = addr.checked_add(len - 1)?;
        let (first, last) = if end < self.mem1.len() {
            (addr >> MEMORY_DIRTY_PAGE_SHIFT, end >> MEMORY_DIRTY_PAGE_SHIFT)
        } else if addr >= MEM2_BASE as usize && end < (MEM2_BASE as usize).checked_add(self.mem2.len())? {
            let first = MEM1_DIRTY_PAGES + ((addr - MEM2_BASE as usize) >> MEMORY_DIRTY_PAGE_SHIFT);
            let last = MEM1_DIRTY_PAGES + ((end - MEM2_BASE as usize) >> MEMORY_DIRTY_PAGE_SHIFT);
            (first, last)
        } else {
            return None;
        };

        self.memory_page_generations.get(first..=last)?.iter().copied().max()
    }

}

/// Mutable counterpart of `RamView`. Used by EFB writeback into RAM.
pub struct RamViewMut<'a> {
    pub mem1: &'a mut [u8],
    pub mem2: &'a mut [u8],
    pub memory_page_generations: &'a [u64],
    pub externally_owned: bool,
    pub external: &'a [ExternalRange],
}

impl<'a> RamViewMut<'a> {
    #[inline(always)]
    pub fn as_view(&self) -> RamView<'_> {
        RamView {
            mem1: self.mem1,
            mem2: self.mem2,
            memory_page_generations: self.memory_page_generations,
            externally_owned: self.externally_owned,
            external: self.external,
        }
    }

    #[inline(always)]
    pub fn slice_mut(&mut self, addr: usize, len: usize) -> Option<&mut [u8]> {
        let end = addr.checked_add(len)?;
        if addr < self.mem1.len() {
            (end <= self.mem1.len()).then(|| &mut self.mem1[addr..end])
        } else if (MEM2_BASE as usize..).contains(&addr) {
            let off = addr - MEM2_BASE as usize;
            let end_off = off.checked_add(len)?;
            (end_off <= self.mem2.len()).then(|| &mut self.mem2[off..end_off])
        } else {
            None
        }
    }
}

impl<const SYSTEM: SystemId> Mmio<SYSTEM> {
    pub fn new() -> Self {
        let mem2_len = if SYSTEM == WII { MEM2_SIZE } else { 0 };

        #[cfg(feature = "jit")]
        let (ram, mem2, lcache, fastmem) = Self::allocate_memory(mem2_len);

        #[cfg(not(feature = "jit"))]
        let (ram, mem2, lcache) = (vec![0u8; RAM_SIZE], vec![0u8; mem2_len], vec![0u8; LCACHE_SIZE]);

        // Map MEM1 and (Wii) MEM2 at their physical, cached and uncached aliases.
        let ram_ptr = ram.as_ptr() as usize;
        let mut fastmem_lut = vec![0usize; FASTMEM_LUT_PAGES];
        for (bank, len, backing) in [(0u32, RAM_SIZE, ram_ptr), (MEM2_BASE, mem2_len, mem2.as_ptr() as usize)] {
            for alias in RAM_ALIASES {
                for offset in (0..len).step_by(FASTMEM_PAGE_BYTES) {
                    fastmem_lut[((bank | alias) as usize + offset) >> FASTMEM_PAGE_SHIFT] = backing + offset;
                }
            }
        }
        let fastmem_lut_ptr = fastmem_lut.as_ptr() as usize;

        let refcount_len = if SYSTEM == WII {
            MEM1_LINES + MEM2_LINES
        } else {
            MEM1_LINES
        };
        let code_refcount: Box<[u8]> = vec![0u8; refcount_len].into_boxed_slice();
        let code_refcount_ptr = code_refcount.as_ptr() as usize;
        let dirty_page_count = if SYSTEM == WII {
            MEM1_DIRTY_PAGES + MEM2_DIRTY_PAGES
        } else {
            MEM1_DIRTY_PAGES
        };

        Mmio {
            data_cache: None,
            unmapped: [0; 8],
            instruction_cache: Default::default(),
            #[cfg(feature = "jit")]
            jit_invalidate_all: false,
            ram: RamStorage::Owned(ram),
            external_ranges: Vec::new(),
            efb: vec![0; EFB_SIZE],
            hwr: vec![0; HW_REG_SIZE],
            ipl: vec![0; 0],
            lcache,
            mem2,
            ram_ptr,
            fastmem_lut,
            fastmem_lut_ptr,
            lcache_fastmem_ptr: 0,
            code_refcount,
            code_refcount_ptr,
            memory_write_generation: 0,
            memory_page_generations: vec![0; dirty_page_count].into_boxed_slice(),
            efb_writeback_pages: FxHashSet::default(),
            efb_writeback_ranges: Vec::new(),
            #[cfg(feature = "jit")]
            pending_icbi: FxHashSet::default(),
            #[cfg(feature = "jit")]
            jit_dirty: 0,
            #[cfg(feature = "jit")]
            fastmem_base: fastmem.as_ref().map_or(0, |mapping| mapping.base()),
            #[cfg(feature = "jit")]
            fastmem,
        }
    }

    #[cfg(feature = "jit")]
    fn allocate_memory(mem2_len: usize) -> (Memory, Memory, Memory, Option<fastmem::Fastmem>) {
        let ram = Memory::new(RAM_SIZE);
        let mem2 = Memory::new(mem2_len);
        let lcache = Memory::new(LCACHE_SIZE);
        let mapping = fastmem::enabled().then(|| fastmem::Fastmem::new(&ram, &mem2, &lcache, None));
        let mapping = mapping.and_then(|mapping| {
            mapping
                .inspect_err(|error| tracing::warn!(%error, "host fastmem unavailable; using software LUT"))
                .ok()
        });

        (ram, mem2, lcache, mapping)
    }

    #[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) fn starlet_fastmem(
        &self,
        map_sram: impl FnOnce(&mut fastmem::AddressSpace) -> std::io::Result<()>,
    ) -> Option<fastmem::AddressSpace> {
        self.fastmem.as_ref()?;

        let space = fastmem::AddressSpace::new().and_then(|mut space| {
            let ram = match &self.ram {
                RamStorage::Owned(ram) => ram,
                RamStorage::Borrowed { .. } => {
                    return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "borrowed ram"))
                }
            };
            space.map(RAM_BASE, ram, 0..ram.len(), region::Protection::READ)?;
            space.map(MEM2_BASE, &self.mem2, 0..self.mem2.len(), region::Protection::READ)?;
            map_sram(&mut space)?;
            Ok(space)
        });

        space
            .inspect_err(|error| tracing::warn!(%error, "Starlet host fastmem unavailable; using bus callbacks"))
            .ok()
    }

    pub(crate) fn set_fastmem_page(&mut self, ea: u32, host: usize) {
        assert_eq!(ea as usize & (FASTMEM_PAGE_BYTES - 1), 0);

        let host = self.data_cache_page_host(ea, host);

        let page = (ea >> FASTMEM_PAGE_SHIFT) as usize;
        self.fastmem_lut[page] = host;

        #[cfg(feature = "jit")]
        if let Some(mapping) = &mut self.fastmem {
            mapping
                .set_page(page, host)
                .expect("cannot keep host fastmem and software LUT coherent");
        }
    }

    pub(crate) unsafe fn bind_external_array(&mut self, slot: usize, base: usize, len: usize) -> u32 {
        if self.external_ranges.is_empty() {
            self.external_ranges.resize(EXTERNAL_TAG_MAX, ExternalRange { ptr: std::ptr::dangling(), len: 0 });
        }
        self.external_ranges[slot] = ExternalRange { ptr: base as *const u8, len: len.min(EXTERNAL_TAG_STRIDE) };
        (EXTERNAL_TAG_BASE + slot * EXTERNAL_TAG_STRIDE) as u32
    }

    pub fn alias_mem1(&mut self, base: *mut u8, len: usize) {
        #[cfg(feature = "jit")]
        assert!(
            self.fastmem.is_none(),
            "cannot alias MEM1 after the fastmem address space has been mapped"
        );
        assert!(!base.is_null(), "aliased MEM1 must have a backing pointer");
        assert!(
            len >= RAM_SIZE,
            "aliased MEM1 must cover the whole 24 MiB window, got {len:#X}"
        );
        self.ram = RamStorage::Borrowed { ptr: base, len };
        self.ram_ptr = base as usize;
        let pages = (len / FASTMEM_PAGE_BYTES).min(RAM_SIZE / FASTMEM_PAGE_BYTES);
        for i in 0..pages {
            let host_addr = self.ram_ptr + i * FASTMEM_PAGE_BYTES;
            for lut_base in [0usize, (0x8000_0000u32 >> FASTMEM_PAGE_SHIFT) as usize, (0xC000_0000u32 >> FASTMEM_PAGE_SHIFT) as usize] {
                let idx = lut_base + i;
                if idx < self.fastmem_lut.len() {
                    self.fastmem_lut[idx] = host_addr;
                }
            }
        }
        self.memory_write_generation = self.memory_write_generation.wrapping_add(1).max(1);
        self.memory_page_generations.fill(self.memory_write_generation);
    }

    pub fn defer_efb_writeback(&mut self, addr: u32, len: usize) {
        if len == 0 {
            return;
        }

        let Ok(len) = u32::try_from(len) else {
            return;
        };

        let Some(end) = addr.checked_add(len) else {
            return;
        };

        let mut range = addr..end;
        self.efb_writeback_ranges.retain(|other| {
            let touches = range.start <= other.end && other.start <= range.end;
            if touches {
                range = range.start.min(other.start)..range.end.max(other.end);
            }
            !touches
        });
        self.efb_writeback_ranges.push(range);

        let first_page = addr >> FASTMEM_PAGE_SHIFT;
        let last_page = (end - 1) >> FASTMEM_PAGE_SHIFT;

        for page in first_page..=last_page {
            if !self.efb_writeback_pages.insert(page) {
                continue;
            }

            let phys_base = page << FASTMEM_PAGE_SHIFT;
            let is_fastmem = phys_base <= RAM_END || (SYSTEM == WII && (MEM2_BASE..=MEM2_END).contains(&phys_base));
            let aliases: &[u32] = if is_fastmem { &RAM_ALIASES } else { &[] };

            for &alias in aliases {
                self.set_fastmem_page(phys_base | alias, 0);
            }
        }
    }

    #[inline(always)]
    pub fn has_deferred_efb_writebacks(&self) -> bool {
        !self.efb_writeback_ranges.is_empty()
    }

    #[inline(always)]
    pub fn efb_writeback_needed(&self, phys: u32, len: usize) -> bool {
        if len == 0 || self.efb_writeback_ranges.is_empty() {
            return false;
        }

        let end = phys as u64 + len as u64;
        self.efb_writeback_ranges
            .iter()
            .any(|range| phys < range.end && (range.start as u64) < end)
    }

    pub fn clear_deferred_efb_writebacks(&mut self) {
        self.efb_writeback_ranges.clear();
        if !self.efb_writeback_pages.is_empty() {
            self.memory_write_generation = self.memory_write_generation.wrapping_add(1).max(1);
        }

        let write_generation = self.memory_write_generation;

        let pages = std::mem::take(&mut self.efb_writeback_pages);
        for &page in &pages {
            let phys_base = page << FASTMEM_PAGE_SHIFT;
            let phys_end = phys_base + FASTMEM_PAGE_BYTES as u32 - 1;

            if let (Some(first), Some(last)) = (
                Self::memory_dirty_page_index(phys_base),
                Self::memory_dirty_page_index(phys_end),
            ) {
                self.memory_page_generations[first..=last].fill(write_generation);
            }

            let (host_addr, aliases): (usize, &[u32]) = if phys_base <= RAM_END {
                (self.ram_ptr + phys_base as usize, &RAM_ALIASES)
            } else if SYSTEM == WII && (MEM2_BASE..=MEM2_END).contains(&phys_base) {
                (
                    self.mem2.as_ptr() as usize + (phys_base - MEM2_BASE) as usize,
                    &RAM_ALIASES,
                )
            } else {
                continue;
            };

            for &alias in aliases {
                self.set_fastmem_page(phys_base | alias, host_addr);
            }
        }
        self.efb_writeback_pages = pages;
        self.efb_writeback_pages.clear();
    }

    /// Resolve a physical address to a `(backing_slice, offset)` pair
    /// This is the one place that maps physical addresses to memory regions
    #[inline(always)]
    fn resolve(&self, phys: u32) -> (&[u8], usize) {
        match phys {
            RAM_BASE..=RAM_END => (&self.ram, phys as usize),
            EFB_BASE..=EFB_END => (&self.efb, (phys - EFB_BASE) as usize),
            HW_REG_BASE..=HW_REG_END => (&self.hwr, (phys - HW_REG_BASE) as usize),
            IPL_BASE..=IPL_END if ((phys - IPL_BASE) as usize) < self.ipl.len() => {
                (&self.ipl, (phys - IPL_BASE) as usize)
            }
            LCACHE_BASE..=LCACHE_END => (&self.lcache, (phys - LCACHE_BASE) as usize),
            MEM2_BASE..=MEM2_END if SYSTEM == WII => (&self.mem2, (phys - MEM2_BASE) as usize),
            _ => {
                tracing::error!(phys_addr = format!("{:08X}", phys), "unmapped physical read");
                (&self.unmapped, 0)
            }
        }
    }

    /// Resolve a physical address to a `(backing_slice, offset)` pair
    /// This is the one place that maps physical addresses to memory regions
    /// Returns a mutable slice for write operations
    #[inline(always)]
    fn resolve_mut(&mut self, phys: u32) -> (&mut [u8], usize) {
        match phys {
            RAM_BASE..=RAM_END => (&mut self.ram, phys as usize),
            EFB_BASE..=EFB_END => (&mut self.efb, (phys - EFB_BASE) as usize),
            HW_REG_BASE..=HW_REG_END => (&mut self.hwr, (phys - HW_REG_BASE) as usize),
            IPL_BASE..=IPL_END if ((phys - IPL_BASE) as usize) < self.ipl.len() => {
                (&mut self.ipl, (phys - IPL_BASE) as usize)
            }
            LCACHE_BASE..=LCACHE_END => (&mut self.lcache, (phys - LCACHE_BASE) as usize),
            MEM2_BASE..=MEM2_END if SYSTEM == WII => (&mut self.mem2, (phys - MEM2_BASE) as usize),
            _ => {
                tracing::error!(phys_addr = format!("{:08X}", phys), "unmapped physical write");
                (&mut self.unmapped, 0)
            }
        }
    }

    #[inline(always)]
    pub fn phys_read_u8(&self, addr: u32) -> u8 {
        let (slice, offset) = self.resolve(addr);
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:02X}", slice[offset]),
            "read_u8"
        );
        slice[offset]
    }

    #[inline(always)]
    pub fn phys_read_u16(&self, addr: u32) -> u16 {
        let (slice, offset) = self.resolve(addr);
        // The base is in range, but the access may straddle the end of its
        // region: resolve byte-wise instead of reading out of bounds.
        let value = if offset + 2 <= slice.len() {
            unsafe { read_be_u16_unchecked(slice.as_ptr().add(offset)) }
        } else {
            u16::from_be_bytes([self.phys_read_u8(addr), self.phys_read_u8(addr.wrapping_add(1))])
        };
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:04X}", value),
            "read_u16"
        );
        value
    }

    #[inline(always)]
    pub fn phys_read_u32(&self, addr: u32) -> u32 {
        let (slice, offset) = self.resolve(addr);
        let value = if offset + 4 <= slice.len() {
            unsafe { read_be_u32_unchecked(slice.as_ptr().add(offset)) }
        } else {
            u32::from_be_bytes([
                self.phys_read_u8(addr),
                self.phys_read_u8(addr.wrapping_add(1)),
                self.phys_read_u8(addr.wrapping_add(2)),
                self.phys_read_u8(addr.wrapping_add(3)),
            ])
        };
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:08X}", value),
            "read_u32"
        );
        value
    }

    #[inline(always)]
    pub fn phys_read_u64(&self, addr: u32) -> u64 {
        ((self.phys_read_u32(addr) as u64) << 32) | self.phys_read_u32(addr.wrapping_add(4)) as u64
    }

    #[inline(always)]
    pub fn phys_write_u64(&mut self, addr: u32, value: u64) {
        self.phys_write_u32(addr, (value >> 32) as u32);
        self.phys_write_u32(addr.wrapping_add(4), value as u32);
    }

    #[inline(always)]
    pub fn phys_write_u8(&mut self, addr: u32, value: u8) {
        let (slice, offset) = self.resolve_mut(addr);
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:02X}", value),
            "write_u8"
        );
        slice[offset] = value;
    }

    #[inline(always)]
    pub fn phys_write_u16(&mut self, addr: u32, value: u16) {
        let (slice, offset) = self.resolve_mut(addr);
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:04X}", value),
            "write_u16"
        );
        if offset + 2 <= slice.len() {
            unsafe { write_be_u16_unchecked(slice.as_mut_ptr().add(offset), value) };
        } else {
            for (i, byte) in value.to_be_bytes().into_iter().enumerate() {
                self.phys_write_u8(addr.wrapping_add(i as u32), byte);
            }
        }
    }

    #[inline(always)]
    pub fn phys_write_u32(&mut self, addr: u32, value: u32) {
        let (slice, offset) = self.resolve_mut(addr);
        tracing::trace!(
            phys_addr = format!("{:08X}", addr),
            value = format!("{:08X}", value),
            "write_u32"
        );
        if offset + 4 <= slice.len() {
            unsafe { write_be_u32_unchecked(slice.as_mut_ptr().add(offset), value) };
        } else {
            for (i, byte) in value.to_be_bytes().into_iter().enumerate() {
                self.phys_write_u8(addr.wrapping_add(i as u32), byte);
            }
        }
    }

    #[inline(always)]
    pub fn virt_read_u8(&self, addr: u32) -> u8 {
        self.phys_read_u8(virt_to_phys(addr))
    }

    #[inline(always)]
    pub fn virt_read_u16(&self, addr: u32) -> u16 {
        self.phys_read_u16(virt_to_phys(addr))
    }

    #[inline(always)]
    pub fn virt_read_u32(&self, addr: u32) -> u32 {
        self.phys_read_u32(virt_to_phys(addr))
    }

    #[inline(always)]
    pub fn virt_write_u8(&mut self, addr: u32, value: u8) {
        self.phys_write_u8(virt_to_phys(addr), value);
    }

    #[inline(always)]
    pub fn virt_write_u16(&mut self, addr: u32, value: u16) {
        self.phys_write_u16(virt_to_phys(addr), value);
    }

    #[inline(always)]
    pub fn virt_write_u32(&mut self, addr: u32, value: u32) {
        self.phys_write_u32(virt_to_phys(addr), value);
    }

    /// Return a slice of physical memory starting at `addr` with length `len`
    /// Useful for bulk reads (e.g. disassembler)
    #[inline(always)]
    pub fn phys_slice(&self, addr: u32, len: usize) -> &[u8] {
        let (slice, offset) = self.resolve(addr);
        &slice[offset..offset + len]
    }

    #[inline(always)]
    pub fn phys_slice_mut(&mut self, addr: u32, len: usize) -> &mut [u8] {
        let (slice, offset) = self.resolve_mut(addr);
        &mut slice[offset..offset + len]
    }

    /// [`Mmio::phys_slice`] that answers `None` when the window runs past its
    /// region instead of panicking.
    #[inline(always)]
    pub fn phys_slice_checked(&self, addr: u32, len: usize) -> Option<&[u8]> {
        let (slice, offset) = self.resolve(addr);
        slice.get(offset..offset.checked_add(len)?)
    }

    /// [`Mmio::phys_slice_mut`] that answers `None` when the window runs past
    /// its region instead of panicking.
    #[inline(always)]
    pub fn phys_slice_mut_checked(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        let (slice, offset) = self.resolve_mut(addr);
        slice.get_mut(offset..offset.checked_add(len)?)
    }

    #[inline(always)]
    fn code_refcount_index(phys: u32) -> Option<usize> {
        match phys {
            RAM_BASE..=RAM_END => Some((phys >> CODE_LINE_SHIFT) as usize),
            MEM2_BASE..=MEM2_END if SYSTEM == WII => {
                Some(MEM1_LINES + ((phys - MEM2_BASE) >> CODE_LINE_SHIFT) as usize)
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn for_each_code_line(start: u32, len: u32, mut f: impl FnMut(u32)) {
        if len == 0 {
            return;
        }

        let mut p = start & CODE_LINE_MASK;
        let end = start.wrapping_add(len - 1) & CODE_LINE_MASK;
        loop {
            f(p);

            if p == end {
                break;
            }

            p = p.wrapping_add(CODE_LINE_BYTES);
        }
    }

    pub fn mark_code(&mut self, start: u32, len: u32) {
        Self::for_each_code_line(start, len, |line| {
            if let Some(i) = Self::code_refcount_index(line) {
                let v = &mut self.code_refcount[i];

                #[cfg(feature = "jit")]
                if *v == 0 {
                    if let Some(mapping) = &mut self.fastmem {
                        mapping.code_line_changed(&self.fastmem_lut, line, true);
                    }
                }

                *v = v.saturating_add(1);
            }
        });
    }

    pub fn unmark_code(&mut self, start: u32, len: u32) {
        Self::for_each_code_line(start, len, |line| {
            if let Some(i) = Self::code_refcount_index(line) {
                let v = &mut self.code_refcount[i];
                if *v != u8::MAX {
                    #[cfg(feature = "jit")]
                    if *v == 1 {
                        if let Some(mapping) = &mut self.fastmem {
                            mapping.code_line_changed(&self.fastmem_lut, line, false);
                        }
                    }

                    *v = v.saturating_sub(1);
                }
            }
        });
    }

    #[inline(always)]
    pub fn is_code_chunk(&self, phys: u32) -> bool {
        match Self::code_refcount_index(phys) {
            Some(i) => self.code_refcount[i] != 0,
            None => false,
        }
    }

    pub fn clear_code_refcount(&mut self) {
        self.code_refcount.fill(0);
        #[cfg(feature = "jit")]
        if let Some(mapping) = &mut self.fastmem {
            mapping.clear_code(&self.fastmem_lut);
        }
    }

    #[inline]
    fn memory_dirty_page_index(phys: u32) -> Option<usize> {
        match phys {
            RAM_BASE..=RAM_END => Some((phys as usize) >> MEMORY_DIRTY_PAGE_SHIFT),
            MEM2_BASE..=MEM2_END if SYSTEM == WII => {
                Some(MEM1_DIRTY_PAGES + (((phys - MEM2_BASE) as usize) >> MEMORY_DIRTY_PAGE_SHIFT))
            }
            _ => None,
        }
    }

    pub fn mark_memory_dirty_range(&mut self, phys: u32, len: u32) {
        if len == 0 {
            return;
        }

        let Some(last_phys) = phys.checked_add(len - 1) else {
            return;
        };

        let Some(first) = Self::memory_dirty_page_index(phys) else {
            return;
        };
        // A range may run past its bank; the pages inside it are still dirty.
        let last = Self::memory_dirty_page_index(last_phys).unwrap_or(match phys {
            RAM_BASE..=RAM_END => MEM1_DIRTY_PAGES - 1,
            _ => self.memory_page_generations.len() - 1,
        });

        self.memory_write_generation = self.memory_write_generation.wrapping_add(1).max(1);
        self.memory_page_generations[first..=last].fill(self.memory_write_generation);
    }

    #[cfg(feature = "jit")]
    pub(crate) fn mark_memory_dirty_lines(&mut self, phys: u32, lines: u32) -> u32 {
        let end = match phys {
            RAM_BASE..=RAM_END => RAM_END,
            MEM2_BASE..=MEM2_END if SYSTEM == WII => MEM2_END,
            _ => return 0,
        };

        let lines = lines.min((end - phys) / CODE_LINE_BYTES + 1);
        let page_bytes = MEMORY_DIRTY_PAGE_BYTES as u32;
        let mut line = phys;
        let mut left = lines;

        while left != 0 {
            let page = Self::memory_dirty_page_index(line).expect("dirty line within its bank");
            let page_lines = left.min((page_bytes - line % page_bytes) / CODE_LINE_BYTES);
            let (generation, wrapped) = self.memory_write_generation.overflowing_add(page_lines as u64);

            self.memory_write_generation = generation + wrapped as u64;
            self.memory_page_generations[page] = self.memory_write_generation;

            line += page_lines * CODE_LINE_BYTES;
            left -= page_lines;
        }

        lines
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    pub fn queue_icbi_for_range(&mut self, phys: u32, len: u32) {
        self.mark_memory_dirty_range(phys, len);
        Self::for_each_code_line(phys, len, |line| {
            self.instruction_cache.invalidate_line(line);
            if self.is_code_chunk(line) {
                self.pending_icbi.insert(line);
                self.jit_dirty = 1;
            }
        });
    }

    /// Whether `[addr, addr + len)` resolves to a mapped physical region.
    #[inline(always)]
    pub fn is_mapped(&self, addr: u32, len: u32) -> bool {
        let phys = crate::system::System::<SYSTEM>::reroute_hollywood_mirrors(crate::mmio::virt_to_phys(addr));
        let Some(end) = phys.checked_add(len) else {
            return false;
        };
        match phys {
            RAM_BASE..=RAM_END => end <= RAM_END + 1,
            EFB_BASE..=EFB_END => end <= EFB_END + 1,
            EFB_DEPTH_BASE..=EFB_DEPTH_END => end <= EFB_DEPTH_END + 1,
            HW_REG_BASE..=HW_REG_END => end <= HW_REG_END + 1,
            HW_HOLLYWOOD_BASE..=HW_HOLLYWOOD_END if SYSTEM == crate::system::WII => end <= HW_HOLLYWOOD_END + 1,
            IPL_BASE..=IPL_END => (end - IPL_BASE) as usize <= self.ipl.len(),
            LCACHE_BASE..=LCACHE_END => end <= LCACHE_END + 1,
            MEM2_BASE..=MEM2_END if SYSTEM == crate::system::WII => end <= MEM2_END + 1,
            _ => false,
        }
    }

    /// Read-only view spanning MEM1 and (on Wii) MEM2. Used by the GP path
    /// so texture / vertex / TLUT reads can resolve addresses in either bank.
    pub fn ram_view(&self) -> RamView<'_> {
        RamView {
            mem1: &self.ram,
            mem2: &self.mem2,
            memory_page_generations: &self.memory_page_generations,
            externally_owned: matches!(self.ram, RamStorage::Borrowed { .. }),
            external: &self.external_ranges,
        }
    }

    /// Mutable counterpart.
    #[inline(always)]
    pub fn ram_view_mut(&mut self) -> RamViewMut<'_> {
        let externally_owned = matches!(self.ram, RamStorage::Borrowed { .. });
        RamViewMut {
            mem1: &mut self.ram,
            mem2: &mut self.mem2,
            memory_page_generations: &self.memory_page_generations,
            externally_owned,
            external: &self.external_ranges,
        }
    }

    /// Copy `size_of::<T>()` bytes starting at `addr` into a fresh `T`. The
    /// caller is responsible for declaring `T` with `#[repr(C)]` and using
    /// big-endian wrappers (e.g. `zerocopy::byteorder::big_endian::U32`) for
    /// any multibyte integer fields, since PPC memory is big-endian.
    #[inline(always)]
    pub fn phys_read_struct<T>(&self, addr: u32) -> T
    where
        T: zerocopy::FromBytes + zerocopy::KnownLayout + zerocopy::Immutable,
    {
        let bytes = self.phys_slice(addr, core::mem::size_of::<T>());
        T::read_from_bytes(bytes).expect("phys_read_struct: layout error")
    }

    /// [`Mmio::phys_read_struct`] that answers `None` when the struct is not
    /// fully mapped instead of panicking.
    #[inline(always)]
    pub fn phys_read_struct_checked<T>(&self, addr: u32) -> Option<T>
    where
        T: zerocopy::FromBytes + zerocopy::KnownLayout + zerocopy::Immutable,
    {
        let bytes = self.phys_slice_checked(addr, core::mem::size_of::<T>())?;
        T::read_from_bytes(bytes).ok()
    }

    /// Return a slice of virtual memory starting at `addr` with length `len`
    /// This is just a thin wrapper around `phys_slice` that applies virtual-to-physical translation
    #[inline(always)]
    pub fn virt_slice(&self, addr: u32, len: usize) -> &[u8] {
        self.phys_slice(virt_to_phys(addr), len)
    }

    #[inline(always)]
    pub fn virt_slice_mut(&mut self, addr: u32, len: usize) -> &mut [u8] {
        self.phys_slice_mut(virt_to_phys(addr), len)
    }

    /// Read a typed MMIO register from its physical address
    #[inline(always)]
    pub fn read_register<T: traits::MmioRegister>(&self) -> T {
        let raw = match T::SIZE {
            1 => self.phys_read_u8(T::ADDR) as u32,
            2 => self.phys_read_u16(T::ADDR) as u32,
            4 => self.phys_read_u32(T::ADDR),
            _ => panic!("unsupported register size {}", T::SIZE),
        };
        T::from_raw(raw)
    }

    /// Write a typed MMIO register to its physical address
    #[inline(always)]
    pub fn write_register<T: traits::MmioRegister>(&mut self, value: T) {
        let raw = value.to_raw();
        match T::SIZE {
            1 => self.phys_write_u8(T::ADDR, raw as u8),
            2 => self.phys_write_u16(T::ADDR, raw as u16),
            4 => self.phys_write_u32(T::ADDR, raw),
            _ => panic!("unsupported register size {}", T::SIZE),
        }
    }

    pub fn process_locked_cache_dma(
        &mut self,
        dmau: &crate::gekko::spr::DmaUpper,
        dmal: &crate::gekko::spr::DmaLower,
    ) -> Option<(u32, u32)> {
        let ram_addr = dmau.ram_addr() << 5;
        let lcache_vaddr = dmal.lcache_addr() << 5;
        let lcache_paddr = lcache_vaddr as usize & (LCACHE_SIZE - 1);
        let block_count = ((dmau.length_hi() as usize) << 2) | dmal.length_lo() as usize;
        let blocks = if block_count == 0 { 128 } else { block_count };
        let length = (blocks * 32).min(LCACHE_SIZE - lcache_paddr);

        tracing::debug!(
            ram_addr = format!("{ram_addr:08X}"),
            lcache_vaddr = format!("{lcache_vaddr:08X}"),
            lcache_paddr = format!("{lcache_paddr:08X}"),
            length,
            direction = if dmal.load() { "mem -> lcache" } else { "lcache -> mem" },
            "locked cache DMA"
        );

        let phys = virt_to_phys(ram_addr);

        if dmal.load() {
            let Some(src) = self.phys_slice_checked(phys, length) else {
                tracing::warn!(ram_addr = format!("{ram_addr:08X}"), length, "locked cache DMA source unmapped");
                return None;
            };
            let src = src.to_vec();
            self.lcache[lcache_paddr..lcache_paddr + length].copy_from_slice(&src);
            None
        } else {
            let src = self.lcache[lcache_paddr..lcache_paddr + length].to_vec();
            let Some(dst) = self.phys_slice_mut_checked(phys, length) else {
                tracing::warn!(ram_addr = format!("{ram_addr:08X}"), length, "locked cache DMA destination unmapped");
                return None;
            };
            dst.copy_from_slice(&src);
            Some((phys, length as u32))
        }
    }

    #[inline(always)]
    pub fn fetch_instruction(&self, addr: u32) -> u32 {
        let phys = virt_to_phys(addr);
        if self.instruction_cache.enabled && data_cache::is_cached_ram(phys) {
            return self.cached_instruction(phys);
        }
        if phys <= RAM_END - 3 {
            self.ram_read_u32(phys)
        } else {
            self.phys_read_u32(phys)
        }
    }

    pub(crate) fn try_fetch_instruction(&self, addr: u32) -> Option<u32> {
        let phys = virt_to_phys(addr);
        if self.instruction_cache.enabled && data_cache::is_cached_ram(phys) {
            return Some(self.cached_instruction(phys));
        }

        let (slice, offset) = self.resolve(phys);
        let bytes = slice.get(offset..offset + 4)?;
        Some(u32::from_be_bytes(bytes.try_into().unwrap()))
    }

    #[inline(always)]
    pub fn ram_read_u8(&self, phys: u32) -> u8 {
        let value = self.ram[phys as usize];
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:02X}", value),
            "read_u8"
        );
        value
    }

    #[inline(always)]
    pub fn ram_read_u16(&self, phys: u32) -> u16 {
        debug_assert!(phys <= RAM_END - 1);
        let value = unsafe { read_be_u16_unchecked(self.ram.as_ptr().add(phys as usize)) };
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:04X}", value),
            "read_u16"
        );
        value
    }

    #[inline(always)]
    pub fn ram_read_u32(&self, phys: u32) -> u32 {
        debug_assert!(phys <= RAM_END - 3);
        let value = unsafe { read_be_u32_unchecked(self.ram.as_ptr().add(phys as usize)) };
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:08X}", value),
            "read_u32"
        );
        value
    }

    #[inline(always)]
    pub fn ram_read_u64(&self, phys: u32) -> u64 {
        debug_assert!(phys <= RAM_END - 7);
        unsafe { read_be_u64_unchecked(self.ram.as_ptr().add(phys as usize)) }
    }

    #[inline(always)]
    pub fn ram_write_u8(&mut self, phys: u32, value: u8) {
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:02X}", value),
            "write_u8"
        );
        self.ram[phys as usize] = value;
    }

    #[inline(always)]
    pub fn ram_write_u16(&mut self, phys: u32, value: u16) {
        debug_assert!(phys <= RAM_END - 1);
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:04X}", value),
            "write_u16"
        );
        unsafe { write_be_u16_unchecked(self.ram.as_mut_ptr().add(phys as usize), value) };
    }

    #[inline(always)]
    pub fn ram_write_u32(&mut self, phys: u32, value: u32) {
        debug_assert!(phys <= RAM_END - 3);
        tracing::trace!(
            phys_addr = format!("{:08X}", phys),
            value = format!("{:08X}", value),
            "write_u32"
        );
        unsafe { write_be_u32_unchecked(self.ram.as_mut_ptr().add(phys as usize), value) };
    }

    #[inline(always)]
    pub fn ram_write_u64(&mut self, phys: u32, value: u64) {
        debug_assert!(phys <= RAM_END - 7);
        unsafe { write_be_u64_unchecked(self.ram.as_mut_ptr().add(phys as usize), value) };
    }
}

#[inline(always)]
pub const fn virt_to_phys(addr: u32) -> u32 {
    addr & 0x3FFFFFFF
}

#[inline(always)]
unsafe fn read_be_u16_unchecked(ptr: *const u8) -> u16 {
    u16::from_be(unsafe { std::ptr::read_unaligned(ptr.cast::<u16>()) })
}

#[inline(always)]
unsafe fn read_be_u32_unchecked(ptr: *const u8) -> u32 {
    u32::from_be(unsafe { std::ptr::read_unaligned(ptr.cast::<u32>()) })
}

#[inline(always)]
unsafe fn read_be_u64_unchecked(ptr: *const u8) -> u64 {
    u64::from_be(unsafe { std::ptr::read_unaligned(ptr.cast::<u64>()) })
}

#[inline(always)]
unsafe fn write_be_u16_unchecked(ptr: *mut u8, value: u16) {
    unsafe { std::ptr::write_unaligned(ptr.cast::<u16>(), value.to_be()) };
}

#[inline(always)]
unsafe fn write_be_u32_unchecked(ptr: *mut u8, value: u32) {
    unsafe { std::ptr::write_unaligned(ptr.cast::<u32>(), value.to_be()) };
}

#[inline(always)]
unsafe fn write_be_u64_unchecked(ptr: *mut u8, value: u64) {
    unsafe { std::ptr::write_unaligned(ptr.cast::<u64>(), value.to_be()) };
}

impl<const SYSTEM: SystemId> Mmio<SYSTEM> {
    pub fn save_state(&self, w: &mut crate::savestate::StateWriter) {
        w.bytes(&self.ram);
        w.bytes(&self.mem2);
        w.bytes(&self.efb);
        w.bytes(&self.hwr);
        w.bytes(&self.lcache);
        w.bytes(&self.ipl);
    }

    pub fn load_state(
        &mut self,
        r: &mut crate::savestate::StateReader<'_>,
    ) -> Result<(), crate::savestate::StateError> {
        r.bytes_into(&mut self.ram)?;
        r.bytes_into(&mut self.mem2)?;
        r.bytes_into(&mut self.efb)?;
        r.bytes_into(&mut self.hwr)?;
        r.bytes_into(&mut self.lcache)?;
        r.bytes_into(&mut self.ipl)?;

        self.memory_write_generation = 0;
        self.memory_page_generations.fill(0);

        #[cfg(feature = "jit")]
        {
            self.pending_icbi.clear();
            self.jit_dirty = 0;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn savestate_round_trips() {
        let mut source = Mmio::<{ crate::system::GC }>::new();
        source.ram_write_u32(0x1000, 0xDEAD_BEEF);
        let mut w = crate::savestate::StateWriter::new();
        source.save_state(&mut w);
        let bytes = w.into_inner();

        let mut target = Mmio::<{ crate::system::GC }>::new();
        let mut r = crate::savestate::StateReader::new(&bytes);
        target.load_state(&mut r).expect("state loads");
        assert_eq!(target.ram_read_u32(0x1000), 0xDEAD_BEEF);

        let mut w2 = crate::savestate::StateWriter::new();
        target.save_state(&mut w2);
        assert_eq!(bytes, w2.into_inner(), "save and load must cover the same fields in the same order");
    }

    #[test]
    fn is_mapped_covers_ipl_rom() {
        let mut mmio = Mmio::<{ crate::system::GC }>::new();
        assert!(!mmio.is_mapped(0xFFF0_0100, 4));
        mmio.ipl = vec![0; 0x20_0000];
        assert!(mmio.is_mapped(0xFFF0_0100, 4), "IPL reset vector must be mapped");
        assert!(mmio.is_mapped(0xFFF0_0400, 4), "ISI vector must be mapped");
        assert!(!mmio.is_mapped(0xFFF0_0000, 0x20_0001), "reads past the IPL must fault");
        assert!(mmio.is_mapped(0x0840_0000, 4), "EFB depth reads must be mapped");
    }

    #[test]
    fn wii_hollywood_mirrors_do_not_alias_ipc() {
        use crate::system::System;

        let mmio = Mmio::<{ WII }>::new();
        assert!(mmio.is_mapped(IPC_BASE, 4), "IPC registers must be mapped");
        assert!(mmio.is_mapped(IPC_ALIAS_BASE, 4), "IPC alias must be mapped");
        assert!(mmio.is_mapped(HOLLYWOOD_COMPAT_BASE, 4));
        assert!(mmio.is_mapped(0x0D00_6000, 0x1000), "DI/SI/EXI/AI mirror must be mapped");
        assert!(!mmio.is_mapped(HW_HOLLYWOOD_END + 1, 4));

        // Only the DI/SI/EXI/AI window is a mirror of Flipper registers.
        assert_eq!(System::<{ WII }>::reroute_hollywood_mirrors(IPC_BASE), IPC_BASE);
        assert_eq!(System::<{ WII }>::reroute_hollywood_mirrors(IPC_ALIAS_BASE), IPC_BASE);
        assert_eq!(System::<{ WII }>::reroute_hollywood_mirrors(0x0D00_6000), 0x0C00_6000);
        assert_eq!(System::<{ WII }>::reroute_hollywood_mirrors(0x0D00_6FFF), 0x0C00_6FFF);
    }
}
