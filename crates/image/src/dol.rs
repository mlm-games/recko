use crate::{Executable, Section};

const HEADER_SIZE: usize = 0x100;

pub struct Dol {
    raw: Vec<u8>,
    text_sections: Vec<Section>,
    data_sections: Vec<Section>,
    bss_start: u32,
    bss_size: u32,
    entry_point: u32,
}

impl Dol {
    pub fn parse(data: Vec<u8>) -> Self {
        if data.len() < HEADER_SIZE {
            tracing::error!(len = data.len(), "DOL shorter than its header");
        }

        let word = |offset: usize| -> u32 {
            data.get(offset..offset + 4)
                .and_then(|bytes| bytes.try_into().ok())
                .map_or(0, u32::from_be_bytes)
        };
        let len = data.len() as u64;

        let mut text_sections = Vec::new();
        for i in 0..=6 {
            let offset = word(i * 4);
            let vaddr = word(0x48 + i * 4);
            let size = word(0x90 + i * 4);

            if size == 0 {
                continue;
            }
            if u64::from(offset) + u64::from(size) > len {
                tracing::warn!(section = i, offset, size, "DOL text section outside the file");
                continue;
            }

            text_sections.push(Section { offset, vaddr, size });
        }

        let mut data_sections = Vec::new();
        for i in 0..=10 {
            let offset = word(0x1C + i * 4);
            let vaddr = word(0x64 + i * 4);
            let size = word(0xAC + i * 4);

            if size == 0 {
                continue;
            }
            if u64::from(offset) + u64::from(size) > len {
                tracing::warn!(section = i, offset, size, "DOL data section outside the file");
                continue;
            }

            data_sections.push(Section { offset, vaddr, size });
        }

        let bss_start = word(0xD8);
        let bss_size = word(0xDC);
        let entry_point = word(0xE0);

        Dol {
            raw: data,
            text_sections,
            data_sections,
            bss_start,
            bss_size,
            entry_point,
        }
    }
}

impl Dol {
    pub fn size(&self) -> usize {
        self.text_sections
            .iter()
            .chain(self.data_sections.iter())
            .map(|s| (u64::from(s.offset) + u64::from(s.size)).min(usize::MAX as u64))
            .max()
            .unwrap_or(0) as usize
    }
}

impl Executable for Dol {
    fn text_sections(&self) -> &[Section] {
        &self.text_sections
    }

    fn data_sections(&self) -> &[Section] {
        &self.data_sections
    }

    fn bss(&self) -> (u32, u32) {
        (self.bss_start, self.bss_size)
    }

    fn entry_point(&self) -> u32 {
        self.entry_point
    }

    fn data(&self) -> &[u8] {
        &self.raw
    }
}
