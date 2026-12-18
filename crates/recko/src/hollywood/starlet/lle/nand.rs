mod filesystem;

use super::bus::Memory;
use super::regs::{NAND_ADDR0, NAND_ADDR1, NAND_CONFIG, NAND_CTRL, NAND_DATABUF, NAND_ECCBUF, NandCtrl};
use super::scheduler::{Event, STEPS_PER_MICROSECOND, Scheduler};
use crate::system::SystemId;
use crate::vfs::File;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

const PAGE_SIZE: usize = 0x800;
const SPARE_SIZE: usize = 0x40;
const RAW_PAGE_SIZE: usize = PAGE_SIZE + SPARE_SIZE;
const PAGES_PER_BLOCK: u32 = 64;
const COMMAND_SETUP_DELAY_STEPS: u64 = 1;
const READ_DELAY_STEPS: u64 = 25 * STEPS_PER_MICROSECOND;
const PROGRAM_DELAY_STEPS: u64 = 200 * STEPS_PER_MICROSECOND;
const ERASE_DELAY_STEPS: u64 = 1_500 * STEPS_PER_MICROSECOND;
const RESET_DELAY_STEPS: u64 = 5 * STEPS_PER_MICROSECOND;

const HW_ECC_OFFSET: u32 = 0x40;
const SPARE_ECC_OFFSET: usize = 0x30;

const CMD_READ_START: u8 = 0x30;
const CMD_PROGRAM: u8 = 0x80;
const CMD_PROGRAM_COLUMN: u8 = 0x85;
const CMD_PROGRAM_CONFIRM: u8 = 0x10;
const CMD_ERASE: u8 = 0x60;
const CMD_ERASE_CONFIRM: u8 = 0xD0;
const CMD_STATUS: u8 = 0x70;
const CMD_READ_ID: u8 = 0x90;
const CMD_RESET: u8 = 0xFF;
const STATUS_READY: u8 = 0xE0;

const MAKER_ID: u8 = 0xEC;
const DEVICE_ID: u8 = 0xDC;

const CHIP_ID: [u8; 64] = {
    let mut id = [0x69; 64];
    id[0] = MAKER_ID;
    id[1] = DEVICE_ID;
    id
};

pub(super) struct Nand {
    file: File,
    read_only: bool,
    pages: BTreeMap<u32, Vec<u8>>,
    program: Option<(u32, Vec<u8>)>,
    erase: Option<u32>,

    ctrl: NandCtrl,
    config: u32,
    addr0: u32,
    addr1: u32,
    databuf: u32,
    eccbuf: u32,
}

impl Nand {
    pub(super) fn new(file: File, read_only: bool) -> Self {
        Self {
            file,
            read_only,
            pages: BTreeMap::new(),
            program: None,
            erase: None,

            ctrl: NandCtrl::zeroed(),
            config: 0,
            addr0: 0,
            addr1: 0,
            databuf: 0,
            eccbuf: 0,
        }
    }

    pub(super) fn read(&self, offset: u32) -> u32 {
        match offset {
            NAND_CTRL => self.ctrl.raw(),
            NAND_CONFIG => self.config,
            NAND_ADDR0 => self.addr0,
            NAND_ADDR1 => self.addr1,
            NAND_DATABUF => self.databuf,
            NAND_ECCBUF => self.eccbuf,
            _ => 0,
        }
    }

    pub(super) fn write<const SYSTEM: SystemId>(
        &mut self,
        offset: u32,
        value: u32,
        scheduler: &mut Scheduler,
        memory: &mut Memory<SYSTEM>,
    ) {
        match offset {
            NAND_CTRL => {
                // Error is controller status, not a writable command flag.
                self.ctrl = NandCtrl::from_raw(value).with_error(self.ctrl.error());
                if self.ctrl.exec() {
                    if scheduler.is_scheduled(Event::NandCompletion) {
                        tracing::error!("NAND command submitted while busy; ignoring");
                        self.ctrl.set_exec(false);
                        return;
                    }
                    self.execute(memory);
                    scheduler.schedule_in(command_delay_steps(self.ctrl.command()), Event::NandCompletion);
                }
            }
            NAND_CONFIG => self.config = value,
            NAND_ADDR0 => self.addr0 = value,
            NAND_ADDR1 => self.addr1 = value,
            NAND_DATABUF => self.databuf = value,
            NAND_ECCBUF => self.eccbuf = value,
            _ => tracing::error!(offset, value = format!("{value:08X}"), "unhandled NAND register write"),
        }
    }

    pub(super) fn complete(&mut self) -> bool {
        self.ctrl.set_exec(false);
        self.ctrl.irq()
    }

    fn execute<const SYSTEM: SystemId>(&mut self, memory: &mut Memory<SYSTEM>) {
        let command = self.ctrl.command();
        let len = self.ctrl.len() as usize;

        tracing::debug!(
            command = format!("{command:02X}"),
            page = self.addr1,
            column = self.addr0,
            len,
            "NAND command"
        );

        match command {
            CMD_RESET => {
                self.program = None;
                self.erase = None;
                tracing::info!("NAND_Reset()");
            }
            CMD_PROGRAM => {
                self.program = Some((self.addr1, vec![0xFF; RAW_PAGE_SIZE]));
                self.program_column(memory, len);
            }
            CMD_PROGRAM_COLUMN => self.program_column(memory, len),
            CMD_PROGRAM_CONFIRM => {
                let Some((page, data)) = self.program.take() else {
                    tracing::error!("NAND program confirm without page setup");
                    self.ctrl.set_error(true);
                    return;
                };
                let mut stored = self.read_page(page, 0, RAW_PAGE_SIZE);
                for (byte, programmed) in stored.iter_mut().zip(data) {
                    *byte &= programmed;
                }
                self.store_page(page, stored);
            }
            CMD_ERASE => self.erase = Some(self.addr1 / PAGES_PER_BLOCK * PAGES_PER_BLOCK),
            CMD_ERASE_CONFIRM => {
                let Some(first) = self.erase.take() else {
                    tracing::error!("NAND erase confirm without block setup");
                    self.ctrl.set_error(true);
                    return;
                };
                for page in first..first + PAGES_PER_BLOCK {
                    self.store_page(page, vec![0xFF; RAW_PAGE_SIZE]);
                }
            }
            CMD_READ_START => tracing::info!(
                "NAND_ReadPage(page={:#X}, column={:#X}, len={:#X}, data={:#010X}, spare={:#010X}, ecc={})",
                self.addr1,
                self.addr0,
                len,
                self.databuf,
                self.eccbuf,
                self.ctrl.ecc()
            ),
            CMD_STATUS => tracing::info!("NAND_ReadStatus()"),
            CMD_READ_ID => tracing::info!("NAND_ReadId()"),
            _ => {}
        }

        if self.ctrl.read() && len > 0 {
            let data = match command {
                CMD_STATUS => vec![STATUS_READY; len],
                CMD_READ_ID => {
                    if self.addr0 != 0 {
                        tracing::error!(addr = format!("{:#X}", self.addr0), "unsupported NAND Read ID address");
                    }
                    CHIP_ID
                        .get(..len)
                        .map(<[u8]>::to_vec)
                        .unwrap_or_else(|| {
                            tracing::error!(len = format!("{len:#X}"), "unsupported NAND Read ID length");
                            vec![0xFF; len]
                        })
                }
                CMD_READ_START => self.read_page(self.addr1, self.addr0, len),
                _ => {
                    tracing::error!(command = format!("{command:#04X}"), len, "unsupported NAND read command");
                    vec![0xFF; len]
                }
            };

            let (page, spare) = data.split_at(len.min(PAGE_SIZE));
            memory.write(self.databuf, page);

            if !spare.is_empty() {
                memory.write(self.eccbuf, spare);
            }

            if self.ctrl.ecc() && spare.len() == SPARE_SIZE {
                memory.write(self.eccbuf ^ HW_ECC_OFFSET, &spare[SPARE_ECC_OFFSET..]);
            }
        }
    }

    fn program_column<const SYSTEM: SystemId>(&mut self, memory: &mut Memory<SYSTEM>, len: usize) {
        if !self.ctrl.write() {
            tracing::error!(ctrl = format!("{:#010X}", self.ctrl.raw()), "NAND program without write flag");
            return;
        }
        let Some((_, data)) = self.program.as_mut() else {
            tracing::error!("NAND column program without page setup");
            return;
        };
        let column = self.addr0 as usize;
        let Some(end) = column.checked_add(len) else {
            tracing::error!(column = format!("{column:#X}"), len, "NAND program range overflow");
            return;
        };
        if end > data.len() {
            tracing::error!(column = format!("{column:#X}"), len, "NAND program exceeds page");
            return;
        }
        let count = len.min(PAGE_SIZE);
        data[column..column + count].copy_from_slice(&memory.read(self.databuf, count));
        if len > count {
            data[column + count..end].copy_from_slice(&memory.read(self.eccbuf, len - count));
        }
    }

    fn store_page(&mut self, page: u32, data: Vec<u8>) {
        if self.read_only {
            self.pages.insert(page, data);
            return;
        }

        let offset = page as u64 * RAW_PAGE_SIZE as u64;
        let size = match self.file.metadata() {
            Ok(metadata) => metadata.len(),
            Err(err) => {
                tracing::error!(%err, "failed to read NAND image size");
                return;
            }
        };
        if offset.saturating_add(data.len() as u64) > size {
            tracing::error!(page = format!("{page:#X}"), "NAND write exceeds image");
            return;
        }
        if let Err(err) = self
            .file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.write_all(&data))
        {
            tracing::error!(page = format!("{page:#X}"), %err, "NAND write failed");
        }
    }

    fn read_page(&mut self, page: u32, column: u32, len: usize) -> Vec<u8> {
        if let Some(data) = self.pages.get(&page) {
            let start = (column as usize).min(data.len());
            let end = start.saturating_add(len).min(data.len());
            let mut out = vec![0xFF; len];
            out[..end - start].copy_from_slice(&data[start..end]);
            return out;
        }
        let mut data = vec![0xFF; len];
        let offset = page as u64 * RAW_PAGE_SIZE as u64 + column as u64;

        if let Err(err) = self
            .file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.read_exact(&mut data))
        {
            tracing::error!(page, column, %err, "NAND read failed");
        }

        data
    }
}

fn command_delay_steps(command: u8) -> u64 {
    match command {
        CMD_READ_START => READ_DELAY_STEPS,
        CMD_PROGRAM_CONFIRM => PROGRAM_DELAY_STEPS,
        CMD_ERASE_CONFIRM => ERASE_DELAY_STEPS,
        CMD_RESET => RESET_DELAY_STEPS,
        _ => COMMAND_SETUP_DELAY_STEPS,
    }
}
