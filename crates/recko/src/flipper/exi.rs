pub mod device;
pub mod macronix;
pub mod memcard;
pub mod regs;

use crate::flipper::exi::regs::TransferType;
use crate::mmio::traits::MmioRegister;
use crate::system::{System, SystemId};

const DEVICE_STATE_CAPACITY: usize = 256;
const BROADWAY_BASE: u32 = regs::Channel0Status::ADDR;

pub struct ExternalInterface {
    // Channel 0
    pub ch0_csr: regs::Channel0Status,
    pub ch0_mar: regs::Channel0DmaAddress,
    pub ch0_length: regs::Channel0DmaLength,
    pub ch0_cr: regs::Channel0Control,
    pub ch0_data: regs::Channel0Data,
    // Channel 1
    pub ch1_csr: regs::Channel1Status,
    pub ch1_mar: regs::Channel1DmaAddress,
    pub ch1_length: regs::Channel1DmaLength,
    pub ch1_cr: regs::Channel1Control,
    pub ch1_data: regs::Channel1Data,
    // Channel 2
    pub ch2_csr: regs::Channel2Status,
    pub ch2_mar: regs::Channel2DmaAddress,
    pub ch2_length: regs::Channel2DmaLength,
    pub ch2_cr: regs::Channel2Control,
    pub ch2_data: regs::Channel2Data,
    // Devices: [channel][device_slot], 3 channels x 3 slots
    devices: [[Option<Box<dyn device::ExiDevice>>; 3]; 3],
    prev_cs: [u8; 3],
}

impl ExternalInterface {
    pub(crate) fn read_starlet(&self, offset: u32) -> u32 {
        match BROADWAY_BASE + offset {
            regs::Channel1Control::ADDR => self.ch1_cr.raw(),
            regs::Channel1Data::ADDR => self.ch1_data.raw(),
            _ => {
                tracing::error!(offset = format!("{offset:#04X}"), "Starlet EXI read of an unsupported register");
                0
            }
        }
    }

    pub(crate) fn write_starlet<const SYSTEM: SystemId>(&mut self, offset: u32, value: u32) {
        match BROADWAY_BASE + offset {
            regs::Channel0Status::ADDR => {
                let value = regs::Channel0Status::from_raw(value);
                regs::write_csr(&mut self.ch0_csr, value);
                self.select_immediate_device::<0>(value.chip_select());
            }
            regs::Channel1Status::ADDR => {
                let value = regs::Channel1Status::from_raw(value);
                regs::write_csr(&mut self.ch1_csr, value);
                self.select_immediate_device::<1>(value.chip_select());
            }
            regs::Channel2Status::ADDR => {
                let value = regs::Channel2Status::from_raw(value);
                regs::write_csr(&mut self.ch2_csr, value);
                self.select_immediate_device::<2>(value.chip_select());
            }
            regs::Channel1Data::ADDR => self.ch1_data = regs::Channel1Data::from_raw(value),
            regs::Channel1Control::ADDR => {
                let value = regs::Channel1Control::from_raw(value);
                let was_started = self.ch1_cr.transfer_start();
                self.ch1_cr = value;

                if value.transfer_start() && !was_started {
                    if value.dma_mode() {
                        tracing::error!(offset = format!("{offset:#04X}"), "Starlet EXI DMA is unsupported");
                        self.ch1_cr.set_transfer_start(false);
                        return;
                    }

                    self.start_immediate_transfer::<1, SYSTEM>();
                }
            }
            _ => tracing::error!(
                offset = format!("{offset:#04X}"),
                value = format!("{value:#010X}"),
                "Starlet EXI write to an unsupported register"
            ),
        }
    }

    fn select_immediate_device<const CHANNEL: usize>(&mut self, chip_select: u8) {
        assert!(
            self.select_device::<CHANNEL>(chip_select).is_none(),
            "Starlet EXI delayed command on channel {CHANNEL}"
        );
    }

    fn select_device<const CHANNEL: usize>(&mut self, new_cs: u8) -> Option<u64> {
        let prev = self.prev_cs[CHANNEL];
        self.prev_cs[CHANNEL] = new_cs;

        if new_cs != prev {
            // Deselect whatever was selected first, even on a direct chip
            // select switch: a card commits erase/program work only there.
            let delay = if let Some(slot) = Self::cs_to_slot(prev) {
                self.devices[CHANNEL][slot]
                    .as_mut()
                    .and_then(|d| d.on_deselect())
            } else {
                None
            };
            if new_cs != 0
                && let Some(slot) = Self::cs_to_slot(new_cs)
                && let Some(device) = &mut self.devices[CHANNEL][slot]
            {
                device.on_select();
            }
            return delay;
        }
        None
    }

    pub fn new() -> Self {
        ExternalInterface {
            ch0_csr: regs::Channel0Status::from_raw(0),
            ch0_mar: regs::Channel0DmaAddress::from_raw(0),
            ch0_length: regs::Channel0DmaLength::from_raw(0),
            ch0_cr: regs::Channel0Control::from_raw(0),
            ch0_data: regs::Channel0Data::from_raw(0),
            ch1_csr: regs::Channel1Status::from_raw(0),
            ch1_mar: regs::Channel1DmaAddress::from_raw(0),
            ch1_length: regs::Channel1DmaLength::from_raw(0),
            ch1_cr: regs::Channel1Control::from_raw(0),
            ch1_data: regs::Channel1Data::from_raw(0),
            ch2_csr: regs::Channel2Status::from_raw(0),
            ch2_mar: regs::Channel2DmaAddress::from_raw(0),
            ch2_length: regs::Channel2DmaLength::from_raw(0),
            ch2_cr: regs::Channel2Control::from_raw(0),
            ch2_data: regs::Channel2Data::from_raw(0),
            devices: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            prev_cs: [0; 3],
        }
    }

    pub fn dummy() -> Self {
        let mut exi = Self::new();
        for ch in 0..3 {
            for slot in 0..3 {
                exi.attach_device(ch, slot, Box::new(device::ExiDummy));
            }
        }
        exi
    }

    pub fn attach_device(&mut self, channel: usize, slot: usize, device: Box<dyn device::ExiDevice>) {
        self.devices[channel][slot] = Some(device);
    }

    /// Decode chip_select field to device slot index (0, 1, or 2)
    fn cs_to_slot(cs: u8) -> Option<usize> {
        match cs {
            0b001 => Some(0),
            0b010 => Some(1),
            0b100 => Some(2),
            _ => None,
        }
    }

    pub fn device_connected(&self, channel: usize) -> bool {
        self.devices[channel][0].as_ref().is_some_and(|d| d.connected())
    }

    pub fn macronix_mut(&mut self) -> Option<&mut macronix::ExiMacronix> {
        self.devices[macronix::ExiMacronix::CHANNEL][macronix::ExiMacronix::DEVICE]
            .as_mut()
            .and_then(|d| d.as_any_mut())
            .and_then(|any| any.downcast_mut::<macronix::ExiMacronix>())
    }

    #[inline(always)]
    pub fn interrupt_active(&self) -> bool {
        Self::channel_interrupt_active(&self.ch0_csr)
            || Self::channel_interrupt_active(&self.ch1_csr)
            || Self::channel_interrupt_active(&self.ch2_csr)
    }

    #[inline(always)]
    fn channel_interrupt_active(csr: &impl regs::ChannelStatus) -> bool {
        (csr.exi_interrupt() && csr.exi_interrupt_mask())
            || (csr.tc_interrupt() && csr.tc_interrupt_mask())
            || (csr.ext_interrupt() && csr.ext_interrupt_mask())
    }

    #[inline(always)]
    pub fn start_immediate_transfer<const CHANNEL: usize, const SYSTEM: SystemId>(&mut self) {
        let (transfer_type, transfer_length, chip_select, mut bytes) = match CHANNEL {
            0 => (
                self.ch0_cr.transfer_type(),
                self.ch0_cr.transfer_length(),
                self.ch0_csr.chip_select(),
                self.ch0_data.raw().to_be_bytes(),
            ),
            1 => (
                self.ch1_cr.transfer_type(),
                self.ch1_cr.transfer_length(),
                self.ch1_csr.chip_select(),
                self.ch1_data.raw().to_be_bytes(),
            ),
            2 => (
                self.ch2_cr.transfer_type(),
                self.ch2_cr.transfer_length(),
                self.ch2_csr.chip_select(),
                self.ch2_data.raw().to_be_bytes(),
            ),
            _ => unreachable!(),
        };

        let slot = match Self::cs_to_slot(chip_select) {
            Some(s) => s,
            None => {
                tracing::warn!(
                    channel = CHANNEL,
                    cs = chip_select,
                    "EXI immediate transfer with no/invalid chip select"
                );
                self.finish_transfer::<CHANNEL>();
                return;
            }
        };

        let size = (transfer_length as usize) + 1;

        if let Some(device) = &mut self.devices[CHANNEL][slot] {
            if device.is_stub() && SYSTEM == crate::system::GC {
                tracing::warn!(
                    channel = CHANNEL,
                    slot,
                    ?transfer_type,
                    size,
                    "EXI immediate transfer to unimplemented device"
                );
            }

            for i in 0..size {
                if transfer_type == TransferType::Read {
                    bytes[i] = 0;
                }
                device.transfer_byte(&mut bytes[i]);
            }
        } else {
            if SYSTEM == crate::system::GC {
                tracing::warn!(
                    channel = CHANNEL,
                    slot,
                    ?transfer_type,
                    size,
                    "EXI immediate transfer to empty slot"
                );
            }

            bytes[..size].fill(0);
        }

        self.set_data::<CHANNEL>(u32::from_be_bytes(bytes));
        self.finish_transfer::<CHANNEL>();
    }

    #[inline(always)]
    fn set_data<const CHANNEL: usize>(&mut self, val: u32) {
        match CHANNEL {
            0 => self.ch0_data = regs::Channel0Data::from_raw(val),
            1 => self.ch1_data = regs::Channel1Data::from_raw(val),
            2 => self.ch2_data = regs::Channel2Data::from_raw(val),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn set_exi_interrupt<const CHANNEL: usize>(&mut self, val: bool) {
        match CHANNEL {
            0 => self.ch0_csr.set_exi_interrupt(val),
            1 => self.ch1_csr.set_exi_interrupt(val),
            2 => self.ch2_csr.set_exi_interrupt(val),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn finish_transfer<const CHANNEL: usize>(&mut self) {
        match CHANNEL {
            0 => {
                self.ch0_cr.set_transfer_start(false);
                self.ch0_csr.set_tc_interrupt(true);
            }
            1 => {
                self.ch1_cr.set_transfer_start(false);
                self.ch1_csr.set_tc_interrupt(true);
            }
            2 => {
                self.ch2_cr.set_transfer_start(false);
                self.ch2_csr.set_tc_interrupt(true);
            }
            _ => unreachable!(),
        }
    }
}

crate::mmio_device_dispatch! {
    read = exi_read,
    write = exi_write,
    registers = [
        regs::Channel0Status,
        regs::Channel0DmaAddress,
        regs::Channel0DmaLength,
        regs::Channel0Control,
        regs::Channel0Data,
        regs::Channel1Status,
        regs::Channel1DmaAddress,
        regs::Channel1DmaLength,
        regs::Channel1Control,
        regs::Channel1Data,
        regs::Channel2Status,
        regs::Channel2DmaAddress,
        regs::Channel2DmaLength,
        regs::Channel2Control,
        regs::Channel2Data,
    ],
}

#[inline(always)]
pub fn refresh_interrupts<const SYSTEM: SystemId>(sys: &mut System<SYSTEM>) {
    use crate::flipper::pi::InterruptFlag;

    if sys.exi.interrupt_active() {
        sys.pi.assert_interrupt(InterruptFlag::Exi);
    } else {
        sys.pi.clear_interrupt(InterruptFlag::Exi);
    }
}

#[inline(always)]
pub fn on_chip_select_written<const CHANNEL: usize, const SYSTEM: SystemId>(sys: &mut System<SYSTEM>, new_cs: u8) {
    if CHANNEL == macronix::ExiMacronix::CHANNEL
        && ExternalInterface::cs_to_slot(new_cs) == Some(macronix::ExiMacronix::DEVICE)
        && sys.exi.prev_cs[CHANNEL] != new_cs
        && let Some(rtc) = sys.exi.macronix_mut()
    {
        rtc.update_clock(sys.scheduler.cycles / crate::scheduler::cpu_clock(SYSTEM));
    }

    if let Some(delay) = sys.exi.select_device::<CHANNEL>(new_cs) {
        sys.scheduler
            .schedule_in(delay, crate::scheduler::Handler::memcard_cmd_done(CHANNEL));
    }
}

pub(crate) fn memcard_cmd_done<const CHANNEL: usize, const SYSTEM: SystemId>(sys: &mut System<SYSTEM>) {
    let raise = sys.exi.devices[CHANNEL][0]
        .as_mut()
        .is_some_and(|d| d.complete_command());

    if raise {
        sys.exi.set_exi_interrupt::<CHANNEL>(true);
    }

    self::refresh_interrupts(sys);
}

#[inline(always)]
pub fn run_dma<const CHANNEL: usize, const SYSTEM: SystemId>(sys: &mut System<SYSTEM>) {
    let (cs, transfer_type, address, length) = match CHANNEL {
        0 => (
            sys.exi.ch0_csr.chip_select(),
            sys.exi.ch0_cr.transfer_type(),
            sys.exi.ch0_mar.address() << 5,
            sys.exi.ch0_length.length() << 5,
        ),
        1 => (
            sys.exi.ch1_csr.chip_select(),
            sys.exi.ch1_cr.transfer_type(),
            sys.exi.ch1_mar.address() << 5,
            sys.exi.ch1_length.length() << 5,
        ),
        2 => (
            sys.exi.ch2_csr.chip_select(),
            sys.exi.ch2_cr.transfer_type(),
            sys.exi.ch2_mar.address() << 5,
            sys.exi.ch2_length.length() << 5,
        ),
        _ => unreachable!(),
    };

    let address = crate::mmio::virt_to_phys(address);

    tracing::debug!(
        channel = CHANNEL,
        cs,
        ?transfer_type,
        address = format!("{:08X}", address),
        length,
        "EXI DMA transfer"
    );

    let slot = match ExternalInterface::cs_to_slot(cs) {
        Some(s) => s,
        None => {
            tracing::warn!(channel = CHANNEL, cs, "EXI DMA transfer with no/invalid chip select");
            sys.exi.finish_transfer::<CHANNEL>();
            return;
        }
    };

    if let Some(device) = &mut sys.exi.devices[CHANNEL][slot] {
        let stub = device.is_stub();

        match transfer_type {
            TransferType::Read => {
                if stub && SYSTEM == crate::system::GC {
                    tracing::warn!(
                        channel = CHANNEL,
                        slot,
                        length,
                        "EXI DMA read from unimplemented device"
                    );
                }

                match sys.mmio.phys_slice_mut_checked(address, length as usize) {
                    Some(buf) => {
                        device.dma_read(buf);
                        #[cfg(feature = "jit")]
                        sys.mmio.queue_icbi_for_range(address, length);
                    }
                    None => tracing::warn!(
                        channel = CHANNEL,
                        address = format!("{address:#010X}"),
                        length,
                        "EXI DMA read window unmapped"
                    ),
                }
            }
            TransferType::Write => {
                if stub && SYSTEM == crate::system::GC {
                    tracing::error!(
                        channel = CHANNEL,
                        slot,
                        length,
                        "EXI DMA write to unimplemented device (data dropped)"
                    );
                }

                match sys.mmio.phys_slice_checked(address, length as usize) {
                    Some(buf) => device.dma_write(buf),
                    None => tracing::warn!(
                        channel = CHANNEL,
                        address = format!("{address:#010X}"),
                        length,
                        "EXI DMA write window unmapped"
                    ),
                }
            }
            TransferType::ReadAndWrite | TransferType::Reserved => {
                tracing::error!(
                    channel = CHANNEL,
                    cs,
                    "EXI DMA transfer with invalid/unimplemented transfer type"
                );
            }
        }
    } else if SYSTEM == crate::system::GC {
        tracing::warn!(channel = CHANNEL, slot, ?transfer_type, length, "EXI DMA to empty slot");
    }

    sys.exi.finish_transfer::<CHANNEL>();
}

impl ExternalInterface {
    pub fn save_state(&mut self, w: &mut crate::savestate::StateWriter) {
        w.pod(&self.ch0_csr);
        w.pod(&self.ch0_mar);
        w.pod(&self.ch0_length);
        w.pod(&self.ch0_cr);
        w.pod(&self.ch0_data);
        w.pod(&self.ch1_csr);
        w.pod(&self.ch1_mar);
        w.pod(&self.ch1_length);
        w.pod(&self.ch1_cr);
        w.pod(&self.ch1_data);
        w.pod(&self.ch2_csr);
        w.pod(&self.ch2_mar);
        w.pod(&self.ch2_length);
        w.pod(&self.ch2_cr);
        w.pod(&self.ch2_data);
        w.pod(&self.prev_cs);

        for device in self.devices.iter_mut().flatten() {
            match device {
                Some(device) => {
                    w.bool(true);

                    let mut inner = crate::savestate::StateWriter::with_capacity(DEVICE_STATE_CAPACITY);
                    device.save_state(&mut inner);
                    let payload = inner.into_inner();
                    let mut framed = Vec::with_capacity(payload.len() + 6);
                    framed.extend_from_slice(&crate::savestate::DEVICE_PAYLOAD_MAGIC.to_le_bytes());
                    framed.extend_from_slice(&crate::savestate::DEVICE_PAYLOAD_VERSION.to_le_bytes());
                    framed.extend_from_slice(&payload);
                    w.bytes(&framed);
                }
                None => w.bool(false),
            }
        }
    }

    pub fn load_state(
        &mut self,
        r: &mut crate::savestate::StateReader<'_>,
    ) -> Result<(), crate::savestate::StateError> {
        self.ch0_csr = r.pod()?;
        self.ch0_mar = r.pod()?;
        self.ch0_length = r.pod()?;
        self.ch0_cr = r.pod()?;
        self.ch0_data = r.pod()?;
        self.ch1_csr = r.pod()?;
        self.ch1_mar = r.pod()?;
        self.ch1_length = r.pod()?;
        self.ch1_cr = r.pod()?;
        self.ch1_data = r.pod()?;
        self.ch2_csr = r.pod()?;
        self.ch2_mar = r.pod()?;
        self.ch2_length = r.pod()?;
        self.ch2_cr = r.pod()?;
        self.ch2_data = r.pod()?;
        self.prev_cs = r.pod()?;

        for device in self.devices.iter_mut().flatten() {
            let present = r.bool()?;
            if present != device.is_some() {
                return Err(crate::savestate::StateError::Corrupt(
                    "EXI device topology mismatch (different boot configuration?)",
                ));
            }

            if let Some(device) = device {
                let payload = r.bytes()?;
                let body = if payload.len() >= 6
                    && payload[..4] == crate::savestate::DEVICE_PAYLOAD_MAGIC.to_le_bytes()
                {
                    let version = u16::from_le_bytes([payload[4], payload[5]]);
                    if version != crate::savestate::DEVICE_PAYLOAD_VERSION {
                        return Err(crate::savestate::StateError::Corrupt(
                            "unsupported EXI device payload version",
                        ));
                    }
                    &payload[6..]
                } else {
                    payload
                };
                let mut inner = crate::savestate::StateReader::new(body);
                device.load_state(&mut inner)?;
                if inner.remaining() != 0 {
                    return Err(crate::savestate::StateError::Corrupt(
                        "EXI device payload not fully consumed",
                    ));
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PayloadDevice {
        consume: bool,
        byte: u8,
    }

    impl device::ExiDevice for PayloadDevice {
        fn transfer_byte(&mut self, byte: &mut u8) {
            *byte = 0;
        }

        fn connected(&self) -> bool {
            true
        }

        fn save_state(&mut self, w: &mut crate::savestate::StateWriter) {
            w.u8(self.byte);
        }

        fn load_state(
            &mut self,
            r: &mut crate::savestate::StateReader<'_>,
        ) -> Result<(), crate::savestate::StateError> {
            if self.consume {
                self.byte = r.u8()?;
            }
            Ok(())
        }
    }

    fn saved(device: PayloadDevice) -> Vec<u8> {
        let mut exi = ExternalInterface::new();
        exi.attach_device(0, 0, Box::new(device));
        let mut w = crate::savestate::StateWriter::new();
        exi.save_state(&mut w);
        w.into_inner()
    }

    fn loaded(bytes: &[u8], device: PayloadDevice) -> Result<(), crate::savestate::StateError> {
        let mut exi = ExternalInterface::new();
        exi.attach_device(0, 0, Box::new(device));
        let mut r = crate::savestate::StateReader::new(bytes);
        exi.load_state(&mut r)
    }

    #[test]
    fn savestate_round_trips() {
        let mut source = ExternalInterface::new();
        let mut w = crate::savestate::StateWriter::new();
        source.save_state(&mut w);
        let bytes = w.into_inner();

        let mut target = ExternalInterface::new();
        let mut r = crate::savestate::StateReader::new(&bytes);
        target.load_state(&mut r).expect("state loads");

        let mut w2 = crate::savestate::StateWriter::new();
        target.save_state(&mut w2);
        assert_eq!(bytes, w2.into_inner(), "save and load must cover the same fields in the same order");
    }

    #[test]
    fn matching_device_payload_round_trips() {
        let bytes = saved(PayloadDevice { consume: true, byte: 42 });
        loaded(&bytes, PayloadDevice { consume: true, byte: 0 }).expect("payload round trips");
    }

    #[test]
    fn unconsumed_device_payload_is_rejected() {
        let bytes = saved(PayloadDevice { consume: true, byte: 42 });
        let err = loaded(&bytes, PayloadDevice { consume: false, byte: 0 }).expect_err("payload must be consumed");
        assert!(matches!(err, crate::savestate::StateError::Corrupt(_)));
    }

    fn strip_envelope(bytes: &[u8], version: u16) -> Vec<u8> {
        let magic = crate::savestate::DEVICE_PAYLOAD_MAGIC.to_le_bytes();
        let pos = bytes.windows(4).position(|w| w == magic).expect("envelope present");
        let len_pos = pos - 8;
        let len = u64::from_le_bytes(bytes[len_pos..pos].try_into().unwrap());
        let mut legacy = bytes.to_vec();
        legacy.drain(pos..pos + 6);
        if version == crate::savestate::DEVICE_PAYLOAD_VERSION {
            legacy[len_pos..pos].copy_from_slice(&(len - 6).to_le_bytes());
        } else {
            legacy.splice(pos..pos, version.to_le_bytes());
            legacy[len_pos..pos].copy_from_slice(&(len - 4).to_le_bytes());
        }
        legacy
    }

    #[test]
    fn legacy_payload_without_envelope_loads() {
        let bytes = saved(PayloadDevice { consume: true, byte: 42 });
        let legacy = strip_envelope(&bytes, crate::savestate::DEVICE_PAYLOAD_VERSION);
        loaded(&legacy, PayloadDevice { consume: true, byte: 0 }).expect("legacy payload loads");
    }

    #[test]
    fn unknown_payload_version_is_rejected() {
        let bytes = saved(PayloadDevice { consume: true, byte: 42 });
        let future = strip_envelope(&bytes, crate::savestate::DEVICE_PAYLOAD_VERSION + 1);
        let err = loaded(&future, PayloadDevice { consume: true, byte: 0 }).expect_err("version must be checked");
        assert!(matches!(err, crate::savestate::StateError::Corrupt(_)));
    }

    #[test]
    fn missing_device_is_rejected() {
        let bytes = saved(PayloadDevice { consume: true, byte: 42 });
        let mut exi = ExternalInterface::new();
        let mut r = crate::savestate::StateReader::new(&bytes);
        assert!(matches!(
            exi.load_state(&mut r),
            Err(crate::savestate::StateError::Corrupt(_))
        ));
    }
}
