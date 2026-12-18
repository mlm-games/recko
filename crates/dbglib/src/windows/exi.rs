use recko::flipper::exi::ExternalInterface;
use repose_core::{AlignItems, Dp, FontWeight, Modifier, Sp, View};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextStyle, ViewExt};

use super::{empty, fixed, flag, separator, vscroll_fill};

fn chip_select_str(cs: u8) -> &'static str {
    match cs {
        0b001 => "slot 0",
        0b010 => "slot 1",
        0b100 => "slot 2",
        0b000 => "none",
        _ => "invalid",
    }
}

fn clock_mhz(clk: u8) -> &'static str {
    match clk {
        0 => "~1 MHz",
        1 => "~4 MHz",
        2 => "~8 MHz",
        3 => "~16 MHz",
        4 => "~32 MHz",
        _ => "?",
    }
}

struct ChannelInfo {
    name: &'static str,
    csr_raw: u32,
    exi_int_mask: bool,
    exi_int: bool,
    tc_int_mask: bool,
    tc_int: bool,
    ext_int_mask: bool,
    ext_int: bool,
    device_connected: bool,
    clock: u8,
    chip_select: u8,
    transfer_start: bool,
    dma_mode: bool,
    transfer_type: &'static str,
    transfer_length: u8,
    dma_addr: u32,
    dma_length: u32,
    data_raw: u32,
}

fn channel_info(exi: &ExternalInterface, ch: usize) -> ChannelInfo {
    use recko::flipper::exi::regs::TransferType;
    match ch {
        0 => ChannelInfo {
            name: "CH0",
            csr_raw: exi.ch0_csr.raw(),
            exi_int_mask: exi.ch0_csr.exi_interrupt_mask(),
            exi_int: exi.ch0_csr.exi_interrupt(),
            tc_int_mask: exi.ch0_csr.tc_interrupt_mask(),
            tc_int: exi.ch0_csr.tc_interrupt(),
            ext_int_mask: exi.ch0_csr.ext_interrupt_mask(),
            ext_int: exi.ch0_csr.ext_interrupt(),
            device_connected: exi.ch0_csr.device_connected(),
            clock: exi.ch0_csr.clock(),
            chip_select: exi.ch0_csr.chip_select(),
            transfer_start: exi.ch0_cr.transfer_start(),
            dma_mode: exi.ch0_cr.dma_mode(),
            transfer_type: match exi.ch0_cr.transfer_type() {
                TransferType::Read => "read",
                TransferType::Write => "write",
                TransferType::ReadAndWrite => "read+write",
                TransferType::Reserved => "reserved",
            },
            transfer_length: exi.ch0_cr.transfer_length(),
            dma_addr: exi.ch0_mar.address() << 5,
            dma_length: exi.ch0_length.length() << 5,
            data_raw: exi.ch0_data.raw(),
        },
        1 => ChannelInfo {
            name: "CH1",
            csr_raw: exi.ch1_csr.raw(),
            exi_int_mask: exi.ch1_csr.exi_interrupt_mask(),
            exi_int: exi.ch1_csr.exi_interrupt(),
            tc_int_mask: exi.ch1_csr.tc_interrupt_mask(),
            tc_int: exi.ch1_csr.tc_interrupt(),
            ext_int_mask: exi.ch1_csr.ext_interrupt_mask(),
            ext_int: exi.ch1_csr.ext_interrupt(),
            device_connected: exi.ch1_csr.device_connected(),
            clock: exi.ch1_csr.clock(),
            chip_select: exi.ch1_csr.chip_select(),
            transfer_start: exi.ch1_cr.transfer_start(),
            dma_mode: exi.ch1_cr.dma_mode(),
            transfer_type: match exi.ch1_cr.transfer_type() {
                TransferType::Read => "read",
                TransferType::Write => "write",
                TransferType::ReadAndWrite => "read+write",
                TransferType::Reserved => "reserved",
            },
            transfer_length: exi.ch1_cr.transfer_length(),
            dma_addr: exi.ch1_mar.address() << 5,
            dma_length: exi.ch1_length.length() << 5,
            data_raw: exi.ch1_data.raw(),
        },
        2 => ChannelInfo {
            name: "CH2",
            csr_raw: exi.ch2_csr.raw(),
            exi_int_mask: exi.ch2_csr.exi_interrupt_mask(),
            exi_int: exi.ch2_csr.exi_interrupt(),
            tc_int_mask: exi.ch2_csr.tc_interrupt_mask(),
            tc_int: exi.ch2_csr.tc_interrupt(),
            ext_int_mask: exi.ch2_csr.ext_interrupt_mask(),
            ext_int: exi.ch2_csr.ext_interrupt(),
            device_connected: exi.ch2_csr.device_connected(),
            clock: exi.ch2_csr.clock(),
            chip_select: exi.ch2_csr.chip_select(),
            transfer_start: exi.ch2_cr.transfer_start(),
            dma_mode: exi.ch2_cr.dma_mode(),
            transfer_type: match exi.ch2_cr.transfer_type() {
                TransferType::Read => "read",
                TransferType::Write => "write",
                TransferType::ReadAndWrite => "read+write",
                TransferType::Reserved => "reserved",
            },
            transfer_length: exi.ch2_cr.transfer_length(),
            dma_addr: exi.ch2_mar.address() << 5,
            dma_length: exi.ch2_length.length() << 5,
            data_raw: exi.ch2_data.raw(),
        },
        _ => unreachable!(),
    }
}

fn label(text: &str) -> View {
    Text(text.to_owned()).size(Sp(11.0))
}

fn value(text: impl Into<String>) -> View {
    super::mono(text).size(Sp(11.0))
}

fn field_row(label_text: &str, value_view: View, label2: &str, value2: View) -> View {
    Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
        fixed(52.0, label(label_text)),
        fixed(72.0, value_view),
        fixed(44.0, label(label2)),
        value2,
    ))
}

fn int_row(name: &str, set: bool, masked: bool) -> View {
    Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
        fixed(52.0, label(name)),
        flag(set),
        fixed(36.0, label("Mask")),
        flag(masked),
    ))
}

fn show_channel(ch: &ChannelInfo) -> View {
    Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child(vec![
        Text(ch.name.to_owned())
            .size(Sp(14.0))
            .font_weight(FontWeight::SEMI_BOLD),
        separator(),
        field_row("CSR", value(format!("{:#010X}", ch.csr_raw)), "", empty()),
        field_row(
            "Device",
            flag(ch.device_connected),
            "Clock",
            value(format!("{} ({})", ch.clock, clock_mhz(ch.clock))),
        ),
        field_row("CS", value(chip_select_str(ch.chip_select)), "", empty()),
        int_row("EXIINT", ch.exi_int, ch.exi_int_mask),
        int_row("TCINT", ch.tc_int, ch.tc_int_mask),
        int_row("EXTINT", ch.ext_int, ch.ext_int_mask),
        separator(),
        field_row("TSTART", flag(ch.transfer_start), "DMA", flag(ch.dma_mode)),
        field_row(
            "RW",
            value(ch.transfer_type),
            "TLEN",
            value(format!("{} B", u16::from(ch.transfer_length) + 1)),
        ),
        separator(),
        field_row("Addr", value(format!("{:#010X}", ch.dma_addr)), "", empty()),
        field_row("Length", value(format!("{} B", ch.dma_length)), "", empty()),
        field_row("Data", value(format!("{:#010X}", ch.data_raw)), "", empty()),
    ])
}

pub fn exi_window(exi: &ExternalInterface) -> View {
    vscroll_fill(
        "exi:body",
        Row(Modifier::new().fill_max_width().gap(Dp(8.0))).child(
            (0..3)
                .map(|i| {
                    let ch = channel_info(exi, i);
                    ReposeBox(Modifier::new().weight(1.0)).child(show_channel(&ch))
                })
                .collect::<Vec<_>>(),
        ),
    )
}
