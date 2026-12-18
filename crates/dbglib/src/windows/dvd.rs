use recko::dvd::DvdInterface;
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Column, Row, Text, TextStyle, ViewExt};

use super::{fixed, flag, kv, mono, section, separator, vscroll_fill};

fn row4(l0: &str, v0: View, l1: &str, v1: View) -> View {
    Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
        fixed(90.0, Text(l0.to_owned()).size(Sp(12.0))),
        fixed(70.0, v0),
        fixed(50.0, Text(l1.to_owned()).size(Sp(12.0))),
        v1,
    ))
}

pub fn dvd_window(di: &DvdInterface) -> View {
    let disc = if let Some(dvd) = &di.dvd {
        let game_name = String::from_utf8_lossy(&dvd.header().game_name);
        let game_name = game_name.trim_end_matches('\0');
        let game_code = String::from_utf8_lossy(&dvd.header().game_code);
        let maker_code = String::from_utf8_lossy(&dvd.header().maker_code);

        Column(Modifier::new().fill_max_width().gap(Dp(2.0))).child((
            section("Disc"),
            kv("Game", game_name),
            kv("ID", format!("{}{} v{}", game_code, maker_code, dvd.header().version)),
        ))
    } else {
        Column(Modifier::new()).child(Text("No disc inserted".to_owned()).size(Sp(12.0)))
    };

    vscroll_fill(
        "dvd:body",
        Column(Modifier::new().fill_max_width().gap(Dp(6.0))).child(vec![
            disc,
            separator(),
            section("Status (DISR)"),
            row4(
                "TCINT",
                flag(di.status.transfer_complete()),
                "Mask",
                flag(di.status.transfer_complete_mask()),
            ),
            row4(
                "DEINT",
                flag(di.status.device_error()),
                "Mask",
                flag(di.status.device_error_mask()),
            ),
            row4(
                "BRKINT",
                flag(di.status.break_complete()),
                "Mask",
                flag(di.status.break_complete_mask()),
            ),
            row4("BRK", flag(di.status.brk()), "", super::ReposeBox(Modifier::new())),
            separator(),
            section("Cover (DICVR)"),
            row4(
                "Cover",
                flag(di.cover.cover_status()),
                "CVRINT",
                flag(di.cover.cover_interrupt()),
            ),
            row4(
                "Mask",
                flag(di.cover.cover_interrupt_mask()),
                "",
                super::ReposeBox(Modifier::new()),
            ),
            separator(),
            section("Control (DICR)"),
            row4(
                "TSTART",
                flag(di.control.tstart()),
                "DMA",
                mono(format!("{:?}", di.control.dma())),
            ),
            row4(
                "RW",
                mono(format!("{:?}", di.control.access_mode())),
                "",
                super::ReposeBox(Modifier::new()),
            ),
            separator(),
            section("Command / DMA"),
            kv("CMDBUF0", format!("{:#010X}", di.cmdbuf0)),
            kv("CMDBUF1", format!("{:#010X}", di.cmdbuf1)),
            kv("CMDBUF2", format!("{:#010X}", di.cmdbuf2)),
            kv("IMMBUF", format!("{:#010X}", di.immbuf)),
            kv("DMA Address", format!("{:#010X}", di.dma_address.address())),
            kv("DMA Length", format!("{:#010X}", di.dma_length.length())),
        ]),
    )
}
