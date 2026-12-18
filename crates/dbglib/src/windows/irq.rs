use recko::flipper::pi::ProcessorInterface;
use recko::gekko::Gekko;
use repose_core::{AlignItems, Color, Dp, FontWeight, Modifier, Sp, View};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextStyle, ViewExt};

use super::{ACCENT_BLUE, ACCENT_ORANGE, OFF_GRAY, OK_GREEN, fixed, mono, section, separator, vscroll_fill};

fn indicator(on: bool, color: Color) -> View {
    ReposeBox(
        Modifier::new()
            .size(Dp(10.0), Dp(10.0))
            .background(if on { color } else { OFF_GRAY })
            .border(Dp(0.0), Color::TRANSPARENT, Dp(5.0)),
    )
}

fn interrupt_row(name: &str, pending: bool, masked: bool) -> View {
    let name_color = if pending && masked {
        ACCENT_ORANGE
    } else {
        Color(200, 200, 200, 255)
    };

    Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
        fixed(110.0, Text(name.to_owned()).size(Sp(12.0)).color(name_color)),
        fixed(60.0, indicator(pending, ACCENT_ORANGE)),
        fixed(60.0, indicator(masked, ACCENT_BLUE)),
    ))
}

pub fn irq_window(cpu: &Gekko, pi: &ProcessorInterface) -> View {
    let msr = &cpu.msr;
    let spr = &cpu.spr;
    let ee = msr.external_interrupt_enable();

    let sr = &pi.intsr;
    let mr = &pi.intmr;

    let interrupts = [
        ("GP Error", sr.gp_runtime_error(), mr.gp_runtime_error()),
        ("Reset Switch", sr.reset_switch(), mr.reset_switch()),
        ("DVD", sr.dvd(), mr.dvd()),
        ("Serial", sr.serial(), mr.serial()),
        ("EXI", sr.exi(), mr.exi()),
        ("Streaming", sr.streaming(), mr.streaming()),
        ("DSP", sr.dsp(), mr.dsp()),
        ("Memory", sr.memory(), mr.memory()),
        ("Video", sr.video(), mr.video()),
        (
            "PE Token",
            sr.token_assertion_in_cmd_list(),
            mr.token_assertion_in_cmd_list(),
        ),
        ("PE Finish", sr.frame_is_ready(), mr.frame_is_ready()),
        ("Cmd FIFO", sr.command_fifo(), mr.command_fifo()),
        ("Debug", sr.debug(), mr.debug()),
        ("Hi-Speed Port", sr.highspeed_port(), mr.highspeed_port()),
    ];

    vscroll_fill(
        "irq:body",
        Column(Modifier::new().fill_max_width().gap(Dp(4.0))).child(vec![
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                fixed(60.0, Text("MSR.EE".to_owned()).size(Sp(12.0))),
                indicator(ee, if ee { OK_GREEN } else { Color(200, 60, 60, 255) }),
                Text(
                    if ee {
                        "interrupts enabled"
                    } else {
                        "interrupts disabled"
                    }
                    .to_owned(),
                )
                .size(Sp(12.0))
                .color(if ee { OK_GREEN } else { Color(200, 60, 60, 255) }),
            )),
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                fixed(60.0, Text("SRR0".to_owned()).size(Sp(12.0))),
                mono(format!("{:#010X}", spr.srr0.raw())),
            )),
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                fixed(60.0, Text("SRR1".to_owned()).size(Sp(12.0))),
                mono(format!("{:#010X}", spr.srr1)),
            )),
            section("PI Interrupts"),
            separator(),
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                fixed(
                    110.0,
                    Text("Source".to_owned())
                        .size(Sp(12.0))
                        .font_weight(FontWeight::SEMI_BOLD),
                ),
                fixed(
                    60.0,
                    Text("Pending".to_owned())
                        .size(Sp(12.0))
                        .font_weight(FontWeight::SEMI_BOLD),
                ),
                fixed(
                    60.0,
                    Text("Masked".to_owned())
                        .size(Sp(12.0))
                        .font_weight(FontWeight::SEMI_BOLD),
                ),
            )),
            Column(Modifier::new().gap(Dp(1.0))).child(
                interrupts
                    .into_iter()
                    .map(|(name, pending, masked)| interrupt_row(name, pending, masked))
                    .collect::<Vec<_>>(),
            ),
            separator(),
            Row(Modifier::new().gap(Dp(8.0)).align_items(AlignItems::CENTER)).child((
                Text("INTSR".to_owned()).size(Sp(12.0)),
                mono(format!("{:#010X}", pi.intsr.raw())),
                Text("INTMR".to_owned()).size(Sp(12.0)),
                mono(format!("{:#010X}", pi.intmr.raw())),
            )),
        ]),
    )
}
