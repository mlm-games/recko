use image::symbols::SymbolTable;
use recko::SystemId;
use recko::gekko::Gekko;
use recko::mmio::Mmio;
use repose_core::locals::theme;
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextStyle, ViewExt};

use super::{SYMBOL_GOLD, bit_indicator, fixed, mono, mono_colored, separator, token_spans, vscroll};
use crate::Breakpoint;

fn special_regs(cpu: &Gekko) -> View {
    let entries = [
        (
            "PC",
            format!("{:#010X}", cpu.pc),
            "CTR",
            format!("{:#010X}", cpu.spr.ctr),
        ),
        (
            "LR",
            format!("{:#010X}", cpu.spr.lr),
            "MSR",
            format!("{:#010X}", cpu.msr.raw()),
        ),
        (
            "XER",
            format!("{:#010X}", cpu.spr.xer.raw()),
            "FPSCR",
            format!("{:#010X}", cpu.fpscr.raw()),
        ),
    ];

    Column(Modifier::new().gap(Dp(2.0))).child(
        entries
            .into_iter()
            .map(|(l0, v0, l1, v1)| {
                Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                    fixed(34.0, Text(l0.to_owned()).size(Sp(12.0))),
                    fixed(86.0, mono(v0)),
                    fixed(16.0, ReposeBox(Modifier::new())),
                    fixed(40.0, Text(l1.to_owned()).size(Sp(12.0))),
                    mono(v1),
                ))
            })
            .collect::<Vec<_>>(),
    )
}

type CrGetter = fn(u8, &Gekko) -> bool;

fn cr_fields(cpu: &Gekko) -> View {
    let getters: [(&str, CrGetter); 4] = [
        ("LT", |i, c| c.cr.get_field(i).lt()),
        ("GT", |i, c| c.cr.get_field(i).gt()),
        ("EQ", |i, c| c.cr.get_field(i).eq()),
        ("SO", |i, c| c.cr.get_field(i).so()),
    ];

    Column(Modifier::new().gap(Dp(1.0))).child((
        Row(Modifier::new().gap(Dp(2.0))).child((
            fixed(30.0, ReposeBox(Modifier::new())),
            (0..8u8)
                .map(|i| fixed(18.0, Text(format!("CR{i}")).size(Sp(11.0))))
                .collect::<Vec<_>>(),
        )),
        getters
            .into_iter()
            .map(|(name, getter)| {
                Row(Modifier::new().gap(Dp(2.0)).align_items(AlignItems::CENTER)).child((
                    fixed(30.0, Text(name.to_owned()).size(Sp(11.0))),
                    (0..8u8)
                        .map(|i| fixed(18.0, bit_indicator(getter(i, cpu))))
                        .collect::<Vec<_>>(),
                ))
            })
            .collect::<Vec<_>>(),
    ))
}

fn disasm<const SYSTEM: SystemId>(
    cpu: &Gekko,
    mmio: &Mmio<SYSTEM>,
    symbols: Option<&SymbolTable>,
    breakpoints: &[Breakpoint],
) -> View {
    let pc = cpu.pc;
    let start = pc.saturating_sub(16 * 4);
    let end = pc.saturating_add(16 * 4);

    let mut rows = Vec::new();
    let mut addr = start;
    while addr >= start && addr <= end {
        if let Some(sym) = symbols.and_then(|s| s.lookup_exact(addr))
            && sym.kind == image::symbols::SymbolKind::Func
        {
            rows.push(
                Row(Modifier::new()).child((
                    fixed(16.0, ReposeBox(Modifier::new())),
                    fixed(74.0, ReposeBox(Modifier::new())),
                    fixed(66.0, ReposeBox(Modifier::new())),
                    Text(format!("{}:", sym.name))
                        .font_family("monospace")
                        .color(SYMBOL_GOLD),
                )),
            );
        }

        let raw = mmio.virt_read_u32(addr);
        let text = disasm::decode_gekko(raw)
            .map(|insn| insn.to_string())
            .unwrap_or_else(|| format!(".word {:#010X}", raw));

        let is_pc = addr == pc;
        let breakpoint = breakpoints.iter().find(|b| b.addr == addr);

        let indicator = if let Some(bp) = breakpoint {
            let color = if bp.enabled {
                super::ACCENT_RED
            } else {
                repose_core::Color(100, 60, 60, 255)
            };
            mono_colored("*", color)
        } else if is_pc {
            mono_colored(">", super::OK_GREEN)
        } else {
            mono("")
        };

        rows.push(
            Row(Modifier::new().gap(Dp(2.0)).align_items(AlignItems::CENTER)).child((
                fixed(16.0, indicator),
                fixed(74.0, mono(format!("{:#010X}", addr))),
                fixed(66.0, mono_colored(format!("{:08X}", raw), super::DIM)),
                token_spans(&text),
            )),
        );

        addr = addr.wrapping_add(4);
    }

    vscroll(
        "cpu:disasm",
        Column(Modifier::new().fill_max_width().gap(Dp(1.0))).child(rows),
    )
}

fn register_list(title: &str, rows: Vec<(String, String)>) -> View {
    let th = theme();
    Column(Modifier::new().fill_max_height().width(Dp(150.0)).gap(Dp(3.0))).child((
        Text(title.to_owned()).size(Sp(13.0)).color(th.on_surface),
        vscroll(
            &format!("cpu:regs:{title}"),
            Column(Modifier::new().gap(Dp(1.0))).child(
                rows.into_iter()
                    .map(|(name, value)| {
                        Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER))
                            .child((fixed(26.0, Text(name).size(Sp(12.0))), mono(value)))
                    })
                    .collect::<Vec<_>>(),
            ),
        ),
    ))
}

pub fn cpu_window<const SYSTEM: SystemId>(
    cpu: &Gekko,
    mmio: &Mmio<SYSTEM>,
    symbols: Option<&SymbolTable>,
    breakpoints: &[Breakpoint],
) -> View {
    let gprs = cpu
        .gprs
        .iter()
        .enumerate()
        .map(|(i, &val)| (format!("r{i:<2}"), format!("{:#010X}", val)))
        .collect();
    let fprs = cpu
        .fpr_array()
        .into_iter()
        .enumerate()
        .map(|(i, val)| (format!("f{i:<2}"), format!("{:+.6e}", val)))
        .collect();

    Row(Modifier::new().fill_max_size().gap(Dp(6.0))).child((
        ReposeBox(Modifier::new().weight(1.0).fill_max_height()).child(
            Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
                special_regs(cpu),
                separator(),
                cr_fields(cpu),
                separator(),
                disasm(cpu, mmio, symbols, breakpoints),
            )),
        ),
        super::vseparator(),
        register_list("GPRs", gprs),
        super::vseparator(),
        register_list("FPRs", fprs),
    ))
}
