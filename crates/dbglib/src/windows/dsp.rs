use recko::flipper::dsp::Dsp;
use repose_core::{AlignItems, Dp, Modifier, Sp, View};
use repose_ui::{Box as ReposeBox, Column, Row, Text, TextStyle, ViewExt};

use super::{
    ActionQueue, DIM, OK_GREEN, WindowAction, fixed, mono, mono_colored, push_action, separator, token_spans, vscroll,
};

fn imem_slice(dsp: &Dsp, word_addr: u16) -> Option<&[u8]> {
    match word_addr {
        0x0000..0x1000 => {
            let off = (word_addr as usize) * 2;
            dsp.iram.get(off..)
        }
        0x8000..0x9000 => {
            let off = (word_addr as usize - 0x8000) * 2;
            dsp.irom.get(off..)
        }
        _ => None,
    }
}

fn control(dsp: &Dsp, actions: &ActionQueue) -> View {
    let mbox_to_dsp = ((dsp.mailbox_to_dsp_hi.raw() as u32) << 16) | dsp.mailbox_to_dsp_lo.raw() as u32;
    let mbox_to_cpu = ((dsp.mailbox_to_cpu_hi.raw() as u32) << 16) | dsp.mailbox_to_cpu_lo.raw() as u32;
    let to_dsp_busy = dsp.mailbox_to_dsp_hi.busy();
    let to_cpu_busy = dsp.mailbox_to_cpu_hi.busy();

    let rows = [
        (
            "PC",
            format!("{:#06X}", dsp.registers.pc),
            "Halt",
            (if dsp.csr.halt() { "yes" } else { "no" }).to_owned(),
        ),
        (
            "Reset",
            (if dsp.csr.reset() { "yes" } else { "no" }).to_owned(),
            "CSR",
            format!("{:#06X}", dsp.csr.raw()),
        ),
        (
            "CPU->DSP",
            format!("{:#010X}", mbox_to_dsp),
            "DSP->CPU",
            format!("{:#010X}", mbox_to_cpu),
        ),
        (
            "CPU->DSP",
            if to_dsp_busy { "busy" } else { "ready" }.to_owned(),
            "DSP->CPU",
            if to_cpu_busy { "busy" } else { "ready" }.to_owned(),
        ),
    ];

    let mut children: Vec<View> = rows
        .into_iter()
        .map(|(l0, v0, l1, v1)| {
            Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
                fixed(60.0, Text(l0.to_owned()).size(Sp(12.0))),
                fixed(82.0, mono(v0)),
                fixed(60.0, Text(l1.to_owned()).size(Sp(12.0))),
                mono(v1),
            ))
        })
        .collect();

    #[cfg(not(target_arch = "wasm32"))]
    children.push(
        ReposeBox(Modifier::new().align_items(AlignItems::START)).child(super::button("Dump DSP", true, {
            let actions = actions.clone();
            move || push_action(&actions, WindowAction::DumpDsp)
        })),
    );
    #[cfg(target_arch = "wasm32")]
    let _ = actions;

    Column(Modifier::new().gap(Dp(2.0))).child(children)
}

fn registers(dsp: &Dsp) -> View {
    let r = &dsp.registers;
    let mut rows: Vec<View> = Vec::new();

    for i in 0..4 {
        let stack = match i {
            0 => ("ST0", r.call_stack.top()),
            1 => ("ST1", r.data_stack.top()),
            2 => ("ST2", r.loop_addr.top()),
            _ => ("ST3", r.loop_counter.top()),
        };
        rows.push(
            Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
                fixed(30.0, Text(format!("AR{i}")).size(Sp(11.0))),
                fixed(48.0, mono(format!("{:04X}", r.ar[i]))),
                fixed(30.0, Text(format!("IX{i}")).size(Sp(11.0))),
                fixed(48.0, mono(format!("{:04X}", r.ix[i]))),
                fixed(30.0, Text(format!("WR{i}")).size(Sp(11.0))),
                fixed(48.0, mono(format!("{:04X}", r.wr[i]))),
                fixed(30.0, Text(stack.0.to_owned()).size(Sp(11.0))),
                fixed(48.0, mono(format!("{:04X}", stack.1))),
            )),
        );
    }

    rows.push(
        Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
            fixed(30.0, Text("AC0".to_owned()).size(Sp(11.0))),
            fixed(
                110.0,
                mono(format!("{:02X}_{:04X}_{:04X}", r.ac0_high & 0xFF, r.ac0_mid, r.ac0_low)),
            ),
            fixed(30.0, Text("AC1".to_owned()).size(Sp(11.0))),
            fixed(
                110.0,
                mono(format!("{:02X}_{:04X}_{:04X}", r.ac1_high & 0xFF, r.ac1_mid, r.ac1_low)),
            ),
            fixed(30.0, Text("AX0".to_owned()).size(Sp(11.0))),
            fixed(90.0, mono(format!("{:04X}_{:04X}", r.axh[0], r.ax[0]))),
            fixed(30.0, Text("AX1".to_owned()).size(Sp(11.0))),
            mono(format!("{:04X}_{:04X}", r.axh[1], r.ax[1])),
        )),
    );

    rows.push(
        Row(Modifier::new().gap(Dp(4.0)).align_items(AlignItems::CENTER)).child((
            fixed(40.0, Text("PROD".to_owned()).size(Sp(11.0))),
            fixed(
                150.0,
                mono(format!(
                    "{:04X}_{:04X}_{:04X}_{:04X}",
                    r.product_mid2, r.product_high, r.product_mid1, r.product_low
                )),
            ),
            fixed(30.0, Text("SR".to_owned()).size(Sp(11.0))),
            fixed(48.0, mono(format!("{:04X}", u16::from(r.status)))),
            fixed(30.0, Text("CR".to_owned()).size(Sp(11.0))),
            mono(format!("{:04X}", r.config)),
        )),
    );

    Column(Modifier::new().gap(Dp(2.0))).child(rows)
}

fn disasm(dsp: &Dsp) -> View {
    let region_base = if dsp.registers.pc >= 0x8000 { 0x8000 } else { 0x0000 };
    let mut addr = dsp.registers.pc.saturating_sub(20).max(region_base);

    let mut rows = Vec::new();
    for _ in 0..40 {
        let Some(mem) = imem_slice(dsp, addr) else { break };
        if mem.len() < 2 {
            break;
        }

        let w0 = u16::from_be_bytes([mem[0], mem[1]]);
        let w1 = mem.get(2..4).map_or(0, |w| u16::from_be_bytes([w[0], w[1]]));
        let (text, words) = match disasm::decode_dsp(w0, w1) {
            Some((insn, words)) => (insn.to_string(), words),
            None => (format!(".word {:#06X}", w0), 1),
        };

        let is_pc = addr == dsp.registers.pc;

        let mut raw_str = String::new();
        for i in 0..words {
            let w_off = (i as usize) * 2;
            if w_off + 1 < mem.len() {
                let w = u16::from_be_bytes([mem[w_off], mem[w_off + 1]]);
                if !raw_str.is_empty() {
                    raw_str.push(' ');
                }
                raw_str.push_str(&format!("{:04X}", w));
            }
        }

        rows.push(
            Row(Modifier::new().gap(Dp(2.0)).align_items(AlignItems::CENTER)).child((
                fixed(14.0, if is_pc { mono_colored(">", OK_GREEN) } else { mono("") }),
                fixed(60.0, mono(format!("{:#06X}", addr))),
                fixed(60.0, mono_colored(raw_str, DIM)),
                token_spans(&text),
            )),
        );

        addr += words;
    }

    vscroll(
        "dsp:disasm",
        Column(Modifier::new().fill_max_width().gap(Dp(1.0))).child(rows),
    )
}

pub fn dsp_window(dsp: &Dsp, actions: &ActionQueue) -> View {
    Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
        control(dsp, actions),
        separator(),
        registers(dsp),
        separator(),
        disasm(dsp),
    ))
}
