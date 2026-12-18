use image::symbols::SymbolTable;
use recko::SystemId;
use recko::gekko::Gekko;
use recko::mmio::Mmio;
use repose_core::{AlignItems, Dp, Modifier, View};
use repose_ui::{Column, Row, ViewExt};

use super::{ACCENT_BLUE, ACCENT_GREEN, DIM, caption, fixed, mono_colored, separator, vscroll};

const MAX_FRAMES: usize = 64;
const RAM_LO: u32 = 0x8000_0000;
const RAM_HI: u32 = 0x817F_FFFF;

fn is_valid_ram(addr: u32) -> bool {
    (RAM_LO..=RAM_HI).contains(&addr)
}

pub struct CallFrame {
    pub addr: u32,
    pub symbol: Option<String>,
    pub offset: u32,
}

/// Walk the PowerPC stack using the back-chain / saved-LR convention.
///
/// Emits the current PC, then LR (leaf functions never save LR to the stack),
/// then walks back-chain pointers reading saved LRs from each frame.
pub fn walk_callstack<const SYSTEM: SystemId>(
    cpu: &Gekko,
    mmio: &Mmio<SYSTEM>,
    symbols: Option<&SymbolTable>,
) -> Vec<CallFrame> {
    let mut frames = Vec::new();

    let resolve = |addr: u32| -> (Option<String>, u32) {
        if let Some(syms) = symbols
            && let Some(sym) = syms.lookup(addr)
        {
            return (Some(sym.name.clone()), addr - sym.addr);
        }
        (None, 0)
    };

    let push = |frames: &mut Vec<CallFrame>, addr: u32| {
        let (sym, off) = resolve(addr);
        frames.push(CallFrame {
            addr,
            symbol: sym,
            offset: off,
        });
    };

    push(&mut frames, cpu.pc);

    let lr = cpu.spr.lr;
    if lr != 0 && is_valid_ram(lr) {
        push(&mut frames, lr);
    }

    let mut sp = cpu.gprs[1];

    for _ in 0..MAX_FRAMES {
        if !is_valid_ram(sp) {
            break;
        }

        let back_chain = mmio.virt_read_u32(sp);

        if back_chain == 0 || !is_valid_ram(back_chain) {
            break;
        }

        if back_chain <= sp {
            break;
        }

        let saved_lr = mmio.virt_read_u32(sp + 4);

        if saved_lr != 0 && is_valid_ram(saved_lr) && (frames.len() < 2 || saved_lr != frames[1].addr) {
            push(&mut frames, saved_lr);
        }

        sp = back_chain;
    }

    frames
}

fn frame_row(index: usize, frame: &CallFrame) -> View {
    let symbol = if let Some(name) = &frame.symbol {
        let label = if frame.offset > 0 {
            format!("{}+{:#X}", name, frame.offset)
        } else {
            name.clone()
        };
        mono_colored(label, ACCENT_BLUE)
    } else {
        mono_colored("???", DIM)
    };

    Row(Modifier::new().gap(Dp(6.0)).align_items(AlignItems::CENTER)).child((
        fixed(36.0, mono_colored(format!("#{index}"), DIM)),
        fixed(90.0, mono_colored(format!("{:#010X}", frame.addr), ACCENT_GREEN)),
        symbol,
    ))
}

pub fn callstack_window<const SYSTEM: SystemId>(
    cpu: &Gekko,
    mmio: &Mmio<SYSTEM>,
    symbols: Option<&SymbolTable>,
) -> View {
    let frames = walk_callstack(cpu, mmio, symbols);

    Column(Modifier::new().fill_max_size().gap(Dp(4.0))).child((
        caption(format!("{} frames", frames.len())),
        separator(),
        vscroll(
            "callstack:list",
            Column(Modifier::new().fill_max_width().gap(Dp(1.0))).child(
                frames
                    .iter()
                    .enumerate()
                    .map(|(i, frame)| frame_row(i, frame))
                    .collect::<Vec<_>>(),
            ),
        ),
    ))
}
