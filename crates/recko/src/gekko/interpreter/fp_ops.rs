use crate::gekko::condition::ConditionField;
use crate::gekko::floating_point::ArithOp;
use crate::gekko::instruction::{Instruction, opcode};
use crate::system::{System, SystemId};

const FPSCR_FX: u32 = 1 << (31 - 0);
const FPSCR_OX: u32 = 1 << (31 - 3);
const FPSCR_UX: u32 = 1 << (31 - 4);
const FPSCR_ZX: u32 = 1 << (31 - 5);
const FPSCR_XX: u32 = 1 << (31 - 6);
const FPSCR_VXSNAN: u32 = 1 << (31 - 7);
const FPSCR_VXISI: u32 = 1 << (31 - 8);
const FPSCR_VXIDI: u32 = 1 << (31 - 9);
const FPSCR_VXZDZ: u32 = 1 << (31 - 10);
const FPSCR_VXIMZ: u32 = 1 << (31 - 11);
const FPSCR_VXVC: u32 = 1 << (31 - 12);
const FPSCR_VXSOFT: u32 = 1 << (31 - 21);
const FPSCR_VXSQRT: u32 = 1 << (31 - 22);
const FPSCR_VXCVI: u32 = 1 << (31 - 23);
const FPSCR_ANY_X: u32 = FPSCR_OX
    | FPSCR_UX
    | FPSCR_ZX
    | FPSCR_XX
    | FPSCR_VXSNAN
    | FPSCR_VXISI
    | FPSCR_VXIDI
    | FPSCR_VXZDZ
    | FPSCR_VXIMZ
    | FPSCR_VXVC
    | FPSCR_VXSOFT
    | FPSCR_VXSQRT
    | FPSCR_VXCVI;

#[inline(always)]
pub fn fp_ops<const OP: usize, const SYSTEM: SystemId>(ctx: &mut System<SYSTEM>, instr: Instruction) {
    ctx.scheduler.cycles += crate::gekko::cycles::cycles_for_op(OP) as u64;
    if !ctx.check_fp_available() {
        return;
    }

    match OP {
        opcode::MTFSFX => {
            let mask = crate::gekko::condition::field_mask(instr.fm());
            let fb = ctx.gekko.read_fpr(instr.rb()).to_bits() as u32;
            ctx.gekko.fpscr = (ctx.gekko.fpscr & !mask) | (fb & mask);
            ctx.gekko.recompute_fpscr_summary();
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::MFFSX => {
            ctx.gekko.write_fpr(
                instr.rd(),
                f64::from_bits(0xFFF8_0000_0000_0000 | ctx.gekko.fpscr.raw() as u64),
            );
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::MTFSB0X => {
            ctx.gekko.fpscr &= !(1u32 << (31 - instr.crbd()));
            ctx.gekko.recompute_fpscr_summary();
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::MTFSB1X => {
            let bit = 1 << (31 - instr.crbd());
            if bit & FPSCR_ANY_X != 0 && ctx.gekko.fpscr.raw() & bit == 0 {
                ctx.gekko.fpscr |= FPSCR_FX;
            }
            ctx.gekko.fpscr |= bit;
            ctx.gekko.recompute_fpscr_summary();
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::MTFSFIX => {
            let crfd = instr.crfd();
            let imm = (instr.0 >> 12) & 0xF;
            let shift = (7 - crfd) * 4;
            let mask = 0xFu32 << shift;
            ctx.gekko.fpscr = (ctx.gekko.fpscr & !mask) | (imm << shift);
            ctx.gekko.recompute_fpscr_summary();
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::MCRFS => {
            let src_field = instr.crfs();
            let shift = (7 - src_field) * 4;
            let fpscr_nibble = (ctx.gekko.fpscr.raw() >> shift) & 0xF;
            ctx.gekko
                .cr
                .set_field(instr.crfd(), ConditionField::from(fpscr_nibble as u8));
            let clear_mask = (0xF << shift) & (FPSCR_FX | FPSCR_ANY_X);
            ctx.gekko.fpscr &= !clear_mask;
            ctx.gekko.recompute_fpscr_summary();
        }
        opcode::FMRX => {
            ctx.gekko.write_fpr(instr.rd(), ctx.gekko.read_fpr(instr.rb()));
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::FNEGX => {
            ctx.gekko.write_fpr(instr.rd(), -ctx.gekko.read_fpr(instr.rb()));
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::FABSX => {
            ctx.gekko.write_fpr(instr.rd(), ctx.gekko.read_fpr(instr.rb()).abs());
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::FNABSX => {
            ctx.gekko.write_fpr(instr.rd(), -ctx.gekko.read_fpr(instr.rb()).abs());
            if instr.rc() {
                ctx.gekko.update_cr1();
            }
        }
        opcode::FRSPX => {
            let val = ctx.gekko.read_fpr(instr.rb()) as f32 as f64;
            fp_write_single(ctx, &instr, val);
        }
        opcode::FCTIWX => {
            // Default round-to-nearest-even; out-of-range and NaN convert to
            // the ISA's 0x8000_0000 sentinel instead of Rust's saturating cast.
            let rounded = ctx.gekko.read_fpr(instr.rb()).round_ties_even();
            fp_write_converted(ctx, &instr, rounded);
        }
        opcode::FCTIWZX => {
            let truncated = ctx.gekko.read_fpr(instr.rb()).trunc();
            fp_write_converted(ctx, &instr, truncated);
        }
        opcode::FCMPU | opcode::FCMPO => {
            let fa = ctx.gekko.read_fpr(instr.ra());
            let fb = ctx.gekko.read_fpr(instr.rb());
            let cf = if fa.is_nan() || fb.is_nan() {
                ConditionField::zeroed().with_so(true)
            } else if fa < fb {
                ConditionField::zeroed().with_lt(true)
            } else if fa > fb {
                ConditionField::zeroed().with_gt(true)
            } else {
                ConditionField::zeroed().with_eq(true)
            };
            ctx.gekko.cr.set_field(instr.crfd(), cf);
        }
        opcode::FADDX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = a + b;
            record_arith(ctx, ArithOp::Add, a, b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FSUBX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = a - b;
            record_arith(ctx, ArithOp::Sub, a, b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FMULX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.fc()));
            let result = a * b;
            record_arith(ctx, ArithOp::Mul, a, b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FDIVX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = a / b;
            record_arith(ctx, ArithOp::Div, a, b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FMADDX => {
            let (a, m, b) = (
                ctx.gekko.read_fpr(instr.ra()),
                ctx.gekko.read_fpr(instr.fc()),
                ctx.gekko.read_fpr(instr.rb()),
            );
            let result = a.mul_add(m, b);
            record_fused(ctx, a, m, b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FMSUBX => {
            let (a, m, b) = (
                ctx.gekko.read_fpr(instr.ra()),
                ctx.gekko.read_fpr(instr.fc()),
                ctx.gekko.read_fpr(instr.rb()),
            );
            let result = a.mul_add(m, -b);
            record_fused(ctx, a, m, -b, result);
            fp_write(ctx, &instr, result)
        }
        opcode::FNMADDX => {
            let (a, m, b) = (
                ctx.gekko.read_fpr(instr.ra()),
                ctx.gekko.read_fpr(instr.fc()),
                ctx.gekko.read_fpr(instr.rb()),
            );
            let t = a.mul_add(m, b);
            let result = super::neg_unless_nan(t);
            record_fused(ctx, a, m, b, result);
            fp_write(ctx, &instr, result);
        }
        opcode::FNMSUBX => {
            let (a, m, b) = (
                ctx.gekko.read_fpr(instr.ra()),
                ctx.gekko.read_fpr(instr.fc()),
                ctx.gekko.read_fpr(instr.rb()),
            );
            let t = a.mul_add(m, -b);
            let result = super::neg_unless_nan(t);
            record_fused(ctx, a, m, -b, result);
            fp_write(ctx, &instr, result);
        }
        opcode::FADDSX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = (a + b) as f32 as f64;
            record_arith(ctx, ArithOp::Add, a, b, result);
            fp_write_single(ctx, &instr, result)
        }
        opcode::FSUBSX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = (a - b) as f32 as f64;
            record_arith(ctx, ArithOp::Sub, a, b, result);
            fp_write_single(ctx, &instr, result)
        }
        opcode::FMULSX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), super::round_frc(ctx.gekko.read_fpr(instr.fc())));
            let result = (a * b) as f32 as f64;
            record_arith(ctx, ArithOp::Mul, a, b, result);
            fp_write_single(ctx, &instr, result)
        }
        opcode::FDIVSX => {
            let (a, b) = (ctx.gekko.read_fpr(instr.ra()), ctx.gekko.read_fpr(instr.rb()));
            let result = (a / b) as f32 as f64;
            record_arith(ctx, ArithOp::Div, a, b, result);
            fp_write_single(ctx, &instr, result)
        }
        opcode::FMADDSX => fp_write_single(
            ctx,
            &instr,
            ctx.gekko.read_fpr(instr.ra()).mul_add(
                super::round_frc(ctx.gekko.read_fpr(instr.fc())),
                ctx.gekko.read_fpr(instr.rb()),
            ) as f32 as f64,
        ),
        opcode::FMSUBSX => fp_write_single(
            ctx,
            &instr,
            ctx.gekko.read_fpr(instr.ra()).mul_add(
                super::round_frc(ctx.gekko.read_fpr(instr.fc())),
                -ctx.gekko.read_fpr(instr.rb()),
            ) as f32 as f64,
        ),
        opcode::FNMADDSX => {
            let t = ctx.gekko.read_fpr(instr.ra()).mul_add(
                super::round_frc(ctx.gekko.read_fpr(instr.fc())),
                ctx.gekko.read_fpr(instr.rb()),
            ) as f32 as f64;
            fp_write_single(ctx, &instr, super::neg_unless_nan(t));
        }
        opcode::FNMSUBSX => {
            let t = ctx.gekko.read_fpr(instr.ra()).mul_add(
                super::round_frc(ctx.gekko.read_fpr(instr.fc())),
                -ctx.gekko.read_fpr(instr.rb()),
            ) as f32 as f64;
            fp_write_single(ctx, &instr, super::neg_unless_nan(t));
        }
        opcode::FSQRTX => fp_write(ctx, &instr, ctx.gekko.read_fpr(instr.rb()).sqrt()),
        opcode::FSQRTSX => fp_write_single(ctx, &instr, (ctx.gekko.read_fpr(instr.rb()).sqrt()) as f32 as f64),
        opcode::FRESX => {
            let input = ctx.gekko.read_fpr(instr.rb());
            let result = crate::gekko::floating_point::reciprocal_estimate(input.to_bits());
            fp_write_single(ctx, &instr, f64::from_bits(result));
        }
        opcode::FRSQRTEX => {
            let input = ctx.gekko.read_fpr(instr.rb());
            let result = crate::gekko::floating_point::reciprocal_square_root_estimate(input.to_bits());
            fp_write(ctx, &instr, f64::from_bits(result));
        }
        opcode::FSELX => {
            let fa = ctx.gekko.read_fpr(instr.ra());
            let fb = ctx.gekko.read_fpr(instr.rb());
            let fc = ctx.gekko.read_fpr(instr.fc());
            fp_write(ctx, &instr, if fa >= 0.0 { fc } else { fb });
        }

        _ => todo!("FP instruction with OP = {OP:#x}"),
    }

    ctx.check_fp_program_exception();
}

/// Write FP result to fD and optionally update CR1
#[inline(always)]
#[inline(always)]
fn fp_write_converted<const SYSTEM: SystemId>(ctx: &mut System<SYSTEM>, instr: &Instruction, value: f64) {
    // Dolphin's `ConvertToInteger`: NaN and very negative map to 0x8000_0000,
    // but too-large positives (and +inf) clamp to 0x7FFF_FFFF.
    let limit = 0x8000_0000u32 as f64;
    let res = if value.is_nan() {
        0x8000_0000
    } else if value >= limit {
        0x7FFF_FFFF
    } else if value < -limit {
        0x8000_0000
    } else {
        value as i32 as u32
    };
    ctx.gekko.write_fpr(instr.rd(), f64::from_bits(res as u64));
    if instr.rc() {
        ctx.gekko.update_cr1();
    }
}


#[inline(always)]
#[inline(always)]
fn record_fused<const SYSTEM: SystemId>(ctx: &mut System<SYSTEM>, a: f64, b: f64, c: f64, result: f64) {
    ctx.gekko
        .record_fp_causes(crate::gekko::floating_point::fused_causes(a, b, c, result));
}

fn record_arith<const SYSTEM: SystemId>(
    ctx: &mut System<SYSTEM>,
    op: ArithOp,
    a: f64,
    b: f64,
    result: f64,
) {
    ctx.gekko
        .record_fp_causes(crate::gekko::floating_point::arithmetic_causes(op, a, b, result));
}

fn fp_write<const SYSTEM: SystemId>(ctx: &mut System<SYSTEM>, instr: &Instruction, val: f64) {
    ctx.gekko.write_fpr(instr.rd(), val);
    if instr.rc() {
        ctx.gekko.update_cr1();
    }
}

/// Write single-precision FP result to fD.
/// On Gekko, single-precision instructions duplicate the result into both ps0 and ps1.
#[inline(always)]
fn fp_write_single<const SYSTEM: SystemId>(ctx: &mut System<SYSTEM>, instr: &Instruction, val: f64) {
    ctx.gekko.write_fpr(instr.rd(), val);
    ctx.gekko.write_ps1(instr.rd(), val);
    if instr.rc() {
        ctx.gekko.update_cr1();
    }
}
