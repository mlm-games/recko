use crate::hollywood::starlet::hle::{DeviceContext, IPC_EINVAL, IosDevice};

const IOCTL_VIDIMMING: u32 = 0x5001;

pub struct Immediate;

impl IosDevice for Immediate {
    fn ioctl(
        &mut self,
        ctx: &mut DeviceContext<'_>,
        cmd: u32,
        in_ptr: u32,
        in_len: u32,
        out_ptr: u32,
        out_len: u32,
    ) -> i32 {
        match cmd {
            IOCTL_VIDIMMING => 0,
            _ => {
                tracing::warn!(
                    device = &ctx.device_path,
                    cmd = format!("{cmd:#010X}"),
                    in_buf = ctx
                .mmio
                .phys_slice_checked(in_ptr, in_len as usize)
                .map(|b| format!("{b:02X?}"))
                .unwrap_or_default(),
                    in_len,
                    out_buf = ctx
                .mmio
                .phys_slice_checked(out_ptr, out_len as usize)
                .map(|b| format!("{b:02X?}"))
                .unwrap_or_default(),
                    out_len,
                    "STM_Immediate: unimplemented ioctl"
                );
                IPC_EINVAL
            }
        }
    }
}
