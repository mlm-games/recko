use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(feature = "hooks-mut-traps")]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use recko::hooks::{AddressFilter, BusAddressFilter, HookFilters, HookFlags, HookState, Host};
use recko::system::{System, SystemId};
use mlua::{Function, Lua, RegistryKey, Result as LuaResult, Table, UserDataMethods, Value};

pub struct LuaHost {
    lua: Lua,
    flags: HookFlags,
    #[cfg(feature = "hooks-mut-traps")]
    refresh_requested: Arc<AtomicBool>,
    cpu_pre: CpuHookDispatch,
    cpu_post: CpuHookDispatch,
    bus_read_pre: BusHookDispatch,
    bus_read_post: BusHookDispatch,
    bus_write_pre: BusHookDispatch,
    bus_write_post: BusHookDispatch,
}

type CpuHookDispatch = HashMap<u32, LuaCallback>;

struct LoadedDispatches {
    state: HookState,
    cpu_pre: CpuHookDispatch,
    cpu_post: CpuHookDispatch,
    bus_read_pre: BusHookDispatch,
    bus_read_post: BusHookDispatch,
    bus_write_pre: BusHookDispatch,
    bus_write_post: BusHookDispatch,
}

#[derive(Default)]
struct BusHookDispatch {
    virt_traps: HashMap<u32, LuaCallback>,
    phys_traps: HashMap<u32, LuaCallback>,
}

impl BusHookDispatch {
    fn has_handler(&self) -> bool {
        !self.virt_traps.is_empty() || !self.phys_traps.is_empty()
    }

    fn resolve(&self, virt_addr: u32, phys_addr: u32) -> Option<&LuaCallback> {
        self.virt_traps
            .get(&virt_addr)
            .or_else(|| self.phys_traps.get(&phys_addr))
    }

    fn filter(&self) -> BusAddressFilter {
        BusAddressFilter {
            virt: AddressFilter::from_addresses(self.virt_traps.keys().copied()),
            phys: AddressFilter::from_addresses(self.phys_traps.keys().copied()),
        }
    }
}

impl LoadedDispatches {
    fn from_lua(lua: &Lua) -> LuaResult<Self> {
        let globals = lua.globals();
        let trap_root = load_optional_table(&globals, "traps", "traps")?;
        let cpu_pre_traps = match trap_root.as_ref() {
            Some(root) => load_optional_table(root, "cpu_pre", "traps.cpu_pre")?,
            None => None,
        };
        let cpu_post_traps = match trap_root.as_ref() {
            Some(root) => load_optional_table(root, "cpu_post", "traps.cpu_post")?,
            None => None,
        };

        let cpu_pre = load_address_traps(lua, cpu_pre_traps.as_ref(), "traps.cpu_pre")?;
        let cpu_post = load_address_traps(lua, cpu_post_traps.as_ref(), "traps.cpu_post")?;
        let bus_read_pre = load_bus_dispatch(lua, trap_root.as_ref(), "bus_read_pre")?;
        let bus_read_post = load_bus_dispatch(lua, trap_root.as_ref(), "bus_read_post")?;
        let bus_write_pre = load_bus_dispatch(lua, trap_root.as_ref(), "bus_write_pre")?;
        let bus_write_post = load_bus_dispatch(lua, trap_root.as_ref(), "bus_write_post")?;

        let mut flags = HookFlags::empty();
        if !cpu_pre.is_empty() {
            flags |= HookFlags::CPU_PRE;
        }
        if !cpu_post.is_empty() {
            flags |= HookFlags::CPU_POST;
        }
        if bus_read_pre.has_handler() {
            flags |= HookFlags::BUS_READ_PRE;
        }
        if bus_read_post.has_handler() {
            flags |= HookFlags::BUS_READ_POST;
        }
        if bus_write_pre.has_handler() {
            flags |= HookFlags::BUS_WRITE_PRE;
        }
        if bus_write_post.has_handler() {
            flags |= HookFlags::BUS_WRITE_POST;
        }

        Ok(Self {
            state: HookState {
                flags,
                filters: HookFilters {
                    cpu_pre: AddressFilter::from_addresses(cpu_pre.keys().copied()),
                    cpu_post: AddressFilter::from_addresses(cpu_post.keys().copied()),
                    bus_read_pre: bus_read_pre.filter(),
                    bus_read_post: bus_read_post.filter(),
                    bus_write_pre: bus_write_pre.filter(),
                    bus_write_post: bus_write_post.filter(),
                },
            },
            cpu_pre,
            cpu_post,
            bus_read_pre,
            bus_read_post,
            bus_write_pre,
            bus_write_post,
        })
    }
}

enum LuaCallback {
    Stored(RegistryKey),
}

impl LuaCallback {
    fn from_function(lua: &Lua, function: Function) -> LuaResult<Self> {
        Ok(Self::Stored(lua.create_registry_value(function)?))
    }

    fn from_value(lua: &Lua, value: Value, context: &str) -> LuaResult<Self> {
        match value {
            Value::Function(function) => Self::from_function(lua, function),
            other => Err(mlua::Error::runtime(format!(
                "{context} must map to a Lua function, got {}",
                other.type_name()
            ))),
        }
    }

    fn resolve(&self, lua: &Lua) -> LuaResult<Function> {
        match self {
            Self::Stored(key) => lua.registry_value(key),
        }
    }
}

impl LuaHost {
    pub fn from_file(path: &str) -> LuaResult<Self> {
        let source = std::fs::read_to_string(path).map_err(|e| mlua::Error::runtime(e.to_string()))?;
        Self::from_source(path, &source)
    }

    pub fn from_source(name: &str, source: &str) -> LuaResult<Self> {
        let lua = Lua::new();
        #[cfg(feature = "hooks-mut-traps")]
        let refresh_requested = Arc::new(AtomicBool::new(false));

        let log_fn = lua.create_function(|_, msg: String| {
            tracing::info!(target: "lua", "{}", msg);
            Ok(())
        })?;
        lua.globals().set("log", log_fn)?;

        let script_dirs: Arc<Mutex<Vec<PathBuf>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(parent) = std::path::Path::new(name).parent() {
            script_dirs.lock().unwrap().push(parent.to_path_buf());
        }
        let include_dirs = Arc::clone(&script_dirs);
        let include_fn = lua.create_function(move |lua, path: String| {
            let resolved = {
                let stack = include_dirs.lock().unwrap();
                let base = stack.last().cloned().unwrap_or_default();
                base.join(&path)
            };
            let source = std::fs::read_to_string(&resolved)
                .map_err(|e| mlua::Error::runtime(format!("include {resolved:?}: {e}")))?;
            let pushed = resolved.parent().map(|p| p.to_path_buf());
            if let Some(ref d) = pushed {
                include_dirs.lock().unwrap().push(d.clone());
            }
            let result = lua.load(&source).set_name(resolved.to_string_lossy().as_ref()).exec();
            if pushed.is_some() {
                include_dirs.lock().unwrap().pop();
            }
            result
        })?;
        lua.globals().set("include", include_fn)?;

        #[cfg(feature = "hooks-mut-traps")]
        {
            let refresh_requested_fn = refresh_requested.clone();
            let refresh_fn = lua.create_function(move |_, ()| {
                refresh_requested_fn.store(true, Ordering::Relaxed);
                Ok(())
            })?;
            lua.globals().set("refresh_traps", refresh_fn)?;
        }

        lua.load(source).set_name(name).exec()?;

        let mut host = LuaHost {
            lua,
            flags: HookFlags::empty(),
            #[cfg(feature = "hooks-mut-traps")]
            refresh_requested,
            cpu_pre: CpuHookDispatch::default(),
            cpu_post: CpuHookDispatch::default(),
            bus_read_pre: BusHookDispatch::default(),
            bus_read_post: BusHookDispatch::default(),
            bus_write_pre: BusHookDispatch::default(),
            bus_write_post: BusHookDispatch::default(),
        };
        host.reload_dispatches()?;
        Ok(host)
    }

    fn reload_dispatches(&mut self) -> LuaResult<HookState> {
        let loaded = LoadedDispatches::from_lua(&self.lua)?;
        let state = loaded.state.clone();
        self.flags = state.flags;
        self.cpu_pre = loaded.cpu_pre;
        self.cpu_post = loaded.cpu_post;
        self.bus_read_pre = loaded.bus_read_pre;
        self.bus_read_post = loaded.bus_read_post;
        self.bus_write_pre = loaded.bus_write_pre;
        self.bus_write_post = loaded.bus_write_post;
        self.lua.expire_registry_values();
        #[cfg(feature = "hooks-mut-traps")]
        self.refresh_requested.store(false, Ordering::Relaxed);
        Ok(state)
    }

    fn register_emu_methods<const SYSTEM: SystemId>(methods: &mut impl UserDataMethods<SystemRef<SYSTEM>>) {
        methods.add_method("gpr", |_, this, i: u8| {
            Ok(this.gekko.read_gpr(register_index(i)?))
        });
        methods.add_method_mut("set_gpr", |_, this, (i, val): (u8, u32)| {
            this.gekko.write_gpr(register_index(i)?, val);
            Ok(())
        });
        methods.add_method("fpr", |_, this, i: u8| {
            Ok(this.gekko.read_fpr(register_index(i)?))
        });
        methods.add_method_mut("set_fpr", |_, this, (i, val): (u8, f64)| {
            this.gekko.write_fpr(register_index(i)?, val);
            Ok(())
        });
        methods.add_method("ps1", |_, this, i: u8| {
            Ok(this.gekko.read_ps1(register_index(i)?))
        });
        methods.add_method_mut("set_ps1", |_, this, (i, val): (u8, f64)| {
            this.gekko.write_ps1(register_index(i)?, val);
            Ok(())
        });
        methods.add_method("pc", |_, this, ()| Ok(this.gekko.pc));
        methods.add_method_mut("set_pc", |_, this, val: u32| {
            // A pre-hook runs before the core derives cia/nia from pc, so
            // both have to move for the write to survive either phase.
            this.gekko.pc = val;
            this.gekko.nia = val;
            Ok(())
        });
        methods.add_method("lr", |_, this, ()| Ok(this.gekko.spr.lr));
        methods.add_method_mut("set_lr", |_, this, val: u32| {
            this.gekko.spr.lr = val;
            Ok(())
        });
        methods.add_method("ctr", |_, this, ()| Ok(this.gekko.spr.ctr));
        methods.add_method_mut("set_ctr", |_, this, val: u32| {
            this.gekko.spr.ctr = val;
            Ok(())
        });
        methods.add_method("cr", |_, this, ()| Ok(this.gekko.cr.raw()));
        methods.add_method("msr", |_, this, ()| Ok(this.gekko.msr.raw()));
        methods.add_method("xer", |_, this, ()| Ok(this.gekko.spr.xer.raw()));
        methods.add_method("fpscr", |_, this, ()| Ok(this.gekko.fpscr.raw()));
        methods.add_method("cycles", |_, this, ()| Ok(this.scheduler.cycles));

        methods.add_method("read_u8", |_, this, addr: u32| Ok(this.mmio.virt_read_u8(addr)));
        methods.add_method("read_u16", |_, this, addr: u32| Ok(this.mmio.virt_read_u16(addr)));
        methods.add_method("read_u32", |_, this, addr: u32| Ok(this.mmio.virt_read_u32(addr)));
        methods.add_method_mut("write_u8", |_, this, (addr, val): (u32, u8)| {
            this.mmio.virt_write_u8(addr, val);
            Ok(())
        });
        methods.add_method_mut("write_u16", |_, this, (addr, val): (u32, u16)| {
            this.mmio.virt_write_u16(addr, val);
            Ok(())
        });
        methods.add_method_mut("write_u32", |_, this, (addr, val): (u32, u32)| {
            this.mmio.virt_write_u32(addr, val);
            Ok(())
        });
        methods.add_method("read_phys_u8", |_, this, addr: u32| Ok(this.mmio.phys_read_u8(addr)));
        methods.add_method("read_phys_u16", |_, this, addr: u32| Ok(this.mmio.phys_read_u16(addr)));
        methods.add_method("read_phys_u32", |_, this, addr: u32| Ok(this.mmio.phys_read_u32(addr)));
        methods.add_method_mut("write_phys_u8", |_, this, (addr, val): (u32, u8)| {
            this.mmio.phys_write_u8(addr, val);
            Ok(())
        });
        methods.add_method_mut("write_phys_u16", |_, this, (addr, val): (u32, u16)| {
            this.mmio.phys_write_u16(addr, val);
            Ok(())
        });
        methods.add_method_mut("write_phys_u32", |_, this, (addr, val): (u32, u32)| {
            this.mmio.phys_write_u32(addr, val);
            Ok(())
        });
        methods.add_method("virt_to_phys", |_, _this, addr: u32| {
            Ok(recko::mmio::virt_to_phys(addr))
        });
    }

    fn call_cpu_hook<const SYSTEM: SystemId>(
        &self,
        hook_name: &str,
        callback: &LuaCallback,
        emu: &mut System<SYSTEM>,
    ) -> LuaResult<()> {
        self.lua
            .scope(|scope| {
                let ud = scope.create_userdata(SystemRef::<SYSTEM>(emu as *mut System<SYSTEM>))?;
                let func = callback.resolve(&self.lua)?;
                func.call::<()>(&ud)
            })
            .map_err(|err| annotate_hook_error(hook_name, err))
    }

    fn call_bus_read_pre_hook<const SYSTEM: SystemId>(
        &self,
        hook_name: &str,
        callback: &LuaCallback,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
    ) -> LuaResult<Option<u32>> {
        self.lua
            .scope(|scope| {
                let ud = scope.create_userdata(SystemRef::<SYSTEM>(emu as *mut System<SYSTEM>))?;
                let func = callback.resolve(&self.lua)?;
                func.call::<Option<u32>>((&ud, virt_addr, phys_addr, size))
            })
            .map_err(|err| annotate_hook_error(hook_name, err))
    }

    fn call_bus_read_post_hook<const SYSTEM: SystemId>(
        &self,
        hook_name: &str,
        callback: &LuaCallback,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
        value: u32,
    ) -> LuaResult<Option<u32>> {
        self.lua
            .scope(|scope| {
                let ud = scope.create_userdata(SystemRef::<SYSTEM>(emu as *mut System<SYSTEM>))?;
                let func = callback.resolve(&self.lua)?;
                func.call::<Option<u32>>((&ud, virt_addr, phys_addr, size, value))
            })
            .map_err(|err| annotate_hook_error(hook_name, err))
    }

    fn call_bus_write_pre_hook<const SYSTEM: SystemId>(
        &self,
        hook_name: &str,
        callback: &LuaCallback,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
        value: u32,
    ) -> LuaResult<Option<u32>> {
        self.lua
            .scope(|scope| {
                let ud = scope.create_userdata(SystemRef::<SYSTEM>(emu as *mut System<SYSTEM>))?;
                let func = callback.resolve(&self.lua)?;
                func.call::<Option<u32>>((&ud, virt_addr, phys_addr, size, value))
            })
            .map_err(|err| annotate_hook_error(hook_name, err))
    }

    fn call_bus_write_post_hook<const SYSTEM: SystemId>(
        &self,
        hook_name: &str,
        callback: &LuaCallback,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
        value: u32,
    ) -> LuaResult<()> {
        self.lua
            .scope(|scope| {
                let ud = scope.create_userdata(SystemRef::<SYSTEM>(emu as *mut System<SYSTEM>))?;
                let func = callback.resolve(&self.lua)?;
                func.call::<()>((&ud, virt_addr, phys_addr, size, value))
            })
            .map_err(|err| annotate_hook_error(hook_name, err))
    }
}

fn annotate_hook_error(hook_name: &str, err: mlua::Error) -> mlua::Error {
    mlua::Error::runtime(format!("{hook_name} failed: {err}"))
}

fn log_hook_error(hook_name: &str, err: &mlua::Error) {
    tracing::error!(hook = hook_name, error = %err, "script hook failed");
}

fn load_optional_table(parent: &Table, key: &str, context: &str) -> LuaResult<Option<Table>> {
    match parent.get::<Value>(key)? {
        Value::Nil => Ok(None),
        Value::Table(table) => Ok(Some(table)),
        other => Err(mlua::Error::runtime(format!(
            "{context} must be a table, got {}",
            other.type_name()
        ))),
    }
}

fn load_address_traps(lua: &Lua, table: Option<&Table>, context: &str) -> LuaResult<HashMap<u32, LuaCallback>> {
    let Some(table) = table else {
        return Ok(HashMap::new());
    };

    let mut traps = HashMap::new();
    for pair in table.pairs::<Value, Value>() {
        let (key, value) = pair?;
        let address = parse_address_key(key, context)?;
        let callback = LuaCallback::from_value(lua, value, context)?;
        traps.insert(address, callback);
    }
    Ok(traps)
}

fn load_bus_dispatch(lua: &Lua, trap_root: Option<&Table>, trap_name: &str) -> LuaResult<BusHookDispatch> {
    let trap_table = trap_root
        .map(|root| load_optional_table(root, trap_name, &format!("traps.{trap_name}")))
        .transpose()?
        .flatten();

    let mut dispatch = BusHookDispatch::default();

    let Some(table) = trap_table else {
        return Ok(dispatch);
    };

    let virt_table = load_optional_table(&table, "virt", &format!("traps.{trap_name}.virt"))?;
    let phys_table = load_optional_table(&table, "phys", &format!("traps.{trap_name}.phys"))?;

    if virt_table.is_some() || phys_table.is_some() {
        dispatch.virt_traps = load_address_traps(lua, virt_table.as_ref(), &format!("traps.{trap_name}.virt"))?;
        dispatch.phys_traps = load_address_traps(lua, phys_table.as_ref(), &format!("traps.{trap_name}.phys"))?;
    } else {
        dispatch.virt_traps = load_address_traps(lua, Some(&table), &format!("traps.{trap_name}"))?;
    }

    Ok(dispatch)
}

/// GPR/FPR index from a script, bounded before the emulator's unchecked
/// register accessors see it.
fn register_index(i: u8) -> LuaResult<u8> {
    if i < 32 {
        Ok(i)
    } else {
        Err(mlua::Error::runtime(format!(
            "register index {i} out of range (0..32)"
        )))
    }
}

fn parse_address_key(value: Value, context: &str) -> LuaResult<u32> {
    match value {
        Value::Integer(address) if address >= 0 => u32::try_from(address)
            .map_err(|_| mlua::Error::runtime(format!("{context} key {address} does not fit in 32 bits"))),
        Value::Number(address) if address.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(&address) => {
            Ok(address as u32)
        }
        other => Err(mlua::Error::runtime(format!(
            "{context} keys must be integer addresses, got {}",
            other.type_name()
        ))),
    }
}

struct SystemRef<const SYSTEM: SystemId>(*mut System<SYSTEM>);

unsafe impl<const SYSTEM: SystemId> Send for SystemRef<SYSTEM> {}

impl<const SYSTEM: SystemId> mlua::UserData for SystemRef<SYSTEM> {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        LuaHost::register_emu_methods::<SYSTEM>(methods);
    }
}

impl<const SYSTEM: SystemId> std::ops::Deref for SystemRef<SYSTEM> {
    type Target = System<SYSTEM>;

    fn deref(&self) -> &System<SYSTEM> {
        unsafe { &*self.0 }
    }
}

impl<const SYSTEM: SystemId> std::ops::DerefMut for SystemRef<SYSTEM> {
    fn deref_mut(&mut self) -> &mut System<SYSTEM> {
        unsafe { &mut *self.0 }
    }
}

impl<const SYSTEM: SystemId> Host<SYSTEM> for LuaHost {
    fn hook_state(&self) -> HookState {
        HookState {
            flags: self.flags,
            filters: HookFilters {
                cpu_pre: AddressFilter::from_addresses(self.cpu_pre.keys().copied()),
                cpu_post: AddressFilter::from_addresses(self.cpu_post.keys().copied()),
                bus_read_pre: self.bus_read_pre.filter(),
                bus_read_post: self.bus_read_post.filter(),
                bus_write_pre: self.bus_write_pre.filter(),
                bus_write_post: self.bus_write_post.filter(),
            },
        }
    }

    #[cfg(feature = "hooks-mut-traps")]
    fn force_refresh_traps(&mut self) -> Result<HookState, String> {
        self.reload_dispatches().map_err(|err| err.to_string())
    }

    #[cfg(feature = "hooks-mut-traps")]
    fn take_pending_hook_state(&mut self) -> Result<Option<HookState>, String> {
        if !self.refresh_requested.swap(false, Ordering::Relaxed) {
            return Ok(None);
        }

        match self.reload_dispatches() {
            Ok(state) => Ok(Some(state)),
            Err(err) => {
                self.refresh_requested.store(true, Ordering::Relaxed);
                Err(err.to_string())
            }
        }
    }

    fn on_cpu_pre(&mut self, emu: &mut System<SYSTEM>) {
        let pc = emu.gekko.pc;
        if let Some(callback) = self.cpu_pre.get(&pc)
            && let Err(err) = self.call_cpu_hook("cpu_pre", callback, emu)
        {
            log_hook_error("cpu_pre", &err);
        }
    }

    fn on_cpu_post(&mut self, emu: &mut System<SYSTEM>) {
        let pc = emu.gekko.cia;
        if let Some(callback) = self.cpu_post.get(&pc)
            && let Err(err) = self.call_cpu_hook("cpu_post", callback, emu)
        {
            log_hook_error("cpu_post", &err);
        }
    }

    fn on_bus_read_pre(&mut self, emu: &mut System<SYSTEM>, virt_addr: u32, phys_addr: u32, size: u8) -> Option<u32> {
        let callback = self.bus_read_pre.resolve(virt_addr, phys_addr)?;
        match self.call_bus_read_pre_hook("bus_read_pre", callback, emu, virt_addr, phys_addr, size) {
            Ok(value) => value,
            Err(err) => {
                log_hook_error("bus_read_pre", &err);
                None
            }
        }
    }

    fn on_bus_read_post(
        &mut self,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
        value: u32,
    ) -> u32 {
        if let Some(callback) = self.bus_read_post.resolve(virt_addr, phys_addr) {
            match self.call_bus_read_post_hook("bus_read_post", callback, emu, virt_addr, phys_addr, size, value) {
                Ok(Some(v)) => return v,
                Ok(None) => {}
                Err(err) => log_hook_error("bus_read_post", &err),
            }
        }
        value
    }

    fn on_bus_write_pre(
        &mut self,
        emu: &mut System<SYSTEM>,
        virt_addr: u32,
        phys_addr: u32,
        size: u8,
        value: u32,
    ) -> u32 {
        let Some(callback) = self.bus_write_pre.resolve(virt_addr, phys_addr) else {
            return value;
        };

        match self.call_bus_write_pre_hook("bus_write_pre", callback, emu, virt_addr, phys_addr, size, value) {
            Ok(Some(updated)) => updated,
            Ok(None) => value,
            Err(err) => {
                log_hook_error("bus_write_pre", &err);
                value
            }
        }
    }

    fn on_bus_write_post(&mut self, emu: &mut System<SYSTEM>, virt_addr: u32, phys_addr: u32, size: u8, value: u32) {
        if let Some(callback) = self.bus_write_post.resolve(virt_addr, phys_addr)
            && let Err(err) =
                self.call_bus_write_post_hook("bus_write_post", callback, emu, virt_addr, phys_addr, size, value)
        {
            log_hook_error("bus_write_post", &err);
        }
    }
}
