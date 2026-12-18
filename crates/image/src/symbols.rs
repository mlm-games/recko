#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolKind {
    Func,
    Object,
    Other,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub addr: u32,
    pub size: u32,
    pub kind: SymbolKind,
}

pub struct SymbolTable {
    symbols: Vec<Symbol>,
}

impl SymbolTable {
    pub fn new(mut symbols: Vec<Symbol>) -> Self {
        symbols.sort_by_key(|s| s.addr);
        Self { symbols }
    }

    /// Find the symbol containing `addr` (i.e. `sym.addr <= addr < sym.addr + sym.size`)
    pub fn lookup(&self, addr: u32) -> Option<&Symbol> {
        let mut index = self.symbols.partition_point(|s| s.addr <= addr).checked_sub(1)?;
        let group = self.symbols[index].addr;
        loop {
            let symbol = &self.symbols[index];
            if symbol.addr != group {
                return None;
            }
            if addr < symbol.addr.wrapping_add(symbol.size) {
                return Some(symbol);
            }
            index = index.checked_sub(1)?;
        }
    }

    /// Find a symbol whose start address is exactly `addr`
    pub fn lookup_exact(&self, addr: u32) -> Option<&Symbol> {
        let idx = self.symbols.partition_point(|s| s.addr < addr);
        self.symbols.get(idx).filter(|s| s.addr == addr)
    }

    /// Returns `true` if `addr` is the entry point of a function symbol
    pub fn is_function_entry(&self, addr: u32) -> bool {
        self.lookup_exact(addr).is_some_and(|s| s.kind == SymbolKind::Func)
    }
}
