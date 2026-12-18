/// setting.txt on the NAND is a 0x100-byte block XOR-obfuscated with a
/// rotating 32-bit key, shared by the emulator and the multitool CLI.

pub const SIZE: usize = 0x100;
pub const SEED: u32 = 0x73B5_DBFA;

pub fn decode(data: &[u8]) -> String {
    let data = &data[..data.len().min(SIZE)];
    let content_len = data.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);

    let mut key = SEED;
    let mut out = String::new();
    for &b in &data[..content_len] {
        let plain = b ^ (key as u8);
        key = key.rotate_left(1);
        if plain != b'\r' {
            out.push(plain as char);
        }
    }
    out
}

pub struct Writer {
    buffer: [u8; SIZE],
    position: usize,
    key: u32,
    overflowed: bool,
}

impl Default for Writer {
    fn default() -> Self {
        Self {
            buffer: [0; SIZE],
            position: 0,
            key: SEED,
            overflowed: false,
        }
    }
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_line(&mut self, line: &str) {
        loop {
            let old_position = self.position;
            let old_key = self.key;
            for b in line.bytes() {
                self.write_byte(b);
            }

            if !self.buffer[old_position..self.position].contains(&0) {
                return;
            }

            self.position = old_position;
            self.key = old_key;
            self.write_byte(b'\n');
        }
    }

    pub fn write_byte(&mut self, b: u8) {
        if self.position >= self.buffer.len() {
            self.overflowed = true;
            return;
        }

        self.buffer[self.position] = b ^ (self.key as u8);
        self.position += 1;
        self.key = self.key.rotate_left(1);
    }

    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    pub fn finish(self) -> Vec<u8> {
        self.buffer.to_vec()
    }
}
