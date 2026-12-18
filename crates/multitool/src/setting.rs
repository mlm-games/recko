use crate::cli::Action;

use std::{fs, process};

use image::settings::{SIZE, Writer};

fn decode_blob(data: &[u8]) -> String {
    image::settings::decode(data)
}

fn encode_text(text: &str) -> Result<Vec<u8>, String> {
    let mut writer = Writer::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if !line.contains('=') {
            return Err(format!("line {}: expected KEY=VALUE", idx + 1));
        }

        writer.write_line(&format!("{line}\r\n"));
    }

    if writer.overflowed() {
        return Err(format!("content exceeds the {SIZE:#x}-byte setting.txt size"));
    }

    Ok(writer.finish())
}

fn default_output(name: &str, action: Action) -> String {
    match action {
        Action::Decode => format!("{name}.decoded"),
        Action::Encode => name
            .strip_suffix(".decoded")
            .map(str::to_string)
            .unwrap_or_else(|| format!("{name}.bin")),
    }
}

pub fn process(file: &str, output: Option<&str>, action: Action) {
    let data = crate::read_file_or_exit(file);
    let out_path = crate::resolve_output(file, output, |name| self::default_output(name, action));

    let result = match action {
        Action::Decode => self::decode(file, &data, &out_path),
        Action::Encode => self::encode(file, &data, &out_path),
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn decode(file: &str, data: &[u8], out_path: &str) -> Result<(), String> {
    if data.len() != SIZE {
        eprintln!("warning: expected {SIZE:#x} bytes, got {:#x}", data.len());
    }

    let text = self::decode_blob(data);
    println!("Decoding: {file}");
    print!("{text}");

    fs::write(out_path, text.as_bytes()).map_err(|e| format!("failed to write {out_path}: {e}"))?;
    println!("  output (text): {out_path}");
    Ok(())
}

fn encode(file: &str, data: &[u8], out_path: &str) -> Result<(), String> {
    let text = std::str::from_utf8(data).map_err(|_| "input is not valid UTF-8 text".to_string())?;
    let blob = self::encode_text(text)?;

    println!("Encoding: {file}");
    fs::write(out_path, &blob).map_err(|e| format!("failed to write {out_path}: {e}"))?;
    println!("  output (binary): {out_path}");
    Ok(())
}
