use image::Dvd;
use image::dvd::{DVD_APPLOADER_OFFSET, FstNode};
use owo_colors::OwoColorize;
use termtree::Tree;

pub fn info(data: Vec<u8>) {
    let dvd = match image::try_load_dvd(data) {
        Ok(dvd) => dvd,
        Err(error) => {
            eprintln!("failed to load disc image: {error}");
            std::process::exit(1);
        }
    };
    let header = dvd.header();
    let apploader = dvd.apploader();

    let game_name = String::from_utf8_lossy(&header.game_name);
    let game_name = game_name.trim_end_matches('\0');

    println!("  {:<24} {}", "Game Name:".bold(), game_name);
    println!(
        "  {:<24} {}",
        "Game Code:".bold(),
        String::from_utf8_lossy(&header.game_code)
    );
    println!(
        "  {:<24} {}",
        "Maker Code:".bold(),
        String::from_utf8_lossy(&header.maker_code)
    );
    println!(
        "  {:<24} {} / {}",
        "Disk / Version:".bold(),
        header.disk_id,
        header.version
    );
    println!("  {:<24} {:08X}", "Magic:".bold(), header.magic());
    println!(
        "  {:<24} {}",
        "Apploader Date:".bold(),
        String::from_utf8_lossy(&apploader.timestamp)
    );
    println!(
        "  {:<24} {:08X}",
        "Apploader Entrypoint:".bold(),
        apploader.entrypoint.get()
    );
    println!(
        "  {:<24} {:08X}",
        "Main DOL Offset:".bold(),
        header.offset_main_executable.get()
    );
    println!(
        "  {:<24} {:08X} ({} bytes)",
        "FST Offset:".bold(),
        header.offset_filesystem.get(),
        header.filesystem_size.get()
    );

    let filesystem = self::read_filesystem(dvd.as_ref());
    println!();
    println!("{}", self::build_tree(&filesystem));
}

fn read_filesystem(dvd: &dyn Dvd) -> FstNode {
    let header = dvd.header();
    let fst_offset = header.offset_filesystem.get() as usize;
    let fst_size = header.filesystem_size.get() as usize;
    let mut buf = vec![0u8; fst_size];
    dvd.read_disc_into(fst_offset, &mut buf);
    let file_offset_shift = if header.is_wii() { 2 } else { 0 };
    FstNode::parse(&buf, file_offset_shift)
}

fn build_tree(node: &FstNode) -> Tree<String> {
    match node {
        FstNode::Directory { name, children } => {
            let label = if name.is_empty() {
                "/".blue().bold().to_string()
            } else {
                format!("{}", name.blue().bold())
            };
            let mut tree = Tree::new(label);
            for child in children {
                tree.push(self::build_tree(child));
            }
            tree
        }
        FstNode::File { name, size, .. } => {
            let label = format!("{} {}", name, format!("({size} bytes)").dimmed());
            Tree::new(label)
        }
    }
}

const RVZ_MAGIC: [u8; 4] = [b'R', b'V', b'Z', 0x01];

pub fn extract(data: Vec<u8>) {
    // A Wii ISO keeps its filesystem and executables inside an encrypted
    // partition, so raw reads only ever yield ciphertext. RVZ decrypts.
    let wii_iso = data.get(0x18..0x1C) == Some(&image::WII_MAGIC[..]) && !data.starts_with(&RVZ_MAGIC);
    let dvd = match image::try_load_dvd(data) {
        Ok(dvd) => dvd,
        Err(error) => {
            eprintln!("failed to load disc image: {error}");
            std::process::exit(1);
        }
    };
    let output_path = std::path::Path::new("output");

    if wii_iso {
        println!("Wii ISO extraction is not supported, use .rvz");
        return;
    }
    let filesystem = self::read_filesystem(dvd.as_ref());
    self::extract_filesystem(dvd.as_ref(), &filesystem, output_path);
    self::extract_apploader(dvd.as_ref(), output_path);
    self::extract_main_dol(dvd.as_ref(), output_path);
    println!("Extracted disc contents to {}", output_path.display());
}

/// Join an FST name onto `path`, refusing anything that is not a single
/// plain component so an image cannot escape the output directory.
fn child_path(path: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    if name.is_empty() {
        return Some(path.to_path_buf());
    }

    let mut components = std::path::Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Some(path.join(name)),
        _ => None,
    }
}

fn extract_filesystem(dvd: &dyn Dvd, node: &FstNode, path: &std::path::Path) {
    match node {
        FstNode::Directory { name, children } => {
            let Some(dir_path) = self::child_path(path, name) else {
                println!("Skipping directory with an unsafe name: {name:?}");
                return;
            };
            if let Err(err) = std::fs::create_dir_all(&dir_path) {
                println!("Failed to create {}: {err}", dir_path.display());
                return;
            }
            for child in children {
                self::extract_filesystem(dvd, child, &dir_path);
            }
        }
        FstNode::File { name, offset, size } => {
            let Some(file_path) = self::child_path(path, name) else {
                println!("Skipping file with an unsafe name: {name:?}");
                return;
            };

            let offset = u64::from(*offset);
            let available = dvd.disc_size().saturating_sub(offset);
            let declared = u64::from(*size);
            let size = declared.min(available) as usize;
            if declared > available {
                println!("Truncating {name}: size runs past the end of the disc");
            }

            let mut data = vec![0u8; size];
            dvd.read_disc_into(offset as usize, &mut data);
            match std::fs::write(&file_path, &data) {
                Ok(()) => println!("Extracted file: {}", file_path.display()),
                Err(err) => println!("Failed to write {}: {err}", file_path.display()),
            }
        }
    }
}

fn extract_apploader(dvd: &dyn Dvd, path: &std::path::Path) {
    let offset = DVD_APPLOADER_OFFSET as u64;
    let available = dvd.disc_size().saturating_sub(offset);
    let declared = u64::from(dvd.apploader().size.get());
    let size = declared.min(available) as usize;
    if declared > available {
        println!("Truncating apploader: size runs past the end of the disc");
    }

    let mut data = vec![0u8; size];
    dvd.read_disc_into(offset as usize, &mut data);
    match std::fs::write(path.join("apploader.bin"), &data) {
        Ok(()) => println!("Extracted apploader.bin ({} bytes)", data.len()),
        Err(err) => println!("Failed to write apploader.bin: {err}"),
    }
}

fn extract_main_dol(dvd: &dyn Dvd, path: &std::path::Path) {
    let dol_offset = dvd.header().offset_main_executable.get() as usize;

    let mut header_bytes = [0u8; 0x100];
    dvd.read_disc_into(dol_offset, &mut header_bytes);

    let word = |offset: usize| u32::from_be_bytes(header_bytes[offset..offset + 4].try_into().unwrap());
    let section_end = (0..7)
        .map(|i| u64::from(word(i * 4)) + u64::from(word(0x90 + i * 4)))
        .chain((0..11).map(|i| u64::from(word(0x1C + i * 4)) + u64::from(word(0xAC + i * 4))))
        .max()
        .unwrap_or(0);
    let dol_size = section_end.min(dvd.disc_size()) as usize;

    let mut full = vec![0u8; dol_size];
    dvd.read_disc_into(dol_offset, &mut full);
    std::fs::write(path.join("main.dol"), &full).unwrap();
}
