#[cfg(feature = "banner")]
pub mod banner;
pub mod settings;
pub mod chunked;
pub mod dol;
pub mod dvd;
pub mod ipl;
pub mod iso;
#[cfg(feature = "rvz")]
pub mod rvz;

#[cfg(feature = "symbols")]
pub mod elf;
#[cfg(feature = "symbols")]
pub mod idb;
#[cfg(feature = "symbols")]
pub mod loader;
pub mod symbols;

pub use chunked::ChunkedData;
pub use dol::Dol;
pub use iso::Iso;
#[cfg(feature = "rvz")]
pub use rvz::Rvz;

use dvd::{Apploader, Header};

/// Wii disc magic word at header offset 0x18.
pub const WII_MAGIC: [u8; 4] = [0x5D, 0x1C, 0x9E, 0xA3];
/// GameCube disc magic word at header offset 0x1C.
pub const GC_MAGIC: [u8; 4] = [0xC2, 0x33, 0x9F, 0x3D];

pub trait Dvd: Send {
    fn header(&self) -> &Header;
    fn apploader(&self) -> &Apploader;
    fn disc_size(&self) -> u64;
    fn read_disc_into(&self, offset: usize, buf: &mut [u8]);
    fn data_partition_offset(&self) -> u64;

    fn read_raw_disc(&self, offset: usize, buf: &mut [u8]);

    fn has_partition(&self, partition_offset: u64) -> bool {
        partition_offset == self.data_partition_offset()
    }

    fn read_partition_into(&self, partition_offset: u64, offset: usize, buf: &mut [u8]) {
        assert_eq!(
            partition_offset,
            self.data_partition_offset(),
            "unsupported disc partition"
        );
        self.read_disc_into(offset, buf);
    }

    /// Returns the data partition's TMD `(size, absolute body offset)`.
    fn tmd_descriptor(&self) -> (u32, usize) {
        self.partition_tmd_descriptor(self.data_partition_offset())
    }

    fn partition_tmd_descriptor(&self, partition_offset: u64) -> (u32, usize) {
        // Partition header layout: ticket at +0, TMD descriptor at +0x2A4:
        // size, then offset (>>2).
        let mut tmd_descriptor = [0u8; 8];
        let header_offset = partition_offset.saturating_add(dvd::PARTITION_TMD_SIZE_OFFSET as u64);
        let header_offset = usize::try_from(header_offset).unwrap_or(usize::MAX);
        self.read_raw_disc(header_offset, &mut tmd_descriptor);
        let size = u32::from_be_bytes(tmd_descriptor[0..4].try_into().unwrap());
        let tmd_offset_field = u32::from_be_bytes(tmd_descriptor[4..8].try_into().unwrap());
        let body = partition_offset
            .saturating_add((tmd_offset_field as u64) << 2)
            .try_into()
            .unwrap_or(usize::MAX);
        (size, body)
    }

    fn tmd_body_offset(&self) -> usize {
        self.tmd_descriptor().1
    }

    fn tmd_ios_title_id(&self) -> u64 {
        assert!(
            self.header().is_wii(),
            "TMD IOS title ID is only applicable to Wii discs"
        );

        let mut ios_title_id = [0u8; 8];
        self.read_raw_disc(self.tmd_body_offset() + dvd::TMD_IOS_TITLE_ID_OFFSET, &mut ios_title_id);
        u64::from_be_bytes(ios_title_id)
    }

    fn tmd_title_id(&self) -> u64 {
        assert!(self.header().is_wii(), "TMD title ID is only applicable to Wii discs");

        let mut title_id = [0u8; 8];
        self.read_raw_disc(self.tmd_body_offset() + dvd::TMD_TITLE_ID_OFFSET, &mut title_id);
        u64::from_be_bytes(title_id)
    }
}

impl<T: Dvd + ?Sized> Dvd for Box<T> {
    fn disc_size(&self) -> u64 {
        (**self).disc_size()
    }

    fn has_partition(&self, partition_offset: u64) -> bool {
        (**self).has_partition(partition_offset)
    }

    fn read_partition_into(&self, partition_offset: u64, offset: usize, buf: &mut [u8]) {
        (**self).read_partition_into(partition_offset, offset, buf);
    }

    fn header(&self) -> &Header {
        (**self).header()
    }

    fn apploader(&self) -> &Apploader {
        (**self).apploader()
    }

    fn read_disc_into(&self, offset: usize, buf: &mut [u8]) {
        (**self).read_disc_into(offset, buf)
    }

    fn data_partition_offset(&self) -> u64 {
        (**self).data_partition_offset()
    }

    fn read_raw_disc(&self, offset: usize, buf: &mut [u8]) {
        (**self).read_raw_disc(offset, buf)
    }

    fn tmd_ios_title_id(&self) -> u64 {
        (**self).tmd_ios_title_id()
    }

    fn tmd_title_id(&self) -> u64 {
        (**self).tmd_title_id()
    }
}

pub fn load_dvd(data: impl Into<ChunkedData>) -> Box<dyn Dvd> {
    match self::try_load_dvd(data) {
        Ok(dvd) => dvd,
        Err(error) => panic!("{error}"),
    }
}

pub fn try_load_dvd(data: impl Into<ChunkedData>) -> Result<Box<dyn Dvd>, String> {
    let data = data.into();
    let data = if data.starts_with(b"PK\x03\x04") {
        ChunkedData::from(self::extract_from_zip(data.into_vec())?)
    } else {
        data
    };

    if data.starts_with(b"RVZ\x01") {
        #[cfg(feature = "rvz")]
        {
            if data.len() < rvz::MIN_HEADER_SIZE {
                return Err(format!(
                    "RVZ image is {} bytes, too small for its header",
                    data.len()
                ));
            }
            Ok(Box::new(Rvz::parse(data)))
        }
        #[cfg(not(feature = "rvz"))]
        {
            Err("RVZ support is not compiled in (enable the `rvz` feature)".into())
        }
    } else {
        Ok(Box::new(Iso::parse(data)))
    }
}

pub fn is_disc_entry(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(".iso") || name.ends_with(".rvz")
}

fn extract_from_zip(data: Vec<u8>) -> Result<Vec<u8>, String> {
    use std::io::Read;

    let len = data.len();
    let cursor = std::io::Cursor::new(data);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|error| format!("failed to open ZIP archive: {error}"))?;
    let index = (0..archive.len())
        .find(|&i| archive.by_index(i).is_ok_and(|entry| self::is_disc_entry(entry.name())))
        .ok_or("no disc image found in ZIP")?;
    let mut entry = archive
        .by_index(index)
        .map_err(|error| format!("failed to read ZIP entry: {error}"))?;

    let mut buf = Vec::with_capacity((entry.size() as usize).min(len));
    entry
        .read_to_end(&mut buf)
        .map_err(|error| format!("failed to read ZIP entry: {error}"))?;
    Ok(buf)
}

pub struct Section {
    pub offset: u32,
    pub vaddr: u32,
    pub size: u32,
}

pub trait Executable {
    fn text_sections(&self) -> &[Section];
    fn data_sections(&self) -> &[Section];
    fn bss(&self) -> (u32, u32);
    fn entry_point(&self) -> u32;
    fn data(&self) -> &[u8];
}
