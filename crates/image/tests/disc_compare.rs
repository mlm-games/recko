use std::path::Path;

fn load(path: &Path) -> Box<dyn image::Dvd> {
    let bytes = std::fs::read(path).expect("disc image readable");
    image::try_load_dvd(bytes).expect("disc image loads")
}

fn compare(label: &str, a: &dyn image::Dvd, b: &dyn image::Dvd, offset: u64, read: impl Fn(&dyn image::Dvd, usize, &mut [u8])) {
    let mut buf_a = vec![0u8; 0x10000];
    let mut buf_b = vec![0u8; 0x10000];
    let mut at = offset as usize;
    while at < offset as usize + 0x4_0000 {
        let len = buf_a.len();
        read(a, at, &mut buf_a);
        read(b, at, &mut buf_b);
        if buf_a != buf_b {
            let first = (0..len).find(|&i| buf_a[i] != buf_b[i]).unwrap();
            panic!("{label} mismatch at {:#x}", at + first);
        }
        at += len;
    }
}

#[test]
#[ignore = "compares two local disc images named by DUSK_DISC_A and DUSK_DISC_B"]
fn disc_images_match() {
    let (Ok(a), Ok(b)) = (std::env::var("DUSK_DISC_A"), std::env::var("DUSK_DISC_B")) else {
        return;
    };
    let a = load(Path::new(&a));
    let b = load(Path::new(&b));
    assert_eq!(a.disc_size(), b.disc_size(), "disc sizes differ");

    compare("raw header", a.as_ref(), b.as_ref(), 0, |d, at, buf| d.read_raw_disc(at, buf));

    let partition = a.data_partition_offset();
    assert_eq!(partition, b.data_partition_offset(), "data partition differs");
    compare("partition", a.as_ref(), b.as_ref(), 0, |d, at, buf| d.read_partition_into(partition, at, buf));
}
