use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

enum Node {
    Dir,
    File(Arc<Mutex<Vec<u8>>>),
}

static NODES: Mutex<BTreeMap<PathBuf, Node>> = Mutex::new(BTreeMap::new());
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn generation() -> u64 {
    GENERATION.load(Ordering::Relaxed)
}

/// Lexically resolve `path` against the live tree: `..` may only pop an
/// existing directory, never a file or a component that was never created.
fn resolve(nodes: &BTreeMap<PathBuf, Node>, path: &Path) -> io::Result<PathBuf> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                if out.as_os_str().is_empty() {
                    continue;
                }
                match nodes.get(&out) {
                    Some(Node::Dir) => {
                        out.pop();
                    }
                    Some(Node::File(_)) => return Err(ErrorKind::NotADirectory.into()),
                    None => return Err(ErrorKind::NotFound.into()),
                }
            }
            Component::Normal(part) => out.push(part),
            _ => {}
        }
    }
    Ok(out)
}

fn parent_is_dir(nodes: &BTreeMap<PathBuf, Node>, path: &Path) -> bool {
    path.parent()
        .is_none_or(|parent| parent.as_os_str().is_empty() || matches!(nodes.get(parent), Some(Node::Dir)))
}

pub struct Metadata {
    dir: bool,
    len: u64,
}

impl Metadata {
    pub fn is_dir(&self) -> bool {
        self.dir
    }

    pub fn is_file(&self) -> bool {
        !self.dir
    }

    pub fn len(&self) -> u64 {
        self.len
    }
}

pub fn metadata(path: impl AsRef<Path>) -> io::Result<Metadata> {
    let nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;
    if path.as_os_str().is_empty() {
        return Ok(Metadata { dir: true, len: 0 });
    }

    match nodes.get(&path) {
        Some(Node::Dir) => Ok(Metadata { dir: true, len: 0 }),
        Some(Node::File(data)) => Ok(Metadata {
            dir: false,
            len: data.lock().unwrap().len() as u64,
        }),
        None => Err(ErrorKind::NotFound.into()),
    }
}

pub fn canonicalize(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    let nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;
    if !path.as_os_str().is_empty() && !nodes.contains_key(&path) {
        return Err(ErrorKind::NotFound.into());
    }
    Ok(path)
}

pub fn create_dir(path: impl AsRef<Path>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;

    if nodes.contains_key(&path) {
        return Err(ErrorKind::AlreadyExists.into());
    }
    if !self::parent_is_dir(&nodes, &path) {
        return Err(ErrorKind::NotFound.into());
    }

    nodes.insert(path, Node::Dir);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn create_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;

    let mut ancestors: Vec<&Path> = path.ancestors().filter(|a| !a.as_os_str().is_empty()).collect();
    ancestors.reverse();

    for ancestor in ancestors {
        match nodes.get(ancestor) {
            Some(Node::Dir) => {}
            Some(Node::File(_)) => return Err(ErrorKind::NotADirectory.into()),
            None => {
                nodes.insert(ancestor.to_path_buf(), Node::Dir);
                GENERATION.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    Ok(())
}

pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;
    match nodes.get(&path) {
        Some(Node::File(data)) => Ok(data.lock().unwrap().clone()),
        Some(Node::Dir) => Err(ErrorKind::IsADirectory.into()),
        None => Err(ErrorKind::NotFound.into()),
    }
}

pub fn write(path: impl AsRef<Path>, contents: impl Into<Vec<u8>>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;

    match nodes.get(&path) {
        Some(Node::File(data)) => *data.lock().unwrap() = contents.into(),
        Some(Node::Dir) => return Err(ErrorKind::IsADirectory.into()),
        None if !self::parent_is_dir(&nodes, &path) => return Err(ErrorKind::NotFound.into()),
        None => {
            nodes.insert(path, Node::File(Arc::new(Mutex::new(contents.into()))));
        }
    }

    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;

    match nodes.get(&path) {
        Some(Node::File(_)) => {
            nodes.remove(&path);
            GENERATION.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Some(Node::Dir) => Err(ErrorKind::IsADirectory.into()),
        None => Err(ErrorKind::NotFound.into()),
    }
}

pub fn remove_dir(path: impl AsRef<Path>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;

    match nodes.get(&path) {
        Some(Node::Dir) if nodes.keys().any(|key| key != &path && key.starts_with(&path)) => {
            Err(ErrorKind::DirectoryNotEmpty.into())
        }
        Some(Node::Dir) => {
            nodes.remove(&path);
            GENERATION.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Some(Node::File(_)) => Err(ErrorKind::NotADirectory.into()),
        None => Err(ErrorKind::NotFound.into()),
    }
}

pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    let mut nodes = NODES.lock().unwrap();
    let from = self::resolve(&nodes, from.as_ref())?;
    let to = self::resolve(&nodes, to.as_ref())?;

    if !nodes.contains_key(&from) {
        return Err(ErrorKind::NotFound.into());
    }
    if !self::parent_is_dir(&nodes, &to) {
        return Err(ErrorKind::NotFound.into());
    }
    if to.starts_with(&from) || from.starts_with(&to) {
        return Err(ErrorKind::InvalidInput.into());
    }
    if matches!(nodes.get(&to), Some(Node::Dir)) && nodes.keys().any(|key| key != &to && key.starts_with(&to)) {
        return Err(ErrorKind::DirectoryNotEmpty.into());
    }

    let moved: Vec<PathBuf> = nodes.keys().filter(|key| key.starts_with(&from)).cloned().collect();
    for key in moved {
        let node = nodes.remove(&key).unwrap();
        nodes.insert(to.join(key.strip_prefix(&from).unwrap()), node);
    }

    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub struct DirEntry {
    path: PathBuf,
}

impl DirEntry {
    pub fn path(&self) -> PathBuf {
        self.path.clone()
    }

    pub fn file_name(&self) -> OsString {
        self.path.file_name().unwrap_or_default().to_owned()
    }
}

pub fn read_dir(path: impl AsRef<Path>) -> io::Result<std::vec::IntoIter<io::Result<DirEntry>>> {
    let nodes = NODES.lock().unwrap();
    let path = self::resolve(&nodes, path.as_ref())?;
    let is_dir = path.as_os_str().is_empty() || matches!(nodes.get(&path), Some(Node::Dir));
    if !is_dir {
        return Err(match nodes.get(&path) {
            Some(_) => ErrorKind::NotADirectory,
            None => ErrorKind::NotFound,
        }
        .into());
    }

    let entries: Vec<io::Result<DirEntry>> = nodes
        .keys()
        .filter(|key| key.parent() == Some(path.as_path()))
        .map(|key| Ok(DirEntry { path: key.clone() }))
        .collect();

    Ok(entries.into_iter())
}

#[derive(Default)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    create_new: bool,
}

impl OpenOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn read(&mut self, read: bool) -> &mut Self {
        self.read = read;
        self
    }

    pub fn write(&mut self, write: bool) -> &mut Self {
        self.write = write;
        self
    }

    pub fn create_new(&mut self, create_new: bool) -> &mut Self {
        self.create_new = create_new;
        self
    }

    pub fn open(&self, path: impl AsRef<Path>) -> io::Result<File> {
        let mut nodes = NODES.lock().unwrap();
        let path = self::resolve(&nodes, path.as_ref())?;

        let data = match nodes.get(&path) {
            Some(_) if self.create_new => return Err(ErrorKind::AlreadyExists.into()),
            Some(Node::File(data)) => data.clone(),
            Some(Node::Dir) => return Err(ErrorKind::IsADirectory.into()),
            None if !self.create_new || !self::parent_is_dir(&nodes, &path) => {
                return Err(ErrorKind::NotFound.into());
            }
            None => {
                let data = Arc::new(Mutex::new(Vec::new()));
                nodes.insert(path, Node::File(data.clone()));
                GENERATION.fetch_add(1, Ordering::Relaxed);
                data
            }
        };

        Ok(File {
            data,
            position: 0,
            read: self.read,
            write: self.write,
        })
    }
}

pub struct File {
    data: Arc<Mutex<Vec<u8>>>,
    position: u64,
    read: bool,
    write: bool,
}

impl File {
    pub fn metadata(&self) -> io::Result<Metadata> {
        Ok(Metadata {
            dir: false,
            len: self.data.lock().unwrap().len() as u64,
        })
    }
}

impl Read for File {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.read {
            return Err(ErrorKind::PermissionDenied.into());
        }

        let data = self.data.lock().unwrap();
        let start = (self.position as usize).min(data.len());
        let count = buf.len().min(data.len() - start);
        buf[..count].copy_from_slice(&data[start..start + count]);
        self.position += count as u64;
        Ok(count)
    }
}

impl Write for File {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if !self.write {
            return Err(ErrorKind::PermissionDenied.into());
        }

        let mut data = self.data.lock().unwrap();
        // The position is guest-controlled: never let it wrap or request a
        // huge zero-fill.
        let start = usize::try_from(self.position).map_err(|_| ErrorKind::InvalidInput)?;
        let end = start.checked_add(buf.len()).ok_or(ErrorKind::InvalidInput)?;
        if data.len() < end {
            let extra = end - data.len();
            data.try_reserve(extra).map_err(|_| ErrorKind::OutOfMemory)?;
            data.resize(end, 0);
        }
        data[start..end].copy_from_slice(buf);
        self.position = end as u64;
        GENERATION.fetch_add(1, Ordering::Relaxed);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for File {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let len = self.data.lock().unwrap().len() as i64;
        let target = match pos {
            SeekFrom::Start(offset) => offset as i64,
            SeekFrom::Current(offset) => self.position as i64 + offset,
            SeekFrom::End(offset) => len + offset,
        };

        if target < 0 {
            return Err(ErrorKind::InvalidInput.into());
        }

        self.position = target as u64;
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rename_refuses_to_nest_inside_itself() {
        create_dir_all("rename_nest/a").unwrap();
        write("rename_nest/a/f", b"x").unwrap();
        assert!(rename("rename_nest/a", "rename_nest/a/b").is_err());
        assert!(metadata("rename_nest/a").is_ok(), "the source stays");
    }

    #[test]
    fn dotdot_through_a_file_is_not_a_directory() {
        write("resolve_file", b"x").unwrap();
        let err = metadata("resolve_file/../other").err().expect("must fail");
        assert_eq!(err.kind(), ErrorKind::NotADirectory);
    }

    #[test]
    fn dotdot_through_a_missing_dir_is_not_found() {
        let err = metadata("resolve_missing/..").err().expect("must fail");
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn dotdot_after_a_real_dir_still_resolves() {
        create_dir_all("resolve_ok/a").unwrap();
        write("resolve_ok/b", b"y").unwrap();
        assert_eq!(read("resolve_ok/a/../b").unwrap(), b"y");
    }

    #[test]
    fn a_write_past_the_address_space_errors_instead_of_panicking() {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open("write_overflow")
            .unwrap();
        // The farthest seek the API accepts; writing there must fail to
        // reserve instead of panicking on a capacity overflow.
        file.seek(SeekFrom::Start(i64::MAX as u64)).unwrap();
        assert!(file.write(b"x").is_err());
    }
}
