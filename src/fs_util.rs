//! Self-contained POSIX filesystem, path, locking, atomic I/O, and hex helpers.

use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
#[cfg(all(unix, not(target_os = "linux")))]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_TEMP_FILE_ATTEMPTS: usize = 64;
static ATOMIC_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Home & Virtual Filesystem Helpers
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn passwd_home_dir() -> Option<PathBuf> {
    use std::ffi::{CStr, OsString};
    use std::os::unix::ffi::OsStringExt;

    // SAFETY: `getuid` has no preconditions and always succeeds.
    let uid = unsafe { libc::getuid() };
    // SAFETY: `sysconf` with `_SC_GETPW_R_SIZE_MAX` has no pointer preconditions.
    let init_size = unsafe { libc::sysconf(libc::_SC_GETPW_R_SIZE_MAX) };
    let mut buf_len = if init_size > 0 {
        init_size as usize
    } else {
        16_384
    };
    let mut pwd = std::mem::MaybeUninit::<libc::passwd>::uninit();
    loop {
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: `pwd`, `buf`, and `result` are valid pointers and `buf` holds `buf.len()` bytes.
        let rc = unsafe {
            libc::getpwuid_r(
                uid,
                pwd.as_mut_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < 1024 * 1024 {
            buf_len *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        // SAFETY: `result` is non-null upon successful `getpwuid_r` and its strings live in `buf`.
        let pw_dir = unsafe { (*result).pw_dir };
        if pw_dir.is_null() {
            return None;
        }
        // SAFETY: `pw_dir` is a valid NUL-terminated C string inside `buf`.
        let bytes = unsafe { CStr::from_ptr(pw_dir) }.to_bytes();
        if bytes.is_empty() {
            return None;
        }
        return Some(PathBuf::from(OsString::from_vec(bytes.to_vec())));
    }
}

#[cfg(not(target_os = "linux"))]
fn passwd_home_dir() -> Option<PathBuf> {
    None
}

fn resolve_home_dir(
    env_home: Option<&OsStr>,
    passwd_fallback: impl FnOnce() -> Option<PathBuf>,
) -> PathBuf {
    if let Some(val) = env_home {
        if !val.is_empty() {
            let p = PathBuf::from(val);
            if p.is_absolute() {
                return p;
            }
        }
    }
    if let Some(passwd_home) = passwd_fallback() {
        if !passwd_home.as_os_str().is_empty() && passwd_home.is_absolute() {
            return passwd_home;
        }
    }
    PathBuf::from("/")
}

/// Resolve the user's home directory, preferring `HOME` when it is a non-empty absolute path,
/// falling back to Unix `passwd` and `/`.
pub fn home_dir() -> PathBuf {
    resolve_home_dir(std::env::var_os("HOME").as_deref(), passwd_home_dir)
}

/// Expand leading `~` or `~/...` against [`home_dir`].
pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        home_dir()
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        PathBuf::from(trimmed)
    }
}

/// Returns `true` for pseudo/virtual Linux filesystems that recursive search and indexing
/// must skip (`/proc`, `/sys`, `/dev`, `/run/user`).
pub fn is_virtual_fs_path(path: &Path) -> bool {
    ["/proc", "/sys", "/dev", "/run/user"]
        .iter()
        .any(|dir| path.starts_with(dir))
}

// ---------------------------------------------------------------------------
// Advisory Cross-Process File Locking (flock)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn flock_exclusive_blocking(file: &File) -> io::Result<()> {
    loop {
        // SAFETY: `file.as_raw_fd()` is a valid open descriptor owned by `file` for the duration of the call.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[cfg(unix)]
fn flock_unlock(file: &File) {
    // SAFETY: `file.as_raw_fd()` is a valid open descriptor owned by `file` for the duration of the call.
    unsafe {
        let _ = libc::flock(file.as_raw_fd(), libc::LOCK_UN);
    }
}

/// RAII guard for an advisory cross-process `flock(2)` on a companion `0o600` regular lock file
/// opened with `O_NOFOLLOW | O_CLOEXEC`.
pub struct CompanionFileLock {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    _phantom: (),
}

#[cfg(unix)]
impl Drop for CompanionFileLock {
    fn drop(&mut self) {
        flock_unlock(&self.file);
    }
}

impl CompanionFileLock {
    /// Open (creating with `0o600` and `O_NOFOLLOW | O_CLOEXEC`) and exclusively lock `lock_path`.
    pub fn acquire_path(lock_path: &Path) -> io::Result<Self> {
        #[cfg(unix)]
        {
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create(true).mode(0o600);
            opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
            let file = opts.open(lock_path)?;
            let meta = file.metadata()?;
            if !meta.file_type().is_file() {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "refusing to use non-regular lock file {}",
                        lock_path.display()
                    ),
                ));
            }
            flock_exclusive_blocking(&file)?;
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        {
            let _ = lock_path;
            Ok(Self { _phantom: () })
        }
    }

    /// Acquire a companion `.{filename}.lock` next to `target`.
    pub fn acquire_companion(target: &Path, default_name: &str) -> io::Result<Self> {
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid lock target path"))?;
        let base_name = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(default_name);
        let lock_path = parent.join(format!(".{base_name}.lock"));
        Self::acquire_path(&lock_path)
    }
}

// ---------------------------------------------------------------------------
// Safe Regular File Bounded Reading
// ---------------------------------------------------------------------------

fn map_open_err(err: io::Error) -> io::Error {
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ELOOP) {
        return io::Error::new(ErrorKind::InvalidInput, "not a regular file");
    }
    #[cfg(target_os = "freebsd")]
    if err.raw_os_error() == Some(libc::EMLINK) {
        return io::Error::new(ErrorKind::InvalidInput, "not a regular file");
    }
    err
}

fn open_regular_file_safe(path: &Path, follow_symlinks: bool) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        let cpath = std::ffi::CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "path contains NUL byte"))?;
        let mut path_flags = libc::O_PATH | libc::O_CLOEXEC;
        if !follow_symlinks {
            path_flags |= libc::O_NOFOLLOW;
        }
        // SAFETY: `cpath` is a valid NUL-terminated C string; `O_PATH` takes no mode argument.
        let raw_fd = unsafe { libc::open(cpath.as_ptr(), path_flags) };
        if raw_fd < 0 {
            return Err(map_open_err(io::Error::last_os_error()));
        }
        // SAFETY: `raw_fd >= 0` is a freshly opened owned `O_PATH` descriptor from `libc::open`.
        let path_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `path_fd` is a valid open descriptor and `st` points to writable stack storage.
        if unsafe { libc::fstat(path_fd.as_raw_fd(), st.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `libc::fstat` succeeded (returned 0) and initialized `st`.
        let st = unsafe { st.assume_init() };
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }

        let proc_fd_path = format!("/proc/self/fd/{}", path_fd.as_raw_fd());
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&proc_fd_path)
        {
            Ok(file) => file,
            Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                let mut fallback_flags = libc::O_NONBLOCK | libc::O_CLOEXEC;
                if !follow_symlinks {
                    fallback_flags |= libc::O_NOFOLLOW;
                }
                OpenOptions::new()
                    .read(true)
                    .custom_flags(fallback_flags)
                    .open(path)
                    .map_err(map_open_err)?
            }
            Err(err) => return Err(err),
        };

        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        Ok(file)
    }

    #[cfg(not(target_os = "linux"))]
    {
        let meta = if follow_symlinks {
            fs::metadata(path)
        } else {
            fs::symlink_metadata(path)
        }
        .map_err(map_open_err)?;
        if (!follow_symlinks && meta.file_type().is_symlink()) || !meta.file_type().is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(all(unix, not(target_os = "linux")))]
        opts.custom_flags(
            libc::O_NONBLOCK | libc::O_CLOEXEC | if follow_symlinks { 0 } else { libc::O_NOFOLLOW },
        );
        let file = opts.open(path).map_err(map_open_err)?;
        if !file.metadata()?.file_type().is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        Ok(file)
    }
}

/// Safely open and read a regular file into memory up to `max_bytes`.
pub(crate) fn read_regular_bytes_bounded(
    path: &Path,
    max_bytes: u64,
    nofollow: bool,
) -> io::Result<Vec<u8>> {
    let file = open_regular_file_safe(path, !nofollow)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    if meta.len() > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("file exceeds {max_bytes} byte limit"),
        ));
    }
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("file exceeds {max_bytes} byte limit"),
        ));
    }
    Ok(buf)
}

/// Safely open and read a UTF-8 regular file into memory up to `max_bytes`.
pub(crate) fn read_regular_utf8_bounded(
    path: &Path,
    max_bytes: u64,
    nofollow: bool,
) -> io::Result<String> {
    let bytes = read_regular_bytes_bounded(path, max_bytes, nofollow)?;
    String::from_utf8(bytes).map_err(|err| io::Error::new(ErrorKind::InvalidData, err))
}

// ---------------------------------------------------------------------------
// Atomic File Creation & Persistence
// ---------------------------------------------------------------------------

fn create_unique_temp_file_0600(parent: &Path, label: &str) -> io::Result<(File, PathBuf)> {
    let safe_label = if label.is_empty() || label.contains('/') || label.contains('\0') {
        "file"
    } else {
        label
    };
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_FILE_ATTEMPTS {
        let seq = ATOMIC_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".tmp-{safe_label}-{pid}-{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        match opts.open(&candidate) {
            Ok(file) => return Ok((file, candidate)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        format!(
            "could not allocate unique temp file in {}",
            parent.display()
        ),
    ))
}

/// Atomically persist to `target` using a unique `0o600` sibling temporary file
/// (`O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW`), streaming through `write_fn`, calling
/// `sync_all()`, cleaning up on failure, and committing via `fs::rename`.
pub(crate) fn atomic_write_with<F>(target: &Path, default_name: &str, write_fn: F) -> io::Result<()>
where
    F: FnOnce(&mut File) -> io::Result<()>,
{
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid atomic write path"))?;
    fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    let base_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(default_name);

    let (mut file, tmp_path) = create_unique_temp_file_0600(parent, base_name)?;
    let write_res = write_fn(&mut file).and_then(|()| file.sync_all());
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Atomically persist `bytes` to `target`.
pub(crate) fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> io::Result<()> {
    atomic_write_with(target, "cache.bin", |file| file.write_all(bytes))
}

// ---------------------------------------------------------------------------
// Hex Encoding / Decoding
// ---------------------------------------------------------------------------

/// Encode `bytes` as lowercase hexadecimal.
pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode an even-length ASCII hexadecimal string into raw bytes.
pub(crate) fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    let bytes = hex.as_bytes();
    if bytes.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::fs;
    use std::ops::Deref;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    /// Panic-safe RAII temporary directory under `std::env::temp_dir()`.
    pub(crate) struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        pub(crate) fn new(prefix: &str) -> Self {
            let seq = TEST_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "koakuma-test-{prefix}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test temp dir");
            Self { path }
        }
    }

    impl Deref for TestTempDir {
        type Target = Path;

        fn deref(&self) -> &Self::Target {
            &self.path
        }
    }

    impl AsRef<Path> for TestTempDir {
        fn as_ref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::TestTempDir;
    use super::*;

    #[test]
    fn hex_roundtrip_and_invalid_inputs() {
        let raw = b"\x00\x0f\x7f\x80\xfe\xffhello";
        let hex = encode_hex(raw);
        assert_eq!(decode_hex(&hex).as_deref(), Some(raw.as_slice()));
        assert_eq!(decode_hex("abc"), None);
        assert_eq!(decode_hex("zz"), None);
    }

    #[test]
    fn companion_file_lock_acquires_and_releases() {
        let tmp = TestTempDir::new("flock");
        let target = tmp.join("index.bin");
        let guard = CompanionFileLock::acquire_companion(&target, "index.bin").unwrap();
        drop(guard);
        let _guard2 = CompanionFileLock::acquire_companion(&target, "index.bin").unwrap();
    }

    #[test]
    fn virtual_fs_and_tilde_expansion() {
        assert!(is_virtual_fs_path(Path::new("/proc/self/fd")));
        assert!(is_virtual_fs_path(Path::new("/sys/class")));
        assert!(is_virtual_fs_path(Path::new("/dev/null")));
        assert!(is_virtual_fs_path(Path::new("/run/user/1000")));
        assert!(!is_virtual_fs_path(Path::new("/home/user")));
        assert_eq!(expand_tilde("/tmp/foo"), PathBuf::from("/tmp/foo"));
        assert!(expand_tilde("~").is_absolute());
        assert!(expand_tilde("~/notes").is_absolute());
    }
}
