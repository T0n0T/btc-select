//! Deterministic per-data-directory runtime locations and private-directory
//! checks shared by the desktop control server and `btc-select-ctl`.
use std::{
    env, fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use crate::protocol;

pub const APP_IDENTIFIER: &str = "io.btcselect.desktop";
pub const ENDPOINT_FILE: &str = "endpoint.json";
pub const SOCKET_FILE: &str = "control.sock";
pub const INDICATOR_GRANT_DIR: &str = "indicator-agent";
pub const INDICATOR_GRANT_FILE: &str = "grant.json";

#[derive(Clone, Debug)]
pub struct EndpointPaths {
    pub data_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub endpoint_file: PathBuf,
    pub address: String,
    pub transport: &'static str,
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub fn canonical_data_dir(data_dir: &Path) -> PathBuf {
    fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf())
}

pub fn instance_key(data_dir: &Path) -> String {
    let canonical = canonical_data_dir(data_dir);
    format!("{:016x}", fnv1a64(canonical.to_string_lossy().as_bytes()))
}

pub fn indicator_grant_path(data_dir: &Path) -> PathBuf {
    data_dir
        .join(INDICATOR_GRANT_DIR)
        .join(INDICATOR_GRANT_FILE)
}

pub fn resolve_default_data_dir() -> Result<PathBuf, String> {
    if let Some(value) = env::var_os("BTC_SELECT_DATA") {
        if !value.is_empty() {
            return Ok(PathBuf::from(value));
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(base) = env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
        {
            return Ok(base.join(APP_IDENTIFIER));
        }
        if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
            if !home.as_os_str().is_empty() {
                return Ok(home.join(".local/share").join(APP_IDENTIFIER));
            }
        }
        Err("无法确定用户数据目录".into())
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
            if !home.as_os_str().is_empty() {
                return Ok(home
                    .join("Library/Application Support")
                    .join(APP_IDENTIFIER));
            }
        }
        Err("无法确定用户数据目录".into())
    }
    #[cfg(windows)]
    {
        if let Some(base) = env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            if !base.as_os_str().is_empty() {
                return Ok(base.join(APP_IDENTIFIER));
            }
        }
        Err("无法确定用户数据目录".into())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        Err("当前平台不支持默认数据目录".into())
    }
}

#[cfg(unix)]
pub fn current_uid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid has no preconditions and never fails.
    unsafe { geteuid() }
}

#[cfg(unix)]
pub fn verify_private_dir(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let meta =
        fs::symlink_metadata(path).map_err(|_| format!("运行目录不可用：{}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!("运行路径不是目录：{}", path.display()));
    }
    if meta.uid() != current_uid() {
        return Err("运行目录不属于当前用户".into());
    }
    if meta.mode() & 0o077 != 0 {
        return Err("运行目录权限过于宽松".into());
    }
    Ok(())
}

#[cfg(unix)]
fn ensure_private_leaf(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if let Err(error) = fs::symlink_metadata(path) {
        if error.kind() != io::ErrorKind::NotFound {
            return Err("无法检查运行目录".into());
        }
        let parent = path.parent().ok_or("运行目录缺少父目录")?;
        if !parent.is_dir() {
            fs::create_dir_all(parent).map_err(|_| "无法创建运行目录父路径".to_owned())?;
        }
        fs::DirBuilder::new()
            .mode(0o700)
            .create(path)
            .map_err(|_| format!("无法创建运行目录：{}", path.display()))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    verify_private_dir(path)
}

#[cfg(unix)]
fn unix_runtime_base(override_root: Option<&Path>) -> PathBuf {
    if let Some(root) = override_root {
        return root.to_path_buf();
    }
    if let Some(value) = env::var_os("XDG_RUNTIME_DIR") {
        let dir = PathBuf::from(value);
        if dir.is_absolute() && verify_private_dir(&dir).is_ok() {
            return dir.join("btc-select");
        }
    }
    env::temp_dir().join(format!("btc-select-{}", current_uid()))
}

#[cfg(windows)]
fn windows_runtime_base(override_root: Option<&Path>) -> PathBuf {
    if let Some(root) = override_root {
        return root.to_path_buf();
    }
    if let Some(value) = env::var_os("LOCALAPPDATA") {
        if !value.is_empty() {
            return PathBuf::from(value).join("btc-select").join("runtime");
        }
    }
    let user = env::var("USERNAME").unwrap_or_else(|_| "user".into());
    env::temp_dir().join(format!("btc-select-{user}"))
}

pub fn endpoint_paths(
    data_dir: &Path,
    runtime_root_override: Option<&Path>,
) -> Result<EndpointPaths, String> {
    let canonical = canonical_data_dir(data_dir);
    let key = instance_key(&canonical);

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut base = unix_runtime_base(runtime_root_override);
        let mut runtime_dir = base.join(&key);
        let mut socket = runtime_dir.join(SOCKET_FILE);
        if socket.as_os_str().as_bytes().len() >= 104 && runtime_root_override.is_none() {
            base = env::temp_dir().join(format!("btc-select-{}", current_uid()));
            runtime_dir = base.join(&key);
            socket = runtime_dir.join(SOCKET_FILE);
        }
        if socket.as_os_str().as_bytes().len() >= 104 {
            return Err("运行目录路径过长".into());
        }
        Ok(EndpointPaths {
            data_dir: canonical,
            endpoint_file: runtime_dir.join(ENDPOINT_FILE),
            address: socket.to_string_lossy().into_owned(),
            runtime_dir,
            transport: "unix",
        })
    }

    #[cfg(windows)]
    {
        let base = windows_runtime_base(runtime_root_override);
        let runtime_dir = base.join(&key);
        let pipe = format!(r"\\.\pipe\btc-select-{key}");
        Ok(EndpointPaths {
            data_dir: canonical,
            endpoint_file: runtime_dir.join(ENDPOINT_FILE),
            address: pipe,
            runtime_dir,
            transport: "named_pipe",
        })
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = runtime_root_override;
        Err("当前平台不支持本地控制通道".into())
    }
}

pub fn ensure_runtime_dir(
    paths: &EndpointPaths,
    runtime_root_override: Option<&Path>,
) -> Result<(), String> {
    #[cfg(unix)]
    {
        let base = paths.runtime_dir.parent().ok_or("运行目录路径无效")?;
        if runtime_root_override.is_none() {
            // The XDG base itself was verified when selected; either create our
            // private leaf or verify an existing one.
            ensure_private_leaf(base)?;
        } else {
            verify_private_dir(base)?;
        }
        ensure_private_leaf(&paths.runtime_dir)?;
        // Reject paths that changed to a symlink between checks.
        verify_private_dir(&paths.runtime_dir)
    }
    #[cfg(windows)]
    {
        let _ = runtime_root_override;
        fs::create_dir_all(&paths.runtime_dir).map_err(|_| "无法创建运行目录".to_owned())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = runtime_root_override;
        Err("当前平台不支持本地控制通道".into())
    }
}

pub fn verify_existing_runtime_dir(paths: &EndpointPaths) -> Result<(), String> {
    #[cfg(unix)]
    {
        verify_private_dir(&paths.runtime_dir)
    }
    #[cfg(windows)]
    {
        if paths.runtime_dir.is_dir() {
            Ok(())
        } else {
            Err("运行目录不存在".into())
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err("当前平台不支持本地控制通道".into())
    }
}

pub struct ClientConnection {
    #[cfg(unix)]
    inner: std::os::unix::net::UnixStream,
    #[cfg(windows)]
    inner: fs::File,
}

impl Read for ClientConnection {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for ClientConnection {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub fn connect_endpoint(address: &str, timeout: Duration) -> io::Result<ClientConnection> {
    #[cfg(unix)]
    {
        let stream = std::os::unix::net::UnixStream::connect(address)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        Ok(ClientConnection { inner: stream })
    }
    #[cfg(windows)]
    {
        let _ = timeout;
        connect_windows_pipe(address).map(|inner| ClientConnection { inner })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (address, timeout);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "当前平台不支持本地控制通道",
        ))
    }
}

#[cfg(windows)]
fn connect_windows_pipe(address: &str) -> io::Result<fs::File> {
    use std::{
        ffi::c_void,
        os::windows::io::FromRawHandle,
        thread,
        time::{Duration, Instant},
    };
    type Handle = *mut c_void;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const ERROR_PIPE_BUSY: u32 = 231;
    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_PATH_NOT_FOUND: u32 = 3;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            security: *mut c_void,
            creation: u32,
            flags: u32,
            template: Handle,
        ) -> Handle;
        fn WaitNamedPipeW(name: *const u16, timeout: u32) -> i32;
        fn GetLastError() -> u32;
    }

    let wide: Vec<u16> = address.encode_utf16().chain(std::iter::once(0)).collect();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if handle != INVALID_HANDLE_VALUE {
            // SAFETY: the handle was just opened for this File.
            return Ok(unsafe { fs::File::from_raw_handle(handle) });
        }
        // SAFETY: GetLastError has no preconditions.
        let error = unsafe { GetLastError() };
        if error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND {
            return Err(io::Error::new(io::ErrorKind::NotFound, "本机管道不存在"));
        }
        if error == ERROR_PIPE_BUSY && Instant::now() < deadline {
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 string.
            unsafe { WaitNamedPipeW(wide.as_ptr(), 200) };
            thread::sleep(Duration::from_millis(10));
            continue;
        }
        return Err(io::Error::other(format!(
            "无法连接本机管道（系统错误 {error}）"
        )));
    }
}

pub enum LineOutcome {
    Line(Vec<u8>),
    TooLong,
    Eof,
}

/// Read a single newline-delimited frame without allocating past `max` bytes.
pub fn read_line_limited<R: BufRead>(reader: &mut R, max: usize) -> io::Result<LineOutcome> {
    let mut line = Vec::new();
    loop {
        let buffer = reader.fill_buf()?;
        if buffer.is_empty() {
            return if line.is_empty() {
                Ok(LineOutcome::Eof)
            } else {
                Ok(LineOutcome::Line(line))
            };
        }
        if let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
            if line.len() + position > max {
                reader.consume(position + 1);
                return Ok(LineOutcome::TooLong);
            }
            line.extend_from_slice(&buffer[..position]);
            reader.consume(position + 1);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(LineOutcome::Line(line));
        }
        let available = buffer.len();
        if line.len() + available > max {
            reader.consume(available);
            return Ok(LineOutcome::TooLong);
        }
        line.extend_from_slice(buffer);
        reader.consume(available);
    }
}

/// Load and validate the dedicated indicator grant without following symlinks.
pub fn load_verified_indicator_grant(
    path: &Path,
    expected_data_dir: Option<&Path>,
) -> Result<protocol::Grant, String> {
    let meta = fs::symlink_metadata(path).map_err(|_| "无法读取指标授权文件".to_owned())?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err("指标授权文件无效".to_owned());
    }
    if meta.len() > protocol::MAX_GRANT_BYTES as u64 {
        return Err("指标授权文件无效".to_owned());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != current_uid() {
            return Err("指标授权文件不属于当前用户".to_owned());
        }
    }
    let bytes = fs::read(path).map_err(|_| "无法读取指标授权文件".to_owned())?;
    let grant = protocol::parse_grant(&bytes)?;
    if grant.grant_id != protocol::INDICATOR_GRANT_ID {
        return Err("该文件不是独立的指标授权".to_owned());
    }
    if let Some(expected) = expected_data_dir {
        let grant_data = canonical_data_dir(grant.data_dir_path().as_path());
        if grant_data != canonical_data_dir(expected) {
            return Err("本机授权与当前数据目录不匹配".to_owned());
        }
    }
    Ok(grant)
}

/// Locate the Python engine directory shared by both the desktop shell and `btc-select-ctl`.
pub fn locate_engine_root(
    override_dir: Option<&Path>,
    manifest_dir: &Path,
) -> Result<PathBuf, String> {
    if let Some(dir) = override_dir {
        if dir.join("btc_select").is_dir() {
            return Ok(dir.to_path_buf());
        }
        return Err(format!("BTC_SELECT_ENGINE 目录无效：{}", dir.display()));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            let beside = parent.join("engine");
            if beside.join("btc_select").is_dir() {
                return Ok(beside);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let installed = PathBuf::from("/opt/btc-select/engine");
        if installed.join("btc_select").is_dir() {
            return Ok(installed);
        }
    }
    let dev = manifest_dir.join("../engine");
    if dev.join("btc_select").is_dir() {
        return Ok(dev);
    }
    Err("找不到 Python 引擎目录（可通过 BTC_SELECT_ENGINE 指定）".to_owned())
}

/// Locate the bundled Python interpreter inside `engine_root`.
pub fn locate_python(engine_root: &Path) -> Result<PathBuf, String> {
    #[cfg(windows)]
    let candidates = [
        engine_root.join(".venv/python.exe"),
        engine_root.join(".venv/Scripts/python.exe"),
    ];
    #[cfg(not(windows))]
    let candidates = [engine_root.join(".venv/bin/python")];

    for path in candidates {
        if path.is_file() {
            return Ok(path);
        }
    }
    Err(format!(
        "找不到包内 Python 运行时：{}",
        engine_root.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_key_are_stable() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        let a = instance_key(Path::new("/tmp/a"));
        let b = instance_key(Path::new("/tmp/b"));
        assert_eq!(a.len(), 16);
        assert_ne!(a, b);
    }

    #[cfg(unix)]
    #[test]
    fn endpoint_paths_are_deterministic_and_private() {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let root = env::temp_dir().join(format!(
            "btc-select-runtime-test-{}-{}",
            std::process::id(),
            fnv1a64(format!("{:?}", std::thread::current().id()).as_bytes())
        ));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        let data = root.join("data");
        fs::create_dir_all(&data).unwrap();
        let paths = endpoint_paths(&data, Some(&root)).unwrap();
        ensure_runtime_dir(&paths, Some(&root)).unwrap();
        let meta = fs::symlink_metadata(&paths.runtime_dir).unwrap();
        assert_eq!(meta.mode() & 0o077, 0);
        assert!(paths.address.ends_with(SOCKET_FILE));
        assert!(verify_existing_runtime_dir(&paths).is_ok());

        let loose = root.join("loose");
        fs::create_dir(&loose).unwrap();
        fs::set_permissions(&loose, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(verify_private_dir(&loose).is_err());
        let _ = fs::remove_dir_all(&root);
    }
}
